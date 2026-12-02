// Masked rounding and unbounded-exponent rounding (doc/rounding.md).

use core::marker::PhantomData;

use crate::{Double, Extended, Flags, Rounded, Single};

#[cfg(test)]
mod model;

/// Direction for rounding an inexact result.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rounding {
    /// To nearest, ties to even.
    Nearest,
    /// Toward negative infinity.
    Down,
    /// Toward positive infinity.
    Up,
    /// Toward zero.
    TowardZero,
}

/// x87 significand precision. All settings retain the extended exponent range.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Precision {
    /// 24 significant bits.
    Single,
    /// 53 significant bits.
    Double,
    /// 64 significant bits.
    Extended,
}

impl Precision {
    // Returns the number of significand bits below the precision.
    pub(crate) fn discarded(self) -> u32 {
        match self {
            Precision::Single => 40,
            Precision::Double => 11,
            Precision::Extended => 0,
        }
    }
}

/// Selects the magnitude used to detect tininess for masked rounding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tininess {
    /// Tests the exact magnitude against the smallest positive normal number.
    BeforeRounding,
    /// Tests the magnitude rounded at the selected precision with an unbounded exponent.
    AfterRounding,
}

/// A finite nonzero intermediate for destination `F`. For the arithmetic
/// operations and conversions, its normalized fraction agrees with the exact
/// result after rounding both to odd at `p + 2` bits, where `p` is the format's
/// precision. For an x87 transcendental function, it holds the value the
/// kernel's schedule computes, which approximates the mathematical function.
/// Round this value for each range response.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Unrounded<F> {
    negative: bool,
    exponent: i32,
    significand: u64,
    extra: u64,
    format: PhantomData<F>,
}

impl<F> Unrounded<F> {
    /// Constructs `significand × 2^(exponent − 127)` with its sign. Bit 127 of
    /// `significand` must be set, and the unbiased exponent, which is the
    /// exponent of that leading bit, must lie in `[-2^20, 2^20]`.
    /// [`Extended::normalized`] returns a biased exponent, so subtract the bias
    /// of 16,383 from it first. For a value with more than 128 significant bits,
    /// set the lowest bit of `significand` if any discarded bit is nonzero.
    /// Rounding then gives the correctly rounded result.
    ///
    /// # Panics
    ///
    /// Panics if debug assertions are enabled and either precondition is violated.
    pub fn new(negative: bool, exponent: i32, significand: u128) -> Unrounded<F> {
        Unrounded::from_words(
            negative,
            exponent,
            (significand >> 64) as u64,
            significand as u64,
        )
    }

    // Builds `(significand + extra × 2^−64) × 2^(exponent − 63)` from the two
    // words a kernel produces, with the preconditions of `new`.
    pub(crate) fn from_words(
        negative: bool,
        exponent: i32,
        significand: u64,
        extra: u64,
    ) -> Unrounded<F> {
        debug_assert!(significand >> 63 != 0, "significand must have bit 127 set");
        debug_assert!(
            (-(1 << 20)..=1 << 20).contains(&exponent),
            "exponent outside [-2^20, 2^20]"
        );
        Unrounded {
            negative,
            exponent,
            significand,
            extra,
            format: PhantomData,
        }
    }

    // Returns the sign, exponent, significand and tail. The facade's unmasked
    // responses read them.
    pub(crate) fn parts(self) -> (bool, i32, u64, u64) {
        (self.negative, self.exponent, self.significand, self.extra)
    }
}

macro_rules! binary_round {
    ($format:ty, $round:path, $from_bits:expr) => {
        impl Unrounded<$format> {
            /// Rounds once on the destination grid using the selected tininess rule.
            /// Masked overflow gives infinity or the largest finite magnitude according to
            /// `rounding`. Masked underflow requires a tiny, inexact result.
            #[inline]
            pub fn round(self, rounding: Rounding, tininess: Tininess) -> Rounded<$format> {
                $round(
                    self.negative,
                    self.exponent,
                    self.significand,
                    self.extra,
                    rounding,
                    tininess,
                )
                .map($from_bits)
            }
        }
    };
}

binary_round!(Single, binary::<24, -126, 0xFF>, |bits| Single(bits as u32));
binary_round!(Double, binary::<53, -1022, 0x7FF>, Double);

impl Unrounded<Extended> {
    /// Rounds once on the extended grid at `precision` using the selected tininess rule.
    /// Masked overflow gives infinity or the largest finite magnitude according to
    /// `rounding`. Masked underflow requires a tiny, inexact result.
    #[inline]
    pub fn round(
        self,
        rounding: Rounding,
        precision: Precision,
        tininess: Tininess,
    ) -> Rounded<Extended> {
        extended(self, rounding, precision, tininess)
    }
}

// An unsigned result before rounding, with the value
// (significand + extra * 2^-64) * 2^(exponent - 63).
#[derive(Clone, Copy)]
pub(crate) struct UnroundedMagnitude {
    pub(crate) exponent: i32,
    pub(crate) significand: u64,
    pub(crate) extra: u64,
}

// Returns whether rounding increases a magnitude. `round` is the first
// discarded bit, `sticky` says whether any later bit is set, and `odd` is the
// last kept bit.
fn rounds_up(rounding: Rounding, negative: bool, round: bool, sticky: bool, odd: bool) -> bool {
    match rounding {
        Rounding::Nearest => round & (sticky | odd),
        Rounding::TowardZero => false,
        Rounding::Up => !negative & (round | sticky),
        Rounding::Down => negative & (round | sticky),
    }
}

// Returns whether an overflow rounds away from zero, to infinity.
fn away(rounding: Rounding, negative: bool) -> bool {
    match rounding {
        Rounding::Nearest => true,
        Rounding::TowardZero => false,
        Rounding::Up => !negative,
        Rounding::Down => negative,
    }
}

struct RoundedSignificand {
    significand: u64,
    carry: bool,
    inexact: bool,
    rounded_up: bool,
}

// Rounds significand:extra with `drop` low significand bits discarded.
// Returns the significand, carry, inexact flag and magnitude increment.
// A carry with a zero significand represents 2^64.
// Forced in Wasm, where the hint alone leaves it out of line in
// `extended_general`; natively, the hint.
#[cfg_attr(target_arch = "wasm32", inline(always))]
#[cfg_attr(not(target_arch = "wasm32"), inline)]
fn round_at(
    significand: u64,
    extra: u64,
    drop: u32,
    rounding: Rounding,
    negative: bool,
) -> RoundedSignificand {
    if drop == 0 {
        if let Rounding::Nearest = rounding {
            // The value rounds up when the tail is above one half, or when it
            // is one half and the last bit is odd. The carry out of
            // tail + (1/2 - 1 + odd) is exactly that condition.
            let (_, up) = extra.overflowing_add((significand & 1) + (u64::MAX >> 1));
            let (rounded, carry) = significand.overflowing_add(u64::from(up));
            return RoundedSignificand {
                significand: rounded,
                carry,
                inexact: extra != 0,
                rounded_up: up,
            };
        }
        let (round, sticky) = (extra >> 63 != 0, extra << 1 != 0);
        let up = rounds_up(rounding, negative, round, sticky, significand & 1 != 0);
        let (rounded, carry) = significand.overflowing_add(u64::from(up));
        return RoundedSignificand {
            significand: rounded,
            carry,
            inexact: round | sticky,
            rounded_up: up,
        };
    }
    let half = 1u64 << (drop - 1);
    let below = half | (half - 1);
    let low = significand & below;
    let kept = significand ^ low;
    let inexact = (low | extra) != 0;
    if let Rounding::Nearest = rounding {
        let tie = (low == half) & (extra == 0);
        let (sum, carry) = significand.overflowing_add(half);
        let rounded = sum & !(below | u64::from(tie) << drop);
        return RoundedSignificand {
            significand: rounded,
            carry,
            inexact,
            rounded_up: rounded != kept,
        };
    }
    let (round, sticky) = (low & half != 0, (low & (half - 1)) | extra != 0);
    let up = rounds_up(rounding, negative, round, sticky, (kept >> drop) & 1 != 0);
    let (rounded, carry) = kept.overflowing_add(u64::from(up) << drop);
    RoundedSignificand {
        significand: rounded,
        carry,
        inexact,
        rounded_up: up,
    }
}

// Encodes a masked binary result. The leading bit of the rounded significand
// contributes to the exponent field (doc/rounding.md#normal-numbers-and-overflow).
// Without the hint, its callers leave it out of line.
#[inline]
fn binary<const P: u32, const EMIN: i32, const MAX_FIELD: u64>(
    negative: bool,
    exponent: i32,
    significand: u64,
    extra: u64,
    rounding: Rounding,
    tininess: Tininess,
) -> Rounded<u64> {
    let (p, emin, max_field) = (P, EMIN, MAX_FIELD);
    let drop = 64 - p;
    // The sign bit follows the fraction and exponent fields. MAX_FIELD has
    // one set bit for each bit in the exponent field.
    let sign = u64::from(negative) << (p - 1 + (MAX_FIELD + 1).trailing_zeros());
    // One comparison separates the common case from the two edges. In the
    // common case, emin <= exponent < emax, the result is normal and cannot
    // overflow, even after a carry.
    let base = exponent.wrapping_sub(emin) as u32;
    if base >= max_field as u32 - 2 {
        let edge = binary_edge::<P, EMIN, MAX_FIELD>(
            negative,
            exponent,
            significand,
            extra,
            rounding,
            tininess,
        );
        return Rounded {
            value: sign | edge.value,
            ..edge
        };
    }
    if let Rounding::Nearest = rounding {
        // Jam the tail below the round bit. Adding half minus one plus the last
        // retained bit implements nearest-even and carries into the exponent field.
        let jammed = significand | u64::from(extra != 0);
        let low = jammed & ((1 << drop) - 1);
        let increment = (low + ((1 << (drop - 1)) - 1) + (jammed >> drop & 1)) >> drop;
        return Rounded {
            // The sign and exponent are ready before the significand is.
            value: ((sign | u64::from(base) << (p - 1)) + (jammed >> drop)) + increment,
            flags: Flags::INEXACT.when(low != 0),
            rounded_up: increment != 0,
            tiny: false,
        };
    }
    let rounded = round_at(significand, extra, drop, rounding, negative);
    let multiple = (rounded.significand >> drop) + (u64::from(rounded.carry) << p);
    Rounded {
        value: sign | ((u64::from(base) << (p - 1)) + multiple),
        flags: Flags::INEXACT.when(rounded.inexact),
        rounded_up: rounded.rounded_up,
        tiny: false,
    }
}

// Rounds at the edges of the range. A magnitude below 2^emin goes onto the
// denormal grid. A value with an exponent of emax or more may overflow after
// rounding.
// Out of line, so that `binary` stays small enough for its callers to inline.
#[inline(never)]
fn binary_edge<const P: u32, const EMIN: i32, const MAX_FIELD: u64>(
    negative: bool,
    exponent: i32,
    significand: u64,
    extra: u64,
    rounding: Rounding,
    tininess: Tininess,
) -> Rounded<u64> {
    let (p, emin, max_field) = (P, EMIN, MAX_FIELD);
    if exponent < emin {
        return binary_denormal::<P, EMIN, MAX_FIELD>(
            negative,
            exponent,
            significand,
            extra,
            rounding,
            tininess,
        );
    }
    let drop = 64 - p;
    let rounded = round_at(significand, extra, drop, rounding, negative);
    let multiple = (rounded.significand >> drop) + (u64::from(rounded.carry) << p);
    // The exponent may be far above emax, so the field is compared before it
    // is shifted into place.
    let field = (exponent.wrapping_sub(emin) as u64).saturating_add(multiple >> (p - 1));
    if field >= max_field {
        let away = away(rounding, negative);
        return Rounded {
            value: (max_field << (p - 1)) - u64::from(!away),
            flags: Flags::OVERFLOW | Flags::INEXACT,
            rounded_up: away,
            tiny: false,
        };
    }
    Rounded {
        value: ((exponent.wrapping_sub(emin) as u64) << (p - 1)) + multiple,
        flags: Flags::INEXACT.when(rounded.inexact),
        rounded_up: rounded.rounded_up,
        tiny: false,
    }
}

// Rounds once at the denormal spacing (doc/rounding.md#denormal-results-and-tininess).
fn binary_denormal<const P: u32, const EMIN: i32, const MAX_FIELD: u64>(
    negative: bool,
    exponent: i32,
    significand: u64,
    extra: u64,
    rounding: Rounding,
    tininess: Tininess,
) -> Rounded<u64> {
    let (p, emin) = (P, EMIN);
    let below = emin.wrapping_sub(exponent) as u32;
    let (multiple, inexact, up) = units(significand, extra, 64 - p, below, rounding, negative);
    let tiny = tiny(
        tininess,
        below,
        significand,
        extra,
        64 - p,
        rounding,
        negative,
    );
    Rounded {
        value: multiple,
        flags: (Flags::INEXACT | Flags::UNDERFLOW.when(tiny)).when(inexact),
        rounded_up: up,
        tiny,
    }
}

// Rounds a magnitude onto the denormal grid of a precision that discards
// `drop` bits of a 64-bit significand. The magnitude's leading bit is
// `below` >= 1 places under 2^emin. Returns the result as a multiple of the
// grid's unit, whether it is inexact, and whether it was rounded up. The
// multiple is at most 2^(63 - drop), which is the smallest normal number.
// Without the hint, its callers leave it out of line.
#[inline]
pub(crate) fn units(
    significand: u64,
    extra: u64,
    drop: u32,
    below: u32,
    rounding: Rounding,
    negative: bool,
) -> (u64, bool, bool) {
    let places = drop.saturating_add(below);
    if places <= 63 {
        let rounded = round_at(significand, extra, places, rounding, negative);
        (
            (rounded.significand >> places) + (u64::from(rounded.carry) << (64 - places)),
            rounded.inexact,
            rounded.rounded_up,
        )
    } else {
        // Nothing is kept. At 64 places the leading bit is the first
        // discarded bit. Beyond 64 places the first discarded bit is zero,
        // and the whole value is sticky.
        let round = places == 64;
        let sticky = places > 64 || (significand << 1) | extra != 0;
        let up = rounds_up(rounding, negative, round, sticky, false);
        (u64::from(up), true, up)
    }
}

// Tests tininess at the selected precision. Only a value one exponent below
// emin can carry into the normal range with an unbounded exponent.
fn tiny(
    tininess: Tininess,
    below: u32,
    significand: u64,
    extra: u64,
    drop: u32,
    rounding: Rounding,
    negative: bool,
) -> bool {
    match tininess {
        Tininess::BeforeRounding => true,
        Tininess::AfterRounding => {
            !(below == 1 && round_at(significand, extra, drop, rounding, negative).carry)
        }
    }
}

// The exponent field and significand of a rounded 80-bit magnitude, its
// flags, and the `rounded_up` and `tiny` indicators.
pub(crate) struct ExtendedParts {
    pub(crate) field: u16,
    pub(crate) significand: u64,
    pub(crate) flags: Flags,
    pub(crate) rounded_up: bool,
    pub(crate) tiny: bool,
}

// Handles the full-precision normal range inline. Reduced precision and
// both exponent boundaries use extended_general.
// Without the hint, its callers leave it out of line.
#[inline]
pub(crate) fn extended(
    intermediate: Unrounded<Extended>,
    rounding: Rounding,
    precision: Precision,
    tininess: Tininess,
) -> Rounded<Extended> {
    if matches!(precision, Precision::Extended)
        & ((intermediate.exponent.wrapping_sub(Extended::MIN_EXPONENT) as u32)
            < (Extended::MAX_EXPONENT - Extended::MIN_EXPONENT) as u32)
    {
        let rounded = round_at(
            intermediate.significand,
            intermediate.extra,
            0,
            rounding,
            intermediate.negative,
        );
        return Rounded {
            value: Extended {
                sign_exponent: u16::from(intermediate.negative) << 15
                    | (intermediate.exponent + Extended::BIAS + i32::from(rounded.carry)) as u16,
                // After a carry the rounded significand is zero and stands
                // for 2^64. Otherwise bit 63 is already set.
                significand: rounded.significand | 1 << 63,
            },
            flags: Flags::INEXACT.when(rounded.inexact),
            rounded_up: rounded.rounded_up,
            tiny: false,
        };
    }
    extended_general(intermediate, rounding, precision, tininess)
}

pub(crate) fn extended_general(
    intermediate: Unrounded<Extended>,
    rounding: Rounding,
    precision: Precision,
    tininess: Tininess,
) -> Rounded<Extended> {
    let parts = extended_range(
        intermediate.negative,
        intermediate.exponent,
        intermediate.significand,
        intermediate.extra,
        rounding,
        precision.discarded(),
        tininess,
    );
    Rounded {
        value: Extended {
            sign_exponent: u16::from(intermediate.negative) << 15 | parts.field,
            significand: parts.significand,
        },
        flags: parts.flags,
        rounded_up: parts.rounded_up,
        tiny: parts.tiny,
    }
}

fn extended_range(
    negative: bool,
    exponent: i32,
    significand: u64,
    extra: u64,
    rounding: Rounding,
    drop: u32,
    tininess: Tininess,
) -> ExtendedParts {
    if exponent < Extended::MIN_EXPONENT {
        return extended_denormal(
            negative,
            exponent,
            significand,
            extra,
            rounding,
            drop,
            tininess,
        );
    }
    let rounded = round_at(significand, extra, drop, rounding, negative);
    let exponent = exponent.saturating_add(i32::from(rounded.carry));
    if exponent > Extended::MAX_EXPONENT {
        let away = away(rounding, negative);
        return ExtendedParts {
            field: Extended::EXPONENT_MASK - u16::from(!away),
            significand: if away { 1 << 63 } else { u64::MAX << drop },
            flags: Flags::OVERFLOW | Flags::INEXACT,
            rounded_up: away,
            tiny: false,
        };
    }
    ExtendedParts {
        field: (exponent + Extended::BIAS) as u16,
        significand: rounded.significand | u64::from(rounded.carry) << 63,
        flags: Flags::INEXACT.when(rounded.inexact),
        rounded_up: rounded.rounded_up,
        tiny: false,
    }
}

fn extended_denormal(
    negative: bool,
    exponent: i32,
    significand: u64,
    extra: u64,
    rounding: Rounding,
    drop: u32,
    tininess: Tininess,
) -> ExtendedParts {
    let below = Extended::MIN_EXPONENT.wrapping_sub(exponent) as u32;
    let (multiple, inexact, up) = units(significand, extra, drop, below, rounding, negative);
    let tiny = tiny(
        tininess,
        below,
        significand,
        extra,
        drop,
        rounding,
        negative,
    );
    // The multiple counts units of 2^(emin - p + 1), and the significand field
    // counts units of 2^(emin - 63). A multiple of 2^(p-1) is the smallest
    // normal number, whose field is 1.
    let significand = multiple << drop;
    ExtendedParts {
        field: (significand >> 63) as u16,
        significand,
        flags: (Flags::INEXACT | Flags::UNDERFLOW.when(tiny)).when(inexact),
        rounded_up: up,
        tiny,
    }
}

// Returns the exponent, significand, inexact flag and magnitude increment
// after rounding with an unbounded exponent.
// Without the hint, its callers leave it out of line.
#[inline]
pub(crate) fn unbounded(
    negative: bool,
    exponent: i32,
    significand: u64,
    extra: u64,
    rounding: Rounding,
    drop: u32,
) -> (i32, u64, bool, bool) {
    let rounded = round_at(significand, extra, drop, rounding, negative);
    (
        exponent + i32::from(rounded.carry),
        rounded.significand | u64::from(rounded.carry) << 63,
        rounded.inexact,
        rounded.rounded_up,
    )
}
