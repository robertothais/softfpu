//! x87 arithmetic on canonical 80-bit encodings. These functions use [`super::X86`]
//! and report [`super::Exceptions`]. Rounding detects tininess after rounding.

use super::{
    Computed, Double, Exceptions, Extended, Precision, Relation, Rounded, Rounding, Single,
    Unrounded, X86, indefinite,
};
use crate::nan::NanPolicy;
use crate::{Tininess, round};

/// The x87 real indefinite, a negative quiet NaN with a zero payload.
pub const DEFAULT_NAN: Extended = Extended {
    sign_exponent: 0xFFFF,
    significand: 0xC000_0000_0000_0000,
};

/// Tests whether a canonical operand is a signalling NaN.
#[inline]
pub fn is_signalling_nan(value: Extended) -> bool {
    <X86 as NanPolicy<Extended>>::is_signalling(value)
}

/// Adds using the x86 policy. See [`crate::Extended::add`] for the operand cases.
#[inline]
pub fn add(a: Extended, b: Extended, rounding: Rounding) -> Computed<Extended> {
    a.add::<X86>(b, rounding).map_exceptions(Exceptions::from)
}

/// Subtracts using the x86 policy. See [`crate::Extended::subtract`] for the operand cases.
#[inline]
pub fn subtract(a: Extended, b: Extended, rounding: Rounding) -> Computed<Extended> {
    a.subtract::<X86>(b, rounding)
        .map_exceptions(Exceptions::from)
}

/// Multiplies using the x86 policy. See [`crate::Extended::multiply`] for the operand cases.
#[inline]
pub fn multiply(a: Extended, b: Extended) -> Computed<Extended> {
    a.multiply::<X86>(b).map_exceptions(Exceptions::from)
}

/// Divides using the x86 policy. See [`crate::Extended::divide`] for the operand cases.
#[inline]
pub fn divide(a: Extended, b: Extended) -> Computed<Extended> {
    a.divide::<X86>(b).map_exceptions(Exceptions::from)
}

/// Takes the square root using the x86 policy. See [`crate::Extended::sqrt`] for the operand cases.
#[inline]
pub fn sqrt(a: Extended) -> Computed<Extended> {
    a.sqrt::<X86>().map_exceptions(Exceptions::from)
}

/// Compares using the x86 policy. See [`crate::Extended::compare`] for the operand cases.
#[inline]
pub fn compare(a: Extended, b: Extended, signalling: bool) -> (Relation, Exceptions) {
    let (relation, flags) = a.compare::<X86>(b, signalling);
    (relation, Exceptions::from(flags))
}

/// Selects and quiets the x87 NaN result. At least one operand must be NaN.
/// A signalling operand raises IE.
#[inline]
pub fn propagate_nan(a: Extended, b: Extended) -> (Extended, Exceptions) {
    let (value, flags) = a.propagate_nan::<X86>(b);
    (value, Exceptions::from(flags))
}

/// Rounds at `precision` on the extended grid with masked exceptions and
/// after-rounding tininess.
#[inline]
pub fn round(
    value: Unrounded<Extended>,
    rounding: Rounding,
    precision: Precision,
) -> Rounded<Extended> {
    value
        .round(rounding, precision, Tininess::AfterRounding)
        .map_exceptions(Exceptions::from)
}

/// Rounds at `precision` with an unbounded exponent. On overflow, subtracts
/// 24,576 from the exponent and raises OE. On a tiny result, adds 24,576 and
/// raises UE, even if exact. If the exponent remains out of range, returns
/// signed infinity or signed zero and raises PE. Inexact rounding also raises PE.
///
/// Half the smallest normal is exact. Masked rounding delivers a denormal.
/// The unmasked response raises UE and adjusts the exponent.
///
/// ```
/// use softfpu::{Computed, Extended, Precision, Rounding};
/// use softfpu::x86::{Exceptions, extended};
///
/// let min_normal = Extended { sign_exponent: 1, significand: 1 << 63 };
/// let half = Extended { sign_exponent: 0x3ffe, significand: 1 << 63 };
/// let Computed::Unfinished(u) = extended::multiply(min_normal, half) else {
///     panic!("an exact tiny product still needs a range response");
/// };
/// let masked = extended::round(u, Rounding::Nearest, Precision::Extended);
/// let unmasked = extended::round_unmasked(u, Rounding::Nearest, Precision::Extended);
/// assert_eq!((masked.value.exponent(), masked.exceptions), (0, Exceptions::NONE));
/// assert_eq!((unmasked.value.exponent(), unmasked.exceptions), (24_576, Exceptions::UE));
/// ```
#[inline]
pub fn round_unmasked(
    value: Unrounded<Extended>,
    rounding: Rounding,
    precision: Precision,
) -> Rounded<Extended> {
    let (negative, exponent, significand, extra) = value.parts();
    let parts = adjusted(negative, exponent, significand, extra, rounding, precision);
    let (overflow, underflow, inexact) = parts.flags;
    Rounded {
        value: Extended {
            sign_exponent: u16::from(negative) << 15 | parts.field,
            significand: parts.significand,
        },
        exceptions: Exceptions::OE.when(overflow)
            | Exceptions::UE.when(underflow)
            | Exceptions::PE.when(inexact),
        rounded_up: parts.rounded_up,
        tiny: parts.tiny,
    }
}

macro_rules! to_integer {
    ($convert:ident, $integer:ty) => {
        /// Rounds to the destination integer width. NaN, infinity or an out-of-range
        /// rounded value returns the most negative integer with IE alone.
        #[inline]
        pub fn $convert(a: Extended, rounding: Rounding) -> Rounded<$integer> {
            indefinite(a.$convert(rounding), <$integer>::MIN)
        }
    };
}

to_integer!(to_i16, i16);
to_integer!(to_i32, i32);
to_integer!(to_i64, i64);

/// Rounds to an integral extended value under the x86 NaN policy.
/// A zero result retains its sign. Precision control does not apply.
#[inline]
pub fn round_to_integral(a: Extended, rounding: Rounding) -> Rounded<Extended> {
    a.round_to_integral::<X86>(rounding)
        .map_exceptions(Exceptions::from)
}

/// Widens binary32 exactly. A signalling NaN is quieted and raises IE.
#[inline]
pub fn from_single(value: Single) -> (Extended, Exceptions) {
    let (converted, flags) = Extended::from_single::<X86>(value);
    (converted, Exceptions::from(flags))
}

/// Widens binary64 exactly. A signalling NaN is quieted and raises IE.
#[inline]
pub fn from_double(value: Double) -> (Extended, Exceptions) {
    let (converted, flags) = Extended::from_double::<X86>(value);
    (converted, Exceptions::from(flags))
}

/// Narrows to binary32 with the x86 NaN policy. Finite nonzero inputs return
/// an intermediate for the destination rounding.
#[inline]
pub fn to_single(a: Extended) -> Computed<Single> {
    a.to_single::<X86>().map_exceptions(Exceptions::from)
}

/// Narrows to binary64 with the x86 NaN policy. Finite nonzero inputs return
/// an intermediate for the destination rounding.
#[inline]
pub fn to_double(a: Extended) -> Computed<Double> {
    a.to_double::<X86>().map_exceptions(Exceptions::from)
}

/// Scales `a` by 2 to the power of `b` truncated toward zero, as FSCALE does.
/// NaNs propagate. An infinite `b` gives zero or infinity with the sign of
/// `a`, except that infinity scaled by −∞ and zero scaled by +∞ raise IE. A
/// finite `b` leaves zero and infinity unchanged, and a zero `b` leaves any
/// finite `a` unchanged, so a denormal `a` raises no underflow. Otherwise a
/// finite nonzero `a` returns the exact scaled value for rounding at full
/// precision, including for a fractional `b` that truncates to zero.
#[inline]
pub fn scale(a: Extended, b: Extended) -> Computed<Extended> {
    if a.is_nan() || b.is_nan() {
        let (value, raised) = propagate_nan(a, b);
        return Computed::Finished(value, raised);
    }
    if b.is_infinity() {
        let value = match (b.negative(), a.is_infinity(), a.is_zero()) {
            (true, true, _) | (false, _, true) => {
                return Computed::Finished(DEFAULT_NAN, Exceptions::IE);
            }
            (true, false, _) => Extended::zero(a.negative()),
            (false, _, false) => Extended::infinity(a.negative()),
        };
        return Computed::Finished(value, Exceptions::NONE);
    }
    if a.is_infinity() || a.is_zero() || b.is_zero() {
        return Computed::Finished(a, Exceptions::NONE);
    }
    // A scale of 2^17 exceeds the unmasked-response range for any finite
    // nonzero `a`.
    const HELD: i32 = 1 << 17;
    let count = match b.exponent() - Extended::BIAS {
        ..0 => 0,
        e @ 0..=16 => (b.significand >> (63 - e)) as i32,
        _ => HELD,
    };
    let count = if b.negative() { -count } else { count };
    let (exponent, significand) = a.normalized().expect("a finite nonzero value");
    Computed::Unfinished(Unrounded::new(
        a.negative(),
        exponent - Extended::BIAS + count,
        significand,
    ))
}

/// Splits `a` into its exponent and significand, as FXTRACT does. Returns the
/// unbiased exponent as a value, then the significand with the sign of `a` and
/// an unbiased exponent of zero. A NaN propagates to both results. Zero returns
/// −∞ and `a` with ZE. Infinity returns +∞ and `a`.
#[inline]
pub fn extract(a: Extended) -> (Extended, Extended, Exceptions) {
    if a.is_nan() {
        let (nan, raised) = propagate_nan(a, Extended::zero(false));
        return (nan, nan, raised);
    }
    if a.is_zero() {
        return (Extended::infinity(true), a, Exceptions::ZE);
    }
    if a.is_infinity() {
        return (Extended::infinity(false), a, Exceptions::NONE);
    }
    let (exponent, significand) = a.normalized().expect("a finite nonzero value");
    let fraction = Extended {
        sign_exponent: a.sign_exponent & 0x8000 | Extended::BIAS as u16,
        significand,
    };
    let exponent = Extended::from_i64(i64::from(exponent - Extended::BIAS));
    (exponent, fraction, Exceptions::NONE)
}

/// The progress of a partial remainder.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reduction {
    /// The reduction finished. Holds the low 64 bits of the quotient.
    Complete(u64),
    /// The exponents were 64 or more apart, and the result needs another step.
    Partial,
}

/// Returns the partial remainder of `a` by `b` with the quotient truncated
/// toward zero, as FPREM does. See [`remainder_nearest`] for the operand cases.
#[inline]
pub fn remainder(a: Extended, b: Extended) -> (Computed<Extended>, Option<Reduction>) {
    reduce(a, b, false)
}

/// Returns the partial remainder of `a` by `b` with the quotient rounded to
/// nearest, ties to even, as FPREM1 does.
///
/// NaNs propagate and return no reduction. An infinite `a` or a zero `b` raises
/// IE and returns no reduction. A zero `a` or an infinite `b` returns `a` with a
/// complete reduction and a zero quotient. Otherwise the remainder is exact. When
/// the normalized exponent of `a` exceeds that of `b` by 64 or more, the
/// reduction is partial (doc/division.md#partial-remainders). A zero remainder
/// keeps the sign of `a`.
#[inline]
pub fn remainder_nearest(a: Extended, b: Extended) -> (Computed<Extended>, Option<Reduction>) {
    reduce(a, b, true)
}

// Reduces `a` by `b` (doc/division.md#partial-remainders). With `nearest`, a
// complete reduction rounds the quotient to nearest with ties to even.
fn reduce(a: Extended, b: Extended, nearest: bool) -> (Computed<Extended>, Option<Reduction>) {
    if a.is_nan() || b.is_nan() {
        let (value, raised) = propagate_nan(a, b);
        return (Computed::Finished(value, raised), None);
    }
    if a.is_infinity() || b.is_zero() {
        return (Computed::Finished(DEFAULT_NAN, Exceptions::IE), None);
    }
    if a.is_zero() || b.is_infinity() {
        return (
            Computed::Finished(a, Exceptions::NONE),
            Some(Reduction::Complete(0)),
        );
    }
    let nonzero = |x: Extended| x.normalized().expect("a finite nonzero value");
    let ((ea, ma), (eb, mb)) = (nonzero(a), nonzero(b));
    let difference = ea - eb;
    let unrounded = |negative, exponent, significand| {
        Computed::Unfinished(Unrounded::new(
            negative,
            exponent - Extended::BIAS,
            significand,
        ))
    };
    if difference < -1 {
        return (
            unrounded(a.negative(), ea, ma),
            Some(Reduction::Complete(0)),
        );
    }
    let complete = difference < 64;
    let step = if complete {
        difference
    } else {
        difference & 31 | 32
    };
    // Align a and b × 2^(difference − step) for integer division. The extra
    // bit allows step = −1 without discarding a significand bit.
    let x = u128::from(ma) << (step + 1);
    let y = u128::from(mb) << 1;
    let (mut quotient, mut rest, mut negative) = (x / y, x % y, a.negative());
    if nearest && complete && (2 * rest > y || 2 * rest == y && quotient & 1 == 1) {
        (quotient, rest, negative) = (quotient + 1, y - rest, !negative);
    }
    let reduction = if complete {
        Reduction::Complete(quotient as u64)
    } else {
        Reduction::Partial
    };
    if rest == 0 {
        let zero = Computed::Finished(Extended::zero(a.negative()), Exceptions::NONE);
        return (zero, Some(reduction));
    }
    let length = 128 - rest.leading_zeros() as i32;
    let significand = ((rest << rest.leading_zeros()) >> 64) as u64;
    let exponent = eb + (difference - step) + length - 65;
    (unrounded(negative, exponent, significand), Some(reduction))
}

/// Decodes 18 packed decimal digits, as FBLD does. The low nibble of byte 0
/// holds the least significant digit. Bit 7 of byte 9 supplies the sign,
/// including for zero.
#[inline]
pub fn from_bcd(bytes: [u8; 10]) -> Extended {
    let magnitude = bytes[..BCD_DIGIT_BYTES].iter().rev().fold(0u64, |v, &b| {
        v * 100 + u64::from(b >> 4) * 10 + u64::from(b & 0xf)
    });
    let value = Extended::from_i64(magnitude as i64);
    Extended {
        sign_exponent: value.sign_exponent | u16::from(bytes[BCD_DIGIT_BYTES] & 0x80) << 8,
        ..value
    }
}

/// Rounds `a` to an integer and packs it as 18 decimal digits, as FBSTP does.
/// The sign bit keeps the sign of the rounded value, including for zero. NaN,
/// infinity or a rounded magnitude above 18 digits returns the decimal
/// indefinite with IE alone.
#[inline]
pub fn to_bcd(a: Extended, rounding: Rounding) -> Rounded<[u8; 10]> {
    let invalid = Rounded::exact(BCD_INDEFINITE, Exceptions::IE);
    if a.exponent() == i32::from(Extended::EXPONENT_MASK) {
        return invalid;
    }
    let r = round_to_integral(a, rounding);
    let unbiased = r.value.exponent() - Extended::BIAS;
    let magnitude = match unbiased {
        ..0 => 0,
        0..=63 => r.value.significand >> (63 - unbiased),
        _ => return invalid,
    };
    if magnitude > BCD_MAX {
        return invalid;
    }
    r.map(|v| {
        let mut bytes = [0u8; 10];
        let mut rest = magnitude;
        for b in &mut bytes[..BCD_DIGIT_BYTES] {
            *b = (rest % 10) as u8 | ((rest / 10 % 10) as u8) << 4;
            rest /= 100;
        }
        bytes[BCD_DIGIT_BYTES] = u8::from(v.negative()) << 7;
        bytes
    })
}

// Packed decimal: 18 digits, two per byte below the sign byte.
const BCD_DIGIT_BYTES: usize = 9;
const BCD_MAX: u64 = 10u64.pow(18) - 1;
// The decimal indefinite that a failed packed-decimal store writes.
const BCD_INDEFINITE: [u8; 10] = [0, 0, 0, 0, 0, 0, 0, 0xC0, 0xFF, 0xFF];

// The exponent adjustment of the x87 unmasked overflow and underflow
// responses (doc/rounding.md#unmasked-range-responses).
const ADJUSTMENT: i32 = 24_576;

// Computes the x87 register response to an unmasked overflow or underflow
// (doc/rounding.md#unmasked-range-responses). It
// reports the flags as (overflow, underflow, inexact), and the facade names
// them.
#[inline]
fn adjusted(
    negative: bool,
    exponent: i32,
    significand: u64,
    extra: u64,
    rounding: Rounding,
    precision: Precision,
) -> round::ExtendedParts<(bool, bool, bool)> {
    let (exponent, significand, inexact, up) = round::unbounded(
        negative,
        exponent,
        significand,
        extra,
        rounding,
        precision.discarded(),
    );
    let overflow = exponent > Extended::MAX_EXPONENT;
    let tiny = exponent < Extended::MIN_EXPONENT;
    let adjusted = if overflow {
        exponent - ADJUSTMENT
    } else if tiny {
        exponent + ADJUSTMENT
    } else {
        exponent
    };
    if adjusted > Extended::MAX_EXPONENT {
        round::ExtendedParts {
            field: Extended::EXPONENT_MASK,
            significand: 1 << 63,
            flags: (overflow, tiny, true),
            rounded_up: true,
            tiny,
        }
    } else if adjusted < Extended::MIN_EXPONENT {
        round::ExtendedParts {
            field: 0,
            significand: 0,
            flags: (overflow, tiny, true),
            rounded_up: false,
            tiny,
        }
    } else {
        round::ExtendedParts {
            field: (adjusted + Extended::BIAS) as u16,
            significand,
            flags: (overflow, tiny, inexact),
            rounded_up: up,
            tiny,
        }
    }
}

/// The class that FXAM reports for a register that holds a value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Class {
    /// An unnormal, a pseudo-zero, a pseudo-infinity or a pseudo-NaN: any
    /// encoding with a clear integer bit and a nonzero exponent field. FXAM
    /// reports the class and raises no exception. Arithmetic on such an operand
    /// raises invalid operation, which the instruction caller applies.
    Unsupported,
    /// An infinity-exponent encoding with a set integer bit and a nonzero
    /// fraction, signalling or quiet.
    Nan,
    /// A normal number.
    Normal,
    /// A true infinity.
    Infinity,
    /// A signed zero.
    Zero,
    /// A denormal or a pseudo-denormal.
    Denormal,
}

impl Class {
    /// Returns the FXAM condition codes as bits: C3 is bit 2, C2 is bit 1 and C0
    /// is bit 0. C1 holds the sign, and the caller sets it from
    /// [`Extended::negative`]. An empty register reports C3 and C0 and has no
    /// class here, because only the caller sees the tag word.
    #[inline]
    pub fn codes(self) -> u8 {
        match self {
            Class::Unsupported => 0b000,
            Class::Nan => 0b001,
            Class::Normal => 0b010,
            Class::Infinity => 0b011,
            Class::Zero => 0b100,
            Class::Denormal => 0b110,
        }
    }
}

/// Classifies an encoding as FXAM does, including the noncanonical encodings.
#[inline]
pub fn classify(a: Extended) -> Class {
    let integer = a.significand >> 63 != 0;
    match (a.exponent(), integer) {
        (0, _) if a.significand == 0 => Class::Zero,
        (0, _) => Class::Denormal,
        (_, false) => Class::Unsupported,
        (e, true) if e == i32::from(Extended::EXPONENT_MASK) => {
            if a.significand << 1 == 0 {
                Class::Infinity
            } else {
                Class::Nan
            }
        }
        _ => Class::Normal,
    }
}

/// Returns the condition codes that FCOM, FUCOM and FTST set for a relation: C3
/// is bit 2, C2 is bit 1 and C0 is bit 0.
#[inline]
pub fn relation_codes(relation: Relation) -> u8 {
    match relation {
        Relation::Greater => 0b000,
        Relation::Less => 0b001,
        Relation::Equal => 0b100,
        Relation::Unordered => 0b111,
    }
}

/// Clears the sign, as FABS does. The instruction raises no exception for a NaN
/// and keeps its payload.
#[inline]
pub fn abs(a: Extended) -> Extended {
    Extended {
        sign_exponent: a.sign_exponent & 0x7FFF,
        ..a
    }
}

/// Flips the sign, as FCHS does. The instruction raises no exception for a NaN
/// and keeps its payload.
#[inline]
pub fn negate(a: Extended) -> Extended {
    Extended {
        sign_exponent: a.sign_exponent ^ 0x8000,
        ..a
    }
}

/// The constants that FLD1, FLDL2T, FLDL2E, FLDPI, FLDLG2, FLDLN2 and FLDZ load.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Constant {
    /// 1 (FLD1).
    One,
    /// log2(10) (FLDL2T).
    Log2Ten,
    /// log2(e) (FLDL2E).
    Log2E,
    /// π (FLDPI).
    Pi,
    /// log10(2) (FLDLG2).
    Log10Two,
    /// ln(2) (FLDLN2).
    LnTwo,
    /// +0 (FLDZ).
    Zero,
}

/// Returns a constant rounded in the given direction. The transcendental
/// constants are irrational, so the load is inexact, yet it raises no exception.
/// A host x87 rounds toward zero and downward to the truncated significand and
/// upward to the next one. Round-to-nearest picks the closer of the two:
/// log2(10) rounds down and the other four round up.
///
/// The truncated significands and the nearest-direction choices were read from
/// a host x87 for each of the four rounding controls.
#[inline]
pub fn constant(which: Constant, rounding: Rounding) -> Extended {
    // The biased exponent, the truncated significand, and whether the nearest
    // value is the larger neighbor. The exact constants return before this match.
    let (exponent, down, nearest_up): (u16, u64, bool) = match which {
        Constant::One => {
            return Extended {
                sign_exponent: 0x3FFF,
                significand: 1 << 63,
            };
        }
        Constant::Zero => {
            return Extended {
                sign_exponent: 0,
                significand: 0,
            };
        }
        Constant::Log2Ten => (0x4000, 0xD49A_784B_CD1B_8AFE, false),
        Constant::Log2E => (0x3FFF, 0xB8AA_3B29_5C17_F0BB, true),
        Constant::Pi => (0x4000, 0xC90F_DAA2_2168_C234, true),
        Constant::Log10Two => (0x3FFD, 0x9A20_9A84_FBCF_F798, true),
        Constant::LnTwo => (0x3FFE, 0xB172_17F7_D1CF_79AB, true),
    };
    let up = match rounding {
        Rounding::Up => true,
        Rounding::Down | Rounding::TowardZero => false,
        Rounding::Nearest => nearest_up,
    };
    Extended {
        sign_exponent: exponent,
        significand: down + u64::from(up),
    }
}
