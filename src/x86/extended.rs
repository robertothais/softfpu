//! x87 arithmetic on canonical 80-bit encodings. These functions use [`super::X86`]
//! and report [`super::Flags`]. Rounding detects tininess after rounding.

use super::{
    Computed, Double, Extended, Flags, Precision, Relation, Rounded, Rounding, Single, Unrounded,
    X86, indefinite,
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

/// A constant that an x87 constant load supplies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Constant {
    /// +1.
    One,
    /// log₂ 10.
    Log2Ten,
    /// log₂ e.
    Log2E,
    /// π.
    Pi,
    /// log₁₀ 2.
    Log10Two,
    /// ln 2.
    Ln2,
    /// +0.
    Zero,
}

impl Constant {
    /// Returns the constant rounded to 64 significant bits under `rounding`,
    /// with inexact for the irrational constants.
    #[inline]
    pub fn rounded(self, rounding: Rounding) -> Rounded<Extended> {
        // The unbiased exponent of the leading bit, and the significand to 128
        // bits with the lowest bit set when further bits are nonzero.
        let (exponent, significand): (i32, u128) = match self {
            Constant::One => (0, 1 << 127),
            Constant::Log2Ten => (1, 0xD49A_784B_CD1B_8AFE_492B_F6FF_4DAF_DB4D),
            Constant::Log2E => (0, 0xB8AA_3B29_5C17_F0BB_BE87_FED0_691D_3E89),
            Constant::Pi => (1, 0xC90F_DAA2_2168_C234_C4C6_628B_80DC_1CD1),
            Constant::Log10Two => (-2, 0x9A20_9A84_FBCF_F798_8F89_59AC_0B7C_9179),
            Constant::Ln2 => (-1, 0xB172_17F7_D1CF_79AB_C9E3_B398_03F2_F6AF),
            Constant::Zero => return Rounded::exact(Extended::zero(false), Flags::NONE),
        };
        round(
            Unrounded::new(false, exponent, significand),
            rounding,
            Precision::Extended,
        )
    }
}

/// Adds using the x86 policy. See [`crate::Extended::add`] for the operand cases.
#[inline]
pub fn add(a: Extended, b: Extended, rounding: Rounding) -> Computed<Extended> {
    a.add::<X86>(b, rounding)
}

/// Subtracts using the x86 policy. See [`crate::Extended::subtract`] for the operand cases.
#[inline]
pub fn subtract(a: Extended, b: Extended, rounding: Rounding) -> Computed<Extended> {
    a.subtract::<X86>(b, rounding)
}

/// Multiplies using the x86 policy. See [`crate::Extended::multiply`] for the operand cases.
#[inline]
pub fn multiply(a: Extended, b: Extended) -> Computed<Extended> {
    a.multiply::<X86>(b)
}

/// Divides using the x86 policy. See [`crate::Extended::divide`] for the operand cases.
#[inline]
pub fn divide(a: Extended, b: Extended) -> Computed<Extended> {
    a.divide::<X86>(b)
}

/// Takes the square root using the x86 policy. See [`crate::Extended::sqrt`] for the operand cases.
#[inline]
pub fn sqrt(a: Extended) -> Computed<Extended> {
    a.sqrt::<X86>()
}

/// Compares using the x86 policy. See [`crate::Extended::compare`] for the operand cases.
#[inline]
pub fn compare(a: Extended, b: Extended, signalling: bool) -> (Relation, Flags) {
    a.compare::<X86>(b, signalling)
}

/// Selects and quiets the x87 NaN result. At least one operand must be NaN.
/// A signalling operand raises invalid.
#[inline]
pub fn propagate_nan(a: Extended, b: Extended) -> (Extended, Flags) {
    a.propagate_nan::<X86>(b)
}

/// Rounds at `precision` on the extended grid with masked exceptions and
/// after-rounding tininess.
#[inline]
pub fn round(
    value: Unrounded<Extended>,
    rounding: Rounding,
    precision: Precision,
) -> Rounded<Extended> {
    value.round(rounding, precision, Tininess::AfterRounding)
}

/// Rounds at `precision` with an unbounded exponent. On overflow, subtracts
/// 24,576 from the exponent and raises overflow. On a tiny result, adds 24,576
/// and raises underflow, even if exact. If the exponent remains out of range,
/// returns signed infinity or signed zero and raises inexact. Inexact rounding
/// also raises inexact.
///
/// Half the smallest normal is exact. Masked rounding delivers a denormal.
/// The unmasked response raises underflow and adjusts the exponent.
///
/// ```
/// use softfpu::{Computed, Extended, Precision, Rounding};
/// use softfpu::x86::{Flags, extended};
///
/// let min_normal = Extended { sign_exponent: 1, significand: 1 << 63 };
/// let half = Extended { sign_exponent: 0x3ffe, significand: 1 << 63 };
/// let Computed::Unfinished(u) = extended::multiply(min_normal, half) else {
///     panic!("an exact tiny product still needs a range response");
/// };
/// let masked = extended::round(u, Rounding::Nearest, Precision::Extended);
/// let unmasked = extended::round_unmasked(u, Rounding::Nearest, Precision::Extended);
/// assert_eq!((masked.value.exponent(), masked.flags), (0, Flags::NONE));
/// assert_eq!((unmasked.value.exponent(), unmasked.flags), (24_576, Flags::UNDERFLOW));
/// ```
#[inline]
pub fn round_unmasked(
    value: Unrounded<Extended>,
    rounding: Rounding,
    precision: Precision,
) -> Rounded<Extended> {
    let (negative, exponent, significand, extra) = value.parts();
    let parts = adjusted(negative, exponent, significand, extra, rounding, precision);
    Rounded {
        value: Extended {
            sign_exponent: u16::from(negative) << 15 | parts.field,
            significand: parts.significand,
        },
        flags: parts.flags,
        rounded_up: parts.rounded_up,
        tiny: parts.tiny,
    }
}

macro_rules! to_integer {
    ($convert:ident, $integer:ty) => {
        /// Rounds to the destination integer width. NaN, infinity or an out-of-range
        /// rounded value returns the most negative integer with invalid alone.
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
}

/// Widens binary32 exactly. A signalling NaN is quieted and raises invalid.
#[inline]
pub fn from_single(value: Single) -> (Extended, Flags) {
    Extended::from_single::<X86>(value)
}

/// Widens binary64 exactly. A signalling NaN is quieted and raises invalid.
#[inline]
pub fn from_double(value: Double) -> (Extended, Flags) {
    Extended::from_double::<X86>(value)
}

/// Re-encodes binary32 exactly and raises nothing. Unlike [`from_single`], it
/// applies no operation, so a signalling NaN stays signalling and an
/// operation that reads the result raises invalid.
#[inline]
pub fn widen_single(value: Single) -> Extended {
    let (converted, flags) = from_single(value);
    unquieted(converted, flags)
}

/// Re-encodes binary64 exactly and raises nothing. Unlike [`from_double`], it
/// applies no operation, so a signalling NaN stays signalling and an
/// operation that reads the result raises invalid.
#[inline]
pub fn widen_double(value: Double) -> Extended {
    let (converted, flags) = from_double(value);
    unquieted(converted, flags)
}

// Clears the quiet bit, significand bit 62, of a converted NaN whose
// conversion raised invalid, which only a signalling source does.
fn unquieted(converted: Extended, flags: Flags) -> Extended {
    let signalling = flags.contains(Flags::INVALID);
    Extended {
        significand: converted.significand & !(u64::from(signalling) << 62),
        ..converted
    }
}

/// Narrows to binary32 with the x86 NaN policy. Finite nonzero inputs return
/// an intermediate for the destination rounding.
#[inline]
pub fn to_single(a: Extended) -> Computed<Single> {
    a.to_single::<X86>()
}

/// Narrows to binary64 with the x86 NaN policy. Finite nonzero inputs return
/// an intermediate for the destination rounding.
#[inline]
pub fn to_double(a: Extended) -> Computed<Double> {
    a.to_double::<X86>()
}

/// Scales `a` by 2 to the power of `b` truncated toward zero, as FSCALE does.
/// NaNs propagate. An infinite `b` gives zero or infinity with the sign of
/// `a`, except that infinity scaled by −∞ and zero scaled by +∞ raise invalid. A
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
                return Computed::Finished(DEFAULT_NAN, Flags::INVALID);
            }
            (true, false, _) => Extended::zero(a.negative()),
            (false, _, false) => Extended::infinity(a.negative()),
        };
        return Computed::Finished(value, Flags::NONE);
    }
    if a.is_infinity() || a.is_zero() || b.is_zero() {
        return Computed::Finished(a, Flags::NONE);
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
    Computed::Unfinished(Unrounded::from_words(
        a.negative(),
        exponent - Extended::BIAS + count,
        significand,
        0,
    ))
}

/// Splits `a` into its exponent and significand, as FXTRACT does. Returns the
/// unbiased exponent as a value, then the significand with the sign of `a` and
/// an unbiased exponent of zero. A NaN propagates to both results. Zero returns
/// −∞ and `a` with divide-by-zero. Infinity returns +∞ and `a`.
#[inline]
pub fn extract(a: Extended) -> (Extended, Extended, Flags) {
    if a.is_nan() {
        let (nan, raised) = propagate_nan(a, Extended::zero(false));
        return (nan, nan, raised);
    }
    if a.is_zero() {
        return (Extended::infinity(true), a, Flags::DIVIDE_BY_ZERO);
    }
    if a.is_infinity() {
        return (Extended::infinity(false), a, Flags::NONE);
    }
    let (exponent, significand) = a.normalized().expect("a finite nonzero value");
    let fraction = Extended {
        sign_exponent: a.sign_exponent & 0x8000 | Extended::BIAS as u16,
        significand,
    };
    let exponent = Extended::from_i64(i64::from(exponent - Extended::BIAS));
    (exponent, fraction, Flags::NONE)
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
/// invalid and returns no reduction. A zero `a` or an infinite `b` returns `a` with a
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
        return (Computed::Finished(DEFAULT_NAN, Flags::INVALID), None);
    }
    if a.is_zero() || b.is_infinity() {
        return (
            Computed::Finished(a, Flags::NONE),
            Some(Reduction::Complete(0)),
        );
    }
    let nonzero = |x: Extended| x.normalized().expect("a finite nonzero value");
    let ((ea, ma), (eb, mb)) = (nonzero(a), nonzero(b));
    let difference = ea - eb;
    let unrounded = |negative, exponent, significand| {
        Computed::Unfinished(Unrounded::from_words(
            negative,
            exponent - Extended::BIAS,
            significand,
            0,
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
        let zero = Computed::Finished(Extended::zero(a.negative()), Flags::NONE);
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
/// indefinite with invalid alone.
#[inline]
pub fn to_bcd(a: Extended, rounding: Rounding) -> Rounded<[u8; 10]> {
    let invalid = Rounded::exact(BCD_INDEFINITE, Flags::INVALID);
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
/// The packed-decimal indefinite that a failed packed-decimal store writes.
pub const BCD_INDEFINITE: [u8; 10] = [0, 0, 0, 0, 0, 0, 0, 0xC0, 0xFF, 0xFF];

// The exponent adjustment of the x87 unmasked overflow and underflow
// responses (doc/rounding.md#unmasked-range-responses).
const ADJUSTMENT: i32 = 24_576;

// Computes the x87 register response to an unmasked overflow or underflow
// (doc/rounding.md#unmasked-range-responses).
// Without the hint, its callers leave it out of line.
#[inline]
fn adjusted(
    negative: bool,
    exponent: i32,
    significand: u64,
    extra: u64,
    rounding: Rounding,
    precision: Precision,
) -> round::ExtendedParts {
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
    let range = Flags::OVERFLOW.when(overflow) | Flags::UNDERFLOW.when(tiny);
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
            flags: range | Flags::INEXACT,
            rounded_up: true,
            tiny,
        }
    } else if adjusted < Extended::MIN_EXPONENT {
        round::ExtendedParts {
            field: 0,
            significand: 0,
            flags: range | Flags::INEXACT,
            rounded_up: false,
            tiny,
        }
    } else {
        round::ExtendedParts {
            field: (adjusted + Extended::BIAS) as u16,
            significand,
            flags: range | Flags::INEXACT.when(inexact),
            rounded_up: up,
            tiny,
        }
    }
}
