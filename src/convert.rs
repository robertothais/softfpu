// Integer and format conversions (doc/conversions.md).

use crate::cold::Return;
use crate::format::{Class, Format};
use crate::nan::{self, NanPolicy};
use crate::result::unfinished;
use crate::round;
use crate::{Computed, Double, Extended, Flags, Rounded, Rounding, Single};

/// Failure of a rounded conversion to a signed integer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InvalidConversion {
    /// The operand is NaN.
    Nan,
    /// The operand is positive infinity or rounds above the destination maximum.
    PositiveOverflow,
    /// The operand is negative infinity or rounds below the destination minimum.
    NegativeOverflow,
}

macro_rules! to_integer_methods {
    ($($name:ident => $signed:ty),+ $(,)?) => {
        $(
            /// Rounds to a signed integer, then checks the destination range. Returns
            /// [`crate::InvalidConversion`] for NaN, infinity or an out-of-range rounded
            /// value. On success, inexact records a discarded nonzero fraction.
            #[inline]
            pub fn $name(self, rounding: Rounding) -> Result<Rounded<$signed>, InvalidConversion> {
                to_integer(self, rounding, <$signed>::BITS).map(|r| r.map(|value| value as $signed))
            }
        )+
        /// Rounds to a signed integer, then checks the destination range. Returns
        /// [`crate::InvalidConversion`] for NaN, infinity or an out-of-range rounded
        /// value. On success, inexact records a discarded nonzero fraction.
        #[inline]
        pub fn to_i64(self, rounding: Rounding) -> Result<Rounded<i64>, InvalidConversion> {
            to_integer(self, rounding, 64)
        }
    };
}

macro_rules! from_i64 {
    () => {
        /// Converts an i64 to this format. Zero finishes as +0. Nonzero inputs
        /// return an exact intermediate to round at the destination precision.
        #[inline]
        pub fn from_i64(value: i64) -> Computed<Self> {
            binary_from_i64(value)
        }
    };
}

macro_rules! widen_from {
    ($name:ident, $source:ty) => {
        /// Widens exactly, preserving the sign of zeros and infinities. For NaNs,
        /// the source policy exports the payload and the destination policy imports it.
        pub fn $name<N: NanPolicy<Self> + NanPolicy<$source>>(value: $source) -> (Self, Flags) {
            widen::<$source, Self, N>(value)
        }
    };
}

macro_rules! narrow_to {
    ($name:ident, $destination:ty) => {
        /// Narrows a finite nonzero operand through an exact intermediate. Returns a
        /// finished signed zero, signed infinity or policy-converted NaN for other inputs.
        pub fn $name<N: NanPolicy<Self> + NanPolicy<$destination>>(self) -> Computed<$destination> {
            narrow::<Self, $destination, N>(self)
        }
    };
}

impl Single {
    to_integer_methods!(to_i32 => i32);

    /// Converts an i32 to binary32. Zero finishes as +0. Nonzero inputs return
    /// an exact intermediate to round at binary32 precision.
    #[inline]
    pub fn from_i32(value: i32) -> Computed<Single> {
        if value == 0 {
            return Computed::Finished(Single(0), Flags::NONE);
        }
        let magnitude = value.unsigned_abs();
        let shift = magnitude.leading_zeros();
        unfinished(
            value < 0,
            31 - shift as i32,
            u64::from(magnitude << shift) << 32,
            0,
        )
    }

    from_i64!();
}

impl Double {
    to_integer_methods!(to_i32 => i32);

    /// Converts an i32 exactly to binary64.
    #[inline]
    pub fn from_i32(value: i32) -> Double {
        if value == 0 {
            return Double(0);
        }
        let magnitude = value.unsigned_abs();
        let shift = magnitude.leading_zeros();
        // The leading bit, at bit 52 of the second term, adds one to the field.
        let bits = (u64::from(1022 + 31 - shift) << 52) + (u64::from(magnitude << shift) << 21);
        Double(u64::from(value < 0) << 63 | bits)
    }

    from_i64!();

    widen_from!(from_single, Single);

    narrow_to!(to_single, Single);
}

impl Extended {
    to_integer_methods!(to_i16 => i16, to_i32 => i32);

    /// Converts a signed 64-bit integer exactly.
    #[inline]
    pub fn from_i64(value: i64) -> Extended {
        if value == 0 {
            return Extended::zero(false);
        }
        let magnitude = value.unsigned_abs();
        let shift = magnitude.leading_zeros();
        Extended {
            sign_exponent: u16::from(value < 0) << 15 | (Extended::BIAS as u32 + 63 - shift) as u16,
            significand: magnitude << shift,
        }
    }

    /// Rounds to an integral extended value without applying precision control.
    /// Preserves zero signs and infinities. A NaN uses [`crate::nan::NanPolicy::quiet`].
    /// Sets inexact if rounding changes a finite value.
    pub fn round_to_integral<N: nan::NanPolicy<Extended>>(
        self,
        rounding: Rounding,
    ) -> Rounded<Extended> {
        round_to_integral::<N>(self, rounding)
    }

    widen_from!(from_single, Single);

    widen_from!(from_double, Double);

    narrow_to!(to_single, Single);

    narrow_to!(to_double, Double);
}

// Conversions to integers (doc/conversions.md#conversion-to-a-signed-integer).

// Rounds the magnitude significand * 2^(exponent - 63), for exponent <= 63,
// to an integer. Returns the integer, whether it is inexact, and whether it
// was rounded up. For exponent < 63 the integer is at most 2^63. At exponent 63
// it is the significand, which can be any value up to u64::MAX.
// Without the hint, its callers leave it out of line.
#[inline]
fn integral(
    significand: u64,
    exponent: i32,
    rounding: Rounding,
    negative: bool,
) -> (u64, bool, bool) {
    // The number of significand bits below the units place.
    let fraction_bits = 63i32.wrapping_sub(exponent) as u32;
    if fraction_bits == 0 {
        (significand, false, false)
    } else {
        round::units(significand, 0, 0, fraction_bits, rounding, negative)
    }
}

fn overflow(negative: bool) -> InvalidConversion {
    if negative {
        InvalidConversion::NegativeOverflow
    } else {
        InvalidConversion::PositiveOverflow
    }
}

// Converts a finite nonzero value to a signed integer of `bits` bits, which
// is 16, 32 or 64.
// Forced in Wasm, where the hint alone leaves it out of line; natively, forcing
// it leaves `to_integer` out of line.
#[cfg_attr(target_arch = "wasm32", inline(always))]
#[cfg_attr(not(target_arch = "wasm32"), inline)]
fn finite_to_integer(
    negative: bool,
    exponent: i32,
    significand: u64,
    rounding: Rounding,
    bits: u32,
) -> Result<Rounded<i64>, InvalidConversion> {
    // At 2^bits or more nothing rounds into range.
    if exponent >= bits as i32 {
        return Err(overflow(negative));
    }
    let (magnitude, inexact, up) = integral(significand, exponent, rounding, negative);
    // The range is checked after rounding. The limit is 2^(bits-1) - 1, or
    // 2^(bits-1) for a negative value.
    let limit = (1u64 << (bits - 1)) - u64::from(!negative);
    if magnitude > limit {
        return Err(overflow(negative));
    }
    let value = if negative {
        (magnitude as i64).wrapping_neg()
    } else {
        magnitude as i64
    };
    Ok(Rounded {
        value,
        flags: Flags::INEXACT.when(inexact),
        rounded_up: up,
        tiny: false,
    })
}

// Without the hint, its callers leave it out of line.
#[inline]
fn to_integer<T: Format>(
    x: T,
    rounding: Rounding,
    bits: u32,
) -> Result<Rounded<i64>, InvalidConversion> {
    if x.is_normal() {
        let (negative, exponent, significand) = x.normal();
        return finite_to_integer(negative, exponent, significand, rounding, bits);
    }
    // The slow path returns its answer in one word. Bits 0 and 1 select Ok,
    // NaN, positive overflow or negative overflow. For Ok, bit 2 is inexact
    // and bit 3 is rounded up. The top half holds the value, which is -1, 0
    // or 1.
    let packed = to_integer_slow(x, rounding, bits);
    match packed & 3 {
        0 => Ok(Rounded {
            value: packed as i64 >> 32,
            flags: Flags::INEXACT.when(packed & 4 != 0),
            rounded_up: packed & 8 != 0,
            tiny: false,
        }),
        1 => Err(InvalidConversion::Nan),
        2 => Err(InvalidConversion::PositiveOverflow),
        _ => Err(InvalidConversion::NegativeOverflow),
    }
}

// Converts a zero, a denormal, an infinity or a NaN. It also takes any
// noncanonical 80-bit encoding, whose result is unspecified.
fn to_integer_slow<T: Format>(x: T, rounding: Rounding, bits: u32) -> u64 {
    let decoded = x.decode();
    match decoded.class {
        Class::Nan => 1,
        Class::Infinity => 2 + u64::from(decoded.negative),
        Class::Zero => 0,
        Class::Finite => match finite_to_integer(
            decoded.negative,
            decoded.exponent,
            decoded.significand,
            rounding,
            bits,
        ) {
            Ok(rounded) => {
                (rounded.value as u64) << 32
                    | u64::from(rounded.flags.contains(Flags::INEXACT)) << 2
                    | u64::from(rounded.rounded_up) << 3
            }
            Err(InvalidConversion::PositiveOverflow) => 2,
            Err(_) => 3,
        },
    }
}

// Conversions from integers (doc/conversions.md#conversion-from-a-signed-integer).

fn binary_from_i64<T: Format>(value: i64) -> Computed<T> {
    if value == 0 {
        return Computed::Finished(T::zero(false), Flags::NONE);
    }
    let magnitude = value.unsigned_abs();
    let shift = magnitude.leading_zeros();
    unfinished(value < 0, 63 - shift as i32, magnitude << shift, 0)
}

// Conversions between formats (doc/conversions.md#conversion-between-formats).

// Widens a value. The conversion is exact for every finite value and for
// infinity.
fn widen<S: Format, T: Format, N: NanPolicy<S> + NanPolicy<T>>(x: S) -> (T, Flags) {
    if x.is_normal() {
        let (negative, exponent, significand) = x.normal();
        return (T::encode(negative, exponent, significand), Flags::NONE);
    }
    widen_slow::<S, T, N>(x)
}

// Cold, so that its callers inline the common path.
#[cold]
fn widen_slow<S: Format, T: Format, N: NanPolicy<S> + NanPolicy<T>>(x: S) -> (T, Flags) {
    let decoded = x.decode();
    match decoded.class {
        Class::Nan => <N as NanPolicy<T>>::import(<N as NanPolicy<S>>::export(x)),
        Class::Zero => (T::zero(decoded.negative), Flags::NONE),
        Class::Infinity => (T::infinity(decoded.negative), Flags::NONE),
        // A denormal of the source is a normal number of the wider format.
        Class::Finite => (
            T::encode(decoded.negative, decoded.exponent, decoded.significand),
            Flags::NONE,
        ),
    }
}

// For a finite, nonzero input, returns an exact intermediate for the caller
// to round in the destination format. For zero, infinity or NaN, returns a
// finished result.
fn narrow<S: Format, T: Format, N: NanPolicy<S> + NanPolicy<T>>(x: S) -> Computed<T> {
    if x.is_normal() {
        let (negative, exponent, significand) = x.normal();
        return unfinished(negative, exponent, significand, 0);
    }
    narrow_slow::<S, T, N>(x).into_computed()
}

// Cold, so that its callers inline the common path.
#[cold]
fn narrow_slow<S: Format, T: Format, N: NanPolicy<S> + NanPolicy<T>>(x: S) -> Return {
    let decoded = x.decode();
    match decoded.class {
        Class::Nan => {
            let (value, flags) = <N as NanPolicy<T>>::import(<N as NanPolicy<S>>::export(x));
            Return::finished(value, flags)
        }
        Class::Zero => Return::finished(T::zero(decoded.negative), Flags::NONE),
        Class::Infinity => Return::finished(T::infinity(decoded.negative), Flags::NONE),
        // A denormal source is normalized so that the range responses see
        // its true exponent.
        Class::Finite => {
            Return::unfinished(decoded.negative, decoded.exponent, decoded.significand, 0)
        }
    }
}

// Rounding to an integral value (doc/conversions.md#rounding-to-an-integral-value).

fn round_to_integral<N: NanPolicy<Extended>>(x: Extended, rounding: Rounding) -> Rounded<Extended> {
    let decoded = x.decode();
    match decoded.class {
        Class::Nan => {
            let (value, flags) = N::quiet(x);
            Rounded::exact(value, flags)
        }
        Class::Zero | Class::Infinity => Rounded::exact(x, Flags::NONE),
        // At 2^63 or more every value is an integer.
        Class::Finite if decoded.exponent >= 63 => Rounded::exact(x, Flags::NONE),
        Class::Finite => {
            let (magnitude, inexact, up) = integral(
                decoded.significand,
                decoded.exponent,
                rounding,
                decoded.negative,
            );
            let value = if magnitude == 0 {
                Extended::zero(decoded.negative)
            } else {
                let shift = magnitude.leading_zeros();
                Extended {
                    sign_exponent: u16::from(decoded.negative) << 15
                        | (Extended::BIAS as u32 + 63 - shift) as u16,
                    significand: magnitude << shift,
                }
            };
            Rounded {
                value,
                flags: Flags::INEXACT.when(inexact),
                rounded_up: up,
                tiny: false,
            }
        }
    }
}
