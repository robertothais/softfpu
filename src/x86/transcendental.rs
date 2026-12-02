//! x87 transcendental functions on supported extended encodings. The caller
//! handles unsupported operands and denormal-operand exceptions. NaNs propagate
//! under the [`super::X86`] policy. Invalid operations return the default NaN with
//! invalid.
//!
//! Settle an unfinished kernel result with this module's [`round`] or
//! [`round_unmasked`]. Both use full extended precision and raise inexact for
//! every unfinished result.
//! The four trigonometric functions return `None` for finite arguments outside
//! the hardware reduction range.
//!
//! ```
//! use softfpu::x86::{Flags, Extended, Rounding, transcendental};
//!
//! let cosine = |x| transcendental::cos(x).unwrap()
//!     .settle(|v| transcendental::round(v, Rounding::Nearest));
//! let zero = cosine(Extended::from_i64(0));
//! let tiny = cosine(Extended { sign_exponent: 0x3fba, significand: 1 << 63 }); // 2^-69
//! assert_eq!(zero.value, Extended::from_i64(1));
//! assert_eq!(tiny.value, zero.value);
//! assert_eq!(zero.flags, Flags::NONE);
//! assert_eq!(tiny.flags, Flags::INEXACT);
//! ```

mod arctangent;
mod dyadic;
mod exponential;
mod logarithm;
mod polynomial;
mod trigonometric;

use dyadic::{Dyadic, Jammed};

use super::extended;
use super::{Computed, Extended, Flags, Precision, Rounded, Rounding};
use crate::Unrounded;

type Result = Computed<Extended>;

const ONE: Extended = Extended {
    sign_exponent: Extended::BIAS as u16,
    significand: 1 << 63,
};

/// Rounds an unrounded kernel result with the masked response. Every such
/// result raises inexact. A result delivered with a zero exponent field also
/// raises underflow, even when it is exact.
#[inline]
pub fn round(value: Unrounded<Extended>, rounding: Rounding) -> Rounded<Extended> {
    let mut rounded = extended::round(value, rounding, Precision::Extended);
    rounded.flags |= Flags::INEXACT;
    if rounded.value.sign_exponent & 0x7FFF == 0 {
        rounded.flags |= Flags::UNDERFLOW;
    }
    rounded
}

/// Rounds an unrounded kernel result with the unmasked response to overflow or
/// underflow. Every such result raises inexact.
#[inline]
pub fn round_unmasked(value: Unrounded<Extended>, rounding: Rounding) -> Rounded<Extended> {
    let mut rounded = extended::round_unmasked(value, rounding, Precision::Extended);
    rounded.flags |= Flags::INEXACT;
    rounded
}

/// Approximates sin(x). Preserves signed zero. Infinity is invalid.
/// Returns `None` for finite `|x| ≥ 2^63`.
#[inline]
pub fn sin(x: Extended) -> Option<Result> {
    Some(match Angle::of(x)? {
        Angle::Invalid(nan) => nan,
        Angle::Zero => exact(x),
        Angle::Tiny(v) => deliver(v.into()),
        Angle::Reducible(v) => deliver(trigonometric::component(v, false)),
    })
}

/// Approximates cos(x). Either signed zero gives one. Infinity is invalid.
/// Returns `None` for finite `|x| ≥ 2^63`.
#[inline]
pub fn cos(x: Extended) -> Option<Result> {
    Some(match Angle::of(x)? {
        Angle::Invalid(nan) => nan,
        Angle::Zero => exact(ONE),
        Angle::Tiny(_) => deliver(Dyadic::ONE.into()),
        Angle::Reducible(v) => deliver(trigonometric::component(v, true)),
    })
}

/// Approximates sine and cosine in that order for the paired instruction.
/// Signed zero gives (x, 1). Infinity is invalid for both results.
/// Returns `None` for finite `|x| ≥ 2^63`.
#[inline]
pub fn sin_cos(x: Extended) -> Option<(Result, Result)> {
    Some(match Angle::of(x)? {
        Angle::Invalid(nan) => (nan, nan),
        Angle::Zero => (exact(x), exact(ONE)),
        Angle::Tiny(v) => (deliver(v.into()), deliver(Dyadic::ONE.into())),
        Angle::Reducible(v) => {
            let (sine, cosine) = trigonometric::pair(v);
            (deliver(sine), deliver(cosine))
        }
    })
}

/// Approximates tan(x). Preserves signed zero. Infinity is invalid.
/// Returns `None` for finite `|x| ≥ 2^63`.
#[inline]
pub fn tan(x: Extended) -> Option<Result> {
    Some(match Angle::of(x)? {
        Angle::Invalid(nan) => nan,
        Angle::Zero => exact(x),
        Angle::Tiny(v) => deliver(v.into()),
        Angle::Reducible(v) => deliver(trigonometric::tangent(v)),
    })
}

/// Approximates `2^x − 1`. Preserves signed zero. At ±1 the result is exact and raises inexact. Negative infinity gives −1 and
/// positive infinity gives itself. For finite `|x| > 1`, returns `x` with inexact.
#[inline]
pub fn exp2m1(x: Extended) -> Result {
    if x.is_nan() {
        return nan(x, x);
    }
    if x.is_zero() {
        return exact(x);
    }
    if x.is_infinity() {
        return exact(if x.negative() { negated(ONE) } else { x });
    }
    let exponent = x.exponent();
    let one = exponent == Extended::BIAS && x.significand == 1 << 63;
    if exponent >= Extended::BIAS && !one {
        return Computed::Finished(x, Flags::INEXACT);
    }
    let v = Dyadic::from_extended(x);
    deliver(if one {
        // 2^1 − 1 = 1 and 2^-1 − 1 = −1/2.
        Dyadic::new(x.negative(), 1, -i32::from(x.negative())).into()
    } else if exponent < Extended::BIAS - 68 {
        exponential::tiny(v)
    } else {
        exponential::evaluate(v)
    })
}

/// Approximates `y × log2(x)`. Negative nonzero `x` is invalid. So are zero `y`
/// at zero or infinite `x`, and infinite `y` at `x = 1`. For zero `x` and
/// nonzero `y`, returns infinity with sign opposite to `y`. Raises divide-by-zero in
/// this case only if `y` is finite.
#[inline]
pub fn y_log2(x: Extended, y: Extended) -> Result {
    if x.is_nan() || y.is_nan() {
        return nan(x, y);
    }
    if x.negative() && !x.is_zero() {
        return invalid();
    }
    if x.is_zero() {
        return if y.is_zero() {
            invalid()
        } else {
            Computed::Finished(
                Extended::infinity(!y.negative()),
                Flags::DIVIDE_BY_ZERO.when(!y.is_infinity()),
            )
        };
    }
    if x.is_infinity() {
        return if y.is_zero() {
            invalid()
        } else {
            exact(Extended::infinity(y.negative()))
        };
    }
    if x == ONE {
        return if y.is_infinity() {
            invalid()
        } else {
            exact(Extended::zero(y.negative()))
        };
    }
    // log2(x) is negative for x < 1.
    let negative = y.negative() != (x.exponent() < Extended::BIAS);
    if y.is_zero() {
        return exact(Extended::zero(negative));
    }
    if y.is_infinity() {
        return exact(Extended::infinity(negative));
    }
    deliver(Dyadic::from_extended(y) * logarithm::log2(Dyadic::from_extended(x)))
}

/// Approximates `y × log2(1 + x)`. After NaN propagation, negative infinity for `x`
/// and a zero operand paired with infinity are invalid. For finite `x ≤ −1`
/// and finite nonzero `y`, returns `x` with inexact. If both operands are finite
/// and either is zero, returns zero with the sign of `x × y`.
#[inline]
pub fn y_log2p1(x: Extended, y: Extended) -> Result {
    if x.is_nan() || y.is_nan() {
        return nan(x, y);
    }
    if x.is_infinity() {
        return if x.negative() || y.is_zero() {
            invalid()
        } else {
            exact(Extended::infinity(y.negative()))
        };
    }
    let negative = x.negative() != y.negative();
    if y.is_infinity() {
        return if x.is_zero() {
            invalid()
        } else {
            exact(Extended::infinity(negative))
        };
    }
    if x.is_zero() || y.is_zero() {
        return exact(Extended::zero(negative));
    }
    if x.negative() && x.exponent() >= Extended::BIAS {
        return Computed::Finished(x, Flags::INEXACT);
    }
    deliver(Dyadic::from_extended(y) * logarithm::log2p1(Dyadic::from_extended(x)))
}

/// Approximates the angle of `(x, y)` in radians, with the sign of `y`. Signed zeros
/// and infinities select the corresponding axis or quadrant angle.
#[inline]
pub fn atan2(y: Extended, x: Extended) -> Result {
    if x.is_nan() || y.is_nan() {
        return nan(x, y);
    }
    let constant = |angle: Dyadic| deliver(angle.signed(y.negative()).into());
    if x.is_infinity() && y.is_infinity() {
        return constant(if x.negative() {
            arctangent::THREE_QUARTERS_PI
        } else {
            arctangent::QUARTER_PI
        });
    }
    if y.is_infinity() {
        return constant(arctangent::HALF_PI);
    }
    if x.is_infinity() || y.is_zero() {
        return if x.negative() {
            constant(arctangent::PI)
        } else {
            exact(Extended::zero(y.negative()))
        };
    }
    if x.is_zero() {
        return constant(arctangent::HALF_PI);
    }
    let angle = arctangent::angle(Dyadic::from_extended(x), Dyadic::from_extended(y));
    // A finite nonzero pair gives a nonzero angle (doc/transcendentals.md#arctangent).
    assert!(!angle.is_zero());
    deliver(angle.signed(y.negative()))
}

// Operand classes of the four trigonometric forms.
enum Angle {
    // An infinity or a NaN, with its result.
    Invalid(Result),
    Zero,
    // A nonzero argument with |x| < 2^-68. Sine and tangent use x, cosine uses
    // one, and all four instruction forms raise inexact.
    Tiny(Dyadic),
    Reducible(Dyadic),
}

impl Angle {
    // Classifies x. Returns None for a finite x with |x| ≥ 2^63.
    fn of(x: Extended) -> Option<Angle> {
        if x.is_nan() {
            return Some(Angle::Invalid(nan(x, x)));
        }
        if x.is_infinity() {
            return Some(Angle::Invalid(invalid()));
        }
        if x.is_zero() {
            return Some(Angle::Zero);
        }
        let exponent = x.exponent();
        if exponent >= Extended::BIAS + 63 {
            return None;
        }
        Some(if exponent < Extended::BIAS - 68 {
            Angle::Tiny(Dyadic::from_extended(x))
        } else {
            Angle::Reducible(Dyadic::from_extended(x))
        })
    }
}

fn exact(value: Extended) -> Result {
    Computed::Finished(value, Flags::NONE)
}

fn invalid() -> Result {
    Computed::Finished(extended::DEFAULT_NAN, Flags::INVALID)
}

// Selects the quiet NaN result. Either signalling operand raises invalid.
fn nan(a: Extended, b: Extended) -> Result {
    let (value, exceptions) = extended::propagate_nan(a, b);
    Computed::Finished(value, exceptions)
}

fn negated(value: Extended) -> Extended {
    Extended {
        sign_exponent: value.sign_exponent ^ 0x8000,
        ..value
    }
}

// Pass the leading bits and sticky bit to the finalizer. Deliver zero with inexact.
fn deliver(value: Jammed) -> Result {
    let Dyadic {
        negative,
        exponent,
        significand,
    } = value.leading;
    if significand == 0 {
        return Computed::Finished(Extended::zero(negative), Flags::INEXACT);
    }
    Computed::Unfinished(Unrounded::new(
        negative,
        exponent,
        significand | u128::from(value.sticky),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    const fn x(sign_exponent: u16, significand: u64) -> Extended {
        Extended {
            sign_exponent,
            significand,
        }
    }

    const PLUS_ONE: Extended = x(0x3FFF, 1 << 63);
    const MINUS_ONE: Extended = x(0xBFFF, 1 << 63);
    const PLUS_ZERO: Extended = x(0, 0);
    const MINUS_ZERO: Extended = x(0x8000, 0);
    const PLUS_INFINITY: Extended = x(0x7FFF, 1 << 63);
    const MINUS_INFINITY: Extended = x(0xFFFF, 1 << 63);
    const QUIET_NAN: Extended = x(0x7FFF, 0xC000_0000_0000_0001);
    // The real indefinite, with invalid.
    const INVALID: Result = Computed::Finished(x(0xFFFF, 0xC000_0000_0000_0000), Flags::INVALID);

    // Rounds a kernel result to nearest with the masked response.
    fn masked(result: Result) -> Rounded<Extended> {
        result.settle(|unrounded| round(unrounded, Rounding::Nearest))
    }

    #[test]
    fn the_trigonometric_range_ends_below_two_to_the_63() {
        let largest = x(0x403D, u64::MAX);
        let first_outside = x(0x403E, 1 << 63);
        assert!(sin(largest).is_some() && sin(first_outside).is_none());
        assert!(cos(largest).is_some() && cos(first_outside).is_none());
        assert!(sin_cos(largest).is_some() && sin_cos(first_outside).is_none());
        assert!(tan(largest).is_some() && tan(first_outside).is_none());
    }

    #[test]
    fn a_tiny_angle_returns_itself_and_a_cosine_of_one_with_pe() {
        // 1.5 × 2^-69.
        let tiny = x(0xBFBA, 0xC000_0000_0000_0000);
        for result in [sin(tiny), tan(tiny)] {
            let rounded = masked(result.expect("an operand in range"));
            assert_eq!((rounded.value, rounded.flags), (tiny, Flags::INEXACT));
        }
        let cosine = masked(cos(tiny).expect("an operand in range"));
        assert_eq!((cosine.value, cosine.flags), (PLUS_ONE, Flags::INEXACT));
    }

    #[test]
    fn f2xm1_at_plus_and_minus_one_is_exact_with_pe() {
        let minus_half = x(0xBFFE, 1 << 63);
        let at_one = masked(exp2m1(PLUS_ONE));
        assert_eq!((at_one.value, at_one.flags), (PLUS_ONE, Flags::INEXACT));
        assert!(!at_one.rounded_up);
        let at_minus_one = masked(exp2m1(MINUS_ONE));
        assert_eq!(
            (at_minus_one.value, at_minus_one.flags),
            (minus_half, Flags::INEXACT)
        );
    }

    #[test]
    fn fyl2x_of_zero_divides_by_zero_unless_y_is_infinite() {
        assert_eq!(
            y_log2(PLUS_ZERO, PLUS_ONE),
            Computed::Finished(MINUS_INFINITY, Flags::DIVIDE_BY_ZERO)
        );
        assert_eq!(
            y_log2(MINUS_ZERO, MINUS_INFINITY),
            Computed::Finished(PLUS_INFINITY, Flags::NONE)
        );
        assert_eq!(y_log2(PLUS_ZERO, PLUS_ZERO), INVALID);
    }

    #[test]
    fn a_nan_operand_takes_precedence_over_the_domain() {
        let quiet = Computed::Finished(QUIET_NAN, Flags::NONE);
        assert_eq!(y_log2(MINUS_ONE, QUIET_NAN), quiet);
        assert_eq!(y_log2p1(MINUS_INFINITY, QUIET_NAN), quiet);
        assert_eq!(atan2(QUIET_NAN, PLUS_ZERO), quiet);
        assert_eq!(exp2m1(QUIET_NAN), quiet);
        assert_eq!(sin(QUIET_NAN), Some(quiet));
    }

    #[test]
    fn an_exact_zero_result_keeps_its_sign() {
        let zero = |value| Computed::Finished(value, Flags::NONE);
        // log2(1) = 0, with the sign of y.
        assert_eq!(y_log2(PLUS_ONE, MINUS_ONE), zero(MINUS_ZERO));
        assert_eq!(y_log2(PLUS_ONE, PLUS_ONE), zero(PLUS_ZERO));
        // log2(1 + 0) = 0, with the sign of x·y.
        assert_eq!(y_log2p1(MINUS_ZERO, PLUS_ONE), zero(MINUS_ZERO));
        assert_eq!(y_log2p1(MINUS_ZERO, MINUS_ONE), zero(PLUS_ZERO));
        // The angle of (x > 0, y = ±0) is y.
        assert_eq!(atan2(MINUS_ZERO, PLUS_ONE), zero(MINUS_ZERO));
        assert_eq!(exp2m1(MINUS_ZERO), zero(MINUS_ZERO));
        assert_eq!(sin(MINUS_ZERO), Some(zero(MINUS_ZERO)));
    }

    #[test]
    fn a_denormal_operand_has_the_smallest_normal_exponent() {
        // The smallest denormal is 2^-16445.
        assert_eq!(
            Dyadic::from_extended(x(0, 1)),
            Dyadic::new(false, 1, -16_445)
        );
        // A pseudo-denormal with the integer bit set is 2^-16382.
        assert_eq!(
            Dyadic::from_extended(x(0x8000, 1 << 63)),
            Dyadic::new(true, 1, -16_382)
        );
        assert_eq!(
            Dyadic::from_extended(x(1, 1 << 63)),
            Dyadic::new(false, 1, -16_382)
        );
    }

    #[test]
    fn a_result_passes_on_128_bits_and_whether_more_follow() {
        // 2^64 + 1 has its last bit in the first place below the significand.
        let leading = Dyadic::new(true, (1 << 64) + 1, 0);
        let unrounded =
            |extra| Computed::Unfinished(Unrounded::from_words(true, 64, 1 << 63, extra));
        let exact = Jammed {
            leading,
            sticky: false,
        };
        assert_eq!(deliver(exact), unrounded(1 << 63));
        let inexact = Jammed {
            leading,
            sticky: true,
        };
        assert_eq!(deliver(inexact), unrounded(1 << 63 | 1));
        assert_eq!(
            deliver(Dyadic::ZERO.into()),
            Computed::Finished(PLUS_ZERO, Flags::INEXACT)
        );
    }
}
