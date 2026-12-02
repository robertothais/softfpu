// Quotient kernels for normalized finite magnitudes (doc/division.md).

use crate::cold::{self, Return};
use crate::format::{Class, Format, Magnitude};
use crate::nan::{self, NanPolicy};
use crate::result::unfinished;
use crate::round::UnroundedMagnitude;
use crate::{Computed, Double, Extended, Flags, Single};

macro_rules! impl_divide {
    ($format:ty, $kernel:ident) => {
        impl $format {
            /// Divides by the second operand. Zero divided by zero and infinity divided by
            /// infinity give the default NaN with INVALID. A finite nonzero dividend over zero
            /// gives signed infinity with DIVIDE_BY_ZERO. NaNs use [`crate::nan::NanPolicy::choose`].
            /// For other operands the quotient sign is the exclusive OR of the signs.
            pub fn divide<N: nan::NanPolicy<$format>>(self, divisor: $format) -> Computed<$format> {
                divide::<$format, N>(self, divisor, $kernel)
            }
        }
    };
}

impl_divide!(Single, single);
impl_divide!(Double, double);
impl_divide!(Extended, extended);

// Decodes finite operands and delegates special cases to the cold path.
// Without the hint, its callers leave it out of line.
#[inline]
fn divide<T: Format, N: NanPolicy<T>>(
    x: T,
    y: T,
    kernel: impl FnOnce(Magnitude, Magnitude) -> UnroundedMagnitude,
) -> Computed<T> {
    if let (Some((a_negative, a)), Some((b_negative, b))) = (x.finite(), y.finite()) {
        let negative = a_negative != b_negative;
        let quotient = kernel(a, b);
        return unfinished(
            negative,
            quotient.exponent,
            quotient.significand,
            quotient.extra,
        );
    }
    slow::<T, N>(x, y).into_computed()
}

fn slow<T: Format, N: NanPolicy<T>>(x: T, y: T) -> Return {
    let (a, b) = (x.decode(), y.decode());
    let negative = a.negative != b.negative;
    match (a.class, b.class) {
        (Class::Nan, _) | (_, Class::Nan) => cold::nan::<T, N>(x, y),
        (Class::Infinity, Class::Infinity) | (Class::Zero, Class::Zero) => cold::invalid::<T, N>(),
        (Class::Infinity, _) => Return::finished(T::infinity(negative), Flags::NONE),
        (_, Class::Infinity) | (Class::Zero, _) => Return::finished(T::zero(negative), Flags::NONE),
        _ => Return::finished(T::infinity(negative), Flags::DIVIDE_BY_ZERO),
    }
}

// Computes 66 leading quotient bits and a sticky bit for extended precision.
fn extended(dividend: Magnitude, divisor: Magnitude) -> UnroundedMagnitude {
    let (a, d) = (dividend.significand, divisor.significand);
    let c = u32::from(a < d);
    let x = a >> 1;
    let low = a << 63;

    // Estimate the reciprocal from the high half of d. Bit 31 is already set.
    let r = ((1 << 63) - 1) / ((d >> 32) | (1 << 31));

    // The upward bias in the shortened divisor keeps e1 within a word
    // (doc/division.md#extended-first-correction).
    let q1 = ((a >> 32) * r) >> 34;
    let remainder1 = ((x << 27) | (low >> 37)).wrapping_sub(q1.wrapping_mul((d >> 3) + 1)) as i64;
    let e1 = (q1 << 34).wrapping_add((((remainder1 >> 32) * r as i64) >> 26) as u64);

    // Split d at bit two to retain its low bits in the scaled remainder.
    // The correction has 29 fractional bits (doc/division.md#extended-second-correction).
    let q2 = e1 >> 10;
    let remainder2 = ((x << 52) | (low >> 12))
        .wrapping_sub(q2.wrapping_mul(d >> 2))
        .wrapping_sub((q2 * (d & 3)) >> 2) as i64;
    let rounded = (((remainder2 >> 32) * r as i64) >> 22) + ((1 << 26) >> c);
    let scaled = (rounded >> (27 - c)) as u64;

    // Keep the low word, upper 64 bits and bottom two bits of the candidate.
    let b = (q2 << (12 + c)).wrapping_add(scaled);
    let high = (q2 << (10 + c)).wrapping_add((rounded >> (29 - c)) as u64);
    let quarters = scaled & 3;

    // In the near interval the signed low word of −b*d is the exact residual.
    // Outside it the fractional estimate selects the candidate
    // (doc/division.md#extended-final-remainder).
    let v = b.wrapping_mul(d).wrapping_neg();
    let w = ((rounded as u64) << c) & 0x7FF_FFFF;
    let near = u64::from(w.wrapping_sub(1 << 25) < 1 << 26);
    let far_below = (near ^ 1) & ((w >> 26) ^ 1);
    let near_below = near & (v >> 63);
    let exact = near & u64::from(v == 0);

    // A decrement borrows from the significand when both low bits were zero.
    let borrow = u64::from(quarters == 0);
    UnroundedMagnitude {
        exponent: dividend
            .exponent
            .wrapping_sub(divisor.exponent)
            .wrapping_sub(c as i32),
        significand: high - (far_below & borrow) - (near_below & borrow),
        extra: ((quarters.wrapping_sub(far_below | near_below) & 3) << 62) | (exact ^ 1),
    }
}

// Computes 55 leading quotient bits and a sticky bit for binary64.
fn double(dividend: Magnitude, divisor: Magnitude) -> UnroundedMagnitude {
    let (a, d) = (dividend.significand, divisor.significand);
    let c = u32::from(a < d);
    let d_low = d >> 11;

    // Bit 31 of the high half is set for every normalized divisor.
    let r = ((1 << 63) - 1) / ((d >> 32) | (1 << 31));

    // Keep the leading 30 quotient bits for the first correction.
    let q1 = ((a >> 32) * r) >> 34;

    // The residual fits in i64. Its signed low word gives the exact correction input
    // (doc/division.md#binary64-correction).
    let remainder = (a << 18).wrapping_sub(q1.wrapping_mul(d_low)) as i64;
    let estimate = (q1 << 34).wrapping_add((((remainder >> 23) * r as i64) >> 27) as u64);

    // The floor is b or b − 1. A negative residual selects b − 1, and zero means exact.
    let b = estimate.wrapping_add((1 << 8) >> c) >> (9 - c);
    let v = (a << (43 + c)).wrapping_sub(b.wrapping_mul(d_low));
    UnroundedMagnitude {
        exponent: dividend
            .exponent
            .wrapping_sub(divisor.exponent)
            .wrapping_sub(c as i32),
        significand: ((b - (v >> 63)) << 9) | u64::from(v != 0),
        extra: 0,
    }
}

// Computes the binary32 quotient and remainder directly (doc/division.md#binary32).
fn single(dividend: Magnitude, divisor: Magnitude) -> UnroundedMagnitude {
    let (a, d) = (dividend.significand, divisor.significand);
    let c = u64::from(a < d);
    // Bits 23 of the divisor and 49 of the numerator are already set. Making them
    // explicit exposes the nonzero divisor and the numerator width to the compiler.
    let short = (d >> 40) | (1 << 23);
    let numerator = (a >> 14) | (1 << 49);
    let quotient = numerator / short;
    let inexact = u64::from(numerator % short != 0);
    UnroundedMagnitude {
        exponent: dividend
            .exponent
            .wrapping_sub(divisor.exponent)
            .wrapping_sub(c as i32),
        significand: ((quotient << 37) << c) | inexact,
        extra: 0,
    }
}
