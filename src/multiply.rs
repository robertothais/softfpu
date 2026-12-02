// Multiplies in all three formats (doc/multiplication.md#product-width).

use crate::cold::{self, Return};
use crate::format::{Class, Format};
use crate::nan::{self, NanPolicy};
use crate::result::unfinished;
use crate::{Computed, Double, Extended, Flags, Single};

macro_rules! impl_multiply {
    ($format:ty) => {
        impl $format {
            /// Multiplies the operands. Zero times infinity gives the default NaN with INVALID.
            /// The product sign is the exclusive OR of the signs. NaNs use [`crate::nan::NanPolicy::choose`].
            pub fn multiply<N: nan::NanPolicy<$format>>(
                self,
                multiplier: $format,
            ) -> Computed<$format> {
                multiply::<$format, N>(self, multiplier)
            }
        }
    };
}

impl_multiply!(Single);
impl_multiply!(Double);
impl_multiply!(Extended);

trait Multiplication: Format {
    // Returns the product of two normalized significands as (high, low).
    // For binary64, a nonzero low word sets the bottom bit of high and the
    // function returns zero for low.
    fn product(a: u64, b: u64) -> (u64, u64);
}

impl Multiplication for Single {
    // The 48-bit product of two 24-bit significands takes one 64-bit
    // multiply.
    fn product(a: u64, b: u64) -> (u64, u64) {
        (((a >> 40) * (b >> 40)) << 16, 0)
    }
}

impl Multiplication for Double {
    // For two 53-bit significands, the high word of the product holds every
    // bit that the rounding reads and ten more. The low word is therefore
    // folded into the high word's last bit as stickiness.
    fn product(a: u64, b: u64) -> (u64, u64) {
        let (high, low) = product128(a, b);
        (high | u64::from(low != 0), 0)
    }
}

impl Multiplication for Extended {
    fn product(a: u64, b: u64) -> (u64, u64) {
        product128(a, b)
    }
}

// Returns the 128-bit product of two 64-bit integers, as (high, low).
#[cfg(not(target_arch = "wasm32"))]
fn product128(a: u64, b: u64) -> (u64, u64) {
    let product = u128::from(a) * u128::from(b);
    ((product >> 64) as u64, product as u64)
}

// Returns the 128-bit product of two 64-bit integers, as (high, low). A u128
// multiply is a call on wasm32.
#[cfg(target_arch = "wasm32")]
fn product128(a: u64, b: u64) -> (u64, u64) {
    product128_from_halves(a, b)
}

// Returns the same product from four 32-by-32 products.
#[cfg(any(test, target_arch = "wasm32"))]
fn product128_from_halves(a: u64, b: u64) -> (u64, u64) {
    const MASK: u64 = 0xFFFF_FFFF;
    let (a_high, a_low) = (a >> 32, a & MASK);
    let (b_high, b_low) = (b >> 32, b & MASK);
    let low = a_low * b_low;
    let first = a_low * b_high;
    let second = a_high * b_low;
    let middle = (low >> 32) + (first & MASK) + (second & MASK);
    (
        a_high * b_high + (first >> 32) + (second >> 32) + (middle >> 32),
        middle << 32 | (low & MASK),
    )
}

// Returns the normalized product of two finite nonzero values
// in all three formats. The product of two normalized
// 64-bit significands is exact in 128 bits and lies in [2^126, 2^128), so it
// needs at most a one-place shift (doc/multiplication.md#product-width).
fn product<T: Multiplication>(
    negative: bool,
    a_exponent: i32,
    a: u64,
    b_exponent: i32,
    b: u64,
) -> (bool, i32, u64, u64) {
    let (high, low) = T::product(a, b);
    let top = (high >> 63) as u32;
    let shift = 1 - top;
    (
        negative,
        a_exponent + b_exponent + top as i32,
        high << shift | (low >> 1) >> (62 + top),
        low << shift,
    )
}

// Multiplies. Two normal operands are multiplied inline. Any other pair, a
// denormal included, goes through `slow`.
fn multiply<T: Multiplication, N: NanPolicy<T>>(x: T, y: T) -> Computed<T> {
    if x.is_normal() & y.is_normal() {
        let ((a_negative, a_exponent, a), (b_negative, b_exponent, b)) = (x.normal(), y.normal());
        let (negative, exponent, significand, extra) =
            product::<T>(a_negative != b_negative, a_exponent, a, b_exponent, b);
        return unfinished(negative, exponent, significand, extra);
    }
    slow::<T, N>(x, y).into_computed()
}

// Cold, so that its callers inline the common path.
#[cold]
fn slow<T: Multiplication, N: NanPolicy<T>>(x: T, y: T) -> Return {
    let (a, b) = (x.decode(), y.decode());
    let negative = a.negative != b.negative;
    match (a.class, b.class) {
        (Class::Nan, _) | (_, Class::Nan) => cold::nan::<T, N>(x, y),
        (Class::Infinity, Class::Zero) | (Class::Zero, Class::Infinity) => cold::invalid::<T, N>(),
        (Class::Infinity, _) | (_, Class::Infinity) => {
            Return::finished(T::infinity(negative), Flags::NONE)
        }
        (Class::Zero, _) | (_, Class::Zero) => Return::finished(T::zero(negative), Flags::NONE),
        _ => {
            let (negative, exponent, significand, extra) = product::<T>(
                negative,
                a.exponent,
                a.significand,
                b.exponent,
                b.significand,
            );
            Return::unfinished(negative, exponent, significand, extra)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::product128_from_halves;
    use crate::test_util::Rng;

    // wasm32 builds compute the product from 32-bit halves.
    #[test]
    fn the_product_from_halves_matches_the_128_bit_product() {
        let mut rng = Rng(0x1D87_2B41_9E3A_55C7);
        let edges = [
            0,
            1,
            u64::from(u32::MAX),
            1 << 32,
            1 << 63,
            u64::MAX - 1,
            u64::MAX,
        ];
        let check = |a: u64, b: u64| {
            let product = u128::from(a) * u128::from(b);
            assert_eq!(
                product128_from_halves(a, b),
                ((product >> 64) as u64, product as u64),
                "{a:#x} * {b:#x}"
            );
        };
        for a in edges {
            for b in edges {
                check(a, b);
            }
        }
        for _ in 0..1_000_000 {
            check(rng.next(), rng.next());
        }
    }
}
