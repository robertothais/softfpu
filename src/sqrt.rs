// Square-root kernels for normalized positive magnitudes (doc/square-root.md).

use crate::cold::{self, Return};
use crate::format::{Class, Format, Magnitude};
use crate::nan::{self, NanPolicy};
use crate::result::unfinished;
use crate::round::UnroundedMagnitude;
use crate::{Computed, Double, Extended, Flags, Single};

macro_rules! impl_sqrt {
    ($format:ty, $kernel:ident) => {
        impl $format {
            /// Computes the square root. Preserves signed zero and positive infinity. A negative
            /// nonzero operand gives the default NaN with INVALID. A NaN uses [`crate::nan::NanPolicy::quiet`].
            pub fn sqrt<N: nan::NanPolicy<$format>>(self) -> Computed<$format> {
                sqrt::<$format, N>(self, $kernel)
            }
        }
    };
}

impl_sqrt!(Single, single);
impl_sqrt!(Double, double);
impl_sqrt!(Extended, extended);

// Dispatches the positive finite magnitude to its format's kernel.
// Without the hint, its callers leave it out of line.
#[inline]
fn sqrt<T: Format, N: NanPolicy<T>>(
    x: T,
    kernel: impl FnOnce(Magnitude) -> UnroundedMagnitude,
) -> Computed<T> {
    if let Some((false, magnitude)) = x.finite() {
        let root = kernel(magnitude);
        return unfinished(false, root.exponent, root.significand, root.extra);
    }
    slow::<T, N>(x).into_computed()
}

fn slow<T: Format, N: NanPolicy<T>>(x: T) -> Return {
    let a = x.decode();
    match a.class {
        Class::Nan => {
            let (value, flags) = N::quiet(x);
            Return::finished(value, flags)
        }
        Class::Zero => Return::finished(x, Flags::NONE),
        _ if a.negative => cold::invalid::<T, N>(),
        _ => Return::finished(x, Flags::NONE),
    }
}

// Reciprocal-root seeds at interval midpoints. The top ten bits of x select
// entries 256 through 1023 (doc/square-root.md#seed-table).
const SEED: [u16; 1024] = seed_table();

const fn seed_table() -> [u16; 1024] {
    let mut table = [0u16; 1024];
    let mut i = 256u64;
    while i < 1024 {
        // Compute the midpoint seed with 11 extra bits, then round to nearest.
        let wide = ((1u64 << 63) / (2 * i + 1)).isqrt();
        table[i as usize] = ((wide + (1 << 10)) >> 11) as u16;
        i += 1;
    }
    table
}

// Computes 66 leading root bits and a sticky bit for extended precision.
// Without the hint, its callers leave it out of line.
#[inline]
fn extended(operand: Magnitude) -> UnroundedMagnitude {
    // Represent the integer radicand as x:low. Its root has exponent e >> 1.
    let odd = (operand.exponent & 1) as u32;
    let x = operand.significand >> (1 - odd);
    let low = (operand.significand << 63) & u64::from(odd).wrapping_sub(1);
    let x_high = x >> 32;

    // The table stores the reciprocal-root seed in units of 2^-16.
    let y0 = u64::from(SEED[(x >> 54) as usize]);

    // The first Newton step gives a reciprocal root scaled by 2^32.
    let y1 = ((3 * y0) << 15) - ((y0 * y0 * ((y0 * x_high) >> 16)) >> 31);

    // The signed low word recovers the residual of the truncated product.
    // The second Newton step uses it at scale 2^40 (doc/square-root.md#reciprocal-root-refinement).
    let square = y1 * y1;
    let residual = ((x >> 23).wrapping_mul(square >> 23).wrapping_neg() as i64) >> 32;
    let y2 = ((y1 << 8) as i64 + ((y1 as i64 * residual) >> 41)) as u64;

    // d1 = n / 2^62 − g1² fits in i64. Reading the low word as signed recovers
    // the exact residual (doc/square-root.md#extended-root-estimate).
    let g1 = (x_high * y1) >> 30;
    let d1 = ((x << 2) | (low >> 62)).wrapping_sub(g1.wrapping_mul(g1)) as i64;
    let g = ((g1 << 6) as i64 + (((d1 >> 20) * y1 as i64) >> 39)) as u64;

    // Split y2 so both products with d fit in i64. Add one eighth before
    // extracting the correction in quarter units.
    let d = ((x << 14) | (low >> 50)).wrapping_sub(g.wrapping_mul(g)) as i64;
    let rounded = d * (y2 >> 20) as i64 + (1 << 31) + ((d * (y2 & ((1 << 20) - 1)) as i64) >> 20);
    let fourths = (rounded >> 32) as u64;

    // Keep both ends of the 66-bit candidate and its two low bits.
    let b = (g << 27).wrapping_add(fourths);
    let high = (g << 25).wrapping_add((rounded >> 34) as u64);
    let quarters = fourths & 3;

    // In the near interval the signed low word of −b² is the exact residual.
    // Outside it the fractional estimate selects the candidate
    // (doc/square-root.md#selecting-the-candidate).
    let l = b.wrapping_mul(b).wrapping_neg();
    let w = rounded as u64 & 0xFFFF_FFFF;
    let near = u64::from(w.wrapping_sub(0x7800_0000) < 0x1000_0000);
    let far_below = (near ^ 1) & ((w >> 31) ^ 1);
    let near_below = near & (l >> 63);
    let exact = near & u64::from(l == 0);

    // Borrow from the significand only if the two low bits were zero.
    let borrow = u64::from(quarters == 0);
    UnroundedMagnitude {
        exponent: operand.exponent >> 1,
        significand: high - (far_below & borrow) - (near_below & borrow),
        extra: (quarters.wrapping_sub(far_below | near_below) & 3) << 62 | (exact ^ 1),
    }
}

// Computes the 55-bit binary64 root from the first reciprocal refinement.
fn double(operand: Magnitude) -> UnroundedMagnitude {
    let odd = (operand.exponent & 1) as u32;
    let x = operand.significand >> (1 - odd);
    let x_high = x >> 32;

    let y0 = u64::from(SEED[(x >> 54) as usize]);
    let y1 = ((3 * y0) << 15) - ((y0 * y0 * ((y0 * x_high) >> 16)) >> 31);
    let g1 = (x_high * y1) >> 30;
    let d1 = (x << 2).wrapping_sub(g1.wrapping_mul(g1)) as i64;
    let g = ((g1 << 6) as i64 + (((d1 >> 20) * y1 as i64) >> 39)) as u64;

    // Correct g with the signed residual x * 2^14 − g².
    let d = (x << 14).wrapping_sub(g.wrapping_mul(g)) as i64;
    let estimate = (g << 25).wrapping_add((((d >> 12) * y1 as i64) >> 34) as u64);

    // Bias the estimate by 64 before rounding to a 512-unit grid. The signed
    // residual then selects the floor (doc/square-root.md#binary64).
    let b = estimate.wrapping_add(256 + 64) >> 9;
    let v = (x << 46).wrapping_sub(b.wrapping_mul(b));
    UnroundedMagnitude {
        exponent: operand.exponent >> 1,
        significand: ((b - (v >> 63)) << 9) | u64::from(v != 0),
        extra: 0,
    }
}

// Computes the 26-bit binary32 root from g without a further refinement.
fn single(operand: Magnitude) -> UnroundedMagnitude {
    let odd = (operand.exponent & 1) as u32;
    let x = operand.significand >> (1 - odd);
    let x_high = x >> 32;

    let y0 = u64::from(SEED[(x >> 54) as usize]);
    let y1 = ((3 * y0) << 15) - ((y0 * y0 * ((y0 * x_high) >> 16)) >> 31);
    let g1 = (x_high * y1) >> 30;
    let d1 = (x << 2).wrapping_sub(g1.wrapping_mul(g1)) as i64;
    let g = ((g1 << 6) as i64 + (((d1 >> 20) * y1 as i64) >> 39)) as u64;

    // The floor is b or b − 1. The sign of n − b² selects it (doc/square-root.md#binary32).
    let b = (g + (1 << 12)) >> 13;
    let v = (x >> 12).wrapping_sub(b * b);
    UnroundedMagnitude {
        exponent: operand.exponent >> 1,
        significand: ((b - (v >> 63)) << 38) | u64::from(v != 0),
        extra: 0,
    }
}
