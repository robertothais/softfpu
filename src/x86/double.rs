//! SSE conversions between binary32 and binary64. [`super::Real`] provides the arithmetic operations.

use super::{Computed, Double, Flags, Single, X86};

/// Widens binary32 exactly. A NaN keeps its sign and leading payload bits.
/// A signalling NaN raises invalid.
#[inline]
pub fn from_single(value: Single) -> (Double, Flags) {
    Double::from_single::<X86>(value)
}

/// Narrows binary64 to binary32 with the x86 NaN policy. Finite nonzero
/// inputs return an intermediate for the destination rounding.
#[inline]
pub fn to_single(value: Double) -> Computed<Single> {
    value.to_single::<X86>()
}
