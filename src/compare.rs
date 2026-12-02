// Ordered comparisons and NaN handling (doc/conversions.md#comparison).

use crate::nan::{self, NanPolicy};
use crate::{Double, Extended, Flags, Single};

/// Numeric ordering, including unordered comparisons with NaNs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Relation {
    /// The first operand is smaller.
    Less,
    /// Both operands have the same numeric value.
    Equal,
    /// The first operand is larger.
    Greater,
    /// At least one operand is NaN.
    Unordered,
}

macro_rules! impl_compare {
    ($format:ty, $kernel:ident) => {
        impl $format {
            /// Compares the operands. Signed zeros compare equal. A NaN gives Unordered.
            /// A signalling comparison raises INVALID for any NaN. A quiet comparison raises
            /// it only for a signalling NaN.
            pub fn compare<N: nan::NanPolicy<$format>>(
                self,
                other: $format,
                signalling: bool,
            ) -> (Relation, Flags) {
                $kernel::<N>(self, other, signalling)
            }
        }
    };
}

impl_compare!(Single, single);
impl_compare!(Double, double);
impl_compare!(Extended, extended);

// Maps ordered encodings to signed integer keys. Both signed zeros map to zero.
macro_rules! key {
    ($bits:expr, $signed:ty) => {{
        let x = $bits as $signed;
        if x < 0 {
            <$signed>::MIN.wrapping_sub(x)
        } else {
            x
        }
    }};
}

// Returns the relation of two ordered keys. It is written as two comparisons
// and two choices. Those compile to selections rather than to a three-way
// branch.
macro_rules! relation {
    ($a:expr, $b:expr) => {{
        let (a, b) = ($a, $b);
        if a < b {
            Relation::Less
        } else if a > b {
            Relation::Greater
        } else {
            Relation::Equal
        }
    }};
}

fn unordered<T, N: NanPolicy<T>>(a: T, b: T, signalling: bool) -> (Relation, Flags) {
    (
        Relation::Unordered,
        Flags::INVALID.when(signalling | N::is_signalling(a) | N::is_signalling(b)),
    )
}

// After shifting out the sign bit, a NaN encoding compares greater than
// the shifted infinity encoding.
fn single<N: NanPolicy<Single>>(a: Single, b: Single, signalling: bool) -> (Relation, Flags) {
    if (a.0 << 1 > 0xFF00_0000) | (b.0 << 1 > 0xFF00_0000) {
        return unordered::<Single, N>(a, b, signalling);
    }
    (relation!(key!(a.0, i32), key!(b.0, i32)), Flags::NONE)
}

fn double<N: NanPolicy<Double>>(a: Double, b: Double, signalling: bool) -> (Relation, Flags) {
    if (a.0 << 1 > 0xFFE0_0000_0000_0000) | (b.0 << 1 > 0xFFE0_0000_0000_0000) {
        return unordered::<Double, N>(a, b, signalling);
    }
    (relation!(key!(a.0, i64), key!(b.0, i64)), Flags::NONE)
}

// Canonical 80-bit magnitudes are ordered by exponent field, then by
// significand. A denormal has field zero and a significand below 2^63. A
// normal number of field one has the same scale and a significand of at
// least 2^63. The infinity has the largest field.
fn extended<N: NanPolicy<Extended>>(
    a: Extended,
    b: Extended,
    signalling: bool,
) -> (Relation, Flags) {
    if a.is_nan() | b.is_nan() {
        return unordered::<Extended, N>(a, b, signalling);
    }
    let (a_field, b_field) = (
        a.sign_exponent & Extended::EXPONENT_MASK,
        b.sign_exponent & Extended::EXPONENT_MASK,
    );
    let (a_negative, b_negative) = (a.sign_exponent >> 15 != 0, b.sign_exponent >> 15 != 0);
    let above = (a_field > b_field) | ((a_field == b_field) & (a.significand > b.significand));
    let below = (a_field < b_field) | ((a_field == b_field) & (a.significand < b.significand));
    let relation = if (a.significand | b.significand) == 0 {
        Relation::Equal
    } else if (a_negative != b_negative) | above {
        // The signs differ, or the signs agree and a has the larger
        // magnitude.
        if a_negative {
            Relation::Less
        } else {
            Relation::Greater
        }
    } else if below {
        if a_negative {
            Relation::Greater
        } else {
            Relation::Less
        }
    } else {
        Relation::Equal
    };
    (relation, Flags::NONE)
}
