// The two-word result of a cold path. A target that returns two words in
// registers passes it without a store (doc/design.md#inline-and-cold-paths).

use crate::format::Format;
use crate::nan::NanPolicy;
use crate::result::unfinished;
use crate::{Computed, Flags};

// The result of a slow path, packed into two words. Bit 24 of `high` says
// whether it holds a finished value or an intermediate.
//
// For a finished value, `low` holds its low 64 bits. `high` holds its top 16
// bits, and the flags in bits 16 to 23.
//
// For an intermediate, `low` holds its significand. `high` holds three
// fields:
// - the exponent in bits 0 to 23, in two's complement;
// - the sign in bit 25;
// - the top of the tail in bits 40 to 63, with bit 40 also set if any lower
//   tail bit was set.
//
// The packed tail keeps the tail's first 23 bits and whether the rest is
// nonzero. Rounding to odd at p + 2 <= 66 bits reads nothing more, so the
// intermediate stays valid (doc/design.md#inline-and-cold-paths).
#[derive(Clone, Copy)]
pub(crate) struct Return {
    low: u64,
    high: u64,
}

impl Return {
    pub(crate) fn finished<T: Format>(value: T, flags: Flags) -> Return {
        let (low, top) = value.words();
        Return {
            low,
            high: u64::from(top) | u64::from(flags.bits()) << 16,
        }
    }

    pub(crate) fn unfinished(
        negative: bool,
        exponent: i32,
        significand: u64,
        extra: u64,
    ) -> Return {
        const KEPT: u64 = !((1 << 40) - 1);
        let tail = (extra & KEPT) | u64::from(extra & !KEPT != 0) << 40;
        Return {
            low: significand,
            high: tail
                | 1 << 24
                | u64::from(negative) << 25
                | u64::from(exponent as u32 & 0xFF_FFFF),
        }
    }

    // Forced: with the hint alone, its callers leave it out of line.
    #[inline(always)]
    pub(crate) fn into_computed<T: Format>(self) -> Computed<T> {
        if self.high >> 24 & 1 != 0 {
            let exponent = ((self.high as u32) << 8) as i32 >> 8;
            unfinished(
                self.high >> 25 & 1 != 0,
                exponent,
                self.low,
                self.high & !((1 << 40) - 1),
            )
        } else {
            Computed::Finished(
                T::from_words(self.low, self.high as u16),
                Flags::from_bits((self.high >> 16) as u8),
            )
        }
    }
}

pub(crate) fn invalid<T: Format, N: NanPolicy<T>>() -> Return {
    Return::finished(N::DEFAULT, Flags::INVALID)
}

pub(crate) fn nan<T: Format, N: NanPolicy<T>>(a: T, b: T) -> Return {
    let (value, flags) = N::choose(a, b);
    Return::finished(value, flags)
}
