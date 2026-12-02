// Binary32, binary64 and x87 80-bit encodings. Each format classifies
// operands, normalizes finite nonzero magnitudes, and encodes normal
// numbers, signed zeros and infinities.

/// An IEEE binary32 bit pattern. The sign occupies bit 31, the biased
/// exponent bits 23–30 (bias 127), and the fraction bits 0–22. Finite
/// normal values have 24 significant bits. Equality compares encodings.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Single(pub u32);

/// An IEEE binary64 bit pattern. The sign occupies bit 63, the biased
/// exponent bits 52–62 (bias 1023), and the fraction bits 0–51. Finite
/// normal values have 53 significant bits. Equality compares encodings.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Double(pub u64);

/// An x87 extended bit pattern with an explicit integer bit. Equality compares
/// all 80 bits. The byte conversions preserve every encoding. Arithmetic takes
/// canonical operands, which [`Extended::canonical`] gives. A zero exponent
/// with the integer bit set is a pseudo-denormal. An all-ones exponent with
/// the integer bit set denotes infinity (zero fraction) or NaN.
/// [`Extended::classify`] identifies the unsupported encodings.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Extended {
    /// Sign in bit 15 and biased exponent in bits 0 through 14 (bias 16383).
    pub sign_exponent: u16,
    /// The explicit integer bit at bit 63 and the 63 fraction bits below it.
    pub significand: u64,
}

/// The class of an x87 extended encoding, from [`Extended::classify`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Category {
    /// A zero of either sign.
    Zero,
    /// A zero exponent with a nonzero significand, including a
    /// pseudo-denormal, whose integer bit is set.
    Denormal,
    /// A nonzero, non-maximal exponent with the integer bit set.
    Normal,
    /// An all-ones exponent with only the integer bit set.
    Infinity,
    /// An all-ones exponent with the integer bit and a nonzero fraction set.
    Nan,
    /// An unnormal, pseudo-NaN or pseudo-infinity: a nonzero exponent with
    /// the integer bit clear.
    Unsupported,
}

macro_rules! binary_methods {
    ($word:ty, fraction_bits: $fraction_bits:literal, exponent_mask: $exponent_mask:literal) => {
        /// Returns the next representable value toward positive infinity.
        /// Either signed zero steps to the smallest positive subnormal.
        /// Positive infinity and every NaN retain their exact bit patterns.
        #[inline]
        pub fn next_up(self) -> Self {
            self.adjacent(false)
        }

        /// Returns the next representable value toward negative infinity.
        /// Either signed zero steps to the smallest negative subnormal.
        /// Negative infinity and every NaN retain their exact bit patterns.
        #[inline]
        pub fn next_down(self) -> Self {
            self.adjacent(true)
        }

        fn adjacent(self, toward_negative: bool) -> Self {
            if self.is_nan() || self == Self::infinity(toward_negative) {
                self
            } else if self.0 << 1 == 0 {
                Self(Self::zero(toward_negative).0 | 1)
            } else if self.negative() == toward_negative {
                Self(self.0 + 1)
            } else {
                Self(self.0 - 1)
            }
        }

        /// Returns the sign bit, including for zero and NaN.
        #[inline]
        pub fn negative(self) -> bool {
            self.0 >> (<$word>::BITS - 1) != 0
        }

        /// Returns the raw biased exponent field.
        #[inline]
        pub fn exponent(self) -> i32 {
            ((self.0 >> $fraction_bits) & $exponent_mask) as i32
        }

        /// Returns the unsigned fraction field.
        #[inline]
        pub fn fraction(self) -> $word {
            self.0 & ((1 << $fraction_bits) - 1)
        }

        /// Returns true for a NaN encoding.
        #[inline]
        pub fn is_nan(self) -> bool {
            let magnitude = self.0 & (<$word>::MAX >> 1);
            magnitude > $exponent_mask << $fraction_bits
        }

        /// Returns true for a zero exponent field with a nonzero fraction.
        #[inline]
        pub fn is_denormal(self) -> bool {
            self.exponent() == 0 && self.fraction() != 0
        }

        /// Encodes zero with the given sign.
        #[inline]
        pub fn zero(negative: bool) -> Self {
            <Self as Format>::zero(negative)
        }
    };
}

impl Single {
    binary_methods!(u32, fraction_bits: 23, exponent_mask: 0xFF);
}

impl Double {
    binary_methods!(u64, fraction_bits: 52, exponent_mask: 0x7FF);
}

impl Extended {
    /// Builds a value from its ten-byte little-endian memory form. The
    /// significand comes first, then the sign and exponent. The conversion
    /// round-trips every encoding.
    #[inline]
    pub fn from_bytes(bytes: [u8; 10]) -> Extended {
        let [b0, b1, b2, b3, b4, b5, b6, b7, b8, b9] = bytes;
        Extended {
            sign_exponent: u16::from_le_bytes([b8, b9]),
            significand: u64::from_le_bytes([b0, b1, b2, b3, b4, b5, b6, b7]),
        }
    }

    /// Returns the ten-byte little-endian encoding, with the significand first.
    #[inline]
    pub fn to_bytes(self) -> [u8; 10] {
        let [b0, b1, b2, b3, b4, b5, b6, b7] = self.significand.to_le_bytes();
        let [b8, b9] = self.sign_exponent.to_le_bytes();
        [b0, b1, b2, b3, b4, b5, b6, b7, b8, b9]
    }

    // The exponent bias.
    pub(crate) const BIAS: i32 = 16383;

    // The exponent field's bits in `sign_exponent`. The same value is the
    // field of an infinity or a NaN.
    pub(crate) const EXPONENT_MASK: u16 = 0x7FFF;

    // The exponents of the smallest and largest normal numbers.
    pub(crate) const MIN_EXPONENT: i32 = -16382;
    pub(crate) const MAX_EXPONENT: i32 = 16383;

    /// Returns the sign bit, including for zero and NaN.
    #[inline]
    pub fn negative(self) -> bool {
        self.sign_exponent >> 15 != 0
    }

    /// Returns the raw biased exponent field.
    #[inline]
    pub fn exponent(self) -> i32 {
        i32::from(self.sign_exponent & Extended::EXPONENT_MASK)
    }

    /// Returns true for either canonical signed zero.
    #[inline]
    pub fn is_zero(self) -> bool {
        self.sign_exponent & Extended::EXPONENT_MASK == 0 && self.significand == 0
    }

    /// Returns true for a NaN encoding.
    #[inline]
    pub fn is_nan(self) -> bool {
        self.sign_exponent & Extended::EXPONENT_MASK == Extended::EXPONENT_MASK
            && self.significand > 1 << 63
    }

    /// Returns true for either canonical infinity.
    #[inline]
    pub fn is_infinity(self) -> bool {
        self.sign_exponent & Extended::EXPONENT_MASK == Extended::EXPONENT_MASK
            && self.significand == 1 << 63
    }

    /// Returns true for a zero exponent field with a nonzero significand,
    /// including a pseudo-denormal.
    #[inline]
    pub fn is_denormal(self) -> bool {
        self.sign_exponent & Extended::EXPONENT_MASK == 0 && self.significand != 0
    }

    /// Returns the class of this encoding.
    #[inline]
    pub fn classify(self) -> Category {
        let integer = self.significand >> 63 != 0;
        match self.sign_exponent & Extended::EXPONENT_MASK {
            0 if self.significand == 0 => Category::Zero,
            0 => Category::Denormal,
            _ if !integer => Category::Unsupported,
            Extended::EXPONENT_MASK if self.significand == 1 << 63 => Category::Infinity,
            Extended::EXPONENT_MASK => Category::Nan,
            _ => Category::Normal,
        }
    }

    /// Returns the canonical encoding of the same value. A pseudo-denormal
    /// becomes the same significand with exponent field one. Returns `None`
    /// for an unsupported encoding.
    #[inline]
    pub fn canonical(self) -> Option<Extended> {
        match self.classify() {
            Category::Unsupported => None,
            Category::Denormal if self.significand >> 63 != 0 => Some(Extended {
                sign_exponent: self.sign_exponent | 1,
                ..self
            }),
            _ => Some(self),
        }
    }

    /// Encodes zero with the given sign.
    #[inline]
    pub fn zero(negative: bool) -> Extended {
        <Extended as Format>::zero(negative)
    }

    /// Encodes infinity with the given sign.
    #[inline]
    pub fn infinity(negative: bool) -> Extended {
        <Extended as Format>::infinity(negative)
    }

    /// Returns `None` when the significand is zero. For finite nonzero inputs,
    /// returns the equivalent biased exponent and significand with bit 63 set.
    /// A denormal can have a normalized biased exponent below one.
    /// To build an [`Unrounded`](crate::Unrounded) from the result, subtract
    /// the bias of 16,383 from the exponent and pass the significand as
    /// `u128::from(significand) << 64`.
    #[inline]
    pub fn normalized(self) -> Option<(i32, u64)> {
        if self.significand == 0 {
            return None;
        }
        let shift = self.significand.leading_zeros();
        Some((
            self.exponent().max(1) - shift as i32,
            self.significand << shift,
        ))
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Class {
    Zero,
    Finite,
    Infinity,
    Nan,
}

// A decoded operand. For a finite nonzero value the magnitude is
// significand * 2^(exponent - 63), with bit 63 of the significand set.
// `exponent` is then the true exponent of the leading bit, for a denormal
// too. For the other classes the two fields are unspecified.
#[derive(Clone, Copy)]
pub(crate) struct Decoded {
    pub(crate) negative: bool,
    pub(crate) class: Class,
    pub(crate) exponent: i32,
    pub(crate) significand: u64,
}

// A finite, nonzero, positive operand with the value
// significand * 2^(exponent - 63). Bit 63 of the significand is set. A
// binary64 operand has its low 11 significand bits clear, and a binary32
// operand has its low 40 clear.
#[derive(Clone, Copy)]
pub(crate) struct Magnitude {
    pub(crate) exponent: i32,
    pub(crate) significand: u64,
}

pub(crate) trait Format: Copy {
    // Decodes any encoding. The slow paths use this general decoding.
    fn decode(self) -> Decoded;

    // Returns the sign and, for a finite nonzero value, the exponent and
    // normalized significand that `decode` gives. A normal number is decoded
    // inline. A denormal goes through a cold call, so the common path stays
    // in registers.
    fn finite(self) -> Option<(bool, Magnitude)>;

    // `is_normal` returns whether this is a normal number. For the 80-bit
    // format, a normal number has its integer bit set and an exponent field
    // that is neither zero nor all ones. For a normal number, `normal` returns
    // its sign, exponent and significand as `decode` gives them. For any
    // other value, the result of `normal` is meaningless.
    fn is_normal(self) -> bool;
    fn normal(self) -> (bool, i32, u64);

    // Returns the encoding of significand * 2^(exponent - 63). The
    // significand must be normalized and fit the format's precision, and the
    // exponent must lie in the format's normal range. Otherwise the result is
    // meaningless.
    fn encode(negative: bool, exponent: i32, significand: u64) -> Self;

    fn zero(negative: bool) -> Self;
    fn infinity(negative: bool) -> Self;

    // `words` splits the encoding into its low 64 bits and its remaining top
    // bits, and `from_words` joins them back.
    fn words(self) -> (u64, u16);
    fn from_words(low: u64, top: u16) -> Self;
}

fn normalized(significand: u64, exponent: i32) -> Magnitude {
    let shift = significand.leading_zeros();
    Magnitude {
        exponent: exponent - shift as i32,
        significand: significand << shift,
    }
}

impl Format for Single {
    fn decode(self) -> Decoded {
        let negative = self.0 >> 31 != 0;
        let field = (self.0 >> 23) & 0xFF;
        let fraction = u64::from(self.0 & 0x7F_FFFF);
        let (class, exponent, significand) = if field == 0xFF {
            (
                if fraction == 0 {
                    Class::Infinity
                } else {
                    Class::Nan
                },
                0,
                0,
            )
        } else if field != 0 {
            (
                Class::Finite,
                field as i32 - 127,
                (fraction | 1 << 23) << 40,
            )
        } else if fraction != 0 {
            // The value is fraction * 2^-149. The leading bit of a 23-bit
            // fraction sits at least 41 places below bit 63.
            let shift = fraction.leading_zeros();
            (Class::Finite, -86 - shift as i32, fraction << shift)
        } else {
            (Class::Zero, 0, 0)
        };
        Decoded {
            negative,
            class,
            exponent,
            significand,
        }
    }

    // Without the hint, its callers leave it out of line.
    #[inline]
    fn finite(self) -> Option<(bool, Magnitude)> {
        let field = (self.0 >> 23) & 0xFF;
        let fraction = u64::from(self.0 & 0x7F_FFFF);
        let finite = if field.wrapping_sub(1) < 0xFE {
            Some(Magnitude {
                exponent: field as i32 - 127,
                significand: (fraction | 1 << 23) << 40,
            })
        } else if (field == 0) & (fraction != 0) {
            Some(normalized(fraction, -86))
        } else {
            None
        };
        finite.map(|magnitude| (self.0 >> 31 != 0, magnitude))
    }

    fn words(self) -> (u64, u16) {
        (u64::from(self.0), 0)
    }

    fn from_words(low: u64, _: u16) -> Single {
        Single(low as u32)
    }

    fn is_normal(self) -> bool {
        ((self.0 >> 23) & 0xFF).wrapping_sub(1) < 0xFE
    }

    fn normal(self) -> (bool, i32, u64) {
        (
            self.0 >> 31 != 0,
            ((self.0 >> 23) & 0xFF) as i32 - 127,
            u64::from(self.0) << 40 | 1 << 63,
        )
    }

    fn encode(negative: bool, exponent: i32, significand: u64) -> Single {
        Single(
            u32::from(negative) << 31
                | (exponent.wrapping_add(127) as u32 & 0xFF) << 23
                | ((significand << 1) >> 41) as u32,
        )
    }

    fn zero(negative: bool) -> Single {
        Single(u32::from(negative) << 31)
    }

    fn infinity(negative: bool) -> Single {
        Single(u32::from(negative) << 31 | 0x7F80_0000)
    }
}

impl Format for Double {
    fn decode(self) -> Decoded {
        let negative = self.0 >> 63 != 0;
        let field = (self.0 >> 52) & 0x7FF;
        let fraction = self.0 & 0xF_FFFF_FFFF_FFFF;
        let (class, exponent, significand) = if field == 0x7FF {
            (
                if fraction == 0 {
                    Class::Infinity
                } else {
                    Class::Nan
                },
                0,
                0,
            )
        } else if field != 0 {
            (
                Class::Finite,
                field as i32 - 1023,
                (fraction | 1 << 52) << 11,
            )
        } else if fraction != 0 {
            // The value is fraction * 2^-1074.
            let shift = fraction.leading_zeros();
            (Class::Finite, -1011 - shift as i32, fraction << shift)
        } else {
            (Class::Zero, 0, 0)
        };
        Decoded {
            negative,
            class,
            exponent,
            significand,
        }
    }

    // Without the hint, its callers leave it out of line.
    #[inline]
    fn finite(self) -> Option<(bool, Magnitude)> {
        let field = (self.0 >> 52) & 0x7FF;
        let fraction = self.0 & 0xF_FFFF_FFFF_FFFF;
        let finite = if field.wrapping_sub(1) < 0x7FE {
            Some(Magnitude {
                exponent: field as i32 - 1023,
                significand: self.0 << 11 | 1 << 63,
            })
        } else if (field == 0) & (fraction != 0) {
            Some(normalized(fraction, -1011))
        } else {
            None
        };
        finite.map(|magnitude| (self.0 >> 63 != 0, magnitude))
    }

    fn words(self) -> (u64, u16) {
        (self.0, 0)
    }

    fn from_words(low: u64, _: u16) -> Double {
        Double(low)
    }

    fn is_normal(self) -> bool {
        ((self.0 >> 52) & 0x7FF).wrapping_sub(1) < 0x7FE
    }

    fn normal(self) -> (bool, i32, u64) {
        (
            self.0 >> 63 != 0,
            ((self.0 >> 52) & 0x7FF) as i32 - 1023,
            self.0 << 11 | 1 << 63,
        )
    }

    fn encode(negative: bool, exponent: i32, significand: u64) -> Double {
        Double(
            u64::from(negative) << 63
                | (exponent.wrapping_add(1023) as u64 & 0x7FF) << 52
                | (significand << 1) >> 12,
        )
    }

    fn zero(negative: bool) -> Double {
        Double(u64::from(negative) << 63)
    }

    fn infinity(negative: bool) -> Double {
        Double(u64::from(negative) << 63 | 0x7FF0_0000_0000_0000)
    }
}

impl Format for Extended {
    // Noncanonical encodings have unspecified results, but they decode
    // without panicking:
    // - A field of all ones is an infinity or a NaN, by its fraction.
    // - A zero significand is a zero.
    // - Any other encoding is its significand at the field's exponent.
    fn decode(self) -> Decoded {
        let negative = self.sign_exponent >> 15 != 0;
        let field = i32::from(self.sign_exponent & Extended::EXPONENT_MASK);
        let (class, exponent, significand) = if field == i32::from(Extended::EXPONENT_MASK) {
            (
                if self.significand << 1 == 0 {
                    Class::Infinity
                } else {
                    Class::Nan
                },
                0,
                0,
            )
        } else if self.significand >> 63 != 0 {
            // A field of zero with the integer bit set is a pseudo-denormal.
            // Its exponent is that of field 1.
            (
                Class::Finite,
                field.max(1) - Extended::BIAS,
                self.significand,
            )
        } else if self.significand != 0 {
            let shift = self.significand.leading_zeros();
            (
                Class::Finite,
                field.max(1) - Extended::BIAS - shift as i32,
                self.significand << shift,
            )
        } else {
            (Class::Zero, 0, 0)
        };
        Decoded {
            negative,
            class,
            exponent,
            significand,
        }
    }

    // Without the hint, its callers leave it out of line.
    #[inline]
    fn finite(self) -> Option<(bool, Magnitude)> {
        let field = i32::from(self.sign_exponent & Extended::EXPONENT_MASK);
        let finite = if field == i32::from(Extended::EXPONENT_MASK) {
            None
        } else if self.significand >> 63 != 0 {
            Some(Magnitude {
                exponent: field.max(1) - Extended::BIAS,
                significand: self.significand,
            })
        } else if self.significand != 0 {
            Some(normalized(self.significand, field.max(1) - Extended::BIAS))
        } else {
            None
        };
        finite.map(|magnitude| (self.sign_exponent >> 15 != 0, magnitude))
    }

    fn words(self) -> (u64, u16) {
        (self.significand, self.sign_exponent)
    }

    fn from_words(low: u64, top: u16) -> Extended {
        Extended {
            sign_exponent: top,
            significand: low,
        }
    }

    fn is_normal(self) -> bool {
        ((self.sign_exponent & Extended::EXPONENT_MASK).wrapping_sub(1)
            < Extended::EXPONENT_MASK - 1)
            & (self.significand >> 63 != 0)
    }

    fn normal(self) -> (bool, i32, u64) {
        (
            self.sign_exponent >> 15 != 0,
            i32::from(self.sign_exponent & Extended::EXPONENT_MASK) - Extended::BIAS,
            self.significand,
        )
    }

    fn encode(negative: bool, exponent: i32, significand: u64) -> Extended {
        Extended {
            sign_exponent: u16::from(negative) << 15
                | (exponent.wrapping_add(Extended::BIAS) as u16 & Extended::EXPONENT_MASK),
            significand,
        }
    }

    fn zero(negative: bool) -> Extended {
        Extended {
            sign_exponent: u16::from(negative) << 15,
            significand: 0,
        }
    }

    fn infinity(negative: bool) -> Extended {
        Extended {
            sign_exponent: u16::from(negative) << 15 | Extended::EXPONENT_MASK,
            significand: 1 << 63,
        }
    }
}
