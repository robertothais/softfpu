use super::extended::Reduction;
use super::{
    Computed, Double, Exceptions, Extended, Precision, Rounded, Rounding, Single, double, extended,
    rounding_from_bits,
};
use crate::Flags;
use crate::test_util::{ROUNDINGS, Rng, pattern};

#[test]
fn exception_masks_partition_the_status_word() {
    for bits in 0u8..64 {
        let e = Exceptions(bits);
        assert_eq!(e.pre_computation(), Exceptions(bits & 0b000_111));
        assert_eq!(e.post_computation(), Exceptions(bits & 0b111_000));
        assert_eq!(e & Exceptions::ALL, e);
        assert!(Exceptions::ALL.contains(e));
        assert_eq!(e.when(false), Exceptions::NONE);
    }
}

#[test]
fn rounding_control_reads_two_bits() {
    for bits in 0u16..256 {
        assert_eq!(
            rounding_from_bits(bits as u8),
            ROUNDINGS[usize::from(bits & 3)]
        );
    }
}

#[test]
fn semantic_flags_map_to_x86_bits_without_a_denormal_operand_flag() {
    let mut combined = Flags::NONE;
    for (flag, exception, bits) in [
        (Flags::INVALID, Exceptions::IE, 1),
        (Flags::DIVIDE_BY_ZERO, Exceptions::ZE, 4),
        (Flags::OVERFLOW, Exceptions::OE, 8),
        (Flags::UNDERFLOW, Exceptions::UE, 16),
        (Flags::INEXACT, Exceptions::PE, 32),
    ] {
        assert_eq!(Exceptions::from(flag), exception);
        assert_eq!(exception.0, bits);
        combined |= flag;
    }
    assert_eq!(
        Exceptions::from(Flags::OVERFLOW | Flags::INEXACT),
        Exceptions::OE | Exceptions::PE
    );
    assert_eq!(Exceptions::from(combined).0, 0x3D);
    assert_eq!(Exceptions::from(Flags::NONE), Exceptions::NONE);
}

// Two quiet NaNs with equal significands differ only in sign. The positive
// one is chosen in either operand order, and neither raises IE.
#[test]
fn equal_extended_nans_propagate_the_positive_one() {
    let positive = Extended {
        sign_exponent: 0x7FFF,
        significand: 0xC000_0000_0000_0001,
    };
    let negative = Extended {
        sign_exponent: 0xFFFF,
        ..positive
    };
    for (a, b) in [(positive, negative), (negative, positive)] {
        assert_eq!(extended::propagate_nan(a, b), (positive, Exceptions::NONE));
    }
}

// A NaN keeps its sign and leading payload bits across formats. Narrowing
// drops the low payload bits, and a signalling source raises IE.
#[test]
fn a_nan_keeps_its_leading_payload_across_formats() {
    assert_eq!(
        double::to_single(Double(0xFFFC_0000_2000_0000)),
        Computed::Finished(Single(0xFFE0_0001), Exceptions::NONE)
    );
    assert_eq!(
        double::to_single(Double(0x7FF4_0000_0000_0001)),
        Computed::Finished(Single(0x7FE0_0000), Exceptions::IE)
    );
    assert_eq!(
        double::from_single(Single(0x7FA0_0001)),
        (Double(0x7FFC_0000_2000_0000), Exceptions::IE)
    );
}

// Returns the value (-1)^negative × significand × 2^(exponent − 63).
fn x(negative: bool, exponent: i32, significand: u64) -> Extended {
    Extended {
        sign_exponent: u16::from(negative) << 15 | (exponent + 16383) as u16,
        significand,
    }
}

// Rounds a result that must be exact and returns its value.
fn exact(computed: Computed<Extended>) -> Extended {
    let rounded = computed.settle(|u| extended::round(u, Rounding::Nearest, Precision::Extended));
    assert_eq!(rounded.exceptions, Exceptions::NONE, "an exact result");
    rounded.value
}

#[test]
fn scale_moves_the_exponent_by_the_truncated_count() {
    let mut rng = Rng(0x5CA1_E5CA_1E5C_A1E5);
    for _ in 0..200_000 {
        let negative = rng.next() & 1 == 1;
        let a = x(
            negative,
            (rng.next() % 2001) as i32 - 1000,
            pattern(&mut rng),
        );
        let n = (rng.next() % 4001) as i64 - 2000;
        // Bits below the units place change b without changing its
        // truncation.
        let b = if n == 0 {
            x(
                rng.next() & 1 == 1,
                -1 - (rng.next() % 40) as i32,
                pattern(&mut rng),
            )
        } else {
            let whole = Extended::from_i64(n);
            let units = whole.exponent() - 16383;
            Extended {
                significand: whole.significand | rng.next() >> (units + 1),
                ..whole
            }
        };
        let expected = x(negative, a.exponent() - 16383 + n as i32, a.significand);
        assert_eq!(exact(extended::scale(a, b)), expected, "{a:?} by {b:?}");
    }
}

#[test]
fn scale_handles_zeros_infinities_and_nans() {
    let (two, zero) = (Extended::from_i64(2), Extended::zero(false));
    let (infinity, minus_infinity) = (Extended::infinity(false), Extended::infinity(true));
    let finished = |value, raised| Computed::Finished(value, raised);
    for (a, b, expected) in [
        (
            infinity,
            minus_infinity,
            finished(extended::DEFAULT_NAN, Exceptions::IE),
        ),
        (
            zero,
            infinity,
            finished(extended::DEFAULT_NAN, Exceptions::IE),
        ),
        (two, minus_infinity, finished(zero, Exceptions::NONE)),
        (
            Extended::from_i64(-2),
            infinity,
            finished(minus_infinity, Exceptions::NONE),
        ),
        (infinity, two, finished(infinity, Exceptions::NONE)),
        (
            Extended::zero(true),
            two,
            finished(Extended::zero(true), Exceptions::NONE),
        ),
    ] {
        assert_eq!(extended::scale(a, b), expected, "{a:?} by {b:?}");
    }
    let signalling = x(false, 16384, 0xA000_0000_0000_0000);
    let quieted = Extended {
        significand: 0xE000_0000_0000_0000,
        ..signalling
    };
    assert_eq!(
        extended::scale(two, signalling),
        finished(quieted, Exceptions::IE)
    );
}

// A zero count returns a denormal unchanged, even with UE unmasked. A count of
// 0.5 truncates to zero but still takes the unmasked underflow response, with
// UE and no PE.
#[test]
fn scale_by_zero_leaves_a_denormal_without_underflow() {
    let denormal = Extended {
        sign_exponent: 0x8000,
        significand: 0x413E_A763_4D79_1317,
    };
    for zero in [Extended::zero(false), Extended::zero(true)] {
        assert_eq!(
            extended::scale(denormal, zero),
            Computed::Finished(denormal, Exceptions::NONE)
        );
    }
    let Computed::Unfinished(u) = extended::scale(denormal, x(false, -1, 1 << 63)) else {
        panic!("a fractional count still needs a range response");
    };
    let unmasked = extended::round_unmasked(u, Rounding::Nearest, Precision::Extended);
    assert_eq!(
        (unmasked.value, unmasked.exceptions),
        (
            Extended {
                sign_exponent: 0xE000,
                significand: 0x827D_4EC6_9AF2_262E,
            },
            Exceptions::UE
        )
    );
}

#[test]
fn extract_splits_a_value_that_scale_rebuilds() {
    let mut rng = Rng(0xE7A1_C7E7_A1C7_E7A1);
    for i in 0..200_000 {
        let negative = rng.next() & 1 == 1;
        // Every fourth value is a denormal.
        let a = if i % 4 == 0 {
            Extended {
                sign_exponent: u16::from(negative) << 15,
                significand: pattern(&mut rng) >> (1 + rng.next() % 63),
            }
        } else {
            x(
                negative,
                (rng.next() % 32_765) as i32 - 16_382,
                pattern(&mut rng),
            )
        };
        let (exponent, significand, raised) = extended::extract(a);
        assert_eq!(raised, Exceptions::NONE);
        assert_eq!(significand.sign_exponent, u16::from(negative) << 15 | 16383);
        assert_eq!(exact(extended::scale(significand, exponent)), a);
    }
    let zero = Extended::zero(true);
    assert_eq!(
        extended::extract(zero),
        (Extended::infinity(true), zero, Exceptions::ZE)
    );
    let infinity = Extended::infinity(true);
    assert_eq!(
        extended::extract(infinity),
        (Extended::infinity(false), infinity, Exceptions::NONE)
    );
}

// Returns a remainder's value in units of 2^(exponent − 63), signed relative
// to `sign`: positive when the remainder has that sign.
fn units(r: Extended, exponent: i32, sign: bool) -> i128 {
    if r.is_zero() {
        return 0;
    }
    let shift = exponent - (r.exponent() - 16383);
    assert!((0..64).contains(&shift), "a remainder below the divisor");
    let magnitude = i128::from(r.significand >> shift);
    assert_eq!(
        magnitude << shift,
        i128::from(r.significand),
        "a whole number of units"
    );
    if r.negative() == sign {
        magnitude
    } else {
        -magnitude
    }
}

#[test]
fn remainder_satisfies_the_division_identity() {
    let mut rng = Rng(0x2E3A_17DE_2E3A_17DE);
    for _ in 0..200_000 {
        let (a_negative, b_negative) = (rng.next() & 1 == 1, rng.next() & 1 == 1);
        let exponent = (rng.next() % 201) as i32 - 100;
        let apart = (rng.next() % 63) as i32;
        let (ma, mb) = (pattern(&mut rng), pattern(&mut rng));
        let (a, b) = (
            x(a_negative, exponent + apart, ma),
            x(b_negative, exponent, mb),
        );
        // In units of b's last place, a is ma × 2^apart and b is mb.
        let (whole, divisor) = (i128::from(ma) << apart, i128::from(mb));
        for nearest in [false, true] {
            let (computed, reduction) = if nearest {
                extended::remainder_nearest(a, b)
            } else {
                extended::remainder(a, b)
            };
            let Some(Reduction::Complete(quotient)) = reduction else {
                panic!("a complete reduction of {a:?} by {b:?}");
            };
            let r = exact(computed);
            let rest = units(r, exponent, a_negative);
            assert_eq!(whole, i128::from(quotient) * divisor + rest);
            if r.is_zero() {
                assert_eq!(r.negative(), a_negative);
            }
            if nearest {
                assert!(2 * rest.abs() < divisor || 2 * rest.abs() == divisor && quotient & 1 == 0);
            } else {
                assert!((0..divisor).contains(&rest));
            }
        }
    }
}

// Returns ma × 2^apart modulo mb.
fn power_remainder(ma: u64, apart: u32, mb: u64) -> u128 {
    let mb = u128::from(mb);
    let mut value = u128::from(ma) % mb;
    for _ in 0..apart {
        value = value * 2 % mb;
    }
    value
}

#[test]
fn repeated_partial_remainders_reach_the_full_remainder() {
    let mut rng = Rng(0x9A27_1A19_A271_A19A);
    for _ in 0..20_000 {
        let a_negative = rng.next() & 1 == 1;
        let apart = 64 + (rng.next() % 400) as i32;
        let (ma, mb) = (pattern(&mut rng), pattern(&mut rng));
        let (a, b) = (x(a_negative, apart - 200, ma), x(false, -200, mb));
        let rest = power_remainder(ma, apart as u32, mb) as i128;
        let divisor = i128::from(mb);
        for nearest in [false, true] {
            let mut value = a;
            let mut steps = 0;
            let quotient = loop {
                let (computed, reduction) = if nearest {
                    extended::remainder_nearest(value, b)
                } else {
                    extended::remainder(value, b)
                };
                value = exact(computed);
                steps += 1;
                assert!(steps <= 1 + (apart as usize - 32) / 32, "{a:?} by {b:?}");
                match reduction {
                    Some(Reduction::Complete(quotient)) => break quotient,
                    Some(Reduction::Partial) => {}
                    None => panic!("a reduction of {a:?} by {b:?}"),
                }
            };
            let expected =
                if nearest && (2 * rest > divisor || 2 * rest == divisor && quotient & 1 == 1) {
                    rest - divisor
                } else {
                    rest
                };
            assert_eq!(units(value, -200, a_negative), expected, "{a:?} by {b:?}");
        }
    }
}

#[test]
fn packed_decimals_round_trip() {
    let mut rng = Rng(0xBCD0_BCD0_BCD0_BCD0);
    for _ in 0..200_000 {
        let magnitude = rng.next() % 1_000_000_000_000_000_000;
        let negative = rng.next() & 1 == 1;
        let mut bytes = [0u8; 10];
        let mut rest = magnitude;
        for b in &mut bytes[..9] {
            *b = (rest % 10) as u8 | ((rest / 10 % 10) as u8) << 4;
            rest /= 100;
        }
        bytes[9] = u8::from(negative) << 7;
        let value = extended::from_bcd(bytes);
        let signed = Extended::from_i64(magnitude as i64);
        assert_eq!(value.significand, signed.significand);
        assert_eq!(
            value.sign_exponent,
            signed.sign_exponent | u16::from(negative) << 15
        );
        for rounding in ROUNDINGS {
            assert_eq!(
                extended::to_bcd(value, rounding),
                Rounded::exact(bytes, Exceptions::NONE)
            );
        }
    }
}

#[test]
fn packed_decimal_stores_round_and_reject() {
    let indefinite = Rounded::exact([0, 0, 0, 0, 0, 0, 0, 0xC0, 0xFF, 0xFF], Exceptions::IE);
    let two_and_a_half = x(false, 1, 0xA000_0000_0000_0000);
    let rounded = |digit: u8, negative: bool, up: bool| Rounded {
        value: [digit, 0, 0, 0, 0, 0, 0, 0, 0, u8::from(negative) << 7],
        exceptions: Exceptions::PE,
        rounded_up: up,
        tiny: false,
    };
    assert_eq!(
        extended::to_bcd(two_and_a_half, Rounding::Nearest),
        rounded(2, false, false)
    );
    assert_eq!(
        extended::to_bcd(two_and_a_half, Rounding::Up),
        rounded(3, false, true)
    );
    let minus_half = x(true, -1, 1 << 63);
    assert_eq!(
        extended::to_bcd(minus_half, Rounding::Nearest),
        rounded(0, true, false)
    );
    let too_large = Extended::from_i64(1_000_000_000_000_000_000);
    assert_eq!(extended::to_bcd(too_large, Rounding::Nearest), indefinite);
    for value in [Extended::infinity(false), extended::DEFAULT_NAN] {
        assert_eq!(extended::to_bcd(value, Rounding::Nearest), indefinite);
    }
}

// The classes and condition codes below were read from a host x87 with FXAM.
#[test]
fn examine_classifies_every_encoding_as_fxam_does() {
    use extended::Class::{Denormal, Infinity, Nan, Normal, Unsupported, Zero};
    let cases = [
        (Extended::zero(false), Zero, 0b100),
        (
            Extended {
                sign_exponent: 0,
                significand: 1,
            },
            Denormal,
            0b110,
        ),
        (
            Extended {
                sign_exponent: 0,
                significand: 1 << 63,
            },
            Denormal,
            0b110,
        ),
        (
            Extended {
                sign_exponent: 0x3FFF,
                significand: 1 << 63,
            },
            Normal,
            0b010,
        ),
        (
            Extended {
                sign_exponent: 0x3FFF,
                significand: 0,
            },
            Unsupported,
            0b000,
        ),
        (
            Extended {
                sign_exponent: 0x3FFF,
                significand: 1,
            },
            Unsupported,
            0b000,
        ),
        (
            Extended {
                sign_exponent: 0x0001,
                significand: 1,
            },
            Unsupported,
            0b000,
        ),
        (
            Extended {
                sign_exponent: 0x7FFF,
                significand: 1 << 63,
            },
            Infinity,
            0b011,
        ),
        (
            Extended {
                sign_exponent: 0x7FFF,
                significand: 0,
            },
            Unsupported,
            0b000,
        ),
        (
            Extended {
                sign_exponent: 0x7FFF,
                significand: 0xC000_0000_0000_0000,
            },
            Nan,
            0b001,
        ),
        (
            Extended {
                sign_exponent: 0x7FFF,
                significand: 0xA000_0000_0000_0000,
            },
            Nan,
            0b001,
        ),
        (
            Extended {
                sign_exponent: 0x7FFF,
                significand: 0x4000_0000_0000_0000,
            },
            Unsupported,
            0b000,
        ),
        (
            Extended {
                sign_exponent: 0x7FFF,
                significand: 1,
            },
            Unsupported,
            0b000,
        ),
    ];
    for (value, class, codes) in cases {
        for negative in [false, true] {
            let value = Extended {
                sign_exponent: value.sign_exponent | u16::from(negative) << 15,
                ..value
            };
            assert_eq!(extended::classify(value), class, "{value:?}");
            assert_eq!(class.codes(), codes, "{value:?}");
        }
    }
}

#[test]
fn comparison_codes_follow_fcom() {
    use crate::Relation::{Equal, Greater, Less, Unordered};
    let codes = [Greater, Less, Equal, Unordered].map(extended::relation_codes);
    assert_eq!(codes, [0b000, 0b001, 0b100, 0b111]);
}

#[test]
fn abs_and_negate_keep_nan_payloads_without_exceptions() {
    let nan = Extended {
        sign_exponent: 0xFFFF,
        significand: 0xA123_4567_89AB_CDEF,
    };
    assert_eq!(
        extended::abs(nan),
        Extended {
            sign_exponent: 0x7FFF,
            ..nan
        }
    );
    assert_eq!(
        extended::negate(nan),
        Extended {
            sign_exponent: 0x7FFF,
            ..nan
        }
    );
    assert_eq!(extended::negate(extended::negate(nan)), nan);
    assert_eq!(
        extended::negate(Extended::zero(false)),
        Extended::zero(true)
    );
    assert_eq!(extended::abs(Extended::zero(true)), Extended::zero(false));
    // A positive operand stays positive, so abs differs from negate.
    let positive = Extended {
        sign_exponent: 0x7FFF,
        ..nan
    };
    assert_eq!(extended::abs(positive), positive);
    assert_eq!(extended::abs(Extended::zero(false)), Extended::zero(false));
    assert_eq!(
        extended::negate(positive),
        Extended {
            sign_exponent: 0xFFFF,
            ..nan
        }
    );
}

// The constant loads were read from a host x87 under each rounding control.
#[test]
fn constants_round_with_the_control_word_as_the_host_does() {
    use extended::Constant::{LnTwo, Log2E, Log2Ten, Log10Two, One, Pi, Zero};
    // Nearest, down, up, toward zero.
    let table = [
        (One, [(0x3FFF, 1u64 << 63); 4]),
        (Zero, [(0, 0); 4]),
        (
            Log2Ten,
            [
                (0x4000, 0xD49A_784B_CD1B_8AFE),
                (0x4000, 0xD49A_784B_CD1B_8AFE),
                (0x4000, 0xD49A_784B_CD1B_8AFF),
                (0x4000, 0xD49A_784B_CD1B_8AFE),
            ],
        ),
        (
            Log2E,
            [
                (0x3FFF, 0xB8AA_3B29_5C17_F0BC),
                (0x3FFF, 0xB8AA_3B29_5C17_F0BB),
                (0x3FFF, 0xB8AA_3B29_5C17_F0BC),
                (0x3FFF, 0xB8AA_3B29_5C17_F0BB),
            ],
        ),
        (
            Pi,
            [
                (0x4000, 0xC90F_DAA2_2168_C235),
                (0x4000, 0xC90F_DAA2_2168_C234),
                (0x4000, 0xC90F_DAA2_2168_C235),
                (0x4000, 0xC90F_DAA2_2168_C234),
            ],
        ),
        (
            Log10Two,
            [
                (0x3FFD, 0x9A20_9A84_FBCF_F799),
                (0x3FFD, 0x9A20_9A84_FBCF_F798),
                (0x3FFD, 0x9A20_9A84_FBCF_F799),
                (0x3FFD, 0x9A20_9A84_FBCF_F798),
            ],
        ),
        (
            LnTwo,
            [
                (0x3FFE, 0xB172_17F7_D1CF_79AC),
                (0x3FFE, 0xB172_17F7_D1CF_79AB),
                (0x3FFE, 0xB172_17F7_D1CF_79AC),
                (0x3FFE, 0xB172_17F7_D1CF_79AB),
            ],
        ),
    ];
    for (constant, expected) in table {
        for (bits, (sign_exponent, significand)) in (0..4u8).zip(expected) {
            assert_eq!(
                extended::constant(constant, rounding_from_bits(bits)),
                Extended {
                    sign_exponent,
                    significand
                },
                "{constant:?} rounding control {bits}"
            );
        }
    }
}

// FIST to a 16-bit integer is the 64-bit conversion narrowed to the destination:
// a value outside the range gives the 16-bit indefinite with IE alone, and an
// inexact in-range value keeps the rounding flag.
#[test]
fn to_i16_is_the_narrowed_64_bit_conversion() {
    let mut rng = Rng(0x1616_1616_ABCD_EF01);
    let boundary = |negative: bool, exponent: u16, significand: u64| Extended {
        sign_exponent: u16::from(negative) << 15 | exponent,
        significand,
    };
    let mut values = vec![
        Extended::from_i64(32767),
        Extended::from_i64(32768),
        Extended::from_i64(-32768),
        Extended::from_i64(-32769),
        boundary(false, 0x400D, 0xFFFF_0000_0000_0000),
        boundary(false, 0x400D, 0xFFFF_8000_0000_0000),
        boundary(true, 0x400D, 0xFFFF_8000_0000_0000),
        boundary(true, 0x400E, 0x8000_0000_0000_0000),
        boundary(true, 0x400E, 0x8000_8000_0000_0000),
        Extended::infinity(false),
        Extended::infinity(true),
        extended::DEFAULT_NAN,
        Extended::zero(true),
    ];
    for _ in 0..200_000 {
        let exponent = 0x3FF0 + (rng.next() % 40) as u16;
        values.push(boundary(
            rng.next() & 1 == 1,
            exponent,
            rng.next() | 1 << 63,
        ));
    }
    for value in values {
        for rounding in ROUNDINGS {
            let narrow = extended::to_i16(value, rounding);
            let wide = extended::to_i64(value, rounding);
            match i16::try_from(wide.value) {
                Ok(v) if !wide.exceptions.contains(Exceptions::IE) => {
                    assert_eq!(narrow.value, v, "{value:?} {rounding:?}");
                    assert_eq!(narrow.exceptions, wide.exceptions, "{value:?} {rounding:?}");
                    assert_eq!(narrow.rounded_up, wide.rounded_up, "{value:?} {rounding:?}");
                }
                _ => {
                    assert_eq!(narrow.value, i16::MIN, "{value:?} {rounding:?}");
                    assert_eq!(narrow.exceptions, Exceptions::IE, "{value:?} {rounding:?}");
                    assert!(!narrow.rounded_up, "{value:?} {rounding:?}");
                }
            }
        }
    }
}

// Read from an Intel Xeon and from an AMD host with UE unmasked: a zero count
// returns a denormal operand unchanged on Intel, and AMD raises UE.
#[test]
fn scale_by_a_zero_count_returns_the_operand_without_exceptions() {
    let denormal = Extended {
        sign_exponent: 0x8000,
        significand: 0x413E_A763_4D79_1317,
    };
    for zero in [Extended::zero(false), Extended::zero(true)] {
        assert_eq!(
            extended::scale(denormal, zero),
            Computed::Finished(denormal, Exceptions::NONE)
        );
    }
    // A fractional count truncates to zero but still goes through rounding, so an
    // unmasked UE sees the tiny result.
    let half = x(false, -1, 1 << 63);
    assert!(matches!(
        extended::scale(denormal, half),
        Computed::Unfinished(_)
    ));
}

// Expected values written out, so a defect in the 64-bit conversion cannot pass
// through the narrowing oracle: 32767.5 and 32767.75 both round to 32768 under
// nearest, which overflows, and to 32767 under down and toward zero.
#[test]
fn to_i16_boundaries_have_written_out_results() {
    let tie = Extended {
        sign_exponent: 0x400D,
        significand: 0xFFFF_0000_0000_0000,
    };
    let tie_nearest = extended::to_i16(tie, Rounding::Nearest);
    assert_eq!(
        (tie_nearest.value, tie_nearest.exceptions),
        (i16::MIN, Exceptions::IE)
    );
    assert_eq!(extended::to_i16(tie, Rounding::Down).value, 32767);
    let half_up = Extended {
        sign_exponent: 0x400D,
        significand: 0xFFFF_8000_0000_0000,
    };
    let near = extended::to_i16(half_up, Rounding::Nearest);
    assert_eq!(
        (near.value, near.exceptions, near.rounded_up),
        (i16::MIN, Exceptions::IE, false)
    );
    let down = extended::to_i16(half_up, Rounding::Down);
    assert_eq!(
        (down.value, down.exceptions, down.rounded_up),
        (32767, Exceptions::PE, false)
    );
    let toward_zero = extended::to_i16(half_up, Rounding::TowardZero);
    assert_eq!(toward_zero.value, 32767);
    let minus_half = Extended {
        sign_exponent: 0xC00E,
        significand: 0x8000_8000_0000_0000,
    };
    // -32768.5 ties to the even -32768, which fits, and rounds down to -32769,
    // which does not.
    let tie = extended::to_i16(minus_half, Rounding::Nearest);
    assert_eq!(
        (tie.value, tie.exceptions, tie.rounded_up),
        (i16::MIN, Exceptions::PE, false)
    );
    let below = extended::to_i16(minus_half, Rounding::Down);
    assert_eq!(
        (below.value, below.exceptions, below.rounded_up),
        (i16::MIN, Exceptions::IE, false)
    );
    let exact = extended::to_i16(Extended::from_i64(-32768), Rounding::Nearest);
    assert_eq!(
        (exact.value, exact.exceptions, exact.rounded_up),
        (i16::MIN, Exceptions::NONE, false)
    );
    for special in [
        Extended::infinity(false),
        Extended::infinity(true),
        extended::DEFAULT_NAN,
    ] {
        let r = extended::to_i16(special, Rounding::Nearest);
        assert_eq!((r.value, r.exceptions), (i16::MIN, Exceptions::IE));
    }
}
