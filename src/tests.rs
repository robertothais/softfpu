// Tests for value types, flags, arithmetic, rounding and conversions.
// An integer model checks conversion results. Separate tests run
// operations on arbitrary bit patterns, including noncanonical encodings,
// and check that they complete without panicking.

use crate::test_util::{PRECISIONS, ROUNDINGS, Rng, pattern};
use crate::x86::{self, Real, X86};
use crate::{
    Category, Computed, Double, Extended, Flags, InvalidConversion, Precision, Relation, Rounded,
    Rounding, Single, Tininess, Unrounded,
};

#[test]
fn flags_are_a_set() {
    let all = [
        Flags::INVALID,
        Flags::DIVIDE_BY_ZERO,
        Flags::OVERFLOW,
        Flags::UNDERFLOW,
        Flags::INEXACT,
    ];
    for set in 0u32..32 {
        let mut union = Flags::NONE;
        for (k, flag) in all.iter().enumerate() {
            if set >> k & 1 == 1 {
                union |= *flag;
            }
        }
        for (k, flag) in all.iter().enumerate() {
            assert_eq!(union.contains(*flag), set >> k & 1 == 1);
        }
        assert_eq!(union.when(true), union);
        assert_eq!(union.when(false), Flags::NONE);
        assert!(union.contains(Flags::NONE));
    }
}

#[test]
fn ten_bytes_round_trip() {
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    for _ in 0..100_000 {
        let value = Extended {
            sign_exponent: rng.next() as u16,
            significand: rng.next(),
        };
        let bytes = value.to_bytes();
        assert_eq!(Extended::from_bytes(bytes), value);
        assert_eq!(
            u64::from_le_bytes(bytes[..8].try_into().unwrap_or([0; 8])),
            value.significand
        );
        assert_eq!(
            u16::from_le_bytes([bytes[8], bytes[9]]),
            value.sign_exponent
        );
    }
}

#[test]
fn accessors() {
    let one = Extended {
        sign_exponent: 0x3FFF,
        significand: 1 << 63,
    };
    assert_eq!(one.normalized(), Some((0x3FFF, 1 << 63)));
    assert_eq!(Extended::zero(true).normalized(), None);
    let denormal = Extended {
        sign_exponent: 0x8000,
        significand: 1,
    };
    assert_eq!(denormal.normalized(), Some((1 - 63, 1 << 63)));
    assert!(
        denormal.negative() && !denormal.is_zero() && !denormal.is_nan() && !denormal.is_infinity()
    );
    assert!(Extended::infinity(false).is_infinity() && Extended::zero(false).is_zero());
    assert!(
        x86::extended::DEFAULT_NAN.is_nan()
            && !x86::extended::is_signalling_nan(x86::extended::DEFAULT_NAN)
    );
    assert!(
        Single(0x7FA0_0000).is_nan() && <Single as Real>::is_signalling_nan(Single(0x7FA0_0000))
    );
    assert!(
        !<Single as Real>::is_signalling_nan(Single::DEFAULT_NAN) && !Single(0x7F80_0000).is_nan()
    );
    assert_eq!(
        (
            Single(0xBF80_0000).negative(),
            Single(0xBF80_0000).exponent(),
            Single(0xBF80_0001).fraction()
        ),
        (true, 127, 1)
    );
    assert_eq!(
        (
            Double(1 << 63).negative(),
            Double(0x3FF0 << 48).exponent(),
            Double(5).fraction()
        ),
        (true, 1023, 5)
    );
    assert!(
        Double(0x7FF0_0000_0000_0001).is_nan()
            && <Double as Real>::is_signalling_nan(Double(0x7FF0_0000_0000_0001))
    );
    assert!(Single(1).is_denormal() && Single(0x8040_0000).is_denormal());
    assert!(!Single(0).is_denormal() && !Single(0x0080_0000).is_denormal());
    assert!(Double(1).is_denormal() && !Double(1 << 52).is_denormal());
    assert!(!Double(1 << 63).is_denormal());
    assert_eq!(
        (Single::zero(false), Single::zero(true)),
        (Single(0), Single(0x8000_0000))
    );
    assert_eq!(
        (Double::zero(false), Double::zero(true)),
        (Double(0), Double(1 << 63))
    );
}

#[test]
fn extended_encodings_classify_and_canonicalize() {
    let e = |sign_exponent, significand| Extended {
        sign_exponent,
        significand,
    };
    let unsupported = [
        e(0x3FFF, 1 << 62),               // unnormal
        e(0x7FFF, 0),                     // pseudo-infinity
        e(0x7FFF, 0x4000_0000_0000_0001), // pseudo-NaN
    ];
    for value in unsupported {
        assert_eq!(value.classify(), Category::Unsupported);
        assert_eq!(value.canonical(), None);
        assert!(!value.is_denormal());
    }
    let canonical = [
        (e(0x8000, 0), Category::Zero),
        (e(0x0000, 1), Category::Denormal),
        (e(0x3FFF, 1 << 63), Category::Normal),
        (e(0xFFFF, 1 << 63), Category::Infinity),
        (e(0x7FFF, 0xC000_0000_0000_0000), Category::Nan),
        (e(0x7FFF, 0x8000_0000_0000_0001), Category::Nan),
    ];
    for (value, category) in canonical {
        assert_eq!(value.classify(), category);
        assert_eq!(value.canonical(), Some(value));
        assert_eq!(value.is_denormal(), category == Category::Denormal);
    }
    // A pseudo-denormal is a denormal whose canonical form has exponent one.
    let pseudo = e(0x8000, 1 << 63 | 5);
    assert_eq!(pseudo.classify(), Category::Denormal);
    assert!(pseudo.is_denormal());
    assert_eq!(pseudo.canonical(), Some(e(0x8001, 1 << 63 | 5)));

    let mut rng = Rng(0x2545_F491_4F6C_DD1D);
    for _ in 0..100_000 {
        let value = e(rng.next() as u16, rng.next());
        let category = value.classify();
        assert_eq!(value.is_zero(), category == Category::Zero);
        assert_eq!(value.is_nan(), category == Category::Nan);
        assert_eq!(value.is_infinity(), category == Category::Infinity);
        assert_eq!(
            value.canonical().is_none(),
            category == Category::Unsupported
        );
    }
}

#[test]
fn adjacent_values_match_the_binary_formats() {
    macro_rules! check {
        ($format:ident, $native:ty) => {{
            let min_normal = <$native>::MIN_POSITIVE.to_bits();
            let infinity = <$native>::INFINITY.to_bits();
            for sign in [0, (-0.0 as $native).to_bits()] {
                for magnitude in [
                    0,
                    1,
                    min_normal - 1,
                    min_normal,
                    (1.0 as $native).to_bits(),
                    infinity - 1,
                    infinity,
                ] {
                    let bits = sign | magnitude;
                    let value = <$native>::from_bits(bits);
                    assert_eq!($format(bits).next_up().0, value.next_up().to_bits());
                    assert_eq!($format(bits).next_down().0, value.next_down().to_bits());
                }

                for nan in [infinity | 1, <$native>::NAN.to_bits() | 17] {
                    let value = $format(sign | nan);
                    assert_eq!(value.next_up(), value);
                    assert_eq!(value.next_down(), value);
                }
            }
        }};
    }

    check!(Single, f32);
    check!(Double, f64);
}

// Rounds exact intermediates built by hand and checks the results.
#[test]
fn hand_built_intermediates() {
    // 1.0 is exact at every precision and in every mode.
    for rounding in ROUNDINGS {
        let one: Unrounded<Extended> = Unrounded::from_words(false, 0, 1 << 63, 0);
        for precision in PRECISIONS {
            let r = one.round(rounding, precision, Tininess::AfterRounding);
            assert_eq!(
                (
                    r.value.sign_exponent,
                    r.value.significand,
                    r.flags,
                    r.rounded_up,
                    r.tiny
                ),
                (0x3FFF, 1 << 63, Flags::NONE, false, false)
            );
        }
    }
    // 2^-150 is half the smallest binary32 denormal. It is a tie, so it rounds
    // to zero to nearest and to the smallest denormal upward. It is tiny in
    // both cases.
    let half: Unrounded<Single> = Unrounded::from_words(false, -150, 1 << 63, 0);
    let nearest = half.round(Rounding::Nearest, Tininess::AfterRounding);
    assert_eq!(
        (
            nearest.value,
            nearest.flags,
            nearest.rounded_up,
            nearest.tiny
        ),
        (Single(0), Flags::UNDERFLOW | Flags::INEXACT, false, true)
    );
    let up = half.round(Rounding::Up, Tininess::BeforeRounding);
    assert_eq!(
        (up.value, up.flags, up.rounded_up, up.tiny),
        (Single(1), Flags::UNDERFLOW | Flags::INEXACT, true, true)
    );
    // At the maximum input exponent, rounding this negative value upward
    // gives the most negative finite binary64 value. Rounding down gives −∞.
    let huge: Unrounded<Double> = Unrounded::from_words(true, 1 << 20, u64::MAX, 0);
    assert_eq!(
        huge.round(Rounding::Up, Tininess::AfterRounding).value,
        Double(0xFFEF_FFFF_FFFF_FFFF)
    );
    assert_eq!(
        huge.round(Rounding::Down, Tininess::AfterRounding).value,
        Double(0xFFF0_0000_0000_0000)
    );
    // At the minimum input exponent, round-to-nearest gives +0 with underflow
    // and inexact.
    let minute: Unrounded<Extended> = Unrounded::from_words(false, -(1 << 20), 1 << 63, 0);
    let r = minute.round(
        Rounding::Nearest,
        Precision::Double,
        Tininess::AfterRounding,
    );
    assert_eq!(
        (r.value, r.flags, r.tiny),
        (
            Extended::zero(false),
            Flags::UNDERFLOW | Flags::INEXACT,
            true
        )
    );
    // The value lies just below 2^emin and rounds up to it. It is tiny before
    // rounding and not tiny after.
    let edge: Unrounded<Double> = Unrounded::from_words(false, -1023, u64::MAX, 0);
    let after = edge.round(Rounding::Nearest, Tininess::AfterRounding);
    let before = edge.round(Rounding::Nearest, Tininess::BeforeRounding);
    assert_eq!(
        (after.value, after.tiny, after.flags),
        (Double(1 << 52), false, Flags::INEXACT)
    );
    assert_eq!(
        (before.value, before.tiny, before.flags),
        (Double(1 << 52), true, Flags::UNDERFLOW | Flags::INEXACT)
    );
    // 2^-127 * (1 + 2^-23 + 2^-63) is just above the midpoint of two binary32
    // denormals, so it rounds up. Rounding it to 24 bits first would leave
    // the midpoint itself, which rounds to even.
    let above: Unrounded<Single> = Unrounded::from_words(false, -127, 1 << 63 | 1 << 40 | 1, 0);
    assert_eq!(
        above
            .round(Rounding::Nearest, Tininess::AfterRounding)
            .value,
        Single(0x0040_0001)
    );
}

const fn extended(sign_exponent: u16, significand: u64) -> Extended {
    Extended {
        sign_exponent,
        significand,
    }
}

// The first operand is a denormal, so the product comes from the slow path.
// The product is 2^-16382 * 0xa000000000000004.8000000000000008 / 2^63. The
// last set bit puts it above the midpoint of two 64-bit values, so it rounds
// up. Without that bit it would be a tie and round to even.
#[test]
fn a_slow_path_product_keeps_its_low_tail_bits() {
    let a = extended(0, 0x4000_0000_0000_0001);
    let b = extended(0x4000, 0xA000_0000_0000_0002);
    let product = a.multiply::<X86>(b).settle(|u| {
        u.round(
            Rounding::Nearest,
            Precision::Extended,
            Tininess::AfterRounding,
        )
    });
    assert_eq!(product.value, extended(1, 0xA000_0000_0000_0005));
    assert_eq!(product.flags, Flags::INEXACT);
    assert!(product.rounded_up);
}

// 1 and 1 − 2^-64 have adjacent exponents and differ by 2^-64. The
// difference is exact in either order.
#[test]
fn a_difference_of_adjacent_exponents_cancels_exactly() {
    let one = extended(0x3FFF, 1 << 63);
    let below = extended(0x3FFE, u64::MAX);
    let round = |u: Unrounded<Extended>| {
        u.round(
            Rounding::Nearest,
            Precision::Extended,
            Tininess::AfterRounding,
        )
    };
    assert_eq!(
        one.subtract::<X86>(below, Rounding::Nearest).settle(round),
        Rounded::exact(extended(0x3FBF, 1 << 63), Flags::NONE)
    );
    assert_eq!(
        below.subtract::<X86>(one, Rounding::Nearest).settle(round),
        Rounded::exact(extended(0xBFBF, 1 << 63), Flags::NONE)
    );
}

// With u = 2^-63, (1 + u)^2 exceeds 1 + 2u, so the root of 1 + 2u lies below
// 1 + u and rounds toward zero to 1.
#[test]
fn an_extended_root_just_below_a_64_bit_value_rounds_down() {
    let root = extended(0x3FFF, 1 << 63 | 2).sqrt::<X86>().settle(|u| {
        u.round(
            Rounding::TowardZero,
            Precision::Extended,
            Tininess::AfterRounding,
        )
    });
    assert_eq!(root.value, extended(0x3FFF, 1 << 63));
    assert_eq!(root.flags, Flags::INEXACT);
}

#[test]
fn settle_calls_its_closure_only_when_unfinished() {
    let finished: Computed<Single> = Computed::Finished(Single(7), Flags::INVALID);
    assert_eq!(
        finished.settle(|_| Rounded::exact(Single(0), Flags::NONE)),
        Rounded::exact(Single(7), Flags::INVALID)
    );
    let unfinished: Computed<Single> =
        Computed::Unfinished(Unrounded::from_words(false, 0, 1 << 63, 0));
    let settled = unfinished.settle(|u| u.round(Rounding::Nearest, Tininess::AfterRounding));
    assert_eq!(settled.value, Single(0x3F80_0000));
    assert_eq!(settled.map(|v| v.0).value, 0x3F80_0000);
}

// Runs every arithmetic operation on arbitrary bit patterns, the
// noncanonical 80-bit encodings included, and then every rounding. Nothing
// may panic. The test runs with overflow checks in a debug build.
#[test]
fn nothing_panics() {
    let mut rng = Rng(0x2545_F491_4F6C_DD1D);
    let extreme = |rng: &mut Rng| -> u64 {
        match rng.next() % 6 {
            0 => 0,
            1 => u64::MAX,
            2 => 1 << 63,
            3 => rng.next() >> (rng.next() % 64),
            4 => rng.next() << (rng.next() % 64),
            _ => rng.next(),
        }
    };
    for _ in 0..300_000 {
        let rounding = ROUNDINGS[(rng.next() % 4) as usize];
        let e = |rng: &mut Rng| Extended {
            sign_exponent: match rng.next() % 5 {
                0 => 0,
                1 => 0x7FFF,
                2 => 0x8000 | (rng.next() % 3) as u16,
                3 => 0x7FFE - (rng.next() % 3) as u16,
                _ => rng.next() as u16,
            },
            significand: extreme(rng),
        };
        let (a, b) = (e(&mut rng), e(&mut rng));
        for c in [
            a.add::<X86>(b, rounding),
            a.subtract::<X86>(b, rounding),
            a.multiply::<X86>(b),
            a.divide::<X86>(b),
            a.sqrt::<X86>(),
        ] {
            if let Computed::Unfinished(u) = c {
                for precision in PRECISIONS {
                    for tininess in [Tininess::BeforeRounding, Tininess::AfterRounding] {
                        let _ = u.round(rounding, precision, tininess);
                    }
                    let _ = x86::extended::round_unmasked(u, rounding, precision);
                }
            }
        }
        let _ = a.propagate_nan::<X86>(b);
        let (a, b) = (Double(extreme(&mut rng)), Double(extreme(&mut rng)));
        for c in [
            a.add::<X86>(b, rounding),
            a.subtract::<X86>(b, rounding),
            a.multiply::<X86>(b),
            a.divide::<X86>(b),
            a.sqrt::<X86>(),
        ] {
            if let Computed::Unfinished(u) = c {
                let _ = u.round(rounding, Tininess::BeforeRounding);
                let _ = u.round(rounding, Tininess::AfterRounding);
                let _ = <Double as Real>::unmasked_flags(u, rounding);
            }
        }
        let (a, b) = (
            Single(extreme(&mut rng) as u32),
            Single(extreme(&mut rng) as u32),
        );
        for c in [
            a.add::<X86>(b, rounding),
            a.subtract::<X86>(b, rounding),
            a.multiply::<X86>(b),
            a.divide::<X86>(b),
            a.sqrt::<X86>(),
        ] {
            if let Computed::Unfinished(u) = c {
                let _ = u.round(rounding, Tininess::BeforeRounding);
                let _ = u.round(rounding, Tininess::AfterRounding);
                let _ = <Single as Real>::unmasked_flags(u, rounding);
            }
        }
        // Hand-built intermediates at the ends of the allowed exponent range.
        let exponent = (rng.next() % (1 << 21)) as i32 - (1 << 20);
        let u: Unrounded<Extended> = Unrounded::from_words(
            rng.next() & 1 == 0,
            exponent,
            extreme(&mut rng) | 1 << 63,
            0,
        );
        for precision in PRECISIONS {
            let _ = u.round(rounding, precision, Tininess::AfterRounding);
            let _ = x86::extended::round_unmasked(u, rounding, precision);
        }
    }
}

// Swaps normal 80-bit operands to exercise the inline and slow paths.
// Addition must produce the same rounded result in every rounding mode.
// For subtraction, the test compares magnitudes and exception flags under
// round-to-nearest and round-toward-zero.
#[test]
fn sums_commute_after_rounding() {
    let mut rng = Rng(0x1357_9BDF_0246_8ACE);
    for _ in 0..300_000 {
        let exponent = 0x3FFF + (rng.next() % 200) as u16;
        let a = Extended {
            sign_exponent: (rng.next() as u16 & 0x8000) | exponent,
            significand: pattern(&mut rng),
        };
        let b = Extended {
            sign_exponent: (rng.next() as u16 & 0x8000) | (exponent + (rng.next() % 5) as u16 - 2),
            significand: if rng.next().is_multiple_of(3) {
                a.significand ^ (rng.next() % 4)
            } else {
                pattern(&mut rng)
            },
        };
        for rounding in ROUNDINGS {
            for precision in PRECISIONS {
                let settle = |c: Computed<Extended>| {
                    c.settle(|u| u.round(rounding, precision, Tininess::AfterRounding))
                };
                assert_eq!(
                    settle(a.add::<X86>(b, rounding)),
                    settle(b.add::<X86>(a, rounding))
                );
                // a - b and b - a are negatives of each other. They round to
                // the same magnitude in the two modes that ignore the sign.
                if matches!(rounding, Rounding::Down | Rounding::Up) {
                    continue;
                }
                let (forward, backward) = (
                    settle(a.subtract::<X86>(b, rounding)),
                    settle(b.subtract::<X86>(a, rounding)),
                );
                assert_eq!(forward.flags, backward.flags);
                assert_eq!(forward.value.significand, backward.value.significand);
                assert_eq!(
                    forward.value.sign_exponent & 0x7FFF,
                    backward.value.sign_exponent & 0x7FFF
                );
            }
        }
    }
}

// Comparisons, conversions, rounding to an integral value and the rest of the
// x86 facade.

// Checks that integers survive a round trip through each format that holds
// them exactly. Also checks that Single::from_i32 and the i64 conversions to
// binary32 and binary64 round like the conversions they stand for.
#[test]
fn integers_round_trip() {
    let mut rng = Rng(0x0F1E_2D3C_4B5A_6978);
    for i in 0..400_000u32 {
        let wide = match i % 4 {
            0 => rng.next() as i64,
            1 => (rng.next() as i64) >> (rng.next() % 64),
            2 => [0, 1, -1, i64::MAX, i64::MIN, i64::MIN + 1][(rng.next() % 6) as usize],
            _ => 1i64 << (rng.next() % 63),
        };
        let narrow = wide as i32;
        for rounding in ROUNDINGS {
            let back = Extended::from_i64(wide).to_i64(rounding);
            assert_eq!(back, Ok(Rounded::exact(wide, Flags::NONE)));
            let back = Double::from_i32(narrow).to_i32(rounding);
            assert_eq!(back, Ok(Rounded::exact(narrow, Flags::NONE)));
            // The binary64 value of a 32-bit integer is exact, so narrowing it
            // gives the binary32 value.
            let direct =
                Single::from_i32(narrow).settle(|u| u.round(rounding, Tininess::AfterRounding));
            let through = Double::from_i32(narrow)
                .to_single::<X86>()
                .settle(|u| u.round(rounding, Tininess::AfterRounding));
            assert_eq!(direct, through);
            // The extended value of a 64-bit integer is exact, so narrowing it
            // gives the binary64 and binary32 values.
            let direct =
                Double::from_i64(wide).settle(|u| u.round(rounding, Tininess::AfterRounding));
            let through = Extended::from_i64(wide)
                .to_double::<X86>()
                .settle(|u| u.round(rounding, Tininess::AfterRounding));
            assert_eq!(direct, through);
            let direct =
                Single::from_i64(wide).settle(|u| u.round(rounding, Tininess::AfterRounding));
            let through = Extended::from_i64(wide)
                .to_single::<X86>()
                .settle(|u| u.round(rounding, Tininess::AfterRounding));
            assert_eq!(direct, through);
        }
        assert_eq!(
            x86::extended::to_i64(Extended::from_i64(wide), Rounding::Nearest).value,
            wide
        );
    }
}

// Checks conversion to an integer against a model in 128-bit arithmetic. The
// values are built from an integer and a fraction of 64ths.
#[test]
fn to_integer_matches_the_model() {
    let mut rng = Rng(0x6C62_272E_07BB_0142);
    for _ in 0..400_000 {
        // value = n / 64, with n up to 2^70 in magnitude.
        let n = i128::from(rng.next() >> (rng.next() % 64))
            * [1, 64, 1 << 6, 3][(rng.next() % 4) as usize];
        let negative = rng.next() & 1 == 1;
        let magnitude = n.unsigned_abs() >> 6 << 6 | u128::from(rng.next() % 64);
        if magnitude == 0 {
            continue;
        }
        // The value is exactly representable in 80 bits when it has at most 64
        // bits.
        let length = 128 - magnitude.leading_zeros();
        if length > 64 {
            continue;
        }
        let value = Extended {
            sign_exponent: u16::from(negative) << 15 | (16383 + length as u16 - 1 - 6),
            significand: (magnitude << (64 - length)) as u64,
        };
        for rounding in ROUNDINGS {
            let (whole, rest) = (magnitude >> 6, magnitude & 63);
            let up = match rounding {
                Rounding::Nearest => rest > 32 || (rest == 32 && whole & 1 == 1),
                Rounding::TowardZero => false,
                Rounding::Down => negative && rest != 0,
                Rounding::Up => !negative && rest != 0,
            };
            let rounded = (whole + u128::from(up)) as i128 * if negative { -1 } else { 1 };
            let expect = |low: i128, high: i128| {
                if rounded < low {
                    Err(InvalidConversion::NegativeOverflow)
                } else if rounded > high {
                    Err(InvalidConversion::PositiveOverflow)
                } else {
                    Ok(Rounded {
                        value: rounded as i64,
                        flags: Flags::INEXACT.when(rest != 0),
                        rounded_up: up,
                        tiny: false,
                    })
                }
            };
            assert_eq!(
                value.to_i64(rounding),
                expect(i64::MIN.into(), i64::MAX.into())
            );
            assert_eq!(
                value.to_i32(rounding).map(|r| r.map(i64::from)),
                expect(i32::MIN.into(), i32::MAX.into())
            );
            assert_eq!(
                value.to_i16(rounding).map(|r| r.map(i64::from)),
                expect(i16::MIN.into(), i16::MAX.into())
            );
            // The test converts the same value through the narrower formats
            // when they hold it.
            if length <= 53 {
                let d = value
                    .to_double::<X86>()
                    .settle(|u| u.round(rounding, Tininess::AfterRounding));
                assert_eq!(d.flags, Flags::NONE);
                assert_eq!(
                    d.value.to_i32(rounding).map(|r| r.map(i64::from)),
                    expect(i32::MIN.into(), i32::MAX.into())
                );
                assert_eq!(Extended::from_double::<X86>(d.value), (value, Flags::NONE));
            }
            if length <= 24 {
                let s = value
                    .to_single::<X86>()
                    .settle(|u| u.round(rounding, Tininess::AfterRounding));
                assert_eq!(s.flags, Flags::NONE);
                assert_eq!(
                    s.value.to_i32(rounding).map(|r| r.map(i64::from)),
                    expect(i32::MIN.into(), i32::MAX.into())
                );
                assert_eq!(Extended::from_single::<X86>(s.value), (value, Flags::NONE));
                assert_eq!(
                    Double::from_single::<X86>(s.value).0,
                    value
                        .to_double::<X86>()
                        .settle(|u| u.round(rounding, Tininess::AfterRounding))
                        .value
                );
            }
            // Rounding to an integral value agrees with the integer.
            let integral = value.round_to_integral::<X86>(rounding);
            assert_eq!(
                (integral.flags, integral.rounded_up),
                (Flags::INEXACT.when(rest != 0), up)
            );
            if whole + u128::from(up) == 0 {
                assert_eq!(integral.value, Extended::zero(negative));
            } else if let Ok(r) = value.to_i64(rounding) {
                assert_eq!(integral.value, Extended::from_i64(r.value));
            }
        }
    }
}

// Checks compare against the order of the values widened to 80 bits. There
// the sign, the exponent field and the significand decide the order.
#[test]
fn compare_is_consistent_across_formats() {
    let mut rng = Rng(0x7A5C_3E19_D4B8_F062);
    let single = |rng: &mut Rng| {
        let x = rng.next();
        match x % 8 {
            0 => Single((x >> 32) as u32 & 0x8000_0000),
            1 => Single((x >> 32) as u32 & 0x807F_FFFF),
            2 => Single((x >> 32) as u32 | 0x7F80_0000),
            3 => Single((x >> 32) as u32 & 0xFF80_0000),
            _ => Single((x >> 32) as u32),
        }
    };
    for _ in 0..600_000 {
        let a = single(&mut rng);
        let b = if rng.next().is_multiple_of(4) {
            Single(a.0 ^ (rng.next() % 4) as u32 ^ ((rng.next() & 1) as u32) << 31)
        } else {
            single(&mut rng)
        };
        let signalling = rng.next() & 1 == 1;
        let narrow = a.compare::<X86>(b, signalling);
        let (da, db) = (
            Double::from_single::<X86>(a).0,
            Double::from_single::<X86>(b).0,
        );
        let (ea, eb) = (
            Extended::from_single::<X86>(a).0,
            Extended::from_single::<X86>(b).0,
        );
        let unordered = a.is_nan() | b.is_nan();
        assert_eq!(narrow.0 == Relation::Unordered, unordered);
        if unordered {
            let signals =
                <Single as Real>::is_signalling_nan(a) | <Single as Real>::is_signalling_nan(b);
            assert_eq!(narrow.1, Flags::INVALID.when(signalling | signals));
        } else {
            assert_eq!(narrow.1, Flags::NONE);
            assert_eq!(da.compare::<X86>(db, signalling), narrow);
            assert_eq!(ea.compare::<X86>(eb, signalling), narrow);
            // The relation is antisymmetric.
            let reverse = match narrow.0 {
                Relation::Less => Relation::Greater,
                Relation::Greater => Relation::Less,
                other => other,
            };
            assert_eq!(b.compare::<X86>(a, signalling).0, reverse);
            assert_eq!(
                x86::extended::compare(ea, eb, signalling),
                (narrow.0, Flags::NONE)
            );
        }
    }
}

// Checks the facade's integer indefinite. Also runs the conversions,
// rounding to an integral value and compare, in the core and in the facade,
// on arbitrary bit patterns, and none of them may panic.
#[test]
fn conversions_do_not_panic() {
    assert_eq!(
        <Single as Real>::to_i32(Single(0x7FC0_0000), Rounding::Nearest),
        x86::Rounded::exact(i32::MIN, Flags::INVALID)
    );
    assert_eq!(
        <Double as Real>::to_i32(Double(0x41E0_0000_0000_0000), Rounding::Nearest),
        x86::Rounded::exact(i32::MIN, Flags::INVALID)
    );
    assert_eq!(
        <Double as Real>::to_i32(Double(0xC1E0_0000_0000_0000), Rounding::Nearest),
        x86::Rounded::exact(i32::MIN, Flags::NONE)
    );
    assert_eq!(
        x86::extended::to_i16(Extended::infinity(false), Rounding::Up),
        x86::Rounded::exact(i16::MIN, Flags::INVALID)
    );
    let mut rng = Rng(0x3C6E_F372_FE94_F82B);
    for _ in 0..300_000 {
        let rounding = ROUNDINGS[(rng.next() % 4) as usize];
        let e = Extended {
            sign_exponent: match rng.next() % 5 {
                0 => 0,
                1 => 0x7FFF,
                2 => 0x8000 | (rng.next() % 3) as u16,
                3 => 0x3FFF + (rng.next() % 70) as u16,
                _ => rng.next() as u16,
            },
            significand: rng.next() >> (rng.next() % 64) << (rng.next() % 64),
        };
        let other = Extended {
            sign_exponent: rng.next() as u16,
            significand: rng.next(),
        };
        let _ = (
            e.to_i16(rounding),
            e.to_i32(rounding),
            e.to_i64(rounding),
            e.round_to_integral::<X86>(rounding),
        );
        let _ = (
            e.compare::<X86>(other, true),
            other.compare::<X86>(e, false),
        );
        let _ = (
            x86::extended::to_i16(e, rounding),
            x86::extended::to_i32(e, rounding),
            x86::extended::to_i64(e, rounding),
        );
        let _ = (
            x86::extended::round_to_integral(e, rounding),
            x86::extended::compare(e, other, false),
        );
        for c in [
            e.to_single::<X86>().map_flags(|_| ()),
            x86::extended::to_single(e).map_flags(|_| ()),
        ] {
            if let Computed::Unfinished(u) = c {
                let _ = (
                    u.round(rounding, Tininess::AfterRounding),
                    <Single as Real>::unmasked_flags(u, rounding),
                );
            }
        }
        if let Computed::Unfinished(u) = e.to_double::<X86>() {
            let _ = (
                u.round(rounding, Tininess::BeforeRounding),
                <Double as Real>::unmasked_flags(u, rounding),
            );
        }
        let (d, s) = (
            Double(rng.next() >> (rng.next() % 64) << (rng.next() % 64)),
            Single(rng.next() as u32),
        );
        let _ = (
            d.to_i32(rounding),
            s.to_i32(rounding),
            <Double as Real>::to_i32(d, rounding),
            <Single as Real>::to_i32(s, rounding),
        );
        let _ = (
            Extended::from_double::<X86>(d),
            Extended::from_single::<X86>(s),
            Double::from_single::<X86>(s),
            x86::double::from_single(s),
        );
        let _ = (
            d.compare::<X86>(Double(rng.next()), true),
            s.compare::<X86>(Single(rng.next() as u32), false),
        );
        if let Computed::Unfinished(u) = d.to_single::<X86>() {
            let _ = u.round(rounding, Tininess::AfterRounding);
        }
        let i = rng.next() as i64;
        let _ = (
            Single::from_i32(i as i32),
            Double::from_i32(i as i32),
            Extended::from_i64(i),
            <Double as Real>::from_i32(i as i32),
        );
    }
}

#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "significand must have bit 127 set")]
fn intermediate_requires_a_normalized_significand() {
    let _ = Unrounded::<Single>::new(false, 0, u128::MAX >> 1);
}

#[cfg(debug_assertions)]
#[test]
fn intermediate_rejects_exponents_outside_the_constructor_range() {
    for exponent in [-(1 << 20) - 1, (1 << 20) + 1] {
        assert!(
            std::panic::catch_unwind(|| Unrounded::<Extended>::new(false, exponent, 1 << 127))
                .is_err()
        );
    }
}
