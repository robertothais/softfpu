// The public core can select policies independently of the x86 facade.

use softfpu::nan::{NanPolicy, Payload};
use softfpu::{
    Computed, Double, Extended, Flags, InvalidConversion, Precision, Relation, Rounded, Rounding,
    Single, Tininess, Unrounded, x86,
};

// Every NaN is quiet under this policy. Each operation returns the positive
// canonical encoding for a NaN result.
struct Canonical;

macro_rules! canonical {
    ($format:ty, $nan:expr, $payload:expr) => {
        impl NanPolicy<$format> for Canonical {
            const DEFAULT: $format = $nan;

            fn is_signalling(_: $format) -> bool {
                false
            }

            fn quiet(_: $format) -> ($format, Flags) {
                ($nan, Flags::NONE)
            }

            fn choose(_: $format, _: $format) -> ($format, Flags) {
                ($nan, Flags::NONE)
            }

            fn export(value: $format) -> Payload {
                Payload {
                    negative: value.negative(),
                    signalling: false,
                    fraction: $payload(value),
                }
            }

            fn import(_: Payload) -> ($format, Flags) {
                ($nan, Flags::NONE)
            }
        }
    };
}

canonical!(Single, Single(0x7FC0_0000), |v: Single| u64::from(v.0)
    << 42);
canonical!(Double, Double(0x7FF8_0000_0000_0000), |v: Double| v.0 << 13);
canonical!(
    Extended,
    Extended {
        sign_exponent: 0x7FFF,
        significand: 0xC000_0000_0000_0000
    },
    |v: Extended| v.significand << 2
);

#[test]
fn nan_policy_controls_arithmetic_comparison_and_cross_format_conversion() {
    let s = Single(0xFF80_0001);
    let d = Double(0xFFF0_0000_0000_0001);
    let e = Extended {
        sign_exponent: 0xFFFF,
        significand: 0x8000_0000_0000_0001,
    };

    // Exercise the format-specific arithmetic and both magnitude paths.
    macro_rules! check {
        ($value:expr, $zero:expr, $negative_zero:expr, $format:ty) => {
            let nan = <Canonical as NanPolicy<$format>>::DEFAULT;
            for result in [
                $value.add::<Canonical>($zero, Rounding::Nearest),
                $value.add::<Canonical>($negative_zero, Rounding::Nearest),
                $value.subtract::<Canonical>($zero, Rounding::Nearest),
                $value.multiply::<Canonical>($zero),
                $value.divide::<Canonical>($zero),
                $value.sqrt::<Canonical>(),
            ] {
                assert_eq!(result, Computed::Finished(nan, Flags::NONE));
            }
            assert_eq!(
                $zero.divide::<Canonical>($zero),
                Computed::Finished(nan, Flags::INVALID)
            );
            assert_eq!(
                $value.compare::<Canonical>($zero, false),
                (Relation::Unordered, Flags::NONE)
            );
            assert_eq!(
                $value.compare::<Canonical>($zero, true),
                (Relation::Unordered, Flags::INVALID)
            );
        };
    }
    check!(s, Single(0), Single(1 << 31), Single);
    check!(d, Double(0), Double(1 << 63), Double);
    check!(e, Extended::zero(false), Extended::zero(true), Extended);
    assert_eq!(
        e.round_to_integral::<Canonical>(Rounding::Nearest),
        Rounded::exact(<Canonical as NanPolicy<Extended>>::DEFAULT, Flags::NONE)
    );

    let single_nan = <Canonical as NanPolicy<Single>>::DEFAULT;
    let double_nan = <Canonical as NanPolicy<Double>>::DEFAULT;
    let extended_nan = <Canonical as NanPolicy<Extended>>::DEFAULT;
    assert_eq!(
        Double::from_single::<Canonical>(s),
        (double_nan, Flags::NONE)
    );
    assert_eq!(
        Extended::from_single::<Canonical>(s),
        (extended_nan, Flags::NONE)
    );
    assert_eq!(
        Extended::from_double::<Canonical>(d),
        (extended_nan, Flags::NONE)
    );
    assert_eq!(
        d.to_single::<Canonical>(),
        Computed::Finished(single_nan, Flags::NONE)
    );
    assert_eq!(
        e.to_single::<Canonical>(),
        Computed::Finished(single_nan, Flags::NONE)
    );
    assert_eq!(
        e.to_double::<Canonical>(),
        Computed::Finished(double_nan, Flags::NONE)
    );

    assert_eq!(
        <Single as x86::Real>::sqrt(s),
        Computed::Finished(Single(0xFFC0_0001), x86::Flags::INVALID)
    );
    assert_eq!(
        <Double as x86::Real>::sqrt(d),
        Computed::Finished(Double(0xFFF8_0000_0000_0001), x86::Flags::INVALID)
    );
    assert_eq!(
        x86::extended::sqrt(e),
        Computed::Finished(
            Extended {
                sign_exponent: 0xFFFF,
                significand: 0xC000_0000_0000_0001
            },
            x86::Flags::INVALID
        )
    );
}

#[test]
fn integer_conversion_preserves_nan_and_overflow_causes() {
    use InvalidConversion::{Nan, NegativeOverflow, PositiveOverflow};
    let rounding = Rounding::Nearest;
    for (s, d, e, expected) in [
        (
            Single(0x7FC0_0001),
            Double(0x7FF8_0000_0000_0001),
            x86::extended::DEFAULT_NAN,
            Nan,
        ),
        (
            Single(0xFFC0_0001),
            Double(0xFFF8_0000_0000_0001),
            Extended {
                sign_exponent: 0x7FFF,
                ..x86::extended::DEFAULT_NAN
            },
            Nan,
        ),
        (
            Single(0x7F80_0000),
            Double(0x7FF0_0000_0000_0000),
            Extended::infinity(false),
            PositiveOverflow,
        ),
        (
            Single(0xFF80_0000),
            Double(0xFFF0_0000_0000_0000),
            Extended::infinity(true),
            NegativeOverflow,
        ),
    ] {
        assert_eq!(s.to_i32(rounding), Err(expected));
        assert_eq!(d.to_i32(rounding), Err(expected));
        assert_eq!(e.to_i16(rounding), Err(expected));
        assert_eq!(e.to_i32(rounding), Err(expected));
        assert_eq!(e.to_i64(rounding), Err(expected));
        assert_eq!(
            x86::extended::to_i64(e, rounding),
            Rounded::exact(i64::MIN, x86::Flags::INVALID)
        );
    }
    assert_eq!(
        Extended::from_i64(32768).to_i16(rounding),
        Err(PositiveOverflow)
    );
    assert_eq!(
        Extended::from_i64(-32769).to_i16(rounding),
        Err(NegativeOverflow)
    );
    assert_eq!(
        Extended::from_i64(i64::MIN).to_i64(rounding),
        Ok(Rounded::exact(i64::MIN, Flags::NONE))
    );
}

#[test]
fn rounding_at_the_positive_i64_limit_checks_the_rounded_integer() {
    // 2^63 - 1/2 lies halfway between i64::MAX and the first integer above it.
    let halfway = Extended {
        sign_exponent: 0x403d,
        significand: u64::MAX,
    };
    for mode in [Rounding::Nearest, Rounding::Up] {
        assert_eq!(
            halfway.to_i64(mode),
            Err(InvalidConversion::PositiveOverflow)
        );
    }
    for mode in [Rounding::TowardZero, Rounding::Down] {
        assert_eq!(
            halfway.to_i64(mode),
            Ok(Rounded {
                value: i64::MAX,
                flags: Flags::INEXACT,
                rounded_up: false,
                tiny: false,
            })
        );
    }
}

#[test]
fn tininess_selection_changes_underflow_without_changing_the_rounded_value() {
    let s = Unrounded::<Single>::new(false, -127, u128::MAX << 64);
    let d = Unrounded::<Double>::new(false, -1023, u128::MAX << 64);
    // The product is the smallest normal times (1 − 2^-126).
    let above_min = Extended {
        sign_exponent: 1,
        significand: (1 << 63) + 1,
    };
    let below_one = Extended {
        sign_exponent: 0x3ffe,
        significand: u64::MAX - 1,
    };
    let Computed::Unfinished(e) = above_min.multiply::<Canonical>(below_one) else {
        panic!("a finite nonzero product requires rounding");
    };
    fn check<T: PartialEq + std::fmt::Debug>(before: Rounded<T>, after: Rounded<T>) {
        assert_eq!(before.value, after.value);
        assert_eq!(before.rounded_up, after.rounded_up);
        assert!(before.tiny);
        assert!(!after.tiny);
        assert_eq!(before.flags, Flags::UNDERFLOW | Flags::INEXACT);
        assert_eq!(after.flags, Flags::INEXACT);
    }
    check(
        s.round(Rounding::Nearest, Tininess::BeforeRounding),
        s.round(Rounding::Nearest, Tininess::AfterRounding),
    );
    check(
        d.round(Rounding::Nearest, Tininess::BeforeRounding),
        d.round(Rounding::Nearest, Tininess::AfterRounding),
    );
    for precision in [Precision::Single, Precision::Double, Precision::Extended] {
        check(
            e.round(Rounding::Nearest, precision, Tininess::BeforeRounding),
            e.round(Rounding::Nearest, precision, Tininess::AfterRounding),
        );
    }
}
