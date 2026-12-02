// Checks the `x86` layer against Berkeley TestFloat.
//
// `testfloat_gen FUNCTION` prints one case per line: the operands, the
// reference library's result and its exception flags. The test runs each case
// through the crate and compares both. It covers every supported function in
// each applicable rounding mode, and the 80-bit arithmetic at each precision.
// An exact comparison of the result also checks NaN payloads and invalid
// integer results.
//
// The test is ignored by default. It requires `testfloat_gen` on PATH, built
// as README.md in this directory describes. TESTFLOAT_LEVEL selects
// TestFloat's level 1, the default, or 2 for many more cases.
//
//   cargo test --release --test testfloat -- --ignored

use std::io::{BufRead, BufReader};
use std::process::{Command, Stdio};

use softfpu::x86::{
    Double, Extended, Flags, Precision, Real, Relation, Rounding, Single, double, extended,
};

const NEAREST: &[(&str, Rounding)] = &[("near_even", Rounding::Nearest)];
const ALL: &[(&str, Rounding)] = &[
    ("near_even", Rounding::Nearest),
    ("min", Rounding::Down),
    ("max", Rounding::Up),
    ("minMag", Rounding::TowardZero),
];
const EXTENDED: &[(&str, Precision)] = &[("80", Precision::Extended)];
const PRECISIONS: &[(&str, Precision)] = &[
    ("32", Precision::Single),
    ("64", Precision::Double),
    ("80", Precision::Extended),
];
const COMPARISONS: [&str; 6] = ["eq", "le", "lt", "eq_signaling", "le_quiet", "lt_quiet"];

// A function to check, with its rounding modes and 80-bit precisions.
// `exact` makes the reference report inexact results of integer conversions
// and of rounding to an integer.
struct Check {
    function: String,
    roundings: &'static [(&'static str, Rounding)],
    precisions: &'static [(&'static str, Precision)],
    exact: bool,
}

fn checks() -> Vec<Check> {
    let check = |function: &str, roundings| Check {
        function: function.to_string(),
        roundings,
        precisions: EXTENDED,
        exact: false,
    };
    let exact = |function: &str| Check {
        exact: true,
        ..check(function, ALL)
    };
    let mut checks = vec![
        check("i64_to_extF80", NEAREST),
        check("f32_to_extF80", NEAREST),
        check("f64_to_extF80", NEAREST),
        check("extF80_to_f32", ALL),
        check("extF80_to_f64", ALL),
        exact("extF80_to_i32"),
        exact("extF80_to_i64"),
        exact("extF80_roundToInt"),
    ];
    checks.push(check("extF80_rem", NEAREST));
    for operation in ["add", "sub", "mul", "div", "sqrt"] {
        checks.push(Check {
            precisions: PRECISIONS,
            ..check(&format!("extF80_{operation}"), ALL)
        });
    }
    for comparison in COMPARISONS {
        checks.push(check(&format!("extF80_{comparison}"), NEAREST));
    }
    for format in ["f64", "f32"] {
        for operation in ["add", "sub", "mul", "div", "sqrt"] {
            checks.push(check(&format!("{format}_{operation}"), ALL));
        }
        checks.push(exact(&format!("{format}_to_i32")));
        checks.push(exact(&format!("{format}_to_i64")));
        for comparison in COMPARISONS {
            checks.push(check(&format!("{format}_{comparison}"), NEAREST));
        }
    }
    checks.extend([
        check("f64_to_f32", ALL),
        check("f32_to_f64", NEAREST),
        check("i32_to_f64", NEAREST),
        check("i32_to_f32", ALL),
        check("i64_to_f64", ALL),
        check("i64_to_f32", ALL),
    ]);
    checks
}

#[test]
#[ignore = "requires testfloat_gen on PATH"]
fn the_x86_layer_matches_testfloat() {
    let level = std::env::var("TESTFLOAT_LEVEL").unwrap_or_else(|_| "1".to_string());
    for check in checks() {
        for &(precision_name, precision) in check.precisions {
            for &(rounding_name, rounding) in check.roundings {
                let mut command = Command::new("testfloat_gen");
                command
                    .args(["-level", &level])
                    .arg(format!("-precision{precision_name}"))
                    .arg(format!("-r{rounding_name}"));
                if check.exact {
                    command.arg("-exact");
                }
                let mut generator = command
                    .arg(&check.function)
                    .stdout(Stdio::piped())
                    .spawn()
                    .expect("testfloat_gen on PATH, built as tests/README.md describes");
                let lines = BufReader::new(generator.stdout.take().expect("a piped stdout"));
                let mut cases = 0_u64;
                for line in lines.lines() {
                    let line = line.expect("a line of text");
                    let words: Vec<&str> = line.split_whitespace().collect();
                    let [operands @ .., result, flags] = words.as_slice() else {
                        panic!("malformed case: {line}");
                    };
                    let (value, exceptions) = apply(&check.function, operands, rounding, precision);
                    assert!(
                        value == *result && testfloat_flags(exceptions) == hex(flags) as u8,
                        "{} {rounding_name} at {precision_name} bits: {line}, got {value} {:02X}",
                        check.function,
                        testfloat_flags(exceptions),
                    );
                    cases += 1;
                }
                assert!(generator.wait().expect("an exit status").success());
                assert!(cases > 0, "{} generated no cases", check.function);
                println!(
                    "{} {rounding_name} at {precision_name} bits: {cases} cases",
                    check.function
                );
            }
        }
    }
}

// Runs `function` on the operands in `words`.
// Returns the hexadecimal result and exception flags.
// Results use the masked exception response.
fn apply(
    function: &str,
    words: &[&str],
    rounding: Rounding,
    precision: Precision,
) -> (String, Flags) {
    match (function, words) {
        ("i64_to_extF80", [a]) => (extended(Extended::from_i64(hex(a) as i64)), Flags::NONE),
        ("f32_to_extF80", [a]) => {
            let (value, exceptions) = extended::from_single(Single(hex(a) as u32));
            (extended(value), exceptions)
        }
        ("f64_to_extF80", [a]) => {
            let (value, exceptions) = extended::from_double(Double(hex(a) as u64));
            (extended(value), exceptions)
        }
        ("extF80_to_f64", [a]) => {
            let rounded = extended::to_double(parse_extended(a))
                .settle(|u| <Double as Real>::round(u, rounding));
            (format!("{:016X}", rounded.value.0), rounded.flags)
        }
        ("extF80_div", [a, b]) => {
            let quotient = extended::divide(parse_extended(a), parse_extended(b));
            let rounded = quotient.settle(|u| extended::round(u, rounding, precision));
            (extended(rounded.value), rounded.flags)
        }
        ("extF80_add" | "extF80_sub" | "extF80_mul", [a, b]) => {
            let (a, b) = (parse_extended(a), parse_extended(b));
            let computed = match function {
                "extF80_add" => extended::add(a, b, rounding),
                "extF80_sub" => extended::subtract(a, b, rounding),
                _ => extended::multiply(a, b),
            };
            let rounded = computed.settle(|u| extended::round(u, rounding, precision));
            (extended(rounded.value), rounded.flags)
        }
        ("extF80_sqrt", [a]) => {
            let rounded = extended::sqrt(parse_extended(a))
                .settle(|u| extended::round(u, rounding, precision));
            (extended(rounded.value), rounded.flags)
        }
        // FPREM1 reduces partially when the exponents are 64 or more apart, so
        // the test repeats it, as a guest program does.
        ("extF80_rem", [a, b]) => {
            let (mut a, b) = (parse_extended(a), parse_extended(b));
            loop {
                let (computed, reduction) = extended::remainder_nearest(a, b);
                let rounded = computed.settle(|u| extended::round(u, rounding, precision));
                if reduction != Some(extended::Reduction::Partial) {
                    break (extended(rounded.value), rounded.flags);
                }
                a = rounded.value;
            }
        }
        ("extF80_roundToInt", [a]) => {
            let rounded = extended::round_to_integral(parse_extended(a), rounding);
            (extended(rounded.value), rounded.flags)
        }
        ("extF80_to_f32", [a]) => {
            let rounded = extended::to_single(parse_extended(a))
                .settle(|u| <Single as Real>::round(u, rounding));
            (format!("{:08X}", rounded.value.0), rounded.flags)
        }
        ("extF80_to_i32", [a]) => {
            let rounded = extended::to_i32(parse_extended(a), rounding);
            (format!("{:08X}", rounded.value), rounded.flags)
        }
        ("extF80_to_i64", [a]) => {
            let rounded = extended::to_i64(parse_extended(a), rounding);
            (format!("{:016X}", rounded.value), rounded.flags)
        }
        // In every format, eq uses quiet comparison while le and lt use
        // signalling comparison. Explicit _quiet or _signaling names override this.
        (_, [a, b]) if comparison(function).is_some() => {
            let (format, test) = comparison(function).expect("a comparison");
            let signalling = matches!(test, "le" | "lt" | "eq_signaling");
            let (relation, exceptions) = match format {
                "extF80" => extended::compare(parse_extended(a), parse_extended(b), signalling),
                "f64" => <Double as Real>::compare(
                    Double(hex(a) as u64),
                    Double(hex(b) as u64),
                    signalling,
                ),
                _ => <Single as Real>::compare(
                    Single(hex(a) as u32),
                    Single(hex(b) as u32),
                    signalling,
                ),
            };
            let holds = match test {
                "eq" | "eq_signaling" => relation == Relation::Equal,
                "le" | "le_quiet" => matches!(relation, Relation::Less | Relation::Equal),
                _ => relation == Relation::Less,
            };
            (u8::from(holds).to_string(), exceptions)
        }
        ("f64_add" | "f64_sub" | "f64_mul" | "f64_div", [a, b]) => {
            let (a, b) = (Double(hex(a) as u64), Double(hex(b) as u64));
            let computed = match function {
                "f64_add" => <Double as Real>::add(a, b, rounding),
                "f64_sub" => <Double as Real>::subtract(a, b, rounding),
                "f64_mul" => <Double as Real>::multiply(a, b),
                _ => <Double as Real>::divide(a, b),
            };
            let rounded = computed.settle(|u| <Double as Real>::round(u, rounding));
            (format!("{:016X}", rounded.value.0), rounded.flags)
        }
        ("f64_sqrt", [a]) => {
            let rounded = <Double as Real>::sqrt(Double(hex(a) as u64))
                .settle(|u| <Double as Real>::round(u, rounding));
            (format!("{:016X}", rounded.value.0), rounded.flags)
        }
        ("f64_to_f32", [a]) => {
            let rounded = double::to_single(Double(hex(a) as u64))
                .settle(|u| <Single as Real>::round(u, rounding));
            (format!("{:08X}", rounded.value.0), rounded.flags)
        }
        ("f32_to_f64", [a]) => {
            let (value, exceptions) = double::from_single(Single(hex(a) as u32));
            (format!("{:016X}", value.0), exceptions)
        }
        ("i32_to_f64", [a]) => {
            let rounded = <Double as Real>::from_i32(hex(a) as i32)
                .settle(|u| <Double as Real>::round(u, rounding));
            (format!("{:016X}", rounded.value.0), rounded.flags)
        }
        ("f64_to_i32", [a]) => {
            let rounded = <Double as Real>::to_i32(Double(hex(a) as u64), rounding);
            (format!("{:08X}", rounded.value), rounded.flags)
        }
        ("f32_add" | "f32_sub" | "f32_mul" | "f32_div", [a, b]) => {
            let (a, b) = (Single(hex(a) as u32), Single(hex(b) as u32));
            let computed = match function {
                "f32_add" => <Single as Real>::add(a, b, rounding),
                "f32_sub" => <Single as Real>::subtract(a, b, rounding),
                "f32_mul" => <Single as Real>::multiply(a, b),
                _ => <Single as Real>::divide(a, b),
            };
            let rounded = computed.settle(|u| <Single as Real>::round(u, rounding));
            (format!("{:08X}", rounded.value.0), rounded.flags)
        }
        ("f32_sqrt", [a]) => {
            let rounded = <Single as Real>::sqrt(Single(hex(a) as u32))
                .settle(|u| <Single as Real>::round(u, rounding));
            (format!("{:08X}", rounded.value.0), rounded.flags)
        }
        ("i32_to_f32", [a]) => {
            let rounded = <Single as Real>::from_i32(hex(a) as i32)
                .settle(|u| <Single as Real>::round(u, rounding));
            (format!("{:08X}", rounded.value.0), rounded.flags)
        }
        ("f32_to_i32", [a]) => {
            let rounded = <Single as Real>::to_i32(Single(hex(a) as u32), rounding);
            (format!("{:08X}", rounded.value), rounded.flags)
        }
        ("i64_to_f64", [a]) => {
            let rounded = <Double as Real>::from_i64(hex(a) as i64)
                .settle(|u| <Double as Real>::round(u, rounding));
            (format!("{:016X}", rounded.value.0), rounded.flags)
        }
        ("i64_to_f32", [a]) => {
            let rounded = <Single as Real>::from_i64(hex(a) as i64)
                .settle(|u| <Single as Real>::round(u, rounding));
            (format!("{:08X}", rounded.value.0), rounded.flags)
        }
        ("f64_to_i64", [a]) => {
            let rounded = <Double as Real>::to_i64(Double(hex(a) as u64), rounding);
            (format!("{:016X}", rounded.value), rounded.flags)
        }
        ("f32_to_i64", [a]) => {
            let rounded = <Single as Real>::to_i64(Single(hex(a) as u32), rounding);
            (format!("{:016X}", rounded.value), rounded.flags)
        }
        _ => panic!("no function {function} of {} operands", words.len()),
    }
}

// Encodes TestFloat flags from low to high bit.
// The order is inexact, underflow, overflow, infinite, and invalid.
fn testfloat_flags(e: Flags) -> u8 {
    [
        Flags::INEXACT,
        Flags::UNDERFLOW,
        Flags::OVERFLOW,
        Flags::DIVIDE_BY_ZERO,
        Flags::INVALID,
    ]
    .iter()
    .enumerate()
    .filter(|(_, flag)| e.contains(**flag))
    .map(|(k, _)| 1 << k)
    .sum()
}

fn hex(word: &str) -> u128 {
    u128::from_str_radix(word, 16).unwrap_or_else(|_| panic!("not hex: {word}"))
}

// Parses an 80-bit operand from twenty hex digits, with sign and exponent first.
fn parse_extended(word: &str) -> Extended {
    let v = hex(word);
    Extended {
        sign_exponent: (v >> 64) as u16,
        significand: v as u64,
    }
}

// Splits a TestFloat comparison name into its format and test.
// For example, f64_le_quiet becomes (f64, le_quiet).
// Returns None for unsupported formats or comparisons.
fn comparison(function: &str) -> Option<(&str, &str)> {
    let (format, test) = function.split_once('_')?;
    (matches!(format, "extF80" | "f64" | "f32") && COMPARISONS.contains(&test))
        .then_some((format, test))
}

fn extended(v: Extended) -> String {
    format!("{:04X}{:016X}", v.sign_exponent, v.significand)
}
