// Differential test of softfpu's x87 kernels against the host FPU.
//
//   cargo run --release -- check [cases-per-config]   compare kernels with hardware
//   cargo run --release -- dump                        print FXAM and constant-load results
//
// Every case runs once per rounding control. FSCALE, FPREM, FPREM1 and the
// transcendentals also run with OE and UE unmasked. A mismatch names the
// field that differs: the result registers, the exception flags, or the
// condition codes. Transcendental mismatches are reported as vendor-dependent
// when the host is not an Intel processor, because softfpu reproduces Intel's
// microcode.

mod arith;
mod bench;
mod hw;
mod kernel;

use hw::Hw;
use softfpu::x86::extended::Reduction;
use softfpu::x86::{
    Computed, Extended, Precision, Rounding, extended, rounding_from_bits, transcendental,
};

const C0: u16 = 0x0100;
const C1: u16 = 0x0200;
const C2: u16 = 0x0400;
const C3: u16 = 0x4000;
// IE, ZE, OE, UE and PE. The caller reports DE, so the comparison leaves it out.
const FLAGS: u16 = 0x3D;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

fn ext(sign: bool, exponent: u16, significand: u64) -> Extended {
    Extended {
        sign_exponent: u16::from(sign) << 15 | exponent,
        significand,
    }
}

// A canonical operand drawn from the classes that stress each instruction.
fn operand(r: &mut Rng, max_exponent: u16) -> Extended {
    let sign = r.next() & 1 == 1;
    let bits = r.next();
    let sparse = [
        1u64 << 63,
        !0,
        1 << 63 | 1,
        0xC000_0000_0000_0000,
        0xAAAA_AAAA_AAAA_AAAA,
    ];
    let significand = match r.below(4) {
        0 => bits | 1 << 63,
        1 => sparse[r.below(5) as usize],
        2 => (bits | 1 << 63) & !((1u64 << r.below(63)) - 1),
        _ => 1 << 63 | r.next() >> 40,
    };
    let e = match r.below(14) {
        0 => return ext(sign, 0, 0),
        1 if max_exponent >= 0x3FFD => return ext(sign, 0x7FFF, 1 << 63),
        2 if max_exponent >= 0x3FFD => {
            let payload = r.next() & 0x3FFF_FFFF_FFFF_FFFF;
            return if r.next() & 1 == 1 {
                ext(sign, 0x7FFF, 0xC000_0000_0000_0000 | payload)
            } else {
                ext(sign, 0x7FFF, 0x8000_0000_0000_0000 | payload.max(1))
            };
        }
        3 => return ext(sign, 0, ((bits >> 1) >> r.below(63)).max(1)),
        4 => 1,
        5 => max_exponent,
        6 => 0x3FFF - r.below(8) as u16,
        7 => 0x3FFF + r.below(8) as u16,
        8 => 0x3FFF + 32 + r.below(40) as u16,
        _ => 1 + r.below(u64::from(max_exponent)) as u16,
    };
    // F2XM1 is defined for |x| <= 1 and FYL2XP1 for |x| < 1 - sqrt(2)/2, so a
    // clamped exponent also clamps the significand into the domain.
    let e = e.min(max_exponent);
    let significand = match (e == max_exponent, max_exponent) {
        (true, 0x3FFF) => 1 << 63,
        (true, 0x3FFD) => significand.min(0x95F6_1998_0C43_36F7),
        _ => significand,
    };
    ext(sign, e, significand)
}

// An operand b whose exponent lies near that of a, for the remainders.
fn near(r: &mut Rng, a: Extended) -> Extended {
    const D: [i32; 16] = [
        -3, -2, -1, 0, 1, 2, 30, 31, 32, 62, 63, 64, 65, 100, 4000, 16000,
    ];
    let e = (i32::from(a.sign_exponent & 0x7FFF) - D[r.below(16) as usize]).clamp(1, 0x7FFE);
    ext(r.next() & 1 == 1, e as u16, r.next() | 1 << 63)
}

struct Expect {
    st0: Option<Extended>,
    st1: Option<Extended>,
    flags: u8,
    cc_mask: u16,
    cc: u16,
}

fn settle(c: Computed<Extended>, rc: Rounding, unmasked: bool) -> (Extended, u8, bool) {
    match c {
        Computed::Finished(v, f) => (v, f.0, false),
        Computed::Unfinished(u) => {
            let m = extended::round(u, rc, Precision::Extended);
            // An unmasked UE answers every tiny result, exact or not.
            let r = if unmasked {
                extended::round_unmasked(u, rc, Precision::Extended)
            } else {
                m
            };
            (r.value, r.exceptions.0, r.rounded_up)
        }
    }
}

fn settle_t(c: Computed<Extended>, rc: Rounding, unmasked: bool) -> (Extended, u8, bool) {
    match c {
        Computed::Finished(v, f) => (v, f.0, false),
        Computed::Unfinished(u) => {
            let m = transcendental::round(u, rc);
            let r = if unmasked {
                transcendental::round_unmasked(u, rc)
            } else {
                m
            };
            (r.value, r.exceptions.0, r.rounded_up)
        }
    }
}

fn bits(c1: bool) -> u16 {
    if c1 { C1 } else { 0 }
}

type Model = fn(Extended, Extended, Rounding, bool) -> Expect;

fn m_scale(a: Extended, b: Extended, rc: Rounding, un: bool) -> Expect {
    let (v, f, up) = settle(extended::scale(a, b), rc, un);
    Expect {
        st0: Some(v),
        st1: Some(b),
        flags: f,
        cc_mask: C1,
        cc: bits(up),
    }
}

fn m_extract(a: Extended, _: Extended, _: Rounding, _: bool) -> Expect {
    let (e, s, f) = extended::extract(a);
    Expect {
        st0: Some(s),
        st1: Some(e),
        flags: f.0,
        cc_mask: C1,
        cc: 0,
    }
}

fn rem(a: Extended, b: Extended, rc: Rounding, un: bool, nearest: bool) -> Expect {
    let (c, red) = if nearest {
        extended::remainder_nearest(a, b)
    } else {
        extended::remainder(a, b)
    };
    let (v, f, _) = settle(c, rc, un);
    let (cc_mask, cc) = match red {
        Some(Reduction::Complete(q)) => (
            C0 | C1 | C2 | C3,
            if q & 4 != 0 { C0 } else { 0 }
                | if q & 2 != 0 { C3 } else { 0 }
                | if q & 1 != 0 { C1 } else { 0 },
        ),
        Some(Reduction::Partial) => (C2, C2),
        None => (0, 0),
    };
    Expect {
        st0: Some(v),
        st1: Some(b),
        flags: f,
        cc_mask,
        cc,
    }
}
fn m_fprem(a: Extended, b: Extended, rc: Rounding, un: bool) -> Expect {
    rem(a, b, rc, un, false)
}
fn m_fprem1(a: Extended, b: Extended, rc: Rounding, un: bool) -> Expect {
    rem(a, b, rc, un, true)
}

// A trigonometric kernel returns None outside its range: the instruction sets C2
// and leaves ST(0) alone.
fn trig(a: Extended, k: Option<Computed<Extended>>, rc: Rounding, un: bool) -> Expect {
    match k {
        None => Expect {
            st0: Some(a),
            st1: None,
            flags: 0,
            cc_mask: C2,
            cc: C2,
        },
        Some(c) => {
            let (v, f, up) = settle_t(c, rc, un);
            Expect {
                st0: Some(v),
                st1: None,
                flags: f,
                cc_mask: C1 | C2,
                cc: bits(up),
            }
        }
    }
}
fn m_fsin(a: Extended, _: Extended, rc: Rounding, un: bool) -> Expect {
    trig(a, transcendental::sin(a), rc, un)
}
fn m_fcos(a: Extended, _: Extended, rc: Rounding, un: bool) -> Expect {
    trig(a, transcendental::cos(a), rc, un)
}
fn m_fsincos(a: Extended, _: Extended, rc: Rounding, un: bool) -> Expect {
    match transcendental::sin_cos(a) {
        None => trig(a, None, rc, un),
        Some((s, c)) => {
            let (sv, sf, _) = settle_t(s, rc, un);
            let (cv, cf, up) = settle_t(c, rc, un);
            Expect {
                st0: Some(cv),
                st1: Some(sv),
                flags: sf | cf,
                cc_mask: C1 | C2,
                cc: bits(up),
            }
        }
    }
}
fn m_fptan(a: Extended, _: Extended, rc: Rounding, un: bool) -> Expect {
    match transcendental::tan(a) {
        None => trig(a, None, rc, un),
        Some(t) => {
            let (v, f, up) = settle_t(t, rc, un);
            // A NaN result replaces the pushed 1.0 as well.
            let one = if v.is_nan() {
                v
            } else {
                ext(false, 0x3FFF, 1 << 63)
            };
            Expect {
                st0: Some(one),
                st1: Some(v),
                flags: f,
                cc_mask: C1 | C2,
                cc: bits(up),
            }
        }
    }
}
fn pure(c: Computed<Extended>, rc: Rounding, un: bool) -> Expect {
    let (v, f, up) = settle_t(c, rc, un);
    Expect {
        st0: Some(v),
        st1: None,
        flags: f,
        cc_mask: C1,
        cc: bits(up),
    }
}
fn m_f2xm1(a: Extended, _: Extended, rc: Rounding, un: bool) -> Expect {
    pure(transcendental::exp2m1(a), rc, un)
}
fn m_fyl2x(a: Extended, b: Extended, rc: Rounding, un: bool) -> Expect {
    pure(transcendental::y_log2(a, b), rc, un)
}
fn m_fyl2xp1(a: Extended, b: Extended, rc: Rounding, un: bool) -> Expect {
    pure(transcendental::y_log2p1(a, b), rc, un)
}
fn m_fpatan(a: Extended, b: Extended, rc: Rounding, un: bool) -> Expect {
    pure(transcendental::atan2(b, a), rc, un)
}

type Runner = fn(u16, [u8; 10], [u8; 10], [u8; 10]) -> Hw;

struct Op {
    name: &'static str,
    run: Runner,
    model: Model,
    two: bool,
    unmasked: bool,
    vendor: bool,
    max_exponent: fn(&mut Rng) -> u16,
}

fn full(_: &mut Rng) -> u16 {
    0x7FFE
}
// F2XM1 is defined for |x| <= 1 and FYL2XP1 for |x| < 1 - sqrt(2)/2.
fn unit(_: &mut Rng) -> u16 {
    0x3FFF
}
fn quarter(_: &mut Rng) -> u16 {
    0x3FFD
}

const OPS: &[Op] = &[
    Op {
        name: "fscale",
        run: hw::fscale,
        model: m_scale,
        two: true,
        unmasked: true,
        vendor: false,
        max_exponent: full,
    },
    Op {
        name: "fxtract",
        run: hw::fxtract,
        model: m_extract,
        two: false,
        unmasked: false,
        vendor: false,
        max_exponent: full,
    },
    Op {
        name: "fprem",
        run: hw::fprem,
        model: m_fprem,
        two: true,
        unmasked: true,
        vendor: false,
        max_exponent: full,
    },
    Op {
        name: "fprem1",
        run: hw::fprem1,
        model: m_fprem1,
        two: true,
        unmasked: true,
        vendor: false,
        max_exponent: full,
    },
    Op {
        name: "fsin",
        run: hw::fsin,
        model: m_fsin,
        two: false,
        unmasked: true,
        vendor: true,
        max_exponent: full,
    },
    Op {
        name: "fcos",
        run: hw::fcos,
        model: m_fcos,
        two: false,
        unmasked: true,
        vendor: true,
        max_exponent: full,
    },
    Op {
        name: "fsincos",
        run: hw::fsincos,
        model: m_fsincos,
        two: false,
        unmasked: true,
        vendor: true,
        max_exponent: full,
    },
    Op {
        name: "fptan",
        run: hw::fptan,
        model: m_fptan,
        two: false,
        unmasked: true,
        vendor: true,
        max_exponent: full,
    },
    Op {
        name: "f2xm1",
        run: hw::f2xm1,
        model: m_f2xm1,
        two: false,
        unmasked: true,
        vendor: true,
        max_exponent: unit,
    },
    Op {
        name: "fyl2x",
        run: hw::fyl2x,
        model: m_fyl2x,
        two: true,
        unmasked: true,
        vendor: true,
        max_exponent: full,
    },
    Op {
        name: "fyl2xp1",
        run: hw::fyl2xp1,
        model: m_fyl2xp1,
        two: true,
        unmasked: true,
        vendor: true,
        max_exponent: quarter,
    },
    Op {
        name: "fpatan",
        run: hw::fpatan,
        model: m_fpatan,
        two: true,
        unmasked: true,
        vendor: true,
        max_exponent: full,
    },
];

fn fmt(x: Extended) -> String {
    format!("{:04x}:{:016x}", x.sign_exponent, x.significand)
}
fn reg(b: [u8; 10]) -> Extended {
    Extended::from_bytes(b)
}

impl Default for Tally {
    fn default() -> Tally {
        Tally {
            cases: 0,
            special: 0,
            split: 0,
            split_zero: 0,
            value: 0,
            flags: 0,
            cc: 0,
            first: vec![],
            digest: FNV_BASIS,
            de: 0,
        }
    }
}

const FNV_BASIS: u64 = 0xCBF2_9CE4_8422_3325;

// Folds bytes into a running FNV-1a hash.
fn fold(hash: &mut u64, bytes: &[u8]) {
    for &byte in bytes {
        *hash = (*hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01B3);
    }
}

struct Tally {
    cases: u64,
    // Mismatches on a zero, infinity, NaN or out-of-range operand, which every
    // vendor must agree on.
    special: u64,
    // Mismatches on a denormal FSCALE operand with a count that truncates to zero
    // while UE is unmasked, where Intel and AMD differ (see the README).
    split: u64,
    // The part of `split` where the count is an exact zero.
    split_zero: u64,
    // FNV-1a over every hardware result (ST(0), ST(1), status flags and condition
    // codes), so equal digests on two hosts mean equal bits on those operands.
    digest: u64,
    // Mismatches in the caller's denormal-operand rule (DE), counted apart.
    de: u64,
    value: u64,
    flags: u64,
    cc: u64,
    first: Vec<String>,
}

fn check(cases: u64) -> bool {
    let vendor = vendor();
    println!("host vendor: {vendor}");
    let examples: usize = std::env::var("X87_DIFF_EXAMPLES")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(3);
    let mut architectural_clean = true;
    for op in OPS {
        // Index 0 is the all-masked configuration and 1 the OE and UE unmasked one.
        let mut tally = [Tally::default(), Tally::default()];
        let mut r = Rng(0x9E37_79B9_7F4A_7C15 ^ (op.name.len() as u64 * 0x1234_5678_9ABC));
        for _ in 0..cases {
            let me = (op.max_exponent)(&mut r);
            let a = operand(&mut r, me);
            let b = if op.name.starts_with("fprem") {
                near(&mut r, a)
            } else if op.two {
                operand(&mut r, 0x7FFE)
            } else {
                a
            };
            for bits in 0..4u8 {
                let rc = rounding_from_bits(bits);
                for unmasked in [false, true] {
                    if unmasked && !op.unmasked {
                        continue;
                    }
                    let mut cw = 0x037F | u16::from(bits) << 10;
                    if unmasked {
                        cw &= !0x18;
                    }
                    let h = (op.run)(cw, a.to_bytes(), b.to_bytes(), [0; 10]);
                    let e = (op.model)(a, b, rc, unmasked);
                    let mut bad = [false; 3];
                    bad[0] = e.st0.is_some_and(|x| reg(h.st[0]) != x)
                        || e.st1.is_some_and(|x| reg(h.st[1]) != x);
                    bad[1] = h.sw & FLAGS != u16::from(e.flags) & FLAGS;
                    bad[2] = h.sw & e.cc_mask != e.cc;
                    let t = &mut tally[usize::from(unmasked)];
                    t.cases += 1;
                    fold(&mut t.digest, &h.st[0]);
                    fold(&mut t.digest, &h.st[1]);
                    fold(
                        &mut t.digest,
                        &(h.sw & (0x3F | C0 | C1 | C2 | C3)).to_le_bytes(),
                    );
                    let special = |x: Extended| x.is_nan() || x.is_infinity() || x.is_zero();
                    // The hardware reports an out-of-range trigonometric argument in C2,
                    // and FYL2X rejects a negative argument, on every vendor.
                    let special = special(a)
                        || (op.two && special(b))
                        || (op.vendor && h.sw & C2 != 0)
                        || (op.name == "fyl2x" && a.negative() && !a.is_zero());
                    let split = op.name == "fscale"
                        && unmasked
                        && a.exponent() == 0
                        && !a.is_zero()
                        && b.is_zero();
                    if bad.iter().any(|&x| x) {
                        if split {
                            t.split += 1;
                            t.split_zero += u64::from(b.is_zero());
                        } else {
                            t.special += u64::from(special);
                            t.value += u64::from(bad[0]);
                            t.flags += u64::from(bad[1]);
                            t.cc += u64::from(bad[2]);
                        }
                        if t.first.len() < examples {
                            t.first.push(format!(
                                "a={} b={} rc={bits} un={unmasked} hw st0={} st1={} sw={:04x} | soft st0={} st1={} flags={:02x} cc={:04x}/{:04x}",
                                fmt(a), fmt(b), fmt(reg(h.st[0])), fmt(reg(h.st[1])), h.sw,
                                e.st0.map_or("-".into(), fmt), e.st1.map_or("-".into(), fmt),
                                e.flags, e.cc, e.cc_mask
                            ));
                        }
                    }
                }
            }
        }
        for (unmasked, t) in tally.iter().enumerate() {
            if t.cases == 0 {
                continue;
            }
            let class = if op.vendor { "vendor " } else { "arch   " };
            let label = format!("{}{}", op.name, if unmasked == 1 { "/un" } else { "" });
            let bad = t.value + t.flags + t.cc;
            println!(
                "{class}{label:<10} cases={:<9} value={:<7} flags={:<7} cc={:<7} special={} split={}/{} digest={:016x}",
                t.cases, t.value, t.flags, t.cc, t.special, t.split_zero, t.split, t.digest
            );
            for line in &t.first {
                println!("    {line}");
            }
            // A vendor-class mismatch fails the run on Intel, and a special operand
            // fails it everywhere.
            if bad > 0 && (!op.vendor || vendor == "GenuineIntel") {
                architectural_clean = false;
            }
            if t.special > 0 {
                architectural_clean = false;
            }
            // A zero FSCALE count with UE unmasked splits by vendor: Intel matches the
            // library and AMD raises UE. Report it and keep the run green.
            // On Intel the library and the hardware agree on a zero count, so a split
            // there is a regression.
            if t.split > 0 && vendor == "GenuineIntel" {
                architectural_clean = false;
            }
            if t.split > 0 {
                println!(
                    "    note: {} FSCALE cases differ from softfpu on this vendor",
                    t.split
                );
            }
        }
    }
    bcd(cases, &mut architectural_clean);
    architectural_clean &= classes(cases);
    architectural_clean &= arith::run(cases, examples);
    architectural_clean &= arith::memory(cases, examples);
    architectural_clean
}

fn bcd(cases: u64, clean: &mut bool) {
    let mut r = Rng(0xB0CD_B0CD_1234_5678);
    let (mut n, mut st_bad, mut ld_bad) = (0u64, 0u64, 0u64);
    let mut first = vec![];
    for _ in 0..cases {
        let a = match r.below(3) {
            0 => operand(&mut r, 0x7FFE),
            1 => ext(
                r.next() & 1 == 1,
                0x3FFF + r.below(64) as u16,
                r.next() | 1 << 63,
            ),
            _ => ext(
                r.next() & 1 == 1,
                0x403A + r.below(4) as u16,
                r.next() | 1 << 63,
            ),
        };
        let mut digits = [0u8; 10];
        for b in &mut digits[..9] {
            *b = (r.below(10) as u8) << 4 | r.below(10) as u8;
        }
        digits[9] = if r.next() & 1 == 1 { 0x80 } else { 0 };
        for bits in 0..4u8 {
            let rc = rounding_from_bits(bits);
            let cw = 0x037F | u16::from(bits) << 10;
            let h = hw::fbstp(cw, a.to_bytes(), [0; 10], [0; 10]);
            let s = extended::to_bcd(a, rc);
            n += 1;
            // FBSTP stores the 10 bytes and sets IE or PE.
            if h.mem != s.value
                || h.sw & FLAGS != u16::from(s.exceptions.0) & FLAGS
                || h.sw & C1 != if s.rounded_up { C1 } else { 0 }
            {
                st_bad += 1;
                if first.len() < 3 {
                    first.push(format!(
                        "fbstp a={} rc={bits} hw={:02x?} sw={:04x} | soft={:02x?} flags={:02x}",
                        fmt(a),
                        h.mem,
                        h.sw,
                        s.value,
                        s.exceptions.0
                    ));
                }
            }
            let h = hw::fbld(cw, [0; 10], [0; 10], digits);
            if reg(h.st[0]) != extended::from_bcd(digits) || h.sw & (FLAGS | C1) != 0 {
                ld_bad += 1;
                if first.len() < 6 {
                    first.push(format!(
                        "fbld {digits:02x?} hw={} soft={}",
                        fmt(reg(h.st[0])),
                        fmt(extended::from_bcd(digits))
                    ));
                }
            }
        }
    }
    println!(
        "arch    fbstp    cases={n:<9} mismatches={st_bad}\narch    fbld     cases={n:<9} mismatches={ld_bad}"
    );
    for l in first {
        println!("    {l}");
    }
    *clean &= st_bad + ld_bad == 0;
}

// Cases for the instructions that have no operand-dependent value kernel:
// FXAM, FABS, FCHS, FTST, FCOM, FUCOM, FRNDINT and the seven constant loads.
fn classes(cases: u64) -> bool {
    let mut r = Rng(0xFA11_BAC0_5EED_1234);
    let mut bad = [0u64; 7];
    let mut first: Vec<String> = vec![];
    let mut note = |s: String| {
        if first.len() < 6 {
            first.push(s);
        }
    };
    for _ in 0..cases {
        // Include the noncanonical encodings that the value kernels reject.
        let mut a = operand(&mut r, 0x7FFE);
        let mut b = operand(&mut r, 0x7FFE);
        if r.below(3) == 0 {
            a = Extended {
                sign_exponent: r.next() as u16,
                significand: r.next(),
            };
        }
        if r.below(8) == 0 {
            b = a;
        }
        let h = hw::fxam(0x037F, a.to_bytes(), [0; 10], [0; 10]);
        let codes = (h.sw >> 14 & 1) << 2 | (h.sw >> 10 & 1) << 1 | h.sw >> 8 & 1;
        if codes != u16::from(extended::classify(a).codes())
            || (h.sw >> 9 & 1 == 1) != a.negative()
            || h.sw & 0xFF != 0
        {
            bad[0] += 1;
            note(format!(
                "fxam {} hw codes={codes:03b} sw={:04x} soft={:?}",
                fmt(a),
                h.sw,
                extended::classify(a)
            ));
        }
        for (k, run) in [(1usize, hw::fabs as Runner), (2, hw::fchs)] {
            let h = (run)(0x037F, a.to_bytes(), [0; 10], [0; 10]);
            let want = if k == 1 {
                extended::abs(a)
            } else {
                extended::negate(a)
            };
            if reg(h.st[0]) != want || h.sw & FLAGS != 0 {
                bad[k] += 1;
                note(format!(
                    "{} {} hw={} soft={}",
                    ["", "fabs", "fchs"][k],
                    fmt(a),
                    fmt(reg(h.st[0])),
                    fmt(want)
                ));
            }
        }
        // Canonical operands only: the comparisons reject the rest.
        let a = if a.exponent_ok() {
            a
        } else {
            operand(&mut r, 0x7FFE)
        };
        let b = if b.exponent_ok() { b } else { a };
        for (k, run, signalling) in [(3usize, hw::fcom as Runner, true), (4, hw::fucom, false)] {
            let h = (run)(0x037F, a.to_bytes(), b.to_bytes(), [0; 10]);
            let (rel, f) = extended::compare(normalized(a), normalized(b), signalling);
            let codes = (h.sw >> 14 & 1) << 2 | (h.sw >> 10 & 1) << 1 | h.sw >> 8 & 1;
            if codes != u16::from(extended::relation_codes(rel))
                || h.sw & FLAGS != u16::from(f.0) & FLAGS
                || h.sw & C1 != 0
            {
                bad[k] += 1;
                note(format!(
                    "{} a={} b={} hw codes={codes:03b} sw={:04x} soft={rel:?} {:02x}",
                    ["", "", "", "fcom", "fucom"][k],
                    fmt(a),
                    fmt(b),
                    h.sw,
                    f.0
                ));
            }
        }
        let h = hw::ftst(0x037F, a.to_bytes(), [0; 10], [0; 10]);
        let (rel, f) = extended::compare(normalized(a), Extended::from_i64(0), true);
        let codes = (h.sw >> 14 & 1) << 2 | (h.sw >> 10 & 1) << 1 | h.sw >> 8 & 1;
        if codes != u16::from(extended::relation_codes(rel))
            || h.sw & FLAGS != u16::from(f.0) & FLAGS
            || h.sw & C1 != 0
        {
            bad[5] += 1;
            note(format!(
                "ftst a={} hw codes={codes:03b} sw={:04x} soft={rel:?} {:02x}",
                fmt(a),
                h.sw,
                f.0
            ));
        }
        for bits in 0..4u8 {
            let rc = rounding_from_bits(bits);
            let h = hw::frndint(
                0x037F | u16::from(bits) << 10,
                a.to_bytes(),
                [0; 10],
                [0; 10],
            );
            let s = extended::round_to_integral(normalized(a), rc);
            if reg(h.st[0]) != s.value
                || h.sw & FLAGS != u16::from(s.exceptions.0) & FLAGS
                || h.sw & C1 != if s.rounded_up { C1 } else { 0 }
            {
                bad[6] += 1;
                note(format!(
                    "frndint a={} rc={bits} hw={} sw={:04x} soft={} {:02x}",
                    fmt(a),
                    fmt(reg(h.st[0])),
                    h.sw,
                    fmt(s.value),
                    s.exceptions.0
                ));
            }
        }
    }
    let names = ["fxam", "fabs", "fchs", "fcom", "fucom", "ftst", "frndint"];
    let mut clean = true;
    for (n, b) in names.iter().zip(bad) {
        println!("arch    {n:<8} cases={cases:<9} mismatches={b}");
        clean &= b == 0;
    }
    let loads: [(&str, Runner, extended::Constant); 7] = [
        ("fld1", hw::fld1, extended::Constant::One),
        ("fldl2t", hw::fldl2t, extended::Constant::Log2Ten),
        ("fldl2e", hw::fldl2e, extended::Constant::Log2E),
        ("fldpi", hw::fldpi, extended::Constant::Pi),
        ("fldlg2", hw::fldlg2, extended::Constant::Log10Two),
        ("fldln2", hw::fldln2, extended::Constant::LnTwo),
        ("fldz", hw::fldz, extended::Constant::Zero),
    ];
    for (n, run, c) in loads {
        let mut b = 0;
        for bits in 0..4u8 {
            let h = (run)(0x037F | u16::from(bits) << 10, [0; 10], [0; 10], [0; 10]);
            if reg(h.st[0]) != extended::constant(c, rounding_from_bits(bits)) || h.sw & 0xFF != 0 {
                b += 1;
            }
        }
        println!("arch    {n:<8} rounding controls=4 mismatches={b}");
        clean &= b == 0;
    }
    for l in first {
        println!("    {l}");
    }
    clean
}

// A pseudo-denormal has exponent field zero and the integer bit set. The
// instruction treats it as the denormal of exponent field one, which is the
// normalization the library asks its caller to apply.
pub(crate) fn normalized(x: Extended) -> Extended {
    if x.sign_exponent & 0x7FFF == 0 && x.significand >> 63 != 0 {
        Extended {
            sign_exponent: x.sign_exponent | 1,
            ..x
        }
    } else {
        x
    }
}

trait Canonical {
    fn exponent_ok(&self) -> bool;
}
impl Canonical for Extended {
    // True for a zero, a denormal, a normal, an infinity or a NaN.
    fn exponent_ok(&self) -> bool {
        use softfpu::x86::extended::{Class, classify};
        !matches!(classify(*self), Class::Unsupported)
    }
}

fn vendor() -> String {
    let id = core::arch::x86_64::__cpuid(0);
    let mut s = Vec::new();
    for w in [id.ebx, id.edx, id.ecx] {
        s.extend_from_slice(&w.to_le_bytes());
    }
    String::from_utf8_lossy(&s).into_owned()
}

// Prints what the host does where softfpu has no kernel yet.
fn dump() {
    println!("FXAM (C3 C2 C1 C0) by operand");
    let cases: &[(&str, Extended)] = &[
        ("+0", ext(false, 0, 0)),
        ("-0", ext(true, 0, 0)),
        ("denormal", ext(false, 0, 1)),
        ("pseudo-denormal", ext(false, 0, 1 << 63)),
        ("normal", ext(false, 0x3FFF, 1 << 63)),
        ("-normal", ext(true, 0x3FFF, 1 << 63)),
        ("unnormal", ext(false, 0x3FFF, 1)),
        ("unnormal e0", ext(false, 0x0001, 1)),
        ("+inf", ext(false, 0x7FFF, 1 << 63)),
        ("pseudo-inf", ext(false, 0x7FFF, 0)),
        ("qNaN", ext(false, 0x7FFF, 0xC000_0000_0000_0000)),
        ("sNaN", ext(false, 0x7FFF, 0xA000_0000_0000_0000)),
        ("pseudo-NaN", ext(false, 0x7FFF, 0x4000_0000_0000_0000)),
        ("pseudo-NaN2", ext(false, 0x7FFF, 1)),
    ];
    for (n, x) in cases {
        let h = hw::fxam(0x037F, x.to_bytes(), [0; 10], [0; 10]);
        println!(
            "  {n:<16} {} C3={} C2={} C1={} C0={}",
            fmt(*x),
            h.sw >> 14 & 1,
            h.sw >> 10 & 1,
            h.sw >> 9 & 1,
            h.sw >> 8 & 1
        );
    }
    println!("FSCALE by +0 with OE and UE unmasked (ST(0) and the status word)");
    let ops: &[(&str, Extended)] = &[
        ("denormal", ext(false, 0, 1)),
        ("pseudo-denormal", ext(false, 0, 1 << 63)),
        ("unnormal", ext(false, 0x3FFF, 1)),
        ("normal", ext(false, 0x3FFF, 1 << 63)),
        ("sNaN", ext(false, 0x7FFF, 0xA000_0000_0000_0000)),
    ];
    for (n, x) in ops {
        let h = hw::fscale(
            0x037F & !0x18,
            x.to_bytes(),
            ext(false, 0, 0).to_bytes(),
            [0; 10],
        );
        println!(
            "  {n:<16} {} -> {} sw={:04x}",
            fmt(*x),
            fmt(reg(h.st[0])),
            h.sw & 0x43FF
        );
    }
    println!("constants by rounding control (nearest, down, up, zero)");
    let consts: [(&str, Runner); 7] = [
        ("fld1", hw::fld1),
        ("fldl2t", hw::fldl2t),
        ("fldl2e", hw::fldl2e),
        ("fldpi", hw::fldpi),
        ("fldlg2", hw::fldlg2),
        ("fldln2", hw::fldln2),
        ("fldz", hw::fldz),
    ];
    for (n, f) in consts {
        let row: Vec<String> = (0..4u16)
            .map(|rc| {
                let h = f(0x037F | rc << 10, [0; 10], [0; 10], [0; 10]);
                format!("{} sw={:04x}", fmt(reg(h.st[0])), h.sw & 0xFF)
            })
            .collect();
        println!("  {n:<7} {}", row.join("  "));
    }
}

pub fn main() {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(String::as_str) {
        Some("check") => {
            let n = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(20_000);
            if !check(n) {
                std::process::exit(1);
            }
        }
        Some("dump") => dump(),
        Some("bench") => bench::run(),
        Some("sweep") => bench::sweep(),
        Some("kernel") => {
            if !kernel::run() {
                std::process::exit(1);
            }
        }
        Some("cycles") => bench::cycles(args.get(2).map_or("base1", String::as_str)),
        Some("chain") => {
            let passes = args
                .get(3)
                .and_then(|p| p.parse().ok())
                .unwrap_or(2_000_000);
            bench::chain(args.get(2).map_or("nop", String::as_str), passes)
        }
        _ => eprintln!("usage: x87-diff check [cases] | dump | bench"),
    }
}
