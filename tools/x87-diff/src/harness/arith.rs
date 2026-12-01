// Arithmetic under each precision control, and conversions through memory.

use softfpu::Tininess;
use softfpu::x86::{
    Computed, Double, Exceptions, Extended, Precision, Rounding, Single, extended,
    rounding_from_bits,
};

use crate::harness::{C1, FLAGS, Rng, Runner, Tally, fmt, near, operand, reg};

#[derive(Clone, Copy)]
enum Kind {
    Add,
    Sub,
    SubR,
    Mul,
    Div,
    DivR,
    Sqrt,
}

const KINDS: [(&str, Kind, Runner); 7] = [
    ("fadd", Kind::Add, crate::harness::hw::fadd),
    ("fsub", Kind::Sub, crate::harness::hw::fsub),
    ("fsubr", Kind::SubR, crate::harness::hw::fsubr),
    ("fmul", Kind::Mul, crate::harness::hw::fmul),
    ("fdiv", Kind::Div, crate::harness::hw::fdiv),
    ("fdivr", Kind::DivR, crate::harness::hw::fdivr),
    ("fsqrt", Kind::Sqrt, crate::harness::hw::fsqrt),
];

fn precision(pc: u16) -> Precision {
    match pc {
        0 => Precision::Single,
        2 => Precision::Double,
        _ => Precision::Extended,
    }
}

fn model(kind: Kind, a: Extended, b: Extended, rc: Rounding) -> Computed<Extended> {
    match kind {
        Kind::Add => extended::add(a, b, rc),
        Kind::Sub => extended::subtract(a, b, rc),
        Kind::SubR => extended::subtract(b, a, rc),
        Kind::Mul => extended::multiply(a, b),
        Kind::Div => extended::divide(a, b),
        Kind::DivR => extended::divide(b, a),
        Kind::Sqrt => extended::sqrt(a),
    }
}

// Operand pairs at the underflow and overflow edges, with significands whose
// product or quotient sits exactly on a rounding tie after denormalization.
// Turns a denormal into the pseudo-denormal of the same significand.
fn pseudo(x: Extended) -> Extended {
    if x.exponent() == 0 && !x.is_zero() {
        Extended {
            significand: x.significand | 1 << 63,
            ..x
        }
    } else {
        x
    }
}

fn edge_pair(r: &mut Rng) -> (Extended, Extended) {
    const SIGNIFICANDS: [u64; 6] = [
        1 << 63,
        1 << 63 | 1,
        !0,
        !0 - 1,
        0xC000_0000_0000_0000,
        1 << 63 | 1 << 11,
    ];
    let pick = |r: &mut Rng, exponents: &[u16]| Extended {
        sign_exponent: (r.next() as u16 & 0x8000)
            | exponents[r.below(exponents.len() as u64) as usize],
        significand: SIGNIFICANDS[r.below(6) as usize],
    };
    match r.below(3) {
        // A near-minimum value scaled by one half or a power of two below one.
        0 => (
            pick(r, &[0x0001, 0x0002, 0x0000]),
            pick(r, &[0x3FFE, 0x3FFD, 0x3FFC]),
        ),
        // A near-maximum value scaled by two or a power of two above one.
        1 => (
            pick(r, &[0x7FFE, 0x7FFD]),
            pick(r, &[0x4000, 0x4001, 0x3FFF]),
        ),
        _ => (
            pick(r, &[0x0001, 0x7FFE, 0x3FFF]),
            pick(r, &[0x0001, 0x7FFE, 0x3FFF]),
        ),
    }
}

// FADD, FSUB, FSUBR, FMUL, FDIV, FDIVR and FSQRT at precision control 24, 53
// and 64 bits, with every exception masked and with OE and UE unmasked.
pub fn run(cases: u64, examples: usize) -> bool {
    let mut clean = true;
    for (name, kind, run) in KINDS {
        // Indexed by precision control (24, 53, 64) and then by masked or unmasked.
        let mut tally: Vec<Tally> = (0..6).map(|_| Tally::default()).collect();
        let mut r = Rng(0xA21F_0000_5EED_0001 ^ name.len() as u64);
        for _ in 0..cases {
            let (a, b) = if r.below(5) == 0 {
                edge_pair(&mut r)
            } else {
                let a = operand(&mut r, 0x7FFE);
                let b = if r.below(3) == 0 {
                    near(&mut r, a)
                } else {
                    operand(&mut r, 0x7FFE)
                };
                match r.below(12) {
                    0 => (a, a),
                    1 => (a, extended::negate(a)),
                    2 => (pseudo(a), b),
                    3 => (a, pseudo(b)),
                    _ => (a, b),
                }
            };
            // A pseudo-denormal reaches the library as the denormal of exponent field
            // one, which is what its caller supplies.
            let (hw_a, hw_b) = (a, b);
            let (a, b) = (crate::harness::normalized(a), crate::harness::normalized(b));
            for (pi, pc) in [0u16, 2, 3].into_iter().enumerate() {
                for bits in 0..4u8 {
                    let rc = rounding_from_bits(bits);
                    for unmasked in [false, true] {
                        let mut cw = 0x007F | pc << 8 | u16::from(bits) << 10;
                        if unmasked {
                            cw &= !0x18;
                        }
                        let h = run(cw, hw_a.to_bytes(), hw_b.to_bytes(), [0; 10]);
                        let (v, f, up) = match model(kind, a, b, rc) {
                            Computed::Finished(v, f) => (v, f.0, false),
                            Computed::Unfinished(u) => {
                                let m = extended::round(u, rc, precision(pc));
                                let x = if unmasked {
                                    extended::round_unmasked(u, rc, precision(pc))
                                } else {
                                    m
                                };
                                (x.value, x.exceptions.0, x.rounded_up)
                            }
                        };
                        let bad = [
                            reg(h.st[0]) != v,
                            h.sw & FLAGS != u16::from(f) & FLAGS,
                            h.sw & C1 != if up { C1 } else { 0 },
                        ];
                        let t = &mut tally[pi * 2 + usize::from(unmasked)];
                        t.cases += 1;
                        crate::harness::fold(&mut t.digest, &h.st[0]);
                        crate::harness::fold(&mut t.digest, &h.sw.to_le_bytes());
                        // The caller reports DE: a denormal or pseudo-denormal source operand
                        // sets it unless the operation is invalid.
                        let denormal = |x: Extended| x.exponent() == 0 && !x.is_zero();
                        let (a, b) = (hw_a, hw_b);
                        let binary = !matches!(kind, Kind::Sqrt);
                        let nan = a.is_nan() || (binary && b.is_nan());
                        let source = !nan && (denormal(a) || (binary && denormal(b)));
                        // IE and ZE take precedence over DE.
                        let expected_de = source && f & 5 == 0;
                        if (h.sw & 2 != 0) != expected_de {
                            t.de += 1;
                            if t.first.len() < examples {
                                t.first.push(format!(
                                    "DE a={} b={} pc={pc} rc={bits} hw sw={:04x} expected DE={expected_de}",
                                    fmt(a), fmt(b), h.sw
                                ));
                            }
                        }
                        if bad.iter().any(|&x| x) {
                            t.value += u64::from(bad[0]);
                            t.flags += u64::from(bad[1]);
                            t.cc += u64::from(bad[2]);
                            if t.first.len() < examples {
                                t.first.push(format!(
                                    "a={} b={} pc={pc} rc={bits} un={unmasked} hw={} sw={:04x} | soft={} flags={f:02x} up={up}",
                                    fmt(a), fmt(b), fmt(reg(h.st[0])), h.sw, fmt(v)
                                ));
                            }
                        }
                    }
                }
            }
        }
        for (i, t) in tally.iter().enumerate() {
            let label = format!(
                "{name} pc={}{}",
                [24, 53, 64][i / 2],
                if i % 2 == 1 { "/un" } else { "" }
            );
            println!(
                "arch    {label:<16} cases={:<9} value={:<7} flags={:<7} c1={:<7} de={:<5} digest={:016x}",
                t.cases, t.value, t.flags, t.cc, t.de, t.digest
            );
            for line in &t.first {
                println!("    {line}");
            }
            clean &= t.value + t.flags + t.cc + t.de == 0;
        }
    }
    clean
}

fn le(bytes: &[u8], width: usize) -> Vec<u8> {
    bytes[..width].to_vec()
}

// FIST, FISTTP, FILD, FLD and FST between memory and the stack, and FCOMI.
pub fn memory(cases: u64, examples: usize) -> bool {
    let mut clean = true;
    let mut r = Rng(0x3E30_0000_5EED_0002);
    let mut report = |name: &str, cases: u64, bad: u64, first: &[String], digest: u64| {
        println!("arch    {name:<9} cases={cases:<9} mismatches={bad:<5} digest={digest:016x}");
        for l in first.iter().take(examples) {
            println!("    {l}");
        }
        clean &= bad == 0;
    };
    // An operand that lands around the edges of each integer width.
    let edge = |r: &mut Rng| -> Extended {
        let bits = [14u16, 15, 16, 30, 31, 32, 62, 63, 64];
        let negative = u16::from(r.next() & 1 == 1) << 15;
        match r.below(4) {
            0 => operand(r, 0x7FFE),
            // Exact boundaries: 2^n, 2^n - 1, 2^n - 0.5 and 2^n + 0.5 for each width.
            1 => {
                let n = [15u16, 31, 63][r.below(3) as usize];
                let (e, s) = match r.below(4) {
                    0 => (n, 1u64 << 63),
                    1 => (n - 1, !0u64 << (64 - n)),
                    2 => (n - 1, !0u64 << (63 - n)),
                    // 2^n + 0.5 needs a bit below the unit digit; at n = 63 the
                    // smallest step above 2^n is one unit, so the third bit is 1.
                    _ => (n, 1u64 << 63 | if n == 63 { 1 } else { 1u64 << (62 - n) }),
                };
                Extended {
                    sign_exponent: negative | (0x3FFF + e),
                    significand: s,
                }
            }
            _ => {
                let e = 0x3FFF + bits[r.below(9) as usize] - r.below(2) as u16;
                Extended {
                    sign_exponent: (r.next() as u16 & 0x8000) | e,
                    significand: r.next() | 1 << 63,
                }
            }
        }
    };
    type Run = fn(u16, [u8; 10], [u8; 10], [u8; 10]) -> crate::harness::hw::Hw;
    let stores: [(&str, Run, usize, bool); 6] = [
        ("fist16", crate::harness::hw::fist16, 2, false),
        ("fist32", crate::harness::hw::fist32, 4, false),
        ("fist64", crate::harness::hw::fist64, 8, false),
        ("fisttp16", crate::harness::hw::fisttp16, 2, true),
        ("fisttp32", crate::harness::hw::fisttp32, 4, true),
        ("fisttp64", crate::harness::hw::fisttp64, 8, true),
    ];
    for (name, run, width, truncate) in stores {
        if truncate && !std::arch::is_x86_feature_detected!("sse3") {
            println!("skip    {name:<9} the host lacks SSE3");
            continue;
        }
        let (mut bad, mut first, mut n) = (0u64, vec![], 0u64);
        let mut dig = crate::harness::FNV_BASIS;
        for _ in 0..cases {
            let a = edge(&mut r);
            for bits in 0..4u8 {
                let rc = if truncate {
                    Rounding::TowardZero
                } else {
                    rounding_from_bits(bits)
                };
                let h = run(
                    0x037F | u16::from(bits) << 10,
                    a.to_bytes(),
                    [0; 10],
                    [0; 10],
                );
                let (bytes, flags, up) = match width {
                    2 => {
                        let s = extended::to_i16(a, rc);
                        (s.value.to_le_bytes().to_vec(), s.exceptions, s.rounded_up)
                    }
                    4 => {
                        let s = extended::to_i32(a, rc);
                        (s.value.to_le_bytes().to_vec(), s.exceptions, s.rounded_up)
                    }
                    _ => {
                        let s = extended::to_i64(a, rc);
                        (s.value.to_le_bytes().to_vec(), s.exceptions, s.rounded_up)
                    }
                };
                crate::harness::fold(&mut dig, &h.mem);
                crate::harness::fold(&mut dig, &h.st[0]);
                crate::harness::fold(&mut dig, &h.sw.to_le_bytes());
                n += 1;
                if le(&h.mem, width) != bytes
                    || h.sw & FLAGS != u16::from(flags.0) & FLAGS
                    || h.sw & C1 != if up { C1 } else { 0 }
                {
                    bad += 1;
                    first.push(format!(
                        "a={} rc={bits} hw={:02x?} sw={:04x} | soft={bytes:02x?} flags={:02x}",
                        fmt(a),
                        le(&h.mem, width),
                        h.sw,
                        flags.0
                    ));
                }
            }
        }
        report(name, n, bad, &first, dig);
    }
    let loads: [(&str, Run, usize); 3] = [
        ("fild16", crate::harness::hw::fild16, 2),
        ("fild32", crate::harness::hw::fild32, 4),
        ("fild64", crate::harness::hw::fild64, 8),
    ];
    for (name, run, width) in loads {
        let (mut bad, mut first) = (0u64, vec![]);
        let mut dig = crate::harness::FNV_BASIS;
        for _ in 0..cases {
            let v = r.next();
            let mut m = [0u8; 10];
            m[..8].copy_from_slice(&v.to_le_bytes());
            let signed = match width {
                2 => i64::from(v as i16),
                4 => i64::from(v as i32),
                _ => v as i64,
            };
            let h = run(0x037F, [0; 10], [0; 10], m);
            crate::harness::fold(&mut dig, &h.st[0]);
            crate::harness::fold(&mut dig, &h.sw.to_le_bytes());
            if reg(h.st[0]) != Extended::from_i64(signed) || h.sw & FLAGS != 0 {
                bad += 1;
                first.push(format!("{signed} hw={} sw={:04x}", fmt(reg(h.st[0])), h.sw));
            }
        }
        report(name, cases, bad, &first, dig);
    }
    // FLD from binary32 and binary64, including NaNs, denormals and infinities.
    for (name, run, double) in [
        ("fld32", crate::harness::hw::fld32 as Run, false),
        ("fld64", crate::harness::hw::fld64, true),
    ] {
        let (mut bad, mut first) = (0u64, vec![]);
        let mut dig = crate::harness::FNV_BASIS;
        for _ in 0..cases {
            let v = r.next();
            let v = match r.below(4) {
                0 => {
                    v & if double {
                        0x800F_FFFF_FFFF_FFFF
                    } else {
                        0x807F_FFFF
                    }
                }
                1 => {
                    v | if double {
                        0x7FF0_0000_0000_0000
                    } else {
                        0x7F80_0000
                    }
                }
                _ => v,
            };
            // One case in six keeps only the sign and exponent: a zero, an infinity or a
            // power of two.
            let v = if r.below(6) == 0 {
                v & if double {
                    0xFFF0_0000_0000_0000
                } else {
                    0xFF80_0000
                }
            } else {
                v
            };
            let mut m = [0u8; 10];
            m[..8].copy_from_slice(&v.to_le_bytes());
            let h = run(0x037F, [0; 10], [0; 10], m);
            crate::harness::fold(&mut dig, &h.st[0]);
            crate::harness::fold(&mut dig, &h.sw.to_le_bytes());
            // The caller reports DE for a denormal source.
            let fraction_mask = if double {
                (1u64 << 52) - 1
            } else {
                (1u64 << 23) - 1
            };
            let exponent_mask = if double {
                0x7FFu64 << 52
            } else {
                0xFFu64 << 23
            };
            let denormal = v & exponent_mask == 0 && v & fraction_mask != 0;
            if (h.sw & 2 != 0) != denormal {
                bad += 1;
                first.push(format!(
                    "DE {v:016x} hw sw={:04x} expected DE={denormal}",
                    h.sw
                ));
            }
            let (want, f) = if double {
                extended::from_double(Double(v))
            } else {
                extended::from_single(Single(v as u32))
            };
            if reg(h.st[0]) != want || h.sw & FLAGS != u16::from(f.0) & FLAGS {
                bad += 1;
                first.push(format!(
                    "{v:016x} hw={} sw={:04x} | soft={} flags={:02x}",
                    fmt(reg(h.st[0])),
                    h.sw,
                    fmt(want),
                    f.0
                ));
            }
        }
        report(name, cases, bad, &first, dig);
    }
    // FST to binary32 and binary64, masked, under each rounding control.
    for (name, run, double) in [
        ("fst32", crate::harness::hw::fst32 as Run, false),
        ("fst64", crate::harness::hw::fst64, true),
    ] {
        let (mut bad, mut first, mut n) = (0u64, vec![], 0u64);
        let mut dig = crate::harness::FNV_BASIS;
        for _ in 0..cases {
            let a = match r.below(4) {
                0 => operand(&mut r, 0x7FFE),
                // A tie at the target precision just around the smallest normal: the rounded
                // result sits on the tininess boundary for before and after rounding.
                1 => {
                    let precision: u32 = if double { 53 } else { 24 };
                    let min_normal = if double { 0x3FFF - 1022 } else { 0x3FFF - 126 };
                    let significand = (r.next() | 1 << 63) & !((1u64 << (64 - precision)) - 1)
                        | 1u64 << (63 - precision);
                    let significand = if r.below(2) == 0 {
                        !0 << (64 - precision) | 1 << (63 - precision)
                    } else {
                        significand
                    };
                    Extended {
                        sign_exponent: (r.next() as u16 & 0x8000)
                            | (min_normal - r.below(3) as u16),
                        significand,
                    }
                }
                _ => {
                    let centre = if double { 0x3FFF - 1022 } else { 0x3FFF - 126 };
                    let e = (centre + r.below(110) as i32 - 55) as u16;
                    let e = if r.below(2) == 0 {
                        e
                    } else {
                        0x3FFF + (if double { 1023 } else { 127 }) - 30 + r.below(60) as u16
                    };
                    Extended {
                        sign_exponent: (r.next() as u16 & 0x8000) | e,
                        significand: r.next() | 1 << 63,
                    }
                }
            };
            for bits in 0..4u8 {
                let rc = rounding_from_bits(bits);
                let h = run(
                    0x037F | u16::from(bits) << 10,
                    a.to_bytes(),
                    [0; 10],
                    [0; 10],
                );
                let (got, f, up): (Vec<u8>, Exceptions, bool) = if double {
                    match extended::to_double(a) {
                        Computed::Finished(v, f) => (v.0.to_le_bytes().to_vec(), f, false),
                        Computed::Unfinished(u) => {
                            let x = u.round(rc, Tininess::AfterRounding);
                            (
                                x.value.0.to_le_bytes().to_vec(),
                                Exceptions::from(x.exceptions),
                                x.rounded_up,
                            )
                        }
                    }
                } else {
                    match extended::to_single(a) {
                        Computed::Finished(v, f) => (v.0.to_le_bytes().to_vec(), f, false),
                        Computed::Unfinished(u) => {
                            let x = u.round(rc, Tininess::AfterRounding);
                            (
                                x.value.0.to_le_bytes().to_vec(),
                                Exceptions::from(x.exceptions),
                                x.rounded_up,
                            )
                        }
                    }
                };
                let width = got.len();
                crate::harness::fold(&mut dig, &h.mem);
                crate::harness::fold(&mut dig, &h.st[0]);
                crate::harness::fold(&mut dig, &h.sw.to_le_bytes());
                n += 1;
                if le(&h.mem, width) != got
                    || h.sw & FLAGS != u16::from(f.0) & FLAGS
                    || h.sw & C1 != if up { C1 } else { 0 }
                {
                    bad += 1;
                    first.push(format!(
                        "a={} rc={bits} hw={:02x?} sw={:04x} | soft={got:02x?} flags={:02x}",
                        fmt(a),
                        le(&h.mem, width),
                        h.sw,
                        f.0
                    ));
                }
            }
        }
        report(name, n, bad, &first, dig);
    }
    // FCOMI and FUCOMI report through EFLAGS.
    for (name, signalling) in [("fcomi", true), ("fucomi", false)] {
        let (mut bad, mut first) = (0u64, vec![]);
        let mut dig = crate::harness::FNV_BASIS;
        for _ in 0..cases {
            let a = operand(&mut r, 0x7FFE);
            let b = if r.below(8) == 0 {
                a
            } else {
                operand(&mut r, 0x7FFE)
            };
            let ([cf, zf, pf, of, sf], sw) = comi(signalling, a, b);
            crate::harness::fold(&mut dig, &[cf, zf, pf, of, sf]);
            crate::harness::fold(&mut dig, &sw.to_le_bytes());
            let (rel, f) = extended::compare(a, b, signalling);
            let want = match rel {
                softfpu::Relation::Greater => (0, 0, 0),
                softfpu::Relation::Less => (1, 0, 0),
                softfpu::Relation::Equal => (0, 1, 0),
                softfpu::Relation::Unordered => (1, 1, 1),
            };
            if (cf, zf, pf) != want
                || (of, sf) != (0, 0)
                || sw & C1 != 0
                || sw & FLAGS != u16::from(f.0) & FLAGS
            {
                bad += 1;
                first.push(format!(
                    "a={} b={} hw cf,zf,pf={cf}{zf}{pf} sw={sw:04x} | soft={rel:?} flags={:02x}",
                    fmt(a),
                    fmt(b),
                    f.0
                ));
            }
        }
        report(name, cases, bad, &first, dig);
    }
    clean
}

// Runs FCOMI or FUCOMI on a and b after setting OF and SF, and returns CF, ZF,
// PF, OF, SF and the status word. The instruction clears OF and SF; AF is not read.
fn comi(signalling: bool, a: Extended, b: Extended) -> ([u8; 5], u16) {
    use core::arch::asm;
    let (a, b, cw) = (a.to_bytes(), b.to_bytes(), 0x037Fu16);
    let mut save = [0u8; 108];
    let mut caller_cw = 0u16;
    let (mut cf, mut zf, mut pf, mut of, mut sf) = (0u8, 0u8, 0u8, 0u8, 0u8);
    // SAFETY: each pointer names a live buffer of the size the instruction uses.
    unsafe {
        macro_rules! go {
            ($ins:literal) => {
                asm!(
                    "fnstcw word ptr [{ocw}]",
                    "fninit",
                    "fldcw word ptr [{cw}]",
                    "fld tbyte ptr [{b}]",
                    "fld tbyte ptr [{a}]",
                    "mov eax, 0x7fffffff",
                    "add eax, 1",
                    $ins,
                    "setb {cf}",
                    "sete {zf}",
                    "setp {pf}",
                    "seto {of}",
                    "sets {sf}",
                    "fnsave [{s}]",
                    "fldcw word ptr [{ocw}]",
                    ocw = in(reg) &mut caller_cw,
                    cw = in(reg) &cw,
                    a = in(reg) &a,
                    b = in(reg) &b,
                    s = in(reg) &mut save,
                    cf = out(reg_byte) cf,
                    zf = out(reg_byte) zf,
                    pf = out(reg_byte) pf,
                    of = out(reg_byte) of,
                    sf = out(reg_byte) sf,
                    out("eax") _,
                    out("st(0)") _, out("st(1)") _, out("st(2)") _, out("st(3)") _,
                    out("st(4)") _, out("st(5)") _, out("st(6)") _, out("st(7)") _,
                    options(nostack),
                )
            };
        }
        if signalling {
            go!("fcomi st, st(1)");
        } else {
            go!("fucomi st, st(1)");
        }
    }
    ([cf, zf, pf, of, sf], u16::from_le_bytes([save[4], save[5]]))
}
