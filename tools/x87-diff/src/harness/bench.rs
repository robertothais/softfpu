// Times each x87 instruction against the matching softfpu kernel.
//
// The native loop reloads the operands, runs the instruction, and pops the
// results on every iteration; a baseline loop with the same loads and pops and
// no instruction is subtracted. The reload keeps every iteration on the same
// operands, so a run never drifts into a different range. The soft loop times
// the kernel and its masked rounding. Times are nanoseconds per instruction at
// whatever clock the core holds during the run, so compare the ratios and the
// ranking, and read cycle counts from a table of the host's microarchitecture.

use core::arch::asm;
use core::hint::black_box;
use std::time::Instant;

use softfpu::x86::{Computed, Double, Extended, Precision, Rounding, extended, transcendental};

const ITERATIONS: u64 = 2_000_000;

// A native loop. `$loads` fill the stack from `{a}` and `{b}`, `$op` is the
// measured instruction, and `$pops` empty the stack.
macro_rules! native {
    ($name:ident, [$($load:literal),*], $op:literal, [$($pop:literal),*]) => {
        fn $name(a: [u8; 10], b: [u8; 10]) -> f64 {
            let cw = 0x037Fu16;
            let mut caller_cw = 0u16;
            let start = Instant::now();
            // SAFETY: the pointers name live buffers of at least 10 and 2
            // bytes, and the loop leaves the x87 stack empty.
            unsafe {
                asm!(
                    "/* {a} {b} */",
                    "fnstcw word ptr [{ocw}]",
                    "fninit",
                    "fldcw word ptr [{cw}]",
                    "2:",
                    $($load,)* $op, $($pop,)*
                    $($load,)* $op, $($pop,)*
                    $($load,)* $op, $($pop,)*
                    $($load,)* $op, $($pop,)*
                    "dec {n}",
                    "jnz 2b",
                    "fldcw word ptr [{ocw}]",
                    ocw = in(reg) &mut caller_cw,
                    cw = in(reg) &cw,
                    a = in(reg) &a,
                    b = in(reg) &b,
                    n = inout(reg) ITERATIONS => _,
                    out("st(0)") _, out("st(1)") _, out("st(2)") _, out("st(3)") _,
                    out("st(4)") _, out("st(5)") _, out("st(6)") _, out("st(7)") _,
                    options(nostack),
                );
            }
            start.elapsed().as_nanos() as f64 / (4 * ITERATIONS) as f64
        }
    };
}

native!(base1, ["fld tbyte ptr [{a}]"], "", ["fstp st(0)"]);
native!(
    base2,
    ["fld tbyte ptr [{b}]", "fld tbyte ptr [{a}]"],
    "",
    ["fstp st(0)", "fstp st(0)"]
);
native!(n_fsin, ["fld tbyte ptr [{a}]"], "fsin", ["fstp st(0)"]);
native!(n_fcos, ["fld tbyte ptr [{a}]"], "fcos", ["fstp st(0)"]);
native!(
    n_fsincos,
    ["fld tbyte ptr [{a}]"],
    "fsincos",
    ["fstp st(0)", "fstp st(0)"]
);
native!(
    n_fptan,
    ["fld tbyte ptr [{a}]"],
    "fptan",
    ["fstp st(0)", "fstp st(0)"]
);
native!(n_f2xm1, ["fld tbyte ptr [{a}]"], "f2xm1", ["fstp st(0)"]);
native!(
    n_fyl2x,
    ["fld tbyte ptr [{b}]", "fld tbyte ptr [{a}]"],
    "fyl2x",
    ["fstp st(0)"]
);
native!(
    n_fyl2xp1,
    ["fld tbyte ptr [{b}]", "fld tbyte ptr [{a}]"],
    "fyl2xp1",
    ["fstp st(0)"]
);
native!(
    n_fpatan,
    ["fld tbyte ptr [{b}]", "fld tbyte ptr [{a}]"],
    "fpatan",
    ["fstp st(0)"]
);
native!(
    n_fscale,
    ["fld tbyte ptr [{b}]", "fld tbyte ptr [{a}]"],
    "fscale",
    ["fstp st(0)", "fstp st(0)"]
);
native!(
    n_fxtract,
    ["fld tbyte ptr [{a}]"],
    "fxtract",
    ["fstp st(0)", "fstp st(0)"]
);
native!(
    n_fprem,
    ["fld tbyte ptr [{b}]", "fld tbyte ptr [{a}]"],
    "fprem",
    ["fstp st(0)", "fstp st(0)"]
);
native!(
    n_fprem1,
    ["fld tbyte ptr [{b}]", "fld tbyte ptr [{a}]"],
    "fprem1",
    ["fstp st(0)", "fstp st(0)"]
);
native!(n_fsqrt, ["fld tbyte ptr [{a}]"], "fsqrt", ["fstp st(0)"]);
native!(
    n_fadd,
    ["fld tbyte ptr [{b}]", "fld tbyte ptr [{a}]"],
    "faddp st(1), st",
    ["fstp st(0)"]
);
native!(
    n_fmul,
    ["fld tbyte ptr [{b}]", "fld tbyte ptr [{a}]"],
    "fmulp st(1), st",
    ["fstp st(0)"]
);
native!(
    n_fdiv,
    ["fld tbyte ptr [{b}]", "fld tbyte ptr [{a}]"],
    "fdivp st(1), st",
    ["fstp st(0)"]
);
native!(
    n_frndint,
    ["fld tbyte ptr [{a}]"],
    "frndint",
    ["fstp st(0)"]
);
native!(n_fxam, ["fld tbyte ptr [{a}]"], "fxam", ["fstp st(0)"]);
native!(
    n_fcom,
    ["fld tbyte ptr [{b}]", "fld tbyte ptr [{a}]"],
    "fcom st(1)",
    ["fstp st(0)", "fstp st(0)"]
);

fn ext(x: f64) -> Extended {
    extended::from_double(Double(x.to_bits())).0
}

fn soft(mut f: impl FnMut()) -> f64 {
    let start = Instant::now();
    for _ in 0..ITERATIONS {
        f();
    }
    start.elapsed().as_nanos() as f64 / ITERATIONS as f64
}

// The fastest of several trials, after a warm-up that raises the core clock.
fn best(mut f: impl FnMut() -> f64) -> f64 {
    (0..7).map(|_| f()).fold(f64::INFINITY, f64::min)
}

// Native trigonometric cost against the argument, to separate an operand effect
// from a measurement artifact.
// Runs one native loop alone, so `perf stat -e cycles:u` around the process counts
// core cycles for it. Each of the ITERATIONS passes holds four instructions.
// The operands are the ones `run` uses.
pub fn cycles(op: &str) {
    let ext_b = |x: f64| ext(x).to_bytes();
    let (a, b) = (ext_b(0.7), ext_b(1.3));
    let run: fn([u8; 10], [u8; 10]) -> f64 = match op {
        "base1" => base1,
        "base2" => base2,
        "fsin" => n_fsin,
        "fcos" => n_fcos,
        "fsincos" => n_fsincos,
        "fptan" => n_fptan,
        "f2xm1" => n_f2xm1,
        "fyl2x" => n_fyl2x,
        "fyl2xp1" => n_fyl2xp1,
        "fpatan" => n_fpatan,
        "fscale" => n_fscale,
        "fxtract" => n_fxtract,
        "fprem" => n_fprem,
        "fprem1" => n_fprem1,
        "fsqrt" => n_fsqrt,
        "fadd" => n_fadd,
        "fmul" => n_fmul,
        "fdiv" => n_fdiv,
        "frndint" => n_frndint,
        "fxam" => n_fxam,
        "fcom" => n_fcom,
        _ => {
            eprintln!("unknown instruction {op}");
            std::process::exit(2);
        }
    };
    let (a, b) = match op {
        "f2xm1" => (ext_b(0.3), b),
        "fyl2x" => (ext_b(3.7), ext_b(1.1)),
        "fyl2xp1" => (ext_b(0.2), ext_b(1.1)),
        "fscale" => (a, ext_b(3.0)),
        "fprem" | "fprem1" => (ext_b(7.3), ext_b(1.1)),
        _ => (a, b),
    };
    println!("{op} {:.3} ns per instruction", run(a, b));
}

pub fn sweep() {
    let warm = Instant::now();
    while warm.elapsed().as_millis() < 300 {
        black_box(base2([0; 10], [0; 10]));
    }
    let b1 = best(|| base1(ext(0.7).to_bytes(), [0; 10]));
    println!(
        "{:<8} {:>9} {:>9} {:>9}",
        "arg", "fsin ns", "fcos ns", "fptan ns"
    );
    for x in [
        0.01, 0.1, 0.7, 0.78, 0.79, 1.5, 2.35, 2.36, 3.0, 3.9, 4.0, 100.0, 1.0e6,
    ] {
        let bytes = ext(x).to_bytes();
        println!(
            "{x:<8} {:>9.2} {:>9.2} {:>9.2}",
            best(|| n_fsin(bytes, bytes)) - b1,
            best(|| n_fcos(bytes, bytes)) - b1,
            best(|| n_fptan(bytes, bytes)) - b1,
        );
    }
}

pub fn run() {
    let warm = Instant::now();
    while warm.elapsed().as_millis() < 300 {
        black_box(base2([0; 10], [0; 10]));
    }
    let rc = Rounding::Nearest;
    let settle = |c: Computed<Extended>| match c {
        Computed::Finished(v, _) => v,
        Computed::Unfinished(u) => transcendental::round(u, rc).value,
    };
    let settle_x = |c: Computed<Extended>| match c {
        Computed::Finished(v, _) => v,
        Computed::Unfinished(u) => extended::round(u, rc, Precision::Extended).value,
    };
    let (a, b, small, big) = (ext(0.7), ext(1.3), ext(1.1), ext(1.3e24));
    let (x73, x03, x37, x02) = (ext(7.3), ext(0.3), ext(3.7), ext(0.2));
    let bytes = |x: Extended| x.to_bytes();
    let (b1, b2) = (
        best(|| base1(bytes(a), bytes(b))),
        best(|| base2(bytes(a), bytes(b))),
    );
    println!(
        "{:<18} {:>10} {:>10} {:>9}",
        "instruction", "native ns", "soft ns", "soft/nat"
    );
    let row = |name: &str, native: f64, soft: f64| {
        println!(
            "{name:<18} {native:>10.2} {soft:>10.2} {:>9.2}",
            soft / native
        );
    };
    // Native operands: ST(0) = first argument, ST(1) = second.
    row(
        "fsin",
        best(|| n_fsin(bytes(a), bytes(a))) - b1,
        best(|| {
            soft(|| {
                black_box(transcendental::sin(black_box(a)).map(settle));
            })
        }),
    );
    row(
        "fcos",
        best(|| n_fcos(bytes(a), bytes(a))) - b1,
        best(|| {
            soft(|| {
                black_box(transcendental::cos(black_box(a)).map(settle));
            })
        }),
    );
    row(
        "fsincos",
        best(|| n_fsincos(bytes(a), bytes(a))) - b1,
        best(|| {
            soft(|| {
                black_box(
                    transcendental::sin_cos(black_box(a)).map(|(s, c)| (settle(s), settle(c))),
                );
            })
        }),
    );
    row(
        "fptan",
        best(|| n_fptan(bytes(a), bytes(a))) - b1,
        best(|| {
            soft(|| {
                black_box(transcendental::tan(black_box(a)).map(settle));
            })
        }),
    );
    row(
        "f2xm1",
        best(|| n_f2xm1(bytes(x03), bytes(a))) - b1,
        best(|| {
            soft(|| {
                black_box(settle(transcendental::exp2m1(black_box(x03))));
            })
        }),
    );
    row(
        "fyl2x",
        best(|| n_fyl2x(bytes(x37), bytes(small))) - b2,
        best(|| {
            soft(|| {
                black_box(settle(transcendental::y_log2(black_box(x37), small)));
            })
        }),
    );
    row(
        "fyl2xp1",
        best(|| n_fyl2xp1(bytes(x02), bytes(small))) - b2,
        best(|| {
            soft(|| {
                black_box(settle(transcendental::y_log2p1(black_box(x02), small)));
            })
        }),
    );
    row(
        "fpatan",
        best(|| n_fpatan(bytes(a), bytes(b))) - b2,
        best(|| {
            soft(|| {
                black_box(settle(transcendental::atan2(black_box(b), a)));
            })
        }),
    );
    row(
        "fscale",
        best(|| n_fscale(bytes(a), bytes(ext(3.0)))) - b2,
        best(|| {
            soft(|| {
                black_box(settle_x(extended::scale(black_box(a), ext(3.0))));
            })
        }),
    );
    row(
        "fxtract",
        best(|| n_fxtract(bytes(a), bytes(a))) - b1,
        best(|| {
            soft(|| {
                black_box(extended::extract(black_box(a)));
            })
        }),
    );
    row(
        "fprem (1 step)",
        best(|| n_fprem(bytes(x73), bytes(small))) - b2,
        best(|| {
            soft(|| {
                black_box(extended::remainder(black_box(x73), small).0);
            })
        }),
    );
    row(
        "fprem (partial)",
        best(|| n_fprem(bytes(big), bytes(small))) - b2,
        best(|| {
            soft(|| {
                black_box(extended::remainder(black_box(big), small).0);
            })
        }),
    );
    row(
        "fprem1 (1 step)",
        best(|| n_fprem1(bytes(x73), bytes(small))) - b2,
        best(|| {
            soft(|| {
                black_box(extended::remainder_nearest(black_box(x73), small).0);
            })
        }),
    );
    row(
        "fsqrt",
        best(|| n_fsqrt(bytes(a), bytes(a))) - b1,
        best(|| {
            soft(|| {
                black_box(settle_x(extended::sqrt(black_box(a))));
            })
        }),
    );
    row(
        "fadd",
        best(|| n_fadd(bytes(a), bytes(b))) - b2,
        best(|| {
            soft(|| {
                black_box(settle_x(extended::add(black_box(a), b, rc)));
            })
        }),
    );
    row(
        "fmul",
        best(|| n_fmul(bytes(a), bytes(b))) - b2,
        best(|| {
            soft(|| {
                black_box(settle_x(extended::multiply(black_box(a), b)));
            })
        }),
    );
    row(
        "fdiv",
        best(|| n_fdiv(bytes(a), bytes(b))) - b2,
        best(|| {
            soft(|| {
                black_box(settle_x(extended::divide(black_box(a), b)));
            })
        }),
    );
    row(
        "frndint",
        best(|| n_frndint(bytes(ext(2.5)), bytes(a))) - b1,
        best(|| {
            soft(|| {
                black_box(extended::round_to_integral(black_box(ext(2.5)), rc));
            })
        }),
    );
    row(
        "fxam",
        best(|| n_fxam(bytes(a), bytes(a))) - b1,
        best(|| {
            soft(|| {
                black_box(extended::classify(black_box(a)));
            })
        }),
    );
    row(
        "fcom",
        best(|| n_fcom(bytes(a), bytes(b))) - b2,
        best(|| {
            soft(|| {
                black_box(extended::compare(black_box(a), b, true));
            })
        }),
    );
}

// Runs a chain of dependent instructions alone, so `perf stat -e cycles:u` around
// the process counts latency in core cycles. Each of the `passes` (two million
// by default) holds sixteen instructions. FADD, FMUL and FDIV feed their result back through ST(0)
// with a second operand that leaves the value in the normal range (a tiny
// increment, 1.0 and 1.0); FRNDINT rounds an integer. FXAM and FCOM write no
// register, so they have no chain: their run reports throughput on a fixed
// operand. `nop` with one pass measures process start and setup alone, the baseline
// the instruction counts subtract.
pub fn chain(op: &str, passes: u64) {
    let one = ext(1.0).to_bytes();
    let two = ext(2.0).to_bytes();
    let tiny = ext(1.0e-9).to_bytes();
    macro_rules! chain {
        ($setup:literal, $setup2:literal, $op:literal) => {{
            // SAFETY: the pointers name live 10-byte buffers; the loop leaves the
            // x87 stack empty and restores nothing it does not own.
            unsafe {
                asm!(
                    "/* {a} {b} {t} */",
                    "fninit",
                    $setup,
                    $setup2,
                    "2:",
                    $op, $op, $op, $op, $op, $op, $op, $op,
                    $op, $op, $op, $op, $op, $op, $op, $op,
                    "dec {n}",
                    "jnz 2b",
                    "fninit",
                    a = in(reg) &one,
                    b = in(reg) &tiny,
                    t = in(reg) &two,
                    n = inout(reg) passes => _,
                    out("st(0)") _, out("st(1)") _, out("st(2)") _, out("st(3)") _,
                    out("st(4)") _, out("st(5)") _, out("st(6)") _, out("st(7)") _,
                    options(nostack),
                );
            }
        }};
    }
    match op {
        "nop" => chain!("fld tbyte ptr [{a}]", "fld tbyte ptr [{a}]", ""),
        "fadd" => chain!(
            "fld tbyte ptr [{b}]",
            "fld tbyte ptr [{a}]",
            "fadd st(0), st(1)"
        ),
        "fmul" => chain!(
            "fld tbyte ptr [{a}]",
            "fld tbyte ptr [{a}]",
            "fmul st(0), st(1)"
        ),
        "fdiv" => chain!(
            "fld tbyte ptr [{a}]",
            "fld tbyte ptr [{a}]",
            "fdiv st(0), st(1)"
        ),
        "frndint" => chain!("fld tbyte ptr [{t}]", "fld tbyte ptr [{t}]", "frndint"),
        "fxam" => chain!("fld tbyte ptr [{a}]", "fld tbyte ptr [{a}]", "fxam"),
        "fcom" => chain!("fld tbyte ptr [{a}]", "fld tbyte ptr [{t}]", "fcom st(1)"),
        _ => {
            eprintln!("unknown chain instruction {op}");
            std::process::exit(2);
        }
    }
    println!("chain {op} {} instructions", 16 * passes);
}
