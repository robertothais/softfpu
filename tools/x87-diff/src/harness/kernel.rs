// x87 behavior that the kernel mediates and a user program can observe: the
// SIGFPE code for each unmasked exception, and the preservation of x87 state
// across context switches and across a signal handler that clobbers the FPU.
// Nothing here touches a device or needs privilege.

use core::arch::asm;
use core::ffi::{c_int, c_void};

// The si_code values of SIGFPE from the Linux ABI (asm-generic/siginfo.h).
const FPE_FLTDIV: c_int = 3;
const FPE_FLTOVF: c_int = 4;
const FPE_FLTUND: c_int = 5;
const FPE_FLTRES: c_int = 6;
const FPE_FLTINV: c_int = 7;

// An exception, its control-word bit, the code the kernel should report, and the
// instruction sequence that raises it alone. Each sequence ends at a point where
// the unmasked exception is pending, and FWAIT delivers it.
struct Trigger {
    name: &'static str,
    bit: u16,
    // The si_code the kernel reports, or None where the mapping is only observed.
    expected: Option<c_int>,
}

const TRIGGERS: [Trigger; 6] = [
    Trigger {
        name: "IE",
        bit: 0x01,
        expected: Some(FPE_FLTINV),
    },
    Trigger {
        name: "DE",
        bit: 0x02,
        expected: None,
    },
    Trigger {
        name: "ZE",
        bit: 0x04,
        expected: Some(FPE_FLTDIV),
    },
    Trigger {
        name: "OE",
        bit: 0x08,
        expected: Some(FPE_FLTOVF),
    },
    Trigger {
        name: "UE",
        bit: 0x10,
        expected: Some(FPE_FLTUND),
    },
    Trigger {
        name: "PE",
        bit: 0x20,
        expected: Some(FPE_FLTRES),
    },
];

const DENORMAL: [u8; 10] = [1, 0, 0, 0, 0, 0, 0, 0, 0, 0];
const MAX: [u8; 10] = [0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFE, 0x7F];
const MIN_NORMAL: [u8; 10] = [0, 0, 0, 0, 0, 0, 0, 0x80, 1, 0];
const THREE: [u8; 10] = [0, 0, 0, 0, 0, 0, 0, 0xC0, 0, 0x40];

extern "C" fn report_code(_: c_int, info: *mut libc::siginfo_t, _: *mut c_void) {
    // SAFETY: the kernel passes a valid siginfo_t to an SA_SIGINFO handler.
    unsafe { libc::_exit((*info).si_code) }
}

// Runs in a forked child: unmask one exception, raise it, and exit with the
// si_code of the SIGFPE, or NO_SIGNAL when none arrives. Linux si_code values
// for SIGFPE run from 1 to 15, so a code outside that range is not a signal.
const NO_SIGNAL: i32 = 100;
const SIGNAL_CODES: core::ops::RangeInclusive<i32> = 1..=15;

fn child(which: usize) -> ! {
    // SAFETY: the child owns its own process state; the pointers name live arrays.
    unsafe {
        let mut action: libc::sigaction = core::mem::zeroed();
        action.sa_sigaction = report_code as *const () as usize;
        action.sa_flags = libc::SA_SIGINFO;
        if libc::sigaction(libc::SIGFPE, &action, core::ptr::null_mut()) != 0 {
            libc::_exit(NO_SIGNAL + 1);
        }
        let cw: u16 = 0x037F & !TRIGGERS[which].bit;
        macro_rules! go {
            ($($line:literal),+) => {
                asm!(
                    "fninit",
                    "fldcw word ptr [{cw}]",
                    $($line,)+
                    "fwait",
                    cw = in(reg) &cw,
                    d = in(reg) &DENORMAL,
                    mx = in(reg) &MAX,
                    mn = in(reg) &MIN_NORMAL,
                    th = in(reg) &THREE,
                    out("st(0)") _, out("st(1)") _, out("st(2)") _, out("st(3)") _,
                    out("st(4)") _, out("st(5)") _, out("st(6)") _, out("st(7)") _,
                    options(nostack),
                )
            };
        }
        match which {
            0 => go!("fld1", "fchs", "fsqrt", "/* {d}{mx}{mn}{th} */"),
            1 => go!(
                "fld tbyte ptr [{d}]",
                "fld1",
                "faddp st(1), st",
                "/* {mx}{mn}{th} */"
            ),
            2 => go!("fld1", "fldz", "fdivp st(1), st", "/* {d}{mx}{mn}{th} */"),
            3 => go!(
                "fld tbyte ptr [{mx}]",
                "fld tbyte ptr [{mx}]",
                "fmulp st(1), st",
                "/* {d}{mn}{th} */"
            ),
            4 => go!(
                "fld tbyte ptr [{mn}]",
                "fld tbyte ptr [{mn}]",
                "fmulp st(1), st",
                "/* {d}{mx}{th} */"
            ),
            _ => go!(
                "fld1",
                "fld tbyte ptr [{th}]",
                "fdivp st(1), st",
                "/* {d}{mx}{mn} */"
            ),
        }
        libc::_exit(NO_SIGNAL)
    }
}

fn signal_codes() -> bool {
    let mut clean = true;
    for (i, t) in TRIGGERS.iter().enumerate() {
        // SAFETY: fork and waitpid are used in the ordinary way; the child never returns.
        let code = unsafe {
            match libc::fork() {
                0 => child(i),
                pid if pid > 0 => {
                    let mut status = 0;
                    let mut waited;
                    loop {
                        waited = libc::waitpid(pid, &mut status, 0);
                        let interrupted = waited < 0
                            && std::io::Error::last_os_error().kind()
                                == std::io::ErrorKind::Interrupted;
                        if !interrupted {
                            break;
                        }
                    }
                    if waited != pid {
                        -3
                    } else if libc::WIFEXITED(status) {
                        libc::WEXITSTATUS(status)
                    } else {
                        -1
                    }
                }
                _ => -2,
            }
        };
        let verdict = match t.expected {
            Some(e) if e == code => "ok",
            Some(_) => {
                clean = false;
                "MISMATCH"
            }
            // A signal must arrive: a non-positive code means the child
            // exited normally or crashed.
            None if SIGNAL_CODES.contains(&code) => "observed",
            None => {
                clean = false;
                "NO SIGNAL"
            }
        };
        println!(
            "kernel  SIGFPE {:<2} si_code={code:<3} expected={:?} {verdict}",
            t.name, t.expected
        );
    }
    clean
}

// Loads eight distinct values and a non-default control word, saves the image,
// and returns it. FRSTOR puts the same state back so the caller can compare.
fn load_state() -> [u8; 108] {
    let mut image = [0u8; 108];
    let values: [[u8; 10]; 8] = core::array::from_fn(|i| {
        let mut v = [0u8; 10];
        v[7] = 0x80;
        v[0] = i as u8 + 1;
        v[8] = 0xFF;
        v[9] = 0x3F;
        v
    });
    let cw: u16 = 0x0A7F;
    // SAFETY: each pointer names a live buffer of the size the instruction uses.
    unsafe {
        asm!(
            "fninit",
            "fldcw word ptr [{cw}]",
            "fld tbyte ptr [{v}]",
            "fld tbyte ptr [{v} + 10]",
            "fld tbyte ptr [{v} + 20]",
            "fld tbyte ptr [{v} + 30]",
            "fld tbyte ptr [{v} + 40]",
            "fld tbyte ptr [{v} + 50]",
            "fld tbyte ptr [{v} + 60]",
            "fld tbyte ptr [{v} + 70]",
            "fnsave [{s}]",
            "frstor [{s}]",
            cw = in(reg) &cw,
            v = in(reg) values.as_ptr(),
            s = in(reg) &mut image,
            out("st(0)") _, out("st(1)") _, out("st(2)") _, out("st(3)") _,
            out("st(4)") _, out("st(5)") _, out("st(6)") _, out("st(7)") _,
            options(nostack),
        );
    }
    image
}

fn save_state() -> [u8; 108] {
    let mut image = [0u8; 108];
    // SAFETY: the buffer is 108 bytes, the size FNSAVE writes.
    unsafe {
        asm!("fnsave [{s}]", s = in(reg) &mut image,
            out("st(0)") _, out("st(1)") _, out("st(2)") _, out("st(3)") _,
            out("st(4)") _, out("st(5)") _, out("st(6)") _, out("st(7)") _,
            options(nostack));
    }
    image
}

// The control word, status word, tag word and the eight registers; the
// instruction and operand pointers change with every instruction.
fn architectural(image: &[u8; 108]) -> Vec<u8> {
    [&image[0..2], &image[4..6], &image[8..10], &image[28..108]].concat()
}

static CLOBBERED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

extern "C" fn clobber(_: c_int) {
    CLOBBERED.store(true, std::sync::atomic::Ordering::SeqCst);
    // SAFETY: the handler only initializes the FPU and loads a constant.
    unsafe {
        asm!("fninit", "fld1", out("st(0)") _, out("st(1)") _, out("st(2)") _, out("st(3)") _,
            out("st(4)") _, out("st(5)") _, out("st(6)") _, out("st(7)") _, options(nostack));
    }
}

fn pin_to_cpu0() -> bool {
    // SAFETY: the set is zero-initialized and sized by the libc type.
    unsafe {
        let mut set: libc::cpu_set_t = core::mem::zeroed();
        libc::CPU_SET(0, &mut set);
        libc::sched_setaffinity(0, core::mem::size_of::<libc::cpu_set_t>(), &set) == 0
    }
}

fn preservation() -> bool {
    let mut clean = true;
    if !pin_to_cpu0() {
        println!("kernel  preservation: pinning to CPU 0 FAILED");
        return false;
    }
    // A second thread on the same CPU runs x87 code that overwrites the registers.
    let run = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(true));
    let flag = run.clone();
    let rival = std::thread::spawn(move || {
        let pinned = pin_to_cpu0();
        while flag.load(std::sync::atomic::Ordering::Relaxed) {
            // SAFETY: balanced stack, no memory operands.
            unsafe {
                asm!("fld1", "fldpi", "fmulp st(1), st", "fsin", "fstp st(0)",
                    out("st(0)") _, out("st(1)") _, out("st(2)") _, out("st(3)") _,
                    out("st(4)") _, out("st(5)") _, out("st(6)") _, out("st(7)") _,
                    options(nostack));
            }
        }
        pinned
    });
    let before = load_state();
    for _ in 0..300 {
        std::thread::yield_now();
        std::thread::sleep(std::time::Duration::from_micros(500));
    }
    let after = save_state();
    run.store(false, std::sync::atomic::Ordering::Relaxed);
    let rival_pinned = rival.join().expect("rival thread");
    if !rival_pinned {
        println!("kernel  preservation: rival pinning to CPU 0 FAILED");
        clean = false;
    }
    let same = architectural(&before) == architectural(&after);
    println!(
        "kernel  context switches (300 yields and sleeps, a rival x87 thread on the same CPU): {}",
        if same { "ok" } else { "STATE CHANGED" }
    );
    clean &= same;
    // Signal delivery: the handler clobbers the FPU, and sigreturn must restore it.
    let before = load_state();
    CLOBBERED.store(false, std::sync::atomic::Ordering::SeqCst);
    // SAFETY: a plain handler is installed and raised on this thread.
    let raised = unsafe {
        libc::signal(libc::SIGUSR1, clobber as *const () as usize) != libc::SIG_ERR
            && libc::raise(libc::SIGUSR1) == 0
    };
    let after = save_state();
    let ran = raised && CLOBBERED.load(std::sync::atomic::Ordering::SeqCst);
    if !ran {
        println!("kernel  signal delivery: the clobbering handler did not run FAILED");
        clean = false;
    }
    let same = architectural(&before) == architectural(&after);
    println!(
        "kernel  signal delivery with a handler that clobbers the FPU: {}",
        if same { "ok" } else { "STATE CHANGED" }
    );
    clean &= same;
    clean
}

pub fn run() -> bool {
    let a = signal_codes();
    let b = preservation();
    a && b
}
