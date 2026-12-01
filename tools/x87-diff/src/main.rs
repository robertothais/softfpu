// Differential test of softfpu's x87 kernels against the host FPU. The harness
// runs x87 instructions through inline assembly, so it builds its body on
// x86-64 only; elsewhere the binary reports that and exits, which leaves the
// workspace buildable on every architecture that softfpu itself supports.

#[cfg(target_arch = "x86_64")]
mod harness;

#[cfg(target_arch = "x86_64")]
fn main() {
    harness::main();
}

#[cfg(not(target_arch = "x86_64"))]
fn main() {
    eprintln!("x87-diff needs an x86-64 host with an x87 FPU");
    std::process::exit(2);
}
