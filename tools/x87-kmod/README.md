# x87-kmod

A read-only kernel-mode view of the x87 control state. Control-register behavior is invisible from user mode, so `x87-diff kernel` cannot cover it.

The module `x87_probe` logs, once at load:

- CR0 bits MP, EM, TS, NE, WP and CR4 bits OSFXSR, OSXMMEXCPT, OSXSAVE;
- XCR0 and the XSAVE area sizes from CPUID leaf 0xD;
- FCW, FSW and MXCSR as read inside a `kernel_fpu_begin` section.

It writes no control register and raises no exception.

## Arming gate

The module returns `-EPERM` unless it loads with `arm=1`. The unset and `arm=0` loads are the gate-off controls.

## Running it

`run-in-guest.sh` builds the module against the running kernel's headers and boots that kernel in a throwaway KVM guest. It needs `make`, the compiler the kernel was built with (the Makefile passes `LLVM=1`; run `make LLVM=` for a GCC-built kernel), a static C library for the guest's `init`, `cpio`, `zstd`, `qemu-system-x86_64` and `/dev/kvm`. `X87_KMOD_KERNEL` names another kernel image. Load the module on bare metal only with an arming decision of your own.

## Measured on one guest (`guest-log-linux-7.3.5.txt`; Linux 7.3.5, AMD Zen 3 host CPU, KVM)

| Field | Value |
|---|---|
| gate-off loads (no parameter, `arm=0`) | rejected, `EPERM` |
| `arm=1` load | accepted |
| CR0 | `0x80050033`: MP=1, EM=0, TS=0, NE=1, WP=1 |
| CR4 OSFXSR, OSXMMEXCPT, OSXSAVE | 1, 1, 1 |
| XCR0 | `0x207` |
| XSAVE size enabled | 2440 bytes |
| in-kernel FCW, FSW, MXCSR | `0x037f`, `0x0000`, `0x1f80` |

CR0.NE=1 matches the native error-reporting mode that makes an unmasked x87 exception arrive as `#MF` and then `SIGFPE`. The values come from one guest and one kernel; a guest's CR0 and XCR0 are the hypervisor's, so the numbers describe the kernel's setup and not the silicon.

Not covered: writing CR0.EM or CR0.TS to trigger `#NM`, and reading an XSAVE image. Both change live FPU state and need their own gate.
