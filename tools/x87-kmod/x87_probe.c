// SPDX-License-Identifier: GPL-2.0
// Read-only x87 probe for a kernel-mode view of the FPU: CR0 and CR4 control
// bits, XCR0, the XSAVE area sizes from CPUID leaf 0xD, and the x87 state a
// kernel FPU section starts with. The module refuses to load unless arm=1.
// No control register is written. Run it only inside a throwaway virtual
// machine; see README.md.
#include <linux/module.h>
#include <linux/kernel.h>
#include <linux/init.h>
#include <asm/fpu/api.h>
#include <asm/processor.h>
#include <asm/special_insns.h>
#include <asm/cpufeature.h>
#include <asm/cpuid/api.h>

static int arm;
module_param(arm, int, 0444);
MODULE_PARM_DESC(arm, "set to 1 to run the read-only probe");

static int __init x87_probe_init(void)
{
	unsigned long cr0, cr4;
	u64 xcr0 = 0;
	u32 a, b, c, d;
	u16 fcw = 0xFFFF, fsw = 0xFFFF;
	u32 mxcsr = 0;

	if (arm != 1) {
		pr_err("x87_probe: refused, load with arm=1\n");
		return -EPERM;
	}
	cr0 = read_cr0();
	cr4 = __read_cr4();
	pr_info("x87_probe: CR0=%#lx MP=%lu EM=%lu TS=%lu NE=%lu WP=%lu\n", cr0,
		(cr0 >> 1) & 1, (cr0 >> 2) & 1, (cr0 >> 3) & 1, (cr0 >> 5) & 1,
		(cr0 >> 16) & 1);
	pr_info("x87_probe: CR4=%#lx OSFXSR=%lu OSXMMEXCPT=%lu OSXSAVE=%lu\n", cr4,
		(cr4 >> 9) & 1, (cr4 >> 10) & 1, (cr4 >> 18) & 1);
	if (cr4 & (1UL << 18)) {
		u32 lo, hi;
		asm volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
		xcr0 = ((u64)hi << 32) | lo;
		pr_info("x87_probe: XCR0=%#llx\n", xcr0);
	}
	cpuid_count(0xD, 0, &a, &b, &c, &d);
	pr_info("x87_probe: CPUID.D.0 supported_xcr0=%#x xsave_size_enabled=%u xsave_size_max=%u\n",
		a, b, c);
	cpuid_count(0xD, 1, &a, &b, &c, &d);
	pr_info("x87_probe: CPUID.D.1 eax=%#x (XSAVEOPT=%u XSAVEC=%u XSAVES=%u) size_enabled=%u\n",
		a, a & 1, (a >> 1) & 1, (a >> 3) & 1, b);
	kernel_fpu_begin();
	asm volatile("fnstcw %0" : "=m"(fcw));
	asm volatile("fnstsw %0" : "=m"(fsw));
	asm volatile("stmxcsr %0" : "=m"(mxcsr));
	kernel_fpu_end();
	pr_info("x87_probe: in-kernel FCW=%#06x FSW=%#06x MXCSR=%#x\n", fcw, fsw, mxcsr);
	pr_info("x87_probe: done\n");
	return 0;
}

static void __exit x87_probe_exit(void) {}

module_init(x87_probe_init);
module_exit(x87_probe_exit);
MODULE_LICENSE("GPL");
MODULE_DESCRIPTION("Read-only x87 control-state probe, arming parameter arm=1");
