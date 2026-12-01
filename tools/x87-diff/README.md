# x87-diff

`x87-diff` runs softfpu's x87 kernels and the host FPU on the same operands
and compares the result registers, the exception flags in the status word, and
the condition codes C0 through C3. It lives outside the library because the
library forbids `unsafe` and the harness needs inline assembly. It runs on
x86-64; on any other architecture it compiles and exits with status 2.

```sh
cd tools/x87-diff
cargo run --release -- check [cases]   # default 20000 operand pairs per instruction
cargo run --release -- dump            # FXAM and constant-load readings
```

Each case runs under all four rounding controls. FSCALE, FPREM, FPREM1 and
the transcendentals also run with the overflow and underflow exceptions
unmasked. The harness reads the state with FNSAVE, a no-wait instruction, so
a pending unmasked exception cannot fault before the read. The comparisons of
FSCALE, FXTRACT, FPREM, FPREM1 and the transcendentals leave out DE, which the
instruction caller reports; the arithmetic and FLD checks compare it.

## Coverage

| Class | Instructions | Comparison |
|---|---|---|
| architectural | FSCALE, FXTRACT, FPREM, FPREM1, FBLD, FBSTP, FXAM, FABS, FCHS, FCOM, FUCOM, FTST, FRNDINT, FLD1, FLDL2T, FLDL2E, FLDPI, FLDLG2, FLDLN2, FLDZ | exact; a mismatch fails the run |
| vendor | FSIN, FCOS, FSINCOS, FPTAN, F2XM1, FYL2X, FYL2XP1, FPATAN | exact; a mismatch fails the run only on `GenuineIntel` |

The transcendental kernels reproduce Intel's microcode. Other vendors
return different last-bit results and set C1 differently, so the harness
reports their mismatches without failing the run. A run on an Intel
processor settles the class: `tests/data/x87-transcendentals.bin` holds the
recorded Intel results.

Operands include zeros, infinities, quiet and signalling NaNs with payloads,
denormals, the exponent extremes, and values near the exponent of the other
operand so that FPREM and FPREM1 reach both complete and partial reductions.
FXAM, FABS and FCHS also see unnormals in `check`; `dump` prints the readings
for pseudo-denormals, pseudo-infinities and pseudo-NaNs without comparing them.
The comparisons and FRNDINT use canonical operands.

## Calibration

A deliberate fault in a kernel or in the harness's own model must fail the run.
Twelve faults were injected one at a time and each run exited 1; the table lists
eight of them, and the other four are not recorded in the repository.

| Fault | Fails |
|---|---|
| last bit of the π constant | `fldpi` |
| a quotient bit of FPREM | condition-code comparison |
| a rounding bit added to the FSCALE count | value comparison |
| the DE rule drops the IE and ZE precedence | arithmetic flags |
| the DE rule tests the wrong denormal exponent | arithmetic flags |
| FST tininess judged before rounding | FST flags |
| FCOMI maps "less" to all-zero flags | FCOMI flags |
| FLD denormal flag ignores the fraction | FLD flags |

The harness leaves some outcomes unchecked: the x87 stack-top field of the
status word, and the exact AMD result of FSCALE by a zero count with UE
unmasked (it counts as `split=zero`). `FISTTP` is skipped when the CPU lacks
SSE3, and each skip prints a line.

## Vendor splits

| Instruction | Case | Intel | AMD |
|---|---|---|---|
| FSIN, FCOS, FSINCOS, FPTAN, F2XM1, FYL2X, FYL2XP1, FPATAN | finite operands | matches the library: 0 mismatches in every configuration of the retained 16,000-case run on a cloud-VM Xeon (4,000 operand pairs under each of four rounding controls, masked and unmasked, including the non-finite operands the generator draws); a 20,000-pair run (80,000 cases per configuration) also showed 0, with its log not retained | on a K8, the retained run shows result bits that differ in 1.4 percent (FPATAN) to 20.7 percent (FSINCOS) of the 16,000 cases, condition codes that differ in 1.2 to 23.0 percent, and status flags that differ in at most 0.23 percent; no ulp distance was computed |
| FSCALE with UE unmasked | denormal ST(0), count exactly zero | returns ST(0) unchanged, DE only | raises UE and adjusts the exponent |

AMD results are identical from K8 through Zen 4 on every configuration of a
16,000-case run, so the split falls between vendors and not between AMD
generations. The library follows Intel. `split=zero/all` on an AMD host counts
the FSCALE cases and does not fail the run.

## Comparing hosts

Each configuration line of the value, arithmetic and memory blocks ends with a
`digest`: a hash of the hardware results on the operands that configuration ran
(ST(0), ST(1), the exception flags and the condition codes; the memory blocks add
the bytes stored). FBSTP, FBLD, FXAM, FABS, FCHS, FCOM, FUCOM, FTST, FRNDINT and
the constant loads print a verdict and no digest; FCOMI and FUCOMI print one. The operands come from a fixed seed, so two hosts that run
the same `cases` count and print the same digest returned the same bits. Run
the same count everywhere to compare.

Three cautions apply to the host that runs the harness:

- Intel SDE answers CPUID as the emulated Intel part, but it passes x87 through
  to the host silicon. Under `sde64 -skl` on an AMD machine the harness reports
  `GenuineIntel` and returns the AMD results, so the vendor gate cannot be
  tested that way. Run on real Intel hardware.
- A static build links the build host's libc. A distribution that compiles its
  libc for x86-64-v3 produces a binary that fails with an illegal instruction in
  `_dl_aux_init` on a K8 or any pre-AVX core. Build against a baseline libc or
  link dynamically on the target's own distribution.
- A non-x86-64 build compiles and exits with status 2 and a message, so the
  workspace builds wherever softfpu does.

## Timing

`bench` times each native instruction in an unrolled `asm!` loop, subtracts a
load-and-pop baseline, and times the matching kernel. `sweep` repeats FSIN,
FCOS and FPTAN across arguments.

The loops reload their operands, so successive iterations overlap and the
native column measures throughput. An instruction cheaper than the baseline
reads as zero, so discard a native figure below 1 ns.

On one AMD Zen 3 core the cost of FSIN, FCOS and FPTAN depends on the
quadrant of the argument after reduction by pi/2. In an even quadrant FSIN
takes about 31 ns and FCOS about 9.5 ns, and in an odd quadrant the two swap.
FPTAN takes about 8 ns in an even quadrant and about 23 ns in an odd one. The
sweep flips between 0.78 and 0.79, 2.35 and 2.36, and 3.9 and 4.0, which
straddle pi/4, 3pi/4 and 5pi/4. The sine kernel costs about three times the
cosine kernel on this core, and the odd-quadrant tangent adds a reciprocal.

## Kernel-mediated behavior

`x87-diff kernel` checks what the operating system adds to the x87, from user
mode and without privilege. Each unmasked exception runs in a forked child that
reports the `si_code` of its SIGFPE; Linux must map IE, ZE, OE, UE and PE to
`FPE_FLTINV`, `FPE_FLTDIV`, `FPE_FLTOVF`, `FPE_FLTUND` and `FPE_FLTRES`, and the
code for a denormal operand (DE) is printed as observed (Linux reports
`FPE_FLTUND`). The command also checks that the eight registers, the control, status
and tag words survive 300 yields and sleeps while a rival x87 thread shares the
CPU, and survive a signal handler that wipes the FPU. A wrong code or a changed
register fails the run. It does not test control-register behavior (CR0.EM, TS
and NE, the #NM trap) or XSAVE layouts, which need kernel-mode code and an
arming gate.

## Core cycles

`x87-diff cycles <instruction>` runs one native loop alone, so `perf stat -x, -e
cycles:u` around it counts core cycles, which do not depend on the clock. Each
loop pass repeats four times a load of the operands, the instruction and a pop
of the results. Subtracting the matching load-and-pop baseline (4.0 cycles per
repetition for one operand, 8.1 for two) leaves the instruction. The baseline equals
the 4-cycle reciprocal throughput that Agner Fog's tables list for FLD m80 on
Zen 3, which checks the method.

On a Zen 3 core, with operands 0.7 and 1.3 except F2XM1 (0.3), FYL2X (3.7 and
1.1), FYL2XP1 (0.2 and 1.1), FSCALE (count 3.0) and FPREM and FPREM1 (7.3 and
1.1), best of three runs:

| Instruction | Cycles | Agner Fog, Zen 3 |
|---|---|---|
| FXTRACT | 5.0 | reciprocal throughput 5 |
| FSCALE | 3.0 | reciprocal throughput 4 |
| FSQRT | 7.0 | reciprocal throughput 10 |
| FPREM, FPREM1 (one step) | 8.7, 11.9 | reciprocal throughput 14 to 50 |
| FCOS, FSIN at 0.7 (an even quadrant) | 40.8, 136.5 | latency 50 to 140, 40 to 200 |
| FSINCOS | 92.0 | latency 80 to 150 |
| FPTAN | 33.6 | latency 60 to 120 |
| F2XM1, FYL2X | 22.3, 43.1 | latency 50 to 60, 40 to 60 |
| FYL2XP1, FPATAN | 133.3, 170.2 | latency 40 to 180, 50 to 180 |

The loops overlap iterations, so the counts are throughput, which is why
several fall below Fog's latency ranges. The load that precedes each
instruction also overlaps its execution, so the subtracted counts are lower
bounds for pipelined instructions: FSCALE reads 3.0 against Fog's reciprocal
throughput of 4, and FSQRT 7.0 against 10 (the raw counts are 11.1 each).
Repeated runs of the microcoded transcendentals vary by up to 2 cycles. FADD, FMUL, FDIV, FRNDINT, FXAM and
FCOM cost less than the load and pop around them and read as zero in that
method, so `x87-diff chain <instruction>` measures them another way.

### Dependent chains

`chain` runs sixteen copies of one instruction per loop pass with no load or
pop between them, two million passes, under `perf stat -x, -e cycles:u`.
FADD, FMUL and FDIV feed ST(0) back into the next copy (second operands
1e-9, 1.0 and 1.0, which keep ST(0) in the normal range) and FRNDINT rounds
the integer 2.0, so each count is latency. FXAM and FCOM write no register
the next copy reads, so their counts are throughput. `chain nop` runs the
same loop with one pass, which counts process start and setup (0.30 million
cycles, median of three); the table subtracts that and divides by 32 million
instructions. The loop's own decrement and branch overlap the floating-point
work and are not subtracted. Median of three runs on a Zen 3 core:

| Instruction | Cycles | Agner Fog, Zen 3 |
|---|---|---|
| FADD | 6.55 | latency 6 to 7 |
| FMUL | 6.55 | latency 6 to 7 |
| FDIV | 15.51 | latency 15 |
| FRNDINT | 4.48 | latency 4 |
| FXAM (throughput) | 0.50 | reciprocal throughput 0.5 |
| FCOM (throughput) | 1.00 | reciprocal throughput 1 |

FXAM and FCOM equal Fog's reciprocal throughputs (0.5 and 1), and FADD and
FMUL fall inside his 6 to 7 latency range. FDIV and FRNDINT run about 0.5
cycles above his 15 and 4. The operands are fixed: a denormal FDIV operand
raised the count by about 4 cycles in an adversarial check, and lowering the
precision control shortens FDIV (13.5 cycles at 53 bits, 10.5 at 24 bits), so
the table holds for normal operands at 64-bit precision.
