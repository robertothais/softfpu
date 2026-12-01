# 8087 and 80287 against the 387 and later

softfpu implements the behavior of 387-class and later x87 units, which
`tools/x87-diff` measures on current hardware. The Intel 80287 programmer's
reference (1987) documents an earlier unit that differs in ways a caller who
targets the 8087 or 80287 has to supply. This note lists those differences
against the kernels, with the evidence class of each: a manual statement, or a
hardware measurement on a current core.

| Area | 8087 and 80287 (manual) | 387 and later, as implemented | Where it lives |
|---|---|---|---|
| Instruction set | FPTAN, FPATAN, F2XM1, FYL2X and FYL2XP1 only; no FSIN, FCOS, FSINCOS, FPREM1 or FUCOM | all eight transcendentals, FPREM1 and the unordered compares | `x86::transcendental`, `x86::extended::remainder_nearest` |
| FPTAN argument | 0 <= x <= pi/4 | any finite |x| below 2^63; C2 set beyond | `transcendental::tan` returns `None` beyond the range |
| FPATAN operands | 0 <= y < x < infinity | all finite and infinite operands, every quadrant | `transcendental::atan2` |
| F2XM1 argument | 0 <= x <= 0.5 | -1 <= x <= 1 | `transcendental::exp2m1` |
| FYL2X argument | 0 < x < infinity | the same; a negative x is invalid on both | `transcendental::y_log2` |
| FYL2XP1 argument | 0 <= |x| < 1 - sqrt(2)/2 | the same bound, with both signs | `transcendental::y_log2p1` |
| FSCALE count | an integer in [-2^15, 2^15); outside it, undefined and no exception | any value; the count truncates toward zero | `extended::scale` |
| FPREM quotient bits | the three low bits go to C3, C1 and C0, and for a quotient below 4 or 2 the unused bits keep their value from before the instruction | C0, C3 and C1 receive quotient bits 2, 1 and 0 and nothing else | the caller maps `Reduction::Complete(q)` to the condition codes |
| Infinity | projective or affine closure, chosen by the control word | affine only | not modeled |
| Unnormal operands | accepted as valid operands, including FPREM's dividend | invalid operation (measured: FSCALE raises IE; the comparisons were not run on unnormals) | the caller rejects them |
| Constants | fixed 64-bit values | rounded by the control word's direction (measured on K8 through Zen 4 and an Intel Xeon) | `extended::constant` |

## What follows for a caller

- A program written for the 8087 stays inside the narrower domains, so the
  kernels return their 387-class results for it. Whether those results equal the
  8087's bit for bit is not measured: no 8087 or 80287 silicon was available.
- FPREM's condition codes need a small adapter for an 8087 model, because the
  library reports the quotient's low 64 bits and leaves the mapping to the
  caller. For the 387 mapping use C0 = q bit 2, C3 = q bit 1 and C1 = q bit 0.
- FSCALE's out-of-range counts are undefined on the 80287, so a model of it can
  return any value for them.
- The constants differ by rounding direction only in the last bit, and the
  80287 manual gives one value per constant.
