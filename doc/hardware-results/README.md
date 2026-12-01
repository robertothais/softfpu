# Hardware results

Raw output of `x87-diff check 4000` (see `tools/x87-diff`) on six x86-64 hosts, run
on 2026-11-30 with the same operand seed, so equal `digest` values on two files
mean equal hardware results on the same operands. The host's CPU is the file name.

| File | CPU | Result |
|---|---|---|
| `intel-xeon-2.20ghz.txt` | Intel Xeon, 2.20 GHz (cloud VM) | harness exit 0; every configuration matches the library |
| `amd-k8-turion-tl66.txt` | AMD Turion 64 X2 TL-66 (K8) | exit 0; transcendental differences from the library; FSCALE split 80/80 |
| `amd-zen1-epyc-7551-a.txt`, `-b.txt` | AMD EPYC 7551 (Zen 1), two VMs | same as K8 |
| `amd-zen3-ryzen-5600x3d.txt` | AMD Ryzen 5 5600X3D (Zen 3) | same as K8 |
| `amd-zen4-ryzen-7945hx.txt` | AMD Ryzen 9 7945HX (Zen 4), a WSL2 guest | same as K8 |
| `kernel-amd-zen3-ryzen-5600x3d.txt` | AMD Ryzen 5 5600X3D (Zen 3), native | output of `x87-diff kernel`: all six SIGFPE codes, context-switch and signal-handler preservation ok |

Bare metal: K8 and Zen 3. The Xeon, both Zen 1 files and the Zen 4 file come from virtual machines, where the hypervisor can change control-register and
exception behavior. The Intel kernel run was observed but its output was not retained. In five of the files the `dump` section ends at the line
`constants by rounding control`; the constant rows were not captured.

All five AMD files carry identical digests on every configuration. The Intel file
differs from them on the eight transcendentals (masked and unmasked) and on FSCALE
with UE unmasked, which is the split recorded in `tools/x87-diff/README.md`.
The runs are single samples of 4,000 operand pairs per configuration; they do not
establish behavior outside the sampled operands. Digests cover the sampled
transcendental, arithmetic and memory rows; FXAM, FABS, FCHS, FCOM, FUCOM, FTST, FRNDINT, BCD and the constants print no digest; FCOMI and FUCOMI do.

The raw files come from harness revisions before the 2^63 + 0.5 operand fix in the arithmetic edge cases, so the `arch` digests of the arithmetic rows can differ from a rerun at the current revision; the comparison between the files stays valid because all six ran one revision.
