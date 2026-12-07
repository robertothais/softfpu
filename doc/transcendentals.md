# x87 transcendental functions

The kernels reproduce the values and rounding decisions observed on Intel
hardware. Each instruction has its own evaluation order. Even FSIN and FSINCOS
can return different low bits for the sine of the same operand.

## Intermediate precision

A `Dyadic` represents an integer times a power of two. Its normalized
significand fits in 128 bits. An operation returns a `Jammed` value with leading
bits and a sticky bit. The sticky bit records whether any nonzero bits follow.
Three operations determine how much precision reaches the next step.

- **Multiplication.** Four 64-bit limb products suffice for a 256-bit product.
  The kernel keeps the leading 128 bits and tests the discarded half for zero
  after normalization.
- **Division.** The divisor has at most 68 significant bits. Each remainder is
  smaller than the divisor, so shifting it left by 60 fits in 128 bits. Two
  integer divisions give 120 or 121 significant quotient bits. The last
  remainder supplies sticky. Even the shorter quotient determines a rounding
  decision at 119 bits.
- **Addition and subtraction.** The larger operand is exact and fits in 127
  significant bits. Its leading bit occupies bit 126 of the addition window,
  leaving bit 127 for a carry. Operands with equal or adjacent exponents can
  cancel deeply, so both must fit the window exactly. At greater distances the
  smaller operand can lose a fraction `f` of a window unit. Subtracting that
  operand requires subtracting one more unit and retaining the residual `1 − f`
  in sticky.

Most steps consume these bits immediately. The direct logarithm also adds a
product to `z` before truncating the sum. The product's leading bit lies at
least nine places below that of `z`. Its discarded bits affect only sticky when
the operands align. The sum still determines the 67-bit truncation.

## Polynomial evaluation

A Horner step truncates the product to 67 significant bits, adds the next
coefficient, then rounds the sum to 64 bits, to nearest with ties to even. The
highest coefficient starts the chain at its stored precision.

Some kernels split a polynomial into its even and odd coefficients. Each half
uses Horner's rule with an approximation to `q²`. The split evaluator multiplies
the even half by `q` and the odd half by the supplied `q²`, truncates both
products to 67 bits and returns their sum. The caller chooses the precision of
that last sum. The way it forms `q²` also matters.

## Angle reduction

FSIN, FCOS, FSINCOS and FPTAN reduce the magnitude of a finite operand below
`2^63`. For a nonzero magnitude below `2^-68` the kernels use the input for sine
and tangent and one for cosine. Otherwise they compute the nearest integer `N`
to `|x| / h` and the signed remainder `r = |x| − N × h`. Here `h` is the stored
approximation to π/2, the integer `0x6_487ed511_0b4611a6` in units of `2^-66`.

Below 1/2 the remainder is the input magnitude. At or above 1/2 the input in
these units is a 64-bit significand times a power of two of at least four. The
integer for `h` is twice an odd 66-bit integer. That odd integer cannot divide
the significand, so the remainder cannot be zero. At a halfway point the input
would be an odd multiple of the same odd integer, but the input is even. Integer
division in shifts of at most 60 therefore chooses the quadrant unambiguously.
Only `N mod 4` survives. For nonzero `N`, `|r| < 1` and the remainder has at
most 66 significant bits.

## Sine, cosine and tangent

For `|r| < 1/4`, FSIN and FCOS evaluate the component selected by the quadrant.
They split its series into two halves. FSINCOS evaluates both components in
separate, unsplit Horner chains. FPTAN uses that pair, truncates each component
to 67 bits and divides.

For larger remainders the kernels use a table of sines and cosines at interval
midpoints. The intervals have width 1/16 below 1/2 and 1/8 above it. The signed
offset `d` from the midpoint fits in 62 significant bits. Two short series
approximate `sin(d)` and `cos(d) − 1`. The angle-addition formulas combine those
corrections before adding the table value. For example, the sine adds `sin(c)`
last to the correction `sin(c) × (cos(d) − 1) + cos(c) × sin(d)`. The quadrant
selects the component and its sign.

## Exponential minus one

F2XM1 uses the product `x × ln(2)` directly for nonzero `|x| < 2^-68`. Up to
`|x| < 1/4`, the direct polynomial takes two values from that same product, one
truncated to 67 bits and one rounded to 64. Their product, truncated to 67 bits,
supplies the squared argument. Separate even and odd terms give the correction
to the linear and quadratic terms.

For `1/4 ≤ |x| < 1`, the kernel chooses a midpoint `c` with the sign of `x`.
Intervals have width 1/64 below 1/2 and 1/32 from 1/2 onward. In either range
the half-width spans `2^58` input spacings. The exact offset `d = x − c`
therefore fits in 58 significant bits. At the interval edge its magnitude is a
power of two. A table supplies `B ≈ 2^c − 1` and a short polynomial supplies `e
≈ 2^d − 1`. The identity `2^x − 1 = (2^c − 1) + 2^c × (2^d − 1)` gives the order
of evaluation. The kernel rounds `1 + B` to 64 bits, multiplies by `e`,
truncates to 67 bits and adds `B` last.

## Logarithms

FYL2X uses the direct series for `7/8 < x < 9/8`. Its numerator `x − 1` fits in
61 significant bits and its denominator `x + 1` in 65. FYL2XP1 uses the same
series for `|x| < 1/8` with numerator `x`. Its denominator is `x + 2` truncated
to 67 significant bits. This form preserves a small input that could disappear
in `1 + x`. Both kernels form `z` by multiplying the numerator by `2/ln(2)` and
dividing by the denominator. Each step truncates to 67 bits. The split series
supplies a factor `s` for the final 67-bit truncation of `z + s × z`.

On the table path the input is `a = x` for FYL2X or `1 + x` truncated to 67 bits
for FYL2XP1. Write `a = 2^E × m` with `1 ≤ m < 2`. The midpoint `c` of each 1/32
interval is an odd multiple of 1/64. On the `2^-66` grid, `m − c` is at most
`2^60` steps in magnitude. At that limit its magnitude is exactly `1/64`, so the
difference fits in 60 significant bits throughout. A short series uses `2(m −
c)/(m + c)` to correct the table logarithm. Each table entry has a 40-bit
leading part and a trailing part. Adding `E` to the leading part takes at most
60 significant bits. The kernel combines the trailing part with the series
first, then adds the two parts and truncates to 67 bits. Both instructions
multiply that logarithm by `y` before rounding.

## Arctangent

FPATAN divides the smaller operand magnitude `n` by the larger `d`. It selects
the smallest `k` from 1 to 32 for which `64n ≤ (2k + 1)d`. A tie selects the
lower point. For `k = 1` the ratio is at most 3/64. The kernel truncates the
quotient to 67 bits and adds a six-coefficient correction unless the quotient is
below `2^-40`.

For `k ≥ 2` the table gives `atan(b)` at `b = k/32`. The angle-difference
identity gives the reduced argument `(n − bd)/(d + bn)`. For `k < 32`, the
product of `k` and the 64-bit significand of `d` fits in 69 bits. Dividing by 32
changes only the scale. For `k = 32`, `bd` equals `d`. The exact difference `n −
bd` fits in 63 significant bits because `n/d` exceeds 3/64 and lies within 1/64
of the table point. A four-coefficient series corrects the table angle. The last
odd-coefficient sum rounds to 64 bits on this path and truncates to 67 bits on
the six-coefficient path.

For `x > 0` and `|y| ≤ |x|`, the kernel returns the angle magnitude directly.
Otherwise it truncates the magnitude to 67 bits. Let `a` be that truncated
angle. For `|y| ≤ |x|` and `x < 0`, the magnitude is `π − a`. For `|y| > |x|`,
it is `π/2 − a` if `x > 0` and `π/2 + a` if `x < 0`. The constants π and π/2
derive from `0xc_90fdaa22_168c234c × 2^-66`. The sign of `y` supplies the final
sign.

## Delivery and evidence

The finalizer rounds unfinished results at full extended precision in the
caller's rounding mode and raises inexact even for an exact result. Cosine of
zero returns one directly. Cosine of a tiny nonzero angle goes through the
finalizer and returns one with inexact. Masked finalization also raises
underflow when the delivered exponent field is zero, including an exactly
representable denormal such as the kernel result for sine of the smallest
positive denormal.

The schedules were reconstructed in C from published sources and measurements.
One source is a reading of the Pentium's constant ROM from die photographs, and
the reconstruction corrected eight of its rows. The C reconstruction was
compared with one Intel processor over 13.9 billion instruction executions. The
Rust port was compared with the reference on worked examples, intermediate
steps, recordings and seeded instruction cases. A second Intel processor, of a
different core design, also reproduced the 89,436 recordings. The
[x87 survey](https://x87survey.org/results) compares the crate itself with
hardware, and every reported Intel processor, from the original Pentium onward,
matches softfpu. Some inner rounding choices in the direct sine, cosine and
logarithm series and three FPATAN steps have no known input that distinguishes
them from alternatives. Hardware agreement covers the tested operands.

`tests/transcendental.rs` replays the 45,610 recordings that have every
exception masked and valid operands. The other recordings exercise unmasked
exceptions, stack faults and noncanonical operands, which the caller handles.
