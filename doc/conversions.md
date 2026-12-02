# Comparison and conversions

## Comparison

For binary32 and binary64 the positive encodings are in numeric order. A
negative encoding interpreted as a signed integer is `MIN + magnitude`. Wrapping
subtraction `MIN − encoding` maps it to `−magnitude`. Both zeros then have key
zero and signed comparison orders all non-NaN values, including infinities.

Canonical extended magnitudes order first by exponent field, then by
significand. A denormal and a normal with exponent field one have the same
scale, but every denormal significand is smaller. For two negative values the
magnitude order reverses. The zero check makes the two signed zeros equal. A NaN
bypasses numeric ordering.

## Conversion to a signed integer

A finite nonzero operand has magnitude `s × 2^(e − 63)`. For `e ≤ 63` its units
position is `63 − e` bits above the bottom of the significand. Rounding there
gives the integer magnitude directly. At `e = −1` the leading bit is the
half-unit bit. Below that exponent the entire magnitude is less than half a
unit. The directed modes still distinguish a nonzero fraction from zero.

For a destination of `w` bits, `e ≥ w` already guarantees overflow. For smaller
exponents the conversion rounds first, then compares the result with `2^(w − 1)
− 1` for positive inputs or `2^(w − 1)` for negative ones. Thus 32767.5 fits in
an i16 under round-toward-zero and overflows under round-to-nearest. The
negative endpoint fits exactly, including `i64::MIN`. NaNs and out-of-range
values return distinct errors. The x86 facade maps either error to the integer
indefinite and invalid alone.

## Conversion from a signed integer

Taking the unsigned magnitude also handles the most negative input. For nonzero
`m` of width `w`, shifting by its leading-zero count `z` normalizes it and gives
exponent `w − 1 − z`. Binary64 can represent every i32 exactly, and extended can
represent every i64. The other conversions, from i32 to binary32 and from i64 to
binary32 or binary64, receive the exact magnitude as an intermediate for
rounding at the destination precision. Integer zero converts directly to
positive zero.

## Conversion between formats

Widening preserves every finite value. Even the smallest source denormal is
normal in the wider format: the smallest binary32 and binary64 exponents are
−149 and −1074. Decoding a finite value and encoding its normalized significand
at the new bias therefore requires no rounding.

Narrowing a finite nonzero operand preserves the exact sign, unbiased exponent
and significand in an intermediate with a zero tail. The caller rounds once on
the destination grid and can choose the appropriate range response. Zeros and
infinities keep their sign. For a NaN, the source policy exports a payload and
the destination policy imports it and supplies the flags.

## Rounding to an integral value

The extended result has the input's format. At `e ≥ 63` every representable
finite input is already integral, including values too large for i64. Otherwise
the signed-integer calculation above supplies a magnitude no larger than `2^63`.
Normalizing it gives the exact extended encoding. A zero result retains the
operand's sign. This operation uses the rounding mode and ignores x87 precision
control.
