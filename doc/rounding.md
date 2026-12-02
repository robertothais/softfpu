# Rounding

Rounding selects a value on the destination grid. The calculation uses the sign,
the normalized exponent and three parts of the fraction. A carry can move the
result into the next binade, the interval between successive powers of two.

## Retained and discarded bits

Suppose the destination retains `k` significand bits. Let `K` be those bits, `R`
the first discarded bit, and `S` the OR of all later bits. For `k ≤ p`, `K` and
`R` lie within the first `p + 1` bits. Rounding to odd at `p + 2` leaves them
intact. Its last bit records the OR of every bit from position `p + 2` onward.
Together with the intervening bits it therefore determines `S`. The intermediate
and the exact result give identical rounding decisions.
[Intermediate invariant](design.md#precision-of-an-intermediate)

The discarded part is nonzero exactly when `R || S`. Round-to-nearest increments
the retained magnitude if `R && (S || K is odd)`. At a tie this selects the even
result. Directed rounding increments an inexact magnitude only when the selected
direction is away from zero for its sign.

At full 64-bit precision the entire tail is discarded. Adding `2^63 − 1 + (K
mod 2)` to it carries exactly when nearest rounding increments. At lower
precision, adding half a unit then clearing the low bits gives the nearest
result off a tie. On a tie, clearing the low retained bit after the addition
selects the even neighbor. A carry out of bit 63 represents the significand
`2^64` and increments the exponent.

## Normal numbers and overflow

For binary32 and binary64, let `m` be the rounded significand in units of its
last place, including its implicit leading bit. The unsigned encoding is `(e −
emin) × 2^(p − 1) + m`. The leading bit adds one to the biased field. If `m =
2^p` the carry advances the field again and leaves a zero fraction.

For `emin ≤ e < emax` even a carry stays in range. In the nearest-mode fast
path, the low discarded bits can absorb the tail's sticky bit because the round
bit is above bit zero. Adding `half − 1 + (K mod 2)` to the discarded bits
produces exactly the increment above. The encoding addition propagates its carry
directly into the exponent.

At the upper edge the finalizer rounds at precision `p` before checking the
exponent. An overflow gives infinity in nearest mode or when the direction is
away from zero. Otherwise it gives the largest finite magnitude at the selected
precision. Both responses raise overflow and inexact. Only the infinity response
increases the magnitude.

An x87 value stores the integer bit explicitly. Precision control discards 40,
11 or 0 low bits of the 64-bit significand and keeps the same exponent range.
After a carry the finalizer restores bit 63 and increments the exponent.
Overflow at reduced precision uses the largest significand with the discarded
positions clear.

## Denormal results and tininess

The denormal spacing is `2^(emin − p + 1)`. If `e < emin`, the finalizer
discards `64 − p + emin − e` positions of the normalized significand, plus the
tail. Rounding at that position gives the delivered value in one step. Rounding
to `p` bits first could turn a value on one side of a midpoint into an exact
tie.

When exactly 64 positions are discarded, the leading bit is the round bit. When
more than 64 are discarded, the round bit is zero and the sticky bit is one. In
either case the result is zero or one unit of denormal spacing. At the other end
of the grid, `2^(p − 1)` units encode the smallest normal.

Before-rounding tininess tests `e < emin`. After-rounding tininess tests the
magnitude rounded at precision `p` with an unbounded exponent. From below the
boundary, only `e = emin − 1` and a carry can reach the normal range in that
test. Rounding on the denormal grid can also deliver the smallest normal while
the unbounded-exponent result remains tiny. Masked underflow requires both
tininess and inexactness.

## Unmasked range responses

The caller can round the original intermediate at the chosen precision with an
unbounded exponent. This preserves the significant bits that masked overflow or
gradual underflow could discard. An x87 register response shifts the resulting
exponent down by 24,576 on overflow or up by 24,576 on underflow. Multiplication
by a power of two preserves the rounded significand. If the adjusted exponent
still overflows or underflows, the response substitutes signed infinity or
signed zero and raises inexact.

SSE uses the unbounded-exponent result to determine overflow, underflow and
inexact. An exact tiny result can therefore report unmasked underflow. The
function returns the flags to the instruction caller.
