# Contributing

softfpu accepts three kinds of contributions:

- **Correctness fixes.** These fix results or exception flags that differ from
  the documented behavior. Describe the failing case with the operands as bit
  patterns, the rounding and precision controls, the expected and actual
  results, and the source of the expected values. Add a test that fails without
  the fix.
- **Performance improvements.** Show why the change is faster: either the
  compiled code does less work, or the algorithm is cheaper. Less work means,
  for example, a removed call, memory round-trip, recomputed value or spill.
  Include measurements that confirm the explanation. A measurement without an
  explanation does not count. The change must not slow down any supported build.
  softfpu supports callers built with Cargo's default release profile and
  callers built with link-time optimization over one codegen unit, on x86-64,
  aarch64 and wasm32. Results must stay bit-identical.
- **Refactors.** These make the code easier to read. The API, results and
  performance must stay the same.

Every function or method that another crate can call carries `#[inline]` unless
it, or its `impl`, has type or const parameters. Any other inlining attribute is
a performance change. Prefer `#[inline]` to `#[inline(always)]` when both have
the effect.

Every change keeps the crate's constraints: safe Rust, `no_std` with only
`core`, no runtime dependencies, and no allocation or global state. A change to
an algorithm also updates the algorithm's derivation in `doc/`. `cargo test` and
the TestFloat run that [tests/README.md](tests/README.md) describes must pass.

softfpu does not accept new features, APIs, platforms or tooling as
contributions. Open an issue before opening a pull request, so that the
maintainer can decide whether the change fits before anyone writes it. Propose a
change of scope the same way.
