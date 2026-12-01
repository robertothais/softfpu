# Tests

`cargo test` runs the crate's unit tests, `math.rs`, `policy.rs` and
`transcendental.rs`. `testfloat.rs` needs an external program and runs on
request.

## TestFloat

`testfloat.rs` compares the `x86` layer with Berkeley TestFloat. It runs
`testfloat_gen` once for each function, rounding mode and precision, and
compares the crate's result and exception flags with the reference result on
each line.

```sh
cargo test --release --test testfloat -- --ignored
```

Add `--nocapture` to print the case count for each function. Set
`TESTFLOAT_LEVEL=2` for TestFloat's level 2, which generates many more cases and
runs for hours.

The test requires `testfloat_gen` on `PATH`. Build it from Berkeley's two
packages, unpacked side by side:

```sh
curl -LO https://www.jhauser.us/arithmetic/SoftFloat-3e.zip
curl -LO https://www.jhauser.us/arithmetic/TestFloat-3e.zip
unzip SoftFloat-3e.zip
unzip TestFloat-3e.zip
make -C SoftFloat-3e/build/Linux-x86_64-GCC
make -C TestFloat-3e/build/Linux-x86_64-GCC
```

`testfloat_gen` is then in `TestFloat-3e/build/Linux-x86_64-GCC`. That build
directory also works on macOS. It selects SoftFloat's `8086-SSE` specialization,
which follows x86's NaN rules. A generator built with another specialization
reports NaN results that differ from the crate's.

The SHA-256 hashes of the archives are:

```
21130ce885d35c1fe73fc1e1bf2244178167e05c6747cad5f450cc991714c746  SoftFloat-3e.zip
6d4bdf0096b48a653aa59fc203a9e5fe18b5a58d7a1b715107c7146776a0aad6  TestFloat-3e.zip
```

## Hardware differential

`tools/x87-diff` compares the x87 kernels with the host FPU on randomized and
structured operands, including unmasked overflow and underflow, partial
remainders and noncanonical encodings. See its README for the instruction
classes and the vendor caveat for the transcendentals.

## Recorded x87 transcendental results

`transcendental.rs` replays `data/x87-transcendentals.bin` through the kernels
in `x86::transcendental`. For each record it compares the result values, the
exception flags, C1 and C2. The header of `transcendental.rs` gives the record
layout.

The file holds 45,610 of 89,436 executions recorded on an Intel processor. The
other executions exercise behavior that the caller implements:

| Executions | Reason left out                                                   |
| ---------: | ----------------------------------------------------------------- |
|     23,855 | An exception was unmasked.                                        |
|     14,923 | An operand register was empty, or the stack had no room to push.  |
|      5,048 | An operand had a noncanonical encoding, which the caller rejects. |
