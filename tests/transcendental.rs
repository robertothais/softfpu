// Replays x87 transcendental results recorded on Intel hardware.
//
// `data/x87-transcendentals.bin` holds 45,610 recorded executions of the
// eight instructions. Every exception was masked. The registers that the
// instruction reads held valid operands, and the stack had room for the result
// that the instruction pushes. Each record is 49 bytes. Integers and 80-bit
// values are little-endian. The fields are:
//
//   0..4    identifier of the recorded execution
//   4       instruction: 0 FSIN, 1 FCOS, 2 FSINCOS, 3 FPTAN, 4 F2XM1,
//           5 FYL2X, 6 FYL2XP1, 7 FPATAN
//   5       rounding control
//   6       IE, ZE, OE, UE and PE in the status word before the instruction
//   7       the same flags after it
//   8       bit 0 is C1 after the instruction. Bit 1 is C2, recorded for the
//           four trigonometric instructions.
//   9..19   ST(0) before the instruction
//   19..29  ST(1) before it, for the three instructions with two operands
//   29..39  first result: the sine for FSINCOS, the tangent for FPTAN
//   39..49  second result: the cosine for FSINCOS
//
// The status flags are sticky, so the flags after an instruction are the
// union of the flags before it and the flags that it raised. The caller
// reports DE, and the records leave it out.

use softfpu::x86::transcendental;
use softfpu::x86::{Computed, Extended, Flags, Rounding};

const RECORDS: &[u8] = include_bytes!("data/x87-transcendentals.bin");
const SIZE: usize = 49;
const COUNT: usize = 45_610;

// The status-word bits of the flags that a record holds: IE in bit 0, ZE in
// bit 2, OE in bit 3, UE in bit 4 and PE in bit 5.
const STATUS_FLAGS: [(u8, Flags); 5] = [
    (0, Flags::INVALID),
    (2, Flags::DIVIDE_BY_ZERO),
    (3, Flags::OVERFLOW),
    (4, Flags::UNDERFLOW),
    (5, Flags::INEXACT),
];
const STATUS_MASK: u8 = 0b11_1101;

fn extended(bytes: &[u8]) -> Extended {
    Extended::from_bytes(bytes.try_into().expect("ten bytes"))
}

// Decodes the recorded control word's rounding-control field: 0 for nearest,
// 1 for down, 2 for up and 3 for toward zero.
fn rounding(field: u8) -> Rounding {
    match field & 3 {
        0 => Rounding::Nearest,
        1 => Rounding::Down,
        2 => Rounding::Up,
        _ => Rounding::TowardZero,
    }
}

// Decodes the flags in a recorded status word.
fn flags(status: u8) -> Flags {
    STATUS_FLAGS
        .into_iter()
        .filter(|(bit, _)| status >> bit & 1 != 0)
        .fold(Flags::NONE, |all, (_, flag)| all | flag)
}

#[test]
fn the_kernels_reproduce_the_recorded_hardware_results() {
    let (records, rest) = RECORDS.as_chunks::<SIZE>();
    assert!(rest.is_empty());
    assert_eq!(records.len(), COUNT);
    for record in records {
        let id = u32::from_le_bytes(record[0..4].try_into().expect("four bytes"));
        let (instruction, before, after) = (record[4], record[6], record[7]);
        let rounding = rounding(record[5]);
        let (c1, c2) = (record[8] & 1 != 0, record[8] & 2 != 0);
        let (st0, st1) = (extended(&record[9..19]), extended(&record[19..29]));
        let (first, second) = (extended(&record[29..39]), extended(&record[39..49]));

        let settle =
            |result: Computed<Extended>| result.settle(|u| transcendental::round(u, rounding));
        // FSINCOS reports the rounding direction of the cosine.
        let results = match instruction {
            0 => transcendental::sin(st0).map(|sine| (settle(sine), None)),
            1 => transcendental::cos(st0).map(|cosine| (settle(cosine), None)),
            2 => transcendental::sin_cos(st0)
                .map(|(sine, cosine)| (settle(sine), Some(settle(cosine)))),
            3 => transcendental::tan(st0).map(|tangent| (settle(tangent), None)),
            4 => Some((settle(transcendental::exp2m1(st0)), None)),
            5 => Some((settle(transcendental::y_log2(st0, st1)), None)),
            6 => Some((settle(transcendental::y_log2p1(st0, st1)), None)),
            7 => Some((settle(transcendental::atan2(st1, st0)), None)),
            other => panic!("record {id} names instruction {other}"),
        };
        // C2 reports an operand outside the trigonometric range.
        let Some((result, cosine)) = results else {
            assert!(c2, "record {id}: the kernel rejects the operand");
            continue;
        };
        assert!(!c2, "record {id}: the kernel accepts the operand");
        assert_eq!(result.value, first, "record {id}: first result");
        let mut raised = result.flags;
        let mut rounded_up = result.rounded_up;
        if let Some(cosine) = cosine {
            assert_eq!(cosine.value, second, "record {id}: second result");
            raised |= cosine.flags;
            rounded_up = cosine.rounded_up;
        }
        assert_eq!(flags(after), flags(before) | raised, "record {id}: flags");
        assert_eq!(
            after & !STATUS_MASK,
            before & !STATUS_MASK,
            "record {id}: other status bits"
        );
        assert_eq!(rounded_up, c1, "record {id}: C1");
    }
}
