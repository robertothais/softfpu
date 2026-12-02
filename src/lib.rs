//! Software floating-point arithmetic on binary32, binary64 and x87 80-bit encodings.
//! The library uses integer arithmetic and requires no allocator or global state.
//!
//! [`math`] provides binary32 and binary64 arithmetic with round-to-nearest,
//! ties to even. Each operation returns its value and exception flags.
//!
//! ```
//! use softfpu::{Double, Flags, math};
//!
//! let one = Double::from_i32(1);
//! let ten = Double::from_i32(10);
//! let quotient = math::divide(one, ten);
//!
//! assert_eq!(quotient.value, Double(0.1_f64.to_bits()));
//! assert_eq!(quotient.flags, Flags::INEXACT);
//! ```
//!
//! The core exposes [`Single`], [`Double`] and [`Extended`]. Operations take a
//! [`nan::NanPolicy`] type parameter and report [`Flags`]. The [`x86`] facade
//! selects the x86 NaN policy and detects tininess after rounding.
//!
//! [`Computed::Finished`] carries a value and its flags. [`Computed::Unfinished`]
//! carries an intermediate that the caller rounds for the destination.
//! Even an exact result can need a range response: half the smallest normal
//! number is a denormal under masked rounding but triggers exponent adjustment
//! for an unmasked x87 register underflow. [`Computed::settle`] calls the
//! supplied rounding function only for an unfinished result.

#![cfg_attr(not(test), no_std)]
#![forbid(unsafe_code)]

pub mod math;
pub mod nan;
pub mod x86;

mod add;
mod cold;
mod compare;
mod convert;
mod divide;
mod format;
mod multiply;
mod result;
mod round;
mod sqrt;

#[cfg(test)]
mod test_util;
#[cfg(test)]
mod tests;

pub use compare::Relation;
pub use convert::InvalidConversion;
pub use format::{Category, Double, Extended, Single};
pub use result::{Computed, Flags, Rounded};
pub use round::{Precision, Rounding, Tininess, Unrounded};
