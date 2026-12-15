//! Shared host inputs and reference outputs for the resident matrix and paged attention workloads.

use ryft::{Array, Typed, bf16};

/// An ordered set of arguments and the complete results expected from the device.
pub(super) struct Sample {
    inputs: Vec<Array>,
    expected: Vec<Array>,
}

impl Sample {
    /// Keeps the original arguments alongside the reference results for checks after execution.
    pub(super) fn new(inputs: Vec<Array>, expected: Vec<Array>) -> Self {
        Self { inputs, expected }
    }

    /// Arrays supplied to the workload in parameter order.
    pub(super) fn inputs(&self) -> &[Array] {
        &self.inputs
    }

    /// Reference arrays in result order, including both updated pools for paged attention.
    pub(super) fn expected(&self) -> &[Array] {
        &self.expected
    }
}

/// Relative error limit used for both BF16 result checks and qualification of warmed variants.
pub(super) const BF16_ATTENTION_RELATIVE_TOLERANCE: f32 = 1.0 / 128.0;

/// Check each BF16 result. Inactive rows require exact zeros and every nonzero result uses a relative bound.
pub(super) fn compare_attention(name: &str, actual: &[u8], expected: &Array) {
    let actual = Array::from_logical_bytes(expected.r#type().into_owned(), actual).unwrap();
    let actual = actual.elements::<bf16>().unwrap();
    let expected = expected.elements::<bf16>().unwrap();
    for (index, (value, reference)) in actual.into_iter().zip(expected).enumerate() {
        let (value, reference) = (f32::from(value), f32::from(reference));
        let allowed = BF16_ATTENTION_RELATIVE_TOLERANCE * reference.abs();
        assert!((value - reference).abs() <= allowed, "{name} at {index} expected {reference}, got {value}");
    }
}
