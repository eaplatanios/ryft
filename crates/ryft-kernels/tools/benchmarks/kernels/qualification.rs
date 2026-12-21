//! Compare device results against host references for matrix products, paged attention and routed projections.

use ryft::kernels::{KernelCallContext, KernelSchedule};
use ryft::{Array, ArrayType, ParameterProjection, Typed, bf16};

use super::execution::{Backend, DeviceRunner, run};
use super::profile;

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

/// Relative error limit used for both `BF16` result checks and qualification of warmed variants.
pub(super) const BF16_ATTENTION_RELATIVE_TOLERANCE: f32 = 1.0 / 128.0;

/// Check each `BF16` result. Inactive rows require exact zeros and every non-zero result uses a relative bound.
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

#[test]
#[ignore = "requires the CUDA 13 PJRT plugin and a single GPU"]
fn test_routed_profile_on_cuda() {
    let mut checked = false;
    for backend in [Backend::Triton, Backend::CuTile] {
        run(backend, |runner| {
            check_routed_profile(runner);
            checked = true;
        });
    }
    assert!(checked, "enable the Triton or cuTile adapter for this check");
}

/// Compile each projection once and check both choices at every step, including canceled and padded lanes.
fn check_routed_profile(runner: &DeviceRunner) {
    let mut programs = None;
    profile::trace(|direct, inputs, expected| {
        let programs = programs.get_or_insert_with(|| {
            let binding = runner.binding_for(&[direct], KernelSchedule::default()).unwrap();
            let types = direct.operation().input_types();
            let selected = runner
                .compile_inputs("direct", types.clone(), binding.clone(), |inputs| {
                    inputs[0].context().call_kernel(direct, &inputs)
                })
                .unwrap();
            let ordinary = runner
                .compile_inputs("ordinary", types, binding, |inputs| {
                    let inputs = inputs.project_parameters::<ArrayType>()?;
                    Ok(profile::ordinary(&inputs)?.into_iter().map(|value| value.into_value()).collect())
                })
                .unwrap();
            [selected, ordinary]
        });

        for program in programs {
            let uploaded = program.upload_inputs(inputs);
            let (outputs, _) = program.invoke(&uploaded);
            assert_eq!(outputs.len(), expected.len());
            for (actual, reference) in outputs.iter().zip(expected) {
                assert_eq!(actual.copy_to_host_bytes().unwrap(), reference.storage_bytes());
            }
            for (actual, original) in uploaded.iter().zip(inputs) {
                assert_eq!(actual.copy_to_host_bytes().unwrap(), original.storage_bytes());
            }
        }
    });
}
