use std::num::NonZeroUsize;

use pretty_assertions::assert_eq;

use ryft_core::{ArrayElement, ArrayType, DataType, Typed, bf16, f16};
use ryft_kernels::KernelSchedule;

use crate::kernels::cutile::{Assembly, Error, Options, PtxTensorMap, Target};

use super::matrix::{local_matrix_pipeline, local_product, matrix_pipeline, product};
use super::{compare, data, device_target};

/// Always verify ordinary cuTile. Only the `sm_100a` path can use the tensor-memory implementation.
fn check_local_product<Input: ArrayElement, const RESULTS: usize, const RELU: usize>(target: Target) {
    let input = Input::data_type();
    println!("local product {input} with {RESULTS} result slots and ReLU {}", RELU == 1);
    let left = data(&[256, 384], 7).converted_to(input).unwrap();
    let right = data(&[384, 256], 13).converted_to(input).unwrap();
    let definition = local_product::definition::<Input, 2, 2, RESULTS, RELU>(&left.r#type(), &right.r#type()).unwrap();
    let mut candidates = Vec::new();

    if target.compute_capability() == (10, 0) {
        let kernel = definition.verify().unwrap();
        let schedule = KernelSchedule::new();
        let binding = local_matrix_pipeline::<Input, 2, 2, RESULTS>(&kernel, &schedule).unwrap();
        candidates.push((binding, schedule));

        // A single worker has to reset the accumulator and carry both ring phases through all four tiles.
        if RELU == 1 {
            let persistent = schedule.with_persistent_workers(NonZeroUsize::MIN);
            let worker = local_matrix_pipeline::<Input, 2, 2, RESULTS>(&kernel, &persistent).unwrap();
            candidates.push((worker, persistent));
        }
    }

    compare(target, definition, vec![left, right], candidates);
}

#[test]
fn test_local_matrix_pipeline() {
    let left = ArrayType::new_static(DataType::BF16, [256, 384]);
    let right = ArrayType::new_static(DataType::BF16, [384, 384]);
    let schedule = KernelSchedule::new().with_persistent_workers(NonZeroUsize::new(2).unwrap());
    for (definition, rectifiers) in [
        (local_product::definition::<bf16, 2, 2, 3, 0>(&left, &right).unwrap(), 0),
        (local_product::definition::<bf16, 2, 2, 3, 1>(&left, &right).unwrap(), 128),
    ] {
        let kernel = definition.verify().unwrap();
        let binding = local_matrix_pipeline::<bf16, 2, 2, 3>(&kernel, &schedule).unwrap();
        let launch = binding.artifact().launch_dimensions();
        assert_eq!(launch.grid(), [2, 1, 1]);
        assert_eq!(launch.block(), [192, 1, 1]);
        assert_eq!(launch.dynamic_shared_memory_bytes(), 131_160);
        assert!(binding.tensor_maps().is_empty());
        let source = std::str::from_utf8(binding.artifact().image()).unwrap();
        assert_eq!(source.matches("cp.async.cg.shared.global").count(), 8);
        assert_eq!(source.matches("max.NaN.f32").count(), rectifiers);
        assert!(!source.contains("first_program"));

        let target = Target::new(10, 0).unwrap();
        let options = Options::new().with_ptx(binding);
        Assembly::new(&kernel, None, target, &options, &schedule).unwrap();
        for target in [Target::new(12, 0).unwrap(), Target::new(12, 1).unwrap()] {
            assert!(matches!(
                Assembly::new(&kernel, None, target, &options, &schedule),
                Err(Error::Invalid { message })
                    if message == "PTX binding differs from the kernel, target or shard policy",
            ));
            let tile = Assembly::new(&kernel, None, target, &Options::new(), &KernelSchedule::new()).unwrap();
            assert!(tile.ptx.is_none());
            assert_eq!(tile.target, target.architecture());
        }

        assert!(matches!(
            local_matrix_pipeline::<bf16, 2, 2, 2>(&kernel, &schedule),
            Err(Error::Invalid { message })
                if message == "the verified program differs from the requested matrix pipeline",
        ));
    }
}

#[test]
#[ignore = "requires a Blackwell GPU and the CUDA compiler tools"]
fn test_local_matrix_pipeline_execution() {
    let target = device_target();
    check_local_product::<bf16, 2, 0>(target);
    check_local_product::<f16, 2, 0>(target);
    check_local_product::<bf16, 3, 1>(target);
}

#[test]
fn test_matrix_pipeline() {
    let left = ArrayType::new_static(DataType::BF16, [256, 640]);
    let right = ArrayType::new_static(DataType::BF16, [640, 384]);
    let peer = product::definition::<bf16, 2, 2, 3, 3>(&left, &right).unwrap();
    let three = NonZeroUsize::new(3).unwrap();
    let schedule = KernelSchedule::new()
        .with_persistent_workers(NonZeroUsize::new(4).unwrap())
        .with_pipeline_stages(three)
        .with_buffering_depth(three)
        .with_producer_warps(NonZeroUsize::MIN);
    let binding = matrix_pipeline::<bf16, 2, 2, 3, 3>(&peer, &schedule).unwrap();

    let launch = binding.artifact().launch_dimensions();
    assert_eq!(launch.grid(), [4, 1, 1]);
    assert_eq!(launch.block(), [192, 1, 1]);
    assert_eq!(launch.dynamic_shared_memory_bytes(), 3 * 65_536 + 80);
    assert_eq!(binding.tensor_maps(), [PtxTensorMap::new(2, [128, 64]), PtxTensorMap::new(1, [128, 64])]);

    // The grid bound into the artifact must agree with the worker count at assembly time.
    let kernel = peer.definition().verify().unwrap();
    let target = Target::new(10, 0).unwrap();
    let options = Options::new().with_ptx(binding.clone());
    Assembly::new(&kernel, Some(&peer), target, &options, &schedule).unwrap();
    assert!(matches!(
        Assembly::new(&kernel, Some(&peer), target, &options, &KernelSchedule::new()),
        Err(Error::Invalid { message }) if message == "PTX grid differs from the verified launch grid",
    ));

    // Changing just the result depth separates the input and result completion barriers.
    let different = schedule.with_buffering_depth(NonZeroUsize::new(4).unwrap());
    let peer = product::definition::<bf16, 2, 2, 3, 4>(&left, &right).unwrap();
    let other = matrix_pipeline::<bf16, 2, 2, 3, 4>(&peer, &different).unwrap();
    assert_ne!(binding.digest(), other.digest());
    assert_eq!(other.artifact().launch_dimensions().dynamic_shared_memory_bytes(), 3 * 65_536 + 120);
}

#[test]
fn test_matrix_pipeline_contract() {
    let left = ArrayType::new_static(DataType::BF16, [256, 512]);
    let right = ArrayType::new_static(DataType::BF16, [512, 256]);
    let peer = product::definition::<bf16, 2, 2, 2, 2>(&left, &right).unwrap();
    let schedule = KernelSchedule::new();
    let binding = matrix_pipeline::<bf16, 2, 2, 2, 2>(&peer, &schedule).unwrap();
    assert_eq!(binding.artifact().launch_dimensions().grid(), [4, 1, 1]);

    assert!(matches!(
        matrix_pipeline::<bf16, 4, 2, 2, 2>(&peer, &schedule),
        Err(Error::Invalid { message })
            if message == "expected a gathered left matrix followed by a matrix product",
    ));
    assert!(matches!(
        matrix_pipeline::<bf16, 2, 3, 2, 2>(&peer, &schedule),
        Err(Error::Invalid { message })
            if message == "matrix pipelines require complete 128-element tiles and power-of-two row groups",
    ));

    // Each choice is valid by itself but differs from the staged program in one respect.
    for result in [
        matrix_pipeline::<bf16, 2, 1, 2, 2>(&peer, &schedule),
        matrix_pipeline::<bf16, 2, 2, 3, 2>(&peer, &schedule),
        matrix_pipeline::<bf16, 2, 2, 2, 3>(&peer, &schedule),
    ] {
        assert!(matches!(
            result,
            Err(Error::Invalid { message })
                if message == "the verified program differs from the requested matrix pipeline",
        ));
    }
}

#[test]
fn test_matrix_pipeline_schedule() {
    let left = ArrayType::new_static(DataType::BF16, [256, 512]);
    let right = ArrayType::new_static(DataType::BF16, [512, 256]);
    let peer = product::definition::<bf16, 2, 2, 2, 2>(&left, &right).unwrap();
    let two = NonZeroUsize::new(2).unwrap();
    let five = NonZeroUsize::new(5).unwrap();
    let schedule = KernelSchedule::new().with_persistent_workers(five);
    let binding = matrix_pipeline::<bf16, 2, 2, 2, 2>(&peer, &schedule).unwrap();
    assert_eq!(binding.artifact().launch_dimensions().grid(), [4, 1, 1]);

    for result in [
        matrix_pipeline::<bf16, 2, 2, 0, 2>(&peer, &schedule),
        matrix_pipeline::<bf16, 2, 2, 4, 2>(&peer, &schedule),
        matrix_pipeline::<bf16, 2, 2, 2, 0>(&peer, &schedule),
        matrix_pipeline::<bf16, 2, 2, 2, 5>(&peer, &schedule),
    ] {
        assert!(matches!(
            result,
            Err(Error::Invalid { message }) if message == "unsupported Blackwell matrix pipeline schedule",
        ));
    }

    // Even supported depths must match the requested pipeline.
    for invalid in [
        KernelSchedule::new().with_pipeline_stages(NonZeroUsize::MIN),
        KernelSchedule::new().with_producer_warps(two),
        KernelSchedule::new().with_buffering_depth(NonZeroUsize::MIN),
        KernelSchedule::new().with_maximum_scratch_bytes(5),
    ] {
        assert!(matches!(
            matrix_pipeline::<bf16, 2, 2, 2, 2>(&peer, &invalid),
            Err(Error::Invalid { message }) if message == "unsupported Blackwell matrix pipeline schedule",
        ));
    }
}
