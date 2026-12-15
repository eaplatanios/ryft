//! Triton buffer precision checks with masked tails and executable reload in a fresh session.

use std::env;

use pretty_assertions::assert_eq;
use ryft_core::f16;
use ryft_kernels::{KernelCompilationError, KernelCompiler, KernelCompilerConfiguration, KernelSchedule};
use ryft_triton::kernels::{Artifact, Compiler, Error as TritonError, Options, Target};
use ryft_triton::xla::TritonCustomCallAdapter;
use ryft_xla::CompiledKernelError;

use crate::tests::{TestPlatform, test_for_each_platform};

use super::*;

/// A single contraction tile with partial rows, columns and depth.
#[kernel(grid(i = 1, j = 1))]
fn product(
    #[input(data_type = F16, rank = 2, block = [4, 32], index = [i, 0], boundary = masked)] left: &Array,
    #[input(data_type = F16, rank = 2, block = [32, 16], index = [0, j], boundary = masked)] right: &Array,
    #[output(
        data_type = F32,
        shape = [left.shape()[0], right.shape()[1]],
        block = [4, 16],
        index = [i, j],
        boundary = masked,
    )]
    output: &mut Array,
) {
    output.store(left.load_or(0.0).dot::<f32>(right.load_or(0.0)));
}

/// The first row selects the sum and the all-negative second row selects its maximum. Only the explicit fill
/// participates in the reduction. The additional physical padding must never win the maximum.
#[kernel(grid(i = 1))]
fn reductions(
    #[input(data_type = F16, rank = 2, block = [2, 3], index = [i, 0], boundary = masked)] input: &Array,
    #[output(data_type = F16, shape = [2])] output: &mut Array,
) {
    let values = ((input.load_or(-1.0) as f32) + 0.5) as f16;
    let maximum = values.reduce_max([1]);
    output.store(select(maximum > zeros::<f16>([2]), values.sum([1]), maximum));
}

/// The product includes 2049, exactly representable in F32 but rounded to 2048 in F16. Every term is an
/// integer, so the result is independent of the order of F32 additions.
fn cases() -> [KernelCase; 2] {
    let mut left = vec![f16::ZERO; 3 * 17];
    left[0] = f16::from_f32(2048.0);
    left[16] = f16::ONE;
    left[17 + 8] = f16::NEG_ONE;
    left[34 + 16] = f16::from_f32(3.0);
    let right = (0..17 * 13).map(|index| f16::from_f32((index % 13 + 1) as f32)).collect();
    let expected = [2049.0f32, -1.0, 3.0]
        .into_iter()
        .flat_map(|scale| (1..=13).map(move |column| scale * column as f32))
        .collect();
    let left = Array::matrix(3, 17, left).unwrap();
    let right = Array::matrix(17, 13, right).unwrap();
    let input = Array::matrix(2, 2, [2048.0, 2.0, -2.0, -3.0].map(f16::from_f32).to_vec()).unwrap();
    [
        KernelCase {
            name: "f16_product",
            definition: product::definition(&left.r#type(), &right.r#type()).unwrap(),
            inputs: vec![left, right],
            expected: Array::matrix(3, 13, expected).unwrap(),
            comparison: Comparison::ExactBits,
        },
        KernelCase {
            name: "f16_reductions",
            definition: reductions::definition(&input.r#type()).unwrap(),
            inputs: vec![input],
            expected: Array::vector([2050.0, -0.5].map(f16::from_f32).to_vec()).unwrap(),
            comparison: Comparison::ExactBits,
        },
    ]
}

/// Compiler targets for the same source and data on both platforms.
fn targets() -> [Target; 2] {
    [Target::Cuda { major: 12, minor: 1 }, Target::Rocm { architecture: "gfx942".into() }]
}

#[test]
fn test_f16_tiles() {
    let compiler = Compiler::new();
    for case in cases() {
        interpret_case(&case);
        let source = case.definition.to_source().unwrap();
        let restored = KernelDefinition::from_source(source).unwrap();
        assert_eq!(restored.semantic_key().unwrap(), case.definition.semantic_key().unwrap());
        let kernel = restored.verify().unwrap();
        for target in targets() {
            // Even a CPU-only archive verifies the lowered TTIR before checking for native code generation.
            match compiler.admit(&kernel, &target, &Options::default(), &KernelSchedule::default()) {
                Ok(()) => {}
                Err(KernelCompilationError::Unavailable { message }) => {
                    assert_eq!(message, "linked native archive does not include the requested Triton compiler target");
                }
                Err(error) => panic!("{} failed admission on {target:?} with {error}", case.name),
            }
        }
    }
}

#[test]
fn test_f16_compiler() {
    if env::var("RYFT_RUN_TRITON_COMPILER_TESTS").as_deref() != Ok("1") {
        return;
    }
    let compiler = Compiler::new();
    let options = Options::default();
    let schedule = KernelSchedule::default();
    for case in cases() {
        let kernel = case.definition.verify().unwrap();
        let [cuda, rocm] = targets();
        for (target, other) in [(&cuda, &rocm), (&rocm, &cuda)] {
            let compiled = kernel.compile(&compiler, target, &options, &schedule).unwrap();
            match (target, compiled.artifact()) {
                (Target::Cuda { .. }, Artifact::Cuda(_)) => {}
                (Target::Rocm { architecture }, Artifact::Rocm(artifact)) => {
                    assert_eq!(artifact.target(), architecture)
                }
                _ => panic!("Triton compiled {} for the wrong device", case.name),
            }
            let deployment = Compiler::from_configuration(compiled.configuration_key()).unwrap();
            assert!(matches!(
                deployment.configuration_key(other, &options, &schedule),
                Err(KernelCompilationError::Compiler(TritonError::Invalid { message }))
                    if message == "requested options differ from recorded compiler configuration",
            ));
            eprintln!("Triton compiled {} for {target:?}", case.name);
        }
    }
}

/// Executes only a deserialized bundle. A binding for another architecture must fail before executable loading.
fn execute(client: &'static crate::Client<'static>, cases: &[KernelCase]) {
    let device = client.addressable_devices().unwrap().remove(0);
    let mesh = DeviceMesh::new(
        LogicalMesh::new(vec![MeshAxis::new("device", 1, MeshAxisType::Auto).unwrap()]).unwrap(),
        vec![Device::from_pjrt(&device).unwrap()],
    )
    .unwrap();
    let target = triton::device_target(client);
    let other = match &target {
        Target::Cuda { major: 8, .. } => Target::Cuda { major: 12, minor: 1 },
        Target::Cuda { .. } => Target::Cuda { major: 8, minor: 0 },
        Target::Rocm { architecture } if architecture == "gfx942" => Target::Rocm { architecture: "gfx90a".into() },
        Target::Rocm { .. } => Target::Rocm { architecture: "gfx942".into() },
    };
    let options = Options::default();
    let schedule = KernelSchedule::default();
    let binding = |compiler, target| {
        KernelCompilerBinding::new(compiler, target, options.clone(), schedule, TritonCustomCallAdapter, 1024).unwrap()
    };
    let compiler = Compiler::new();
    let configuration = compiler.configuration_key(&target, &options, &schedule).unwrap();
    let producer = binding(compiler, target.clone());
    let deployment = binding(Compiler::from_configuration(&configuration).unwrap(), target.clone());
    let mismatched = binding(Compiler::new(), other);

    for case in cases {
        // SAFETY: Both sessions use only this verified fixture and its matching native image and ABI. The client
        // outlives the sessions. The isolated test uses one runtime, excludes capture and waits for the output.
        let session = unsafe { kernel_session(client) }.unwrap();
        let options = CompilationOptions::new(mesh.clone()).with_kernel_compiler_binding(producer.clone());
        let bundle = session.compile_kernel(&case.definition, options, 1024).unwrap();
        let bytes = bundle.serialize().unwrap();
        drop(bundle);
        drop(session);
        let restored = CompiledKernel::deserialize(&bytes, 1024).unwrap();
        // SAFETY: This session restores only the fixture's serialized executable under the same conditions.
        let runtime = unsafe { kernel_session(client) }.unwrap();
        assert!(matches!(
            runtime.load_kernel(&restored, &mismatched, &mesh),
            Err(CompiledKernelError::Invalid { message }) if message == "compiler binding configuration mismatch",
        ));
        let loaded = runtime.load_kernel(&restored, &deployment, &mesh).unwrap();
        let inputs = case
            .inputs
            .iter()
            .map(|input| {
                XlaArray::from_host_buffer(
                    &runtime.with_device_mesh(mesh.clone()),
                    input.r#type().into_owned(),
                    None,
                    None,
                    input.logical_bytes(),
                )
                .unwrap()
            })
            .collect();
        let outputs = loaded.execute(inputs).unwrap();
        assert_eq!(outputs.len(), 1);
        let actual = outputs[0]
            .device_shard(device.id().unwrap())
            .unwrap()
            .buffer()
            .unwrap()
            .copy_to_host(None)
            .unwrap()
            .r#await()
            .unwrap();
        case.comparison.check(case.name, &actual, &case.expected);
        eprintln!("Triton {} on {target:?} matched exactly after reload and rejected a mismatched target", case.name);
    }
}

#[test]
fn test_f16_on_cuda() {
    if env::var("RYFT_PJRT_RUN_TRITON_KERNELS").as_deref() != Ok("1") {
        return;
    }
    let mut executed = false;
    test_for_each_platform!(|_plugin, client, platform| {
        if matches!(platform, TestPlatform::Cuda13) {
            execute(client, &cases());
            executed = true;
        }
    });
    assert!(executed, "enabled F16 qualification did not execute CUDA");
}

#[test]
fn test_f32_on_rocm() {
    if env::var("RYFT_PJRT_RUN_ROCM_KERNELS").as_deref() != Ok("1") {
        return;
    }

    let mut executed = false;
    test_for_each_platform!(|_plugin, client, platform| {
        if matches!(platform, TestPlatform::Rocm10) {
            assert_eq!(env::var("XLA_FLAGS").as_deref(), Ok("--xla_gpu_enable_command_buffer="));
            let vector = kernel_cases().into_iter().find(|case| case.name == "vector_add").unwrap();
            execute(client, &[vector]);
            executed = true;
        }
    });
    assert!(executed, "enabled F32 qualification did not execute ROCm");
}

#[test]
#[ignore = "requires F16 buffers in the ROCm XLA adapter"]
fn test_f16_on_rocm() {
    if env::var("RYFT_PJRT_RUN_ROCM_KERNELS").as_deref() != Ok("1") {
        return;
    }
    let mut executed = false;
    test_for_each_platform!(|_plugin, client, platform| {
        if matches!(platform, TestPlatform::Rocm10) {
            execute(client, &cases());
            executed = true;
        }
    });
    assert!(executed, "enabled F16 qualification did not execute ROCm");
}
