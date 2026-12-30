//! Check an authored matrix product after executable serialization and reload on supported GPU targets.

use pretty_assertions::assert_eq;

use ryft::kernels::{KernelDefinition, KernelSchedule};
use ryft::mlir::{Context, Operation, WalkOrder, WalkResult};
use ryft::mosaic::kernels::gpu::{Compiler, Launch, Mma, Options, Target};
use ryft::mosaic::xla::MosaicGpuCustomCallAdapter;
use ryft::xla::{CompilationOptions, CompiledKernel, KernelCompilerBinding, Session};
use ryft::{MeshAxis, MeshAxisType};

use super::execution::{Backend, runner, upload_inputs};
use super::qualification::Sample;
use super::selection::product_samples;

/// Reload in a fresh session with the same client. Reuse the loaded program with changing inputs, then repeat the
/// first input to catch stale storage. Every partial sum is exactly representable in `F32`.
fn check(
    session: impl Fn() -> Session,
    binding: KernelCompilerBinding,
    definition: &KernelDefinition,
    samples: &[Sample; 3],
) {
    let producer = session();
    let mesh = producer.mesh([MeshAxis::new("device", 1, MeshAxisType::Auto).unwrap()]).unwrap();
    let options = CompilationOptions::new(mesh.clone()).with_kernel_compiler_binding(binding.clone());
    let bytes = producer.compile_kernel(definition, options, 128).unwrap().serialize().unwrap();
    let compiled = CompiledKernel::deserialize(&bytes, 128).unwrap();
    let consumer = session().with_device_mesh(mesh.clone());
    let loaded = consumer.load_kernel(&compiled, &binding, &mesh).unwrap();
    for sample in samples.iter().chain([&samples[0]]) {
        let inputs = upload_inputs(&consumer, sample.inputs());
        let outputs = loaded.execute(inputs.clone()).unwrap();
        let [output] = outputs.as_slice() else { panic!("expected one product") };
        assert_eq!(output.copy_to_host_bytes().unwrap(), sample.expected()[0].storage_bytes());
        for (input, original) in inputs.iter().zip(sample.inputs()) {
            assert_eq!(input.copy_to_host_bytes().unwrap(), original.storage_bytes());
        }
    }
}

/// Use the same target and compiler options for host inspection and hardware execution.
fn hopper() -> (Target, Options) {
    let options = Options::default().with_launch(Launch::new(128).unwrap()).with_mma(Mma::Wgmma);
    (Target::new(9, 0).unwrap(), options)
}

#[test]
fn test_wgmma_product() {
    let (target, options) = hopper();
    let (definition, samples) = product_samples::<64>();
    for sample in samples {
        assert_eq!(definition.interpret(sample.inputs().to_vec(), 1).unwrap(), sample.expected());
    }
    let context = Context::new();
    let verified = definition.verify().unwrap();
    let module = Compiler.module(&context, &verified, &target, &options, &KernelSchedule::default()).unwrap();
    assert_eq!(module.verify(), Ok(true));
    let mut instructions = 0;
    module.as_operation().unwrap().walk(WalkOrder::PreOrder, |operation| {
        if operation.name().as_str().unwrap() == "nvvm.wgmma.mma_async" {
            instructions += 1;
        }
        WalkResult::Advance
    });
    assert_eq!(instructions, 2);
}

#[test]
#[ignore = "requires one Hopper GPU and the CUDA 13 PJRT plugin"]
fn test_wgmma_product_on_cuda() {
    let runner = runner(Backend::Mosaic, MeshAxis::new("device", 1, MeshAxisType::Auto).unwrap()).unwrap();
    let (target, options) = hopper();
    assert_eq!(runner.mosaic_target().compute_capability(), target.compute_capability());
    let binding = KernelCompilerBinding::new(
        Compiler,
        target,
        options,
        KernelSchedule::default(),
        MosaicGpuCustomCallAdapter,
        128,
    )
    .unwrap();
    let (definition, samples) = product_samples::<64>();
    check(|| runner.session_builder().unwrap().build().unwrap(), binding, &definition, &samples);
}

#[test]
#[ignore = "requires one CUDA GPU and the CUDA 13 PJRT plugin"]
fn test_triton_product_on_cuda() {
    let runner = runner(Backend::Triton, MeshAxis::new("device", 1, MeshAxisType::Auto).unwrap()).unwrap();
    let (definition, samples) = product_samples::<32>();
    let binding = runner.binding_for(&[&definition], KernelSchedule::default()).unwrap();
    check(|| runner.session_builder().unwrap().build().unwrap(), binding, &definition, &samples);
}

#[cfg(feature = "benchmark-rocm")]
#[test]
#[ignore = "requires one supported AMD GPU and the ROCm 10 PJRT plugin"]
fn test_triton_product_on_rocm() {
    use std::env;

    use ryft::pjrt::Value;
    use ryft::rocm::xla::runtime_provider;
    use ryft::triton::kernels as triton;
    use ryft::triton::xla::TritonCustomCallAdapter;
    use ryft::xla::{Platform, RuntimeExtensions};

    assert_eq!(env::var("XLA_FLAGS").unwrap(), "--xla_gpu_enable_command_buffer=");
    let client = Platform::Rocm.client(None).unwrap();
    let devices = client.addressable_devices().unwrap();
    assert_eq!(devices.len(), 1);
    let Value::String(architecture) = devices[0].attribute("compute_capability").unwrap() else {
        panic!("expected a GFX architecture")
    };
    let session = || {
        // SAFETY: The test owns this process's HIP runtime and excludes capture and device resets. The client
        // outlives both sessions. Only the local compiler's verified image runs, with no managed globals or external
        // allocations. PJRT retains the streams and buffers through completion, including on launch failure.
        let provider = unsafe { runtime_provider() };
        let extensions = RuntimeExtensions::new().with_provider(provider).unwrap();
        Session::builder().client(client).runtime_extensions(extensions).build().unwrap()
    };
    let binding = KernelCompilerBinding::new(
        triton::Compiler::new(),
        triton::Target::Rocm { architecture: architecture.clone() },
        triton::Options::default(),
        KernelSchedule::default(),
        TritonCustomCallAdapter,
        128,
    )
    .unwrap();
    let (definition, samples) = product_samples::<32>();
    check(session, binding, &definition, &samples);
}
