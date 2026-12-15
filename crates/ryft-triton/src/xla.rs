//! XLA custom calls for direct Triton artifacts through the platform runtime.
//!
//! [`TritonCustomCallAdapter`] validates a [`CompiledKernel`] against the logical kernel boundary and delegates its
//! artifact to the custom call adapter in `ryft_cuda::xla` or `ryft_rocm::xla`. Add the runtime provider for the
//! artifact's platform to the session's runtime extensions (i.e., `ryft_cuda::xla::runtime_provider` or
//! `ryft_rocm::xla::runtime_provider`).

use ryft_core::{CustomCallOperation, EffectClass, Typed};
use ryft_cuda::xla::{CUDA_KERNEL_CUSTOM_CALL_TARGET, CudaKernelCustomCallAdapter};
use ryft_kernels::VerifiedKernel;
use ryft_rocm::xla::{ROCM_KERNEL_CUSTOM_CALL_TARGET, RocmKernelCustomCallAdapter};
use ryft_xla::{KernelCallError, KernelCustomCallAdapter, KernelExecutionFacts, KernelTarget};
use sha2::{Digest, Sha256};

use crate::kernels::{Artifact, COMPILER_SCHEMA_VERSION, CompiledKernel, Target};

// TODO(eaplatanios): Review this module.

/// Validates direct Triton output against the logical boundary and delegates concrete artifact execution.
#[derive(Copy, Clone, Debug, Default)]
pub struct TritonCustomCallAdapter;

impl KernelCustomCallAdapter<CompiledKernel> for TritonCustomCallAdapter {
    fn configuration_key(&self) -> Result<Vec<u8>, KernelCallError> {
        // The legacy label is part of persisted compiler binding identities.
        Ok(format!(
            "Triton embedding 1; compiler schema {COMPILER_SCHEMA_VERSION}; \
             cuda envelope 1 with {}; \
             rocm envelope 1; static global pointers",
            CudaKernelCustomCallAdapter::PAYLOAD_SCHEMA,
        )
        .into_bytes())
    }

    fn custom_call(
        &self,
        kernel: &VerifiedKernel<'_>,
        output: &CompiledKernel,
    ) -> Result<CustomCallOperation, KernelCallError> {
        let logical = kernel.definition().operation();
        if output.semantic_key() != kernel.definition().semantic_key()? || !logical.prefetch_types().is_empty() {
            return Err(KernelCallError::Invalid {
                message: "triton artifact differs from the specialized kernel definition".into(),
            });
        }
        let types = logical.parameters().iter().map(|parameter| parameter.r#type().into_owned()).collect::<Vec<_>>();
        if output.parameter_types() != types {
            return Err(KernelCallError::Invalid {
                message: "triton parameter types differ from the logical kernel boundary".into(),
            });
        }
        let operation = match output.artifact() {
            Artifact::Cuda(artifact) => {
                CudaKernelCustomCallAdapter::new(CUDA_KERNEL_CUSTOM_CALL_TARGET, (0..types.len()).collect::<Vec<_>>())
                    .with_row_major_layouts(true)
                    .with_assertions(
                        kernel.definition().body().effects().classes().contains(EffectClass::OrderedAssertion),
                    )
                    .custom_call(kernel, artifact)?
            }
            Artifact::Rocm(artifact) => {
                RocmKernelCustomCallAdapter::new(ROCM_KERNEL_CUSTOM_CALL_TARGET).custom_call(kernel, artifact)?
            }
        };
        Ok(operation
            .with_attribute("ryft.triton.schema", i64::from(COMPILER_SCHEMA_VERSION))
            .with_attribute("ryft.triton.configuration", hex::encode(Sha256::digest(output.configuration_key()))))
    }
}

impl KernelTarget for Target {
    fn admit_execution(&self, facts: &KernelExecutionFacts) -> Result<(), KernelCallError> {
        let capability = match self {
            Target::Cuda { major, minor } => {
                if self.validate().is_err()
                    || !facts.platform_name().eq_ignore_ascii_case("cuda")
                    || !matches!(facts.platform_version(), "cuda 12090" | "cuda 13040")
                    || facts.pjrt_version() != ryft_pjrt::VERSION
                    || !facts.has_ffi_extension()
                    || facts.devices().is_empty()
                {
                    return Err(KernelCallError::Invalid {
                        message:
                            "triton requires a qualified CUDA target and a pinned CUDA 12.9 or 13.4 PJRT FFI platform"
                                .into(),
                    });
                }
                format!("{major}.{minor}")
            }
            Target::Rocm { architecture } => {
                // The pinned StreamExecutor client exposes the runtime major, minor, and patch versions as this decimal
                // encoding. `MakeComputeCapabilityAttributeString` returns `gfx_version()`, excluding `xnack` and
                // `sramecc` suffixes.
                // The concrete HIP launcher checks those ELF feature requirements against actual device properties.
                let version =
                    facts.platform_version().strip_prefix("rocm ").and_then(|value| value.parse::<u32>().ok());
                if self.validate().is_err()
                    || !facts.platform_name().eq_ignore_ascii_case("rocm")
                    || version.is_none_or(|version| !(71_700_000..71_800_000).contains(&version))
                    || facts.pjrt_version() != ryft_pjrt::VERSION
                    || !facts.has_ffi_extension()
                    || facts.devices().is_empty()
                {
                    return Err(KernelCallError::Invalid {
                        message: "triton requires a supported AMD target and the HIP 7.17 PJRT FFI platform".into(),
                    });
                }
                architecture.clone()
            }
        };
        if facts.devices().iter().any(|device| {
            device.attributes().get("compute_capability") != Some(&ryft_pjrt::Value::String(capability.clone()))
        }) {
            return Err(KernelCallError::Invalid {
                message: format!("triton requires exact device compute capability `{capability}`"),
            });
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;
    use std::time::Duration;

    use pretty_assertions::assert_eq;
    use ryft_core::{ArrayType, CustomCallAttribute, CustomCallInputOutputAlias, DataType, DiskCache, Execution};
    use ryft_kernels::{KernelCompilationError, KernelCompiler, KernelCompilerConfiguration, KernelSchedule};
    use ryft_macros::kernel;
    use ryft_xla::{
        KernelCompilerBinding, KernelDeviceFacts, KernelTuner, KernelTuningBudget, KernelTuningError,
        KernelTuningRequest, KernelTuningRunner,
    };
    use serde_json::json;

    use crate::kernels::{Compiler, Error, Options, TRITON_VERSION, XLA_VERSION, lowering_sha256};

    use super::*;

    #[cfg(feature = "cuda-13")]
    mod barrier_execution {
        use std::num::NonZeroUsize;

        use pretty_assertions::assert_eq;

        use ryft_core::{
            ArrayType, CompilationTracer, DataType, Device, DeviceMesh, LogicalMesh, MeshAxis, MeshAxisType,
            StagedFunction,
        };
        use ryft_kernels::{KernelCallContext, KernelSchedule};
        use ryft_macros::kernel;
        use ryft_pjrt::{ClientOptions, GpuClientOptions, GpuMemoryAllocator, GpuPlatform};
        use ryft_xla::{
            Array, CompilationOptions, FromPjrt, KernelCompilerBinding, Platform, RuntimeExtensions, Session, Type,
            Value,
        };

        use crate::kernels::{Compiler, Options as TritonOptions, Target};
        use crate::xla::TritonCustomCallAdapter;

        /// Writes a workgroup tile and copies a slice whose elements are assigned to different lanes.
        #[kernel(crate = "ryft_kernels", requires = input.shape()[0] == 256)]
        fn read_written_slice(
            #[input(data_type = F32, rank = 1)] input: &ryft_core::Array,
            #[output(data_type = F32, shape = [256])] intermediate: &mut ryft_core::Array,
            #[output(data_type = F32, shape = [128])] output: &mut ryft_core::Array,
        ) {
            intermediate.store(input.load());
            output.store(intermediate.slice([64..192]).load());
        }

        #[test]
        fn test_triton_custom_call_adapter_executes_read_written_slice() {
            if std::env::var("RYFT_RUN_TRITON_COMPILER_TESTS").ok().as_deref() != Some("1")
                || std::env::var("RYFT_TEST_EXECUTION_PLATFORM").ok().as_deref() != Some("cuda-13")
            {
                return;
            }
            let client = Platform::Cuda
                .client(Some(ClientOptions::GPU(GpuClientOptions {
                    platform: Some(GpuPlatform::CUDA),
                    allocator: GpuMemoryAllocator::CudaAsync { memory_fraction_to_preallocate: None },
                    ..Default::default()
                })))
                .unwrap();
            let device = client.addressable_devices().unwrap().remove(0);
            let ryft_pjrt::Value::String(capability) = device.attribute("compute_capability").unwrap() else {
                panic!("missing CUDA compute capability")
            };
            let (major, minor) = capability.split_once('.').unwrap();
            let target = Target::Cuda { major: major.parse().unwrap(), minor: minor.parse().unwrap() };
            let mesh = DeviceMesh::new(
                LogicalMesh::new(vec![MeshAxis::new("device", 1, MeshAxisType::Auto).unwrap()]).unwrap(),
                vec![Device::from_pjrt(&device).unwrap()],
            )
            .unwrap();
            // SAFETY: This session runs only the Triton compiler's fixed test kernel, with the matching buffer ABI.
            // The test owns the device context through teardown and never captures a CUDA graph.
            let provider = unsafe { ryft_cuda::xla::runtime_provider() };
            let extensions = RuntimeExtensions::new().with_provider(provider).unwrap();
            let session = Session::builder()
                .client(client)
                .runtime_extensions(extensions)
                .build()
                .unwrap()
                .with_device_mesh(mesh.clone());
            let r#type = ArrayType::new_static(DataType::F32, [256]);
            let definition = read_written_slice::definition(&r#type).unwrap();
            let values = (0..256).map(|value| value as f32).collect::<Vec<_>>();
            let input = Array::from_host_buffer(
                &session,
                r#type.clone(),
                None,
                None,
                values.iter().flat_map(|value| value.to_ne_bytes()).collect::<Vec<_>>(),
            )
            .unwrap();

            for stages in [1, 2, 3] {
                let schedule = KernelSchedule::default().with_pipeline_stages(NonZeroUsize::new(stages).unwrap());
                let binding = KernelCompilerBinding::new(
                    Compiler::new(),
                    target.clone(),
                    TritonOptions::default(),
                    schedule,
                    TritonCustomCallAdapter,
                    1024,
                )
                .unwrap();
                let staged = StagedFunction::<Session, Vec<Type>, Vec<Type>>::stage(
                    |_, _, inputs: Vec<CompilationTracer<Session>>| {
                        Ok(inputs[0].context().call_kernel(&definition, &inputs)?)
                    },
                    vec![],
                    vec![Type::Array(r#type.clone())],
                    CompilationOptions::new(mesh.clone()).with_kernel_compiler_binding(binding),
                )
                .unwrap();
                let compiled = staged.lower(&session).unwrap().compile(&session).unwrap();
                let outputs = compiled.executable().execute(&session, vec![Value::Array(input.clone())]).unwrap();
                let [Value::Array(intermediate), Value::Array(output)] = outputs.as_slice() else {
                    panic!("expected two array outputs")
                };
                assert_eq!(intermediate.copy_to_host().unwrap().elements::<f32>().unwrap(), values);
                assert_eq!(output.copy_to_host().unwrap().elements::<f32>().unwrap(), values[64..192]);
            }
        }
    }

    /// Recorded schema 1 configuration of the subprocess compiler at `7197043f1`, including its protocol and
    /// executable hash. The linked compiler reuses schema 1 for a different record until the first release.
    fn historical_configuration() -> Vec<u8> {
        serde_json::to_vec(&json!({
            "schema": 1,
            "versions": {
                "schema": 1, "protocol": 1, "xla": "eb6b90ed013f511eca088c52f541f3c0819f919e",
                "jax": "a7606f995e1a92707cbeb257e487fa53e7abe84b", "triton": "a77e7c793abc0d0c923a9afb275058e2fe57a198",
                "rocm_device_libs": "53996464fa8d94b182ac4aaa7dc3a109ab524f45",
                "cuda_toolkit_version": 13020, "assembler_version": "13.0.88",
            },
            "executable_sha256": "a".repeat(64), "target": Target::Cuda { major: 12, minor: 1 }, "warp_count": 4,
            "pipeline_stages": 2, "maximum_scratch_bytes": null,
        }))
        .unwrap()
    }

    /// Recorded configuration of the linked compiler for the same target and schedule as the historical record.
    fn configuration() -> Vec<u8> {
        serde_json::to_vec(&json!({
            "schema": COMPILER_SCHEMA_VERSION,
            "versions": {
                "schema": COMPILER_SCHEMA_VERSION, "xla": XLA_VERSION, "jax": ryft_xla_sys::JAX_COMMIT,
                "triton": TRITON_VERSION, "rocm_device_libs": "53996464fa8d94b182ac4aaa7dc3a109ab524f45",
                "cuda_available": true, "rocm_available": true, "cuda_toolkit_version": 13040,
                "assembler_version": "13.0.88",
            },
            "lowering_sha256": lowering_sha256(), "target": Target::Cuda { major: 12, minor: 1 }, "warp_count": 4,
            "pipeline_stages": 2, "maximum_scratch_bytes": null,
        }))
        .unwrap()
    }

    /// Stands in for the producer of a recorded configuration that cannot be restored, by reporting it as its key.
    struct RecordedProducer(Vec<u8>);

    impl KernelCompilerConfiguration for RecordedProducer {
        type Target = Target;
        type Options = Options;
        type Error = Error;

        fn configuration_key(
            &self,
            target: &Target,
            options: &Options,
            schedule: &KernelSchedule,
        ) -> Result<Vec<u8>, KernelCompilationError<Error>> {
            let _ = (target, options, schedule);
            Ok(self.0.clone())
        }
    }

    impl KernelCompiler for RecordedProducer {
        type Output = CompiledKernel;

        fn admit(
            &self,
            kernel: &VerifiedKernel<'_>,
            target: &Target,
            options: &Options,
            schedule: &KernelSchedule,
        ) -> Result<(), KernelCompilationError<Error>> {
            let _ = (kernel, target, options, schedule);
            panic!("configuration identity checks must not invoke compiler admission")
        }

        fn compile(
            &self,
            kernel: &VerifiedKernel<'_>,
            target: &Target,
            options: &Options,
            schedule: &KernelSchedule,
        ) -> Result<CompiledKernel, KernelCompilationError<Error>> {
            let _ = (kernel, target, options, schedule);
            panic!("configuration identity checks must not invoke the compiler")
        }
    }

    /// Exercises the native compiler and custom call adapter contracts without requiring a device runtime.
    #[kernel(crate = "ryft_kernels")]
    fn vector(
        #[input(data_type = F32, rank = 1)] left: &ryft_core::Array,
        #[input(data_type = F32, rank = 1)] right: &ryft_core::Array,
        #[output(data_type = F32, shape = [left.shape()[0]])] output: &mut ryft_core::Array,
    ) {
        output.store(left.load() + right.load());
    }

    #[test]
    fn test_triton_custom_call_adapter_configuration_key() {
        assert_eq!(
            String::from_utf8(TritonCustomCallAdapter.configuration_key().unwrap()).unwrap(),
            "Triton embedding 1; compiler schema 1; \
             cuda envelope 1 with binary image and effective input and output layouts; \
             rocm envelope 1; static global pointers"
        );
    }

    #[test]
    fn test_triton_custom_call_adapter_custom_call() {
        if std::env::var("RYFT_RUN_TRITON_COMPILER_TESTS").ok().as_deref() != Some("1") {
            return;
        }
        let compiler = Compiler::new();
        let r#type = ArrayType::new_static(DataType::F32, [256]);
        let definition = vector::definition(&r#type, &r#type).unwrap();
        let verified = definition.verify().unwrap();
        let changed_type = ArrayType::new_static(DataType::F32, [257]);
        let changed = vector::definition(&changed_type, &changed_type).unwrap();
        let changed = changed.verify().unwrap();
        for (target, expected_target) in [
            (Target::Cuda { major: 12, minor: 1 }, CUDA_KERNEL_CUSTOM_CALL_TARGET),
            (Target::Rocm { architecture: "gfx942".into() }, ROCM_KERNEL_CUSTOM_CALL_TARGET),
        ] {
            let compiled =
                compiler.compile(&verified, &target, &Options::default(), &KernelSchedule::default()).unwrap();
            let operation = TritonCustomCallAdapter.custom_call(&verified, &compiled).unwrap();
            assert_eq!(operation.target_name(), expected_target);
            assert_eq!(
                &operation.attributes()[operation.attributes().len() - 2..],
                &[
                    ("ryft.triton.schema".to_owned(), CustomCallAttribute::I64(i64::from(COMPILER_SCHEMA_VERSION))),
                    (
                        "ryft.triton.configuration".to_owned(),
                        CustomCallAttribute::String(hex::encode(Sha256::digest(compiled.configuration_key()))),
                    ),
                ],
            );
            match target {
                Target::Cuda { .. } => {
                    CudaKernelCustomCallAdapter::from_custom_call(&verified, &operation).unwrap();
                }
                Target::Rocm { .. } => {
                    RocmKernelCustomCallAdapter::from_custom_call(&verified, &operation).unwrap();
                }
            }
            assert!(matches!(TritonCustomCallAdapter.custom_call(&changed, &compiled),
                Err(KernelCallError::Invalid { message })
                    if message == "triton artifact differs from the specialized kernel definition"));
        }
    }

    #[test]
    fn test_triton_custom_call_adapter_typed_windows() {
        if std::env::var("RYFT_RUN_TRITON_COMPILER_TESTS").ok().as_deref() != Some("1") {
            return;
        }

        /// Only the selected row is overwritten. The cache must bind the same pointer as input and output.
        #[kernel(crate = "ryft_kernels")]
        fn update(
            #[input(data_type = I32, rank = 0)] row: &ryft_core::Array,
            #[input(data_type = I32, rank = 1)] values: &ryft_core::Array,
            #[inout(data_type = I32, rank = 2)] cache: &mut ryft_core::Array,
        ) {
            let destination = cache.dynamic_index(0, row.load()).tiles([4]);
            let source = values.tiles([4]).pad(0);
            destination.store([0i32], source.load([0i32]));
            destination.store([1i32], source.load([1i32]));
        }

        /// The two BF16 inputs and F32 result must preserve their distinct logical types in physical order.
        #[kernel(crate = "ryft_kernels")]
        fn product(
            #[input(data_type = BF16, rank = 2)] left: &ryft_core::Array,
            #[input(data_type = BF16, rank = 2)] right: &ryft_core::Array,
            #[output(data_type = F32, shape = [left.shape()[0], right.shape()[1]])] result: &mut ryft_core::Array,
        ) {
            result.store(left.load().dot::<f32>(right.load()));
        }

        let row = ArrayType::new_static(DataType::I32, []);
        let values = ArrayType::new_static(DataType::I32, [6]);
        let cache = ArrayType::new_static(DataType::I32, [3, 6]);
        let left = ArrayType::new_static(DataType::BF16, [4, 128]);
        let right = ArrayType::new_static(DataType::BF16, [128, 16]);
        let result = ArrayType::new_static(DataType::F32, [4, 16]);
        let compiler = Compiler::new();
        let target = Target::Cuda { major: 12, minor: 1 };
        for (definition, types, aliases) in [
            (
                update::definition(&row, &values, &cache).unwrap(),
                vec![row, values, cache],
                vec![CustomCallInputOutputAlias::new(2, 0)],
            ),
            (product::definition(&left, &right).unwrap(), vec![left, right, result], vec![]),
        ] {
            let kernel = definition.verify().unwrap();
            let compiled = compiler.compile(&kernel, &target, &Options::default(), &KernelSchedule::default()).unwrap();
            assert_eq!(compiled.parameter_types(), types.as_slice());
            let call = TritonCustomCallAdapter.custom_call(&kernel, &compiled).unwrap();
            assert_eq!(call.input_output_aliases(), aliases.as_slice());
            CudaKernelCustomCallAdapter::from_custom_call(&kernel, &call).unwrap();
        }
    }

    // `ryft-xla` tests that `Session::load_kernel` rejects a bundle when its recorded binding configuration differs
    // from the supplied one. Here we check that the current Triton compiler and the historical subprocess compiler
    // produce different binding configurations.
    #[test]
    fn test_kernel_compiler_binding_configuration_triton_historical_schema() {
        let target = Target::Cuda { major: 12, minor: 1 };
        assert!(matches!(Compiler::from_configuration(&historical_configuration()),
            Err(Error::Invalid { message }) if message == "invalid recorded compiler configuration"));
        let historical = KernelCompilerBinding::new(
            RecordedProducer(historical_configuration()),
            target.clone(),
            Options::default(),
            KernelSchedule::default(),
            TritonCustomCallAdapter,
            1,
        )
        .unwrap();
        let fresh = KernelCompilerBinding::new(
            Compiler::from_configuration(&configuration()).unwrap(),
            target,
            Options::default(),
            KernelSchedule::default(),
            TritonCustomCallAdapter,
            1,
        )
        .unwrap();
        assert_ne!(historical.configuration(), fresh.configuration());
    }

    #[test]
    fn test_kernel_tuner_load_triton_historical_schema() {
        /// Completes each invocation synchronously, because only the identity of persisted records is under test.
        struct Runner;

        impl KernelTuningRunner for Runner {
            fn prepare(&mut self, schedule: &KernelSchedule) -> Result<(), KernelTuningError> {
                let _ = schedule;
                Ok(())
            }

            fn execute(&mut self) -> Execution<(), KernelTuningError> {
                Execution::ready(Ok(()))
            }
        }

        let directory = tempfile::tempdir().unwrap();
        let tuner = KernelTuner::new(Some(Arc::new(DiskCache::open(directory.path()).unwrap())));
        let r#type = ArrayType::new_static(DataType::F32, [256]);
        let definition = vector::definition(&r#type, &r#type).unwrap();
        let kernel = definition.verify().unwrap();
        let target = Target::Cuda { major: 12, minor: 1 };
        let facts = KernelExecutionFacts::new(
            "CUDA",
            "cuda 13040",
            ryft_pjrt::VERSION,
            true,
            BTreeMap::new(),
            vec![KernelDeviceFacts::new(
                "GB10",
                BTreeMap::from([("compute_capability".into(), ryft_pjrt::Value::String("12.1".into()))]),
            )],
        );
        let budget = KernelTuningBudget::new(1, 0, 1, Duration::from_secs(10)).unwrap();
        let historical = KernelTuningRequest::new(
            &kernel,
            &RecordedProducer(historical_configuration()),
            &target,
            &Options::default(),
            &TritonCustomCallAdapter,
            &facts,
            b"vector-256",
            vec![KernelSchedule::default()],
            budget,
        )
        .unwrap();
        let fresh = KernelTuningRequest::new(
            &kernel,
            &Compiler::from_configuration(&configuration()).unwrap(),
            &target,
            &Options::default(),
            &TritonCustomCallAdapter,
            &facts,
            b"vector-256",
            vec![KernelSchedule::default()],
            budget,
        )
        .unwrap();

        // A measurement persisted for the historical producer misses the current request.
        let stale = tuner.run(&historical, &mut Runner, &AtomicBool::new(false)).unwrap();
        assert_eq!(tuner.load(&historical).unwrap(), Some(stale));
        assert_eq!(tuner.load(&fresh).unwrap(), None);

        // A cold measurement for the current producer is reused by a warm load.
        let result = tuner.run(&fresh, &mut Runner, &AtomicBool::new(false)).unwrap();
        assert_eq!(tuner.load(&fresh).unwrap(), Some(result));
    }

    #[test]
    fn test_target_admit_execution() {
        let facts = |platform_version: &str, capability: &str, has_ffi_extension: bool| {
            KernelExecutionFacts::new(
                "CUDA",
                platform_version,
                ryft_pjrt::VERSION,
                has_ffi_extension,
                BTreeMap::new(),
                vec![KernelDeviceFacts::new(
                    "NVIDIA GPU",
                    BTreeMap::from([("compute_capability".into(), ryft_pjrt::Value::String(capability.into()))]),
                )],
            )
        };
        for (major, minor) in [(8, 0), (10, 0), (12, 1)] {
            let target = Target::Cuda { major, minor };
            for version in ["cuda 12090", "cuda 13040"] {
                target.admit_execution(&facts(version, &format!("{major}.{minor}"), true)).unwrap();
            }
        }
        let target = Target::Cuda { major: 10, minor: 0 };
        let result = target.admit_execution(&facts("cuda 13040", "10.1", true));
        assert!(matches!(result, Err(KernelCallError::Invalid { message })
            if message == "triton requires exact device compute capability `10.0`"));
        for (minor, version, ffi) in
            [(1, "cuda 13040", true), (0, "cuda 13040", false), (0, "cuda 13020", true), (0, "cuda 12080", true)]
        {
            let target = Target::Cuda { major: 10, minor };
            assert!(matches!(
                target.admit_execution(&facts(version, &format!("10.{minor}"), ffi)),
                Err(KernelCallError::Invalid { message })
                    if message == "triton requires a qualified CUDA target and a pinned CUDA 12.9 or 13.4 \
                                   PJRT FFI platform",
            ));
        }
    }

    #[test]
    fn test_target_admit_execution_rocm() {
        let facts = |platform_version: &str, architecture: &str| {
            KernelExecutionFacts::new(
                "ROCM",
                platform_version,
                ryft_pjrt::VERSION,
                true,
                BTreeMap::new(),
                vec![KernelDeviceFacts::new(
                    "AMD Instinct MI300X",
                    BTreeMap::from([("compute_capability".into(), ryft_pjrt::Value::String(architecture.into()))]),
                )],
            )
        };
        let target = Target::Rocm { architecture: "gfx942".into() };
        target.admit_execution(&facts("rocm 71726434", "gfx942")).unwrap();
        let result = target.admit_execution(&facts("rocm 71726434", "gfx90a"));
        assert!(matches!(result, Err(KernelCallError::Invalid { message })
            if message == "triton requires exact device compute capability `gfx942`"));
        let result = target.admit_execution(&facts("rocm 71399004", "gfx942"));
        assert!(matches!(result, Err(KernelCallError::Invalid { message })
            if message == "triton requires a supported AMD target and the HIP 7.17 PJRT FFI platform"));
    }
}
