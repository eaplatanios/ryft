//! XLA custom calls for direct Triton artifacts through the platform runtime.
//!
//! [`TritonCustomCallAdapter`] validates a [`CompiledKernel`] against the logical kernel boundary and delegates its
//! artifact to the adapter enabled by `cuda` or `rocm`. A [`KernelCompilerBinding`](ryft_xla::KernelCompilerBinding)
//! pairing this adapter with the Triton compiler supplies the corresponding runtime for local kernel calls.
//! Handwritten calls and serialized executables require explicit installation of the platform provider.

use std::any::TypeId;

#[cfg(any(feature = "cuda", feature = "rocm"))]
use sha2::{Digest, Sha256};

use ryft_core::CustomCallOperation;
use ryft_kernels::{NoKernelExtension, VerifiedKernel};
use ryft_pjrt::{VERSION as PJRT_VERSION, Value as PjrtValue};
use ryft_xla::{KernelCallError, KernelCustomCallAdapter, KernelExecutionFacts, KernelRuntime, KernelTarget};

#[cfg(feature = "cuda")]
use ryft_core::EffectClass;
#[cfg(any(feature = "cuda", feature = "rocm"))]
use ryft_core::Typed;
#[cfg(feature = "cuda")]
use ryft_cuda::xla::{CUDA_KERNEL_CUSTOM_CALL_TARGET, CudaKernelCustomCallAdapter};
#[cfg(feature = "rocm")]
use ryft_rocm::xla::{ROCM_KERNEL_CUSTOM_CALL_TARGET, RocmKernelCustomCallAdapter};

use crate::kernels::{COMPILER_SCHEMA_VERSION, CUDA_POINTER_ALIGNMENT, CompiledKernel, Target};

#[cfg(any(feature = "cuda", feature = "rocm"))]
use crate::kernels::{Artifact, Compiler};

/// Validates direct Triton output against the logical boundary and delegates concrete artifact execution.
#[derive(Copy, Clone, Debug, Default)]
pub struct TritonCustomCallAdapter;

impl KernelCustomCallAdapter<CompiledKernel> for TritonCustomCallAdapter {
    fn configuration_key(&self) -> Result<Vec<u8>, KernelCallError> {
        // A dual-target compiler and a single-target deployment must agree on the persisted binding identity.
        // Pin both envelope contracts and check the enabled adapters against them at compile time.
        #[cfg(feature = "cuda")]
        const {
            assert!(CudaKernelCustomCallAdapter::ENVELOPE_VERSION == 1);
            assert!(matches!(
                CudaKernelCustomCallAdapter::PAYLOAD_SCHEMA.as_bytes(),
                b"binary image and effective input and output layouts"
            ));
        }
        #[cfg(feature = "rocm")]
        const {
            assert!(RocmKernelCustomCallAdapter::ENVELOPE_VERSION == 1);
        }

        Ok(format!(
            "Triton embedding 1; compiler schema {COMPILER_SCHEMA_VERSION}; CUDA envelope 1 with binary image, \
             effective input and output layouts and {CUDA_POINTER_ALIGNMENT}-byte pointer alignment; \
             ROCm envelope 1; static global pointers",
        )
        .into_bytes())
    }

    #[cfg(not(any(feature = "cuda", feature = "rocm")))]
    fn custom_call(
        &self,
        kernel: &VerifiedKernel<'_>,
        output: &CompiledKernel,
    ) -> Result<CustomCallOperation, KernelCallError> {
        let _ = kernel;
        match *output.artifact() {}
    }

    #[cfg(any(feature = "cuda", feature = "rocm"))]
    fn custom_call(
        &self,
        kernel: &VerifiedKernel<'_>,
        output: &CompiledKernel,
    ) -> Result<CustomCallOperation, KernelCallError> {
        let logical = kernel.definition().operation();
        if output.semantic_key() != kernel.definition().semantic_key()? || !logical.prefetch_types().is_empty() {
            return Err(KernelCallError::Invalid {
                message: "Triton artifact differs from the specialized kernel definition".into(),
            });
        }

        let parameters = logical.parameters();
        let types = output.parameter_types();
        if parameters.len() != types.len()
            || parameters.iter().zip(types).any(|(parameter, expected)| parameter.r#type().as_ref() != expected)
        {
            return Err(KernelCallError::Invalid {
                message: "Triton parameter types differ from the logical kernel boundary".into(),
            });
        }

        let operation = match output.artifact() {
            #[cfg(feature = "cuda")]
            Artifact::Cuda(artifact) => {
                CudaKernelCustomCallAdapter::new(CUDA_KERNEL_CUSTOM_CALL_TARGET, (0..types.len()).collect::<Vec<_>>())
                    .with_row_major_layouts(true)
                    .with_assertions(
                        kernel.definition().body().effects().classes().contains(EffectClass::OrderedAssertion),
                    )
                    .custom_call(kernel, artifact)?
            }
            #[cfg(feature = "rocm")]
            Artifact::Rocm(artifact) => {
                RocmKernelCustomCallAdapter::new(ROCM_KERNEL_CUSTOM_CALL_TARGET).custom_call(kernel, artifact)?
            }
        };

        Ok(operation
            .with_attribute("ryft.triton.schema", i64::from(COMPILER_SCHEMA_VERSION))
            .with_attribute("ryft.triton.configuration", hex::encode(Sha256::digest(output.configuration_key()))))
    }

    #[cfg(any(feature = "cuda", feature = "rocm"))]
    fn accepts_cached_call(&self, kernel: &VerifiedKernel<'_>, call: &CustomCallOperation) -> bool {
        match call.target_name() {
            #[cfg(feature = "cuda")]
            CUDA_KERNEL_CUSTOM_CALL_TARGET => CudaKernelCustomCallAdapter::from_custom_call(kernel, call)
                .is_ok_and(|(_, artifact)| artifact.pointer_alignment() == CUDA_POINTER_ALIGNMENT),
            #[cfg(feature = "rocm")]
            ROCM_KERNEL_CUSTOM_CALL_TARGET => RocmKernelCustomCallAdapter::from_custom_call(kernel, call).is_ok(),
            _ => false,
        }
    }
}

impl KernelTarget for Target {
    fn admit_execution(&self, facts: &KernelExecutionFacts) -> Result<(), KernelCallError> {
        self.validate_backend().map_err(|error| KernelCallError::Invalid { message: error.to_string() })?;
        let capability = match self {
            Target::Cuda { major, minor } => {
                if self.validate().is_err()
                    || !facts.platform_name().eq_ignore_ascii_case("cuda")
                    || !matches!(facts.platform_version(), "cuda 12090" | "cuda 13040")
                    || facts.pjrt_version() != PJRT_VERSION
                    || !facts.has_ffi_extension()
                    || facts.devices().is_empty()
                {
                    return Err(KernelCallError::Invalid {
                        message:
                            "Triton requires a qualified CUDA target and a pinned CUDA 12.9 or 13.4 PJRT FFI platform"
                                .into(),
                    });
                }

                if *major == 11 && facts.platform_version() == "cuda 12090" {
                    return Err(KernelCallError::Invalid {
                        message: "Triton requires the CUDA 13.4 PJRT plugin for compute capability `11.0`".into(),
                    });
                }

                format!("{major}.{minor}")
            }
            Target::Rocm { architecture } => {
                // The pinned StreamExecutor client exposes the runtime major, minor, and patch versions as this decimal
                // encoding. `MakeComputeCapabilityAttributeString` returns `gfx_version()`, excluding `xnack` and
                // `sramecc` suffixes. The HIP launcher checks those ELF feature requirements against device properties.
                let version =
                    facts.platform_version().strip_prefix("rocm ").and_then(|value| value.parse::<u32>().ok());

                if self.validate().is_err()
                    || !facts.platform_name().eq_ignore_ascii_case("rocm")
                    || version.is_none_or(|version| !(71_700_000..71_800_000).contains(&version))
                    || facts.pjrt_version() != PJRT_VERSION
                    || !facts.has_ffi_extension()
                    || facts.devices().is_empty()
                {
                    return Err(KernelCallError::Invalid {
                        message: "Triton requires a supported AMD target and the HIP 7.17 PJRT FFI platform".into(),
                    });
                }

                architecture.clone()
            }
        };

        if !facts.devices().iter().all(|device| {
            let actual = device.attributes().get("compute_capability");
            matches!(actual, Some(PjrtValue::String(value)) if value == &capability)
        }) {
            return Err(KernelCallError::Invalid {
                message: format!("Triton requires exact device compute capability `{capability}`"),
            });
        }

        Ok(())
    }

    fn runtime(&self, extension: TypeId) -> Option<KernelRuntime> {
        if extension != TypeId::of::<NoKernelExtension>() {
            return None;
        }

        // SAFETY: Only this compiler and adapter pair can supply the verified kernel's image and dense buffer ABI.
        // XLA restricts the provider to local lowering, disables capture and owns the streams and buffers through
        // completion. The target checks the pinned runtime and the architecture of every participating device.
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda { .. } => Some(unsafe {
                KernelRuntime::new::<Compiler, TritonCustomCallAdapter>(ryft_cuda::xla::runtime_provider())
            }),
            #[cfg(feature = "rocm")]
            Self::Rocm { .. } => Some(unsafe {
                KernelRuntime::new::<Compiler, TritonCustomCallAdapter>(ryft_rocm::xla::runtime_provider())
            }),
            #[cfg(not(feature = "cuda"))]
            Self::Cuda { .. } => None,
            #[cfg(not(feature = "rocm"))]
            Self::Rocm { .. } => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    #[cfg(any(feature = "cuda", feature = "rocm"))]
    use std::env::var;

    use pretty_assertions::assert_eq;

    #[cfg(feature = "cuda")]
    use hex::encode;

    use ryft_xla::KernelDeviceFacts;

    #[cfg(any(feature = "cuda", feature = "rocm"))]
    use ryft_core::{ArrayType, DataType};
    #[cfg(feature = "cuda")]
    use ryft_core::{CustomCallAttribute, CustomCallInputOutputAlias};
    #[cfg(any(feature = "cuda", feature = "rocm"))]
    use ryft_kernels::{KernelCompiler, KernelSchedule};
    #[cfg(any(feature = "cuda", feature = "rocm"))]
    use ryft_macros::kernel;

    #[cfg(any(feature = "cuda", feature = "rocm"))]
    use crate::kernels::Options;
    #[cfg(feature = "cuda")]
    use crate::kernels::tests::fixture_output;
    #[cfg(any(feature = "cuda", feature = "rocm"))]
    use crate::kernels::tests::native_targets;

    use super::*;

    #[test]
    fn test_target_runtime() {
        let cuda = Target::Cuda { major: 12, minor: 1 };
        let rocm = Target::Rocm { architecture: "gfx942".into() };
        let portable = TypeId::of::<NoKernelExtension>();
        assert_eq!(cuda.runtime(portable).is_some(), cfg!(feature = "cuda"));
        assert_eq!(rocm.runtime(portable).is_some(), cfg!(feature = "rocm"));
        assert!(cuda.runtime(TypeId::of::<()>()).is_none());
        assert!(rocm.runtime(TypeId::of::<()>()).is_none());
    }

    #[cfg(feature = "cuda-13")]
    mod execution {
        use std::env::var;
        use std::num::NonZeroUsize;

        use pretty_assertions::assert_eq;

        use ryft_core::{
            Array, ArrayOperation, ArrayType, CompilationTracer, DataType, Device, DeviceMesh, LogicalMesh, MeshAxis,
            MeshAxisType, StagedFunction, Typed,
        };
        use ryft_kernels::{KernelCallContext, KernelDefinition, KernelSchedule};
        use ryft_macros::kernel;
        use ryft_pjrt::{ClientOptions, GpuClientOptions, GpuMemoryAllocator, GpuPlatform, Value as PjrtValue};
        use ryft_xla::{
            Array as XlaArray, CompilationOptions, FromPjrt, KernelCompilerBinding, Platform, Session, Type, Value,
        };

        use crate::kernels::tests::operation_cases;
        use crate::kernels::{Compiler, Options as TritonOptions, Target};
        use crate::xla::TritonCustomCallAdapter;

        /// Writes a workgroup tile and copies a slice whose elements are assigned to different threads.
        #[kernel(crate = "ryft_kernels", requires = input.shape()[0] == 256)]
        fn read_written_slice(
            #[input(data_type = F32, rank = 1)] input: &Array,
            #[output(data_type = F32, shape = [256])] intermediate: &mut Array,
            #[output(data_type = F32, shape = [128])] output: &mut Array,
        ) {
            intermediate.store(input.load());
            output.store(intermediate.slice([64..192]).load());
        }

        /// Returns a session whose mesh is the first CUDA device, together with the compiler target of that device,
        /// or [`None`] if the environment does not enable these tests.
        fn session() -> Option<(Session, Target)> {
            if var("RYFT_RUN_TRITON_COMPILER_TESTS").ok().as_deref() != Some("1")
                || var("RYFT_TEST_EXECUTION_PLATFORM").ok().as_deref() != Some("cuda-13")
            {
                return None;
            }

            let client = Platform::Cuda
                .client(Some(ClientOptions::GPU(GpuClientOptions {
                    platform: Some(GpuPlatform::CUDA),
                    allocator: GpuMemoryAllocator::CudaAsync { memory_fraction_to_preallocate: None },
                    ..Default::default()
                })))
                .unwrap();
            let device = client.addressable_devices().unwrap().remove(0);
            let PjrtValue::String(capability) = device.attribute("compute_capability").unwrap() else {
                panic!("missing CUDA compute capability")
            };
            let (major, minor) = capability.split_once('.').unwrap();
            let target = Target::Cuda { major: major.parse().unwrap(), minor: minor.parse().unwrap() };
            let mesh = DeviceMesh::new(
                LogicalMesh::new(vec![MeshAxis::new("device", 1, MeshAxisType::Auto).unwrap()]).unwrap(),
                vec![Device::from_pjrt(&device).unwrap()],
            )
            .unwrap();

            Some((Session::builder().client(client).build().unwrap().with_device_mesh(mesh), target))
        }

        /// Compiles a kernel for the device of `session`, executes it and copies its outputs to the host.
        fn execute(
            session: &Session,
            target: &Target,
            schedule: KernelSchedule,
            definition: &KernelDefinition,
            inputs: &[Array],
        ) -> Vec<Array> {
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
                    Ok(inputs[0].context().call_kernel(definition, &inputs)?)
                },
                vec![],
                inputs.iter().map(|input| Type::Array(input.r#type().into_owned())).collect(),
                CompilationOptions::new(session.device_mesh().unwrap().clone()).with_kernel_compiler_binding(binding),
            )
            .unwrap();
            let compiled = staged.lower(session).unwrap().compile(session).unwrap();

            let inputs = inputs
                .iter()
                .map(|input| {
                    let input_type = input.r#type().into_owned();
                    let bytes = input.logical_bytes();
                    Value::Array(XlaArray::from_host_buffer(session, input_type, None, None, bytes).unwrap())
                })
                .collect();
            let outputs = compiled.executable().execute(session, inputs).unwrap();
            outputs
                .iter()
                .map(|output| {
                    let Value::Array(output) = output else { panic!("expected an array output") };
                    output.copy_to_host().unwrap()
                })
                .collect()
        }

        #[test]
        fn test_triton_custom_call_adapter_executes_read_written_slice() {
            let Some((session, target)) = session() else { return };
            let definition = read_written_slice::definition(&ArrayType::new_static(DataType::F32, [256])).unwrap();
            let inputs = [Array::vector((0..256).map(|value| value as f32).collect::<Vec<_>>()).unwrap()];
            let expected = definition.interpret(inputs.to_vec(), 1).unwrap();
            for stages in [1, 2, 3] {
                let schedule = KernelSchedule::default().with_pipeline_stages(NonZeroUsize::new(stages).unwrap());
                assert_eq!(execute(&session, &target, schedule, &definition, &inputs), expected);
            }
        }

        #[test]
        fn test_triton_custom_call_adapter_executes_array_operations() {
            let Some((session, target)) = session() else { return };
            for (operation, definition, inputs) in operation_cases(&target) {
                let expected = definition.interpret(inputs.clone(), 1).unwrap().remove(0);
                let output = execute(&session, &target, KernelSchedule::default(), &definition, &inputs).remove(0);
                if expected.r#type().data_type() != DataType::F32 {
                    assert_eq!(output, expected, "{operation}");
                    continue;
                }

                // Only the logistic function uses an approximate exponential. The target can change NaN payloads.
                let approximate = matches!(operation, ArrayOperation::Logistic(_));
                let output = output.elements::<f32>().unwrap();
                for (output, expected) in output.into_iter().zip(expected.elements::<f32>().unwrap()) {
                    assert!(
                        output.to_bits() == expected.to_bits()
                            || output.is_nan() && expected.is_nan()
                            || approximate && (output - expected).abs() <= 1e-5 * expected.abs(),
                        "{operation}: {output:?} differs from {expected:?}",
                    );
                }
            }
        }
    }

    /// Exercises the native compiler and custom call adapter contracts without requiring a device runtime.
    #[cfg(any(feature = "cuda", feature = "rocm"))]
    #[kernel(crate = "ryft_kernels")]
    fn vector(
        #[input(data_type = F32, rank = 1)] left: &Array,
        #[input(data_type = F32, rank = 1)] right: &Array,
        #[output(data_type = F32, shape = [left.shape()[0]])] output: &mut Array,
    ) {
        output.store(left.load() + right.load());
    }

    #[test]
    fn test_triton_custom_call_adapter_configuration_key() {
        assert_eq!(
            String::from_utf8(TritonCustomCallAdapter.configuration_key().unwrap()).unwrap(),
            format!(
                "Triton embedding 1; compiler schema {COMPILER_SCHEMA_VERSION}; \
                 CUDA envelope 1 with binary image, effective input and output layouts and \
                 16-byte pointer alignment; \
                 ROCm envelope 1; static global pointers",
            ),
        );
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn test_triton_custom_call_adapter_custom_call() {
        let r#type = ArrayType::new_static(DataType::F32, [256]);
        let definition = vector::definition(&r#type, &r#type).unwrap();
        let verified = definition.verify().unwrap();
        let compiled = fixture_output(definition.semantic_key().unwrap(), vec![r#type; 3]);
        let operation = TritonCustomCallAdapter.custom_call(&verified, &compiled).unwrap();
        assert_eq!(operation.target_name(), CUDA_KERNEL_CUSTOM_CALL_TARGET);
        assert!(TritonCustomCallAdapter.accepts_cached_call(&verified, &operation));

        // Earlier versions could cache the same image without its alignment requirement.
        let (adapter, artifact) = CudaKernelCustomCallAdapter::from_custom_call(&verified, &operation).unwrap();
        assert_eq!(artifact.pointer_alignment(), 16);
        let unaligned = adapter.custom_call(&verified, &artifact.with_pointer_alignment(1).unwrap()).unwrap();
        assert!(!TritonCustomCallAdapter.accepts_cached_call(&verified, &unaligned));

        assert_eq!(
            &operation.attributes()[operation.attributes().len() - 2..],
            &[
                ("ryft.triton.schema".to_owned(), CustomCallAttribute::I64(i64::from(COMPILER_SCHEMA_VERSION))),
                (
                    "ryft.triton.configuration".to_owned(),
                    CustomCallAttribute::String(encode(Sha256::digest(compiled.configuration_key()))),
                ),
            ],
        );

        let changed = fixture_output("different kernel".into(), compiled.parameter_types().to_vec());
        assert!(matches!(
            TritonCustomCallAdapter.custom_call(&verified, &changed),
            Err(KernelCallError::Invalid { message })
                if message == "Triton artifact differs from the specialized kernel definition",
        ));

        // A matching semantic key still requires every pointer to have the expected logical type.
        let mismatched =
            fixture_output(definition.semantic_key().unwrap(), vec![ArrayType::new_static(DataType::F32, [257]); 3]);
        assert!(matches!(
            TritonCustomCallAdapter.custom_call(&verified, &mismatched),
            Err(KernelCallError::Invalid { message })
                if message == "Triton parameter types differ from the logical kernel boundary",
        ));
    }

    #[cfg(any(feature = "cuda", feature = "rocm"))]
    #[test]
    fn test_triton_custom_call_adapter_custom_call_native() {
        if var("RYFT_RUN_TRITON_COMPILER_TESTS").ok().as_deref() != Some("1") {
            return;
        }

        let compiler = Compiler::new();
        let r#type = ArrayType::new_static(DataType::F32, [256]);
        let definition = vector::definition(&r#type, &r#type).unwrap();
        let verified = definition.verify().unwrap();

        for target in native_targets() {
            let compiled =
                compiler.compile(&verified, &target, &Options::default(), &KernelSchedule::default()).unwrap();
            let operation = TritonCustomCallAdapter.custom_call(&verified, &compiled).unwrap();
            assert!(TritonCustomCallAdapter.accepts_cached_call(&verified, &operation));
            match compiled.artifact() {
                #[cfg(feature = "cuda")]
                Artifact::Cuda(_) => {
                    assert!(matches!(target, Target::Cuda { .. }));
                    CudaKernelCustomCallAdapter::from_custom_call(&verified, &operation).unwrap();
                }
                #[cfg(feature = "rocm")]
                Artifact::Rocm(_) => {
                    assert!(matches!(target, Target::Rocm { .. }));
                    assert_eq!(operation.target_name(), ROCM_KERNEL_CUSTOM_CALL_TARGET);
                    RocmKernelCustomCallAdapter::from_custom_call(&verified, &operation).unwrap();
                }
            }
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn test_triton_custom_call_adapter_custom_call_typed_windows() {
        if var("RYFT_RUN_TRITON_COMPILER_TESTS").ok().as_deref() != Some("1") {
            return;
        }

        /// Only the selected row is overwritten. The cache must bind the same pointer as input and output.
        #[kernel(crate = "ryft_kernels")]
        fn update(
            #[input(data_type = I32, rank = 0)] row: &Array,
            #[input(data_type = I32, rank = 1)] values: &Array,
            #[inout(data_type = I32, rank = 2)] cache: &mut Array,
        ) {
            let destination = cache.dynamic_index(0, row.load()).tiles([4]);
            let source = values.tiles([4]).pad(0);
            destination.store([0i32], source.load([0i32]));
            destination.store([1i32], source.load([1i32]));
        }

        /// The two `BF16` inputs and `F32` output must preserve their distinct logical types in physical order.
        #[kernel(crate = "ryft_kernels")]
        fn product(
            #[input(data_type = BF16, rank = 2)] left: &Array,
            #[input(data_type = BF16, rank = 2)] right: &Array,
            #[output(data_type = F32, shape = [left.shape()[0], right.shape()[1]])] result: &mut Array,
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

    #[test]
    fn test_target_admit_execution() {
        let facts = |platform_version: &str, capability: &str, has_ffi_extension: bool| {
            KernelExecutionFacts::new(
                "CUDA",
                platform_version,
                PJRT_VERSION,
                has_ffi_extension,
                BTreeMap::new(),
                vec![KernelDeviceFacts::new(
                    "NVIDIA GPU",
                    BTreeMap::from([("compute_capability".into(), PjrtValue::String(capability.into()))]),
                )],
            )
        };

        if !cfg!(feature = "cuda") {
            let target = Target::Cuda { major: 10, minor: 0 };
            assert!(matches!(target.admit_execution(&facts("cuda 13040", "10.0", true)),
                Err(KernelCallError::Invalid { message })
                    if message == "Triton compiler is unavailable: CUDA artifacts require the `cuda` feature \
                                   of `ryft-triton`"));
            return;
        }

        for (major, minor) in [(8, 0), (9, 0), (10, 0), (10, 3), (12, 0), (12, 1)] {
            let target = Target::Cuda { major, minor };
            for version in ["cuda 12090", "cuda 13040"] {
                target.admit_execution(&facts(version, &format!("{major}.{minor}"), true)).unwrap();
            }
        }

        let target = Target::Cuda { major: 11, minor: 0 };
        target.admit_execution(&facts("cuda 13040", "11.0", true)).unwrap();
        assert!(matches!(target.admit_execution(&facts("cuda 12090", "11.0", true)),
            Err(KernelCallError::Invalid { message })
                if message == "Triton requires the CUDA 13.4 PJRT plugin for compute capability `11.0`"));

        let target = Target::Cuda { major: 10, minor: 0 };
        let result = target.admit_execution(&facts("cuda 13040", "10.1", true));
        assert!(matches!(result, Err(KernelCallError::Invalid { message })
            if message == "Triton requires exact device compute capability `10.0`"));

        for (minor, version, ffi) in
            [(1, "cuda 13040", true), (0, "cuda 13040", false), (0, "cuda 13020", true), (0, "cuda 12080", true)]
        {
            let target = Target::Cuda { major: 10, minor };
            assert!(matches!(
                target.admit_execution(&facts(version, &format!("10.{minor}"), ffi)),
                Err(KernelCallError::Invalid { message })
                    if message == "Triton requires a qualified CUDA target and a pinned CUDA 12.9 or 13.4 \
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
                PJRT_VERSION,
                true,
                BTreeMap::new(),
                vec![KernelDeviceFacts::new(
                    "AMD Instinct MI300X",
                    BTreeMap::from([("compute_capability".into(), PjrtValue::String(architecture.into()))]),
                )],
            )
        };

        let target = Target::Rocm { architecture: "gfx942".into() };
        if !cfg!(feature = "rocm") {
            assert!(matches!(target.admit_execution(&facts("rocm 71726434", "gfx942")),
                Err(KernelCallError::Invalid { message })
                    if message == "Triton compiler is unavailable: ROCm artifacts require the `rocm` feature \
                                   of `ryft-triton`"));
            return;
        }

        target.admit_execution(&facts("rocm 71726434", "gfx942")).unwrap();

        let result = target.admit_execution(&facts("rocm 71726434", "gfx90a"));
        assert!(matches!(result, Err(KernelCallError::Invalid { message })
            if message == "Triton requires exact device compute capability `gfx942`"));

        let result = target.admit_execution(&facts("rocm 71399004", "gfx942"));
        assert!(matches!(result, Err(KernelCallError::Invalid { message })
            if message == "Triton requires a supported AMD target and the HIP 7.17 PJRT FFI platform"));
    }
}
