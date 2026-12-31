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

    #[cfg(feature = "rocm-10")]
    mod rocm_execution {
        use pretty_assertions::assert_eq;

        use ryft_core::{Array, Device, DeviceMesh, LogicalMesh, MeshAxis, MeshAxisType, Typed};
        use ryft_kernels::{KernelCompilerConfiguration, KernelSchedule};
        use ryft_macros::kernel;
        use ryft_pjrt::Value as PjrtValue;
        use ryft_rocm::xla::runtime_provider;
        use ryft_xla::{
            Array as XlaArray, CompilationOptions, CompiledKernel, CompiledKernelError, FromPjrt,
            KernelCompilerBinding, Platform, RuntimeExtensions, Session,
        };

        use crate::kernels::{Compiler, Options as TritonOptions, Target};
        use crate::xla::TritonCustomCallAdapter;

        /// Adds tiles of 256 elements, of which the last one can be partial.
        #[kernel(crate = "ryft_kernels", requires = left.shape()[0] == right.shape()[0])]
        fn tiled_sum(
            #[input(data_type = F32, rank = 1)] left: &Array,
            #[input(data_type = F32, rank = 1)] right: &Array,
            #[output(data_type = F32, shape = [left.shape()[0]], tile = [256], boundary = masked)] output: &mut Array,
        ) {
            let [block] = output.tile_index();
            let left_tiles = left.tiles([256]).pad(0.0);
            let right_tiles = right.tiles([256]).pad(0.0);
            output.store(left_tiles.load([block]) + right_tiles.load([block]));
        }

        #[test]
        #[ignore = "requires an AMD GPU and the ROCm 10 PJRT plugin, with XLA command buffers disabled"]
        fn test_triton_custom_call_adapter_executes_reloaded_kernels_rocm() {
            assert_eq!(std::env::var("XLA_FLAGS").as_deref(), Ok("--xla_gpu_enable_command_buffer="));
            let client = Platform::Rocm.client(None).unwrap();
            let device = client.addressable_devices().unwrap().remove(0);
            let PjrtValue::String(architecture) = device.attribute("compute_capability").unwrap() else {
                panic!("missing ROCm architecture")
            };
            let mesh = DeviceMesh::new(
                LogicalMesh::new(vec![MeshAxis::new("device", 1, MeshAxisType::Auto).unwrap()]).unwrap(),
                vec![Device::from_pjrt(&device).unwrap()],
            )
            .unwrap();

            let (options, schedule) = (TritonOptions::default(), KernelSchedule::default());
            let binding = |compiler, architecture: &str| {
                let target = Target::Rocm { architecture: architecture.into() };
                KernelCompilerBinding::new(compiler, target, options.clone(), schedule, TritonCustomCallAdapter, 1024)
                    .unwrap()
            };
            let target = Target::Rocm { architecture: architecture.clone() };
            let configuration = Compiler::new().configuration_key(&target, &options, &schedule).unwrap();
            let deployment = binding(Compiler::from_configuration(&configuration).unwrap(), &architecture);
            let other = if architecture == "gfx942" { "gfx90a" } else { "gfx942" };

            let left = Array::vector((0..1003).map(|index| index as f32).collect()).unwrap();
            let right = Array::vector((0..1003).map(|index| (index % 7) as f32 - 3.0).collect()).unwrap();
            let expected = (0..1003).map(|index| index as f32 + (index % 7) as f32 - 3.0).collect();
            let expected = Array::vector(expected).unwrap();
            let definition = tiled_sum::definition(&left.r#type(), &right.r#type()).unwrap();
            let session = Session::builder().client(client).build().unwrap();
            let compilation = CompilationOptions::new(mesh.clone())
                .with_kernel_compiler_binding(binding(Compiler::new(), &architecture));
            let bytes = session.compile_kernel(&definition, compilation, 1024).unwrap().serialize().unwrap();

            // SAFETY: The new session only runs the kernel that this test compiled, whose adapter describes its
            // buffers. The process uses one HIP runtime, never captures graphs and awaits the execution.
            let provider = unsafe { runtime_provider() };
            let extensions = RuntimeExtensions::new().with_provider(provider).unwrap();
            let runtime = Session::builder().client(client).runtime_extensions(extensions).build().unwrap();
            let restored = CompiledKernel::deserialize(&bytes, 1024).unwrap();
            assert!(matches!(
                runtime.load_kernel(&restored, &binding(Compiler::new(), other), &mesh),
                Err(CompiledKernelError::Invalid { message })
                    if message == "compiler binding configuration mismatch",
            ));

            let loaded = runtime.load_kernel(&restored, &deployment, &mesh).unwrap();
            let runtime = runtime.with_device_mesh(mesh);
            let inputs = [left, right].map(|input| {
                let input_type = input.r#type().into_owned();
                XlaArray::from_host_buffer(&runtime, input_type, None, None, input.logical_bytes()).unwrap()
            });
            let outputs = loaded.execute(inputs.to_vec()).unwrap();
            assert_eq!(outputs.len(), 1);
            assert_eq!(outputs[0].copy_to_host().unwrap(), expected);
        }
    }

    #[cfg(feature = "cuda-13")]
    mod execution {
        use std::env::var;
        use std::num::NonZeroUsize;

        use pretty_assertions::assert_eq;

        use ryft_core::{
            Array, ArrayElement, ArrayOperation, ArrayType, CompilationTracer, DataType, Device, DeviceMesh,
            DotInputPrecision, LogicalMesh, MeshAxis, MeshAxisType, StagedFunction, Typed, f16,
        };
        use ryft_cuda::xla::runtime_provider;
        use ryft_kernels::{KernelCallContext, KernelCompilerConfiguration, KernelDefinition, KernelSchedule};
        use ryft_macros::kernel;
        use ryft_pjrt::{ClientOptions, GpuClientOptions, GpuMemoryAllocator, GpuPlatform, Value as PjrtValue};
        use ryft_xla::{
            Array as XlaArray, CompilationOptions, CompiledKernel, CompiledKernelError, FromPjrt,
            KernelCompilerBinding, Platform, RuntimeExtensions, Session, Type, Value,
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

        /// Adds tiles of 256 elements, of which the last one can be partial.
        #[kernel(crate = "ryft_kernels", requires = left.shape()[0] == right.shape()[0])]
        fn tiled_sum(
            #[input(data_type = F32, rank = 1)] left: &Array,
            #[input(data_type = F32, rank = 1)] right: &Array,
            #[output(data_type = F32, shape = [left.shape()[0]], tile = [256], boundary = masked)] output: &mut Array,
        ) {
            let [block] = output.tile_index();
            let left_tiles = left.tiles([256]).pad(0.0);
            let right_tiles = right.tiles([256]).pad(0.0);
            output.store(left_tiles.load([block]) + right_tiles.load([block]));
        }

        /// Multiplies one masked `F16` tile, whose rows, columns and contraction can all be partial.
        #[kernel(crate = "ryft_kernels", grid(i = 1, j = 1))]
        fn half_precision_product(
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

        #[test]
        fn test_triton_custom_call_adapter_executes_tiles() {
            /// Accumulates tiled products in a loop with partial tiles on every axis.
            #[kernel(crate = "ryft_kernels", requires = left.shape()[1] == right.shape()[0])]
            fn product(
                #[input(data_type = F32, rank = 2)] left: &Array,
                #[input(data_type = F32, rank = 2)] right: &Array,
                #[output(
                    data_type = F32,
                    shape = [left.shape()[0], right.shape()[1]],
                    tile = [32, 32],
                    boundary = masked,
                )]
                output: &mut Array,
            ) {
                let [row, column] = output.tile_index();
                let left_tiles = left.tiles([32, 32]).pad(0.0);
                let right_tiles = right.tiles([32, 32]).pad(0.0);
                let mut accumulator = zeros::<f32>([32, 32]);
                for depth in 0..left.shape()[1].div_ceil(32) {
                    accumulator += left_tiles.load([row, depth]).dot(right_tiles.load([depth, column]));
                }
                output.store(accumulator);
            }

            /// Copies the input into aligned scratch storage asynchronously and waits before reading the copy.
            #[kernel(crate = "ryft_kernels")]
            fn asynchronous_copy(
                #[input(data_type = F32, rank = 1)] input: &Array,
                #[output(data_type = F32, shape = [input.shape()[0]])] output: &mut Array,
            ) {
                let staging = scratch_aligned::<f32>([input.shape()[0]], 16);
                let token = input.copy_to(staging);
                token.wait();
                output.store(staging.load());
            }

            /// Multiplies whole matrices without rounding the inputs to a narrower format first.
            #[kernel(crate = "ryft_kernels")]
            fn highest_precision(
                #[input(data_type = F32, rank = 2)] left: &Array,
                #[input(data_type = F32, rank = 2)] right: &Array,
                #[output(data_type = F32, shape = [left.shape()[0], right.shape()[1]])] output: &mut Array,
            ) {
                output.store(left.load().dot(right.load(), precision = DotInputPrecision::Highest));
            }

            let Some((session, target)) = session() else { return };
            let check = |definition: &KernelDefinition, inputs: &[Array], expected: Array| {
                let expected = vec![expected];
                assert_eq!(definition.interpret(inputs.to_vec(), 1024), Ok(expected.clone()));
                assert_eq!(execute(&session, &target, KernelSchedule::default(), definition, inputs), expected);
            };

            // The extents surround the warp and tile boundaries.
            for extent in [1, 31, 32, 33, 255, 256, 257, 1003] {
                let left = (0..extent).map(|index| ((index * 17) % 37) as f32 - 18.0).collect::<Vec<_>>();
                let right = (0..extent).map(|index| ((index * 13 + 5) % 29) as f32 - 14.0).collect::<Vec<_>>();
                let sum = left.iter().zip(&right).map(|(left, right)| left + right).collect::<Vec<_>>();
                let inputs = [Array::vector(left).unwrap(), Array::vector(right).unwrap()];
                let definition = tiled_sum::definition(&inputs[0].r#type(), &inputs[1].r#type()).unwrap();
                check(&definition, &inputs, Array::vector(sum).unwrap());
            }

            // Batching adds a leading axis to every parameter.
            let vector = ArrayType::new_static(DataType::F32, [300]);
            let definition = tiled_sum::definition(&vector, &vector).unwrap();
            let definition = definition.batched(2, &[Some(0), Some(0), Some(0)], 1024).unwrap();
            let left = (0..600).map(|index| index as f32).collect::<Vec<_>>();
            let right = (0..600).map(|index| (index % 7) as f32 - 3.0).collect::<Vec<_>>();
            let sum = left.iter().zip(&right).map(|(left, right)| left + right).collect::<Vec<_>>();
            let inputs = [Array::matrix(2, 300, left).unwrap(), Array::matrix(2, 300, right).unwrap()];
            check(&definition, &inputs, Array::matrix(2, 300, sum).unwrap());

            // Each of the three entries in the last contraction tile contributes a distinct weight.
            let left = (0..33 * 35).map(|index| (1 + index / 35) as f32).collect::<Vec<_>>();
            let right = (0..35 * 34)
                .map(|index| (index % 34 + 1) as f32 * if index / 34 < 32 { 1.0 } else { (index / 34 - 30) as f32 })
                .collect::<Vec<_>>();
            let expected = (0..33 * 34).map(|index| (41 * (index / 34 + 1) * (index % 34 + 1)) as f32).collect();
            let inputs = [Array::matrix(33, 35, left).unwrap(), Array::matrix(35, 34, right).unwrap()];
            let definition = product::definition(&inputs[0].r#type(), &inputs[1].r#type()).unwrap();
            check(&definition, &inputs, Array::matrix(33, 34, expected).unwrap());

            let input = Array::vector((0..67).map(|index| index as f32 - 20.0).collect::<Vec<_>>()).unwrap();
            let definition = asynchronous_copy::definition(&input.r#type()).unwrap();
            check(&definition, &[input.clone()], input);

            // Both factors round to one in TF32.
            let (left, right) = (1.0f32 + 1.0 / 4096.0, 1.0f32 + 1.0 / 8192.0);
            let inputs =
                [Array::matrix(32, 1, vec![left; 32]).unwrap(), Array::matrix(1, 32, vec![right; 32]).unwrap()];
            let definition = highest_precision::definition(&inputs[0].r#type(), &inputs[1].r#type()).unwrap();
            assert_ne!(left * right, 1.0);
            check(&definition, &inputs, Array::matrix(32, 32, vec![left * right; 32 * 32]).unwrap());
        }

        #[test]
        fn test_triton_custom_call_adapter_executes_updates() {
            /// Eight programs update the same window. The mask skips its first element and the window clips the last
            /// two additions.
            #[kernel(crate = "ryft_kernels", grid(i = 8))]
            fn masked_addition<T: ArrayElement>(
                #[input(data_type = T, rank = 1)] values: &Array,
                #[inout(data_type = T, rank = 1, block = [5], index = [0], boundary = masked)] total: &mut Array,
            ) {
                total.atomic_accumulate_where(values.load(), iota::<u32>(5) > 0u32);
            }

            /// Replaces one row of `cache` in two tiles, of which the second is clipped at the end of the row.
            #[kernel(crate = "ryft_kernels")]
            fn replace_row(
                #[input(data_type = I64, rank = 0)] row: &Array,
                #[input(data_type = I64, rank = 1)] values: &Array,
                #[inout(data_type = I64, rank = 2)] cache: &mut Array,
            ) {
                let destination = cache.dynamic_index(0, row.load()).tiles([4]);
                let source = values.tiles([4]).pad(0);
                destination.store([0i32], source.load([0i32]));
                destination.store([1i32], source.load([1i32]));
            }

            /// Replaces negative elements with zero in place and returns the replaced elements.
            #[kernel(crate = "ryft_kernels", grid(i = values.shape()[0].div_ceil(128)))]
            fn extract_negatives(
                #[inout(data_type = F32, rank = 1, block = [128], index = [i])] values: &mut Array,
                #[output(data_type = F32, shape = [values.shape()[0]], block = [128], index = [i])]
                negatives: &mut Array,
            ) {
                let value = values.load();
                negatives.store(values.swap_where(zeros::<f32>([128]), value < 0.0f32, 0.0));
            }

            let Some((session, target)) = session() else { return };
            let check = |definition: &KernelDefinition, inputs: &[Array], expected: &[Array]| {
                assert_eq!(definition.interpret(inputs.to_vec(), 1024).as_deref(), Ok(expected));
                assert_eq!(execute(&session, &target, KernelSchedule::default(), definition, inputs), expected);
            };

            // Preserve the masked negative zero and accumulate even the smallest subnormal exactly.
            let values = Array::vector(vec![4.0, f32::from_bits(1), 1.0, 2.0, 3.0]).unwrap();
            let total = Array::vector(vec![-0.0f32, 0.0, -8.0]).unwrap();
            let definition = masked_addition::definition::<f32>(&values.r#type(), &total.r#type()).unwrap();
            let expected = Array::vector(vec![-0.0, f32::from_bits(8), 0.0]).unwrap();
            check(&definition, &[values, total], &[expected]);

            // Every addition to the second element carries into its upper 32 bits.
            let values = Array::vector(vec![4i64, i64::from(u32::MAX), 1, 2, 3]).unwrap();
            let total = Array::vector(vec![i64::MIN, 1, -8]).unwrap();
            let definition = masked_addition::definition::<i64>(&values.r#type(), &total.r#type()).unwrap();
            let expected = Array::vector(vec![i64::MIN, 1 + 8 * i64::from(u32::MAX), 0]).unwrap();
            check(&definition, &[values, total], &[expected]);

            // Keeping only the lower 32 bits of the last two row indices would select the first row.
            let replacement = (1..7i64).map(|value| (value << 40) + value).collect::<Vec<_>>();
            let original = (0..18i64).map(|value| value - (1 << 33)).collect::<Vec<_>>();
            for (row, selected) in [(i64::MIN, 0), (-2, 1), (1 << 32, 2), (i64::MAX - i64::from(u32::MAX), 2)] {
                let mut expected = original.clone();
                expected[6 * selected..6 * (selected + 1)].copy_from_slice(&replacement);
                let inputs = [
                    Array::scalar(row).unwrap(),
                    Array::vector(replacement.clone()).unwrap(),
                    Array::matrix(3, 6, original.clone()).unwrap(),
                ];
                let [row, values, cache] = inputs.each_ref().map(|input| input.r#type());
                let definition = replace_row::definition(&row, &values, &cache).unwrap();
                check(&definition, &inputs, &[Array::matrix(3, 6, expected).unwrap()]);
            }

            let definition = extract_negatives::definition(&ArrayType::new_static(DataType::F32, [256])).unwrap();
            for values in
                [(0..256).map(|index| (index % 9) as f32 - 4.0).collect::<Vec<_>>(), vec![-2.0; 256], vec![3.0; 256]]
            {
                let kept = values.iter().map(|value| f32::max(*value, 0.0)).collect::<Vec<_>>();
                let negatives = values.iter().map(|value| f32::min(*value, 0.0)).collect::<Vec<_>>();
                let expected = [Array::vector(kept).unwrap(), Array::vector(negatives).unwrap()];
                check(&definition, &[Array::vector(values).unwrap()], &expected);
            }
        }

        #[test]
        fn test_triton_custom_call_adapter_executes_reductions() {
            /// The first row selects the sum and the all-negative second row selects its maximum. Only the explicit
            /// fill participates in the reduction. The additional physical padding must never win the maximum.
            #[kernel(crate = "ryft_kernels", grid(i = 1))]
            fn padded_reductions(
                #[input(data_type = F16, rank = 2, block = [2, 3], index = [i, 0], boundary = masked)] input: &Array,
                #[output(data_type = F16, shape = [2])] output: &mut Array,
            ) {
                let values = ((input.load_or(-1.0) as f32) + 0.5) as f16;
                let maximum = values.reduce_max([1]);
                output.store(select(maximum > zeros::<f16>([2]), values.sum([1]), maximum));
            }

            /// Sums the exponentials of the elements that are not positive in `F64` and rounds the result to `F32`.
            #[kernel(crate = "ryft_kernels")]
            fn non_positive_exp_sum(
                #[input(data_type = F32, rank = 1)] input: &Array,
                #[output(data_type = F32, shape = [])] output: &mut Array,
            ) {
                let value = input.load();
                let exponentials = select(value <= 0.0f32, value.exp(), zeros::<f32>([input.shape()[0]]));
                output.store((exponentials as f64).reduce_sum([0]) as f32);
            }

            let Some((session, target)) = session() else { return };
            let input = Array::matrix(2, 2, [2048.0, 2.0, -2.0, -3.0].map(f16::from_f32).to_vec()).unwrap();
            let definition = padded_reductions::definition(&input.r#type()).unwrap();
            let expected = vec![Array::vector([2050.0, -0.5].map(f16::from_f32).to_vec()).unwrap()];
            assert_eq!(definition.interpret(vec![input.clone()], 1024), Ok(expected.clone()));
            assert_eq!(execute(&session, &target, KernelSchedule::default(), &definition, &[input]), expected);

            for (values, expected, tolerance) in [
                (vec![0.0f32, 1.5, f32::NEG_INFINITY, -0.0, 2.0], 2.0f32, 0.0),
                // Both small addends together change the final rounded sum.
                (vec![0.0, -17.0, -17.0], 1.0f32.next_up(), 0.0),
                // Allow four relative epsilons for the exponential approximation and the final rounding.
                (
                    vec![f32::NAN, -1.0, f32::INFINITY, -2.0, -0.0, 3.0, f32::NEG_INFINITY, 0.0],
                    (2.0 + (-1.0f64).exp() + (-2.0f64).exp()) as f32,
                    4.0 * f32::EPSILON,
                ),
            ] {
                let input = Array::vector(values).unwrap();
                let definition = non_positive_exp_sum::definition(&input.r#type()).unwrap();
                let output = execute(&session, &target, KernelSchedule::default(), &definition, &[input]).remove(0);
                let output = output.elements::<f32>().unwrap()[0];
                assert!((output - expected).abs() <= tolerance * expected, "{output} differs from {expected}");
            }
        }

        #[test]
        fn test_triton_custom_call_adapter_executes_reloaded_kernels() {
            let Some((session, target)) = session() else { return };
            let mesh = session.device_mesh().unwrap().clone();
            let options = TritonOptions::default();
            let schedule = KernelSchedule::default();
            let binding = |compiler, target| {
                KernelCompilerBinding::new(compiler, target, options.clone(), schedule, TritonCustomCallAdapter, 1024)
                    .unwrap()
            };

            // The restored compiler carries only the recorded configuration and cannot compile new kernels.
            let configuration = Compiler::new().configuration_key(&target, &options, &schedule).unwrap();
            let deployment = binding(Compiler::from_configuration(&configuration).unwrap(), target.clone());
            let other = match &target {
                Target::Cuda { major: 8, .. } => Target::Cuda { major: 12, minor: 1 },
                _ => Target::Cuda { major: 8, minor: 0 },
            };
            let mismatched = binding(Compiler::new(), other);

            // SAFETY: The new sessions only run the kernels that this test compiles, whose adapter describes their
            // buffers. The test never captures graphs and awaits every execution.
            let provider = unsafe { runtime_provider() };
            let extensions = RuntimeExtensions::new().with_provider(provider).unwrap();

            // The product includes 2049, which `F32` represents exactly and `F16` rounds to 2048. Every term is an
            // integer, so the result does not depend on the order of the additions.
            let mut left = vec![f16::ZERO; 3 * 17];
            left[0] = f16::from_f32(2048.0);
            left[16] = f16::ONE;
            left[17 + 8] = f16::NEG_ONE;
            left[34 + 16] = f16::from_f32(3.0);
            let right = (0..17 * 13).map(|index| f16::from_f32((index % 13 + 1) as f32)).collect::<Vec<_>>();
            let expected = [2049.0f32, -1.0, 3.0]
                .into_iter()
                .flat_map(|scale| (1..=13).map(move |column| scale * column as f32))
                .collect::<Vec<_>>();
            let product_inputs = vec![Array::matrix(3, 17, left).unwrap(), Array::matrix(17, 13, right).unwrap()];
            let product =
                half_precision_product::definition(&product_inputs[0].r#type(), &product_inputs[1].r#type()).unwrap();
            let product_expected = Array::matrix(3, 13, expected).unwrap();

            let values = Array::vector((0..300).map(|index| index as f32).collect::<Vec<_>>()).unwrap();
            let sum = tiled_sum::definition(&values.r#type(), &values.r#type()).unwrap();
            let sum_expected = Array::vector((0..300).map(|index| 2.0 * index as f32).collect::<Vec<_>>()).unwrap();

            for (definition, inputs, expected) in
                [(product, product_inputs, product_expected), (sum, vec![values.clone(), values], sum_expected)]
            {
                assert_eq!(definition.interpret(inputs.clone(), 1024), Ok(vec![expected.clone()]));
                let options = CompilationOptions::new(mesh.clone())
                    .with_kernel_compiler_binding(binding(Compiler::new(), target.clone()));
                let bytes = session.compile_kernel(&definition, options, 1024).unwrap().serialize().unwrap();

                let restored = CompiledKernel::deserialize(&bytes, 1024).unwrap();
                let runtime = Session::builder().client(session.client()).runtime_extensions(extensions.clone());
                let runtime = runtime.build().unwrap();
                assert!(matches!(
                    runtime.load_kernel(&restored, &mismatched, &mesh),
                    Err(CompiledKernelError::Invalid { message })
                        if message == "compiler binding configuration mismatch",
                ));

                let loaded = runtime.load_kernel(&restored, &deployment, &mesh).unwrap();
                let runtime = runtime.with_device_mesh(mesh.clone());
                let arrays = inputs.iter().map(|input| {
                    let input_type = input.r#type().into_owned();
                    XlaArray::from_host_buffer(&runtime, input_type, None, None, input.logical_bytes()).unwrap()
                });
                let arrays = arrays.collect::<Vec<_>>();
                for _ in 0..2 {
                    let outputs = loaded.execute(arrays.clone()).unwrap();
                    assert_eq!(outputs.len(), 1);
                    assert_eq!(outputs[0].copy_to_host().unwrap(), expected);
                }

                // Repeated calls leave the inputs unchanged.
                for (array, input) in arrays.iter().zip(&inputs) {
                    assert_eq!(&array.copy_to_host().unwrap(), input);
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
