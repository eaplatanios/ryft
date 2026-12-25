//! XLA custom calls for binary Mosaic GPU compiler inputs handled by the native PJRT runtime.
//!
//! [`MosaicGpuCustomCallAdapter`] validates the [`CompiledKernel`] against the [`VerifiedKernel`] and builds a custom
//! call with dense row-major buffers. The native `mosaic_gpu_v2` handler owns compilation, resource serialization,
//! caching and execution. [`Target`] checks the live device facts before execution.
//!
//! The pinned CUDA platform must support the [declared PTX ISA](Target::with_ptx_version), if any. The native
//! compilation provider checks the actual PTX compiler and LLVM support before selecting their common PTX ISA. Native
//! compilation and loading remain responsible for driver compatibility because PJRT does not expose those provider or
//! driver versions here. The `10.1` target spelling is restricted to the pinned CUDA 12.9 runtime, and `11.0` requires
//! the pinned CUDA 13.4 runtime and PTX 9.0. The target must match the exact compute capability of every selected
//! device. Shared memory budgets above 48 KiB require each device to report sufficient capacity through PJRT's
//! `shared_memory_per_block_optin` attribute.
//!
//! [`GpuOperation`] converts to and from the erased [`KernelExtension`](ryft_xla::KernelExtension) carrier.
//! Stage kernels that use GPU extensions with [`call_kernel`](ryft_kernels::KernelCallContext::call_kernel) and compile
//! them with a binding created by [`new_with_extensions`](ryft_xla::KernelCompilerBinding::new_with_extensions)
//! for that family.
//!
//! Use [`stage_peer_kernel`](ryft_xla::KernelStagingContext::stage_peer_kernel) inside a manual
//! [`shard_map`](ryft_core::shard_map()) for a portable [`PeerKernel`](ryft_kernels::PeerKernel). XLA materializes peer
//! inputs before the local custom call and routes peer outputs afterward. This keeps the native buffer ABI unchanged
//! and makes remote consumers visible to XLA's buffer assignment. The native collective barrier precedes the launch,
//! so it cannot guarantee that local storage remains live through the last remote read.

use sha2::{Digest, Sha256};

use ryft_core::{CustomCallOperation, EffectClass, ProgramError};
use ryft_kernels::{KernelExtension, VerifiedKernel};
use ryft_pjrt::{VERSION as PJRT_VERSION, Value as PjrtValue};
use ryft_xla::{
    KernelCallError, KernelCallOperationExtension, KernelCustomCallAdapter, KernelExecutionFacts,
    KernelExtension as XlaKernelExtension, KernelTarget,
};
use ryft_xla_sys::mlir::dialects::mosaic::gpu::{
    MOSAIC_GPU_FFI_TARGET, MOSAIC_GPU_RESOURCE_SCHEMA_VERSION, MOSAIC_GPU_SERDE_VERSION,
};

use crate::kernels::gpu::{CompiledKernel, DEFAULT_SHARED_MEMORY_BYTES, GpuOperation, Target};

/// Adapts checked Mosaic GPU source using the pinned native schemas for binary sources and resources.
#[derive(Copy, Clone, Debug, Default)]
pub struct MosaicGpuCustomCallAdapter;

impl<Extension: KernelExtension> KernelCustomCallAdapter<CompiledKernel, Extension> for MosaicGpuCustomCallAdapter {
    fn configuration_key(&self) -> Result<Vec<u8>, KernelCallError> {
        Ok(format!(
            "Mosaic GPU embedding 1; target {MOSAIC_GPU_FFI_TARGET}; source {MOSAIC_GPU_SERDE_VERSION}; \
             resources {MOSAIC_GPU_RESOURCE_SCHEMA_VERSION}; inputs then optional assertion token then outputs then \
             optional assertion token; row-major; no collectives; no custom barrier"
        )
        .into_bytes())
    }

    fn custom_call(
        &self,
        kernel: &VerifiedKernel<'_, Extension>,
        compiled: &CompiledKernel,
    ) -> Result<CustomCallOperation, KernelCallError> {
        let logical = kernel.definition().operation();
        if !logical.prefetch_types().is_empty() {
            return Err(KernelCallError::Invalid {
                message: "Mosaic GPU requires scalar prefetch specialization before custom call construction"
                    .to_owned(),
            });
        }

        let input_types = logical.parameter_input_types().cloned().collect::<Vec<_>>();
        let output_types = logical.parameter_output_types().cloned().collect::<Vec<_>>();
        let has_assertion = kernel.definition().body().effects().classes().contains(EffectClass::OrderedAssertion);

        // The ordered assertion token occupies one input slot before the array outputs. Check the compiler's
        // slot mapping independently because the adapter accepts previously compiled artifacts.
        let output_offset = input_types.len() + usize::from(has_assertion);
        let parameter_slots = logical.parameter_slots().map(|(input, output)| match output {
            Some(index) => output_offset + index,
            None => input.unwrap(),
        });

        if compiled.buffer_types().iter().ne(input_types.iter().chain(&output_types))
            || compiled.parameter_slots().iter().copied().ne(parameter_slots)
        {
            return Err(KernelCallError::Invalid {
                message: "Mosaic GPU host buffer ABI differs from the logical kernel boundary".to_owned(),
            });
        }

        logical.validate_dense_row_major_buffers("Mosaic GPU")?;

        if !compiled.matches(kernel)? {
            return Err(KernelCallError::Invalid {
                message: "Mosaic GPU source differs from the verified kernel definition".to_owned(),
            });
        }

        if compiled.module().is_empty() || Sha256::digest(compiled.module()).as_slice() != compiled.hash() {
            return Err(KernelCallError::Invalid {
                message: "Mosaic GPU binary source does not match its native cache hash".to_owned(),
            });
        }

        if compiled.shared_memory_bytes() > compiled.target().maximum_shared_memory_bytes() {
            return Err(KernelCallError::Invalid {
                message: "Mosaic GPU shared memory usage exceeds its admitted target".to_owned(),
            });
        }

        let mut operation = CustomCallOperation::new(MOSAIC_GPU_FFI_TARGET, output_types)
            .with_attribute("module", compiled.module())
            .with_attribute("kernel_hash", compiled.hash().as_slice())
            .with_attribute("uses_xla_collective_metadata", false)
            .with_attribute("use_custom_barrier", false);

        if has_assertion {
            operation = operation.with_effect_class(EffectClass::OrderedAssertion);
        }

        for (output, input) in logical.aliases() {
            operation = operation.with_input_output_alias(input, output)?;
        }

        Ok(operation)
    }
}

impl KernelTarget for Target {
    fn admit_execution(&self, facts: &KernelExecutionFacts) -> Result<(), KernelCallError> {
        if !facts.platform_name().eq_ignore_ascii_case("cuda")
            || !facts.has_ffi_extension()
            || facts.pjrt_version() != PJRT_VERSION
            || facts.devices().is_empty()
        {
            return Err(KernelCallError::Invalid {
                message: "Mosaic GPU requires CUDA devices and the pinned PJRT FFI ABI".to_owned(),
            });
        }

        let maximum_ptx = match facts.platform_version() {
            "cuda 12090" => (8, 8),
            "cuda 13040" => (9, 4),
            _ => {
                return Err(KernelCallError::Invalid {
                    message: "Mosaic GPU requires pinned CUDA platform version `cuda 12090` or `cuda 13040`".to_owned(),
                });
            }
        };

        if let Some((major, minor)) = self.ptx_version()
            && (major, minor) > maximum_ptx
        {
            return Err(KernelCallError::Invalid {
                message: format!(
                    "PTX {}.{} exceeds the version supported by `{}`",
                    major,
                    minor,
                    facts.platform_version(),
                ),
            });
        }

        // The `sm_110` target name requires PTX 9.0, but CUDA 12.9 only accepts PTX through 8.8.
        if self.compute_capability() == (11, 0) && facts.platform_version() == "cuda 12090" {
            return Err(KernelCallError::Invalid {
                message: "compute capability `11.0` requires PTX 9.0 and the pinned CUDA 13.4 runtime".to_owned(),
            });
        }

        // CUDA 13 renamed `sm_101` to `sm_110` and no longer accepts the former assembler target.
        if self.compute_capability() == (10, 1) && facts.platform_version() == "cuda 13040" {
            return Err(KernelCallError::Invalid {
                message: "compute capability `10.1` requires the pinned CUDA 12.9 runtime".to_owned(),
            });
        }

        let (major, minor) = self.compute_capability();
        let expected = PjrtValue::String(format!("{major}.{minor}"));
        let requested = self.maximum_shared_memory_bytes();
        for device in facts.devices() {
            if device.attributes().get("compute_capability") != Some(&expected) {
                return Err(KernelCallError::Invalid {
                    message: format!("Mosaic GPU requires exact device compute capability `{major}.{minor}`"),
                });
            }

            // Use the default per-block limit when PJRT omits the device's opt-in capacity.
            let available = match device.attributes().get("shared_memory_per_block_optin") {
                Some(PjrtValue::I64(bytes)) if *bytes > 0 => *bytes as usize,
                _ => DEFAULT_SHARED_MEMORY_BYTES,
            };
            if requested > available {
                return Err(KernelCallError::Invalid {
                    message: format!(
                        "Mosaic GPU requests {requested} shared memory bytes per block but only {available} fit",
                    ),
                });
            }
        }

        Ok(())
    }
}

impl From<GpuOperation> for XlaKernelExtension {
    #[inline]
    fn from(extension: GpuOperation) -> Self {
        Self::new(extension)
    }
}

impl TryFrom<XlaKernelExtension> for GpuOperation {
    type Error = ProgramError;

    #[inline]
    fn try_from(extension: XlaKernelExtension) -> Result<Self, Self::Error> {
        extension.downcast()
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use pretty_assertions::assert_eq;

    use ryft_core::{
        AddOperation, ArrayIrOperation, ArrayOperation, ArrayType, Context, CustomCallAttribute, DataType,
        ReferenceRead, ReferenceWrite, TracingContext,
    };
    use ryft_kernels::{
        KernelCallContext, KernelCompilerConfiguration, KernelDefinition, KernelOperation, KernelSchedule,
        NoKernelExtension,
    };
    use ryft_macros::kernel;
    use ryft_pjrt::Version as PjrtVersion;
    use ryft_xla::{Constant, KernelCustomCall, KernelDeviceFacts, Operation as XlaOperation, Tracer};

    use crate::kernels::gpu::tests::{checked_scalar_definition, copy_definition, dense_definition, tmem_definition};
    use crate::kernels::gpu::{Compiler, Options, TmemOperation};

    use super::*;

    /// Describes a device group and its runtime without loading a hardware plugin.
    fn execution_facts(
        platform_version: &str,
        pjrt_version: PjrtVersion,
        has_ffi_extension: bool,
        capabilities: &[&str],
    ) -> KernelExecutionFacts {
        KernelExecutionFacts::new(
            "CUDA",
            platform_version,
            pjrt_version,
            has_ffi_extension,
            BTreeMap::new(),
            capabilities
                .iter()
                .map(|capability| {
                    let value = PjrtValue::String((*capability).to_owned());
                    KernelDeviceFacts::new("fixture GPU", BTreeMap::from([("compute_capability".to_owned(), value)]))
                })
                .collect(),
        )
    }

    #[test]
    fn test_mosaic_gpu_custom_call_adapter_configuration_key() {
        let key = <MosaicGpuCustomCallAdapter as KernelCustomCallAdapter<CompiledKernel>>::configuration_key(
            &MosaicGpuCustomCallAdapter,
        )
        .unwrap();
        assert_eq!(
            String::from_utf8(key).unwrap(),
            "Mosaic GPU embedding 1; target mosaic_gpu_v2; source 9; resources 4; inputs then optional assertion \
             token then outputs then optional assertion token; row-major; no collectives; no custom barrier",
        );
    }

    #[test]
    fn test_mosaic_gpu_custom_call_adapter_custom_call() {
        let definition = copy_definition(ArrayType::scalar(DataType::I32));
        let verified = definition.verify().unwrap();
        let compiled = verified
            .compile(&Compiler, &Target::new(9, 0).unwrap(), &Options::default(), &KernelSchedule::default())
            .unwrap();
        let operation = MosaicGpuCustomCallAdapter.custom_call(&verified, &compiled).unwrap();
        assert_eq!(operation.target_name(), MOSAIC_GPU_FFI_TARGET);
        assert_eq!(operation.output_types(), &[ArrayType::scalar(DataType::I32)]);
        assert_eq!(
            operation
                .input_output_aliases()
                .iter()
                .map(|alias| (alias.input_index(), alias.output_index()))
                .collect::<Vec<_>>(),
            vec![(0, 0)],
        );
        assert_eq!(
            operation.attributes(),
            &[
                ("module".to_owned(), CustomCallAttribute::Bytes(compiled.module().to_vec())),
                ("kernel_hash".to_owned(), CustomCallAttribute::Bytes(compiled.hash().to_vec())),
                ("uses_xla_collective_metadata".to_owned(), CustomCallAttribute::Boolean(false)),
                ("use_custom_barrier".to_owned(), CustomCallAttribute::Boolean(false)),
            ],
        );
    }

    #[test]
    fn test_mosaic_gpu_custom_call_adapter_custom_call_peer_exchange() {
        /// Sends the local array and returns its difference from the remote array. XLA supplies the remote input
        /// and routes the first output. The adapter maps interleaved parameters to input buffers followed by outputs.
        #[kernel(crate = "ryft_kernels")]
        fn exchange(
            #[input(data_type = F32, rank = 1)] local: &Array,
            #[output(peer, data_type = F32, shape = [local.shape()[0]])] sent: &mut Array,
            #[input(peer = local)] remote: &Array,
            #[output(data_type = F32, shape = [local.shape()[0]])] result: &mut Array,
        ) {
            let values = local.load();
            sent.store(values);
            result.store(values - remote.load());
        }

        let vector = ArrayType::new_static(DataType::F32, [8]);
        let peer = exchange::definition(&vector).unwrap();
        let verified = peer.definition().verify().unwrap();
        let compiled = verified
            .compile(&Compiler, &Target::new(10, 0).unwrap(), &Options::default(), &KernelSchedule::default())
            .unwrap();
        let operation = MosaicGpuCustomCallAdapter.custom_call(&verified, &compiled).unwrap();
        assert_eq!(compiled.buffer_types(), vec![vector.clone(); 4]);
        assert_eq!(compiled.parameter_slots(), &[0, 2, 1, 3]);
        assert_eq!(operation.output_types(), &[vector.clone(), vector]);
        assert!(operation.input_output_aliases().is_empty());
        assert_eq!(
            operation.attributes(),
            &[
                ("module".to_owned(), CustomCallAttribute::Bytes(compiled.module().to_vec())),
                ("kernel_hash".to_owned(), CustomCallAttribute::Bytes(compiled.hash().to_vec())),
                ("uses_xla_collective_metadata".to_owned(), CustomCallAttribute::Boolean(false)),
                ("use_custom_barrier".to_owned(), CustomCallAttribute::Boolean(false)),
            ],
        );
    }

    #[test]
    fn test_mosaic_gpu_custom_call_adapter_custom_call_preserves_assertions() {
        let definition = checked_scalar_definition(DataType::I64);
        let verified = definition.verify().unwrap();
        let target = Target::new(9, 0).unwrap();
        let options = Options::default();
        let schedule = KernelSchedule::default();
        let configuration = Compiler.configuration_key(&target, &options, &schedule).unwrap();
        let compiled = verified.compile(&Compiler, &target, &options, &schedule).unwrap();
        assert_eq!(compiled.parameter_slots(), &[2]);

        let custom_call =
            KernelCustomCall::from_output(&verified, &configuration, &compiled, &MosaicGpuCustomCallAdapter).unwrap();
        assert_eq!(custom_call.operation().effect_class(), Some(EffectClass::OrderedAssertion));
        assert!(custom_call.operation().has_side_effect());
    }

    #[test]
    fn test_mosaic_gpu_custom_call_adapter_custom_call_rejects_different_boundary() {
        let definition = copy_definition(ArrayType::scalar(DataType::I32));
        let verified = definition.verify().unwrap();
        let other = copy_definition(ArrayType::scalar(DataType::F32));
        let compiled = other
            .verify()
            .unwrap()
            .compile(&Compiler, &Target::new(9, 0).unwrap(), &Options::default(), &KernelSchedule::default())
            .unwrap();
        assert!(matches!(
            MosaicGpuCustomCallAdapter.custom_call(&verified, &compiled),
            Err(KernelCallError::Invalid { message })
                if message == "Mosaic GPU host buffer ABI differs from the logical kernel boundary",
        ));
    }

    #[test]
    fn test_mosaic_gpu_custom_call_adapter_custom_call_rejects_different_body() {
        let identity = copy_definition(ArrayType::scalar(DataType::I32));
        let doubling = KernelDefinition::<NoKernelExtension>::trace(identity.operation().clone(), |(references, _)| {
            let value = references[0].read()?;
            let sum = references[0].context().bind(
                ArrayIrOperation::Array(ArrayOperation::Add(AddOperation::new())),
                vec![],
                &[value.clone(), value],
            )?;
            references[0].write(&sum[0])
        })
        .unwrap();

        // Both definitions have the same boundary, aliases and compiler configuration.
        let target = Target::new(9, 0).unwrap();
        let options = Options::default();
        let schedule = KernelSchedule::default();
        let configuration = Compiler.configuration_key(&target, &options, &schedule).unwrap();
        let compiled = doubling.verify().unwrap().compile(&Compiler, &target, &options, &schedule).unwrap();
        let verified = identity.verify().unwrap();
        assert!(matches!(
            KernelCustomCall::from_output(&verified, &configuration, &compiled, &MosaicGpuCustomCallAdapter),
            Err(KernelCallError::Invalid { message })
                if message == "Mosaic GPU source differs from the verified kernel definition",
        ));
    }

    #[test]
    fn test_target_admit_execution() {
        let target = Target::new(9, 0).unwrap();
        let cuda = execution_facts("cuda 13040", PJRT_VERSION, true, &["9.0"]);
        target.admit_execution(&cuda).unwrap();

        // The first device alone cannot establish compatibility for a peer kernel.
        let execution = execution_facts("cuda 13040", PJRT_VERSION, true, &["9.0", "9.1"]);
        assert!(matches!(
            target.admit_execution(&execution),
            Err(KernelCallError::Invalid { message })
                if message == "Mosaic GPU requires exact device compute capability `9.0`",
        ));

        target.admit_execution(&execution_facts("cuda 12090", PJRT_VERSION, true, &["9.0", "9.0"])).unwrap();
        let execution = execution_facts("cuda 13010", PJRT_VERSION, true, &["9.0"]);
        assert!(matches!(
            target.admit_execution(&execution),
            Err(KernelCallError::Invalid { message })
                if message == "Mosaic GPU requires pinned CUDA platform version `cuda 12090` or `cuda 13040`",
        ));

        let later_version = PjrtVersion { minor: PJRT_VERSION.minor + 1, ..PJRT_VERSION };
        for execution in [
            KernelExecutionFacts::new(
                "ROCM",
                "cuda 13040",
                PJRT_VERSION,
                true,
                BTreeMap::new(),
                cuda.devices().to_vec(),
            ),
            execution_facts("cuda 13040", PJRT_VERSION, true, &[]),
            execution_facts("cuda 13040", PJRT_VERSION, false, &["9.0"]),
            execution_facts("cuda 13040", later_version, true, &["9.0"]),
        ] {
            assert!(matches!(
                target.admit_execution(&execution),
                Err(KernelCallError::Invalid { message })
                    if message == "Mosaic GPU requires CUDA devices and the pinned PJRT FFI ABI",
            ));
        }
    }

    #[test]
    fn test_target_admit_execution_shared_memory() {
        let target = Target::new(10, 0).unwrap();
        let cuda = execution_facts("cuda 13040", PJRT_VERSION, true, &["10.0"]);
        target.admit_execution(&cuda).unwrap();
        assert!(matches!(
            target.clone().with_maximum_shared_memory_bytes(48 * 1024 + 1).unwrap().admit_execution(&cuda),
            Err(KernelCallError::Invalid { message })
                if message == "Mosaic GPU requests 49153 shared memory bytes per block but only 49152 fit",
        ));

        // The first device offers more memory than the second. Every block must fit on both.
        let devices = [227, 225].map(|kib| {
            let mut attributes = cuda.devices()[0].attributes().clone();
            attributes.insert("shared_memory_per_block_optin".to_owned(), PjrtValue::I64(kib * 1024));
            KernelDeviceFacts::new("fixture GPU", attributes)
        });
        let cuda = KernelExecutionFacts::new("CUDA", "cuda 13040", PJRT_VERSION, true, BTreeMap::new(), devices.into());
        target.clone().with_maximum_shared_memory_bytes(225 * 1024).unwrap().admit_execution(&cuda).unwrap();
        assert!(matches!(
            target.with_maximum_shared_memory_bytes(225 * 1024 + 1).unwrap().admit_execution(&cuda),
            Err(KernelCallError::Invalid { message })
                if message == "Mosaic GPU requests 230401 shared memory bytes per block but only 230400 fit",
        ));
    }

    #[test]
    fn test_target_admit_execution_ptx_version() {
        let target = Target::new(10, 0).unwrap();
        let legacy = execution_facts("cuda 12090", PJRT_VERSION, true, &["10.0"]);
        target.clone().with_ptx_version(8, 8).admit_execution(&legacy).unwrap();

        let native = target.with_ptx_version(9, 4);
        native.admit_execution(&execution_facts("cuda 13040", PJRT_VERSION, true, &["10.0"])).unwrap();
        assert!(matches!(
            native.admit_execution(&legacy),
            Err(KernelCallError::Invalid { message })
                if message == "PTX 9.4 exceeds the version supported by `cuda 12090`",
        ));

        let target = Target::new(11, 0).unwrap();
        target.admit_execution(&execution_facts("cuda 13040", PJRT_VERSION, true, &["11.0"])).unwrap();
        let execution = execution_facts("cuda 12090", PJRT_VERSION, true, &["11.0"]);
        assert!(matches!(
            target.admit_execution(&execution),
            Err(KernelCallError::Invalid { message })
                if message == "compute capability `11.0` requires PTX 9.0 and the pinned CUDA 13.4 runtime",
        ));

        let execution = execution_facts("cuda 12090", PJRT_VERSION, true, &["12.1"]);
        Target::new(12, 1).unwrap().admit_execution(&execution).unwrap();

        let legacy = Target::new(10, 1).unwrap();
        legacy.admit_execution(&execution_facts("cuda 12090", PJRT_VERSION, true, &["10.1"])).unwrap();
        let execution = execution_facts("cuda 13040", PJRT_VERSION, true, &["10.1"]);
        assert!(matches!(
            legacy.admit_execution(&execution),
            Err(KernelCallError::Invalid { message })
                if message == "compute capability `10.1` requires the pinned CUDA 12.9 runtime",
        ));
    }

    #[test]
    fn test_kernel_extension_from_gpu_operation() {
        let extension = XlaKernelExtension::from(GpuOperation::Wgmma);
        assert_eq!(extension, XlaKernelExtension::new(GpuOperation::Wgmma));
        assert_eq!(GpuOperation::try_from(extension), Ok(GpuOperation::Wgmma));
    }

    #[test]
    fn test_kernel_extension_from_gpu_operation_staging() {
        // The two products exercise an ordinary synchronous extension and a sequence with asynchronous effects.
        for definition in [dense_definition(), tmem_definition()] {
            let (outputs, program) = TracingContext::<Constant, XlaOperation>::trace(
                |inputs: Vec<Tracer>| inputs[0].context().call_kernel(&definition, &inputs),
                definition.operation().input_types(),
            )
            .unwrap();
            assert_eq!(outputs, definition.operation().output_types());

            let [call] = program.instructions() else { panic!("expected one kernel call") };
            let body = program.region_ref(call.regions()[0]).unwrap();
            assert_eq!(body.effects(), definition.body().effects());
            assert_eq!(body.instructions().len(), definition.body().instructions().len());
            for (staged, original) in body.instructions().iter().zip(definition.body().instructions()) {
                let KernelOperation::Extension(expected) = original.operation() else { continue };
                let XlaOperation::Kernel(operation) = staged.operation() else { panic!("expected a kernel operation") };
                let KernelOperation::Extension(extension) = operation.operation() else {
                    panic!("expected a GPU extension");
                };
                assert_eq!(GpuOperation::try_from(extension.clone()).unwrap(), *expected);
                assert_eq!(extension.memory_semantics().unwrap(), expected.memory_semantics().unwrap());
                assert_eq!(staged.inputs(), original.inputs());
                assert_eq!(staged.outputs(), original.outputs());
            }
        }
    }

    #[test]
    fn test_gpu_operation_try_from() {
        let extension = XlaKernelExtension::new(GpuOperation::Tmem(TmemOperation::CopyScales));
        assert_eq!(GpuOperation::try_from(extension), Ok(GpuOperation::Tmem(TmemOperation::CopyScales)));

        // The same instruction from another extension family has a different carrier.
        assert!(matches!(
            GpuOperation::try_from(XlaKernelExtension::new(TmemOperation::CopyScales)),
            Err(ProgramError::UnsupportedOperation { message })
                if message == "kernel extension operation `mosaic_gpu.tmem.copy_scales` does not belong to the family \
                    of the selected compiler",
        ));
    }
}
