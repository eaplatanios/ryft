//! XLA custom calls for binary Mosaic GPU compiler inputs handled by the native PJRT runtime.
//!
//! The native `mosaic_gpu_v2` handler owns compilation, resource serialization, and execution. This integration
//! fixes the host buffer ABI and dense row-major layouts, and it does not register a second launcher or cache.
//! Execution admission requires a pinned CUDA platform version. The native compilation provider checks the actual
//! PTX compiler and LLVM support before selecting their common PTX ISA. Native compilation and loading remain
//! responsible for driver compatibility because PJRT does not expose those provider or driver versions here.
//! The `10.1` target spelling is restricted to the pinned CUDA 12.9 runtime, and `11.0` requires the pinned CUDA 13.4
//! runtime and PTX 9.0. These target names are checked against actual device facts rather than silently normalized.
//!
//! [`GpuOperation`] converts to and from the erased [`ryft_xla::KernelExtension`] carrier. Stage kernels that use GPU
//! extensions with [`ryft_kernels::KernelCallContext::call_kernel`] and compile them with a binding created by
//! [`ryft_xla::KernelCompilerBinding::new_with_extensions`] for that family.
//!
//! Use [`stage_peer_kernel`](ryft_xla::KernelStagingContext::stage_peer_kernel) inside a manual
//! [`shard_map`](ryft_core::shard_map()) for a portable [`PeerKernel`](ryft_kernels::PeerKernel). XLA materializes
//! peer inputs before the local custom call and routes peer results afterward. This keeps the native buffer ABI
//! unchanged and makes remote consumers visible to XLA's buffer assignment. The native collective barrier
//! precedes the launch, so it cannot guarantee that local storage remains live through the last remote read.

use ryft_core::{CustomCallOperation, EffectClass, ProgramError};
use ryft_kernels::{KernelExtension, VerifiedKernel};
use ryft_xla::{
    KernelCallError, KernelCallOperationExtension, KernelCustomCallAdapter, KernelExecutionFacts,
    KernelExtension as XlaKernelExtension, KernelTarget,
};
use ryft_xla_sys::mlir::dialects::mosaic::gpu::{
    MOSAIC_GPU_FFI_TARGET, MOSAIC_GPU_RESOURCE_SCHEMA_VERSION, MOSAIC_GPU_SERDE_VERSION,
};
use sha2::{Digest, Sha256};

use crate::kernels::gpu::{CompiledKernel, GpuOperation, Target};

// TODO(eaplatanios): Review this module.

/// Adapts checked Mosaic GPU source using the pinned native schemas for binary sources and resources.
#[derive(Copy, Clone, Debug, Default)]
pub struct MosaicGpuCustomCallAdapter;

impl<Extension: KernelExtension> KernelCustomCallAdapter<CompiledKernel, Extension> for MosaicGpuCustomCallAdapter {
    fn configuration_key(&self) -> Result<Vec<u8>, KernelCallError> {
        // The legacy label is part of persisted compiler binding identities.
        Ok(format!(
            "mosaic GPU embedding 1; target {MOSAIC_GPU_FFI_TARGET}; source {MOSAIC_GPU_SERDE_VERSION}; \
             resources {MOSAIC_GPU_RESOURCE_SCHEMA_VERSION}; inputs then optional assertion token then outputs then \
             optional assertion token; row-major; no collectives; no custom barrier"
        )
        .into_bytes())
    }

    fn custom_call(
        &self,
        kernel: &VerifiedKernel<'_, Extension>,
        output: &CompiledKernel,
    ) -> Result<CustomCallOperation, KernelCallError> {
        let logical = kernel.definition().operation();
        if !logical.prefetch_types().is_empty() {
            return Err(KernelCallError::Invalid {
                message: "mosaic GPU requires scalar prefetch specialization before custom call construction"
                    .to_owned(),
            });
        }

        let inputs = logical.parameter_input_types().cloned().collect::<Vec<_>>();
        let outputs = logical.parameter_output_types().cloned().collect::<Vec<_>>();
        let has_assertion = kernel.definition().body().effects().classes().contains(EffectClass::OrderedAssertion);
        let output_offset = inputs.len() + usize::from(has_assertion);
        let slots = logical.parameter_slots().map(|(input, output)| match output {
            Some(index) => output_offset + index,
            None => input.unwrap(),
        });
        if output.argument_types().iter().ne(inputs.iter().chain(&outputs))
            || output.parameter_slots().iter().copied().ne(slots)
        {
            return Err(KernelCallError::Invalid {
                message: "mosaic GPU host-buffer ABI differs from the logical kernel boundary".to_owned(),
            });
        }

        logical.validate_dense_row_major_buffers("mosaic GPU")?;
        if Sha256::digest(kernel.definition().semantic_key()?).as_slice() != output.semantic_hash() {
            return Err(KernelCallError::Invalid {
                message: "mosaic GPU source differs from the verified kernel definition".to_owned(),
            });
        }
        if output.module().is_empty() || Sha256::digest(output.module()).as_slice() != output.hash() {
            return Err(KernelCallError::Invalid {
                message: "mosaic GPU binary source does not match its native cache hash".to_owned(),
            });
        }
        if output.shared_memory_bytes() > output.target().maximum_shared_memory_bytes() {
            return Err(KernelCallError::Invalid {
                message: "mosaic GPU shared-memory usage exceeds its admitted target".to_owned(),
            });
        }

        let mut operation = CustomCallOperation::new(MOSAIC_GPU_FFI_TARGET, outputs)
            .with_attribute("module", output.module())
            .with_attribute("kernel_hash", output.hash().as_slice())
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
            || facts.pjrt_version() != ryft_pjrt::VERSION
            || facts.devices().is_empty()
        {
            return Err(KernelCallError::Invalid {
                message: "mosaic GPU requires CUDA devices and the pinned PJRT FFI ABI".to_owned(),
            });
        }
        if !matches!(facts.platform_version(), "cuda 12090" | "cuda 13040") {
            return Err(KernelCallError::Invalid {
                message: "mosaic GPU requires pinned CUDA platform version `cuda 12090` or `cuda 13040`".to_owned(),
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

        if self.maximum_shared_memory_bytes() > 48 * 1024 {
            return Err(KernelCallError::Invalid {
                message: "mosaic GPU execution admission currently supports at most 48 KiB shared memory".to_owned(),
            });
        }

        let (major, minor) = self.compute_capability();
        let expected = format!("{major}.{minor}");
        for device in facts.devices() {
            if device.attributes().get("compute_capability") != Some(&ryft_pjrt::Value::String(expected.clone())) {
                return Err(KernelCallError::Invalid {
                    message: format!("mosaic GPU requires exact device compute capability `{expected}`"),
                });
            }
        }
        Ok(())
    }
}

impl From<GpuOperation> for XlaKernelExtension {
    fn from(extension: GpuOperation) -> Self {
        Self::new(extension)
    }
}

impl TryFrom<XlaKernelExtension> for GpuOperation {
    type Error = ProgramError;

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
        DimensionBounds, DimensionFromScalarOperation, DimensionVariable, ReferenceRead, ReferenceWrite,
    };
    use ryft_kernels::{
        Grid, KernelCallOperation, KernelCompilerConfiguration, KernelDefinition, KernelParameter,
        KernelParameterAccess, KernelSchedule, NoKernelExtension,
    };
    use ryft_macros::kernel;
    use ryft_xla::{KernelCustomCall, KernelDeviceFacts};

    use crate::kernels::gpu::{Compiler, Options, TmemOperation};

    use super::*;

    /// A scalar identity with a functional read-write alias and no external reference slot.
    fn definition() -> KernelDefinition {
        let call = KernelCallOperation::new(
            Grid::empty(),
            vec![
                KernelParameter::whole_array(ArrayType::scalar(DataType::I32), KernelParameterAccess::ReadWrite)
                    .unwrap(),
            ],
        )
        .unwrap();
        KernelDefinition::trace(call, |(references, _)| {
            references[0].write(&references[0].read()?)?;
            Ok(())
        })
        .unwrap()
    }

    /// Describes a device group and its runtime without loading a hardware plugin.
    fn facts_with(
        platform_version: &str,
        pjrt_version: ryft_pjrt::Version,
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
                    let value = ryft_pjrt::Value::String((*capability).to_owned());
                    KernelDeviceFacts::new("fixture GPU", BTreeMap::from([("compute_capability".to_owned(), value)]))
                })
                .collect(),
        )
    }

    /// Complete deterministic live device facts without loading a hardware plugin.
    fn facts() -> KernelExecutionFacts {
        facts_with("cuda 13040", ryft_pjrt::VERSION, true, &["9.0"])
    }

    #[test]
    fn test_mosaic_gpu_custom_call_adapter_configuration_key() {
        let key = <MosaicGpuCustomCallAdapter as KernelCustomCallAdapter<CompiledKernel>>::configuration_key(
            &MosaicGpuCustomCallAdapter,
        )
        .unwrap();
        assert_eq!(
            key,
            format!(
                "mosaic GPU embedding 1; target {MOSAIC_GPU_FFI_TARGET}; source {MOSAIC_GPU_SERDE_VERSION}; \
             resources {MOSAIC_GPU_RESOURCE_SCHEMA_VERSION}; inputs then optional assertion token then outputs then \
             optional assertion token; row-major; no collectives; no custom barrier"
            )
            .into_bytes()
        );
    }

    #[test]
    fn test_mosaic_gpu_custom_call_adapter_custom_call() {
        let definition = definition();
        let verified = definition.verify().unwrap();
        let output = verified
            .compile(&Compiler, &Target::new(9, 0).unwrap(), &Options::default(), &KernelSchedule::default())
            .unwrap();
        let operation = MosaicGpuCustomCallAdapter.custom_call(&verified, &output).unwrap();
        assert_eq!(output.argument_types(), &[ArrayType::scalar(DataType::I32), ArrayType::scalar(DataType::I32)]);
        assert_eq!(output.parameter_slots(), &[1]);
        assert_eq!(operation.target_name(), MOSAIC_GPU_FFI_TARGET);
        assert_eq!(operation.output_types(), &[ArrayType::scalar(DataType::I32)]);
        assert_eq!(
            operation
                .input_output_aliases()
                .iter()
                .map(|alias| (alias.input_index(), alias.output_index()))
                .collect::<Vec<_>>(),
            vec![(0, 0)]
        );
        assert_eq!(
            operation.attributes(),
            &[
                ("module".to_owned(), CustomCallAttribute::Bytes(output.module().to_vec())),
                ("kernel_hash".to_owned(), CustomCallAttribute::Bytes(output.hash().to_vec())),
                ("uses_xla_collective_metadata".to_owned(), CustomCallAttribute::Boolean(false)),
                ("use_custom_barrier".to_owned(), CustomCallAttribute::Boolean(false)),
            ]
        );
    }

    #[test]
    fn test_mosaic_gpu_custom_call_adapter_custom_call_peer_exchange() {
        /// Sends the local array and returns its difference from the remote array. XLA supplies the remote input
        /// and routes the first result. The adapter must reorder the interleaved references so inputs precede outputs.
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
        assert_eq!(compiled.argument_types(), vec![vector.clone(); 4]);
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
            ]
        );
    }

    #[test]
    fn test_mosaic_gpu_custom_call_adapter_custom_call_preserves_assertions() {
        let call = KernelCallOperation::new(
            Grid::empty(),
            vec![
                KernelParameter::whole_array(ArrayType::scalar(DataType::I64), KernelParameterAccess::ReadWrite)
                    .unwrap(),
            ],
        )
        .unwrap();
        let definition = KernelDefinition::<NoKernelExtension>::trace(call, |(references, _)| {
            let value = references[0].read()?;
            references[0].context().bind(
                ArrayIrOperation::DimensionFromScalar(DimensionFromScalarOperation::new(
                    DimensionVariable::new("checked", DimensionBounds::new(0, Some(10)).unwrap()).into(),
                )),
                vec![],
                std::slice::from_ref(&value),
            )?;
            references[0].write(&value)?;
            Ok(())
        })
        .unwrap();
        let verified = definition.verify().unwrap();
        let output = verified
            .compile(&Compiler, &Target::new(9, 0).unwrap(), &Options::default(), &KernelSchedule::default())
            .unwrap();
        assert_eq!(output.parameter_slots(), &[2]);
        assert_eq!(output.argument_types(), &[ArrayType::scalar(DataType::I64), ArrayType::scalar(DataType::I64)]);
        let custom_call =
            KernelCustomCall::from_output(&verified, b"assertion fixture", &output, &MosaicGpuCustomCallAdapter)
                .unwrap();
        assert_eq!(custom_call.operation().effect_class(), Some(EffectClass::OrderedAssertion));
        assert!(custom_call.operation().has_side_effect());
    }

    #[test]
    fn test_mosaic_gpu_custom_call_adapter_custom_call_rejects_different_boundary() {
        let definition = definition();
        let verified = definition.verify().unwrap();
        let call = KernelCallOperation::new(
            Grid::empty(),
            vec![
                KernelParameter::whole_array(ArrayType::scalar(DataType::F32), KernelParameterAccess::ReadWrite)
                    .unwrap(),
            ],
        )
        .unwrap();
        let other = KernelDefinition::<NoKernelExtension>::trace(call, |(references, _)| {
            references[0].write(&references[0].read()?)?;
            Ok(())
        })
        .unwrap();
        let output = other
            .verify()
            .unwrap()
            .compile(&Compiler, &Target::new(9, 0).unwrap(), &Options::default(), &KernelSchedule::default())
            .unwrap();
        assert!(matches!(
            MosaicGpuCustomCallAdapter.custom_call(&verified, &output),
            Err(KernelCallError::Invalid { message })
                if message == "mosaic GPU host-buffer ABI differs from the logical kernel boundary",
        ));
    }

    #[test]
    fn test_mosaic_gpu_custom_call_adapter_custom_call_rejects_different_body() {
        let identity = definition();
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
        let output = doubling.verify().unwrap().compile(&Compiler, &target, &options, &schedule).unwrap();
        let verified = identity.verify().unwrap();
        assert!(matches!(
            KernelCustomCall::from_output(&verified, &configuration, &output, &MosaicGpuCustomCallAdapter),
            Err(KernelCallError::Invalid { message })
                if message == "mosaic GPU source differs from the verified kernel definition",
        ));
    }

    #[test]
    fn test_target_admit_execution() {
        let target = Target::new(9, 0).unwrap();
        target.admit_execution(&facts()).unwrap();

        // The first device alone cannot establish compatibility for a peer kernel.
        let execution = facts_with("cuda 13040", ryft_pjrt::VERSION, true, &["9.0", "9.1"]);
        assert!(matches!(target.admit_execution(&execution), Err(KernelCallError::Invalid { message })
            if message == "mosaic GPU requires exact device compute capability `9.0`"));

        target
            .admit_execution(&facts_with("cuda 12090", ryft_pjrt::VERSION, true, &["9.0", "9.0"]))
            .unwrap();
        let execution = facts_with("cuda 13010", ryft_pjrt::VERSION, true, &["9.0"]);
        assert!(matches!(target.admit_execution(&execution), Err(KernelCallError::Invalid { message })
            if message == "mosaic GPU requires pinned CUDA platform version `cuda 12090` or `cuda 13040`"));
        let execution = facts_with("cuda 13040", ryft_pjrt::VERSION, false, &["9.0"]);
        assert!(matches!(target.admit_execution(&execution), Err(KernelCallError::Invalid { message })
            if message == "mosaic GPU requires CUDA devices and the pinned PJRT FFI ABI"));
        let later_version = ryft_pjrt::Version { minor: ryft_pjrt::VERSION.minor + 1, ..ryft_pjrt::VERSION };
        let execution = facts_with("cuda 13040", later_version, true, &["9.0"]);
        assert!(matches!(target.admit_execution(&execution), Err(KernelCallError::Invalid { message })
            if message == "mosaic GPU requires CUDA devices and the pinned PJRT FFI ABI"));

        target
            .clone()
            .with_maximum_shared_memory_bytes(48 * 1024 - 1)
            .unwrap()
            .admit_execution(&facts())
            .unwrap();
        assert!(matches!(target.with_maximum_shared_memory_bytes(48 * 1024 + 1).unwrap().admit_execution(&facts()),
            Err(KernelCallError::Invalid { message })
                if message == "mosaic GPU execution admission currently supports at most 48 KiB shared memory"));
    }

    #[test]
    fn test_target_admit_execution_ptx_version() {
        let target = Target::new(11, 0).unwrap();
        target.admit_execution(&facts_with("cuda 13040", ryft_pjrt::VERSION, true, &["11.0"])).unwrap();
        let execution = facts_with("cuda 12090", ryft_pjrt::VERSION, true, &["11.0"]);
        assert!(matches!(target.admit_execution(&execution), Err(KernelCallError::Invalid { message })
            if message == "compute capability `11.0` requires PTX 9.0 and the pinned CUDA 13.4 runtime"));

        let execution = facts_with("cuda 12090", ryft_pjrt::VERSION, true, &["12.1"]);
        Target::new(12, 1).unwrap().admit_execution(&execution).unwrap();

        let legacy = Target::new(10, 1).unwrap();
        legacy.admit_execution(&facts_with("cuda 12090", ryft_pjrt::VERSION, true, &["10.1"])).unwrap();
        let execution = facts_with("cuda 13040", ryft_pjrt::VERSION, true, &["10.1"]);
        assert!(matches!(legacy.admit_execution(&execution), Err(KernelCallError::Invalid { message })
            if message == "compute capability `10.1` requires the pinned CUDA 12.9 runtime"));
    }

    #[test]
    fn test_gpu_operation_from_kernel_extension() {
        let extension = XlaKernelExtension::from(GpuOperation::Wgmma);
        assert_eq!(extension, XlaKernelExtension::new(GpuOperation::Wgmma));
        assert_eq!(GpuOperation::try_from(extension), Ok(GpuOperation::Wgmma));

        for operation in [TmemOperation::CopyScales, TmemOperation::Commit, TmemOperation::Wait] {
            let erased = XlaKernelExtension::from(GpuOperation::Tmem(operation));
            assert_eq!(erased.memory_semantics(), operation.memory_semantics());
        }

        // A carrier of another extension family is rejected rather than reinterpreted.
        assert!(matches!(
            GpuOperation::try_from(XlaKernelExtension::new(TmemOperation::Commit)),
            Err(ProgramError::UnsupportedOperation { message })
                if message == "kernel extension operation `mosaic_gpu.tmem.commit` does not belong to the family of \
                    the selected compiler",
        ));
    }
}
