//! XLA custom calls for cuTile output through the shared CUDA artifact handler.
//!
//! The adapter owns compilation, its manifest, and physical argument expansion. This integration validates
//! logical array types and actual execution devices, then delegates artifact persistence and launch to the existing
//! CUDA adapter. Direct manifest restoration regenerates the Tile IR and checks its digest, so it can accept a
//! changed lowering fingerprint when the Tile IR still matches. An ahead-of-time bundle requires the exact compiler
//! and adapter configuration before it loads the native executable. Neither route requires the compiler to run.

use ryft_core::{CustomCallOperation, EffectClass, Typed};
use ryft_kernels::VerifiedKernel;
use ryft_xla::{KernelCallError, KernelCustomCallAdapter, KernelExecutionFacts, KernelTarget};
use sha2::{Digest, Sha256};

use crate::kernels::cutile::{COMPILER_SCHEMA_VERSION, CompiledKernel, TILEIRAS_VERSION, Target};
use crate::xla::{CUDA_KERNEL_CUSTOM_CALL_TARGET, CudaKernelCustomCallAdapter};

// TODO(eaplatanios): Review this module.

/// Adapts a validated cuTile artifact for the session's CUDA launcher, which requires the CUDA
/// kernel runtime of [`runtime_provider`](crate::xla::runtime_provider).
#[derive(Copy, Clone, Debug, Default)]
pub struct CuTileCustomCallAdapter;

impl KernelCustomCallAdapter<CompiledKernel> for CuTileCustomCallAdapter {
    fn configuration_key(&self) -> Result<Vec<u8>, KernelCallError> {
        // The legacy label is part of persisted compiler binding identities.
        Ok(format!(
            "cuTile embedding 1; compiler schema {COMPILER_SCHEMA_VERSION}; tileiras {TILEIRAS_VERSION}; \
             cutile_python_v2; cuda envelope 1 with binary image and effective input layouts; static i32 shapes and \
             strides"
        )
        .into_bytes())
    }

    fn custom_call(
        &self,
        kernel: &VerifiedKernel<'_>,
        output: &CompiledKernel,
    ) -> Result<CustomCallOperation, KernelCallError> {
        if output.semantic_key() != kernel.definition().semantic_key()? {
            return Err(KernelCallError::Invalid {
                message: "cuTile artifact belongs to a different kernel definition".to_owned(),
            });
        }
        let logical = kernel.definition().operation();
        if !logical.prefetch_types().is_empty() {
            return Err(KernelCallError::Invalid {
                message: "cuTile requires scalar prefetch specialization before custom call construction".to_owned(),
            });
        }
        let types = logical.parameters().iter().map(|parameter| parameter.r#type().into_owned()).collect::<Vec<_>>();
        if output.parameter_types() != types {
            return Err(KernelCallError::Invalid {
                message: "cuTile parameter types differ from the logical kernel boundary".to_owned(),
            });
        }
        // cuTile admission rejects unresolved grid and mapping checks before producing an artifact.
        // Only assertions implemented by the body can require trailing tokens.
        let assertions = kernel.definition().body().effects().classes().contains(EffectClass::OrderedAssertion);
        let parameters = output.arguments().to_vec();
        let adapter =
            CudaKernelCustomCallAdapter::from_parameters(CUDA_KERNEL_CUSTOM_CALL_TARGET.to_owned(), parameters)
                .with_row_major_layouts(true)
                .with_assertions(assertions);
        Ok(adapter
            .custom_call(kernel, output.artifact())?
            .with_attribute("ryft.cutile.schema", i64::from(COMPILER_SCHEMA_VERSION))
            .with_attribute("ryft.cutile.configuration", hex::encode(Sha256::digest(output.configuration_key()))))
    }
}

impl KernelTarget for Target {
    fn admit_execution(&self, facts: &KernelExecutionFacts) -> Result<(), KernelCallError> {
        if !facts.platform_name().eq_ignore_ascii_case("cuda")
            || facts.platform_version() != "cuda 13040"
            || !facts.has_ffi_extension()
            || facts.pjrt_version() != ryft_pjrt::VERSION
            || facts.devices().is_empty()
        {
            return Err(KernelCallError::Invalid {
                message: "cuTile requires the pinned CUDA 13.4 PJRT platform and FFI ABI".to_owned(),
            });
        }
        let (major, minor) = self.compute_capability();
        let capability = format!("{major}.{minor}");
        if (major, minor) != (12, 1) {
            return Err(KernelCallError::Invalid {
                message: format!("cuTile execution has not been qualified for compute capability `{capability}`"),
            });
        }
        for device in facts.devices() {
            if device.attributes().get("compute_capability") != Some(&ryft_pjrt::Value::String(capability.clone())) {
                return Err(KernelCallError::Invalid {
                    message: format!("cuTile requires exact device compute capability `{capability}`"),
                });
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    #[cfg(feature = "cutile-compiler")]
    use std::path::PathBuf;
    #[cfg(feature = "cutile-compiler")]
    use std::sync::Arc;
    #[cfg(feature = "cutile-compiler")]
    use std::sync::atomic::AtomicBool;
    #[cfg(feature = "cutile-compiler")]
    use std::time::Duration;

    use pretty_assertions::assert_eq;
    use ryft_core::CustomCallInputOutputAlias;
    #[cfg(feature = "cutile-compiler")]
    use ryft_core::{
        Array, ArrayIrOperation, ArrayIrValue, ArrayType, AssertOperation, DataType, DiskCache, Execution, Placeholder,
        ProgramBuilder, ReferenceReadOperation, ReferenceWriteOperation,
    };
    #[cfg(feature = "cutile-compiler")]
    use ryft_kernels::{
        BoundaryPolicy, Grid, GridAxis, KernelCompilationError, KernelCompiler, KernelDefinition, KernelOperation,
        KernelParameterAccess, KernelSchedule, MappingExpression, ParameterWindow, mapped_call,
    };
    use ryft_xla::KernelDeviceFacts;
    #[cfg(feature = "cutile-compiler")]
    use ryft_xla::{
        KernelCompilerBinding, KernelTuner, KernelTuningBudget, KernelTuningError, KernelTuningRequest,
        KernelTuningRunner,
    };

    use crate::kernels::cutile::tests::fixture_output;
    #[cfg(feature = "cutile-compiler")]
    use crate::kernels::cutile::{Compiler, Error, Options};

    use super::*;

    /// Execution facts with `platform_version` and `devices`, without opening a native client.
    fn facts_with(platform_version: &str, devices: Vec<KernelDeviceFacts>) -> KernelExecutionFacts {
        KernelExecutionFacts::new("CUDA", platform_version, ryft_pjrt::VERSION, true, BTreeMap::new(), devices)
    }

    /// Facts of the one device of the qualified Spark.
    fn devices() -> Vec<KernelDeviceFacts> {
        vec![KernelDeviceFacts::new(
            "GB10",
            BTreeMap::from([("compute_capability".to_owned(), ryft_pjrt::Value::String("12.1".to_owned()))]),
        )]
    }

    /// Exact qualified Spark execution facts, without opening a native client.
    fn facts() -> KernelExecutionFacts {
        facts_with("cuda 13040", devices())
    }

    #[test]
    fn test_cu_tile_custom_call_adapter_configuration_key() {
        assert_eq!(
            String::from_utf8(CuTileCustomCallAdapter.configuration_key().unwrap()).unwrap(),
            concat!(
                "cuTile embedding 1; compiler schema 1; ",
                "tileiras 13.3.36; cutile_python_v2; cuda envelope 1 with binary image and effective input layouts; ",
                "static i32 shapes and strides",
            )
        );
    }

    #[test]
    fn test_cu_tile_custom_call_adapter_custom_call() {
        let (definition, output) = fixture_output();
        let verified = VerifiedKernel::new(&definition, 1).unwrap();
        let raw = CuTileCustomCallAdapter.custom_call(&verified, &output).unwrap();
        assert_eq!(raw.effect_class(), None);
        assert_eq!(raw.target_name(), CUDA_KERNEL_CUSTOM_CALL_TARGET);
        assert_eq!(raw.input_output_aliases(), &[CustomCallInputOutputAlias::new(0, 0)]);
        let (decoded, artifact) = CudaKernelCustomCallAdapter::from_custom_call(&verified, &raw).unwrap();
        assert_eq!(decoded.parameters(), output.arguments());
        assert_eq!(artifact.bytes(), output.artifact().bytes());
        let compiled = ryft_xla::CompiledKernel::from_output(
            &verified,
            output.configuration_key(),
            &output,
            &CuTileCustomCallAdapter,
        )
        .unwrap();
        assert_eq!(
            CudaKernelCustomCallAdapter::from_custom_call(&verified, compiled.custom_call()).unwrap().0,
            decoded
        );
    }

    #[cfg(feature = "cutile-compiler")]
    #[test]
    fn test_cu_tile_custom_call_adapter_assertion_contract() {
        let (_, original) = fixture_output();
        let compiler = Compiler::new(PathBuf::from("/unused/tileiras"));
        for (mapping, body) in [(true, false), (false, true), (true, true)] {
            // Both coordinates select start zero, but the product type allows one. Static initialization
            // enumerates both windows. The boundary still declares the check that its bounds leave open.
            let coordinate = MappingExpression::GridCoordinate(0);
            let window = if mapping {
                ParameterWindow::ElementStarts {
                    block_shape: vec![2, 3],
                    boundary: BoundaryPolicy::InBounds,
                    starts: vec![
                        coordinate.clone() * (MappingExpression::Constant(1) - coordinate),
                        MappingExpression::Constant(0),
                    ],
                }
            } else {
                ParameterWindow::WholeArray
            };
            let call = mapped_call(
                Grid::new(vec![GridAxis::sequential(2usize)]).unwrap(),
                vec![(ArrayType::new_static(DataType::I32, [2, 3]), KernelParameterAccess::ReadWrite, window)],
                vec![],
            )
            .unwrap();
            let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
            let inputs =
                call.body_input_types().into_iter().map(|r#type| builder.add_input(r#type)).collect::<Vec<_>>();
            if body {
                let predicate = builder.add_constant(ArrayIrValue::Array(Array::scalar(false).unwrap()));
                builder
                    .add_instruction(
                        ArrayIrOperation::Assert(AssertOperation::new("check")),
                        vec![],
                        vec![predicate],
                        None,
                    )
                    .unwrap();
            }
            let value =
                builder.add_instruction(ReferenceReadOperation::new(), vec![], vec![inputs[0]], None).unwrap()[0];
            builder
                .add_instruction(ReferenceWriteOperation::new(), vec![], vec![inputs[0], value], None)
                .unwrap();
            let definition =
                KernelDefinition::new(call, builder.build(vec![], vec![Placeholder; inputs.len()], vec![]).unwrap())
                    .unwrap();
            let verified = VerifiedKernel::new(&definition, 2).unwrap();
            assert_eq!(verified.boundary_effects().contains(EffectClass::OrderedAssertion), mapping);
            assert_eq!(definition.body().effects().classes().contains(EffectClass::OrderedAssertion), body);
            let (operation, reason) = if mapping {
                ("kernel_call", "runtime checks in grid or block mappings require native failure propagation")
            } else {
                ("assert", "runtime assertions require native failure propagation")
            };
            let target = Target::new(12, 1).unwrap();
            let rejected = ryft_xla::CompiledKernel::from_compiler(
                &verified,
                &compiler,
                &target,
                &Options::default(),
                &KernelSchedule::default(),
                &CuTileCustomCallAdapter,
            )
            .unwrap_err();
            assert!(
                matches!(&rejected, KernelCallError::Compiler(cause)
                if matches!(cause.downcast_ref::<KernelCompilationError<Error>>(),
                    Some(KernelCompilationError::Unsupported { operation: actual, requested, .. })
                    if *actual == operation && requested == reason)),
                "{rejected:?}"
            );
            let mut manifest: serde_json::Value = serde_json::from_slice(original.manifest()).unwrap();
            manifest["semantic_digest"] = hex::encode(Sha256::digest(definition.semantic_key().unwrap())).into();
            let restored = CompiledKernel::from_manifest(
                &verified,
                &serde_json::to_vec(&manifest).unwrap(),
                original.artifact().bytes().to_vec(),
            )
            .unwrap_err();
            assert!(matches!(
                restored,
                Error::Unsupported { operation: actual, reason: message } if actual == operation && message == reason
            ));
        }
    }

    #[cfg(feature = "cutile-compiler")]
    #[test]
    fn test_cu_tile_compiler_binding_and_tuner_configuration_identity() {
        /// Stands in for a recorded compiler configuration without invoking the compiler.
        struct RecordedProducer(Vec<u8>);

        impl KernelCompiler for RecordedProducer {
            type Target = Target;
            type Options = Options;
            type Output = CompiledKernel;
            type Error = Error;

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

            fn configuration_key(
                &self,
                target: &Target,
                options: &Options,
                schedule: &KernelSchedule,
            ) -> Result<Vec<u8>, KernelCompilationError<Error>> {
                let _ = (target, options, schedule);
                Ok(self.0.clone())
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

        /// Completed host workload isolating persisted tuning identity checks from GPU execution.
        struct HostRunner;

        impl KernelTuningRunner for HostRunner {
            fn prepare(&mut self, schedule: &KernelSchedule) -> Result<(), KernelTuningError> {
                assert_eq!(*schedule, KernelSchedule::default());
                Ok(())
            }

            fn execute(&mut self) -> Execution<(), KernelTuningError> {
                Execution::ready(Ok(()))
            }
        }

        let target = Target::new(12, 1).unwrap();
        let compiler = Compiler::new(PathBuf::from("/explicit/tileiras"));
        let current = compiler.configuration_key(&target, &Options::default(), &KernelSchedule::default()).unwrap();
        let mut stale_value = serde_json::from_slice::<serde_json::Value>(&current).unwrap();
        stale_value["lowering_sha256"] = serde_json::Value::from("0".repeat(64));
        let stale = serde_json::to_vec(&stale_value).unwrap();

        let binding = |configuration: Vec<u8>| {
            KernelCompilerBinding::new(
                RecordedProducer(configuration),
                target.clone(),
                Options::default(),
                KernelSchedule::default(),
                CuTileCustomCallAdapter,
                1,
            )
            .unwrap()
        };
        assert_ne!(binding(current.clone()).configuration(), binding(stale.clone()).configuration());

        let definition = crate::xla::tests::definition();
        let kernel = VerifiedKernel::new(&definition, 1).unwrap();
        let request = |configuration: Vec<u8>| {
            KernelTuningRequest::new(
                &kernel,
                &RecordedProducer(configuration),
                &target,
                &Options::default(),
                &CuTileCustomCallAdapter,
                &facts(),
                b"unchanged workload",
                vec![KernelSchedule::default()],
                KernelTuningBudget::new(1, 0, 1, Duration::from_secs(30)).unwrap(),
            )
            .unwrap()
        };
        let stale_request = request(stale);
        let current_request = request(current);
        let directory = tempfile::tempdir().unwrap();
        let cache = Arc::new(DiskCache::open(directory.path()).unwrap());
        let tuner = KernelTuner::new(Some(cache));
        let cancellation = AtomicBool::new(false);
        let stale_result = tuner.run(&stale_request, &mut HostRunner, &cancellation).unwrap();
        assert_eq!(tuner.load(&current_request).unwrap(), None);
        let current_result = tuner.run(&current_request, &mut HostRunner, &cancellation).unwrap();
        assert_eq!(tuner.load(&current_request).unwrap(), Some(current_result));
        assert_eq!(tuner.load(&stale_request).unwrap(), Some(stale_result));
    }

    #[test]
    fn test_target_admit_execution() {
        let target = Target::new(12, 1).unwrap();
        target.admit_execution(&facts()).unwrap();
        let other_device = KernelDeviceFacts::new(
            "unqualified",
            BTreeMap::from([("compute_capability".to_owned(), ryft_pjrt::Value::String("12.0".to_owned()))]),
        );
        let execution = facts_with("cuda 13040", vec![other_device]);
        assert!(matches!(
            Target::new(12, 0).unwrap().admit_execution(&execution),
            Err(KernelCallError::Invalid { message })
                if message == "cuTile execution has not been qualified for compute capability `12.0`",
        ));
        assert!(matches!(
            target.admit_execution(&execution),
            Err(KernelCallError::Invalid { message })
                if message == "cuTile requires exact device compute capability `12.1`",
        ));
        let execution = facts_with("cuda 12090", devices());
        assert!(matches!(target.admit_execution(&execution), Err(KernelCallError::Invalid { message })
            if message == "cuTile requires the pinned CUDA 13.4 PJRT platform and FFI ABI"));
        let execution = facts_with("cuda 13040", Vec::new());
        assert!(matches!(target.admit_execution(&execution), Err(KernelCallError::Invalid { message })
            if message == "cuTile requires the pinned CUDA 13.4 PJRT platform and FFI ABI"));
    }
}
