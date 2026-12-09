//! XLA custom calls for cuTile output through the shared CUDA artifact handler.
//!
//! The adapter owns source compilation, its manifest, and physical argument expansion. This integration validates
//! logical array types and actual execution devices, then delegates artifact persistence and launch to the existing
//! CUDA adapter. Neither loading an executable nor executing it requires the Python compiler.

use ryft_core::{CustomCallOperation, EffectClass, Typed};
use ryft_kernels::VerifiedKernel;
use ryft_xla::{KernelCustomCallAdapter, KernelCustomCallError, KernelExecutionFacts, KernelTarget};
use sha2::{Digest, Sha256};

use crate::kernels::cutile::{
    Argument, COMPILER_SCHEMA_VERSION, CUDA_TILE_VERSION, CompiledKernel, TILEIRAS_VERSION, Target,
};
use crate::xla::{CUDA_KERNEL_CUSTOM_CALL_TARGET, CudaKernelCustomCallAdapter, CudaKernelParameterBinding};

// TODO(eaplatanios): Review this module.

/// Adapts a validated cuTile artifact for the session's CUDA launcher, which requires the CUDA
/// kernel runtime of [`runtime_provider`](crate::xla::runtime_provider).
#[derive(Copy, Clone, Debug, Default)]
pub struct CuTileCustomCallAdapter;

impl KernelCustomCallAdapter<CompiledKernel> for CuTileCustomCallAdapter {
    fn configuration_key(&self) -> Result<Vec<u8>, KernelCustomCallError> {
        // The legacy label is part of persisted compiler binding identities.
        Ok(format!(
            "cuTile embedding 1; compiler schema {COMPILER_SCHEMA_VERSION}; cuda-tile {CUDA_TILE_VERSION}; \
             tileiras {TILEIRAS_VERSION}; cutile_python_v2; cuda envelope 1; static i32 shapes and strides"
        )
        .into_bytes())
    }

    fn custom_call(
        &self,
        kernel: &VerifiedKernel<'_>,
        output: &CompiledKernel,
    ) -> Result<CustomCallOperation, KernelCustomCallError> {
        if output.semantic_key() != kernel.definition().semantic_key()? {
            return Err(KernelCustomCallError::Invalid {
                message: "cuTile artifact belongs to a different kernel definition".to_owned(),
            });
        }
        let logical = kernel.definition().operation();
        if !logical.prefetch_types().is_empty() {
            return Err(KernelCustomCallError::Invalid {
                message: "cuTile requires scalar prefetch specialization before custom call construction".to_owned(),
            });
        }
        let types = logical.parameters().iter().map(|parameter| parameter.r#type().into_owned()).collect::<Vec<_>>();
        if output.parameter_types() != types {
            return Err(KernelCustomCallError::Invalid {
                message: "cuTile parameter types differ from the logical kernel boundary".to_owned(),
            });
        }
        let parameters = output
            .arguments()
            .iter()
            .map(|argument| match *argument {
                Argument::Array(index) => CudaKernelParameterBinding::Array(index),
                Argument::I32(value) => CudaKernelParameterBinding::I32(value),
            })
            .collect();
        let adapter =
            CudaKernelCustomCallAdapter::from_parameters(CUDA_KERNEL_CUSTOM_CALL_TARGET.to_owned(), parameters)
                .with_row_major_layouts(true)
                .with_assertions(
                    kernel.definition().body().effects().classes().contains(EffectClass::OrderedAssertion),
                );
        Ok(adapter
            .custom_call(kernel, output.artifact())?
            .with_attribute("ryft.cutile.schema", i64::from(COMPILER_SCHEMA_VERSION))
            .with_attribute("ryft.cutile.configuration", hex::encode(Sha256::digest(output.configuration_key()))))
    }
}

impl KernelTarget for Target {
    fn admit_execution(&self, facts: &KernelExecutionFacts) -> Result<(), KernelCustomCallError> {
        if !facts.platform_name().eq_ignore_ascii_case("cuda")
            || facts.platform_version() != "cuda 13040"
            || !facts.has_ffi_extension()
            || facts.pjrt_version() != ryft_pjrt::VERSION
            || facts.devices().is_empty()
        {
            return Err(KernelCustomCallError::Invalid {
                message: "cuTile requires the pinned CUDA 13.4 PJRT platform and FFI ABI".to_owned(),
            });
        }
        let (major, minor) = self.compute_capability();
        let capability = format!("{major}.{minor}");
        for device in facts.devices() {
            if device.attributes().get("compute_capability") != Some(&ryft_pjrt::Value::String(capability.clone())) {
                return Err(KernelCustomCallError::Invalid {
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

    use pretty_assertions::assert_eq;
    #[cfg(feature = "cutile-compiler")]
    use ryft_kernels::{KernelCompilationError, KernelCompiler, KernelSchedule};
    #[cfg(feature = "cutile-compiler")]
    use ryft_xla::KernelCompilerBinding;
    use ryft_xla::KernelDeviceFacts;
    #[cfg(feature = "cutile-compiler")]
    use serde::Serialize;

    #[cfg(feature = "cutile-compiler")]
    use crate::kernels::cutile::{Compiler, Error, NVCC_VERSION, NVVM_VERSION, Options};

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
                "cuTile embedding 1; compiler schema 1; cuda-tile 1.5.0; ",
                "tileiras 13.3.36; cutile_python_v2; cuda envelope 1; static i32 shapes and strides",
            )
        );
    }

    // The loader of `ryft_xla::KernelAotBundle` rejects a bundle whose recorded binding configuration differs from
    // that of the binding it loads with, which `ryft-xla` covers. This test covers the cuTile part, which is that a
    // binding of the current compiler differs from one of an earlier lowering of the same exporter.
    #[cfg(feature = "cutile-compiler")]
    #[test]
    fn test_kernel_compiler_binding_configuration_cu_tile_historical_lowering() {
        /// Configuration record of earlier revisions, in their field order, which identifies the bundled exporter
        /// but not the Rust lowering that generated the cuTile source.
        #[derive(Serialize)]
        struct HistoricalConfiguration {
            schema: u32,
            cuda_tile: &'static str,
            tileiras: &'static str,
            nvcc: &'static str,
            nvvm: &'static str,
            target: Target,
            python: PathBuf,
            pipeline_stages: Option<usize>,
            buffering_depth: Option<usize>,
            maximum_scratch_bytes: Option<usize>,
            worker_sha256: String,
        }

        /// Stands in for the producer of a recorded configuration, by reporting that configuration as its key.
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

        let target = Target::new(12, 1).unwrap();
        let python = PathBuf::from("/explicit/python");
        let compiler = Compiler::new(python.clone());
        let current = compiler.configuration_key(&target, &Options::default(), &KernelSchedule::default()).unwrap();
        let worker = serde_json::from_slice::<serde_json::Value>(&current).unwrap()["worker_sha256"].clone();

        // An earlier revision lowered an unsharded 32×32 `BF16_BF16_F32` dot to the default `ct.mma`, which the
        // current lowering rejects. It recorded this configuration for the same exporter, target, and schedule.
        let historical = serde_json::to_vec(&HistoricalConfiguration {
            schema: 1,
            cuda_tile: CUDA_TILE_VERSION,
            tileiras: TILEIRAS_VERSION,
            nvcc: NVCC_VERSION,
            nvvm: NVVM_VERSION,
            target: target.clone(),
            python,
            pipeline_stages: None,
            buffering_depth: None,
            maximum_scratch_bytes: None,
            worker_sha256: worker.as_str().unwrap().to_owned(),
        })
        .unwrap();

        // The current record differs from it only by its last field, which identifies the Rust lowering.
        let lowering = serde_json::from_slice::<serde_json::Value>(&current).unwrap()["lowering_sha256"].clone();
        let mut expected = historical[..historical.len() - 1].to_vec();
        expected.extend_from_slice(format!(",\"lowering_sha256\":{lowering}}}").as_bytes());
        assert_eq!(current, expected);

        // A binding of the historical producer therefore has another configuration than one of the current compiler,
        // so a bundle of the historical producer does not load with the current binding.
        let historical = KernelCompilerBinding::new(
            RecordedProducer(historical),
            target.clone(),
            Options::default(),
            KernelSchedule::default(),
            CuTileCustomCallAdapter,
            1,
        )
        .unwrap();
        let fresh = KernelCompilerBinding::new(
            compiler,
            target,
            Options::default(),
            KernelSchedule::default(),
            CuTileCustomCallAdapter,
            1,
        )
        .unwrap();
        assert_ne!(historical.configuration(), fresh.configuration());
    }

    #[test]
    fn test_target_admit_execution() {
        let target = Target::new(12, 1).unwrap();
        target.admit_execution(&facts()).unwrap();
        assert!(matches!(
            Target::new(12, 0).unwrap().admit_execution(&facts()),
            Err(KernelCustomCallError::Invalid { message })
                if message == "cuTile requires exact device compute capability `12.0`",
        ));
        let execution = facts_with("cuda 12090", devices());
        assert!(matches!(target.admit_execution(&execution), Err(KernelCustomCallError::Invalid { message })
            if message == "cuTile requires the pinned CUDA 13.4 PJRT platform and FFI ABI"));
        let execution = facts_with("cuda 13040", Vec::new());
        assert!(matches!(target.admit_execution(&execution), Err(KernelCustomCallError::Invalid { message })
            if message == "cuTile requires the pinned CUDA 13.4 PJRT platform and FFI ABI"));
    }
}
