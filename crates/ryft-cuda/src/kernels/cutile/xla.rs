//! XLA custom calls for cuTile [`CompiledKernel`] output through the shared CUDA artifact handler.
//!
//! The cuTile compiler in [`crate::kernels::cutile`] owns compilation, its manifest, and physical argument expansion.
//! [`CuTileCustomCallAdapter`] validates logical array types and kernel identity against the [`VerifiedKernel`]
//! boundary and delegates custom call construction and payload persistence to [`CudaKernelCustomCallAdapter`].
//! A [`KernelCompilerBinding`](ryft_xla::KernelCompilerBinding) checks the [`Target`] against live
//! [`KernelExecutionFacts`], requiring an exact compute capability match on every device. The binding
//! supplies a private CUDA launcher for locally compiled kernels. When embedding an artifact directly,
//! use [`KernelTarget::admit_execution`] to check those facts before execution. The
//! [`CudaKernelLauncher`](crate::CudaKernelLauncher) used by [`runtime_provider`]
//! accepts ordinary cubins on the same major revision with an equal or newer minor revision.
//!
//! Direct manifest restoration via [`CompiledKernel::from_manifest`] validates the recorded compiler configuration and
//! lowers the [`VerifiedKernel`] again to verify that the emitted Tile IR or PTX matches the recorded source digest.
//! Before loading the native executable, [`Session::load_kernel`](ryft_xla::Session::load_kernel) checks the compiler
//! and adapter configuration against the [`ryft_xla::CompiledKernel`]. Neither route requires the compiler to run.

use std::any::TypeId;
use std::borrow::Cow;

use ryft_core::{CustomCallOperation, EffectClass, Typed};
use ryft_kernels::{NoKernelExtension, VerifiedKernel};
use ryft_pjrt::{VERSION, Value};
use ryft_xla::{KernelCallError, KernelCustomCallAdapter, KernelExecutionFacts, KernelRuntime, KernelTarget};

use crate::kernels::cutile::intrinsics::CuTileExtension;
use crate::kernels::cutile::{COMPILER_SCHEMA_VERSION, CompiledKernel, Compiler, Target, TileIntrinsic};
use crate::xla::pjrt::parse_cuda_version;
use crate::xla::{CUDA_KERNEL_CUSTOM_CALL_TARGET, CudaKernelCustomCallAdapter, runtime_provider};

/// Adapts a validated cuTile [`CompiledKernel`] into a [`CustomCallOperation`] via [`CudaKernelCustomCallAdapter`]
/// targeting [`CUDA_KERNEL_CUSTOM_CALL_TARGET`], which launches through the session's
/// [`CudaKernelLauncher`](crate::CudaKernelLauncher). The cuTile compiler binding supplies
/// the runtime for locally compiled portable kernels and [`TileIntrinsic`] kernels.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct CuTileCustomCallAdapter;

impl<E: CuTileExtension> KernelCustomCallAdapter<CompiledKernel, E> for CuTileCustomCallAdapter {
    fn configuration_key(&self) -> Result<Vec<u8>, KernelCallError> {
        Ok(format!(
            "cuTile embedding 1; compiler schema {COMPILER_SCHEMA_VERSION}; cutile_python_v2; \
             CUDA envelope {} with {}; static i32 shapes and strides",
            CudaKernelCustomCallAdapter::ENVELOPE_VERSION,
            CudaKernelCustomCallAdapter::PAYLOAD_SCHEMA,
        )
        .into_bytes())
    }

    fn custom_call(
        &self,
        kernel: &VerifiedKernel<'_, E>,
        output: &CompiledKernel,
    ) -> Result<CustomCallOperation, KernelCallError> {
        let logical = kernel.definition().operation();
        let types = logical.parameters().iter().map(|parameter| parameter.r#type());
        if types.ne(output.parameter_types().iter().map(Cow::Borrowed)) {
            return Err(KernelCallError::Invalid {
                message: "cuTile parameter types differ from the logical kernel boundary".to_owned(),
            });
        }

        if output.semantic_key() != kernel.definition().semantic_key()? {
            return Err(KernelCallError::Invalid {
                message: "cuTile artifact belongs to a different kernel definition".to_owned(),
            });
        }

        // Preserve the XLA assertion token chain of the verified program even when lowering proves a scalar index valid
        // or clamps it to its declared range.
        let assertions = kernel.effects().classes().contains(EffectClass::OrderedAssertion);
        CudaKernelCustomCallAdapter::from_parameters(CUDA_KERNEL_CUSTOM_CALL_TARGET, output.arguments())
            .with_row_major_layouts(true)
            .with_assertions(assertions)
            .custom_call(kernel, output.artifact())
    }

    #[inline]
    fn accepts_cached_call(&self, kernel: &VerifiedKernel<'_, E>, call: &CustomCallOperation) -> bool {
        call.target_name() == CUDA_KERNEL_CUSTOM_CALL_TARGET
            && CudaKernelCustomCallAdapter::from_custom_call(kernel, call).is_ok()
    }
}

impl KernelTarget for Target {
    fn admit_execution(&self, facts: &KernelExecutionFacts) -> Result<(), KernelCallError> {
        if !facts.platform_name().eq_ignore_ascii_case("cuda") || parse_cuda_version(facts.platform_version()).is_err()
        {
            return Err(KernelCallError::Invalid {
                message: "cuTile requires a CUDA 12.0 or newer PJRT platform".to_owned(),
            });
        }

        if !facts.has_ffi_extension()
            || facts.pjrt_version().major != VERSION.major
            || facts.pjrt_version().minor < VERSION.minor
        {
            return Err(KernelCallError::Invalid {
                message: "cuTile requires a compatible PJRT FFI extension".to_owned(),
            });
        }

        if facts.devices().is_empty() {
            return Err(KernelCallError::Invalid {
                message: "cuTile execution requires at least one CUDA device".to_owned(),
            });
        }

        let (major, minor) = self.compute_capability();
        let capability = Value::String(format!("{major}.{minor}"));
        for device in facts.devices() {
            if device.attributes().get("compute_capability") != Some(&capability) {
                return Err(KernelCallError::Invalid {
                    message: format!("cuTile requires exact device compute capability `{major}.{minor}`"),
                });
            }
        }

        Ok(())
    }

    fn runtime(&self, extension: TypeId) -> Option<KernelRuntime> {
        if extension != TypeId::of::<NoKernelExtension>() && extension != TypeId::of::<TileIntrinsic>() {
            return None;
        }

        // SAFETY: The cuTile compiler owns the image and physical parameter expansion. Native overrides require
        // a trusted PTX binding. XLA keeps this provider private to locally selected calls, excludes graph capture
        // and retains the launch resources through device completion.
        Some(unsafe { KernelRuntime::new::<Compiler, CuTileCustomCallAdapter>(runtime_provider()) })
    }
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, HashMap};

    use pretty_assertions::assert_eq;

    use ryft_core::{
        ArrayIrOperation, ArrayType, Context, CustomCallInputOutputAlias, DataType, DimensionBounds,
        DimensionFromScalarOperation, DimensionToScalarOperation, DimensionVariable, EffectClass, ReferenceRead,
        ReferenceWrite,
    };
    use ryft_kernels::{Grid, KernelCallOperation, KernelDefinition, KernelParameter, KernelParameterAccess};
    use ryft_pjrt::Version;
    use ryft_xla::{KernelCustomCall, KernelDeviceFacts, RUNTIME_REQUIREMENTS_ATTRIBUTE};

    use crate::kernels::cutile::Options;
    use crate::kernels::cutile::tests::{
        cache_update, fixture_output, fixture_output_for, fixture_output_with_options, intrinsic_product,
        partial_matmul, selected_rows, split_copy,
    };
    use crate::launches::tests::split_sum;
    use crate::xla::tests::embedded_artifact;

    use super::*;

    /// Returns device facts reporting `capability` under the `compute_capability` PJRT device attribute.
    fn device(capability: &str) -> KernelDeviceFacts {
        KernelDeviceFacts::new(
            "GPU",
            BTreeMap::from([("compute_capability".to_owned(), Value::String(capability.to_owned()))]),
        )
    }

    /// Returns execution facts for `platform_version` and `devices` without opening a native PJRT client.
    fn facts_with(platform_version: &str, devices: Vec<KernelDeviceFacts>) -> KernelExecutionFacts {
        KernelExecutionFacts::new("CUDA", platform_version, VERSION, true, BTreeMap::new(), devices)
    }

    #[test]
    fn test_cu_tile_custom_call_adapter_configuration_key() {
        let adapter = <CuTileCustomCallAdapter as Default>::default();
        assert_eq!(adapter, CuTileCustomCallAdapter);
        assert_eq!(format!("{adapter:?}"), "CuTileCustomCallAdapter");
        let adapters = HashMap::from([(adapter, "cutile")]);
        assert_eq!(adapters.get(&CuTileCustomCallAdapter), Some(&"cutile"));

        assert_eq!(
            String::from_utf8(KernelCustomCallAdapter::<CompiledKernel>::configuration_key(&adapter).unwrap()).unwrap(),
            format!(
                "cuTile embedding 1; compiler schema {}; cutile_python_v2; \
                 CUDA envelope {} with binary image and effective input and output layouts; \
                 static i32 shapes and strides",
                COMPILER_SCHEMA_VERSION,
                CudaKernelCustomCallAdapter::ENVELOPE_VERSION,
            ),
        );
    }

    #[test]
    fn test_cu_tile_custom_call_adapter_custom_call() {
        let (definition, output) = fixture_output();
        let verified = definition.verify().unwrap();
        let raw = CuTileCustomCallAdapter.custom_call(&verified, &output).unwrap();

        assert_eq!(raw.effect_class(), None);
        assert_eq!(raw.target_name(), CUDA_KERNEL_CUSTOM_CALL_TARGET);
        assert_eq!(raw.input_output_aliases(), &[CustomCallInputOutputAlias::new(0, 0)]);
        assert_eq!(
            raw.attributes().iter().map(|(name, _)| name.as_str()).collect::<Vec<_>>(),
            [RUNTIME_REQUIREMENTS_ATTRIBUTE, "ryft.cuda.image", "ryft.cuda.metadata", "ryft.cuda.sha256"],
        );

        let (decoded, artifact) = CudaKernelCustomCallAdapter::from_custom_call(&verified, &raw).unwrap();
        assert_eq!(decoded.parameters(), output.arguments());
        assert!(decoded.row_major_layouts());
        assert!(!decoded.assertions());
        assert_eq!(&artifact, output.artifact());

        let custom_call =
            KernelCustomCall::from_output(&verified, output.configuration_key(), &output, &CuTileCustomCallAdapter)
                .unwrap();
        assert!(CuTileCustomCallAdapter.accepts_cached_call(&verified, custom_call.operation()));
        assert_eq!(
            CudaKernelCustomCallAdapter::from_custom_call(&verified, custom_call.operation()).unwrap().0,
            decoded,
        );
    }

    #[test]
    fn test_cu_tile_custom_call_adapter_custom_call_intrinsics() {
        let definition = intrinsic_product();
        let kernel = definition.verify().unwrap();
        let output = fixture_output_for(&kernel);
        let call = CuTileCustomCallAdapter.custom_call(&kernel, &output).unwrap();
        assert_eq!(call.effect_class(), None);
        assert_eq!(call.target_name(), CUDA_KERNEL_CUSTOM_CALL_TARGET);
        assert!(call.input_output_aliases().is_empty());

        let (adapter, artifact) = CudaKernelCustomCallAdapter::from_custom_call(&kernel, &call).unwrap();
        assert_eq!(adapter.parameters(), output.arguments());
        assert_eq!(&artifact, output.artifact());
    }

    #[test]
    fn test_cu_tile_custom_call_adapter_custom_call_split_copy() {
        let definition = split_copy(1 << 20);
        let verified = definition.verify().unwrap();
        let output = fixture_output_for(&verified);
        let call = CuTileCustomCallAdapter.custom_call(&verified, &output).unwrap();

        // XLA provides functional buffers. Reconstructing the same call for direct use restores the span checks.
        let executable = embedded_artifact(&call);
        assert!(executable.input_snapshots().is_none());
        let (_, direct) = CudaKernelCustomCallAdapter::from_custom_call(&verified, &call).unwrap();
        assert!(direct.input_snapshots().is_some());
        assert_eq!(&direct, output.artifact());

        // A custom grid must still use the full snapshot after recovering an artifact from the envelope.
        let dimensions = direct.launch_dimensions().with_grid([512, 1, 1]).unwrap();
        let variant = direct.with_launch_dimensions(dimensions);
        let adapter = CudaKernelCustomCallAdapter::from_parameters(CUDA_KERNEL_CUSTOM_CALL_TARGET, output.arguments())
            .with_row_major_layouts(true);
        let call = adapter.custom_call(&verified, &variant).unwrap();
        let (_, restored) = CudaKernelCustomCallAdapter::from_custom_call(&verified, &call).unwrap();
        assert_eq!(restored.input_snapshots().unwrap().section_output(dimensions), None);
        assert_eq!(restored, variant);
    }

    #[test]
    fn test_cu_tile_custom_call_adapter_custom_call_split_sum() {
        let sum = split_sum(1 << 20, true);
        let copy = split_sum(1 << 20, false);
        let sum = sum.verify().unwrap();
        let copy = copy.verify().unwrap();
        let output = fixture_output_for(&sum);

        // Both bodies declare the same arrays. Restoring the sum as a copy could drop the second input's snapshot and
        // enable sections that advance just the first input and the output.
        let raw = CuTileCustomCallAdapter.custom_call(&sum, &output).unwrap();
        assert!(matches!(
            CudaKernelCustomCallAdapter::from_custom_call(&copy, &raw),
            Err(KernelCallError::Invalid { message })
                if message == "ambiguous CUDA snapshot bindings require an annotated kernel call",
        ));

        // The generic adapter must also reject the mismatch before attaching the copy's identity.
        let adapter = CudaKernelCustomCallAdapter::from_parameters(CUDA_KERNEL_CUSTOM_CALL_TARGET, output.arguments())
            .with_row_major_layouts(true);
        assert!(matches!(
            adapter.custom_call(&copy, output.artifact()),
            Err(KernelCallError::Invalid { message })
                if message == "the CUDA snapshot bindings differ from the verified kernel",
        ));

        let call =
            KernelCustomCall::from_output(&sum, output.configuration_key(), &output, &CuTileCustomCallAdapter).unwrap();
        let (_, restored) = CudaKernelCustomCallAdapter::from_custom_call(&sum, call.operation()).unwrap();
        assert_eq!(&restored, output.artifact());
        assert!(matches!(
            CudaKernelCustomCallAdapter::from_custom_call(&copy, call.operation()),
            Err(KernelCallError::Invalid { message })
                if message == "kernel semantic digest differs from the verified definition",
        ));
    }

    #[test]
    fn test_cu_tile_custom_call_adapter_custom_call_rejects_mismatched_kernels() {
        let (definition, output) = fixture_output();
        let mismatched_parameter_call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![
                KernelParameter::whole_array(
                    ArrayType::new_static(DataType::I32, [2, 4]),
                    KernelParameterAccess::ReadWrite,
                )
                .unwrap(),
            ],
        )
        .unwrap();

        let mismatched_parameter: KernelDefinition =
            KernelDefinition::trace(mismatched_parameter_call, |(references, _)| {
                references[0].write(&references[0].read()?)
            })
            .unwrap();
        let mismatched_parameter = mismatched_parameter.verify().unwrap();

        assert!(matches!(
            CuTileCustomCallAdapter.custom_call(&mismatched_parameter, &output),
            Err(KernelCallError::Invalid { message })
                if message == "cuTile parameter types differ from the logical kernel boundary",
        ));

        // Reject an artifact compiled from a different body with the same logical parameter boundary.
        let mismatched_body: KernelDefinition =
            KernelDefinition::trace(definition.operation().clone(), |(references, _)| {
                let value = references[0].read()?;
                references[0].write(&value)?;
                references[0].write(&value)
            })
            .unwrap();
        let mismatched_body = mismatched_body.verify().unwrap();

        assert!(matches!(
            CuTileCustomCallAdapter.custom_call(&mismatched_body, &output),
            Err(KernelCallError::Invalid { message })
                if message == "cuTile artifact belongs to a different kernel definition",
        ));
    }

    #[test]
    fn test_cu_tile_custom_call_adapter_custom_call_preserves_assertions() {
        // Every unsigned 32-bit value fits the dimension bounds, so the conversion itself cannot fail.
        let dimension_call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![
                KernelParameter::whole_array(ArrayType::scalar(DataType::U32), KernelParameterAccess::ReadOnly)
                    .unwrap(),
                KernelParameter::whole_array(ArrayType::scalar(DataType::I64), KernelParameterAccess::WriteOnly)
                    .unwrap(),
            ],
        )
        .unwrap();

        let dimension_definition: KernelDefinition = KernelDefinition::trace(dimension_call, |(references, _)| {
            let context = references[0].context();
            let raw = references[0].read()?;
            let dimension = context
                .bind(
                    ArrayIrOperation::DimensionFromScalar(DimensionFromScalarOperation::new(
                        DimensionVariable::new("d", DimensionBounds::unbounded()).into(),
                    )),
                    vec![],
                    std::slice::from_ref(&raw),
                )?
                .remove(0);

            let scalar = context
                .bind(
                    ArrayIrOperation::DimensionToScalar(DimensionToScalarOperation),
                    vec![],
                    std::slice::from_ref(&dimension),
                )?
                .remove(0);
            references[1].write(&scalar)
        })
        .unwrap();

        let dimension_verified = dimension_definition.verify().unwrap();
        let dimension_output = fixture_output_for(&dimension_verified);
        let dimension_raw = CuTileCustomCallAdapter.custom_call(&dimension_verified, &dimension_output).unwrap();
        assert_eq!(dimension_raw.effect_class(), Some(EffectClass::OrderedAssertion));
        let (dimension_decoded, _) =
            CudaKernelCustomCallAdapter::from_custom_call(&dimension_verified, &dimension_raw).unwrap();
        assert!(dimension_decoded.assertions());

        // Loop bounds justify the two checked tile indices, but the enclosing call still sequences assertions.
        let product = partial_matmul();
        let verified = product.verify().unwrap();
        let output = fixture_output_for(&verified);
        let raw = CuTileCustomCallAdapter.custom_call(&verified, &output).unwrap();
        assert_eq!(raw.effect_class(), Some(EffectClass::OrderedAssertion));
        assert!(CudaKernelCustomCallAdapter::from_custom_call(&verified, &raw).unwrap().0.assertions());

        // Limiting an index at runtime must preserve the same token chain as a proven conversion.
        let rows = selected_rows();
        let verified = rows.verify().unwrap();
        let output = fixture_output_with_options(&verified, &Options::new().with_clamped_indices(true));
        let raw = CuTileCustomCallAdapter.custom_call(&verified, &output).unwrap();
        assert_eq!(raw.effect_class(), Some(EffectClass::OrderedAssertion));
        assert!(CudaKernelCustomCallAdapter::from_custom_call(&verified, &raw).unwrap().0.assertions());
    }

    #[test]
    fn test_cu_tile_custom_call_adapter_custom_call_cache_update() {
        // The custom call must alias its result to the cache to retain elements outside the selected dynamic row.
        // The constant tile coordinates need no assertion.
        let definition = cache_update();
        let verified = definition.verify().unwrap();
        let output = fixture_output_for(&verified);
        let raw = CuTileCustomCallAdapter.custom_call(&verified, &output).unwrap();

        assert_eq!(raw.effect_class(), None);
        assert_eq!(raw.input_output_aliases(), &[CustomCallInputOutputAlias::new(2, 0)]);

        let (decoded, artifact) = CudaKernelCustomCallAdapter::from_custom_call(&verified, &raw).unwrap();
        assert!(!decoded.assertions());
        assert_eq!(decoded.parameters(), output.arguments());
        assert_eq!(&artifact, output.artifact());
    }

    #[test]
    fn test_target_runtime() {
        let target = Target::new(12, 1).unwrap();
        assert!(target.runtime(TypeId::of::<NoKernelExtension>()).is_some());
        assert!(target.runtime(TypeId::of::<TileIntrinsic>()).is_some());
        assert!(target.runtime(TypeId::of::<()>()).is_none());
    }

    #[test]
    fn test_target_admit_execution() {
        // Admit CUDA 12.0, CUDA 12.9, and CUDA 13.4 PJRT platforms across supported target architectures when all
        // devices match.
        for platform_version in ["cuda 12000", "cuda 12090", "cuda 13040"] {
            for (major, minor) in [(8, 0), (9, 0), (10, 0), (12, 1)] {
                let target = Target::new(major, minor).unwrap();
                let capability = format!("{major}.{minor}");
                let execution = facts_with(platform_version, vec![device(&capability), device(&capability)]);
                assert_eq!(target.admit_execution(&execution), Ok(()));
            }
        }

        // Admit newer PJRT minor versions on the same major API version.
        let target = Target::new(12, 1).unwrap();
        let newer_minor = KernelExecutionFacts::new(
            "cuda",
            "CUDA 13040",
            Version { major: VERSION.major, minor: VERSION.minor + 1 },
            true,
            BTreeMap::new(),
            vec![device("12.1")],
        );
        assert_eq!(target.admit_execution(&newer_minor), Ok(()));

        // Reject non-CUDA PJRT platforms.
        for platform_name in ["cpu", "rocm"] {
            let execution = KernelExecutionFacts::new(
                platform_name,
                "cuda 13040",
                VERSION,
                true,
                BTreeMap::new(),
                vec![device("12.1")],
            );
            assert!(matches!(
                target.admit_execution(&execution),
                Err(KernelCallError::Invalid { message })
                    if message == "cuTile requires a CUDA 12.0 or newer PJRT platform",
            ));
        }

        // Reject CUDA 11 and malformed PJRT platform versions.
        for platform_version in ["cuda 11080", "cuda 13.4", ""] {
            let execution = facts_with(platform_version, vec![device("12.1")]);
            assert!(matches!(
                target.admit_execution(&execution),
                Err(KernelCallError::Invalid { message })
                    if message == "cuTile requires a CUDA 12.0 or newer PJRT platform",
            ));
        }

        // Reject missing FFI extensions and incompatible PJRT major or older minor versions.
        let missing_ffi =
            KernelExecutionFacts::new("CUDA", "cuda 13040", VERSION, false, BTreeMap::new(), vec![device("12.1")]);
        assert!(matches!(
            target.admit_execution(&missing_ffi),
            Err(KernelCallError::Invalid { message })
                if message == "cuTile requires a compatible PJRT FFI extension",
        ));

        let mut incompatible_versions = vec![
            Version { major: VERSION.major + 1, minor: VERSION.minor },
            Version { major: VERSION.major + 1, minor: VERSION.minor + 1 },
        ];
        if let Some(older_minor) = VERSION.minor.checked_sub(1) {
            incompatible_versions.push(Version { major: VERSION.major, minor: older_minor });
        }

        for incompatible_version in incompatible_versions {
            let execution = KernelExecutionFacts::new(
                "CUDA",
                "cuda 13040",
                incompatible_version,
                true,
                BTreeMap::new(),
                vec![device("12.1")],
            );

            assert!(matches!(
                target.admit_execution(&execution),
                Err(KernelCallError::Invalid { message })
                    if message == "cuTile requires a compatible PJRT FFI extension",
            ));
        }

        // Reject empty device lists.
        let empty_devices = facts_with("cuda 13040", Vec::new());
        assert!(matches!(
            target.admit_execution(&empty_devices),
            Err(KernelCallError::Invalid { message })
                if message == "cuTile execution requires at least one CUDA device",
        ));

        // Reject devices with missing, non-string, or mismatched compute capabilities, including heterogeneous meshes.
        for devices in [
            vec![device("10.0")],
            vec![device("12.1"), device("10.0")],
            vec![KernelDeviceFacts::new("GPU", BTreeMap::new())],
            vec![KernelDeviceFacts::new("GPU", BTreeMap::from([("compute_capability".to_owned(), Value::I64(121))]))],
        ] {
            let execution = facts_with("cuda 13040", devices);
            assert!(matches!(
                target.admit_execution(&execution),
                Err(KernelCallError::Invalid { message })
                    if message == "cuTile requires exact device compute capability `12.1`",
            ));
        }
    }
}
