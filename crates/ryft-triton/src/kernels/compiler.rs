//! Native compilation and concrete device artifact validation.

use std::num::NonZeroUsize;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

#[cfg(any(feature = "cuda", test))]
use std::fmt::Write;
#[cfg(feature = "cuda")]
use std::fs::{self, File};
#[cfg(feature = "cuda")]
use std::io::{self, Read};
#[cfg(all(feature = "cuda", unix))]
use std::os::unix::fs::PermissionsExt;
#[cfg(feature = "cuda")]
use std::process::{Command, Stdio};

use serde_json::{Value, json};

use ryft_core::{ArrayIrOperation, ArrayOperation, ArrayType, EffectClass, Typed};
use ryft_kernels::{
    KERNEL_CALL_OPERATION_NAME, KernelCompilationError, KernelCompiler, KernelCompilerConfiguration,
    KernelCompilerReport, KernelInstructionLocation, KernelOperation, KernelSchedule, KernelSetting, VerifiedKernel,
};
use ryft_mlir::{Context, StringRef};
use ryft_xla_sys::JAX_COMMIT;
use ryft_xla_sys::triton::{RYFT_XLA_Triton_Get_Versions, RYFT_XLA_Triton_Versions, RYFT_XLA_Triton_Versions_Destroy};

#[cfg(feature = "cuda")]
use ryft_cuda::{
    CudaArtifactFormat, CudaKernelAbi, CudaKernelArtifact, CudaKernelLaunchDimensions, CudaKernelParameterType,
};
#[cfg(feature = "rocm")]
use ryft_rocm::{RocmKernelArtifact, RocmKernelLaunchDimensions};
#[cfg(any(feature = "cuda", feature = "rocm"))]
use ryft_xla_sys::triton::{
    RYFT_XLA_Triton_Compile, RYFT_XLA_Triton_Compile_Args, RYFT_XLA_Triton_Compile_Args_Destroy,
};

use crate::kernels::lowering::arrays::validate_dot;
use crate::kernels::{
    COMPILER_SCHEMA_VERSION, CompiledKernel, Error, Options, TRITON_VERSION, Target, XLA_VERSION, lowering,
    lowering_sha256,
};

#[cfg(feature = "cuda")]
use crate::kernels::CUDA_POINTER_ALIGNMENT;
#[cfg(any(feature = "cuda", feature = "rocm"))]
use crate::kernels::{Artifact, InstructionCounts};

/// Notice that MLIR prints for the alignment attribute of a pointer parameter, which only Triton's analyses read.
#[cfg(any(feature = "cuda", feature = "rocm", test))]
const ALIGNMENT_NOTICE: &str = "Unhandled parameter attribute 'tt.divisibility'\n";

/// Linked native compiler and optional caller-owned cancellation signal.
///
/// The linked compiler runs in process. CUDA kernels that require PTX 9.4 also run `ptxas` at compile time so drivers
/// with an older PTX parser can load the cubin. Cancellation is observed between stages and before publishing the
/// result. It cannot interrupt a native call or contain native aborts. Recorded configuration supports AOT
/// compatibility checks without compiling.
#[derive(Clone, Debug)]
pub struct Compiler {
    /// Toolchain facts captured before any configuration queries.
    configuration: Configuration,

    /// Cancellation controls submission and publication independently of semantic identity.
    cancellation: Arc<AtomicBool>,
}

impl Compiler {
    /// Captures the linked compiler versions without opening a GPU context. A CUDA-enabled archive can run
    /// `ptxas --version` here. Subsequent configuration queries use this snapshot and launch no compiler process.
    /// The first query requiring these versions reports any failure to read them.
    pub fn new() -> Self {
        let configuration = match linked_versions() {
            Ok(versions) => Configuration::Linked(versions),
            Err(error) => Configuration::Unavailable(error.to_string()),
        };
        Self { configuration, cancellation: Arc::default() }
    }

    /// Restores validated compiler configuration for AOT loading without invoking the compiler or a GPU runtime. This
    /// compiler can check compatibility but cannot compile new kernels. Records establish compatibility without
    /// authenticating native code or its producer.
    ///
    /// # Errors
    ///
    /// Returns an error for a malformed record, a record larger than 1 MiB, a different
    /// [Rust lowering](lowering_sha256) or an incompatible toolchain, target, schedule or [options](Options).
    pub fn from_configuration(bytes: &[u8]) -> Result<Self, Error> {
        if bytes.len() > 1024 * 1024 {
            return Err(Error::Invalid { message: "compiler configuration exceeds 1 MiB".into() });
        }

        let configuration: Value = serde_json::from_slice(bytes)?;
        let fields = configuration
            .as_object()
            .ok_or_else(|| Error::Invalid { message: "compiler configuration must be an object".into() })?;
        let expected = [
            "schema",
            "versions",
            "lowering_sha256",
            "target",
            "warp_count",
            "limits",
            "pipeline_stages",
            "maximum_scratch_bytes",
        ];
        if fields.len() != expected.len()
            || expected.iter().any(|name| !fields.contains_key(*name))
            || configuration["schema"] != json!(COMPILER_SCHEMA_VERSION)
        {
            return Err(Error::Invalid { message: "invalid recorded compiler configuration".into() });
        }

        // The record was produced by the Rust lowering that its digest identifies. Another lowering may admit other
        // kernels or emit other code for the same kernel, so its records do not describe this compiler.
        if configuration["lowering_sha256"] != json!(lowering_sha256()) {
            return Err(Error::Invalid {
                message: "recorded compiler configuration belongs to a different Triton lowering".into(),
            });
        }

        let target: Target = serde_json::from_value(configuration["target"].clone())?;
        target.validate()?;
        Self::validate_versions(&configuration["versions"], &target)
            .map_err(|error| Error::Invalid { message: error.to_string() })?;

        // Apply the public option bounds to persisted values too. Zero is invalid for every resource limit.
        let limits = &configuration["limits"];
        let [instructions, tile_elements, artifact_bytes, diagnostic_bytes] =
            ["maximum_instructions", "maximum_tile_elements", "maximum_artifact_bytes", "maximum_diagnostic_bytes"]
                .map(|name| limits[name].as_u64().and_then(|value| usize::try_from(value).ok()).unwrap_or(0));
        let options = Options::default()
            .with_construction_limits(instructions, tile_elements)
            .and_then(|options| options.with_output_limits(artifact_bytes, diagnostic_bytes));
        let stages = configuration["pipeline_stages"].as_u64().unwrap_or(0);
        if !limits.as_object().is_some_and(|fields| fields.len() == 4)
            || options.is_err()
            || !matches!(configuration["warp_count"].as_u64(), Some(1 | 2 | 4 | 8))
            || !(1..=8).contains(&stages)
            || (!configuration["maximum_scratch_bytes"].is_null()
                && configuration["maximum_scratch_bytes"].as_u64().is_none())
        {
            return Err(Error::Invalid { message: "invalid recorded compiler options".into() });
        }

        Ok(Self { configuration: Configuration::Recorded(configuration), cancellation: Arc::default() })
    }

    /// Uses a caller-owned signal checked before native compilation and before publishing its result. An in-progress
    /// native call runs to completion even when cancellation is requested.
    pub fn with_cancellation(mut self, cancellation: Arc<AtomicBool>) -> Self {
        self.cancellation = cancellation;
        self
    }

    /// Computes linked compiler and effective toolchain identity, or checks the recorded AOT configuration.
    fn configuration(&self, target: &Target, options: &Options, schedule: &KernelSchedule) -> Result<Value, Error> {
        target.validate()?;
        let stages = schedule.pipeline_stages().map_or(2, |stages| stages.get());
        if stages > 8 || schedule.buffering_depth().is_some() {
            return Err(Error::Invalid {
                message: "Triton supports at most eight pipeline stages and no buffering-depth override".into(),
            });
        }

        let versions = match &self.configuration {
            Configuration::Linked(versions) => {
                target.validate_backend()?;
                let platform = match target {
                    Target::Cuda { .. } => "cuda_available",
                    Target::Rocm { .. } => "rocm_available",
                };
                if versions[platform] != json!(true) {
                    return Err(Error::Unavailable {
                        message: "linked native archive does not include the requested Triton compiler target".into(),
                    });
                }
                Self::validate_versions(versions, target)?;
                versions
            }
            Configuration::Recorded(recorded) => &recorded["versions"],
            Configuration::Unavailable(message) => return Err(Error::Unavailable { message: message.clone() }),
        };

        let configuration = json!({
            "schema": COMPILER_SCHEMA_VERSION, "versions": versions, "lowering_sha256": lowering_sha256(),
            "target": target, "warp_count": options.warp_count(), "pipeline_stages": stages,
            "maximum_scratch_bytes": schedule.maximum_scratch_bytes(),
            "limits": {
                "maximum_instructions": options.maximum_instructions(),
                "maximum_tile_elements": options.maximum_tile_elements(),
                "maximum_artifact_bytes": options.maximum_artifact_bytes(),
                "maximum_diagnostic_bytes": options.maximum_diagnostic_bytes(),
            },
        });

        if let Configuration::Recorded(recorded) = &self.configuration
            && *recorded != configuration
        {
            return Err(Error::Invalid {
                message: "requested options differ from recorded compiler configuration".into(),
            });
        }

        Ok(configuration)
    }

    /// Checks the same linked-source and target toolchain contract for live and recorded configurations.
    fn validate_versions(versions: &Value, target: &Target) -> Result<(), Error> {
        let fixed = json!({
            "schema": COMPILER_SCHEMA_VERSION, "xla": XLA_VERSION, "jax": JAX_COMMIT, "triton": TRITON_VERSION,
            "rocm_device_libs": "53996464fa8d94b182ac4aaa7dc3a109ab524f45",
        });

        let valid_toolchain = match target {
            Target::Cuda { major, .. } => {
                versions["cuda_available"] == json!(true)
                    && cuda_ptx_version(versions).is_some_and(|(version, _)| *major != 11 || version == "9.0")
            }
            Target::Rocm { .. } => {
                // The shared version record includes the CUDA fields even when only ROCm is available.
                versions["rocm_available"] == json!(true)
                    && versions["cuda_toolkit_version"]
                        .as_u64()
                        .is_some_and(|version| version == 0 || (version >= 12000 && version % 10 == 0))
                    && versions["assembler_version"].as_str().is_some_and(|version| {
                        version == "unavailable"
                            || (version.split('.').count() == 3
                                && version
                                    .split('.')
                                    .all(|part| !part.is_empty() && part.bytes().all(|byte| byte.is_ascii_digit())))
                    })
            }
        };

        if !versions.as_object().is_some_and(|fields| fields.len() == 9)
            || fixed.as_object().unwrap().iter().any(|(name, value)| versions[name] != *value)
            || versions["cuda_available"].as_bool().is_none()
            || versions["rocm_available"].as_bool().is_none()
            || !valid_toolchain
        {
            return Err(Error::IncompatibleVersions);
        }

        Ok(())
    }

    /// Rejects unsupported physical buffers and target-specific effects before native compilation.
    fn validate_boundary(kernel: &VerifiedKernel<'_>, target: &Target) -> Result<(), Error> {
        if matches!(target, Target::Rocm { .. })
            && !(1..=64).contains(&kernel.definition().operation().parameters().len())
        {
            return Err(Error::Unsupported {
                operation: KERNEL_CALL_OPERATION_NAME,
                reason: "ROCm requires between one and 64 physical pointer parameters".into(),
            });
        }

        if kernel
            .definition()
            .operation()
            .parameters()
            .iter()
            .any(|parameter| parameter.r#type().static_shape().is_some_and(|shape| shape.dimensions().contains(&0)))
        {
            return Err(Error::Unsupported {
                operation: "array",
                reason: "zero-element physical parameters require an unqualified device pointer contract".into(),
            });
        }

        if matches!(target, Target::Rocm { .. })
            && kernel.definition().body().effects().classes().contains(EffectClass::OrderedAssertion)
        {
            let error = Error::Unsupported {
                operation: "ordered_assertion",
                reason: "AMD assertion hostcall services have not been qualified".into(),
            };
            let body = kernel.definition().body();
            let mut assertions = body.entry_region_ref().effect_occurrences_in_closure(EffectClass::OrderedAssertion);
            if let Some(assertion) = assertions.next() {
                let id = assertion.instruction();
                return Err(error.at_instruction(id, body.instruction(id)?.provenance()));
            }
            return Err(error);
        }

        Ok(())
    }
}

impl Default for Compiler {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl KernelCompilerConfiguration for Compiler {
    type Target = Target;
    type Options = Options;
    type Error = Error;

    fn configuration_key(
        &self,
        target: &Target,
        options: &Options,
        schedule: &KernelSchedule,
    ) -> Result<Vec<u8>, KernelCompilationError<Error>> {
        let configuration = self.configuration(target, options, schedule)?;
        serde_json::to_vec(&configuration).map_err(Error::from).map_err(KernelCompilationError::from)
    }

    fn code_generation_key(
        &self,
        target: &Target,
        options: &Options,
        report: &KernelCompilerReport,
    ) -> Result<Vec<u8>, KernelCompilationError<Error>> {
        // Admission enforces construction limits and the tuning key records the scratch budget separately. Native
        // output limits can still reject a compilation after admission, so trials must distinguish them.
        let mut configuration = self.configuration(target, options, &report.requested_schedule())?;
        configuration["maximum_scratch_bytes"] = Value::Null;
        configuration["limits"]["maximum_instructions"] = Value::Null;
        configuration["limits"]["maximum_tile_elements"] = Value::Null;

        // An explicit stage count can enable pipelining of non-dot loads even when it equals the kernel default.
        for (name, decision) in report.settings() {
            if name.starts_with("pipeline_stages[")
                && let KernelSetting::Applied(stages) = decision
            {
                configuration[name] = Value::String(stages.clone());
            }
        }

        serde_json::to_vec(&configuration).map_err(Error::from).map_err(KernelCompilationError::from)
    }
}

impl KernelCompiler for Compiler {
    type Output = CompiledKernel;

    fn report(
        &self,
        kernel: &VerifiedKernel<'_>,
        target: &Target,
        options: &Options,
        schedule: &KernelSchedule,
    ) -> KernelCompilerReport {
        let _ = target;

        let stages = schedule.pipeline_stages().unwrap_or(NonZeroUsize::new(2).unwrap());
        let mut effective = schedule
            .without_buffering_depth()
            .without_producer_warps()
            .without_persistent_workers()
            .without_pipeline_stages();
        if stages.get() <= 8 {
            effective = effective.with_pipeline_stages(stages);
        }

        let mut overrides = Vec::new();
        let mut report = KernelCompilerReport::new(*schedule, effective)
            .with_setting("warp_count", KernelSetting::Applied(options.warp_count().to_string()))
            .with_dense_body(kernel, |id, operation| match operation {
                KernelOperation::Portable(ArrayIrOperation::While(operation)) => {
                    let stages = operation.pipeline_stages()?;
                    let counted = lowering::CountedLoop::new(kernel, id, Some(stages))?;
                    let instruction = kernel.definition().body().instruction(id).unwrap();
                    let location = KernelInstructionLocation::new(id, instruction.provenance().clone());
                    let requested = format!("tt.num_stages = {stages} at {location}");
                    if let Err(reason) = counted {
                        return Some(KernelSetting::Rejected { requested, reason: reason.into() });
                    }

                    overrides.push((id, stages));
                    Some(KernelSetting::Applied(requested))
                }
                KernelOperation::AsyncCopy(_) => Some(KernelSetting::Emulated {
                    requested: "async copy".into(),
                    effective: "private snapshot published at wait".into(),
                }),
                KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Dot(dot))) => {
                    let body = kernel.definition().body();
                    let instruction = body.instruction(id).unwrap();
                    let region = body.region(id.region()).unwrap();
                    let [left, right, output] =
                        [instruction.inputs()[0], instruction.inputs()[1], instruction.outputs()[0]].map(|atom| {
                            <&ArrayType>::try_from(region.atoms()[atom.index()].r#type().as_ref()).unwrap().clone()
                        });
                    Some(match validate_dot(dot, &[left, right], &output) {
                        Ok(()) => KernelSetting::Applied("tt.dot".into()),
                        Err(error) => KernelSetting::Rejected { requested: "tt.dot".into(), reason: error.to_string() },
                    })
                }
                KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::ScaledDot(_))) => {
                    Some(KernelSetting::Rejected {
                        requested: "scaled dot".into(),
                        reason: "the portable Triton lowering only supports ordinary dot products".into(),
                    })
                }
                _ => None,
            });

        for (id, stages) in overrides {
            report = report.with_setting(
                format!("pipeline_stages[{},{}]", id.region().index(), id.index()),
                KernelSetting::Applied(stages.to_string()),
            );
        }

        if stages.get() > 8 {
            report = report.with_setting(
                "pipeline_stages",
                KernelSetting::Rejected {
                    requested: stages.to_string(),
                    reason: "Triton supports at most eight pipeline stages".into(),
                },
            );
        }

        if let Some(depth) = schedule.buffering_depth() {
            report = report.with_setting(
                "buffering_depth",
                KernelSetting::Rejected {
                    requested: depth.to_string(),
                    reason: "Triton has no buffering-depth override".into(),
                },
            );
        }

        report
    }

    fn admit(
        &self,
        kernel: &VerifiedKernel<'_>,
        target: &Target,
        options: &Options,
        schedule: &KernelSchedule,
    ) -> Result<(), KernelCompilationError<Error>> {
        target.validate()?;
        Self::validate_boundary(kernel, target)?;
        if self.cancellation.load(Ordering::Acquire) {
            return Err(Error::Canceled.into());
        }
        let context = Context::new();
        lowering::lower_for_target(&context, kernel, target, options, schedule)?;
        target.validate_backend()?;
        self.configuration(target, options, schedule)?;
        Ok(())
    }

    fn compile(
        &self,
        kernel: &VerifiedKernel<'_>,
        target: &Target,
        options: &Options,
        schedule: &KernelSchedule,
    ) -> Result<CompiledKernel, KernelCompilationError<Error>> {
        target.validate()?;
        Self::validate_boundary(kernel, target)?;

        if matches!(self.configuration, Configuration::Recorded(_)) {
            return Err(Error::Invalid {
                message: "recorded compiler configuration cannot compile new kernels".into(),
            }
            .into());
        }

        if self.cancellation.load(Ordering::Acquire) {
            return Err(Error::Canceled.into());
        }

        let context = Context::new();
        let lowering::Lowered { module, grid, parameter_types, ordered_atomics, accelerated } =
            lowering::lower_for_target(&context, kernel, target, options, schedule)?;

        #[cfg(not(any(feature = "cuda", feature = "rocm")))]
        {
            let _ = (module, grid, parameter_types, ordered_atomics, accelerated);
            Err(target.unavailable_backend().into())
        }

        #[cfg(any(feature = "cuda", feature = "rocm"))]
        let compile = || -> Result<CompiledKernel, Error> {
            #[cfg(not(feature = "cuda"))]
            let _ = ordered_atomics;

            let configuration = self.configuration(target, options, schedule)?;
            let configuration_key = serde_json::to_vec(&configuration)?;

            let (platform, architecture, threads_per_warp) = match target {
                Target::Cuda { major, minor } => {
                    let suffix = if accelerated { "a" } else { "" };
                    ("cuda", format!("{major}.{minor}{suffix}"), 32)
                }
                Target::Rocm { architecture } => ("rocm", architecture.clone(), 64),
            };

            // MLIR prints a notice for the alignment attribute of each CUDA pointer. Reserve room for these notices
            // so that they do not displace the diagnostics of the kernel.
            let notices = match target {
                Target::Cuda { .. } => parameter_types.len() * ALIGNMENT_NOTICE.len(),
                Target::Rocm { .. } => 0,
            };

            let mut native = NativeCompilation(RYFT_XLA_Triton_Compile_Args::new(
                unsafe { module.to_c_api() },
                unsafe { StringRef::from(platform).to_c_api() },
                unsafe { StringRef::from(architecture.as_str()).to_c_api() },
                options.warp_count() as i32,
                schedule.pipeline_stages().map_or(2, |stages| stages.get()) as i32,
                options.maximum_artifact_bytes(),
                options.maximum_diagnostic_bytes() + notices,
            ));

            if self.cancellation.load(Ordering::Acquire) {
                return Err(Error::Canceled);
            }

            let success = {
                // Native passes mutate a clone in this context. Keep the exclusive guard through the entire call.
                let _guard = context.borrow_mut();
                unsafe { RYFT_XLA_Triton_Compile(&mut native.0).value != 0 }
            };

            if self.cancellation.load(Ordering::Acquire) {
                return Err(Error::Canceled);
            }

            let limit = options.maximum_diagnostic_bytes();
            let diagnostics =
                unsafe { copy_native_bytes(native.0.diagnostics, native.0.diagnostics_size, limit + notices)? };
            let diagnostics = decode_diagnostics(&diagnostics, limit);
            if !success {
                // Older bridges reject the suffix before entering LLVM. Retrying without it can abort the process
                // when LLVM selects instructions for the matrix intrinsics emitted by Triton.
                if accelerated && diagnostics.trim() == "invalid target or compiler options" {
                    return Err(Error::Unavailable {
                        message: format!("matrix products require a ryft-xla-sys archive supporting `{architecture}`"),
                    });
                }
                return Err(Error::Compilation { message: diagnostics });
            }

            let entry = unsafe { copy_native_bytes(native.0.entry_name, native.0.entry_name_size, 1024)? };
            if entry != b"ryft_kernel"
                || native.0.argument_count != parameter_types.len() as i64
                || native.0.threads_per_warp != threads_per_warp
                || native.0.actual_warp_count <= 0
                || native.0.actual_warp_count > 1024 / threads_per_warp
                || !(0..=1024 * 1024).contains(&native.0.shared_memory_bytes)
            {
                return Err(Error::Artifact {
                    message: "native metadata differs from the requested entry, target or resource contract".into(),
                });
            }

            let metadata = Metadata {
                argument_count: parameter_types.len(),
                block_dimension_x: (native.0.actual_warp_count * threads_per_warp) as u32,
            };

            let shared_memory_bytes = native.0.shared_memory_bytes as u32;

            // A program without explicit scratch can still require shared memory for native layout conversions.
            if let Some(limit) = schedule.maximum_scratch_bytes()
                && shared_memory_bytes as usize > limit
            {
                return Err(Error::Artifact {
                    message: format!(
                        "native kernel requires {shared_memory_bytes} shared memory bytes but the scratch budget \
                             is {limit} bytes",
                    ),
                });
            }

            let bytes = unsafe {
                copy_native_bytes(native.0.artifact, native.0.artifact_size, options.maximum_artifact_bytes())?
            };

            let instructions: Option<InstructionCounts>;
            let artifact = match target {
                #[cfg(feature = "cuda")]
                Target::Cuda { major, .. } => {
                    let ptx = std::str::from_utf8(&bytes)
                        .map_err(|_| Error::Artifact { message: "PTX is not UTF-8".into() })?;
                    let (version, noftz) = cuda_ptx_version(&configuration["versions"]).unwrap();
                    let tokens = tokens(ptx)?;
                    let architecture = validate_ptx(&tokens, version, &architecture, &metadata)?;
                    instructions = Some(InstructionCounts::of(&tokens));
                    let native = noftz && *major >= 9;
                    let limit = options.maximum_artifact_bytes();
                    let (format, bytes) = match lower_ptx_atomics(ptx, &tokens, native, ordered_atomics, limit)? {
                        Some(ptx) if native => {
                            if self.cancellation.load(Ordering::Acquire) {
                                return Err(Error::Canceled);
                            }

                            (CudaArtifactFormat::Cubin, assemble_ptx(&ptx, &architecture, options)?)
                        }
                        Some(ptx) => (CudaArtifactFormat::Ptx, ptx),
                        None => (CudaArtifactFormat::Ptx, bytes),
                    };

                    let artifact = CudaKernelArtifact::new(
                        format,
                        bytes,
                        "ryft_kernel",
                        architecture,
                        CudaKernelLaunchDimensions::new(grid, [metadata.block_dimension_x, 1, 1], shared_memory_bytes)?,
                        CudaKernelAbi::new(
                            "triton global pointers",
                            1,
                            vec![CudaKernelParameterType::DevicePointer; metadata.argument_count],
                        )?,
                    )?;

                    Artifact::Cuda(artifact.with_pointer_alignment(CUDA_POINTER_ALIGNMENT)?)
                }
                #[cfg(feature = "rocm")]
                Target::Rocm { architecture } => {
                    instructions = None;
                    Artifact::Rocm(RocmKernelArtifact::new(
                        bytes.into(),
                        "ryft_kernel",
                        architecture,
                        metadata.argument_count,
                        RocmKernelLaunchDimensions::new(grid, [metadata.block_dimension_x, 1, 1], shared_memory_bytes)?,
                    )?)
                }
                #[cfg(not(all(feature = "cuda", feature = "rocm")))]
                _ => return Err(target.unavailable_backend()),
            };

            // The toolchain used for compilation must still agree with the snapshot used for the key.
            if linked_versions()? != configuration["versions"] {
                return Err(Error::Invalid { message: "compiler toolchain changed during compilation".into() });
            }

            if self.cancellation.load(Ordering::Acquire) {
                return Err(Error::Canceled);
            }

            Ok(CompiledKernel {
                artifact,
                parameter_types,
                semantic_key: kernel.definition().semantic_key()?,
                configuration_key,
                diagnostics,
                instructions,
            })
        };

        #[cfg(any(feature = "cuda", feature = "rocm"))]
        compile().map_err(KernelCompilationError::from)
    }
}

impl From<Error> for KernelCompilationError<Error> {
    fn from(error: Error) -> Self {
        let (cause, location) = match &error {
            Error::Instruction { location, source } => (source.as_ref(), Some(location.clone())),
            error => (error, None),
        };

        if let Error::Unsupported { operation, reason } = cause {
            return Self::Unsupported {
                owner: "ryft_triton::kernels".to_owned(),
                operation,
                requested: reason.clone(),
                capability: "direct Triton lowering".to_owned(),
                location: location.map(Box::new),
                source: Some(Box::new(error.into_cause())),
            };
        }

        match error {
            Error::Unavailable { message } => Self::Unavailable { message },
            Error::IncompatibleVersions => Self::Incompatible { message: error.to_string() },
            error => Self::Compiler(error),
        }
    }
}

/// Inputs to pure configuration queries. Only the linked compiler can submit native compilations.
#[derive(Clone, Debug)]
enum Configuration {
    /// Linked toolchain versions captured at construction.
    Linked(Value),

    /// A complete configuration for compatibility checks during AOT deployment.
    Recorded(Value),

    /// The native version probe failed before a target was selected.
    Unavailable(String),
}

/// Checked entry metadata used to validate concrete PTX declarations.
#[cfg(any(feature = "cuda", feature = "rocm", test))]
struct Metadata {
    /// Number of ordinary global pointer arguments.
    argument_count: usize,

    /// Actual thread block width after native specialization.
    block_dimension_x: u32,
}

/// Owns native compilation outputs through every error and cancellation path.
#[cfg(any(feature = "cuda", feature = "rocm"))]
struct NativeCompilation(
    /// The borrowed input module and the owned buffers for diagnostics, the entry name, and the compiled artifact.
    RYFT_XLA_Triton_Compile_Args,
);

#[cfg(any(feature = "cuda", feature = "rocm"))]
impl Drop for NativeCompilation {
    fn drop(&mut self) {
        // The bridge releases only its own outputs. The caller retains ownership of the input module.
        unsafe { RYFT_XLA_Triton_Compile_Args_Destroy(&mut self.0) };
    }
}

/// Owns the assembler version returned alongside process-lifetime source revision strings.
struct NativeVersions(
    /// Native version data. Only the assembler version buffer needs to be freed when the probe result is dropped.
    RYFT_XLA_Triton_Versions,
);

impl Drop for NativeVersions {
    fn drop(&mut self) {
        unsafe { RYFT_XLA_Triton_Versions_Destroy(&mut self.0) };
    }
}

/// Copies the current linked compiler facts while the native version strings remain alive.
fn linked_versions() -> Result<Value, Error> {
    let native = NativeVersions(unsafe { RYFT_XLA_Triton_Get_Versions() });
    Ok(json!({
        "schema": COMPILER_SCHEMA_VERSION,
        "xla": unsafe { StringRef::from_c_api(native.0.xla) }.to_string(),
        "jax": unsafe { StringRef::from_c_api(native.0.jax) }.to_string(),
        "triton": unsafe { StringRef::from_c_api(native.0.triton) }.to_string(),
        "rocm_device_libs": unsafe { StringRef::from_c_api(native.0.rocm_device_libs) }.to_string(),
        "cuda_available": native.0.cuda_available,
        "rocm_available": native.0.rocm_available,
        "cuda_toolkit_version": native.0.cuda_toolkit_version,
        "assembler_version": String::from_utf8(unsafe {
            copy_native_bytes(native.0.assembler_version, native.0.assembler_version_size, 1024)?
        }).map_err(|_| Error::Invalid { message: "native assembler version is not UTF-8".into() })?,
    }))
}

/// Decodes a bounded native prefix without the alignment notices. A replacement character can take more bytes than the
/// truncated UTF-8 sequence.
#[cfg(any(feature = "cuda", feature = "rocm", test))]
fn decode_diagnostics(bytes: &[u8], limit: usize) -> String {
    let mut diagnostics = String::from_utf8_lossy(bytes).replace(ALIGNMENT_NOTICE, "");
    diagnostics.truncate(diagnostics.floor_char_boundary(limit));
    diagnostics
}

/// Copies a bounded native output while its owning result remains alive.
///
/// # Safety
///
/// A non-empty buffer must be readable for its declared size until the copy completes. The native bridge guarantees
/// this for its owned result buffers. Empty results may use a null pointer.
unsafe fn copy_native_bytes(pointer: *const u8, size: usize, maximum: usize) -> Result<Vec<u8>, Error> {
    if size > maximum || (size != 0 && pointer.is_null()) {
        return Err(Error::Artifact { message: "native output is null or exceeds its size limit".into() });
    }

    if size == 0 {
        return Ok(Vec::new());
    }

    Ok(unsafe { std::slice::from_raw_parts(pointer, size) }.to_vec())
}

/// Tokenizes PTX declarations while excluding comments and quoted strings from ABI inspection.
#[cfg(any(feature = "cuda", test))]
fn tokens(source: &str) -> Result<Vec<&str>, Error> {
    let bytes = source.as_bytes();
    let mut tokens = Vec::new();
    let mut index = 0;

    while index < bytes.len() {
        if bytes[index].is_ascii_whitespace() {
            index += 1;
            continue;
        }

        if source[index..].starts_with("//") {
            index += source[index..].find('\n').unwrap_or(bytes.len() - index);
            continue;
        }

        if source[index..].starts_with("/*") {
            index += source[index + 2..]
                .find("*/")
                .ok_or_else(|| Error::Artifact { message: "unterminated PTX comment".into() })?
                + 4;
            continue;
        }

        if bytes[index] == b'"' {
            index += 1;
            loop {
                if index >= bytes.len() {
                    return Err(Error::Artifact { message: "unterminated PTX string".into() });
                }
                if bytes[index] == b'"' {
                    index += 1;
                    break;
                }
                index += if bytes[index] == b'\\' { 2 } else { 1 };
            }

            continue;
        }

        let start = index;
        index += 1;

        if !b"(){},;".contains(&bytes[start]) {
            while index < bytes.len() && !bytes[index].is_ascii_whitespace() && !b"(){},;\"".contains(&bytes[index]) {
                index += 1;
            }
        }

        tokens.push(&source[start..index]);
    }

    Ok(tokens)
}

/// Qualified assembler for PTX 9.4 non-flushing global `F32` additions.
const PTXAS_NOFTZ_VERSION: &str = "13.4.92";

/// Returns the bridge's PTX version and whether the assembler supports non-flushing global `F32` additions. The bridge
/// caps its output at PTX 9.0 even with the CUDA 13.4 assembler.
fn cuda_ptx_version(versions: &Value) -> Option<(&'static str, bool)> {
    match (versions["cuda_toolkit_version"].as_u64()?, versions["assembler_version"].as_str()?) {
        (12090, "12.9.86") => Some(("8.8", false)),
        (13040, "13.0.88" | "13.2.51") => Some(("9.0", false)),
        (13040, PTXAS_NOFTZ_VERSION) => Some(("9.0", true)),
        _ => None,
    }
}

/// Lowers strict `F32` additions after Triton has assigned each element to one thread. A tensor-level retry would keep
/// the whole program in a loop until its last thread succeeds. Inline assembly before layout could also update an
/// element more than once when the layout replicates it.
///
/// The pinned CUDA lowering emits one predicated instruction per element. Preserve its predicate, including the
/// ownership check for replicated values. Reject unfamiliar forms instead of silently flushing subnormals.
#[cfg(any(feature = "cuda", test))]
fn lower_ptx_atomics(
    source: &str,
    tokens: &[&str],
    native: bool,
    ordered: bool,
    limit: usize,
) -> Result<Option<Vec<u8>>, Error> {
    if !source.contains("atom.") && !source.contains("red.") {
        return Ok(None);
    }

    let invalid = || Error::Artifact { message: "unexpected PTX for a strict F32 addition".into() };
    let mut output = String::new();
    let mut cursor = 0;
    for &opcode in tokens {
        if !(opcode.starts_with("atom.") || opcode.starts_with("red."))
            || !opcode.contains(".add.")
            || !opcode.ends_with(".f32")
            || opcode.contains(".relaxed.")
        {
            continue;
        }

        // LLVM emits the scalar spelling. Triton emits the tensor spelling as inline PTX.
        if !matches!(opcode, "atom.acq_rel.gpu.global.add.f32" | "atom.global.gpu.acq_rel.add.f32") {
            return Err(invalid());
        }

        let range = source.substr_range(opcode).unwrap();
        let start = source[..range.start].rfind('\n').map_or(0, |index| index + 1);
        let predicate = source[start..range.start].trim();
        let (operands, _) = source[range.end..].split_once(';').ok_or_else(invalid)?;
        let end = range.end + operands.len() + 1;
        if start < cursor || operands.contains('\n') {
            return Err(invalid());
        }

        let mut parts = operands.split(',').map(str::trim);
        let (Some(result), Some(address), Some(value), None) = (parts.next(), parts.next(), parts.next(), parts.next())
        else {
            return Err(invalid());
        };

        if !address.starts_with('[') || !address.ends_with(']') || !result.starts_with('%') || value.is_empty() {
            return Err(invalid());
        }

        output.push_str(&source[cursor..start]);
        cursor = end;
        let offset = range.start;
        output.push_str("{\n");
        if !predicate.is_empty() {
            let predicate = predicate.strip_prefix('@').ok_or_else(invalid)?;
            let (negate, register) = predicate.strip_prefix('!').map_or(("!", predicate), |register| ("", register));
            if !register.starts_with("%p") || register[2..].parse::<u32>().is_err() {
                return Err(invalid());
            }
            writeln!(output, "@{negate}{register} bra ryft_done_{offset};").unwrap();
        }

        // A sole addition has no program-order edges. Otherwise use the PTX mapping for a sequentially
        // consistent update, keeping both fences outside the retry loop.
        if ordered {
            output.push_str("fence.sc.gpu;\n");
        }

        if native {
            let order = if ordered { "acquire" } else { "relaxed" };
            writeln!(output, "atom.{order}.gpu.global.add.noftz.f32 {result}, {address}, {value};").unwrap();
        } else {
            // The CAS compares bits. A floating-point comparison would mishandle NaNs and signed zeros.
            writeln!(
                output,
                ".reg .b32 expected, observed, desired;\n\
                 .reg .f32 prior, update, sum;\n\
                 .reg .pred failed;\n\
                 mov.b32 update, {value};\n\
                 mov.u32 observed, 0;\n\
                 ryft_retry_{offset}:\n\
                 mov.b32 expected, observed;\n\
                 mov.b32 prior, expected;\n\
                 add.rn.f32 sum, prior, update;\n\
                 mov.b32 desired, sum;\n\
                 atom.relaxed.gpu.global.cas.b32 observed, {address}, expected, desired;\n\
                 setp.ne.b32 failed, observed, expected;\n\
                 @failed bra ryft_retry_{offset};\n\
                 mov.b32 {result}, observed;",
            )
            .unwrap();

            if ordered {
                output.push_str("fence.acquire.gpu;\n");
            }
        }

        write!(output, "ryft_done_{offset}:\n}}").unwrap();

        if output.len() + (source.len() - cursor) > limit {
            return Err(Error::Artifact { message: "lowered PTX exceeds the artifact size limit".into() });
        }
    }

    if cursor == 0 {
        return Ok(None);
    }

    output.push_str(&source[cursor..]);

    if native {
        // The validated version declaration precedes the function body, so its range is unchanged.
        let header = tokens.windows(2).find(|pair| pair[0] == ".version").ok_or_else(invalid)?;
        output.replace_range(source.substr_range(header[1]).unwrap(), "9.4");
    }

    Ok(Some(output.into_bytes()))
}

/// Requires the actual PTX declaration and resources to agree with the toolchain and post-LLVM native signature.
#[cfg(any(feature = "cuda", test))]
fn validate_ptx(tokens: &[&str], version: &str, capability: &str, metadata: &Metadata) -> Result<String, Error> {
    const INVALID_PTX: &str = "PTX declarations differ from the native artifact contract";

    let unique = |name: &str| -> Result<usize, Error> {
        let mut positions = tokens.iter().enumerate().filter_map(|(index, token)| (*token == name).then_some(index));
        match (positions.next(), positions.next()) {
            (Some(position), None) => Ok(position),
            _ => Err(Error::Artifact { message: INVALID_PTX.into() }),
        }
    };

    let architecture = format!("sm_{}", capability.replace('.', ""));
    if tokens.get(unique(".version")? + 1) != Some(&version)
        || tokens.get(unique(".address_size")? + 1) != Some(&"64")
        || tokens.get(unique(".target")? + 1).copied() != Some(architecture.as_str())
    {
        return Err(Error::Artifact { message: INVALID_PTX.into() });
    }

    let mut index = unique(".entry")? + 1;
    if tokens.get(index) != Some(&"ryft_kernel") || tokens.get(index + 1) != Some(&"(") {
        return Err(Error::Artifact { message: INVALID_PTX.into() });
    }

    index += 2;

    for parameter in 0..metadata.argument_count {
        if tokens.get(index..index + 5) != Some(&[".param", ".u64", ".ptr", ".global", ".align"][..])
            || tokens.get(index + 5) != Some(&"16")
            || tokens.get(index + 6).is_none_or(|name| {
                name.is_empty() || !name.bytes().all(|byte| byte.is_ascii_alphanumeric() || b"_$".contains(&byte))
            })
        {
            return Err(Error::Artifact { message: INVALID_PTX.into() });
        }

        index += 7;

        if parameter + 1 != metadata.argument_count {
            if tokens.get(index) != Some(&",") {
                return Err(Error::Artifact { message: INVALID_PTX.into() });
            }

            index += 1;
        }
    }

    // The launch is one-dimensional. PTX can omit the two trailing unit dimensions.
    let width = metadata.block_dimension_x.to_string();
    if tokens.get(index) != Some(&")")
        || tokens.get(index + 1) != Some(&".reqntid")
        || tokens.get(index + 2).copied() != Some(width.as_str())
    {
        return Err(Error::Artifact { message: INVALID_PTX.into() });
    }

    index += 3;

    if tokens.get(index) == Some(&",") {
        if tokens.get(index..index + 4) != Some(&[",", "1", ",", "1"][..]) {
            return Err(Error::Artifact { message: INVALID_PTX.into() });
        }

        index += 4;
    }

    if tokens.get(index) != Some(&"{") {
        return Err(Error::Artifact { message: INVALID_PTX.into() });
    }

    Ok(architecture)
}

/// Assembles PTX 9.4 on the compiler host. An older driver can load the resulting cubin even when its JIT
/// cannot parse the non-flushing addition. The bridge can find a different toolkit from the one on `PATH`,
/// so check the executable against the version in the compiler key before using it.
#[cfg(feature = "cuda")]
fn assemble_ptx(ptx: &[u8], architecture: &str, options: &Options) -> Result<Vec<u8>, Error> {
    let version = Command::new("ptxas")
        .arg("--version")
        .output()
        .map_err(|error| Error::Unavailable { message: format!("could not run `ptxas --version`: {error}") })?;
    if !version.status.success()
        || !String::from_utf8_lossy(&version.stdout)
            .split_ascii_whitespace()
            .any(|word| word.strip_prefix('V') == Some(PTXAS_NOFTZ_VERSION))
    {
        return Err(Error::IncompatibleVersions);
    }

    let mut directory = tempfile::Builder::new();

    #[cfg(unix)]
    directory.permissions(fs::Permissions::from_mode(0o700));

    let directory = directory.tempdir().map_err(assembler_error)?;
    let input = directory.path().join("kernel.ptx");
    let output = directory.path().join("kernel.cubin");
    let log = directory.path().join("diagnostics");
    fs::write(&input, ptx).map_err(assembler_error)?;

    let status = Command::new("ptxas")
        .args(["--gpu-name", architecture, "-o"])
        .arg(&output)
        .arg(input)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(File::create(&log).map_err(assembler_error)?)
        .status()
        .map_err(assembler_error)?;

    let (file, limit) = if status.success() {
        (output, options.maximum_artifact_bytes())
    } else {
        (log, options.maximum_diagnostic_bytes())
    };

    let mut bytes = Vec::new();
    File::open(file)
        .map_err(assembler_error)?
        .take(limit as u64 + 1)
        .read_to_end(&mut bytes)
        .map_err(assembler_error)?;
    if !status.success() {
        if bytes.is_empty() {
            bytes = format!("ptxas failed ({status})").into_bytes();
        }

        return Err(Error::Compilation { message: decode_diagnostics(&bytes, limit) });
    }

    if bytes.len() > limit {
        return Err(Error::Artifact { message: "cubin exceeds the artifact size limit".into() });
    }

    Ok(bytes)
}

/// Identifies I/O failures in the assembly stage separately from diagnostics emitted by `ptxas`.
#[cfg(feature = "cuda")]
fn assembler_error(error: io::Error) -> Error {
    Error::Compilation { message: format!("could not assemble PTX with `ptxas`: {error}") }
}

#[cfg(test)]
mod tests {
    use std::ptr::null;

    #[cfg(any(feature = "cuda", feature = "rocm"))]
    use std::env::var;

    use indoc::indoc;
    use pretty_assertions::assert_eq;
    use serde_json::to_vec;

    use ryft_core::{
        Add, Array, ArrayIrType, ArrayIrValue, Compare, CustomCallOperation, DataType, DotAlgorithmPreset,
        DotDimensionNumbers, DotOperation, InstructionId, Layout, Operation, ProgramBuilder, ProgramError,
        ReferenceRead, ReferenceWrite, StridedLayout,
    };
    use ryft_kernels::{
        Grid, KernelCallOperation, KernelContextExtension, KernelDefinition, KernelParameter, KernelParameterAccess,
    };
    use ryft_macros::kernel;

    #[cfg(all(feature = "xla", any(feature = "cuda", feature = "rocm")))]
    use ryft_xla::{KernelCallError, KernelCompilerBinding, KernelCustomCallAdapter};

    #[cfg(any(feature = "cuda", feature = "rocm"))]
    use crate::kernels::tests::native_targets;
    #[cfg(all(feature = "xla", any(feature = "cuda", feature = "rocm")))]
    use crate::xla::TritonCustomCallAdapter;

    use super::*;

    /// A complete PTX entry declaration matching the native pointer-only contract.
    const PTX: &str = indoc! {"
        .version 9.0
        .target sm_121
        .address_size 64
        .visible .entry ryft_kernel(
            .param .u64 .ptr .global .align 16 pointer
        )
        .reqntid 128, 1, 1
        { ret; }
    "};

    /// Linked source and toolchain versions for the CUDA 13.4 compiler fixture.
    fn versions() -> Value {
        json!({
            "schema": COMPILER_SCHEMA_VERSION, "xla": XLA_VERSION, "jax": JAX_COMMIT,
            "triton": TRITON_VERSION, "rocm_device_libs": "53996464fa8d94b182ac4aaa7dc3a109ab524f45",
            "cuda_available": true, "rocm_available": true, "cuda_toolkit_version": 13040,
            "assembler_version": "13.0.88",
        })
    }

    /// Recorded configuration for the default options and schedule on CUDA compute capability 12.1.
    fn recorded_configuration() -> Value {
        json!({
            "schema": COMPILER_SCHEMA_VERSION, "versions": versions(), "lowering_sha256": lowering_sha256(),
            "target": Target::Cuda { major: 12, minor: 1 }, "warp_count": 4,
            "pipeline_stages": 2, "maximum_scratch_bytes": null,
            "limits": {
                "maximum_instructions": 65_536, "maximum_tile_elements": 65_536,
                "maximum_artifact_bytes": 67_108_864, "maximum_diagnostic_bytes": 1_048_576,
            },
        })
    }

    /// Metadata for a single-pointer, zero-scratch native program.
    fn metadata() -> Metadata {
        Metadata { argument_count: 1, block_dimension_x: 128 }
    }

    /// A portable definition used to exercise the native compilation without changing its portable semantics.
    #[kernel(crate = "ryft_kernels")]
    fn vector(
        #[input(data_type = F32, rank = 1)] left: &Array,
        #[input(data_type = F32, rank = 1)] right: &Array,
        #[output(data_type = F32, shape = [left.shape()[0]])] output: &mut Array,
    ) {
        output.store(left.load() + right.load());
    }

    /// Bounded index conversion preserves its ordered assertion even before native lowering.
    #[kernel(crate = "ryft_kernels")]
    fn matrix(
        #[input(data_type = F32, rank = 2)] left: &Array,
        #[input(data_type = F32, rank = 2)] right: &Array,
        #[output(data_type = F32, shape = [32, 32])] output: &mut Array,
    ) {
        let left_tiles = left.tiles([32, 32]).pad(0.0);
        let right_tiles = right.tiles([32, 32]).pad(0.0);
        let mut accumulator = zeros::<f32>([32, 32]);
        for depth in 0..left.shape()[1].div_ceil(32) {
            accumulator += left_tiles.load([0, depth]).dot(right_tiles.load([depth, 0]));
        }
        output.store(accumulator);
    }

    /// Emits an unsupported operation while lowering the body of a staged loop.
    #[kernel(crate = "ryft_kernels", inline)]
    fn sine(value: &Array) -> Array {
        value.sin()
    }

    /// Carries the result through a region so that the outer loop must preserve the inner diagnostic.
    #[kernel(crate = "ryft_kernels")]
    fn iterated_sine(
        #[input(data_type = F32, rank = 0)] input: &Array,
        #[output(data_type = F32, shape = [])] output: &mut Array,
    ) {
        let mut value = input.load();
        for step in 0..2 {
            value = sine(value);
        }
        output.store(value);
    }

    /// The first two loops accept independent depths. The last takes a non-unit step and keeps its predicate.
    fn loop_kernel(stages: [Option<usize>; 3]) -> KernelDefinition {
        let output = KernelParameter::whole_array(ArrayType::scalar(DataType::U32), KernelParameterAccess::WriteOnly);
        let call = KernelCallOperation::new(Grid::empty(), vec![output.unwrap()]).unwrap();
        KernelDefinition::trace(call, |(references, _)| {
            let context = references[0].context();
            let mut total = context.scalar::<u32>(0)?;
            for (stages, step) in stages.into_iter().zip([1, 1, 2]) {
                let count = context.while_loop(
                    7,
                    stages,
                    vec![context.scalar::<u32>(0)?],
                    |condition, state| state[0].less_than(&condition.scalar::<u32>(5)?),
                    |body, state| Ok(vec![state[0].add(&body.scalar::<u32>(step)?)?]),
                )?;
                total = total.add(&count[0])?;
            }

            references[0].write(&total)
        })
        .unwrap()
    }

    #[test]
    fn test_compiler_new() {
        let compiler = Compiler::new();
        assert!(matches!(compiler.configuration, Configuration::Linked(_)));
        assert!(!compiler.cancellation.load(Ordering::Acquire));
    }

    #[test]
    fn test_compiler_from_configuration() {
        let configuration = recorded_configuration();
        let bytes = to_vec(&configuration).unwrap();
        let restored = Compiler::from_configuration(&bytes).unwrap();
        assert!(matches!(restored.configuration, Configuration::Recorded(_)));

        for field in ["jax", "triton", "rocm_device_libs", "assembler_version", "cuda_toolkit_version", "unexpected"] {
            let mut changed = configuration.clone();
            changed["versions"][field] = json!("unqualified");
            assert!(matches!(
                Compiler::from_configuration(&to_vec(&changed).unwrap()),
                Err(Error::Invalid { message })
                    if message == "compiler installation differs from the qualified source and toolchain contract"
            ));
        }

        for (field, value) in
            [("warp_count", json!(3)), ("pipeline_stages", json!(0)), ("maximum_scratch_bytes", json!(-1))]
        {
            let mut changed = configuration.clone();
            changed[field] = value;
            assert!(matches!(Compiler::from_configuration(&to_vec(&changed).unwrap()),
                Err(Error::Invalid { message }) if message == "invalid recorded compiler options"));
        }

        let mut invalid = configuration.clone();
        invalid["limits"]["maximum_tile_elements"] = json!(0);
        assert!(matches!(Compiler::from_configuration(&to_vec(&invalid).unwrap()),
            Err(Error::Invalid { message }) if message == "invalid recorded compiler options"));

        let mut cuda_12 = configuration.clone();
        cuda_12["versions"]["cuda_toolkit_version"] = json!(12090);
        assert!(matches!(Compiler::from_configuration(&to_vec(&cuda_12).unwrap()),
            Err(Error::Invalid { message })
                if message == "compiler installation differs from the qualified source and toolchain contract"));
        cuda_12["versions"]["assembler_version"] = json!("12.9.86");
        assert!(Compiler::from_configuration(&to_vec(&cuda_12).unwrap()).is_ok());

        let mut unknown = configuration.clone();
        unknown["schema"] = json!(COMPILER_SCHEMA_VERSION + 1);
        assert!(matches!(Compiler::from_configuration(&to_vec(&unknown).unwrap()),
            Err(Error::Invalid { message }) if message == "invalid recorded compiler configuration"));

        let mut rocm = configuration;
        rocm["target"] = json!(Target::Rocm { architecture: "gfx942".into() });
        rocm["versions"]["cuda_toolkit_version"] = json!(0);
        rocm["versions"]["assembler_version"] = json!("unavailable");
        assert!(Compiler::from_configuration(&to_vec(&rocm).unwrap()).is_ok());

        assert!(matches!(Compiler::from_configuration(&vec![b' '; 1024 * 1024 + 1]),
            Err(Error::Invalid { message }) if message == "compiler configuration exceeds 1 MiB"));
        assert!(matches!(Compiler::from_configuration(b"[]"), Err(Error::Invalid { message })
            if message == "compiler configuration must be an object"));
    }

    #[test]
    fn test_compiler_from_configuration_fields() {
        let mut configuration = recorded_configuration();
        configuration["unexpected"] = json!(true);
        assert!(matches!(Compiler::from_configuration(&to_vec(&configuration).unwrap()),
            Err(Error::Invalid { message }) if message == "invalid recorded compiler configuration"));

        // Replacing a required field preserves the field count.
        configuration.as_object_mut().unwrap().remove("maximum_scratch_bytes").unwrap();
        assert!(matches!(Compiler::from_configuration(&to_vec(&configuration).unwrap()),
            Err(Error::Invalid { message }) if message == "invalid recorded compiler configuration"));
    }

    #[test]
    fn test_compiler_from_configuration_lowering_digest() {
        let mut configuration = recorded_configuration();
        configuration.as_object_mut().unwrap().remove("lowering_sha256").unwrap();
        assert!(matches!(Compiler::from_configuration(&to_vec(&configuration).unwrap()),
            Err(Error::Invalid { message }) if message == "invalid recorded compiler configuration"));

        configuration["lowering_sha256"] = json!("0".repeat(64));
        assert!(matches!(Compiler::from_configuration(&to_vec(&configuration).unwrap()),
            Err(Error::Invalid { message })
                if message == "recorded compiler configuration belongs to a different Triton lowering"));
    }

    #[test]
    fn test_compiler_with_cancellation() {
        let cancellation = Arc::new(AtomicBool::new(true));
        let compiler = Compiler::new().with_cancellation(cancellation);
        let r#type = ArrayType::new_static(DataType::F32, [256]);
        let definition = vector::definition(&r#type, &r#type).unwrap();
        let kernel = definition.verify().unwrap();
        let target = Target::Cuda { major: 12, minor: 1 };
        assert!(matches!(
            compiler.admit(&kernel, &target, &Options::default(), &KernelSchedule::default()),
            Err(KernelCompilationError::Compiler(Error::Canceled))
        ));
        assert!(matches!(
            compiler.compile(&kernel, &target, &Options::default(), &KernelSchedule::default()),
            Err(KernelCompilationError::Compiler(Error::Canceled))
        ));
    }

    #[test]
    fn test_compiler_validate_versions() {
        // The source revisions reported by the linked native query satisfy the expected source contract.
        let linked = linked_versions().unwrap();
        let mut versions = versions();
        for field in ["xla", "jax", "triton", "rocm_device_libs"] {
            versions[field] = linked[field].clone();
        }
        let target = Target::Cuda { major: 12, minor: 1 };
        Compiler::validate_versions(&versions, &target).unwrap();

        // A different 40-character revision of any pinned source is rejected.
        for field in ["xla", "jax", "triton"] {
            let mut changed = versions.clone();
            changed[field] = json!("0".repeat(40));
            assert!(matches!(Compiler::validate_versions(&changed, &target), Err(Error::IncompatibleVersions)));
        }

        // PTX 9.0 introduced the SM110 target.
        let target = Target::Cuda { major: 11, minor: 0 };
        Compiler::validate_versions(&versions, &target).unwrap();
        versions["cuda_toolkit_version"] = json!(12090);
        versions["assembler_version"] = json!("12.9.86");
        assert!(matches!(Compiler::validate_versions(&versions, &target), Err(Error::IncompatibleVersions)));
    }

    #[test]
    fn test_compiler_configuration_key() {
        let configuration = recorded_configuration();
        let bytes = to_vec(&configuration).unwrap();
        let compiler = Compiler::from_configuration(&bytes).unwrap();
        let target = Target::Cuda { major: 12, minor: 1 };

        assert_eq!(
            compiler.configuration_key(&target, &Options::default(), &KernelSchedule::default()).unwrap(),
            bytes
        );

        for options in [
            Options::default().with_warp_count(8).unwrap(),
            Options::default().with_construction_limits(1, 65_536).unwrap(),
            Options::default().with_output_limits(1, 1).unwrap(),
        ] {
            assert!(matches!(
                compiler.configuration_key(&target, &options, &KernelSchedule::default()),
                Err(KernelCompilationError::Compiler(Error::Invalid { message }))
                    if message == "requested options differ from recorded compiler configuration",
            ));
        }
    }

    #[cfg(all(feature = "xla", any(feature = "cuda", feature = "rocm")))]
    #[test]
    fn test_compiler_binding_runtime() {
        // Even a delegating adapter with the same configuration can substitute arbitrary code in its output.
        struct OtherAdapter;

        impl KernelCustomCallAdapter<CompiledKernel> for OtherAdapter {
            fn configuration_key(&self) -> Result<Vec<u8>, KernelCallError> {
                TritonCustomCallAdapter.configuration_key()
            }

            fn custom_call(
                &self,
                kernel: &VerifiedKernel<'_>,
                output: &CompiledKernel,
            ) -> Result<CustomCallOperation, KernelCallError> {
                TritonCustomCallAdapter.custom_call(kernel, output)
            }
        }

        let compiler = Compiler { configuration: Configuration::Linked(versions()), cancellation: Arc::default() };
        for target in native_targets() {
            let schedule = KernelSchedule::default();
            let options = Options::default();
            let binding = KernelCompilerBinding::new(
                compiler.clone(),
                target.clone(),
                options.clone(),
                schedule,
                TritonCustomCallAdapter,
                1,
            )
            .unwrap();
            let other =
                KernelCompilerBinding::new(compiler.clone(), target, options, schedule, OtherAdapter, 1).unwrap();
            assert_eq!(binding.configuration(), other.configuration());
            assert!(binding.runtime().is_some());
            assert!(other.runtime().is_none());
            assert_ne!(binding, other);
        }
    }

    #[test]
    fn test_compiler_configuration_key_backends() {
        // A CUDA archive can support both targets. Only the requested Rust artifact backend is required.
        let compiler = Compiler { configuration: Configuration::Linked(versions()), cancellation: Arc::default() };
        let options = Options::default();
        let schedule = KernelSchedule::default();
        let array = ArrayType::new_static(DataType::F32, [256]);
        let definition = vector::definition(&array, &array).unwrap();
        let kernel = definition.verify().unwrap();
        for (target, enabled, expected) in [
            (
                Target::Cuda { major: 12, minor: 1 },
                cfg!(feature = "cuda"),
                "CUDA artifacts require the `cuda` feature of `ryft-triton`",
            ),
            (
                Target::Rocm { architecture: "gfx942".into() },
                cfg!(feature = "rocm"),
                "ROCm artifacts require the `rocm` feature of `ryft-triton`",
            ),
        ] {
            let key = compiler.configuration_key(&target, &options, &schedule);
            let admission = compiler.admit(&kernel, &target, &options, &schedule);
            if enabled {
                admission.unwrap();
                let key = key.unwrap();
                let restored = Compiler::from_configuration(&key).unwrap();
                assert_eq!(restored.configuration_key(&target, &options, &schedule).unwrap(), key);
            } else {
                for result in
                    [key.map(|_| ()), admission, compiler.compile(&kernel, &target, &options, &schedule).map(|_| ())]
                {
                    assert!(
                        matches!(result, Err(KernelCompilationError::Unavailable { message }) if message == expected)
                    );
                }
            }
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn test_compiler_code_generation_key() {
        let array = ArrayType::new_static(DataType::F32, [32]);
        let definition = vector::definition(&array, &array).unwrap();
        let kernel = definition.verify().unwrap();
        let target = Target::Cuda { major: 12, minor: 1 };

        // These linked facts admit CUDA configuration queries even on a CPU-only build.
        let compiler = Compiler { configuration: Configuration::Linked(versions()), cancellation: Arc::default() };
        let configuration = |stages, maximum, options: &Options| {
            let schedule = KernelSchedule::new()
                .with_pipeline_stages(NonZeroUsize::new(stages).unwrap())
                .with_maximum_scratch_bytes(maximum);
            let bytes = compiler.configuration_key(&target, options, &schedule).unwrap();
            let report = compiler.report(&kernel, &target, options, &schedule);
            let key = compiler.code_generation_key(&target, options, &report).unwrap();
            let tuning = report.tuning_key(key.clone()).unwrap();
            (bytes, key, tuning)
        };

        let options = Options::default();
        let (artifact, code, tuning) = configuration(2, 1024, &options);
        let (larger, equivalent, constrained) = configuration(2, 2048, &options);
        assert_ne!(artifact, larger);
        assert_eq!(code, equivalent);
        assert_ne!(tuning, constrained);
        assert_ne!(code, configuration(3, 1024, &options).1);

        // Different construction limits permit the same generated code after successful admission.
        for changed in [
            Options::default().with_construction_limits(1, 65_536).unwrap(),
            Options::default().with_construction_limits(65_536, 1).unwrap(),
        ] {
            let (limited, same_code, _) = configuration(2, 1024, &changed);
            assert_ne!(artifact, limited);
            assert_eq!(code, same_code);
        }

        for changed in [
            Options::default().with_output_limits(1, 1024 * 1024).unwrap(),
            Options::default().with_output_limits(64 * 1024 * 1024, 1).unwrap(),
        ] {
            let (limited, _, trial) = configuration(2, 1024, &changed);
            assert_ne!(artifact, limited);
            assert_ne!(tuning, trial);
        }

        // The portable Triton lowering uses neither dedicated copy warps nor persistent workers.
        let compiler = Compiler::from_configuration(&artifact).unwrap();
        let schedule = KernelSchedule::new()
            .with_maximum_scratch_bytes(1024)
            .with_producer_warps(NonZeroUsize::MIN)
            .with_persistent_workers(NonZeroUsize::new(8).unwrap());
        let report = compiler.report(&kernel, &target, &options, &schedule);
        let key = compiler.code_generation_key(&target, &options, &report).unwrap();

        assert_eq!(report.settings()["producer_warps"], KernelSetting::Ignored("1".into()));
        assert_eq!(report.settings()["persistent_workers"], KernelSetting::Ignored("8".into()));
        assert_eq!(compiler.configuration_key(&target, &options, &schedule).unwrap(), artifact);
        assert_eq!(key, code);
        assert_eq!(report.tuning_key(key), Some(tuning));
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn test_compiler_code_generation_key_loop_pipeline_stages() {
        let compiler = Compiler { configuration: Configuration::Linked(versions()), cancellation: Arc::default() };
        let target = Target::Cuda { major: 12, minor: 1 };
        let options = Options::default();
        let key = |stages| {
            let definition = loop_kernel(stages);
            let kernel = definition.verify().unwrap();
            let report = compiler.report(&kernel, &target, &options, &KernelSchedule::new());
            compiler.code_generation_key(&target, &options, &report).unwrap()
        };

        // An explicit two stages can pipeline additional loads even though the kernel default is also two.
        let default = key([None; 3]);
        assert_ne!(default, key([Some(2), None, None]));
        assert_eq!(default, key([None, None, Some(3)]));
        assert_ne!(key([Some(2), Some(3), None]), key([Some(3), Some(2), None]));
    }

    #[test]
    fn test_compiler_report() {
        let compiler = Compiler::new();
        let array = ArrayType::new_static(DataType::F32, [32, 32]);
        let definition = matrix::definition(&array, &array).unwrap();
        let kernel = definition.verify().unwrap();
        let target = Target::Cuda { major: 12, minor: 1 };
        let options = Options::default();
        let schedule = KernelSchedule::new().with_maximum_scratch_bytes(4096);
        let report = compiler.report(&kernel, &target, &options, &schedule);
        assert_eq!(report.effective_schedule(), schedule.with_pipeline_stages(NonZeroUsize::new(2).unwrap()));
        assert_eq!(report.settings()["warp_count"], KernelSetting::Applied("4".into()));
        assert_eq!(report.settings()["layout[0]"], KernelSetting::Applied("row-major".into()));
        assert!(report.settings().values().any(|choice| choice == &KernelSetting::Applied("tt.dot".into())));
        assert!(report.settings().keys().any(|name| name.starts_with("precision[")));

        let schedule = schedule
            .with_pipeline_stages(NonZeroUsize::new(9).unwrap())
            .with_buffering_depth(NonZeroUsize::new(2).unwrap());
        let report = compiler.report(&kernel, &target, &options, &schedule);
        assert!(matches!(report.settings()["pipeline_stages"], KernelSetting::Rejected { .. }));
        assert!(matches!(report.settings()["buffering_depth"], KernelSetting::Rejected { .. }));
        assert_eq!(report.effective_schedule(), KernelSchedule::new().with_maximum_scratch_bytes(4096));
    }

    #[test]
    fn test_compiler_report_loop_pipeline_stages() {
        let definition = loop_kernel([Some(2), Some(9), Some(3)]);
        let kernel = definition.verify().unwrap();
        let target = Target::Cuda { major: 12, minor: 1 };
        let report = Compiler::new().report(&kernel, &target, &Options::default(), &KernelSchedule::new());
        let entry = definition.body().entry_region_ref();
        let [first, second, third] = [0, 2, 4].map(|index| InstructionId::new(entry.id(), index));

        assert_eq!(
            report.settings()["instruction[0]"],
            KernelSetting::Applied(format!("tt.num_stages = 2 at {first}"))
        );
        assert_eq!(
            report.settings()["instruction[2]"],
            KernelSetting::Rejected {
                requested: format!("tt.num_stages = 9 at {second}"),
                reason: "Triton supports at most eight pipeline stages".into(),
            },
        );
        assert_eq!(
            report.settings()["instruction[4]"],
            KernelSetting::Ignored(format!("3 pipeline stages at {third}"))
        );
    }

    #[test]
    fn test_compiler_report_dot() {
        let array = ArrayType::new_static(DataType::F32, [32, 32]);
        let definition = matrix::definition(&array, &array).unwrap();
        let target = Target::Cuda { major: 12, minor: 1 };

        // The lowering transposes both inputs of the first product and cannot round the inputs of the second.
        let transposed = DotDimensionNumbers::new(vec![0], vec![1], vec![], vec![]);
        for (dot, expected) in [
            (DotOperation::new(transposed), KernelSetting::Applied("tt.dot".into())),
            (
                DotOperation::matmul().with_precision(DotAlgorithmPreset::TF32_TF32_F32),
                KernelSetting::Rejected {
                    requested: "tt.dot".into(),
                    reason: "Triton cannot lower `dot`: precision `tf32_tf32_f32` requires conversions or \
                             accumulation other than an IEEE F32 dot"
                        .into(),
                },
            ),
        ] {
            let body = definition
                .body()
                .map_operations(|operation| {
                    Ok(match operation {
                        KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Dot(_))) => {
                            KernelOperation::Portable(ArrayIrOperation::from(ArrayOperation::Dot(dot.clone())))
                        }
                        _ => operation.clone(),
                    })
                })
                .unwrap();
            let definition = KernelDefinition::new(definition.operation().clone(), body).unwrap();
            let kernel = definition.verify().unwrap();

            let report = Compiler::new().report(&kernel, &target, &Options::default(), &KernelSchedule::new());
            assert!(report.settings().values().any(|choice| choice == &expected));
        }
    }

    #[test]
    fn test_compiler_report_layout() {
        let array = ArrayType::new_static(DataType::F32, [32, 32]);
        let transposed = array.clone().with_layout(Layout::Strided(StridedLayout::new(vec![4, 128])));
        let definition = matrix::definition(&array, &transposed).unwrap();
        let kernel = definition.verify().unwrap();
        let target = Target::Cuda { major: 12, minor: 1 };
        let report = Compiler::new().report(&kernel, &target, &Options::default(), &KernelSchedule::new());
        assert_eq!(report.require_applied("layout[0]"), Ok(()));
        assert!(matches!(report.settings()["layout[1]"], KernelSetting::Rejected { .. }));
        assert_eq!(
            report.require_applied("layout[1]"),
            Err(ProgramError::UnsupportedOperation {
                message: "kernel requires `layout[1]` but requires contiguous row-major layout".into(),
            }),
        );
    }

    #[test]
    fn test_compiler_report_async_copy() {
        /// Issues one private copy and waits before reading the result.
        #[kernel(crate = "ryft_kernels")]
        fn copy(
            #[input(data_type = F32, rank = 1)] input: &Array,
            #[output(data_type = F32, shape = [input.shape()[0]])] output: &mut Array,
        ) {
            let staging = scratch_aligned::<f32>([input.shape()[0]], 16);
            let token = input.copy_to(staging);
            token.wait();
            output.store(staging.load());
        }

        let array = ArrayType::new_static(DataType::F32, [32]);
        let definition = copy::definition(&array).unwrap();
        let kernel = definition.verify().unwrap();
        let target = Target::Cuda { major: 12, minor: 1 };
        let report = Compiler::new().report(&kernel, &target, &Options::default(), &KernelSchedule::new());
        assert!(matches!(report.settings()["instruction[1]"], KernelSetting::Emulated { .. }));
        assert_eq!(
            report.require_applied("instruction[1]"),
            Err(ProgramError::UnsupportedOperation {
                message: "kernel requires `instruction[1]` but the compiler used private snapshot published at wait"
                    .into(),
            }),
        );
    }

    #[test]
    fn test_compiler_admit() {
        let compiler = Compiler::new();
        let r#type = ArrayType::new_static(DataType::F32, [32, 32]);
        let definition = matrix::definition(&r#type, &r#type).unwrap();
        let verified = definition.verify().unwrap();
        assert!(matches!(
            compiler.admit(
                &verified,
                &Target::Rocm { architecture: "gfx942".into() },
                &Options::default(),
                &KernelSchedule::default(),
            ),
            Err(KernelCompilationError::Unsupported { operation: "ordered_assertion", requested, .. })
                if requested == "AMD assertion hostcall services have not been qualified"
        ));
    }

    #[test]
    fn test_compiler_admit_loop_pipeline_stages() {
        let definition = loop_kernel([None, Some(9), None]);
        let kernel = definition.verify().unwrap();
        let target = Target::Cuda { major: 12, minor: 1 };
        let id = InstructionId::new(definition.body().entry_region_ref().id(), 2);
        assert!(matches!(
            Compiler::new().admit(&kernel, &target, &Options::default(), &KernelSchedule::new()),
            Err(KernelCompilationError::Unsupported { operation: "while", requested, location: Some(location), .. })
                if requested == "Triton supports at most eight pipeline stages" && location.instruction() == id
        ));
    }

    #[test]
    fn test_compiler_admit_custom_call_without_outputs() {
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let custom_call = CustomCallOperation::new("test.foreign", vec![]).with_side_effect();
        let operation = ArrayIrOperation::Array(ArrayOperation::CustomCall(custom_call));
        builder.add_instruction(operation, vec![], vec![], None).unwrap();
        let call = KernelCallOperation::new(Grid::empty(), vec![]).unwrap();
        let definition = KernelDefinition::new(call, builder.build(vec![], vec![], vec![]).unwrap()).unwrap();
        let kernel = definition.verify().unwrap();

        let target = Target::Cuda { major: 12, minor: 1 };
        let result = Compiler::new().admit(&kernel, &target, &Options::default(), &KernelSchedule::default());
        assert!(matches!(
            result,
            Err(KernelCompilationError::Unsupported {
                operation: "custom_call",
                requested,
                location: Some(location),
                ..
            }) if requested == "expected a single array output"
                && location.instruction() == InstructionId::new(definition.body().entry_region_ref().id(), 0),
        ));
    }

    #[test]
    fn test_compiler_admit_instruction_location() {
        let definition = iterated_sine::definition(&ArrayType::scalar(DataType::F32)).unwrap();
        let kernel = definition.verify().unwrap();
        let entry = definition.body().entry_region_ref();
        let (id, instruction) = entry
            .instructions_in_closure()
            .find(|(_, instruction)| instruction.operation().name() == "sin")
            .unwrap();
        assert_ne!(id.region(), entry.id());

        let compiler = Compiler::new();
        let target = Target::Cuda { major: 12, minor: 1 };
        let options = Options::default();
        let schedule = KernelSchedule::default();

        for result in [
            compiler.admit(&kernel, &target, &options, &schedule),
            compiler.compile(&kernel, &target, &options, &schedule).map(|_| ()),
        ] {
            let error = result.unwrap_err();
            let KernelCompilationError::Unsupported {
                owner,
                operation: "sin",
                requested,
                capability,
                location: Some(location),
                source: Some(source),
            } = &error
            else {
                panic!("{error:?}");
            };

            assert_eq!(owner, "ryft_triton::kernels");
            assert_eq!(capability, "direct Triton lowering");
            assert_eq!(requested, "requires a device math library, which the native compiler does not link");
            assert!(matches!(source.as_ref(), Error::Unsupported { operation: "sin", reason } if reason == requested));
            assert_eq!(location.instruction(), id);
            assert_eq!(location.provenance(), instruction.provenance());

            // The loop, the call to `sine` and the operation inside it each introduce one source scope.
            assert_eq!(location.to_string().matches(file!()).count(), 3);
            assert!(error.to_string().ends_with(&format!(" at {location}")));
        }
    }

    #[test]
    fn test_compiler_admit_batched_kernel() {
        // The XLA batching rule of a kernel whose batch axis is placed on a mesh axis applies the kernel to the local
        // batch of each device inside a `shard_map`, and that local kernel is the kernel batched along the physical
        // parameter types, which `ryft-xla` covers. Batching this `f32[3]` item copy over two items along axis 1 of its
        // input and axis 0 of its output yields that local kernel, which the lowering admits. Only admission runs here,
        // and nothing is compiled.
        let item = ArrayType::new_static(DataType::F32, [3]);
        let call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![
                KernelParameter::whole_array(item.clone(), KernelParameterAccess::ReadOnly).unwrap(),
                KernelParameter::whole_array(item, KernelParameterAccess::WriteOnly).unwrap(),
            ],
        )
        .unwrap();
        let definition: KernelDefinition =
            KernelDefinition::trace(call, |(references, _)| references[1].write(&references[0].read()?)).unwrap();

        let local = definition.batched(2, &[Some(1), Some(0)], 16).unwrap();
        assert_eq!(
            local.operation().input_types(),
            vec![ArrayIrType::Array(ArrayType::new_static(DataType::F32, [3, 2]))],
        );

        let verified = local.verify().unwrap();
        let admission = Compiler::new().admit(
            &verified,
            &Target::Cuda { major: 12, minor: 1 },
            &Options::default(),
            &KernelSchedule::default(),
        );

        // Admission checks target availability only after lowering the kernel.
        match admission {
            Ok(()) => {}
            Err(KernelCompilationError::Unavailable { message }) => {
                if cfg!(feature = "cuda") {
                    assert_eq!(message, "linked native archive does not include the requested Triton compiler target");
                } else {
                    assert_eq!(message, "CUDA artifacts require the `cuda` feature of `ryft-triton`");
                }
            }
            Err(error) => panic!("Triton admission rejected the batched kernel: {error}"),
        }
    }

    #[test]
    fn test_compiler_compile() {
        let configuration = recorded_configuration();
        let compiler = Compiler::from_configuration(&to_vec(&configuration).unwrap()).unwrap();
        let r#type = ArrayType::new_static(DataType::F32, [256]);
        let definition = vector::definition(&r#type, &r#type).unwrap();
        let kernel = definition.verify().unwrap();
        assert!(matches!(compiler.compile(&kernel, &Target::Cuda { major: 12, minor: 1 },
            &Options::default(), &KernelSchedule::default()),
            Err(KernelCompilationError::Compiler(Error::Invalid { message }))
                if message == "recorded compiler configuration cannot compile new kernels"));
    }

    #[test]
    fn test_compiler_compile_rejects_empty_parameters() {
        let compiler = Compiler::new();
        let r#type = ArrayType::new_static(DataType::F32, [0]);
        let definition = vector::definition(&r#type, &r#type).unwrap();
        let verified = definition.verify().unwrap();
        let options = Options::default();
        let schedule = KernelSchedule::default();

        for target in [Target::Cuda { major: 12, minor: 1 }, Target::Rocm { architecture: "gfx942".into() }] {
            for result in [
                compiler.admit(&verified, &target, &options, &schedule),
                compiler.compile(&verified, &target, &options, &schedule).map(|_| ()),
            ] {
                assert!(matches!(
                    result,
                    Err(KernelCompilationError::Unsupported { owner, operation, requested, capability, .. })
                        if owner == "ryft_triton::kernels" && operation == "array"
                            && requested == "zero-element physical parameters require an unqualified \
                                             device pointer contract"
                            && capability == "direct Triton lowering"
                ));
            }
        }
    }

    #[test]
    fn test_compiler_compile_rejects_invalid_rocm_parameter_counts() {
        let compiler = Compiler::new();
        let r#type = ArrayType::new_static(DataType::F32, [1]);
        let prototype = vector::definition(&r#type, &r#type).unwrap();
        let options = Options::default();
        let schedule = KernelSchedule::default();
        let target = Target::Rocm { architecture: "gfx942".into() };

        for count in [0, 64, 65] {
            let operation = KernelCallOperation::new(
                prototype.operation().grid().clone(),
                vec![prototype.operation().parameters()[0].clone(); count],
            )
            .unwrap();
            let definition: KernelDefinition = KernelDefinition::trace(operation, |_| Ok(())).unwrap();
            let verified = definition.verify().unwrap();

            assert!(Compiler::validate_boundary(&verified, &Target::Cuda { major: 12, minor: 1 }).is_ok());
            if count == 64 {
                assert!(Compiler::validate_boundary(&verified, &target).is_ok());
                continue;
            }

            for result in [
                compiler.admit(&verified, &target, &options, &schedule),
                compiler.compile(&verified, &target, &options, &schedule).map(|_| ()),
            ] {
                assert!(matches!(
                    result,
                    Err(KernelCompilationError::Unsupported { owner, operation, requested, capability, .. })
                        if owner == "ryft_triton::kernels" && operation == "kernel_call"
                            && requested == "ROCm requires between one and 64 physical pointer parameters"
                            && capability == "direct Triton lowering"
                ));
            }
        }
    }

    #[cfg(any(feature = "cuda", feature = "rocm"))]
    #[test]
    fn test_compiler_compile_native() {
        if var("RYFT_RUN_TRITON_COMPILER_TESTS").ok().as_deref() != Some("1") {
            return;
        }
        let compiler = Compiler::new();
        let r#type = ArrayType::new_static(DataType::F32, [256]);
        let definition = vector::definition(&r#type, &r#type).unwrap();
        let original = definition.body().to_string();
        let kernel = definition.verify().unwrap();
        let options = Options::default();
        let schedule = KernelSchedule::default();

        let targets = native_targets();

        #[cfg(feature = "cuda")]
        let targets = targets.chain([Target::Cuda { major: 8, minor: 0 }, Target::Cuda { major: 10, minor: 0 }]);
        for target in targets {
            compiler.admit(&kernel, &target, &options, &schedule).unwrap();
            let configuration = compiler.configuration_key(&target, &options, &schedule).unwrap();
            let output = compiler.compile(&kernel, &target, &options, &schedule).unwrap();
            assert_eq!(output.semantic_key(), definition.semantic_key().unwrap());
            assert_eq!(output.parameter_types(), vec![r#type.clone(); 3]);
            assert_eq!(output.configuration_key(), configuration);
            assert_eq!(definition.body().to_string(), original);
            assert!(output.diagnostics().len() <= options.maximum_diagnostic_bytes());

            match (target.clone(), output.artifact()) {
                #[cfg(feature = "cuda")]
                (Target::Cuda { major, minor }, Artifact::Cuda(artifact)) => {
                    assert_eq!(artifact.format(), CudaArtifactFormat::Ptx);
                    assert_eq!(artifact.symbol(), "ryft_kernel");
                    assert_eq!(artifact.target_architecture(), format!("sm_{major}{minor}"));
                    assert_eq!(artifact.launch_dimensions().grid(), [1, 1, 1]);
                    assert_eq!(artifact.launch_dimensions().block(), [128, 1, 1]);
                    assert!(!artifact.bytes().is_empty());
                    assert!(artifact.bytes().len() <= options.maximum_artifact_bytes());
                }
                #[cfg(feature = "rocm")]
                (Target::Rocm { .. }, Artifact::Rocm(artifact)) => {
                    assert_eq!(artifact.entry_name(), "ryft_kernel");
                    assert_eq!(artifact.target(), "gfx942");
                    assert_eq!(artifact.parameter_count(), 3);
                    assert_eq!(artifact.launch_dimensions().grid(), [1, 1, 1]);
                    assert_eq!(artifact.launch_dimensions().block(), [256, 1, 1]);
                    assert!(!artifact.image().is_empty());
                    assert!(artifact.image().len() <= options.maximum_artifact_bytes());
                }
                _ => panic!("native compiler returned an artifact for a different platform"),
            }

            let deployment = Compiler::from_configuration(&configuration).unwrap();
            assert_eq!(deployment.configuration_key(&target, &options, &schedule).unwrap(), configuration);
            assert!(matches!(deployment.compile(&kernel, &target, &options, &schedule),
                Err(KernelCompilationError::Compiler(Error::Invalid { message }))
                    if message == "recorded compiler configuration cannot compile new kernels"));
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn test_compiler_compile_native_atomic_addition() {
        #[kernel(crate = "ryft_kernels")]
        fn update(
            #[input(data_type = F32, rank = 1)] input: &Array,
            #[inout(data_type = F32, rank = 1)] total: &mut Array,
        ) {
            total.atomic_accumulate(input.load());
        }

        if var("RYFT_RUN_TRITON_COMPILER_TESTS").ok().as_deref() != Some("1") {
            return;
        }

        let compiler = Compiler::new();
        let array = ArrayType::new_static(DataType::F32, [4]);
        let definition = update::definition(&array, &array).unwrap();
        let kernel = definition.verify().unwrap();
        let target = Target::Cuda { major: 10, minor: 0 };
        let options = Options::default();
        let output = compiler.compile(&kernel, &target, &options, &KernelSchedule::default()).unwrap();
        assert!(matches!(output.artifact(), Artifact::Cuda(artifact) if artifact.pointer_alignment() == 16));

        if linked_versions().unwrap()["assembler_version"] == "13.4.92" {
            assert!(matches!(output.artifact(), Artifact::Cuda(artifact)
                if artifact.format() == CudaArtifactFormat::Cubin && artifact.target_architecture() == "sm_100"));
        } else {
            assert!(matches!(output.artifact(), Artifact::Cuda(artifact)
                if artifact.format() == CudaArtifactFormat::Ptx
                    && std::str::from_utf8(artifact.bytes()).unwrap().contains("atom.relaxed.gpu.global.cas.b32")));
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn test_compiler_compile_native_scratch_budget() {
        if var("RYFT_RUN_TRITON_COMPILER_TESTS").ok().as_deref() != Some("1") {
            return;
        }
        let compiler = Compiler::new();
        let r#type = ArrayType::new_static(DataType::F32, [64, 64]);
        let definition = matrix::definition(&r#type, &r#type).unwrap();
        let kernel = definition.verify().unwrap();
        let target = Target::Cuda { major: 12, minor: 1 };
        let options = Options::default();
        let schedule = KernelSchedule::default();
        let output = compiler.compile(&kernel, &target, &options, &schedule).unwrap();
        let bytes = match output.artifact() {
            Artifact::Cuda(artifact) => artifact.launch_dimensions().dynamic_shared_memory_bytes() as usize,
            #[cfg(feature = "rocm")]
            Artifact::Rocm(_) => panic!("expected CUDA output"),
        };
        assert!(bytes > 0);

        // Only native compilation knows the scratch needed by this dot product. Admission alone cannot enforce it.
        let exact = schedule.with_maximum_scratch_bytes(bytes);
        compiler.compile(&kernel, &target, &options, &exact).unwrap();
        let limit = bytes - 1;
        let limited = schedule.with_maximum_scratch_bytes(limit);
        compiler.admit(&kernel, &target, &options, &limited).unwrap();
        assert!(matches!(
            compiler.compile(&kernel, &target, &options, &limited),
            Err(KernelCompilationError::Compiler(Error::Artifact { message }))
                if message == format!(
                    "native kernel requires {bytes} shared memory bytes but the scratch budget is {limit} bytes"
                ),
        ));
    }

    #[cfg(feature = "rocm")]
    #[test]
    fn test_compiler_compile_native_rocm() {
        /// Has no loop over tiles, whose checked indices would need an assertion that the AMD lowering rejects.
        #[kernel(crate = "ryft_kernels")]
        fn dot(
            #[input(data_type = F32, rank = 2)] left: &Array,
            #[input(data_type = F32, rank = 2)] right: &Array,
            #[output(data_type = F32, shape = [left.shape()[0], right.shape()[1]])] output: &mut Array,
        ) {
            output.store(left.load().dot(right.load()));
        }

        if var("RYFT_RUN_TRITON_COMPILER_TESTS").ok().as_deref() != Some("1") {
            return;
        }

        // The compiler reports dynamic shared memory separately from the static allocation in the HSACO descriptor.
        let input = ArrayType::new_static(DataType::F32, [256]);
        let vector = vector::definition(&input, &input).unwrap();
        let input = ArrayType::new_static(DataType::F32, [32, 32]);
        let dot = dot::definition(&input, &input).unwrap();
        for (architecture, definition, shared_memory_bytes) in
            [("gfx90a", &vector, 0), ("gfx942", &vector, 0), ("gfx942", &dot, 4096)]
        {
            let kernel = definition.verify().unwrap();
            let target = Target::Rocm { architecture: architecture.into() };
            let output =
                Compiler::new().compile(&kernel, &target, &Options::default(), &KernelSchedule::default()).unwrap();
            match output.artifact() {
                Artifact::Rocm(artifact) => {
                    assert_eq!(artifact.target(), architecture);
                    assert_eq!(artifact.entry_name(), "ryft_kernel");
                    assert_eq!(artifact.parameter_count(), 3);
                    assert_eq!(artifact.launch_dimensions().block(), [256, 1, 1]);
                    assert_eq!(artifact.launch_dimensions().dynamic_shared_memory_bytes(), shared_memory_bytes);
                }
                #[cfg(feature = "cuda")]
                Artifact::Cuda(_) => panic!("expected ROCm output"),
            }
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn test_compiler_compile_native_output_limits() {
        if var("RYFT_RUN_TRITON_COMPILER_TESTS").ok().as_deref() != Some("1") {
            return;
        }
        let compiler = Compiler::new();
        let r#type = ArrayType::new_static(DataType::F32, [256]);
        let definition = vector::definition(&r#type, &r#type).unwrap();
        let kernel = definition.verify().unwrap();
        let target = Target::Cuda { major: 12, minor: 1 };
        let schedule = KernelSchedule::default();

        // One element per thread keeps this fixture's diagnostics focused on output validation.
        for (limit, expected) in [(1024, "compiler artifact exceeds its byte limit"), (8, "compiler")] {
            let options = Options::default().with_warp_count(8).unwrap().with_output_limits(1, limit).unwrap();
            let error = compiler.compile(&kernel, &target, &options, &schedule).unwrap_err();
            let KernelCompilationError::Compiler(Error::Compilation { message }) = error else {
                panic!("expected a native compilation error, got {error:?}");
            };
            assert_eq!(message, expected);
        }
    }

    #[test]
    fn test_kernel_compilation_error_from() {
        assert!(matches!(
            KernelCompilationError::from(Error::Unavailable { message: "target missing".into() }),
            KernelCompilationError::Unavailable { message } if message == "target missing"
        ));
        assert!(matches!(
            KernelCompilationError::from(Error::IncompatibleVersions),
            KernelCompilationError::Incompatible { message }
                if message == "compiler installation differs from the qualified source and toolchain contract"
        ));
        assert!(matches!(
            KernelCompilationError::from(Error::Unsupported { operation: "dot", reason: "precision".into() }),
            KernelCompilationError::Unsupported { owner, operation: "dot", requested, capability, .. }
                if owner == "ryft_triton::kernels" && requested == "precision" && capability == "direct Triton lowering"
        ));
        assert!(matches!(
            KernelCompilationError::from(Error::Compilation { message: "native diagnostic".into() }),
            KernelCompilationError::Compiler(Error::Compilation { message }) if message == "native diagnostic"
        ));
    }

    #[test]
    fn test_decode_diagnostics() {
        assert_eq!(decode_diagnostics(b"error", 5), "error");
        assert_eq!(decode_diagnostics("é".as_bytes(), 2), "é");
        assert_eq!(decode_diagnostics(&"aé".as_bytes()[..2], 2), "a");
    }

    #[test]
    fn test_copy_native_bytes() {
        let bytes = [1, 2, 3];
        assert_eq!(unsafe { copy_native_bytes(bytes.as_ptr(), bytes.len(), 3) }.unwrap(), bytes);
        assert_eq!(unsafe { copy_native_bytes(null(), 0, 3) }.unwrap(), Vec::<u8>::new());

        for (pointer, size, maximum) in [(null(), 1, 3), (bytes.as_ptr(), 3, 2)] {
            assert!(matches!(unsafe { copy_native_bytes(pointer, size, maximum) },
                Err(Error::Artifact { message }) if message == "native output is null or exceeds its size limit"));
        }
    }

    #[test]
    fn test_tokens() {
        assert_eq!(
            tokens(".entry /* comment */ kernel(\".entry fake\") // ignored\n{}").unwrap(),
            [".entry", "kernel", "(", ")", "{", "}"]
        );
        assert!(matches!(
            tokens("/* unterminated"),
            Err(Error::Artifact { message }) if message == "unterminated PTX comment"
        ));
        assert!(
            matches!(tokens("\"unterminated"), Err(Error::Artifact { message }) if message == "unterminated PTX string")
        );
    }

    #[test]
    fn test_cuda_ptx_version() {
        let mut versions = versions();
        assert_eq!(cuda_ptx_version(&versions), Some(("9.0", false)));
        versions["assembler_version"] = json!("13.2.51");
        assert_eq!(cuda_ptx_version(&versions), Some(("9.0", false)));

        // The native bridge still emits 9.0. Only strict additions need the newer assembler.
        versions["assembler_version"] = json!("13.4.92");
        assert_eq!(cuda_ptx_version(&versions), Some(("9.0", true)));
        versions["cuda_toolkit_version"] = json!(12090);
        assert_eq!(cuda_ptx_version(&versions), None);
    }

    #[test]
    fn test_lower_ptx_atomics() {
        // A thread with an inactive or replicated element skips the entire retry loop. Only failed comparisons retry.
        let source = "@%p1 atom.global.gpu.acq_rel.add.f32 %r2, [ %rd1 + 0 ], %r3;";
        let instructions = tokens(source).unwrap();
        let bytes = lower_ptx_atomics(source, &instructions, false, true, 1024).unwrap().unwrap();
        assert_eq!(
            String::from_utf8(bytes).unwrap(),
            indoc! {"
                {
                @!%p1 bra ryft_done_5;
                fence.sc.gpu;
                .reg .b32 expected, observed, desired;
                .reg .f32 prior, update, sum;
                .reg .pred failed;
                mov.b32 update, %r3;
                mov.u32 observed, 0;
                ryft_retry_5:
                mov.b32 expected, observed;
                mov.b32 prior, expected;
                add.rn.f32 sum, prior, update;
                mov.b32 desired, sum;
                atom.relaxed.gpu.global.cas.b32 observed, [ %rd1 + 0 ], expected, desired;
                setp.ne.b32 failed, observed, expected;
                @failed bra ryft_retry_5;
                mov.b32 %r2, observed;
                fence.acquire.gpu;
                ryft_done_5:
                }"},
        );

        // LLVM emits scalar additions inside a branch. An isolated addition needs no inter-instruction fences.
        let scalar = ".version 9.0\natom.acq_rel.gpu.global.add.f32 %r3, [%rd1], %r2;";
        let bytes = lower_ptx_atomics(scalar, &tokens(scalar).unwrap(), true, false, 1024).unwrap().unwrap();
        assert_eq!(
            String::from_utf8(bytes).unwrap(),
            indoc! {"
                .version 9.4
                {
                atom.relaxed.gpu.global.add.noftz.f32 %r3, [%rd1], %r2;
                ryft_done_13:
                }"},
        );

        // Reductions and comments stay untouched, even with the new assembler.
        let reduction = "red.global.gpu.relaxed.add.f32 [%rd0], %r1; // atom.global.gpu.acq_rel.add.f32";
        assert_eq!(lower_ptx_atomics(reduction, &tokens(reduction).unwrap(), true, false, 1024).unwrap(), None);
        assert!(matches!(
            lower_ptx_atomics(source, &instructions, false, true, source.len()),
            Err(Error::Artifact { message }) if message == "lowered PTX exceeds the artifact size limit"
        ));
        let vector = source.replace(".add.", ".add.v2.");
        assert!(matches!(
            lower_ptx_atomics(&vector, &tokens(&vector).unwrap(), false, true, 1024),
            Err(Error::Artifact { message }) if message == "unexpected PTX for a strict F32 addition"
        ));
    }

    #[test]
    fn test_validate_ptx() {
        let header = tokens(PTX).unwrap();
        assert_eq!(validate_ptx(&header, "9.0", "12.1", &metadata()).unwrap(), "sm_121");

        let accelerated = PTX.replace("sm_121", "sm_103a");
        let accelerated = tokens(&accelerated).unwrap();
        assert_eq!(validate_ptx(&accelerated, "9.0", "10.3a", &metadata()).unwrap(), "sm_103a");
        for capability in ["10.3", "10.0a"] {
            assert!(matches!(validate_ptx(&accelerated, "9.0", capability, &metadata()), Err(Error::Artifact { .. })));
        }

        let older = PTX.replace("9.0", "8.8");
        assert_eq!(validate_ptx(&tokens(&older).unwrap(), "8.8", "12.1", &metadata()).unwrap(), "sm_121");
        assert!(matches!(validate_ptx(&header, "8.8", "12.1", &metadata()), Err(Error::Artifact { message })
            if message == "PTX declarations differ from the native artifact contract"));

        for source in [
            PTX.replace("sm_121", "sm_80"),
            PTX.replace(".u64", ".u32"),
            PTX.replace("128", "256"),
            PTX.replace(".global", ".shared"),
            PTX.replace("9.0", "8.0"),
            format!("{PTX}\n{PTX}"),
        ] {
            let changed = tokens(&source).unwrap();
            assert!(matches!(validate_ptx(&changed, "9.0", "12.1", &metadata()), Err(Error::Artifact { message })
                if message == "PTX declarations differ from the native artifact contract"));
        }

        let mut changed = metadata();
        changed.argument_count = 2;
        assert!(matches!(validate_ptx(&header, "9.0", "12.1", &changed), Err(Error::Artifact { message })
            if message == "PTX declarations differ from the native artifact contract"));
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn test_assemble_ptx_output_limits() {
        if var("RYFT_RUN_TRITON_COMPILER_TESTS").ok().as_deref() != Some("1")
            || linked_versions().unwrap()["assembler_version"] != "13.4.92"
        {
            return;
        }

        let options = Options::default().with_output_limits(1, 16).unwrap();
        assert!(matches!(
            assemble_ptx(PTX.as_bytes(), "sm_121", &options),
            Err(Error::Artifact { message }) if message == "cubin exceeds the artifact size limit"
        ));
        assert!(matches!(
            assemble_ptx(b"invalid", "sm_121", &options),
            Err(Error::Compilation { message }) if message.len() == 16
        ));
    }
}
