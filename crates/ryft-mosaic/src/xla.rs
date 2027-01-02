//! XLA custom calls for binary Mosaic GPU compiler inputs handled by the native PJRT runtime.
//!
//! [`MosaicGpuCustomCallAdapter`] validates the [`CompiledKernel`] against the [`VerifiedKernel`] and builds a custom
//! call with dense row-major buffers. The native `mosaic_gpu_v2` handler owns compilation, resource serialization,
//! caching and execution. [`Target`] checks the live device facts before execution.
//!
//! The compiled module already specifies the [launch](CompiledKernel::launch). The adapter forwards those exact
//! bytes and their [hash](CompiledKernel::hash), even when the compiler chose the dimensions automatically.
//! A [binding](KernelCompilerBinding) checks the target and kernel again before reusing a call.
//!
//! The pinned CUDA platform must support the [declared PTX ISA](Target::with_ptx_version), if any. The native
//! compilation provider checks the actual PTX compiler and LLVM support before selecting their common PTX ISA. Native
//! compilation and loading remain responsible for driver compatibility because PJRT does not expose those provider or
//! driver versions here. The `10.1` target spelling is restricted to the pinned CUDA 12.9 runtime. Targets `10.7`
//! and `11.0` require the pinned CUDA 13.4 runtime with PTX 9.4 and 9.0 respectively. The target must match the exact
//! compute capability of every selected device. Shared memory budgets above 48 KiB require each device to report
//! sufficient capacity through PJRT's `shared_memory_per_block_optin` attribute.
//!
//! [`GpuOperation`] converts to and from the erased [`KernelExtension`](ryft_xla::KernelExtension) carrier.
//! Stage kernels that use GPU extensions with [`call_kernel`](ryft_kernels::KernelCallContext::call_kernel) and compile
//! them with a binding created by [`new_with_extensions`](ryft_xla::KernelCompilerBinding::new_with_extensions)
//! for that family.
//!
//! Use [`stage_peer_kernel`](ryft_xla::KernelStagingContext::stage_peer_kernel) inside a manual
//! [`shard_map`](ryft_core::shard_map()) for a [`PeerKernel`](ryft_kernels::PeerKernel) with a portable body or a
//! body using [`GpuOperation`]. XLA materializes peer inputs before the local custom call and routes peer outputs
//! afterward. Pass a received output to a second call to order the two stages. This keeps the native buffer ABI
//! unchanged and makes remote consumers visible to XLA's buffer assignment. The native collective barrier precedes
//! the launch, so it cannot guarantee that local storage remains live through the last remote read. A kernel that
//! accesses the buffers of other devices itself therefore needs a verified [`PeerProtocol`]. Bind it with
//! [`MosaicGpuCustomCallAdapter::bind_peers`].

use std::num::NonZeroUsize;
use std::sync::Arc;

use sha2::{Digest, Sha256};

use ryft_core::{CustomCallOperation, EffectClass, ProgramError};
use ryft_kernels::{
    DEFAULT_KERNEL_VERIFICATION_MAXIMUM_PROGRAMS, KernelDefinition, KernelExtension, KernelSchedule, PeerProtocol,
    VerifiedKernel,
};
use ryft_pjrt::{VERSION as PJRT_VERSION, Value as PjrtValue};
use ryft_xla::{
    CompilationOptions, KernelCallError, KernelCallOperationExtension, KernelCompilerBinding, KernelCustomCallAdapter,
    KernelDeviceFacts, KernelExecutionFacts, KernelExtension as XlaKernelExtension, KernelRegion, KernelTarget,
    PeerKernelBinding,
};
use ryft_xla_sys::mlir::dialects::mosaic::gpu::{
    MOSAIC_GPU_FFI_TARGET, MOSAIC_GPU_RESOURCE_SCHEMA_VERSION, MOSAIC_GPU_SERDE_VERSION,
};

use crate::kernels::gpu::{
    CompiledKernel, Compiler, DEFAULT_SHARED_MEMORY_BYTES, GpuOperation, Options, PeerPlan, Target,
};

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
        if compiled.peers().is_some() {
            return Err(KernelCallError::Invalid {
                message: "Mosaic GPU peer modules require their checked peer binding".to_owned(),
            });
        }
        checked_call(kernel, compiled, false)
    }
}

impl MosaicGpuCustomCallAdapter {
    /// Binds a verified communication protocol to one native Mosaic GPU program per device. The kernel reads
    /// and writes peer buffers directly. Only buffers accessed by another device need entries in the address table.
    /// Transfers of local buffers use the addresses supplied to the kernel.
    ///
    /// Pass the returned [binding](PeerKernelBinding::binding) to the compilation options and
    /// [stage](PeerKernelBinding::stage) the call directly inside a checked manual shard map. Use the protocol's
    /// exact [device mesh](PeerProtocol::mesh). Each participant must enter the same call in the same order.
    ///
    /// Two to eight devices form a ring in mesh order. A peer input reads from the preceding device and a peer
    /// output writes to the next. Signals, waits and transfers run before the body, at each
    /// [exchange point](crate::kernels::gpu::ExplicitKernel::exchange) and after the body. Use
    /// [`Self::bind_multimem_peers`] to require symmetric mappings for eligible transfers. A transfer between disjoint
    /// windows is fastest if both windows start at a multiple of 16 bytes and their length is one as well.
    ///
    /// A device can run a grid of several blocks if the kernel has no exchange points and its protocol starts with
    /// [`PeerStep::Run`](ryft_kernels::PeerStep::Run). Each block counts its completion in device memory. The last
    /// block to finish performs the remaining steps. No block waits for an unscheduled block, so the grid does not
    /// have to fit on the device at once.
    ///
    /// For a kernel with one block, the compiler can launch additional blocks that share long transfers before the
    /// first run. The last block to finish its part runs the body. Each block reserves the registers and the shared
    /// memory of the body. The compilation report shows the number of blocks as `peer_transfer_blocks`. Use
    /// [`KernelSchedule::with_persistent_workers`] to limit it. A limit of one turns the sharing off.
    ///
    /// Every wait traps after about eight seconds of polling its counters, so that a failure on one device cannot
    /// block the others indefinitely. Balance the work that precedes a signal on one device and its wait on another.
    /// A trap fails the launch, and the process must restart before it can use CUDA again. To communicate through
    /// XLA collectives instead, use
    /// [`stage_peer_protocol`](ryft_xla::KernelStagingContext::stage_peer_protocol).
    ///
    /// The devices can belong to several processes if they can access the memory of each other directly, as over NVLink
    /// within one machine. A device can then access only the outputs of other devices, not their inputs. XLA allocates
    /// these outputs and the counters in collective memory, which has the requirements of [`Self::bind_multimem_peers`].
    ///
    /// # Errors
    ///
    /// Rejects unverified protocols and unsupported peer accesses, placements, grids or compiler configurations.
    /// Device support for peer mappings is checked by the native runtime when preparing the executable.
    pub fn bind_peers<const N: usize>(
        protocol: &PeerProtocol<'_, N, GpuOperation>,
        target: Target,
        options: Options,
        schedule: KernelSchedule,
    ) -> Result<PeerKernelBinding<GpuOperation>, KernelCallError> {
        let plan = PeerPlan::new(protocol).map_err(|error| KernelCallError::Compiler(Arc::new(error)))?;
        PeerAdapter(plan).bind(protocol, target, options, schedule)
    }

    /// Binds a [peer protocol](PeerProtocol) as in [`Self::bind_peers`], using `multimem` instructions for eligible
    /// transfers over all devices in the mesh. Multicast stores accept disjoint windows of any element type if their
    /// offsets and length are multiples of 16 bytes, and other windows of 32- or 64-bit integers and floats. Reductions
    /// accept 32- or 64-bit integers in outputs. Other steps, including reductions of inputs and of floats, retain
    /// their order and ordinary peer accesses. So do multicasts shared by several blocks, for which ordinary stores are
    /// faster. A direct reduction of equal input shards with a single final rendezvous also qualifies, because the
    /// rendezvous can use a multicast.
    ///
    /// XLA allocates the corresponding outputs and the private counters in collective memory. In every call, the
    /// devices exchange the addresses of all other buffers that they share. If these are only inputs of at most 32 MiB
    /// in total on each of more than two devices, the binding avoids this exchange by requesting collective memory for
    /// them as well. XLA then copies each of them that is an input of the whole program, which needs additional memory
    /// of the same size.
    ///
    /// This requires PTX 8.1 or later and a CUDA system with multicast memory. The pinned runtime checks the
    /// hardware and establishes the symmetric mappings when preparing the executable. Use [`Self::bind_peers`]
    /// to run the same protocol without requiring that support.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::bind_peers`] and rejects a target without `multimem` support or a protocol
    /// with no eligible transfer or final rendezvous.
    pub fn bind_multimem_peers<const N: usize>(
        protocol: &PeerProtocol<'_, N, GpuOperation>,
        target: Target,
        options: Options,
        schedule: KernelSchedule,
    ) -> Result<PeerKernelBinding<GpuOperation>, KernelCallError> {
        let plan = PeerPlan::new(protocol)
            .and_then(|plan| plan.with_multimem(&target))
            .map(|plan| plan.with_symmetric_inputs(protocol.kernel().definition().operation()))
            .map_err(|error| KernelCallError::Compiler(Arc::new(error)))?;
        PeerAdapter(plan).bind(protocol, target, options, schedule)
    }
}

/// Checks the logical slots before the runtime appends any private peer buffers and metadata.
fn checked_call<Extension: KernelExtension>(
    kernel: &VerifiedKernel<'_, Extension>,
    compiled: &CompiledKernel,
    peers: bool,
) -> Result<CustomCallOperation, KernelCallError> {
    let logical = kernel.definition().operation();
    if !logical.prefetch_types().is_empty() {
        return Err(KernelCallError::Invalid {
            message: "Mosaic GPU requires scalar prefetch specialization before custom call construction".to_owned(),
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
        .with_attribute("uses_xla_collective_metadata", peers)
        .with_attribute("use_custom_barrier", false);

    if has_assertion {
        operation = operation.with_effect_class(EffectClass::OrderedAssertion);
    }

    for (output, input) in logical.aliases() {
        operation = operation.with_input_output_alias(input, output)?;
    }

    Ok(operation)
}

/// Only the verified binding can enable the handler's collective ABI.
struct PeerAdapter(PeerPlan);

impl PeerAdapter {
    /// Installs the same checked plan in the compiler and in the adapter that supplies its addresses.
    fn bind<const N: usize>(
        mut self,
        protocol: &PeerProtocol<'_, N, GpuOperation>,
        target: Target,
        options: Options,
        schedule: KernelSchedule,
    ) -> Result<PeerKernelBinding<GpuOperation>, KernelCallError> {
        let operation = protocol.kernel().definition().operation();
        let devices = protocol.mesh().devices();
        if devices.iter().any(|device| device.process_index() != devices[0].process_index()) {
            self.0 = self
                .0
                .with_symmetric_buffers(operation, &target)
                .map_err(|error| KernelCallError::Compiler(Arc::new(error)))?;
        }

        let counters = u32::try_from(self.0.counter_words()).map_err(|_| KernelCallError::Invalid {
            message: "Mosaic GPU peer counter count exceeds the supported range".into(),
        })?;
        let inputs = self.0.symmetric_inputs().to_vec();
        let mut outputs = self.0.symmetric_outputs().to_vec();
        if self.0.symmetric_counters() {
            // The private counter result follows all the ordinary outputs.
            outputs.push(operation.parameter_output_types().count());
        }

        let binding = KernelCompilerBinding::new_with_extensions::<_, _, GpuOperation>(
            Compiler,
            target,
            options.with_peers(self.0.clone()),
            schedule,
            self,
            1,
        )?;

        // SAFETY: The compiler and adapter retain the same immutable plan. Its key includes the peer bindings and
        // instructions. The device barrier of the custom call precedes all kernels, so the first steps can access the
        // buffers of other devices without a signal. The waits of the protocol or a final rendezvous protect every
        // buffer through the last remote access.
        unsafe { PeerKernelBinding::new(protocol, binding, counters, &inputs, &outputs) }
    }
}

impl KernelCustomCallAdapter<CompiledKernel, GpuOperation> for PeerAdapter {
    fn configuration_key(&self) -> Result<Vec<u8>, KernelCallError> {
        let mut key = format!(
            "Mosaic GPU peer embedding 2; target {MOSAIC_GPU_FFI_TARGET}; source {MOSAIC_GPU_SERDE_VERSION}; \
             resources {MOSAIC_GPU_RESOURCE_SCHEMA_VERSION}; inputs then counters then outputs then counters; \
             row-major; ordered local ranks; device barrier"
        );

        if self.0.symmetric_counters() {
            let (inputs, outputs) = (self.0.symmetric_inputs(), self.0.symmetric_outputs());
            key.push_str(&format!("; symmetric inputs {inputs:?} and outputs {outputs:?}"));
        }

        Ok(key.into_bytes())
    }

    fn custom_call(
        &self,
        kernel: &VerifiedKernel<'_, GpuOperation>,
        compiled: &CompiledKernel,
    ) -> Result<CustomCallOperation, KernelCallError> {
        if compiled.peers() != Some(&self.0) {
            return Err(KernelCallError::Invalid {
                message: "Mosaic GPU peer module differs from the verified protocol".into(),
            });
        }
        let ranks = (0..self.0.ranks()).map(|rank| rank.to_string()).collect::<Vec<_>>().join(",");
        let call = checked_call(kernel, compiled, true)?;
        let buffers = compiled.buffer_types().len();
        let inputs = buffers - call.output_types().len();
        let peers = self.0.peer_buffers(compiled.parameter_slots(), buffers);

        // ParameterMemoryMode in mosaic_gpu.proto assigns 1 to local, 2 to peer and 3 to symmetric memory.
        // XLA inserts a zeroed counter array after the inputs and its alias after the outputs. Other ranks
        // write these counters even when the body only reads local inputs.
        let mut modes = vec!["2"; buffers + 2];
        for (buffer, peer) in peers.into_iter().enumerate() {
            if !peer {
                modes[buffer + usize::from(buffer >= inputs)] = "1";
            }
        }

        if self.0.symmetric_counters() {
            modes[inputs] = "3";
            modes[buffers + 1] = "3";
            for &input in self.0.symmetric_inputs() {
                modes[input] = "3";
            }
            for &output in self.0.symmetric_outputs() {
                modes[inputs + 1 + output] = "3";
            }
        }

        Ok(call
            .with_attribute("xla_replica_ids", ranks)
            .with_attribute("skip_device_barrier", false)
            .with_attribute("parameter_memory_modes", modes.join(",")))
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

        // CUDA 12.9 only accepts PTX through 8.8, before the target names `sm_110` and `sm_107` existed.
        let (major, minor) = self.compute_capability();
        if let Some((ptx_major, ptx_minor)) = self.minimum_tmem_ptx()
            && (ptx_major, ptx_minor) > maximum_ptx
        {
            return Err(KernelCallError::Invalid {
                message: format!(
                    "compute capability `{major}.{minor}` requires PTX {ptx_major}.{ptx_minor} and the pinned CUDA \
                     13.4 runtime",
                ),
            });
        }

        // CUDA 13 renamed `sm_101` to `sm_110` and no longer accepts the former assembler target.
        if self.compute_capability() == (10, 1) && facts.platform_version() == "cuda 13040" {
            return Err(KernelCallError::Invalid {
                message: "compute capability `10.1` requires the pinned CUDA 12.9 runtime".to_owned(),
            });
        }

        let expected = PjrtValue::String(format!("{major}.{minor}"));
        let requested = self.maximum_shared_memory_bytes();
        for device in facts.devices() {
            if device.attributes().get("compute_capability") != Some(&expected) {
                return Err(KernelCallError::Invalid {
                    message: format!("Mosaic GPU requires exact device compute capability `{major}.{minor}`"),
                });
            }

            let available = shared_memory_bytes(device);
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

impl TryFrom<&KernelExecutionFacts> for Target {
    type Error = KernelCallError;

    /// Derives a common target for the devices of an XLA kernel call. The least available shared memory limits the
    /// entire mesh. A missing processor count leaves the scheduling hint unset. The CUDA version alone does not
    /// establish which PTX instructions the code generator can emit.
    ///
    /// # Errors
    ///
    /// Returns an error for missing or conflicting compute capabilities, incompatible CUDA or PJRT versions, or a
    /// capacity that the compiler cannot represent.
    fn try_from(facts: &KernelExecutionFacts) -> Result<Self, Self::Error> {
        let devices = facts.devices();
        let capability = devices.first().and_then(|device| {
            let PjrtValue::String(version) = device.attributes().get("compute_capability")? else { return None };
            let (major, minor) = version.split_once('.')?;
            Some((major.parse().ok()?, minor.parse().ok()?))
        });

        let Some((major, minor)) = capability else {
            return Err(KernelCallError::Invalid { message: "Mosaic GPU requires a device compute capability".into() });
        };

        let bytes = devices.iter().map(shared_memory_bytes).min().unwrap();
        let mut target = Self::new(major, minor)
            .and_then(|target| target.with_maximum_shared_memory_bytes(bytes))
            .map_err(|error| KernelCallError::Invalid { message: error.to_string() })?;
        if let Some(Some(count)) = devices.iter().map(|device| capacity(device, "core_count")).min() {
            target = target.with_multiprocessor_count(count);
        }

        target.admit_execution(facts)?;
        Ok(target)
    }
}

impl Compiler {
    /// Proposes native implementations of `kernels` to [`KernelTuner::prepare_contract`]. The kernels are usually
    /// specializations of one source with different tile sizes, each with a name that is unique in the search.
    ///
    /// A kernel with a portable product gets one region for each matrix family, called, for example, `k32 (Tmem)`.
    /// Calling this method opts into native accumulation order and rounding, and the contract decides how far the
    /// results can differ from the reference. An [explicit family](Options::with_mma) restricts the search to that
    /// family. Any other kernel gets a single region under its own name. Every region keeps the remaining options and
    /// the schedule, including an explicit launch, stage count or scratch limit.
    ///
    /// The method does not check admission. The tuner excludes a region that the compiler rejects before running it
    /// and gives the reason in [`KernelCandidateReport::rejection`](ryft_xla::KernelCandidateReport::rejection). Each
    /// region counts against the candidate limit of the [budget](ryft_xla::KernelTuningBudget), and so does the
    /// reference. An admitted region that then fails to lower, compile or execute ends the whole search with an error.
    /// Use `Target::try_from` to derive `target` from the facts of the devices that run the search. The regions replace
    /// any kernel compiler binding of `compilation`.
    ///
    /// # Errors
    ///
    /// Returns an error if a compiler binding cannot be created.
    ///
    /// [`KernelTuner::prepare_contract`]: ryft_xla::KernelTuner::prepare_contract
    #[track_caller]
    pub fn native_regions<'o>(
        &self,
        kernels: &[(&str, &'o KernelDefinition)],
        target: &Target,
        options: &Options,
        schedule: &KernelSchedule,
        compilation: &CompilationOptions,
    ) -> Result<Vec<KernelRegion<'o>>, KernelCallError> {
        let mut regions = Vec::new();
        for &(name, definition) in kernels {
            let mut candidates = self.matrix_options(definition, options);
            let products = !candidates.is_empty();
            if !products {
                candidates.push(options.clone());
            }

            for candidate in candidates {
                let name = match candidate.mma() {
                    Some(family) if products => format!("{name} ({family:?})"),
                    _ => name.to_owned(),
                };

                let binding = KernelCompilerBinding::new(
                    *self,
                    target.clone(),
                    candidate,
                    *schedule,
                    MosaicGpuCustomCallAdapter,
                    DEFAULT_KERNEL_VERIFICATION_MAXIMUM_PROGRAMS,
                )?;

                let compilation = compilation.clone().with_kernel_compiler_binding(binding);
                regions.push(KernelRegion::kernel(name, compilation, definition));
            }
        }

        Ok(regions)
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

/// Reads positive integer attributes without treating a missing device fact as unlimited capacity.
fn capacity(device: &KernelDeviceFacts, name: &str) -> Option<NonZeroUsize> {
    let PjrtValue::I64(value) = device.attributes().get(name)? else { return None };
    NonZeroUsize::new(usize::try_from(*value).ok()?)
}

fn shared_memory_bytes(device: &KernelDeviceFacts) -> usize {
    capacity(device, "shared_memory_per_block_optin").map_or(DEFAULT_SHARED_MEMORY_BYTES, NonZeroUsize::get)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::num::NonZeroUsize;
    use std::panic::Location;
    use std::sync::atomic::AtomicBool;
    use std::time::Duration;

    use pretty_assertions::assert_eq;

    use ryft_core::{
        AddOperation, Array, ArrayIrOperation, ArrayIrType, ArrayOperation, ArrayType, Context, CustomCallAttribute,
        DataType, Device, DeviceMesh, DiskCache, Dot, DotDimensionNumbers, LogicalMesh, MeshAxis, MeshAxisType,
        NamedAxis, ParameterProjection, ProgramError, ReferenceRead, ReferenceWrite, Sharding, TracingContext,
        TypeError, bf16,
    };
    use ryft_kernels::{
        Grid, KernelCallContext, KernelCallOperation, KernelCatalog, KernelCompilationError,
        KernelCompilerConfiguration, KernelDefinition, KernelNumerics, KernelOperation, KernelParameter,
        KernelParameterAccess, KernelRequest, KernelSchedule, KernelSetting, NoKernelExtension, PeerBinding,
        PeerKernel, PeerReduction, PeerSignal, PeerStep, PeerWindow,
    };
    use ryft_macros::kernel;
    use ryft_pjrt::Version as PjrtVersion;
    use ryft_xla::{
        Constant, CustomCallOperationKernelExtension, KernelCandidateReport, KernelCompilerBinding, KernelCustomCall,
        KernelDeviceFacts, KernelSelectionOptions, KernelSelectionReport, KernelStagingContext, KernelTuner,
        KernelTuningBudget, KernelTuningError, Operation as XlaOperation, Platform, PreparedKernel, Session, Tracer,
    };

    use crate::kernels::gpu::scheduling::{LoopWork, Schedule, SharedOffset};
    use crate::kernels::gpu::tests::{
        checked_scalar_definition, copy_definition, dense_definition, gpu_session, projection_definition,
        tmem_definition, warp_mma_definition,
    };
    use crate::kernels::gpu::{
        Accumulation, Compiler, Error as GpuError, ExplicitKernel, Launch, LoopSchedule, Mma, Options, ProductSchedule,
        TmemOperation,
    };

    use super::*;

    /// Each program owns a 128 by 64 output tile and adds `DEPTH` terms to each of its entries per iteration.
    #[kernel(crate = "ryft_kernels", requires = left.shape()[1] == right.shape()[0])]
    fn tiled_product<const DEPTH: usize>(
        #[input(data_type = BF16, rank = 2)] left: &Array,
        #[input(data_type = BF16, rank = 2)] right: &Array,
        #[output(data_type = F32, shape = [left.shape()[0], right.shape()[1]], tile = [128, 64], boundary = in_bounds)]
        output: &mut Array,
    ) {
        let [row, column] = output.tile_index();
        let left_tiles = left.tiles([128, DEPTH]).pad(0.0);
        let right_tiles = right.tiles([DEPTH, 64]).pad(0.0);
        let mut total = zeros::<f32>([128, 64]);
        for index in 0..left.shape()[1].div_ceil(DEPTH) {
            total += left_tiles.load([row, index]).dot::<f32>(right_tiles.load([index, column]));
        }
        output.store(total);
    }

    /// Selects an implementation of a product of two matrices with 256 rows, 128 terms and 256 columns. The entries
    /// are small integers, so that every order of accumulation gives the same result.
    fn select_product<'o>(
        session: &Session,
        alternatives: impl FnOnce(&CompilationOptions) -> Vec<KernelRegion<'o>>,
        catalog: &mut KernelCatalog<PreparedKernel>,
    ) -> Result<KernelSelectionReport, KernelTuningError> {
        let entry = |row: usize, column: usize| (((row + 1) * (column + 2)) % 127) as i32 - 63;
        let matrix = |rows: usize, columns: usize| {
            Array::from_fn_elements(ArrayType::new_static(DataType::BF16, [rows, columns]), |index| {
                Ok(bf16::from_f32(entry(index / columns, index % columns) as f32))
            })
            .unwrap()
        };
        let expected = Array::from_fn_elements(ArrayType::new_static(DataType::F32, [256, 256]), |index| {
            Ok((0..128).map(|term| entry(index / 256, term) * entry(term, index % 256)).sum::<i32>() as f32)
        })
        .unwrap();

        let mesh = DeviceMesh::new(LogicalMesh::single_device(), vec![session.target().unwrap().devices()[0].device()])
            .unwrap();
        let [left, right] = [[256, 128], [128, 256]].map(|shape| ArrayType::new_static(DataType::BF16, shape));
        let (_, binder) = tiled_product::specialize::<16>(&left, &right).unwrap();
        let environment = session.kernel_environment(&mesh).unwrap();
        let contract = binder.contract("product", 1, environment, KernelNumerics::Exact).unwrap();
        let compilation = CompilationOptions::new(mesh);
        let reference = KernelRegion::new("XLA", compilation.clone(), |inputs| {
            let inputs = inputs.project_parameters::<ArrayType>()?;
            let numbers = DotDimensionNumbers::matmul();
            Ok(vec![inputs[0].dot_with_accumulation_type(&inputs[1], &numbers, DataType::F32)?.into_value()])
        });
        let budget = KernelTuningBudget::new(16, 2, 11, Duration::from_secs(300)).unwrap();
        let seeds = [vec![matrix(256, 128), matrix(128, 256)]];
        let report = KernelTuner::for_session(session).prepare_contract(
            session,
            &contract,
            reference,
            alternatives(&compilation),
            &seeds,
            &KernelSelectionOptions::new(budget, b"tiled-product").with_expected(vec![vec![expected.clone()]]),
            &AtomicBool::new(false),
            catalog,
            catalog.generation() + 1,
        )?;

        let selected = catalog.select(&contract, KernelRequest::new(catalog.generation(), 1)).unwrap();
        let outputs = selected.submit(seeds[0].clone(), PreparedKernel::submit_host).unwrap().r#await().unwrap();
        assert_eq!(outputs[0].as_array().unwrap().copy_to_host().unwrap().storage_bytes(), expected.storage_bytes());
        Ok(report)
    }

    /// Returns what the compiler decided about the matrix family of a candidate with a single kernel.
    fn matrix_setting(candidate: &KernelCandidateReport) -> &KernelSetting {
        &candidate.compiler_reports()[0].settings()["mma"]
    }

    /// Traces XLA programs without an execution session.
    type TestContext = TracingContext<Constant, XlaOperation>;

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

    /// Pins the first of the two input rings and lets the compiler place the second one.
    fn prefetch_sum_tiles(kernel: &VerifiedKernel<'_>) -> Result<LoopSchedule, GpuError> {
        let work = LoopWork::new(kernel)?;
        let body = work.entry().only_loop()?.body();
        let plan = Schedule::ordinary(&work).with_copies(|copies| {
            copies.stage(&body.load(0)?, 3, Some(SharedOffset::new(4096)))?;
            copies.stage(&body.load(1)?, 3, None)
        })?;
        Ok(LoopSchedule::Explicit(plan))
    }

    #[test]
    fn test_mosaic_gpu_custom_call_adapter_configuration_key() {
        let key = <MosaicGpuCustomCallAdapter as KernelCustomCallAdapter<CompiledKernel>>::configuration_key(
            &MosaicGpuCustomCallAdapter,
        )
        .unwrap();
        assert_eq!(
            String::from_utf8(key).unwrap(),
            "Mosaic GPU embedding 1; target mosaic_gpu_v2; source 9; resources 6; inputs then optional assertion \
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
    fn test_mosaic_gpu_custom_call_adapter_custom_call_loop_schedule() {
        let target = Target::new(10, 0).unwrap();
        let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(2).unwrap());
        let options = Options::default().with_mma(Mma::Tmem);
        let ordinary = options.clone().with_loop_schedule(LoopSchedule::Ordinary);
        let pipeline = options.with_loop_schedule(LoopSchedule::Products(ProductSchedule::SingleBlock));
        let adapter = MosaicGpuCustomCallAdapter;
        let default =
            KernelCompilerBinding::new(Compiler, target.clone(), ordinary.clone(), schedule, adapter, 1).unwrap();
        let assigned =
            KernelCompilerBinding::new(Compiler, target.clone(), pipeline.clone(), schedule, adapter, 1).unwrap();
        assert_ne!(default.configuration(), assigned.configuration());

        let definition = projection_definition::<1, 32, 1>(32, 32);
        let other = copy_definition(ArrayType::scalar(DataType::I32));
        let binding = default.clone().with_kernel(&definition, assigned.clone()).unwrap();
        assert_eq!(binding.for_kernel(&other), &default);
        let report = binding.report(&other).unwrap();
        assert_eq!(report.settings()["loop_schedule"], KernelSetting::Applied("ordinary".into()));

        let report = binding.report(&definition).unwrap();
        assert_eq!(report.settings()["loop_schedule"], KernelSetting::Applied("single_block".into()));
        let compiled = definition.verify().unwrap().compile(&Compiler, &target, &pipeline, &schedule).unwrap();
        assert_eq!(compiled.launch(), Launch::new(192).unwrap());

        // A fresh trace of the same kernel selects the same binding. Recheck admission before reusing its module.
        let retraced = projection_definition::<1, 32, 1>(32, 32);
        assert_eq!(binding.for_kernel(&retraced), &assigned);
        binding.admit(&retraced, &execution_facts("cuda 13040", PJRT_VERSION, true, &["10.0"])).unwrap();

        let verified = retraced.verify().unwrap();
        let configuration = Compiler.configuration_key(&target, &pipeline, &schedule).unwrap();
        let call = KernelCustomCall::from_output(&verified, &configuration, &compiled, &adapter).unwrap();
        let key = <MosaicGpuCustomCallAdapter as KernelCustomCallAdapter<CompiledKernel>>::configuration_key(&adapter)
            .unwrap();
        assert_eq!(call.operation().validate_kernel_identity(&verified, Some((&configuration, &key))), Ok(()));

        // Pinning the resolved launch reproduces the native module. XLA still distinguishes the requests,
        // just as it would if the kernel returned to the default binding.
        let pinned = pipeline.with_launch(compiled.launch());
        let repeated = verified.compile(&Compiler, &target, &pinned, &schedule).unwrap();
        assert_eq!(repeated.hash(), compiled.hash());
        for options in [pinned, ordinary] {
            let configuration = Compiler.configuration_key(&target, &options, &schedule).unwrap();
            assert!(matches!(
                call.operation().validate_kernel_identity(&verified, Some((&configuration, &key))),
                Err(KernelCallError::Invalid { message })
                    if message == "kernel configuration digest differs from the expected binding",
            ));
        }
    }

    #[test]
    fn test_mosaic_gpu_custom_call_adapter_custom_call_explicit_copies() {
        /// Changing the number of pairs changes the sum. Changing the depth only affects its implementation.
        #[kernel(crate = "ryft_kernels")]
        fn sum<const PAIRS: usize, const STAGES: usize>(
            #[input(data_type = F32, rank = 1)] source: &Array,
            #[output(data_type = F32, shape = [4])] output: &mut Array,
        ) {
            let tiles = source.tiles([4]).pad(0.0);
            let mut total = zeros::<f32>([4]);
            let mut index = 0u32;
            #[bound(PAIRS)]
            #[pipeline(stages = STAGES)]
            while index < 3u32 {
                total += tiles.load([index]) + tiles.load([index + 1u32]);
                index += 1u32;
            }
            output.store(total);
        }

        let source = ArrayType::new_static(DataType::F32, [16]);
        let (definition, selection) = sum::definition::<3, 3>(&source).unwrap().scheduled(prefetch_sum_tiles).unwrap();
        let options = Options::default().with_loop_schedule(selection);
        let target = Target::new(9, 0).unwrap();
        let schedule = KernelSchedule::new();
        let adapter = MosaicGpuCustomCallAdapter;
        let facts = execution_facts("cuda 13040", PJRT_VERSION, true, &["9.0"]);

        let default =
            KernelCompilerBinding::new(Compiler, target.clone(), Options::default(), schedule, adapter, 1).unwrap();
        let assigned =
            KernelCompilerBinding::new(Compiler, target.clone(), options.clone(), schedule, adapter, 1).unwrap();
        let binding = default.clone().with_kernel(&definition, assigned.clone()).unwrap();
        let compiled = definition.verify().unwrap().compile(&Compiler, &target, &options, &schedule).unwrap();
        let configuration = Compiler.configuration_key(&target, &options, &schedule).unwrap();

        // Reconstruct the source without running the schedule builder again. The first ring must keep its offset.
        let replay = KernelDefinition::from_source(definition.to_source().unwrap()).unwrap();
        binding.admit(&replay, &facts).unwrap();
        let kernel = replay.verify().unwrap();
        let work = LoopWork::new(&kernel).unwrap();
        let first = work.entry().only_loop().unwrap().body().load(0).unwrap().instruction();
        let ring = format!("copy_ring[{},{}]", first.region().index(), first.index());
        let report = binding.report(&replay).unwrap();
        assert_eq!(report.settings()[&ring], KernelSetting::Applied("3 stages at byte 4096 via cp.async".into()));

        // Stage the retained module as a custom call and check that XLA received the complete payload.
        let call = KernelCustomCall::from_output(&kernel, &configuration, &compiled, &adapter).unwrap();
        let (outputs, program) = TracingContext::<Constant, XlaOperation>::trace(
            |inputs: Vec<Tracer>| call.bind(inputs[0].context(), &inputs),
            replay.operation().input_types(),
        )
        .unwrap();
        assert_eq!(outputs, replay.operation().output_types());
        let [staged] = program.instructions() else { panic!("expected a single instruction") };
        let XlaOperation::CustomCall(operation) = staged.operation() else { panic!("expected a custom call") };
        assert_eq!(operation, call.operation());

        // Assignment uses the semantic key. Admission and module reuse must also agree on the loop hint.
        let changed_hint = sum::definition::<3, 2>(&source).unwrap();
        let changed_body = sum::definition::<2, 3>(&source).unwrap();
        assert_eq!(binding.for_kernel(&changed_hint), &assigned);
        assert_eq!(binding.for_kernel(&changed_body), &default);

        for (selected, changed) in [(&binding, changed_hint), (&assigned, changed_body)] {
            let Err(KernelCallError::Compiler(error)) = selected.admit(&changed, &facts) else {
                panic!("expected the stale schedule to be rejected");
            };
            assert!(matches!(
                error.downcast_ref::<KernelCompilationError<GpuError>>(),
                Some(KernelCompilationError::Compiler(GpuError::Invalid { message }))
                    if message == "the loop schedule belongs to a different kernel or loop configuration",
            ));
            assert!(matches!(
                KernelCustomCall::from_output(&changed.verify().unwrap(), &configuration, &compiled, &adapter),
                Err(KernelCallError::Invalid { message })
                    if message == "Mosaic GPU source differs from the verified kernel definition",
            ));
        }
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
    fn test_mosaic_gpu_custom_call_adapter_bind_peers() {
        let array = ArrayType::new_static(DataType::F32, [4]);
        let input = KernelParameter::whole_array(array.clone(), KernelParameterAccess::ReadOnly).unwrap();
        let output = input.clone().with_access(KernelParameterAccess::WriteOnly);
        let operation = KernelCallOperation::new(Grid::empty(), vec![input, output]).unwrap();
        let definition = KernelDefinition::<GpuOperation>::trace(operation, |(references, _)| {
            references[1].write(&references[0].read()?)
        })
        .unwrap();
        let kernel = PeerKernel::new(definition, vec![PeerBinding::Output { parameter: 1 }]).unwrap();
        let logical = LogicalMesh::new(vec![MeshAxis::new("device", 2, MeshAxisType::Manual).unwrap()]).unwrap();
        let mesh = DeviceMesh::new(logical, vec![Device::new(0, 0), Device::new(1, 0)]).unwrap();

        // Both protocols exchange the same outputs. The second one counts two arrivals from each rank.
        let single = [
            PeerStep::Run,
            PeerStep::Signal(&[PeerSignal::Multicast { semaphore: 0, count: 1 }]),
            PeerStep::Wait { semaphore: 0, count: 2 },
        ];
        let double = [
            PeerStep::Run,
            PeerStep::Signal(&[PeerSignal::Multicast { semaphore: 0, count: 2 }]),
            PeerStep::Wait { semaphore: 0, count: 4 },
        ];
        let target = Target::new(10, 0).unwrap();
        let schedule = KernelSchedule::default();
        let [first, second] = [single, double].map(|steps| {
            let protocol = kernel.verify_protocol(&mesh, [&steps, &steps]).unwrap();
            let bound = MosaicGpuCustomCallAdapter::bind_peers(&protocol, target.clone(), Options::default(), schedule)
                .unwrap();
            (PeerPlan::new(&protocol).unwrap(), bound)
        });
        assert_ne!(first.1.binding().configuration(), second.1.binding().configuration());

        // The handler maps the counters and addresses only when the call requests its collective metadata.
        let verified = kernel.definition().verify().unwrap();
        let options = Options::default().with_peers(first.0.clone());
        let compiled = verified.compile(&Compiler, &target, &options, &schedule).unwrap();
        let operation = PeerAdapter(first.0).custom_call(&verified, &compiled).unwrap();
        assert_eq!(operation.output_types(), &[array]);
        assert_eq!(
            operation.attributes(),
            &[
                ("module".to_owned(), CustomCallAttribute::Bytes(compiled.module().to_vec())),
                ("kernel_hash".to_owned(), CustomCallAttribute::Bytes(compiled.hash().to_vec())),
                ("uses_xla_collective_metadata".to_owned(), CustomCallAttribute::Boolean(true)),
                ("use_custom_barrier".to_owned(), CustomCallAttribute::Boolean(false)),
                ("xla_replica_ids".to_owned(), CustomCallAttribute::String("0,1".to_owned())),
                ("skip_device_barrier".to_owned(), CustomCallAttribute::Boolean(false)),
                ("parameter_memory_modes".to_owned(), CustomCallAttribute::String("1,2,2,2".to_owned())),
            ],
        );

        // Neither the ordinary adapter nor another protocol can submit this module.
        assert!(matches!(
            MosaicGpuCustomCallAdapter.custom_call(&verified, &compiled),
            Err(KernelCallError::Invalid { message })
                if message == "Mosaic GPU peer modules require their checked peer binding",
        ));
        assert!(matches!(
            PeerAdapter(second.0).custom_call(&verified, &compiled),
            Err(KernelCallError::Invalid { message })
                if message == "Mosaic GPU peer module differs from the verified protocol",
        ));
    }

    #[test]
    fn test_mosaic_gpu_custom_call_adapter_bind_peers_several_processes() {
        #[kernel(crate = "ryft_kernels", extension = GpuOperation)]
        fn add_on_peer(
            #[input(data_type = U32, rank = 1)] input: &Array,
            #[output(data_type = U32, shape = [4])] local: &mut Array,
            #[output(peer, data_type = U32, shape = [4])] remote: &mut Array,
        ) {
            let value = input.load();
            local.store(value);
            remote.store(value + value);
        }

        #[kernel(crate = "ryft_kernels", extension = GpuOperation)]
        fn copy_from_peer(
            #[input(data_type = U32, rank = 1)] input: &Array,
            #[input(peer = input)] remote: &Array,
            #[output(data_type = U32, shape = [4])] output: &mut Array,
        ) {
            output.store(remote.load());
        }

        let steps = [
            PeerStep::Run,
            PeerStep::Signal(&[PeerSignal::Multicast { semaphore: 0, count: 1 }]),
            PeerStep::Wait { semaphore: 0, count: 2 },
        ];
        let array = ArrayType::new_static(DataType::U32, [4]);
        let logical = LogicalMesh::new(vec![MeshAxis::new("device", 2, MeshAxisType::Manual).unwrap()]).unwrap();
        let mesh = |processes: [usize; 2]| {
            let devices = processes.into_iter().enumerate().map(|(id, process)| Device::new(id, process)).collect();
            DeviceMesh::new(logical.clone(), devices).unwrap()
        };
        let target = Target::new(10, 0).unwrap();
        let schedule = KernelSchedule::default();
        let bind = |kernel: &PeerKernel<GpuOperation>, processes| {
            let mesh = mesh(processes);
            let protocol = kernel.verify_protocol(&mesh, [&steps, &steps]).unwrap();
            MosaicGpuCustomCallAdapter::bind_peers(&protocol, target.clone(), Options::default(), schedule)
        };

        // Only the counters and the output that the other device writes need collective memory.
        let kernel = add_on_peer::definition(&array).unwrap();
        let [first, second, several] = [[0, 0], [1, 1], [0, 1]]
            .map(|processes| bind(&kernel, processes).unwrap().binding().configuration().to_vec());
        assert_eq!(first, second);
        assert_ne!(first, several);
        let mesh = mesh([0, 1]);
        let protocol = kernel.verify_protocol(&mesh, [&steps, &steps]).unwrap();
        let operation = kernel.definition().operation();
        let plan = PeerPlan::new(&protocol).unwrap().with_symmetric_buffers(operation, &target).unwrap();
        assert_eq!(plan.symmetric_outputs(), [1]);
        let verified = kernel.definition().verify().unwrap();
        let options = Options::default().with_peers(plan.clone());
        let compiled = verified.compile(&Compiler, &target, &options, &schedule).unwrap();
        let call = PeerAdapter(plan).custom_call(&verified, &compiled).unwrap();
        assert_eq!(
            call.attributes().last(),
            Some(&("parameter_memory_modes".into(), CustomCallAttribute::String("1,3,1,3,3".into()))),
        );

        // XLA cannot map an input of another process.
        let kernel = copy_from_peer::definition(&array).unwrap();
        assert!(bind(&kernel, [0, 0]).is_ok());
        let message = "a device can only access the outputs of devices in other processes, not their inputs";
        assert!(matches!(
            bind(&kernel, [0, 1]),
            Err(KernelCallError::Compiler(error)) if error.to_string().contains(message),
        ));
    }

    #[test]
    fn test_mosaic_gpu_custom_call_adapter_symmetric_scatter_counters() {
        let input =
            KernelParameter::whole_array(ArrayType::new_static(DataType::U32, [16]), KernelParameterAccess::ReadOnly)
                .unwrap();
        let output =
            KernelParameter::whole_array(ArrayType::new_static(DataType::U32, [4]), KernelParameterAccess::WriteOnly)
                .unwrap();
        let operation = KernelCallOperation::new(Grid::empty(), vec![input, output]).unwrap();
        let launch = Launch::new(128).unwrap();
        let (definition, choice) =
            ExplicitKernel::trace(operation, launch, |kernel, references, _| kernel.exchange(&[], &[&references[1]]))
                .unwrap();
        let kernel = PeerKernel::new_with_ranks(definition, vec![], 4).unwrap();
        let logical = LogicalMesh::new(vec![MeshAxis::new("device", 4, MeshAxisType::Manual).unwrap()]).unwrap();
        let mesh = DeviceMesh::new(logical, (0..4).map(|id| Device::new(id, 0)).collect()).unwrap();
        let steps = [0, 4, 8, 12].map(|start| {
            [
                PeerStep::LoadReduce {
                    source: PeerWindow::new(0, start),
                    destination: PeerWindow::new(1, 0),
                    elements: 4,
                    reduction: PeerReduction::Sum,
                },
                PeerStep::Run,
                PeerStep::Run,
            ]
        });
        let protocol = kernel.verify_protocol(&mesh, steps.each_ref().map(|s| s.as_slice())).unwrap();
        let options = Options::default().with_launch(launch).with_loop_schedule(choice);
        let target = Target::new(10, 0).unwrap().with_ptx_version(9, 2);
        let schedule = KernelSchedule::default();
        let ordinary =
            MosaicGpuCustomCallAdapter::bind_peers(&protocol, target.clone(), options.clone(), schedule).unwrap();
        let symmetric =
            MosaicGpuCustomCallAdapter::bind_multimem_peers(&protocol, target.clone(), options.clone(), schedule)
                .unwrap();
        assert_ne!(ordinary.binding().configuration(), symmetric.binding().configuration());
        let configuration = String::from_utf8_lossy(symmetric.binding().configuration());
        assert!(configuration.contains("symmetric inputs [0] and outputs []"));
        let plan = PeerPlan::new(&protocol).unwrap().with_multimem(&target).unwrap();
        assert!(plan.symmetric_counters());
        assert!(plan.symmetric_outputs().is_empty());

        // The input that all ranks read joins the counters in collective memory, so that no peer address remains.
        let symmetric_inputs = plan.clone().with_symmetric_inputs(kernel.definition().operation());
        assert_eq!(symmetric_inputs.symmetric_inputs(), [0]);
        let verified = kernel.definition().verify().unwrap();
        for (plan, modes) in [(plan, "2,3,1,3"), (symmetric_inputs, "3,3,1,3")] {
            let options = options.clone().with_peers(plan.clone());
            let compiled = verified.compile(&Compiler, &target, &options, &schedule).unwrap();
            let call = PeerAdapter(plan).custom_call(&verified, &compiled).unwrap();
            assert_eq!(
                call.attributes().last(),
                Some(&("parameter_memory_modes".into(), CustomCallAttribute::String(modes.into()))),
            );
        }
    }

    #[test]
    fn test_mosaic_gpu_custom_call_adapter_bind_peers_exchange_points() {
        // Each rank receives the sum of the inputs. Its own input is both the local shard and the published value.
        let array = ArrayType::new_static(DataType::U32, [4]);
        let input = KernelParameter::whole_array(array.clone(), KernelParameterAccess::ReadOnly).unwrap();
        let output = input.clone().with_access(KernelParameterAccess::WriteOnly);
        let operation = KernelCallOperation::new(Grid::empty(), vec![input, output.clone(), output]).unwrap();
        let target = Target::new(10, 0).unwrap();
        let launch = Launch::new(32).unwrap();
        let (definition, choice) = ExplicitKernel::trace(operation, launch, |kernel, references, _| {
            references[1].write(&references[0].read()?)?;
            kernel.exchange(&[&references[1]], &[&references[2]])
        })
        .unwrap();
        let kernel = PeerKernel::new_with_ranks(definition, vec![], 8).unwrap();
        let logical = LogicalMesh::new(vec![MeshAxis::new("device", 8, MeshAxisType::Manual).unwrap()]).unwrap();
        let mesh = DeviceMesh::new(logical.clone(), (0..8).map(|id| Device::new(id, 0)).collect()).unwrap();
        let steps = [
            PeerStep::Run,
            PeerStep::Signal(&[PeerSignal::Multicast { semaphore: 0, count: 1 }]),
            PeerStep::Wait { semaphore: 0, count: 8 },
            PeerStep::LoadReduce {
                source: PeerWindow::new(1, 0),
                destination: PeerWindow::new(2, 0),
                elements: 4,
                reduction: PeerReduction::Sum,
            },
            PeerStep::Run,
        ];
        let protocol = kernel.verify_protocol(&mesh, [&steps; 8]).unwrap();
        let options = Options::default().with_loop_schedule(choice);
        let schedule = KernelSchedule::default();
        let bound =
            MosaicGpuCustomCallAdapter::bind_peers(&protocol, target.clone(), options.clone(), schedule).unwrap();

        // The source of the reduction and both occurrences of the counters use symmetric addresses.
        // The input and the destination stay local, so the runtime needs no peer lookup.
        let symmetric =
            MosaicGpuCustomCallAdapter::bind_multimem_peers(&protocol, target.clone(), options.clone(), schedule)
                .unwrap();
        assert_ne!(bound.binding().configuration(), symmetric.binding().configuration());
        let plan = PeerPlan::new(&protocol).unwrap().with_multimem(&target).unwrap();
        let verified = kernel.definition().verify().unwrap();
        let compiled = verified.compile(&Compiler, &target, &options.with_peers(plan.clone()), &schedule).unwrap();
        let call = PeerAdapter(plan).custom_call(&verified, &compiled).unwrap();
        assert_eq!(
            call.attributes().last(),
            Some(&("parameter_memory_modes".into(), CustomCallAttribute::String("1,3,3,1,3".into()))),
        );

        // The native call stages one local input. Collectives have no way to run in the middle of the body.
        let trace = |stage: &dyn Fn(&TestContext, &[Tracer]) -> Result<Vec<Tracer>, ProgramError>| {
            let varying = Sharding::replicated(logical.clone(), 1).with_varying_manual_axes(["device"]).unwrap();
            let axis = NamedAxis::Mesh { mesh: logical.clone(), axis: 0, size: 8, checks_manual_variation: true };
            TestContext::trace_with_context_and_named_axes(
                |context, inputs: Vec<Tracer>| stage(context, &inputs),
                vec![ArrayIrType::Array(array.clone().with_sharding(varying).unwrap())],
                vec![("device".to_owned(), axis)],
            )
            .map(|(outputs, _)| outputs.len())
        };
        let error = ProgramError::Type(TypeError::invalid(
            "XLA collectives cannot run at an exchange point, which requires a native peer binding",
        ));
        assert_eq!(trace(&|context, inputs| bound.stage(context, inputs)), Ok(2));
        assert_eq!(trace(&|context, inputs| context.stage_peer_kernel(&kernel, "device", inputs)), Err(error.clone()),);
        assert_eq!(trace(&|context, inputs| context.stage_peer_protocol(&protocol, inputs)), Err(error));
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

        let target = Target::new(10, 3).unwrap().with_ptx_version(8, 8);
        target.admit_execution(&execution_facts("cuda 12090", PJRT_VERSION, true, &["10.3"])).unwrap();
        target.admit_execution(&execution_facts("cuda 13040", PJRT_VERSION, true, &["10.3"])).unwrap();

        // A kernel for one of the two targets never runs on a device of the other one.
        for (minor, device) in [(0, "10.3"), (3, "10.0")] {
            let target = Target::new(10, minor).unwrap();
            assert!(matches!(
                target.admit_execution(&execution_facts("cuda 13040", PJRT_VERSION, true, &[device])),
                Err(KernelCallError::Invalid { message })
                    if message == format!("Mosaic GPU requires exact device compute capability `10.{minor}`"),
            ));
        }
        for (major, minor, version) in [(10, 7, "9.4"), (11, 0, "9.0")] {
            let target = Target::new(major, minor).unwrap();
            let device = format!("{major}.{minor}");
            target.admit_execution(&execution_facts("cuda 13040", PJRT_VERSION, true, &[&device])).unwrap();
            let execution = execution_facts("cuda 12090", PJRT_VERSION, true, &[&device]);
            assert!(matches!(
                target.admit_execution(&execution),
                Err(KernelCallError::Invalid { message })
                    if message == format!(
                        "compute capability `{device}` requires PTX {version} and the pinned CUDA 13.4 runtime",
                    ),
            ));
        }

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
    fn test_target_try_from() {
        let cuda = execution_facts("cuda 13040", PJRT_VERSION, true, &["10.0"]);
        let device = |kib: i64, cores: i64| {
            let mut attributes = cuda.devices()[0].attributes().clone();
            attributes.insert("shared_memory_per_block_optin".into(), PjrtValue::I64(kib * 1024));
            attributes.insert("core_count".into(), PjrtValue::I64(cores));
            KernelDeviceFacts::new("fixture GPU", attributes)
        };
        let facts =
            |devices| KernelExecutionFacts::new("CUDA", "cuda 13040", PJRT_VERSION, true, BTreeMap::new(), devices);
        let both = facts(vec![device(227, 144), device(225, 148)]);
        let target = Target::try_from(&both).unwrap();
        assert_eq!(target.compute_capability(), (10, 0));
        assert_eq!(target.ptx_version(), None);
        assert_eq!(target.multiprocessor_count(), NonZeroUsize::new(144));
        assert_eq!(target.maximum_shared_memory_bytes(), 225 * 1024);

        let partial = facts(vec![device(227, 148), cuda.devices()[0].clone()]);
        let target = Target::try_from(&partial).unwrap();
        assert_eq!(target.maximum_shared_memory_bytes(), 48 * 1024);
        assert_eq!(target.multiprocessor_count(), None);
        for capabilities in [&[][..], &[""], &["10.0", "9.0"]] {
            assert!(Target::try_from(&execution_facts("cuda 13040", PJRT_VERSION, true, capabilities)).is_err());
        }
    }

    #[test]
    fn test_compiler_native_regions() {
        let client = Platform::Cpu.client(None).unwrap();
        let session = Session::builder().client(client).build().unwrap();
        let [left, right] = [[256, 128], [128, 256]].map(|shape| ArrayType::new_static(DataType::BF16, shape));
        let narrow = tiled_product::definition::<4>(&left, &right).unwrap();
        let wide = tiled_product::definition::<32>(&left, &right).unwrap();
        let kernels = [("k4", &narrow), ("k32", &wide)];
        let target = |minor| Target::new(10, minor).unwrap().with_maximum_shared_memory_bytes(227 * 1024).unwrap();
        let options = Options::default();
        let schedule = KernelSchedule::new();
        let mut catalog = KernelCatalog::new(0);

        // The CPU admits none of the kernels, so the reference wins. Each rejection names the missing CUDA device. The
        // compiler report still has the decision for each tile variant.
        let line = line!() + 3;
        let mut select = |target: &Target, options: &Options, schedule: &KernelSchedule| {
            let regions =
                |compilation: &_| Compiler.native_regions(&kernels, target, options, schedule, compilation).unwrap();
            select_product(&session, regions, &mut catalog).unwrap()
        };
        let automatic = select(&target(0), &options, &schedule);
        assert_eq!(automatic.winner(), "XLA");
        let [_, native @ ..] = automatic.candidates() else { panic!("expected a reference") };
        assert_eq!(
            native.iter().map(KernelCandidateReport::name).collect::<Vec<_>>(),
            ["k4 (Tmem)", "k4 (Warp)", "k4 (Wgmma)", "k32 (Tmem)", "k32 (Warp)", "k32 (Wgmma)"],
        );
        let wgmma = "`wgmma` requires compute capability `9.0`";
        let decisions = [
            Err("`tcgen05` requires `M` in [64, 128, 256], positive `K` divisible by 16 below 16384"),
            Err("`mma.sync` requires whole warps"),
            Err(wgmma),
            Ok("tcgen05"),
            Ok("mma.sync"),
            Err(wgmma),
        ];
        for (candidate, decision) in native.iter().zip(decisions) {
            assert!(candidate.rejection().unwrap().contains("Mosaic GPU requires CUDA devices"));
            assert!(candidate.samples().is_empty());
            assert!(candidate.location().starts_with(&format!("{}:{line}:", Location::caller().file())));
            match decision {
                Ok(name) => assert_eq!(matrix_setting(candidate), &KernelSetting::Applied(name.to_owned())),
                Err(expected) => assert!(matches!(
                    matrix_setting(candidate),
                    KernelSetting::Rejected { reason, .. } if reason.contains(expected),
                )),
            }
        }

        // With the facts of a B200, the same settings admit the wide tiles and reject the narrow ones for that reason.
        let facts = execution_facts("cuda 13040", PJRT_VERSION, true, &["10.0"]);
        let binding = KernelCompilerBinding::new(
            Compiler,
            Target::new(10, 0).unwrap(),
            options.clone().with_mma(Mma::Warp),
            schedule,
            MosaicGpuCustomCallAdapter,
            DEFAULT_KERNEL_VERIFICATION_MAXIMUM_PROGRAMS,
        )
        .unwrap();
        binding.admit(&wide, &facts).unwrap();
        assert!(binding.admit(&narrow, &facts).unwrap_err().to_string().contains(decisions[1].unwrap_err()));

        // An explicit family leaves one region per kernel. The launch and the stage count reach the compiler, which
        // would otherwise choose 128 threads.
        let launch = Launch::new(192).unwrap();
        let pinned = options.clone().with_mma(Mma::Tmem).with_launch(launch);
        let threads =
            |candidate: &KernelCandidateReport| candidate.compiler_reports()[0].settings()["threads_per_block"].clone();
        assert_eq!(threads(&native[3]), KernelSetting::Applied("128".to_owned()));
        let stages = schedule.with_pipeline_stages(NonZeroUsize::new(2).unwrap());
        let explicit = select(&target(0), &pinned, &stages);
        let [_, narrow, wide] = explicit.candidates() else { panic!("expected two kernels") };
        assert_eq!([narrow.name(), wide.name()], ["k4 (Tmem)", "k32 (Tmem)"]);
        assert!(matches!(matrix_setting(narrow), KernelSetting::Rejected { .. }));
        let report = &wide.compiler_reports()[0];
        assert_eq!(report.requested_schedule(), stages);
        assert_eq!(report.settings()["pipeline_stages"], KernelSetting::Applied("2".to_owned()));
        assert_eq!(threads(wide), KernelSetting::Applied("192".to_owned()));
        let limited = select(&target(0), &pinned, &stages.with_maximum_scratch_bytes(0));
        assert!(matches!(matrix_setting(&limited.candidates()[2]), KernelSetting::Rejected { .. }));

        // The identity is the cache key of the measurements. It depends on the target, the options and the schedule.
        assert_eq!(select(&target(0), &options, &schedule).identity(), automatic.identity());
        let foreign = select(&target(3), &options, &schedule);
        let identities = [&automatic, &explicit, &limited, &foreign].map(KernelSelectionReport::identity);
        for (index, identity) in identities.iter().enumerate() {
            assert!(!identities[..index].contains(identity));
        }
    }

    #[test]
    fn test_compiler_native_regions_without_products() {
        /// Has the signature of [`tiled_product`] but computes no product.
        #[kernel(crate = "ryft_kernels")]
        fn zero_fill(
            #[input(data_type = BF16, rank = 2)] left: &Array,
            #[input(data_type = BF16, rank = 2)] right: &Array,
            #[output(data_type = F32, shape = [256, 256], tile = [128, 64], boundary = in_bounds)] output: &mut Array,
        ) {
            output.store(zeros::<f32>([128, 64]));
        }

        let session = Session::builder().client(Platform::Cpu.client(None).unwrap()).build().unwrap();
        let [left, right] = [[256, 128], [128, 256]].map(|shape| ArrayType::new_static(DataType::BF16, shape));
        let definition = zero_fill::definition(&left, &right).unwrap();
        let options = Options::default().with_mma(Mma::Tmem).with_launch(Launch::new(64).unwrap());
        let schedule = KernelSchedule::new().with_maximum_scratch_bytes(40 * 1024);
        let target = Target::new(10, 0).unwrap();
        let regions = |compilation: &_| {
            Compiler
                .native_regions(&[("zero", &definition)], &target, &options, &schedule, compilation)
                .unwrap()
        };
        let report = select_product(&session, regions, &mut KernelCatalog::new(0)).unwrap();

        // The only region has the given name and settings.
        let [_, candidate] = report.candidates() else { panic!("expected one kernel") };
        assert_eq!(candidate.name(), "zero");
        let report = &candidate.compiler_reports()[0];
        assert_eq!(report.requested_schedule(), schedule);
        assert_eq!(report.settings()["threads_per_block"], KernelSetting::Applied("64".to_owned()));
    }

    #[test]
    #[ignore = "requires a CUDA GPU and PJRT_PLUGIN_CUDA_13_LIB"]
    fn test_compiler_native_regions_gpu() {
        let directory = std::env::temp_dir().join(format!("ryft-mosaic-native-regions-{}", std::process::id()));
        let first = gpu_session();
        let session = || {
            let cache = DiskCache::open(&directory).unwrap();
            Session::builder().client(first.client()).disk_cache(cache).build().unwrap()
        };
        let [left, right] = [[256, 128], [128, 256]].map(|shape| ArrayType::new_static(DataType::BF16, shape));
        let definitions = [
            ("k4", tiled_product::definition::<4>(&left, &right).unwrap()),
            ("k16", tiled_product::definition::<16>(&left, &right).unwrap()),
            ("k32", tiled_product::definition::<32>(&left, &right).unwrap()),
            ("k64", tiled_product::definition::<64>(&left, &right).unwrap()),
        ];
        let kernels = definitions.each_ref().map(|(name, definition)| (*name, definition));
        let mut catalog = KernelCatalog::new(0);
        let mut select = |options: &Options, schedule: &KernelSchedule| {
            let session = session();
            let regions = |compilation: &CompilationOptions| {
                let facts = KernelExecutionFacts::from_target(session.target().unwrap(), compilation.mesh()).unwrap();
                let target = Target::try_from(&facts).unwrap();
                Compiler.native_regions(&kernels, &target, options, schedule, compilation).unwrap()
            };
            select_product(&session, regions, &mut catalog).unwrap()
        };
        let best = |report: &KernelSelectionReport| {
            let native = report.candidates()[1..].iter().filter(|candidate| candidate.rejection().is_none());
            native.map(|candidate| (candidate.median().unwrap(), candidate.name().to_owned())).min()
        };

        // The narrow tiles break the contraction rules of every family. Each other kernel has a native candidate.
        let families = [Mma::Tmem, Mma::Warp, Mma::Wgmma];
        let automatic = select(&Options::default(), &KernelSchedule::new());
        assert!(!automatic.cache_hit());
        for candidate in automatic.candidates() {
            println!("{} median {:?} rejection {:?}", candidate.name(), candidate.median(), candidate.rejection());
            assert_eq!(candidate.samples().is_empty(), candidate.rejection().is_some());
            assert!(!candidate.name().starts_with("k4 ") || candidate.rejection().is_some());
            if candidate.name() == "k4 (Warp)" {
                assert!(candidate.rejection().unwrap().contains("`mma.sync` requires whole warps"));
            }
        }
        for (name, _) in &kernels[1..] {
            let native = automatic.candidates().iter().filter(|candidate| candidate.rejection().is_none());
            assert!(native.map(KernelCandidateReport::name).any(|native| native.starts_with(&format!("{name} "))));
        }
        let (automatic_time, name) = best(&automatic).unwrap();

        // A new session over the same directory reuses the measurements.
        let restored = select(&Options::default(), &KernelSchedule::new());
        assert!(restored.cache_hit());
        assert_eq!(restored.winner(), automatic.winner());

        let family = families.into_iter().find(|family| name.ends_with(&format!("({family:?})"))).unwrap();
        let mut manual = Vec::new();
        for stages in [1, 2] {
            let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(stages).unwrap());
            let report = select(&Options::default().with_mma(family), &schedule);
            assert!(!report.cache_hit());
            manual.extend(best(&report).map(|(time, name)| (time, format!("{name} with {stages} stages"))));
        }
        println!("automatic {name} {automatic_time:?}, manual {:?}", manual.iter().min());
        std::fs::remove_dir_all(&directory).unwrap();
    }

    #[test]
    fn test_kernel_extension_from_gpu_operation() {
        let product = TmemOperation::Mma { accumulate: Accumulation::Runtime, left_in_tmem: false };
        for (operation, condition) in
            [(GpuOperation::Wgmma { accumulate: false }, None), (GpuOperation::Tmem(product.into()), Some(3))]
        {
            let extension = XlaKernelExtension::from(operation);
            assert_eq!(extension, XlaKernelExtension::new(operation));
            assert_eq!(extension.read_condition_input(), condition);
            assert_eq!(GpuOperation::try_from(extension), Ok(operation));
        }
    }

    #[test]
    fn test_kernel_extension_from_gpu_operation_staging() {
        // The products exercise an in-place accumulator, a separate output and a sequence with asynchronous effects.
        for definition in [warp_mma_definition([DataType::BF16; 2]), dense_definition(), tmem_definition()] {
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
        let extension = XlaKernelExtension::new(GpuOperation::Tmem(TmemOperation::CopyScales.into()));
        assert_eq!(GpuOperation::try_from(extension), Ok(GpuOperation::Tmem(TmemOperation::CopyScales.into())));

        // The same instruction from another extension family has a different carrier.
        assert!(matches!(
            GpuOperation::try_from(XlaKernelExtension::new(TmemOperation::CopyScales)),
            Err(ProgramError::UnsupportedOperation { message })
                if message == "kernel extension operation `mosaic_gpu.tmem.copy_scales` does not belong to the family \
                    of the selected compiler",
        ));
    }
}
