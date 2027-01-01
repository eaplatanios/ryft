//! Compile kernels once, reload them in a fresh session and time synchronized calls on CUDA.

use std::borrow::Cow;
use std::env;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use sha2::{Digest, Sha256};

use ryft::cuda::kernels::cutile;
use ryft::cuda::xla::{CuTileCustomCallAdapter, runtime_provider};
use ryft::kernels::{KernelCompiler, KernelDefinition, KernelSchedule};
use ryft::mosaic::kernels::gpu;
use ryft::mosaic::xla::MosaicGpuCustomCallAdapter;
use ryft::pjrt::{Client, ExecutableMemoryStatistics, Value as PjrtValue, protos};
use ryft::triton::kernels as triton;
use ryft::triton::xla::TritonCustomCallAdapter;
use ryft::xla::{
    Array as XlaArray, CompilationOptions, Error, FromPjrt, KernelCompilerBinding, KernelCustomCallAdapter,
    KernelTarget, RuntimeExtensions, Session, SessionBuilder, Value,
};
use ryft::{
    Array, ArrayIrType, ArrayType, CompilationCacheDomain, CompilationTracer, Device, DeviceMesh, ExecutableFunction,
    Execution, LogicalMesh, MeshAxis, MeshAxisType, ProgramError, StagedFunction, Typed,
};

#[cfg(feature = "benchmark-cuda")]
use ryft::pjrt::{ClientOptions, GpuClientOptions, GpuMemoryAllocator, load_cuda_13_plugin};

use super::qualification::Sample;

/// Keeps XLA from capturing any command. The Ryft CUDA launcher does not support capture by XLA.
const NO_COMMAND_BUFFERS: &str = "--xla_gpu_enable_command_buffer=";

/// A CUDA 13 adapter selected by its benchmark switch.
#[derive(Copy, Clone, Debug)]
pub(super) enum Backend {
    Triton,
    CuTile,
    Mosaic,
}

/// Immutable target facts shared by admission, compilation and deployment.
pub(super) struct DeviceRunner {
    backend: Backend,
    capability: (u32, u32),
    client: &'static Client<'static>,
    pub(super) mesh: DeviceMesh,
}

impl DeviceRunner {
    /// Adapter used for every executable in this run.
    pub(super) fn backend(&self) -> Backend {
        self.backend
    }

    /// Use the same device for compiler resource reports and executable compilation.
    pub(super) fn mosaic_target(&self) -> gpu::Target {
        let (major, minor) = self.capability;
        gpu::Target::new(major, minor).unwrap()
    }

    /// Allow large tiles up to the shared memory capacity common to all devices in the mesh.
    #[cfg(feature = "benchmark-tensor-memory")]
    pub(super) fn mosaic_target_with_opt_in_memory(&self) -> gpu::Target {
        let target = self.mosaic_target();
        let devices = self.client.addressable_devices().unwrap();
        let bytes = devices
            .iter()
            .map(|device| match device.attributes().unwrap().get("shared_memory_per_block_optin") {
                Some(PjrtValue::I64(bytes)) if *bytes > 0 => usize::try_from(*bytes).unwrap(),
                _ => target.maximum_shared_memory_bytes(),
            })
            .min()
            .unwrap();
        target.with_maximum_shared_memory_bytes(bytes).unwrap()
    }

    /// Use the same target when bypassing XLA for standalone cuTile calls.
    pub(super) fn cutile_target(&self) -> cutile::Target {
        let (major, minor) = self.capability;
        cutile::Target::new(major, minor).unwrap()
    }

    /// Admit every kernel in a program with the same target, options and schedule.
    pub(super) fn binding_for(
        &self,
        definitions: &[&KernelDefinition],
        schedule: KernelSchedule,
    ) -> Result<KernelCompilerBinding, String> {
        let (major, minor) = self.capability;
        match self.backend {
            Backend::Triton => binding(
                definitions,
                triton::Compiler::new(),
                triton::Target::Cuda { major, minor },
                triton::Options::default(),
                schedule,
                TritonCustomCallAdapter,
            ),
            Backend::CuTile => {
                let assembler = env::var_os("RYFT_CUTILE_TILEIRAS")
                    .or_else(|| env::var_os("CUTILE_TILEIRAS_PATH"))
                    .expect("set `RYFT_CUTILE_TILEIRAS` to the cuTile assembler path");
                binding(
                    definitions,
                    cutile::Compiler::new(PathBuf::from(assembler)),
                    self.cutile_target(),
                    cutile::Options::default(),
                    schedule,
                    CuTileCustomCallAdapter,
                )
            }
            Backend::Mosaic => binding(
                definitions,
                gpu::Compiler,
                self.mosaic_target(),
                gpu::Options::default(),
                schedule,
                MosaicGpuCustomCallAdapter,
            ),
        }
    }

    /// The page programs multiply four query rows at a time with explicit `F32` accumulation.
    pub(super) fn page_binding(&self, definitions: &[&KernelDefinition]) -> Result<KernelCompilerBinding, String> {
        let schedule = KernelSchedule::default();
        match self.backend {
            Backend::Mosaic => binding(
                definitions,
                gpu::Compiler,
                self.mosaic_target(),
                gpu::Options::default().with_mma(gpu::Mma::Warp),
                schedule,
                MosaicGpuCustomCallAdapter,
            ),
            Backend::CuTile | Backend::Triton => self.binding_for(definitions, schedule),
        }
    }

    /// Compile a complete program and restore it in a separate session on the same mesh.
    pub(super) fn compile_inputs(
        &self,
        name: &str,
        input_types: Vec<ArrayIrType>,
        binding: KernelCompilerBinding,
        function: impl FnOnce(Vec<CompilationTracer<Session>>) -> Result<Vec<CompilationTracer<Session>>, ProgramError>,
    ) -> Result<Program, Error> {
        let (_, restored) = self.compile_and_reload(name, input_types, binding, function)?;
        Ok(restored)
    }

    /// Keep both programs when checking that serialization preserves every result bit.
    pub(super) fn compile_and_reload(
        &self,
        name: &str,
        input_types: Vec<ArrayIrType>,
        binding: KernelCompilerBinding,
        function: impl FnOnce(Vec<CompilationTracer<Session>>) -> Result<Vec<CompilationTracer<Session>>, ProgramError>,
    ) -> Result<(Program, Program), Error> {
        let producer = self.session_builder()?.build()?;
        let options = CompilationOptions::new(self.mesh.clone()).with_kernel_compiler_binding(binding);

        let start = Instant::now();
        let staged = StagedFunction::<Session, Vec<ArrayIrType>, Vec<ArrayIrType>>::stage(
            |_, _, inputs| Ok(function(inputs)?),
            vec![],
            input_types,
            options,
        )?;
        let tracing = start.elapsed();

        let start = Instant::now();
        let lowered = staged.lower(&producer)?;
        let lowering = start.elapsed();

        let start = Instant::now();
        let compiled = lowered.compile(&producer)?;
        let compilation = start.elapsed();

        let start = Instant::now();
        let bytes = producer.serialize_program(compiled.program()).unwrap().expect("PJRT executable serialization");
        let session = self.session_builder()?.build()?;
        let restored = session.deserialize_program(lowered.lowered_program(), &bytes).unwrap().expect("PJRT reload");
        let reload = start.elapsed();

        // PJRT can drop the compiler's peak memory estimate during serialization. Both programs use the same plan.
        let statistics =
            compiled.program().executable().executable().and_then(|executable| executable.memory_statistics());
        eprintln!("{name} compiled memory {statistics:?}");
        let memory = statistics.ok();
        let executable = compiled.executable().with_compiled_program(Arc::new(restored));
        eprintln!(
            "{:?} {} staged {tracing:?}, lowered {lowering:?}, compiled {compilation:?}, serialized and reloaded \
             {} bytes in {reload:?}",
            self.backend,
            name,
            bytes.len(),
        );

        let program = |session, executable, reload_duration| Program {
            session,
            mesh: self.mesh.clone(),
            executable,
            memory,
            artifact_bytes: bytes.len() as u64,
            compilation_duration: tracing + lowering + compilation,
            reload_duration,
        };
        Ok((program(producer, compiled.into_executable(), Duration::ZERO), program(session, executable, reload)))
    }

    /// Triton and cuTile execute through the Ryft CUDA launcher. Mosaic uses the native XLA provider.
    pub(super) fn session_builder(&self) -> Result<SessionBuilder, Error> {
        let mut builder = Session::builder().client(self.client);
        if matches!(self.backend, Backend::Triton | Backend::CuTile) {
            // SAFETY: Only verified local images and their matching buffer ABIs run on this client. The fixtures keep
            // inputs live through completion, disable graph capture and reload only their own executables. The shared
            // client and its device context outlive every session.
            let provider = unsafe { runtime_provider() };
            builder = builder.runtime_extensions(RuntimeExtensions::new().with_provider(provider)?);
        }
        Ok(builder)
    }
}

/// An executable with its own submission context.
pub(super) struct Program {
    session: Session,
    mesh: DeviceMesh,
    executable: ExecutableFunction<Session, Vec<ArrayIrType>, Vec<ArrayIrType>>,
    memory: Option<ExecutableMemoryStatistics>,
    artifact_bytes: u64,
    compilation_duration: Duration,
    reload_duration: Duration,
}

impl Program {
    /// Size of the serialized executable including invocation metadata.
    pub(super) fn artifact_bytes(&self) -> u64 {
        self.artifact_bytes
    }

    /// Total time spent tracing, lowering and compiling in the producer session.
    pub(super) fn compilation_duration(&self) -> Duration {
        self.compilation_duration
    }

    /// Time spent serializing, opening a fresh session and loading the executable.
    pub(super) fn reload_duration(&self) -> Duration {
        self.reload_duration
    }

    /// Resolve the last public result through the executable's boundary mapping. A forwarded result can have
    /// no slot at all, and hidden outputs can follow the last public slot.
    pub(super) fn last_output_layout(&self) -> Option<protos::Layout> {
        let compiled = self.executable.compiled_program();
        let invocation = compiled.invocation();
        let last = invocation.output_count().checked_sub(1)?;
        let &slot = invocation.boundary_mapping().output_mapping().get(last)?;
        let executable = compiled.executable().executable().ok()?;
        let layouts = executable.output_layouts().ok()?;
        layouts.get(slot?)?.proto().ok()
    }

    /// Temporary device storage reported for the whole executable.
    pub(super) fn scratch_bytes(&self) -> u64 {
        self.memory.unwrap().device_temporary_size_in_bytes as u64
    }

    /// Peak live device memory reported by the compiler, excluding unused capacity in the allocator's pool.
    #[cfg(feature = "benchmark-tensor-memory")]
    pub(super) fn peak_bytes(&self) -> usize {
        self.memory.unwrap().device_peak_memory_in_bytes
    }

    /// Check the optimized program because XLA can expand a scaled dot instead of dispatching to cuDNN.
    #[cfg(feature = "benchmark-tensor-memory")]
    pub(super) fn uses_cudnn_block_scaled_dot(&self) -> bool {
        let name = b"__cudnn$blockScaledDot";
        let optimized = self.executable.compiled_program().optimized().unwrap();
        optimized.bytes().windows(name.len()).any(|window| window == name)
    }

    /// Uploads just the host inputs when a previous invocation already produced the device state. This is also the
    /// serial control for the matrix comparison.
    pub(super) fn upload_inputs(&self, arrays: &[Array]) -> Vec<XlaArray> {
        let placed = self.session.with_device_mesh(self.mesh.clone());
        upload_inputs(&placed, arrays)
    }

    /// Submits a single dense packet to this fixture's one device. PJRT keeps its own strong reference to the bytes
    /// until its host transfer callback runs. The returned device array can still be pending.
    pub(super) fn upload_packet(&self, packet: Arc<[u8]>, r#type: &ArrayType) -> XlaArray {
        self.upload_shards(r#type, [packet]).unwrap()
    }

    /// Submit one dense packet per device in logical rank order without waiting for the transfers.
    pub(super) fn upload_shards<const N: usize>(
        &self,
        r#type: &ArrayType,
        packets: [Arc<[u8]>; N],
    ) -> Result<XlaArray, Error> {
        assert!(N <= self.mesh.devices().len());
        let shards = self.mesh.devices().iter().map(Device::id).zip(packets);
        XlaArray::from_host_shards(&self.session, r#type.clone(), self.mesh.clone(), None, shards)
    }

    /// Keep the inputs alive through asynchronous completion.
    pub(super) fn submit(&self, inputs: impl IntoIterator<Item = XlaArray>) -> Execution<Vec<Value>, Error> {
        self.executable.execute_async(&self.session, inputs.into_iter().map(Value::Array).collect())
    }

    /// Times dispatch through completion on resident buffers, excluding upload and result readback.
    pub(super) fn invoke(&self, inputs: &[XlaArray]) -> (Vec<XlaArray>, Duration) {
        let submitted = Instant::now();
        let outputs = Self::complete(self.submit(inputs.iter().cloned()));
        (outputs, submitted.elapsed())
    }

    /// Submit independent calls on the same resident inputs before waiting. The elapsed time includes the final
    /// drain and the caller can verify every output after timing.
    #[cfg(feature = "benchmark-tensor-memory")]
    pub(super) fn invoke_batch(&self, inputs: &[XlaArray], count: usize) -> (Vec<Vec<XlaArray>>, Duration) {
        let submitted = Instant::now();
        let pending = (0..count).map(|_| self.submit(inputs.iter().cloned())).collect::<Vec<_>>();
        let outputs = pending.into_iter().map(Self::complete).collect();
        (outputs, submitted.elapsed())
    }

    /// One execution fence covers all outputs of the invocation, including failures on any participating device.
    fn complete(call: Execution<Vec<Value>, Error>) -> Vec<XlaArray> {
        call.r#await()
            .unwrap()
            .into_iter()
            .map(|output| {
                let Value::Array(array) = output else { panic!("expected an array output") };
                array
            })
            .collect()
    }
}

/// Upload the entire snapshot and finish every transfer before timing.
pub(super) fn upload_inputs(session: &Session, arrays: &[Array]) -> Vec<XlaArray> {
    arrays
        .iter()
        .map(|array| {
            // Dense inputs, including packed byte vectors, are already in upload order.
            let r#type = array.r#type().into_owned();
            let bytes = if r#type.layout().is_none() {
                Cow::Borrowed(array.storage_bytes())
            } else {
                Cow::Owned(array.logical_bytes())
            };

            let input = XlaArray::from_host_buffer(session, r#type, None, None, bytes).unwrap();
            input.block_until_ready().unwrap();
            input
        })
        .collect()
}

/// Run only the selected adapters, with command buffers disabled throughout the process.
pub(super) fn run(backend: Backend, test: impl FnOnce(&DeviceRunner)) {
    if let Some(runner) = runner(backend, MeshAxis::new("device", 1, MeshAxisType::Auto).unwrap()) {
        test(&runner);
    }
}

/// Run the selected adapter with the command buffer policy in `flags`. The caller must check that the adapter supports
/// that policy.
pub(super) fn run_with_flags(backend: Backend, flags: &str, test: impl FnOnce(&DeviceRunner)) {
    let axis = MeshAxis::new("device", 1, MeshAxisType::Auto).unwrap();
    if let Some(runner) = create_runner(backend, axis, flags) {
        test(&runner);
    }
}

/// Only the standalone grouped projection measures submission with XLA's default command buffer policy.
#[cfg(feature = "benchmark-tensor-memory")]
pub(super) fn run_grouped(test: impl FnOnce(&DeviceRunner, &str)) {
    let defaults = env::var("XLA_FLAGS").as_deref() == Ok("") && env::var_os("RYFT_BENCHMARK_HLO").is_none();
    let axis = MeshAxis::new("device", 1, MeshAxisType::Auto).unwrap();
    let runner = create_runner(Backend::Mosaic, axis, if defaults { "" } else { NO_COMMAND_BUFFERS })
        .expect("enable `RYFT_PJRT_RUN_MOSAIC_GPU_KERNELS=1` for the grouped projection");
    test(&runner, if defaults { "default" } else { "disabled" });
}

/// Check the visible device group before staging a program for its common target.
pub(super) fn runner(backend: Backend, axis: MeshAxis) -> Option<DeviceRunner> {
    create_runner(backend, axis, NO_COMMAND_BUFFERS)
}

/// Require `XLA_FLAGS` to equal `flags`, followed by the dump directory if one is requested.
fn create_runner(backend: Backend, axis: MeshAxis, flags: &str) -> Option<DeviceRunner> {
    let switch = match backend {
        Backend::Triton => "RYFT_PJRT_RUN_TRITON_KERNELS",
        Backend::CuTile => "RYFT_PJRT_RUN_CUTILE_KERNELS",
        Backend::Mosaic => "RYFT_PJRT_RUN_MOSAIC_GPU_KERNELS",
    };

    if env::var(switch).as_deref() != Ok("1") {
        return None;
    }

    // Profiling runs can also request an optimized HLO dump. Keep all other settings identical to timed runs.
    let mut flags = String::from(flags);
    if let Ok(directory) = env::var("RYFT_BENCHMARK_HLO") {
        assert!(!directory.is_empty() && !directory.contains(char::is_whitespace));
        flags.push_str(" --xla_dump_to=");
        flags.push_str(&directory);
    }

    assert_eq!(env::var("XLA_FLAGS").unwrap(), flags);

    let client = cuda_client();
    let devices = client.addressable_devices().unwrap();
    assert_eq!(devices.len(), axis.size(), "unexpected number of visible CUDA devices");
    let capability = devices[0].attribute("compute_capability").unwrap();
    for device in &devices[1..] {
        assert_eq!(device.attribute("compute_capability").unwrap(), capability, "expected a homogeneous device group");
    }

    let PjrtValue::String(capability) = capability else {
        panic!("the CUDA device must report its compute capability")
    };
    let (major, minor) = capability.split_once('.').unwrap();
    let capability = (major.parse().unwrap(), minor.parse().unwrap());
    let mesh = DeviceMesh::new(
        LogicalMesh::new(vec![axis]).unwrap(),
        devices.iter().map(|device| Device::from_pjrt(device).unwrap()).collect(),
    )
    .unwrap();
    eprintln!("adapter {backend:?}, CUDA 13, compute capability {major}.{minor}");

    Some(DeviceRunner { backend, capability, client, mesh })
}

/// Use a process-wide client with the asynchronous GPU allocator across producer and reload sessions.
#[cfg(feature = "benchmark-cuda")]
fn cuda_client() -> &'static Client<'static> {
    Session::builder()
        .plugin(load_cuda_13_plugin().expect("failed to load the PJRT CUDA 13 plugin"))
        .client_options(ClientOptions::GPU(GpuClientOptions {
            allocator: GpuMemoryAllocator::CudaAsync { memory_fraction_to_preallocate: None },
            ..Default::default()
        }))
        .build()
        .expect("failed to create a PJRT CUDA 13 client")
        .client()
}

/// Portable builds type-check every adapter without linking the CUDA 13 plugin.
#[cfg(not(feature = "benchmark-cuda"))]
fn cuda_client() -> &'static Client<'static> {
    panic!("CUDA measurements require the `benchmark-cuda` feature")
}

/// Check all call sites before constructing a compiler binding.
fn binding<C, A>(
    definitions: &[&KernelDefinition],
    compiler: C,
    target: C::Target,
    options: C::Options,
    schedule: KernelSchedule,
    adapter: A,
) -> Result<KernelCompilerBinding, String>
where
    C: 'static + Send + Sync + KernelCompiler<Error: 'static + Send + Sync>,
    C::Target: 'static + Send + Sync + KernelTarget,
    C::Options: 'static + Send + Sync,
    A: 'static + Send + Sync + KernelCustomCallAdapter<C::Output>,
{
    for definition in definitions {
        let verified = definition.verify().unwrap();
        compiler.admit(&verified, &target, &options, &schedule).map_err(|error| error.to_string())?;
    }
    KernelCompilerBinding::new(compiler, target, options, schedule, adapter, 1024).map_err(|error| error.to_string())
}

/// Identify the ordered inputs and independent reference results outside the measured interval.
pub(super) fn sample_digest<'o>(samples: impl IntoIterator<Item = &'o Sample>) -> String {
    let mut hash = Sha256::new();

    for sample in samples {
        for arrays in [sample.inputs(), sample.expected()] {
            hash.update((arrays.len() as u64).to_le_bytes());
            for array in arrays {
                let signature = array.r#type().to_string();
                let bytes = array.storage_bytes();
                hash.update((signature.len() as u64).to_le_bytes());
                hash.update(signature.as_bytes());
                hash.update((bytes.len() as u64).to_le_bytes());
                hash.update(bytes);
            }
        }
    }
    hex::encode(hash.finalize())
}
