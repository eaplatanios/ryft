//! Compile a staged program once, reload it in a fresh session and check complete, synchronized results.

use std::borrow::Cow;
use std::env;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use pretty_assertions::assert_eq;
use ryft_core::{
    CompilationCacheDomain, CompilationTracer, DiskCache, ExecutableFunction, Execution, ProgramError, StagedFunction,
};
use ryft_cuda::kernels::cutile;
use ryft_kernels::{
    KernelCallContext, KernelCompiler, KernelDefinition, KernelInputBatch, KernelPending, KernelSchedule,
};
use ryft_mosaic::kernels::gpu;
use ryft_pjrt::{BufferType, Event, HostToDeviceTransferManager};
use ryft_triton::kernels as triton;
use ryft_xla::{ArrayTypeExtension, KernelCustomCallAdapter, KernelTarget, PreparedKernel, Session, Value};

use crate::tests::{TestPlatform, test_for_each_platform};

use super::qualification::{Case, Sample};
use super::*;

/// A CUDA 13 adapter selected by its existing test switch.
#[derive(Clone, Copy, Debug)]
pub(super) enum Backend {
    Triton,
    CuTile,
    Mosaic,
}

/// Runs the given comparison only on a CUDA 13 client and requires an actual launch when enabled.
pub(super) fn run(backend: Backend, mut test: impl FnMut(&DeviceRunner)) {
    let switch = match backend {
        Backend::Triton => "RYFT_PJRT_RUN_TRITON_KERNELS",
        Backend::CuTile => "RYFT_PJRT_RUN_CUTILE_KERNELS",
        Backend::Mosaic => "RYFT_PJRT_RUN_MOSAIC_GPU_KERNELS",
    };
    if env::var(switch).as_deref() != Ok("1") {
        return;
    }
    let mut executed = false;
    test_for_each_platform!(|_plugin, client, platform| {
        if matches!(platform, TestPlatform::Cuda13) {
            let device = client.addressable_devices().unwrap().remove(0);
            let crate::Value::String(capability) = device.attribute("compute_capability").unwrap() else {
                panic!("the CUDA device must report its compute capability")
            };
            let (major, minor) = capability.split_once('.').unwrap();
            let capability = (major.parse().unwrap(), minor.parse().unwrap());
            let mesh = DeviceMesh::new(
                LogicalMesh::new(vec![MeshAxis::new("device", 1, MeshAxisType::Auto).unwrap()]).unwrap(),
                vec![Device::from_pjrt(&device).unwrap()],
            )
            .unwrap();
            let runner = DeviceRunner { backend, capability, client, mesh };
            eprintln!("adapter {backend:?}, CUDA 13, compute capability {major}.{minor}");
            test(&runner);
            executed = true;
        }
    });
    assert!(executed, "{switch} enabled without a CUDA 13 device");
}

/// Immutable target facts shared by compilation and deployment.
pub(super) struct DeviceRunner {
    pub(super) backend: Backend,
    capability: (u32, u32),
    client: &'static crate::Client<'static>,
    mesh: DeviceMesh,
}

/// Verifies support for both the partial outputs and their consumer before compiling a candidate.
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

impl DeviceRunner {
    /// Opens a session on this adapter's device. Only explicit Triton and cuTile programs need the Ryft CUDA
    /// launcher. Families keep ordinary and explicit candidates together in the same execution context.
    pub(super) fn session(&self, explicit: bool, cache: Option<DiskCache>) -> Result<Session, ryft_xla::Error> {
        let mut builder = Session::builder().client(self.client);
        if let Some(cache) = cache {
            builder = builder.disk_cache(cache);
        }
        if explicit && matches!(self.backend, Backend::Triton | Backend::CuTile) {
            // SAFETY: These sessions execute verified local images with a matching buffer ABI. The serial replay
            // test allows only ordinary XLA fusions in command buffers around these calls. No capture overlaps
            // launcher execution or module cleanup, and no graph can reference these modules. Other tests run
            // uncaptured. The shared client and its context outlive every session.
            let provider = unsafe { ryft_cuda::xla::runtime_provider() };
            builder = builder.runtime_extensions(ryft_xla::RuntimeExtensions::new().with_provider(provider)?);
        }
        builder.build()
    }

    /// Returns the same one-device mesh used for validation and compilation.
    pub(super) fn mesh(&self) -> &DeviceMesh {
        &self.mesh
    }

    /// Changes one adapter option at a time, without modifying the kernel definition or input layout.
    pub(super) fn binding(
        &self,
        case: &Case,
        schedule: KernelSchedule,
        alternate: bool,
    ) -> Result<KernelCompilerBinding, String> {
        match &case.merge {
            Some(merge) => self.binding_for(&[&case.definition, merge], schedule, alternate),
            None => self.binding_for(&[&case.definition], schedule, alternate),
        }
    }

    /// Checks each kernel participating in a multi-call executable against the same adapter configuration.
    pub(super) fn binding_for(
        &self,
        definitions: &[&KernelDefinition],
        schedule: KernelSchedule,
        alternate: bool,
    ) -> Result<KernelCompilerBinding, String> {
        let (major, minor) = self.capability;
        match self.backend {
            Backend::Triton => {
                let options = triton::Options::default();
                binding(
                    definitions,
                    triton::Compiler::new(),
                    triton::Target::Cuda { major, minor },
                    if alternate { options.with_warp_count(8).unwrap() } else { options },
                    schedule,
                    ryft_triton::xla::TritonCustomCallAdapter,
                )
            }
            Backend::CuTile => {
                let tileiras = PathBuf::from(env::var_os("RYFT_CUTILE_TILEIRAS").unwrap());
                let options = cutile::Options::default();
                binding(
                    definitions,
                    cutile::Compiler::new(tileiras),
                    cutile::Target::new(major, minor).unwrap(),
                    if alternate { options.with_optimization_level(2).unwrap() } else { options },
                    schedule,
                    ryft_cuda::xla::CuTileCustomCallAdapter,
                )
            }
            Backend::Mosaic => {
                let target = gpu::Target::new(major, minor).unwrap();
                binding(
                    definitions,
                    gpu::Compiler,
                    if alternate { target.with_threads_per_block(64).unwrap() } else { target },
                    gpu::Options::default(),
                    schedule,
                    ryft_mosaic::xla::MosaicGpuCustomCallAdapter,
                )
            }
        }
    }

    /// Returns all partial outputs alongside the merged value so a correct final normalization cannot hide a bug.
    pub(super) fn compile(&self, case: &Case, binding: KernelCompilerBinding) -> Result<Program, ryft_xla::Error> {
        self.compile_program(case.name, case, Some(binding), |inputs| {
            let context = inputs[0].context();
            let mut outputs = context.call_kernel(&case.definition, &inputs)?;
            if let Some(merge) = &case.merge {
                outputs.extend(context.call_kernel(merge, &outputs)?);
            }
            Ok(outputs)
        })
    }

    /// Uses the same trace, lowering, compilation and reload path for kernels and ordinary XLA programs.
    pub(super) fn compile_program(
        &self,
        name: &str,
        case: &Case,
        binding: Option<KernelCompilerBinding>,
        function: impl FnOnce(Vec<CompilationTracer<Session>>) -> Result<Vec<CompilationTracer<Session>>, ProgramError>,
    ) -> Result<Program, ryft_xla::Error> {
        self.compile_inputs(name, case.definition.operation().input_types(), binding, None, function)
    }

    /// Compiles a complete region whose input list and donation policy can differ from any of its kernels.
    pub(super) fn compile_inputs(
        &self,
        name: &str,
        input_types: Vec<ArrayIrType>,
        binding: Option<KernelCompilerBinding>,
        donation_flags: Option<Vec<bool>>,
        function: impl FnOnce(Vec<CompilationTracer<Session>>) -> Result<Vec<CompilationTracer<Session>>, ProgramError>,
    ) -> Result<Program, ryft_xla::Error> {
        let explicit = binding.is_some();
        let producer = self.session(explicit, None)?;
        let mut options = CompilationOptions::new(self.mesh.clone());
        if let Some(binding) = binding {
            options = options.with_kernel_compiler_binding(binding);
        }
        if let Some(flags) = donation_flags {
            options = options.with_donation_flags(flags);
        }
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
        let session = self.session(explicit, None)?;
        let restored = session.deserialize_program(lowered.lowered_program(), &bytes).unwrap().expect("PJRT reload");
        let reload = start.elapsed();
        let statistics = restored.executable().executable().and_then(|executable| executable.memory_statistics());
        eprintln!("{name} compiled memory {statistics:?}");
        let executable = compiled.executable().with_compiled_program(Arc::new(restored));
        eprintln!(
            "{:?} {} staged {tracing:?}, lowered {lowering:?}, compiled {compilation:?}, serialized and reloaded \
             {} bytes in {reload:?}",
            self.backend,
            name,
            bytes.len(),
        );
        Ok(Program {
            session,
            mesh: self.mesh.clone(),
            executable,
            artifact_bytes: bytes.len() as u64,
            compilation_duration: tracing + lowering + compilation,
            reload_duration: reload,
        })
    }
}

/// An executable reloaded from the producer's bytes, with its own submission context.
pub(super) struct Program {
    session: Session,

    mesh: DeviceMesh,

    executable: ExecutableFunction<Session, Vec<ArrayIrType>, Vec<ArrayIrType>>,

    artifact_bytes: u64,

    compilation_duration: Duration,

    reload_duration: Duration,
}

/// Reserve the next group of device inputs together. Allocating each input separately on the Spark
/// ordered its upload behind the preceding kernel even when the host had submitted both ahead of time.
pub(super) struct PacketUploads<'a> {
    program: &'a Program,
    batch: &'a KernelInputBatch,
    depth: usize,
    manager: Option<HostToDeviceTransferManager<'static>>,
    pending: Vec<Event<()>>,
}

impl PacketUploads<'_> {
    /// Allocate only on admission. Each PJRT destination accepts one complete packet. PJRT keeps the host
    /// bytes alive through the transfer, and the pending buffer orders its consumer after the upload.
    pub(super) fn upload(&mut self, packet: Arc<[u8]>) -> XlaArray {
        if self.pending.len() == self.depth {
            self.drain();
        }
        let Program { session, mesh, .. } = self.program;
        let r#type = self.batch.packed_type();
        let bytes = r#type.dense_size_in_bytes().unwrap();
        assert_eq!(packet.len(), bytes);
        let manager = self.manager.get_or_insert_with(|| {
            let [device] = mesh.devices() else { panic!("expected a single device") };
            let client = session.client();
            let devices = client.addressable_devices().unwrap();
            let target = devices.iter().find(|d| d.id().unwrap() == device.id()).unwrap();
            let buffers = vec![(BufferType::U8, [bytes as u64]); self.depth];
            client
                .host_to_device_transfer_manager_with_default_layouts(buffers, target.default_memory().unwrap())
                .unwrap()
        });
        let index = self.pending.len();
        self.pending.push(manager.transfer_data(index, Arc::new(packet), 0, true).unwrap());
        let buffer = manager.retrieve_buffer(index).unwrap();
        XlaArray::from_addressable_buffers(session, r#type.clone(), mesh.clone(), None, vec![buffer]).unwrap()
    }

    /// Observe transport errors even for cancelled calls. Drop the manager before reserving the next group.
    pub(super) fn drain(&mut self) {
        for event in self.pending.drain(..) {
            event.r#await().unwrap();
        }
        self.manager = None;
    }
}

/// Synchronized host timings for one invocation. End-to-end includes allocation, transfers and readback.
#[derive(Clone, Copy, Debug)]
pub(super) struct Timings {
    pub(super) upload: Duration,
    pub(super) execution: Duration,
    pub(super) readback: Duration,
    pub(super) total: Duration,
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

    /// Temporary device storage reported for the whole reloaded executable.
    pub(super) fn scratch_bytes(&self) -> u64 {
        let executable = self.executable.compiled_program().executable().executable().unwrap();
        executable.memory_statistics().unwrap().device_temporary_size_in_bytes as u64
    }

    /// Uploads one complete set of buffers and waits for every transfer.
    pub(super) fn upload(&self, sample: &Sample) -> Vec<XlaArray> {
        self.upload_inputs(&sample.inputs)
    }

    /// Uses the reloaded executable's session and placement for both upload orders.
    pub(super) fn upload_session(&self) -> Session {
        self.session.with_device_mesh(self.mesh.clone())
    }

    /// Uploads just the host inputs when a previous invocation already produced the device state.
    /// This is also the serial control for the matrix comparison.
    pub(super) fn upload_inputs(&self, arrays: &[Array]) -> Vec<XlaArray> {
        let placed = self.upload_session();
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
                let input = XlaArray::from_host_buffer(&placed, r#type, None, None, bytes).unwrap();
                input.block_until_ready().unwrap();
                input
            })
            .collect()
    }

    /// Submits a single dense packet to this fixture's one device. PJRT keeps its own strong reference
    /// to the bytes until its host transfer callback runs. The returned device array can still be pending.
    pub(super) fn upload_packet(&self, packet: Arc<[u8]>, r#type: &ArrayType) -> XlaArray {
        let [device] = self.mesh.devices() else { panic!("expected a single device") };
        XlaArray::from_host_shards(&self.session, r#type.clone(), self.mesh.clone(), None, [(device.id(), packet)])
            .unwrap()
    }

    /// Group packet allocations for independent calls to this executable. Charge allocation and drain to the trial.
    pub(super) fn packet_uploads<'a>(&'a self, batch: &'a KernelInputBatch, depth: usize) -> PacketUploads<'a> {
        PacketUploads { program: self, batch, depth, manager: None, pending: Vec::with_capacity(depth) }
    }

    /// Moves input handles into the call so that an unshared state buffer can be donated.
    pub(super) fn submit(&self, inputs: Vec<XlaArray>) -> Execution<Vec<Value>, ryft_xla::Error> {
        self.executable.execute_async(&self.session, inputs.into_iter().map(Value::Array).collect())
    }

    /// Times dispatch through completion on resident buffers, excluding upload and result readback.
    pub(super) fn invoke(&self, inputs: &[XlaArray]) -> (Vec<XlaArray>, Duration) {
        self.invoke_with_polling(inputs, None)
    }

    /// Compare the ordinary call with a submitted execution on the same executable and resident inputs.
    /// A zero budget waits on the whole execution without polling. All routes check every output buffer.
    pub(super) fn invoke_with_polling(
        &self,
        inputs: &[XlaArray],
        budget: Option<Duration>,
    ) -> (Vec<XlaArray>, Duration) {
        let submitted = Instant::now();
        let inputs = inputs.iter().cloned().map(Value::Array).collect();
        let outputs = match budget {
            None => self.executable.execute(&self.session, inputs).unwrap(),
            Some(budget) => self.executable.execute_async(&self.session, inputs).await_with_polling(budget).unwrap(),
        };
        let outputs = outputs
            .into_iter()
            .map(|output| {
                let Value::Array(array) = output else { panic!("expected an array output") };
                array.block_until_ready().unwrap();
                array
            })
            .collect();
        (outputs, submitted.elapsed())
    }

    /// Uploads fresh buffers even for the inout case. Keep input handles alive through execution and check their
    /// original bytes after the last readback, outside every measured interval.
    pub(super) fn execute(&self, case: &Case, sample: &Sample) -> Timings {
        self.execute_with_transfers(case, sample, None, None)
    }

    /// Measures upload order independently of the completion policy, with the same checks for every call.
    pub(super) fn execute_with_transfers(
        &self,
        case: &Case,
        sample: &Sample,
        prepared: Option<&PreparedKernel>,
        budget: Option<Duration>,
    ) -> Timings {
        let start = Instant::now();
        let inputs = match prepared {
            Some(program) => program.upload(&sample.inputs).unwrap(),
            None => self.upload(sample),
        };
        let upload = start.elapsed();
        let (outputs, execution) = self.invoke_with_polling(&inputs, budget);
        let read = Instant::now();
        let bytes = outputs.iter().map(|output| output.copy_to_host_bytes().unwrap()).collect::<Vec<_>>();
        let timings = Timings { upload, execution, readback: read.elapsed(), total: start.elapsed() };
        assert_eq!(bytes.len(), sample.expected.len());
        for (actual, expected) in bytes.iter().zip(&sample.expected) {
            case.compare(actual, expected);
        }
        for (input, original) in inputs.iter().zip(&sample.inputs) {
            assert_eq!(input.copy_to_host_bytes().unwrap(), original.logical_bytes(), "{}", case.name);
        }
        timings
    }
}
