//! Explicit Blackwell implementations of portable kernels.
//!
//! [Gathered](PtxKernel::matrix_pipeline) and [local](PtxKernel::local_matrix_pipeline) products use tensor
//! memory to overlap multiple independently rounded contractions. [Paged attention](PtxKernel::paged_attention)
//! uses warp-level products with a shared-memory queue of indirect loads. Choose an implementation explicitly
//! with [`Options::with_ptx`](super::Options::with_ptx). The default compiler continues to use Tile IR.

use ryft_core::{ArrayType, DataType, Typed};
use ryft_kernels::{KernelSchedule, PeerKernel, VerifiedKernel};
use ryft_macros::kernel;

use crate::kernels::cutile::Error;
use crate::kernels::cutile::blackwell::pipeline::Warps;
use crate::kernels::cutile::ptx::{PtxKernel, PtxTensorMap};
use crate::{CudaArtifactFormat, CudaKernelAbi, CudaKernelArtifact, CudaKernelLaunchDimensions};

pub mod attention;
pub mod instructions;
pub mod pipeline;

pub use attention::paged_attention;

/// Exact portable contract for the explicit binding. Comparing the entire definition covers the initial value,
/// reference transforms, copy order, precision, final store and grid. A dot alone proves none of these properties.
#[kernel(
    crate = "ryft_kernels",
    grid(row = grouped(RANKS * (left.shape()[0] / 128), GROUP), column = right.shape()[1] / 128),
)]
fn product<const RANKS: usize, const GROUP: usize, const STAGES: usize, const RESULTS: usize>(
    #[input(data_type = BF16, rank = 2)] left: &Array,
    #[input(data_type = BF16, rank = 2, block = [right.shape()[0], 128], index = [0, column])] right: &Array,
    #[input(gather = left, ranks = RANKS, block = [128, left.shape()[1]], index = [row, 0])] gathered: &Array,
    #[output(
        data_type = F32, shape = [RANKS * left.shape()[0], right.shape()[1]],
        block = [128, 128], index = [row, column],
    )]
    output: &mut Array,
) {
    let mut total = zeros::<f32>([128, 128]);

    #[pipeline(left.shape()[1] / 128, stages = STAGES, results = RESULTS)]
    for (_, (a, b)) in (gathered.chunks(1, 128), right.chunks(0, 128)) {
        let partial = a.dot::<f32>(b);
        total += partial;
    }

    output.store(total);
}

/// Local products use the same contraction and ordered addition as gathered products. ReLU applies only after
/// the entire sum has been formed.
#[kernel(crate = "ryft_kernels", grid(row = grouped(left.shape()[0] / 128, GROUP), column = right.shape()[1] / 128))]
fn local_product<const GROUP: usize, const STAGES: usize, const RESULTS: usize, const RELU: usize>(
    #[input(data_type = BF16, rank = 2, block = [128, left.shape()[1]], index = [row, 0])] left: &Array,
    #[input(data_type = BF16, rank = 2, block = [right.shape()[0], 128], index = [0, column])] right: &Array,
    #[output(data_type = F32, shape = [left.shape()[0], right.shape()[1]], block = [128, 128], index = [row, column])]
    output: &mut Array,
) {
    let mut total = zeros::<f32>([128, 128]);

    #[pipeline(left.shape()[1] / 128, stages = STAGES, results = RESULTS)]
    for (_, (a, b)) in (left.chunks(1, 128), right.chunks(0, 128)) {
        let partial = a.dot::<f32>(b);
        total += partial;
    }

    #[specialize]
    if RELU == 1 {
        output.store(total.max(0.0));
    } else {
        output.store(total);
    }
}

/// Selects the input ABI and the operation applied when the final sum leaves registers.
enum MatrixKind {
    /// Tensor maps and a shard-relative grid.
    Gathered,

    /// Dense local operands with an optional rectifier.
    Local { relu: bool },
}

/// A block processes a cyclic sequence of output tiles. All roles traverse the same number of contraction steps,
/// including the final partial wave. Only the copy and store warps need the logical coordinates.
struct MatrixPipeline {
    /// Copy and store policy verified against the portable definition.
    kind: MatrixKind,

    /// Number of programs in one independent launch range.
    programs: u32,

    /// Adjacent row tiles sharing a column of weights.
    group: u32,

    /// Column tiles in each output row.
    columns: u32,

    /// Independent products per output tile.
    steps: u32,

    /// Number of pairs of shared-memory tiles.
    inputs: u32,

    /// Number of separately reusable tensor-memory results.
    results: u32,
}

impl MatrixPipeline {
    /// Checks both the memory layout and the exact sequence of operations before choosing the launch geometry.
    fn new<const RANKS: usize, const GROUP: usize, const STAGES: usize, const RESULTS: usize>(
        kernel: &VerifiedKernel<'_>,
        peer: Option<&PeerKernel>,
        schedule: &KernelSchedule,
    ) -> Result<(Self, u32), Error> {
        let invalid = |message: &str| Error::Invalid { message: message.into() };
        if !(1..=3).contains(&STAGES)
            || !(1..=4).contains(&RESULTS)
            || schedule.buffering_depth().is_some_and(|count| count.get() != RESULTS)
            || schedule.pipeline_stages().is_some_and(|count| count.get() != STAGES)
            || schedule.producer_warps().is_some_and(|count| count.get() != 1)
            || schedule.maximum_scratch_bytes().is_some()
        {
            return Err(invalid("unsupported Blackwell matrix pipeline schedule"));
        }

        let parameters = kernel.definition().operation().parameters();
        let ranks = if let Some(peer) = peer {
            if parameters.len() != 4 || peer.ranks() != RANKS || peer.gathered_input() != Some((2, 0)) {
                return Err(invalid("expected a gathered left matrix followed by a matrix product"));
            }
            RANKS
        } else {
            if parameters.len() != 3 {
                return Err(invalid("expected two local matrices and a product"));
            }
            1
        };

        let shape = |index: usize| -> Result<[usize; 2], Error> {
            parameters[index]
                .r#type()
                .static_dimensions()
                .and_then(|s| s.try_into().ok())
                .ok_or_else(|| invalid("matrix pipelines require static rank-2 arrays"))
        };

        let [m, k] = shape(0)?;
        let [depth, n] = shape(1)?;
        if depth != k
            || !GROUP.is_power_of_two()
            || !(m / 128).is_multiple_of(GROUP)
            || [m, n, k].into_iter().any(|size| size == 0 || !size.is_multiple_of(128))
            || k > i32::MAX as usize
            || n > i32::MAX as usize / 512
            || m.checked_mul(ranks).is_none_or(|rows| rows > i32::MAX as usize)
        {
            return Err(invalid("matrix pipelines require complete 128-element tiles and power-of-two row groups"));
        }

        let programs = match peer {
            Some(peer) => {
                peer.programs_per_shard().ok_or_else(|| invalid("expected independent gathered row shards"))?
            }
            None => (m / 128).saturating_mul(n / 128),
        };

        if programs > i32::MAX as usize || programs.saturating_mul(ranks) > u32::MAX as usize {
            return Err(invalid("matrix grid exceeds the native program index range"));
        }

        let blocks = schedule.persistent_workers().map_or(programs, |workers| workers.get().min(programs));
        let steps = k / 128;
        if u32::try_from(programs.div_ceil(blocks).saturating_mul(steps)).is_err() {
            return Err(invalid("matrix pipeline step count overflows u32"));
        }

        let left = ArrayType::new_static(DataType::BF16, [m, k]);
        let right = ArrayType::new_static(DataType::BF16, [k, n]);
        let key = kernel.definition().semantic_key()?;
        let mismatch = || invalid("the verified program differs from the requested matrix pipeline");
        let kind = if let Some(peer) = peer {
            let expected = product::definition::<RANKS, GROUP, STAGES, RESULTS>(&left, &right)
                .map_err(|error| invalid(&error.to_string()))?;
            if expected.peers() != peer.peers() || expected.definition().semantic_key()? != key {
                return Err(mismatch());
            }
            MatrixKind::Gathered
        } else {
            let plain = local_product::definition::<GROUP, STAGES, RESULTS, 0>(&left, &right)
                .map_err(|error| invalid(&error.to_string()))?;
            let relu = plain.semantic_key()? != key;
            if relu
                && local_product::definition::<GROUP, STAGES, RESULTS, 1>(&left, &right)
                    .map_err(|error| invalid(&error.to_string()))?
                    .semantic_key()?
                    != key
            {
                return Err(mismatch());
            }
            MatrixKind::Local { relu }
        };

        let pipeline = Self {
            kind,
            programs: programs as u32,
            group: GROUP as u32,
            columns: (n / 128) as u32,
            steps: steps as u32,
            inputs: STAGES as u32,
            results: RESULTS as u32,
        };

        Ok((pipeline, blocks as u32))
    }
}

impl PtxKernel {
    /// Local entries use the ordinary pointer, shape and stride ABI without shard offsets or tensor maps.
    fn local_artifact(
        abi: CudaKernelAbi,
        code: String,
        blocks: u32,
        warps: Warps,
        shared_bytes: u32,
    ) -> Result<CudaKernelArtifact, Error> {
        let launch = CudaKernelLaunchDimensions::new([blocks, 1, 1], [warps.threads(), 1, 1], shared_bytes)?;
        Ok(CudaKernelArtifact::new(
            CudaArtifactFormat::Ptx,
            code.into_bytes(),
            "ryft_cutile_kernel",
            "sm_100a",
            launch,
            abi,
        )?)
    }

    /// Generates a native `sm_100a` product of dense local `BF16` matrices. Use the same grouped grid, contraction
    /// and ordered `F32` sum as [`Self::matrix_pipeline`], mapping the left input directly to `[128, K]` blocks.
    /// The final store may write `total` or `total.max(0.0)`. Each array base must be 16-byte aligned at launch.
    ///
    /// For example, the following local product adds a rectifier to the store.
    ///
    /// ```rust
    /// use ryft_core::{ArrayType, DataType};
    /// use ryft_cuda::kernels::cutile::{Options, PtxKernel};
    /// use ryft_kernels::KernelSchedule;
    /// use ryft_macros::kernel;
    ///
    /// #[kernel(
    ///     crate = "ryft_kernels",
    ///     grid(row = grouped(left.shape()[0] / 128, 2), column = right.shape()[1] / 128),
    /// )]
    /// fn multiply(
    ///     #[input(data_type = BF16, rank = 2, block = [128, left.shape()[1]], index = [row, 0])] left: &Array,
    ///     #[input(data_type = BF16, rank = 2, block = [right.shape()[0], 128], index = [0, column])] right: &Array,
    ///     #[output(
    ///         data_type = F32, shape = [left.shape()[0], right.shape()[1]],
    ///         block = [128, 128], index = [row, column],
    ///     )]
    ///     output: &mut Array,
    /// ) {
    ///     let mut total = zeros::<f32>([128, 128]);
    ///
    ///     #[pipeline(left.shape()[1] / 128, stages = 2, results = 3)]
    ///     for (_, (a, b)) in (left.chunks(1, 128), right.chunks(0, 128)) {
    ///         let partial = a.dot::<f32>(b);
    ///         total += partial;
    ///     }
    ///
    ///     output.store(total.max(0.0));
    /// }
    ///
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// let left = ArrayType::new_static(DataType::BF16, [256, 384]);
    /// let right = ArrayType::new_static(DataType::BF16, [384, 256]);
    /// let definition = multiply::definition(&left, &right)?;
    /// let kernel = definition.verify()?;
    /// let binding = PtxKernel::local_matrix_pipeline::<2, 2, 3>(&kernel, &KernelSchedule::new())?;
    /// let options = Options::new().with_ptx(binding);
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// # Errors
    ///
    /// Rejects partial tiles, incompatible schedules and any other staged computation.
    pub fn local_matrix_pipeline<const GROUP: usize, const STAGES: usize, const RESULTS: usize>(
        kernel: &VerifiedKernel<'_>,
        schedule: &KernelSchedule,
    ) -> Result<Self, Error> {
        let (pipeline, blocks) = MatrixPipeline::new::<1, GROUP, STAGES, RESULTS>(kernel, None, schedule)?;
        let abi = Self::abi(kernel, false, 0)?;
        let artifact = Self::local_artifact(abi, pipeline.source(), blocks, Warps::Matrix, pipeline.shared_bytes())?;

        // SAFETY: The exact verified blocks cover complete aligned tiles and disjoint stores. Each copy warp waits
        // for the previous product and finishes all asynchronous reads before making its slot visible to the issuer.
        unsafe { Self::bind(kernel, artifact) }
    }

    /// Generates a native `sm_100a` implementation of a coordinated `BF16` matrix pipeline. Each of `RANKS`
    /// participants contributes a dense `[M, K]` shard and holds its own `[K, N]` weights. Each receives the gathered
    /// matrix and an `[RANKS * M, N]` product. Each `128 × 128` output tile sums independently rounded `F32` products
    /// of consecutive 128-element contraction chunks in increasing order.
    ///
    /// The pipeline uses `STAGES` input slots (one through three) and `RESULTS` independently reusable results (one
    /// through four). Explicit schedule hints must agree with those depths. A single producer warp issues tensor-map
    /// copies, a second warp issues matrix instructions and four consumer warps read the results. Persistent workers
    /// keep the pipeline running across output tiles. Pass the binding to
    /// [`Options::with_ptx`](super::Options::with_ptx) and compile with the same schedule.
    ///
    /// The following definition uses two adjacent row tiles per group. Each program sees 128 complete rows of the
    /// gathered matrix and 128 complete columns of weights. These mappings are part of the checked contract.
    ///
    /// ```rust
    /// use ryft_core::{ArrayType, DataType};
    /// use ryft_cuda::kernels::cutile::{Options, PtxKernel};
    /// use ryft_kernels::KernelSchedule;
    /// use ryft_macros::kernel;
    ///
    /// #[kernel(
    ///     crate = "ryft_kernels",
    ///     grid(row = grouped(2 * (left.shape()[0] / 128), 2), column = right.shape()[1] / 128),
    /// )]
    /// fn multiply(
    ///     #[input(data_type = BF16, rank = 2)] left: &Array,
    ///     #[input(data_type = BF16, rank = 2, block = [right.shape()[0], 128], index = [0, column])] right: &Array,
    ///     #[input(gather = left, block = [128, left.shape()[1]], index = [row, 0])] gathered: &Array,
    ///     #[output(
    ///         data_type = F32, shape = [2 * left.shape()[0], right.shape()[1]],
    ///         block = [128, 128], index = [row, column],
    ///     )]
    ///     output: &mut Array,
    /// ) {
    ///     let mut total = zeros::<f32>([128, 128]);
    ///
    ///     #[pipeline(left.shape()[1] / 128, stages = 3, results = 2)]
    ///     for (_, (a, b)) in (gathered.chunks(1, 128), right.chunks(0, 128)) {
    ///         let partial = a.dot::<f32>(b);
    ///         total += partial;
    ///     }
    ///
    ///     output.store(total);
    /// }
    ///
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// let left = ArrayType::new_static(DataType::BF16, [256, 512]);
    /// let right = ArrayType::new_static(DataType::BF16, [512, 384]);
    /// let peer = multiply::definition(&left, &right)?;
    /// let schedule = KernelSchedule::new();
    /// let binding = PtxKernel::matrix_pipeline::<2, 2, 3, 2>(&peer, &schedule)?;
    /// let options = Options::new().with_ptx(binding);
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// # Errors
    ///
    /// Rejects mismatched programs or peer roles, partial tiles or row groups, incompatible scheduling requests and
    /// sizes outside the address or counter ranges of the native implementation.
    pub fn matrix_pipeline<const RANKS: usize, const GROUP: usize, const STAGES: usize, const RESULTS: usize>(
        peer: &PeerKernel,
        schedule: &KernelSchedule,
    ) -> Result<Self, Error> {
        let verified = peer.definition().verify()?;
        let (pipeline, blocks) = MatrixPipeline::new::<RANKS, GROUP, STAGES, RESULTS>(&verified, Some(peer), schedule)?;
        let maps = [2, 1].map(|parameter| PtxTensorMap::new(parameter, [128, 64])).to_vec();
        let launch =
            CudaKernelLaunchDimensions::new([blocks, 1, 1], [Warps::Matrix.threads(), 1, 1], pipeline.shared_bytes())?;
        let artifact = CudaKernelArtifact::new(
            CudaArtifactFormat::Ptx,
            pipeline.source().into_bytes(),
            "ryft_cutile_kernel",
            "sm_100a",
            launch,
            Self::abi(&verified, true, maps.len())?,
        )?;

        // SAFETY: The exact contract and shard proof establish complete aligned reads and disjoint output windows.
        // The two maps cover immutable inputs in ABI order. Every role follows the same bounded sequence of steps
        // with separate completion and reuse barriers. No tile or copy crosses its launch's shard boundary.
        unsafe { Self::bind_peer(peer, artifact, true, maps) }
    }
}

#[cfg(test)]
mod tests {
    use std::ffi::c_void;
    use std::num::NonZeroUsize;
    use std::time::Instant;

    use pretty_assertions::assert_eq;

    use ryft_core::{Array, bf16};
    use ryft_kernels::KernelDefinition;

    use crate::kernels::cutile::compiler::Compiler;
    use crate::kernels::cutile::{Assembly, CompiledKernel, Options, Target};
    use crate::launchers::tests::TestContext;
    use crate::{CudaDevicePointer, CudaKernelLauncher, CudaVersion};

    use super::*;

    /// Launches against fresh allocations, poisoning the destination before the first submission. The final
    /// synchronization also covers all warm repetitions on the same stream.
    fn execute(kernel: &CompiledKernel, inputs: &[Array], output: &Array) -> Array {
        let context = TestContext::new().expect("a Blackwell GPU is required");
        assert_eq!(context.capability(), 100);
        let mut launcher = CudaKernelLauncher::new(CudaVersion::CUDA_12_0).unwrap();
        let mut buffers = inputs.iter().map(Array::logical_bytes).collect::<Vec<_>>();
        let mut result = output.logical_bytes();
        result.fill(0xff);
        buffers.push(result);

        // SAFETY: The signatures match the CUDA driver API. The current context, host buffers and allocations stay
        // live through both synchronizations. Each device allocation has the exact size of the corresponding array.
        // These definitions use disjoint arrays, one write-only result and no external dependencies.
        unsafe {
            let allocate = context.load::<unsafe extern "C" fn(*mut u64, usize) -> i32>(c"cuMemAlloc_v2");
            let upload = context.load::<unsafe extern "C" fn(u64, *const c_void, usize) -> i32>(c"cuMemcpyHtoD_v2");
            let download = context.load::<unsafe extern "C" fn(*mut c_void, u64, usize) -> i32>(c"cuMemcpyDtoH_v2");
            let wait = context.load::<unsafe extern "C" fn(*mut c_void) -> i32>(c"cuStreamSynchronize");
            let free = context.load::<unsafe extern "C" fn(u64) -> i32>(c"cuMemFree_v2");
            let mut addresses = vec![0; buffers.len()];
            for (address, bytes) in addresses.iter_mut().zip(&buffers) {
                assert_eq!(allocate(address, bytes.len()), 0);
                assert_eq!(upload(*address, bytes.as_ptr().cast(), bytes.len()), 0);
            }
            assert_eq!(wait(std::ptr::null_mut()), 0);

            let arrays = addresses
                .iter()
                .map(|&address| CudaDevicePointer::from_c_api(address as usize as *mut c_void).unwrap())
                .collect::<Vec<_>>();
            let frame = context.frame(kernel, &arrays);
            let stream = context.stream().to_c_api();

            for _ in 0..5 {
                launcher.launch(kernel.artifact(), &frame).unwrap();
            }
            assert_eq!(wait(stream), 0);

            let mut samples = [0; 5];
            for sample in &mut samples {
                let start = Instant::now();
                for _ in 0..100 {
                    launcher.launch(kernel.artifact(), &frame).unwrap();
                }
                assert_eq!(wait(stream), 0);
                *sample = start.elapsed().as_nanos() / 100;
            }
            samples.sort_unstable();
            println!("warm submission and execution in ns per launch {samples:?}");

            let result = buffers.last_mut().unwrap();
            assert_eq!(download(result.as_mut_ptr().cast(), *addresses.last().unwrap(), result.len()), 0);
            launcher.shutdown().unwrap();
            for address in addresses {
                assert_eq!(free(address), 0);
            }
            Array::from_logical_bytes(output.r#type().into_owned(), result).unwrap()
        }
    }

    /// Checks both compilation paths independently against the interpreter. Execute the reconstructed native artifact.
    pub(super) fn compare(
        definition: KernelDefinition,
        inputs: Vec<Array>,
        bindings: Vec<(PtxKernel, KernelSchedule)>,
    ) {
        let kernel = definition.verify().unwrap();
        let expected = definition.interpret(inputs.clone(), 1024).unwrap().remove(0);
        let compiler = Compiler::from_env();
        let target = Target::new(10, 0).unwrap();
        let candidates = bindings.into_iter().map(|(binding, schedule)| (Some(binding), schedule));
        for (index, (binding, schedule)) in candidates.chain([(None, KernelSchedule::new())]).enumerate() {
            print!("{} ", if binding.is_some() { format!("PTX candidate {}", index + 1) } else { "Tile IR".into() });
            let mut options = Options::default();
            if let Some(binding) = &binding {
                options = options.with_ptx(binding.clone());
            }

            let compiled = kernel.compile(&compiler, &target, &options, &schedule).unwrap();
            let cubin = compiled.artifact().bytes().to_vec();
            let restored = match binding {
                Some(binding) => CompiledKernel::from_manifest_with_ptx(&kernel, compiled.manifest(), cubin, &binding),
                None => CompiledKernel::from_manifest(&kernel, compiled.manifest(), cubin),
            }
            .unwrap();
            assert_eq!(compiled, restored);

            let actual = execute(&restored, &inputs, &expected);

            // These fixtures round to the same output bits. Count differences to avoid printing thousands of values
            // if a lane is misplaced.
            let bytes = expected.logical_bytes();
            let result = actual.logical_bytes();
            assert_eq!(result.len(), bytes.len());
            let differences = result.iter().zip(&bytes).filter(|(left, right)| left != right).count();
            assert_eq!(differences, 0);
        }
    }

    /// Fills every dimension with nonconstant exactly representable values.
    pub(super) fn data(shape: &[usize], seed: usize) -> Array {
        let count = shape.iter().product();
        let values = (0..count)
            .map(|i| bf16::from_f32((((i * seed + i / 127) % 31) as f32 - 15.0) / 32.0))
            .collect::<Vec<_>>();
        Array::from_elements(ArrayType::new_static(DataType::BF16, shape.to_vec()), &values).unwrap()
    }

    #[test]
    fn test_ptx_kernel_local_matrix_pipeline() {
        let left = ArrayType::new_static(DataType::BF16, [256, 384]);
        let right = ArrayType::new_static(DataType::BF16, [384, 384]);
        let schedule = KernelSchedule::new().with_persistent_workers(NonZeroUsize::new(2).unwrap());
        for (definition, rectifiers) in [
            (local_product::definition::<2, 2, 3, 0>(&left, &right).unwrap(), 0),
            (local_product::definition::<2, 2, 3, 1>(&left, &right).unwrap(), 128),
        ] {
            let kernel = definition.verify().unwrap();
            let binding = PtxKernel::local_matrix_pipeline::<2, 2, 3>(&kernel, &schedule).unwrap();
            let launch = binding.artifact().launch_dimensions();
            assert_eq!(launch.grid(), [2, 1, 1]);
            assert_eq!(launch.block(), [192, 1, 1]);
            assert_eq!(launch.dynamic_shared_memory_bytes(), 131_160);
            assert!(binding.tensor_maps().is_empty());
            let source = std::str::from_utf8(binding.artifact().image()).unwrap();
            assert_eq!(source.matches("cp.async.cg.shared.global").count(), 8);
            assert_eq!(source.matches("max.NaN.f32").count(), rectifiers);
            assert!(!source.contains("first_program"));

            let target = Target::new(10, 0).unwrap();
            let options = Options::new().with_ptx(binding);
            Assembly::new(&kernel, None, target, &options, &schedule).unwrap();
            assert!(matches!(
                PtxKernel::local_matrix_pipeline::<2, 2, 2>(&kernel, &schedule),
                Err(Error::Invalid { message })
                    if message == "the verified program differs from the requested matrix pipeline",
            ));
        }
    }

    #[test]
    #[ignore = "requires a B200 and the CUDA compiler tools"]
    fn test_ptx_kernel_local_matrix_pipeline_execution() {
        let left = data(&[256, 384], 7);
        let right = data(&[384, 256], 13);
        let schedule = KernelSchedule::new();

        let plain = local_product::definition::<2, 2, 2, 0>(&left.r#type(), &right.r#type()).unwrap();
        let binding = PtxKernel::local_matrix_pipeline::<2, 2, 2>(&plain.verify().unwrap(), &schedule).unwrap();
        compare(plain, vec![left.clone(), right.clone()], vec![(binding, schedule)]);

        let relu = local_product::definition::<2, 2, 3, 1>(&left.r#type(), &right.r#type()).unwrap();
        let binding = PtxKernel::local_matrix_pipeline::<2, 2, 3>(&relu.verify().unwrap(), &schedule).unwrap();

        // A single worker has to reset the accumulator and carry both ring phases through all four tiles.
        let persistent = schedule.with_persistent_workers(NonZeroUsize::MIN);
        let worker = PtxKernel::local_matrix_pipeline::<2, 2, 3>(&relu.verify().unwrap(), &persistent).unwrap();
        compare(relu, vec![left, right], vec![(binding, schedule), (worker, persistent)]);
    }

    #[test]
    fn test_ptx_kernel_matrix_pipeline() {
        let left = ArrayType::new_static(DataType::BF16, [256, 640]);
        let right = ArrayType::new_static(DataType::BF16, [640, 384]);
        let peer = product::definition::<2, 2, 3, 3>(&left, &right).unwrap();
        let three = NonZeroUsize::new(3).unwrap();
        let schedule = KernelSchedule::new()
            .with_persistent_workers(NonZeroUsize::new(4).unwrap())
            .with_pipeline_stages(three)
            .with_buffering_depth(three)
            .with_producer_warps(NonZeroUsize::MIN);
        let binding = PtxKernel::matrix_pipeline::<2, 2, 3, 3>(&peer, &schedule).unwrap();

        let launch = binding.artifact().launch_dimensions();
        assert_eq!(launch.grid(), [4, 1, 1]);
        assert_eq!(launch.block(), [192, 1, 1]);
        assert_eq!(launch.dynamic_shared_memory_bytes(), 3 * 65_536 + 80);
        assert_eq!(binding.tensor_maps(), [PtxTensorMap::new(2, [128, 64]), PtxTensorMap::new(1, [128, 64])]);

        // The grid bound into the artifact must agree with the worker count at assembly time.
        let kernel = peer.definition().verify().unwrap();
        let target = Target::new(10, 0).unwrap();
        let options = Options::new().with_ptx(binding.clone());
        Assembly::new(&kernel, Some(&peer), target, &options, &schedule).unwrap();
        assert!(matches!(
            Assembly::new(&kernel, Some(&peer), target, &options, &KernelSchedule::new()),
            Err(Error::Invalid { message }) if message == "PTX grid differs from the verified launch grid",
        ));

        // Changing just the result depth separates the input and result completion barriers.
        let different = schedule.with_buffering_depth(NonZeroUsize::new(4).unwrap());
        let peer = product::definition::<2, 2, 3, 4>(&left, &right).unwrap();
        let other = PtxKernel::matrix_pipeline::<2, 2, 3, 4>(&peer, &different).unwrap();
        assert_ne!(binding.digest(), other.digest());
        assert_eq!(other.artifact().launch_dimensions().dynamic_shared_memory_bytes(), 3 * 65_536 + 120);
    }

    #[test]
    fn test_ptx_kernel_matrix_pipeline_contract() {
        let left = ArrayType::new_static(DataType::BF16, [256, 512]);
        let right = ArrayType::new_static(DataType::BF16, [512, 256]);
        let peer = product::definition::<2, 2, 2, 2>(&left, &right).unwrap();
        let schedule = KernelSchedule::new();
        let binding = PtxKernel::matrix_pipeline::<2, 2, 2, 2>(&peer, &schedule).unwrap();
        assert_eq!(binding.artifact().launch_dimensions().grid(), [4, 1, 1]);

        assert!(matches!(
            PtxKernel::matrix_pipeline::<4, 2, 2, 2>(&peer, &schedule),
            Err(Error::Invalid { message })
                if message == "expected a gathered left matrix followed by a matrix product",
        ));
        assert!(matches!(
            PtxKernel::matrix_pipeline::<2, 3, 2, 2>(&peer, &schedule),
            Err(Error::Invalid { message })
                if message == "matrix pipelines require complete 128-element tiles and power-of-two row groups",
        ));

        // Each choice is valid by itself but differs from the staged program in one respect.
        for result in [
            PtxKernel::matrix_pipeline::<2, 1, 2, 2>(&peer, &schedule),
            PtxKernel::matrix_pipeline::<2, 2, 3, 2>(&peer, &schedule),
            PtxKernel::matrix_pipeline::<2, 2, 2, 3>(&peer, &schedule),
        ] {
            assert!(matches!(
                result,
                Err(Error::Invalid { message })
                    if message == "the verified program differs from the requested matrix pipeline",
            ));
        }
    }

    #[test]
    fn test_ptx_kernel_matrix_pipeline_schedule() {
        let left = ArrayType::new_static(DataType::BF16, [256, 512]);
        let right = ArrayType::new_static(DataType::BF16, [512, 256]);
        let peer = product::definition::<2, 2, 2, 2>(&left, &right).unwrap();
        let two = NonZeroUsize::new(2).unwrap();
        let five = NonZeroUsize::new(5).unwrap();
        let schedule = KernelSchedule::new().with_persistent_workers(five);
        let binding = PtxKernel::matrix_pipeline::<2, 2, 2, 2>(&peer, &schedule).unwrap();
        assert_eq!(binding.artifact().launch_dimensions().grid(), [4, 1, 1]);

        for result in [
            PtxKernel::matrix_pipeline::<2, 2, 0, 2>(&peer, &schedule),
            PtxKernel::matrix_pipeline::<2, 2, 4, 2>(&peer, &schedule),
            PtxKernel::matrix_pipeline::<2, 2, 2, 0>(&peer, &schedule),
            PtxKernel::matrix_pipeline::<2, 2, 2, 5>(&peer, &schedule),
        ] {
            assert!(matches!(
                result,
                Err(Error::Invalid { message }) if message == "unsupported Blackwell matrix pipeline schedule",
            ));
        }

        // Even supported depths must match the requested pipeline.
        for invalid in [
            KernelSchedule::new().with_pipeline_stages(NonZeroUsize::MIN),
            KernelSchedule::new().with_producer_warps(two),
            KernelSchedule::new().with_buffering_depth(NonZeroUsize::MIN),
            KernelSchedule::new().with_maximum_scratch_bytes(5),
        ] {
            assert!(matches!(
                PtxKernel::matrix_pipeline::<2, 2, 2, 2>(&peer, &invalid),
                Err(Error::Invalid { message }) if message == "unsupported Blackwell matrix pipeline schedule",
            ));
        }
    }
}
