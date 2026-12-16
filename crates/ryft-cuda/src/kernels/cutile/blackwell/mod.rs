//! Explicit Blackwell matrix pipelines. The portable definition fixes the two copy streams and the order of
//! additions. The native implementation assigns disjoint input and product lifetimes to the same sequence of steps.

use ryft_core::{ArrayType, DataType, Typed};
use ryft_kernels::{KernelSchedule, PeerKernel};
use ryft_macros::kernel;

use crate::kernels::cutile::{Error, PtxKernel, PtxTensorMap};
use crate::{CudaArtifactFormat, CudaKernelArtifact, CudaKernelLaunchDimensions};

pub mod instructions;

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

/// A block processes a cyclic sequence of output tiles. All roles traverse the same number of contraction steps,
/// including the final partial wave. Only the copy and store warps need the logical coordinates.
struct MatrixPipeline {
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

impl PtxKernel {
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

        let verified = peer.definition().verify()?;
        let parameters = peer.definition().operation().parameters();
        if parameters.len() != 4 || peer.ranks() != RANKS || peer.gathered_input() != Some((2, 0)) {
            return Err(invalid("expected a gathered left matrix followed by a matrix product"));
        }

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
            || m.checked_mul(RANKS).is_none_or(|rows| rows > i32::MAX as usize)
        {
            return Err(invalid("matrix pipelines require complete 128-element tiles and power-of-two row groups"));
        }

        let programs = peer.programs_per_shard().ok_or_else(|| invalid("expected independent gathered row shards"))?;
        let blocks = schedule.persistent_workers().map_or(programs, |workers| workers.get().min(programs));
        let steps = k / 128;
        if u32::try_from(programs.div_ceil(blocks).saturating_mul(steps)).is_err() {
            return Err(invalid("matrix pipeline step count overflows u32"));
        }

        let left = ArrayType::new_static(DataType::BF16, [m, k]);
        let right = ArrayType::new_static(DataType::BF16, [k, n]);
        let expected = product::definition::<RANKS, GROUP, STAGES, RESULTS>(&left, &right)
            .map_err(|error| invalid(&error.to_string()))?;
        if expected.peers() != peer.peers()
            || expected.definition().semantic_key()? != peer.definition().semantic_key()?
        {
            return Err(invalid("the verified program differs from the requested matrix pipeline"));
        }

        // The per-shard proof bounds the entire grid. Each source extent fits the signed 32-bit tensor-map ABI.
        let pipeline = MatrixPipeline {
            programs: programs as u32,
            group: GROUP as u32,
            columns: (n / 128) as u32,
            steps: steps as u32,
            inputs: STAGES as u32,
            results: RESULTS as u32,
        };

        let maps = [2, 1].map(|parameter| PtxTensorMap::new(parameter, [128, 64])).to_vec();
        let launch = CudaKernelLaunchDimensions::new([blocks as u32, 1, 1], [192, 1, 1], pipeline.shared_bytes())?;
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
    use std::num::NonZeroUsize;

    use pretty_assertions::assert_eq;

    use crate::kernels::cutile::{Assembly, Options, Target};

    use super::*;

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
