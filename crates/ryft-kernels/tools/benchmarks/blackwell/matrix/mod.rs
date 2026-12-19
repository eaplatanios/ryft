//! Generated tensor-memory products for the local and coordinated Blackwell benchmarks.
//!
//! The native binding requires `sm_100a`. Other targets can compile the same verified definition with ordinary
//! cuTile. The independent handwritten control uses its own reference definition and PTX.

use ryft_core::{ArrayElement, ArrayType, DataType, Typed};
use ryft_cuda::kernels::cutile::blackwell::Warps;
use ryft_cuda::kernels::cutile::{Error, PtxKernel, PtxTensorMap};
use ryft_kernels::{KernelSchedule, PeerKernel, VerifiedKernel};
use ryft_macros::kernel;

mod instructions;

/// Exact portable contract for the explicit binding. Comparing the entire definition covers the initial value,
/// reference transforms, copy order, precision, final store and grid. A dot alone proves none of these properties.
#[kernel(
    crate = "ryft_kernels",
    grid(row = grouped(RANKS * (left.shape()[0] / 128), GROUP), column = right.shape()[1] / 128),
)]
pub(super) fn product<
    Input: ArrayElement,
    const RANKS: usize,
    const GROUP: usize,
    const STAGES: usize,
    const RESULTS: usize,
>(
    #[input(data_type = Input, rank = 2)] left: &Array,
    #[input(data_type = Input, rank = 2, block = [right.shape()[0], 128], index = [0, column])] right: &Array,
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
pub(super) fn local_product<
    Input: ArrayElement,
    const GROUP: usize,
    const STAGES: usize,
    const RESULTS: usize,
    const RELU: usize,
>(
    #[input(data_type = Input, rank = 2, block = [128, left.shape()[1]], index = [row, 0])] left: &Array,
    #[input(data_type = Input, rank = 2, block = [right.shape()[0], 128], index = [0, column])] right: &Array,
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
        output.store(total.maximum(0.0));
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

    /// Both operands use the same half format with independent `F32` products.
    input: DataType,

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
    fn new<Input: ArrayElement, const RANKS: usize, const GROUP: usize, const STAGES: usize, const RESULTS: usize>(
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

        let input = Input::data_type();
        if !matches!(input, DataType::F16 | DataType::BF16) {
            return Err(invalid("matrix pipelines require F16 or BF16 inputs"));
        }

        let left = ArrayType::new_static(input, [m, k]);
        let right = ArrayType::new_static(input, [k, n]);
        let key = kernel.definition().semantic_key()?;
        let mismatch = || invalid("the verified program differs from the requested matrix pipeline");
        let kind = if let Some(peer) = peer {
            let expected = product::definition::<Input, RANKS, GROUP, STAGES, RESULTS>(&left, &right)
                .map_err(|error| invalid(&error.to_string()))?;
            if expected.peers() != peer.peers() || expected.definition().semantic_key()? != key {
                return Err(mismatch());
            }
            MatrixKind::Gathered
        } else {
            let plain = local_product::definition::<Input, GROUP, STAGES, RESULTS, 0>(&left, &right)
                .map_err(|error| invalid(&error.to_string()))?;
            let relu = plain.semantic_key()? != key;
            if relu
                && local_product::definition::<Input, GROUP, STAGES, RESULTS, 1>(&left, &right)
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
            input,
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

/// Binds a local product with an optional rectifier after the ordered sum. Array bases must be 16-byte aligned.
pub(super) fn local_matrix_pipeline<
    Input: ArrayElement,
    const GROUP: usize,
    const STAGES: usize,
    const RESULTS: usize,
>(
    kernel: &VerifiedKernel<'_>,
    schedule: &KernelSchedule,
) -> Result<PtxKernel, Error> {
    let (pipeline, blocks) = MatrixPipeline::new::<Input, 1, GROUP, STAGES, RESULTS>(kernel, None, schedule)?;
    let abi = PtxKernel::abi(kernel, false, 0)?;
    let artifact = Warps::MATRIX.artifact(abi, pipeline.source(), blocks, pipeline.shared_bytes())?;

    // SAFETY: The exact verified blocks cover complete aligned tiles and disjoint stores. Each copy warp waits
    // for the previous product and finishes all asynchronous reads before making its slot visible to the issuer.
    unsafe { PtxKernel::bind(kernel, artifact) }
}

/// Binds a coordinated product. Each participant contributes a dense `[M, K]` shard and holds its own `[K, N]`
/// weights. Each receives the gathered matrix and an `[RANKS * M, N]` product. Each output tile adds independently
/// rounded `F32` products of consecutive 128-element contraction chunks in increasing order.
///
/// One producer warp issues tensor-map copies, a second warp issues matrix instructions and four consumer warps read
/// the results. Persistent workers keep the pipeline running across output tiles. Explicit schedule hints must agree
/// with the one to three input slots and one to four result slots used by the definition.
pub(super) fn matrix_pipeline<
    Input: ArrayElement,
    const RANKS: usize,
    const GROUP: usize,
    const STAGES: usize,
    const RESULTS: usize,
>(
    peer: &PeerKernel,
    schedule: &KernelSchedule,
) -> Result<PtxKernel, Error> {
    let verified = peer.definition().verify()?;
    let (pipeline, blocks) =
        MatrixPipeline::new::<Input, RANKS, GROUP, STAGES, RESULTS>(&verified, Some(peer), schedule)?;
    let maps = [2, 1].map(|parameter| PtxTensorMap::new(parameter, [128, 64])).to_vec();
    let artifact = Warps::MATRIX.artifact(
        PtxKernel::abi(&verified, true, maps.len())?,
        pipeline.source(),
        blocks,
        pipeline.shared_bytes(),
    )?;

    // SAFETY: The exact contract and shard proof establish complete aligned reads and disjoint output windows.
    // The two maps cover immutable inputs in ABI order. Every role follows the same bounded sequence of steps
    // with separate completion and reuse barriers. No tile or copy crosses its launch's shard boundary.
    unsafe { PtxKernel::bind_peer(peer, artifact, true, maps) }
}

#[cfg(test)]
mod tests {
    use ryft_core::{bf16, f16};

    use super::*;

    #[test]
    fn test_local_matrix_pipeline_precision() {
        let input = ArrayType::new_static(DataType::F16, [256, 256]);
        let definition = local_product::definition::<f16, 2, 2, 2, 0>(&input, &input).unwrap();
        let kernel = definition.verify().unwrap();
        let schedule = KernelSchedule::new();
        local_matrix_pipeline::<f16, 2, 2, 2>(&kernel, &schedule).unwrap();

        // The storage width alone cannot distinguish these two instruction descriptors.
        assert!(matches!(
            local_matrix_pipeline::<bf16, 2, 2, 2>(&kernel, &schedule),
            Err(Error::Invalid { message })
                if message == "the verified program differs from the requested matrix pipeline",
        ));
        assert!(matches!(
            local_matrix_pipeline::<f32, 2, 2, 2>(&kernel, &schedule),
            Err(Error::Invalid { message }) if message == "matrix pipelines require F16 or BF16 inputs",
        ));
    }
}
