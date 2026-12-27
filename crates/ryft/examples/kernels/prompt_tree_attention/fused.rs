//! One program owns the gradients for a tile of keys and values. It visits every query head that shares them and
//! adds its contributions to the query gradient.

#[cfg(feature = "mosaic")]
use std::error::Error;
#[cfg(feature = "mosaic")]
use std::num::NonZeroUsize;

use ryft::kernels::KernelCall;
use ryft::{ConvertElementType, DataType, Div, OneLike, ProgramError, ZeroLike, kernel};

#[cfg(feature = "mosaic")]
use ryft::ArrayType;
#[cfg(feature = "mosaic")]
use ryft::kernels::{
    DEFAULT_KERNEL_VERIFICATION_MAXIMUM_PROGRAMS, KernelDefinition, KernelError, KernelExtension, KernelSchedule,
};
#[cfg(feature = "mosaic")]
use ryft::mosaic::kernels::gpu::{Compiler, GpuOperation, LoopSchedule, Mma, Options, ProductSchedule, Target};
#[cfg(feature = "mosaic")]
use ryft::mosaic::xla::MosaicGpuCustomCallAdapter;
#[cfg(feature = "mosaic")]
use ryft::xla::{KernelCompilerBinding, KernelExtension as XlaKernelExtension};

use super::kernels::{ROWS, query_visits, reverse_mask};

/// Computes all three gradients in one traversal. Several key tiles can contribute to one query, so the programs add
/// their contributions in F32. The caller rounds the result once all programs finish.
///
/// When the number of key heads is even, consecutive programs work on the same tile for a pair of heads.
/// This spreads concurrent updates across two query groups while keeping nearby tiles close in the grid.
#[kernel(
    inline_helpers(query_visits, reverse_mask),
    grid(
        group = grouped(keys.shape()[1] / SIZE, 2 - (keys.shape()[1] / SIZE) % 2),
        tile = keys.shape()[0] / WIDTH,
    ),
    requires = (MEMBERS == 1 || MEMBERS == 2 || MEMBERS == 8)
        && keys.shape()[0] % WIDTH == 0 && keys.shape()[1] % SIZE == 0
        && values.shape()[0] == keys.shape()[0] && values.shape()[1] == keys.shape()[1]
        && queries.shape()[0] == keys.shape()[0] && queries.shape()[1] == keys.shape()[1] * MEMBERS
        && cotangents.shape()[0] == queries.shape()[0] && cotangents.shape()[1] == queries.shape()[1]
        && query_gradients.shape()[0] == queries.shape()[0] && query_gradients.shape()[1] == queries.shape()[1]
        && maxima.shape()[0] * SIZE == queries.shape()[1] && maxima.shape()[1] == queries.shape()[0]
        && inverse_normalizers.shape()[0] == maxima.shape()[0] && inverse_normalizers.shape()[1] == maxima.shape()[1]
        && projections.shape()[0] == maxima.shape()[0] && projections.shape()[1] == maxima.shape()[1]
        && subtree_ends.shape()[0] == keys.shape()[0],
)]
fn gradients<const WIDTH: usize, const SIZE: usize, const MEMBERS: usize>(
    #[input(data_type = BF16, rank = 2)] queries: &Array,
    #[input(data_type = BF16, rank = 2, block = [WIDTH, SIZE], index = [tile, group])] keys: &Array,
    #[input(data_type = BF16, rank = 2, block = [WIDTH, SIZE], index = [tile, group])] values: &Array,
    #[input(data_type = BF16, rank = 2)] cotangents: &Array,
    #[input(data_type = F32, rank = 2)] maxima: &Array,
    #[input(data_type = F32, rank = 2)] inverse_normalizers: &Array,
    #[input(data_type = F32, rank = 2)] projections: &Array,
    #[input(data_type = U32, rank = 1, block = [WIDTH], index = [tile])] subtree_ends: &Array,
    #[inout(data_type = F32, rank = 2)] query_gradients: &mut Array,
    #[output(
        data_type = BF16,
        shape = [keys.shape()[0], keys.shape()[1]],
        block = [WIDTH, SIZE],
        index = [tile, group],
    )]
    key_gradients: &mut Array,
    #[output(
        data_type = BF16,
        shape = [values.shape()[0], values.shape()[1]],
        block = [WIDTH, SIZE],
        index = [tile, group],
    )]
    value_gradients: &mut Array,
) {
    let key = keys.load();
    let value = values.load();
    let ends = subtree_ends.load();
    let query_tiles = queries.tiles([WIDTH, SIZE]).pad(0.0);
    let cotangent_tiles = cotangents.tiles([WIDTH, SIZE]).pad(0.0);
    let maximum_tiles = maxima.tiles([1, WIDTH]).pad(0.0);
    let inverse_normalizer_tiles = inverse_normalizers.tiles([1, WIDTH]).pad(1.0);
    let projection_tiles = projections.tiles([1, WIDTH]).pad(0.0);
    let updates = query_gradients.tiles([WIDTH, SIZE]);
    let key_tile = tile as u32;
    let first_head = (group as u32) * scalar::<u32>(MEMBERS);

    let mut key_gradient = zeros::<f32>([WIDTH, SIZE]);
    let mut value_gradient = zeros::<f32>([WIDTH, SIZE]);

    let count = query_visits::<WIDTH, MEMBERS>(ends, key_tile, scalar::<u32>(queries.shape()[0] / WIDTH));
    let mut offset = 0u32;

    // Visit every head in the group before advancing to the next query tile. The supported group sizes are powers
    // of two, so the low bits of the offset select the head.
    #[bound(keys.shape()[0] / WIDTH * MEMBERS)]
    while offset < count {
        let query_tile = key_tile + offset / scalar::<u32>(MEMBERS);
        let head = first_head + (offset & scalar::<u32>(MEMBERS - 1));
        let query = query_tiles.load([query_tile, head]);
        let cotangent = cotangent_tiles.load([query_tile, head]);
        let maximum = maximum_tiles.load([head, query_tile]);
        let inverse_normalizer = inverse_normalizer_tiles.load([head, query_tile]);
        let projection = projection_tiles.load([head, query_tile]);
        let allowed = reverse_mask::<WIDTH, WIDTH>(query_tile, key_tile, ends);

        let scores = key.dot::<f32>(query.transpose([1, 0]));
        let weights = select(allowed, (scores - maximum).exp() * inverse_normalizer, 0.0);
        let score_cotangents = (weights * (value.dot::<f32>(cotangent.transpose([1, 0])) - projection)) as bf16;

        key_gradient += score_cotangents.dot::<f32>(query);
        value_gradient += (weights as bf16).dot::<f32>(cotangent);
        let partial = score_cotangents.transpose([1, 0]).dot::<f32>(key);
        updates.reduce_sum([query_tile, head], partial);
        offset += 1u32;
    }

    key_gradients.store(key_gradient as bf16);
    value_gradients.store(value_gradient as bf16);
}

/// Computes one reciprocal per query row and initializes the query gradient on each call. The kernel accumulates the
/// key and value gradients across all heads in the group in F32 before rounding once to BF16.
pub(super) fn backward<const SIZE: usize, const MEMBERS: usize, V>(
    queries: &V,
    keys: &V,
    values: &V,
    cotangents: &V,
    maxima: &V,
    normalizers: &V,
    projections: &V,
    ends: &V,
) -> Result<(V, V, V), ProgramError>
where
    V: KernelCall + ZeroLike + OneLike + ConvertElementType + Div,
{
    let inverse_normalizers = normalizers.one_like()?.div(normalizers)?;
    let initial = queries.convert_element_type(DataType::F32)?.zero_like()?;
    let (query, key, value) = gradients::<ROWS, SIZE, MEMBERS, _>(
        queries,
        keys,
        values,
        cotangents,
        maxima,
        &inverse_normalizers,
        projections,
        ends,
        &initial,
    )?;
    Ok((query.convert_element_type(DataType::BF16)?, key, value))
}

/// Keeps the forward schedule and splits each backward product across cooperating blocks.
#[cfg(feature = "mosaic")]
pub(super) fn with_backward<const SIZE: usize, const MEMBERS: usize>(
    binding: KernelCompilerBinding,
    target: Target,
    tokens: usize,
    heads: usize,
) -> Result<KernelCompilerBinding, Box<dyn Error>> {
    let definition = gradients_definition::<ROWS, SIZE, MEMBERS>(tokens, heads)?;
    attach(binding, target, &definition)
}

/// Splits the backward products on the same device as the forward pass without changing its schedule.
#[cfg(feature = "mosaic")]
pub(super) fn attach<Extension>(
    binding: KernelCompilerBinding,
    target: Target,
    definition: &KernelDefinition<Extension>,
) -> Result<KernelCompilerBinding, Box<dyn Error>>
where
    Extension: KernelExtension + Into<GpuOperation> + TryFrom<XlaKernelExtension, Error = ProgramError> + Send + Sync,
{
    let (options, schedule) = configuration();
    let backward = KernelCompilerBinding::new_with_extensions::<_, _, Extension>(
        Compiler,
        target,
        options,
        schedule,
        MosaicGpuCustomCallAdapter,
        DEFAULT_KERNEL_VERIFICATION_MAXIMUM_PROGRAMS,
    )?;
    Ok(binding.with_kernel(definition, backward)?)
}

/// Both head sizes use the same decomposition and pipeline depth. Mosaic chooses the launch for the target.
#[cfg(feature = "mosaic")]
pub(super) fn configuration() -> (Options, KernelSchedule) {
    let options = Options::default()
        .with_mma(Mma::Tmem)
        .with_approximate_exp(true)
        .with_loop_schedule(LoopSchedule::Products(ProductSchedule::SplitProducts));
    let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(2).unwrap());
    (options, schedule)
}

/// The per-kernel assignment must match the shapes after flattening heads into the channel dimension.
#[cfg(feature = "mosaic")]
fn gradients_definition<const WIDTH: usize, const SIZE: usize, const MEMBERS: usize>(
    tokens: usize,
    heads: usize,
) -> Result<KernelDefinition, KernelError> {
    let queries = ArrayType::new_static(DataType::BF16, [tokens, heads * SIZE]);
    let keys = ArrayType::new_static(DataType::BF16, [tokens, heads / MEMBERS * SIZE]);
    let statistics = ArrayType::new_static(DataType::F32, [heads, tokens]);
    gradients::definition::<WIDTH, SIZE, MEMBERS>(
        &queries,
        &keys,
        &keys,
        &queries,
        &statistics,
        &statistics,
        &statistics,
        &ArrayType::new_static(DataType::U32, [tokens]),
        &ArrayType::new_static(DataType::F32, [tokens, heads * SIZE]),
    )
}

#[cfg(all(test, feature = "mosaic"))]
mod tests {
    use ryft::kernels::KernelCompiler;
    use ryft::mlir::{Context, Operation, WalkOrder, WalkResult};
    use ryft::mosaic::kernels::gpu::Launch;

    use super::*;

    #[test]
    fn test_gradients_definition() -> Result<(), Box<dyn Error>> {
        let target = Target::new(10, 0)?.with_maximum_shared_memory_bytes(227 * 1024)?;
        let (options, schedule) = configuration();
        for definition in
            [gradients_definition::<ROWS, 256, 2>(60032, 32)?, gradients_definition::<ROWS, 512, 8>(60032, 32)?]
        {
            let kernel = definition.verify_with_limit(0)?;
            Compiler.report(&kernel, &target, &options, &schedule).require_applied("collective_protocol")?;
            kernel.compile(&Compiler, &target, &options, &schedule)?;
        }
        Ok(())
    }

    #[test]
    fn test_gradients_definition_warp() -> Result<(), Box<dyn Error>> {
        let context = Context::new();
        let target = Target::new(10, 0)?.with_maximum_shared_memory_bytes(227 * 1024)?;
        let options = Options::default().with_launch(Launch::new(128)?).with_mma(Mma::Warp);
        let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::MIN);

        // Both long sequences require a static coverage proof. The 512-channel case only fits if the two loop
        // accumulators receive the matrix products without separate F32 scratch tiles.
        for definition in
            [gradients_definition::<16, 256, 2>(60032, 32)?, gradients_definition::<16, 512, 8>(60032, 32)?]
        {
            let kernel = definition.verify_with_limit(0)?;
            let module = Compiler.module(&context, &kernel, &target, &options, &schedule)?;
            assert!(module.verify()?);

            let mut products = 0;
            module.as_operation()?.walk(WalkOrder::PreOrder, |operation| {
                if operation.name().as_str() == Ok("llvm.call_intrinsic")
                    && operation.string_attribute("intrin").unwrap().string().as_str()
                        == Ok("llvm.nvvm.mma.m16n8k16.row.col.bf16")
                {
                    products += 1;
                }
                WalkResult::Advance
            });
            assert_eq!(products, 5);
        }
        Ok(())
    }
}
