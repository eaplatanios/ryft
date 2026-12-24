//! Pack and project grouped `NVFP4` inputs in expert order so the rows of each expert are contiguous across tiles.

use ryft_core::{
    Abs, ArrayType, Nvfp4GlobalScaling, Nvfp4ScaleSelection,
    ProgramError, ProjectedValue, Reduce, Reshape, Slice, Transpose, Typed, Value,
};
use ryft_kernels::KernelCallContext;
use ryft_macros::kernel;
use ryft_mosaic::kernels::gpu::{
    GpuOperation, nvfp4_quantize, nvfp4_quantize_with_maximum, tmem_scaled_matmul,
};

/// Number of output channels and activation rows in a complete output tile.
pub(super) const SIZE: usize = 128;

/// Number of rows packed by the four computation warps.
const ROWS_PER_BLOCK: usize = 4;

/// Number of weight tiles sharing the same expert maximum.
const ROW_TILES: usize = SIZE / ROWS_PER_BLOCK;

type Operand<V> = ProjectedValue<ArrayType, V>;

/// Packs both operands in expert order. The backward pass needs just the elements, block scales and outer scales.
pub(super) fn pack<V>(input: &Operand<V>, weights: &Operand<V>, parallel: bool) -> Result<[Operand<V>; 6], ProgramError>
where
    V: Value<Domain: KernelCallContext<GpuOperation>>,
    Operand<V>: Abs + Reduce + Reshape + Slice + Transpose,
{
    let shape = input.r#type().static_dimensions().unwrap();
    let (tokens, experts, width) = (shape[0], shape[1], shape[2]);
    let context = input.value().domain();

    let left = input.transpose([1, 0, 2])?.reshape([experts * tokens, width])?;
    let right = weights.reshape([experts * SIZE, width])?;
    let activations = pack_activations::definition(&left.r#type()).map_err(ProgramError::custom)?;
    let mut packed = context.call_projected_kernel(&activations, &[left])?;

    if parallel {
        let maxima = weights.abs()?.reduce_max(&[1, 2])?.reshape([experts, 1])?;
        let definition =
            pack_weight_tiles::definition(&right.r#type(), &maxima.r#type()).map_err(ProgramError::custom)?;
        let mut encoded = context.call_projected_kernel(&definition, &[right, maxima])?;

        // Every tile of an expert computes the same outer scale. Keep just the first copy.
        let outer = encoded.last_mut().unwrap();
        *outer = outer.slice_axis(0, 0, experts * ROW_TILES, ROW_TILES)?;
        packed.extend(encoded);
    } else {
        let definition = pack_weights::definition(&right.r#type()).map_err(ProgramError::custom)?;
        packed.extend(context.call_projected_kernel(&definition, &[right])?);
    }

    Ok(packed.try_into().unwrap())
}

/// Projects packed inputs in expert order and restores the token-major layout.
pub(super) fn project<const COLUMNS: usize, V>(packed: &[Operand<V>; 6]) -> Result<Operand<V>, ProgramError>
where
    V: Value<Domain: KernelCallContext<GpuOperation>>,
    Operand<V>: Reshape + Transpose,
{
    let [input, blocks, rows, weights, scales, factors] = packed;
    let experts = factors.r#type().static_dimensions().unwrap()[0];
    let tokens = input.r#type().static_dimensions().unwrap()[0] / experts;
    let definition = project_tile::definition::<COLUMNS>(
        &input.r#type(),
        &blocks.r#type(),
        &rows.r#type(),
        &weights.r#type(),
        &scales.r#type(),
        &factors.r#type(),
    )
    .map_err(ProgramError::custom)?;
    let output = input.value().domain().call_projected_kernel(&definition, packed)?.remove(0);
    output.reshape([experts, tokens, SIZE])?.transpose([1, 0, 2])
}

/// Each warp packs one token with its own outer scale.
#[kernel(crate = "ryft_kernels", extension = GpuOperation, grid(tile = input.shape()[0] / ROWS_PER_BLOCK))]
fn pack_activations(
    #[input(data_type = F32, rank = 2, block = [ROWS_PER_BLOCK, input.shape()[1]], index = [tile, 0])] input: &Array,
    #[output(
        data_type = U8, shape = [input.shape()[0], input.shape()[1] / 2],
        block = [ROWS_PER_BLOCK, input.shape()[1] / 2], index = [tile, 0],
    )]
    elements: &mut Array,
    #[output(
        data_type = F8E4M3FN, shape = [input.shape()[0], input.shape()[1] / 16],
        block = [ROWS_PER_BLOCK, input.shape()[1] / 16], index = [tile, 0],
    )]
    scales: &mut Array,
    #[output(data_type = F32, shape = [input.shape()[0], 1], block = [ROWS_PER_BLOCK, 1], index = [tile, 0])]
    outer: &mut Array,
) {
    let (packed, blocks, tokens) =
        nvfp4_quantize(input.load(), Nvfp4GlobalScaling::PerSlice, Nvfp4ScaleSelection::FourOverSix);
    elements.store(packed);
    scales.store(blocks);
    outer.store(tokens);
}

/// An expert's weights share an outer scale across all rows.
#[kernel(crate = "ryft_kernels", extension = GpuOperation, grid(expert = weights.shape()[0] / SIZE))]
fn pack_weights(
    #[input(data_type = F32, rank = 2, block = [SIZE, weights.shape()[1]], index = [expert, 0])] weights: &Array,
    #[output(
        data_type = U8, shape = [weights.shape()[0], weights.shape()[1] / 2],
        block = [SIZE, weights.shape()[1] / 2], index = [expert, 0],
    )]
    elements: &mut Array,
    #[output(
        data_type = F8E4M3FN, shape = [weights.shape()[0], weights.shape()[1] / 16],
        block = [SIZE, weights.shape()[1] / 16], index = [expert, 0],
    )]
    scales: &mut Array,
    #[output(data_type = F32, shape = [weights.shape()[0] / SIZE, 1], block = [1, 1], index = [expert, 0])]
    outer: &mut Array,
) {
    let (packed, blocks, global) =
        nvfp4_quantize(weights.load(), Nvfp4GlobalScaling::PerGroup, Nvfp4ScaleSelection::FourOverSix);
    elements.store(packed);
    scales.store(blocks);
    outer.store(global);
}

/// All tiles of an expert use its maximum absolute weight, including tiles that do not contain it.
#[kernel(crate = "ryft_kernels", extension = GpuOperation, grid(tile = weights.shape()[0] / ROWS_PER_BLOCK))]
fn pack_weight_tiles(
    #[input(data_type = F32, rank = 2, block = [ROWS_PER_BLOCK, weights.shape()[1]], index = [tile, 0])]
    weights: &Array,
    #[input(data_type = F32, rank = 2, block = [1, 1], index = [tile / ROW_TILES, 0])] maxima: &Array,
    #[output(
        data_type = U8, shape = [weights.shape()[0], weights.shape()[1] / 2],
        block = [ROWS_PER_BLOCK, weights.shape()[1] / 2], index = [tile, 0],
    )]
    elements: &mut Array,
    #[output(
        data_type = F8E4M3FN, shape = [weights.shape()[0], weights.shape()[1] / 16],
        block = [ROWS_PER_BLOCK, weights.shape()[1] / 16], index = [tile, 0],
    )]
    scales: &mut Array,
    #[output(data_type = F32, shape = [weights.shape()[0] / ROWS_PER_BLOCK, 1], block = [1, 1], index = [tile, 0])]
    outer: &mut Array,
) {
    let (packed, blocks, global) =
        nvfp4_quantize_with_maximum(weights.load(), maxima.load(), Nvfp4ScaleSelection::FourOverSix);
    elements.store(packed);
    scales.store(blocks);
    outer.store(global);
}

/// Each expert contributes one weight tile per column and one or two activation tiles. The ratio of activation
/// rows to weight rows identifies the number of activation tiles sharing each expert's weights. Apply the outer
/// factors in the same order as the model, after the complete contraction.
#[kernel(
    crate = "ryft_kernels",
    extension = GpuOperation,
    grid(tile = left.shape()[0] / SIZE, column = SIZE / COLUMNS),
)]
fn project_tile<const COLUMNS: usize>(
    #[input(data_type = U8, rank = 2, block = [SIZE, left.shape()[1]], index = [tile, 0])] left: &Array,
    #[input(data_type = F8E4M3FN, rank = 2, block = [SIZE, left_scales.shape()[1]], index = [tile, 0])]
    left_scales: &Array,
    #[input(data_type = F32, rank = 2, block = [SIZE, 1], index = [tile, 0])] left_outer: &Array,
    #[input(
        data_type = U8, rank = 2, block = [COLUMNS, right.shape()[1]],
        index = [(tile / (left.shape()[0] / right.shape()[0])) * (SIZE / COLUMNS) + column, 0],
    )]
    right: &Array,
    #[input(
        data_type = F8E4M3FN, rank = 2, block = [COLUMNS, right_scales.shape()[1]],
        index = [(tile / (left.shape()[0] / right.shape()[0])) * (SIZE / COLUMNS) + column, 0],
    )]
    right_scales: &Array,
    #[input(data_type = F32, rank = 2, block = [1, 1], index = [tile / (left.shape()[0] / right.shape()[0]), 0])]
    right_outer: &Array,
    #[output(data_type = F32, shape = [left.shape()[0], SIZE], block = [SIZE, COLUMNS], index = [tile, column])]
    output: &mut Array,
) {
    let product = tmem_scaled_matmul(left.load(), right.load(), left_scales.load(), right_scales.load());
    output.store(product * left_outer.load() * right_outer.load());
}
