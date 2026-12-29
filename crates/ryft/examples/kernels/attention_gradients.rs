//! Computes causal attention and its query, key and value gradients in the host interpreter.
//!
//! The example splits four tokens into two tiles. Each cell pairs a query tile with a key/value tile.
//! Causality excludes the top-right cell because tokens 0 and 1 cannot attend to tokens 2 and 3.
//!
//! ```text
//!                              Keys and Values
//!                           Tokens 0–1   Tokens 2–3
//!                          ┌───────────┬───────────┐
//!              Tokens 0–1  │ diagonal  │  skipped  │
//!     Queries              ├───────────┼───────────┤
//!              Tokens 2–3  │   full    │ diagonal  │
//!                          └───────────┴───────────┘
//! ```
//!
//! The forward pass reads across a row. Queries 2 and 3 attend to both key tiles. Inside each diagonal tile the mask
//! still excludes future tokens, so query 2 cannot attend to key 3.
//!
//! The backward pass reads down a column. Both query tiles contribute to the gradients of keys and values 0 and 1.
//! Only the second query tile contributes to those of keys and values 2 and 3. Each column also contributes to the
//! query gradients of the rows it visits. This traversal assumes each visible pair occurs once. An arbitrary visit list
//! could skip or repeat pairs.
//!
//! In a long sequence, the first column can keep one program busy long after the last column finishes. To share this
//! work, split each column into ranges of query tiles. Each program computes the key and value gradients for its range.
//! The caller adds those partial results before rounding.
//!
//! Each head has its own copy of this grid. The forward pass computes the softmax online and saves the maximum and
//! denominator for each query in contiguous rows indexed by head. The backward pass reads a whole tile of these
//! statistics at once.
//!
//! The pullback treats the final maximum as a constant. In exact arithmetic the common scale cancels in the quotient.
//! Rounding weights to `BF16` before rescaling can change the result. This example opts into that approximation.
//!
//! ```sh
//! cargo run -p ryft --no-default-features --example kernels_attention_gradients
//! ```

use std::error::Error;

use ryft::kernels::KernelOperation;
use ryft::{
    Array, ArrayElement, ArrayIrType, ArrayIrValue, ArrayType, ConvertElementType, DataType, Div, ProgramError,
    ProjectedValue, Reduce, ReductionKind, Reshape, StagingContext, Tracer, Transpose, Typed, ValueProjection,
    differentiate_at, kernel,
};

type Tile<C> = ProjectedValue<ArrayType, Tracer<C>>;

/// Inside a tile the backward pass puts keys on rows and queries on columns. The forward pass transposes this
/// mask to match the orientation of its scores.
#[kernel(inline)]
fn causal_mask<const WIDTH: usize>(query_tile: &Array, key_tile: &Array) -> Array {
    let query = iota::<u32>(WIDTH) + query_tile * scalar::<u32>(WIDTH);
    let key = iota::<u32>(WIDTH) + key_tile * scalar::<u32>(WIDTH);
    key.broadcast([WIDTH, WIDTH], [0]) <= query.broadcast([WIDTH, WIDTH], [1])
}

/// The forward pass uses a running maximum and the backward pass uses the final one.
#[kernel(inline)]
fn weights(scores: &Array, maximum: &Array, allowed: &Array) -> Array {
    select(allowed, (scores - maximum).exp(), 0.0)
}

/// Rescale both partial sums whenever a larger score changes a row's maximum.
#[kernel(
    inline(causal_mask, weights),
    grid(tile = queries.shape()[0] / WIDTH, head = queries.shape()[1] / CHANNELS),
    requires = queries.shape()[0] % WIDTH == 0 && queries.shape()[1] % CHANNELS == 0
        && keys.shape()[0] == queries.shape()[0] && keys.shape()[1] == queries.shape()[1]
        && values.shape()[0] == queries.shape()[0] && values.shape()[1] == queries.shape()[1],
)]
fn forward<const WIDTH: usize, const CHANNELS: usize>(
    #[input(data_type = BF16, rank = 2, block = [WIDTH, CHANNELS], index = [tile, head])] queries: &Array,
    #[input(data_type = BF16, rank = 2)] keys: &Array,
    #[input(data_type = BF16, rank = 2)] values: &Array,
    #[output(
        data_type = F32,
        shape = [queries.shape()[1] / CHANNELS, queries.shape()[0]],
        block = [1, WIDTH],
        index = [head, tile],
    )]
    maxima: &mut Array,
    #[output(
        data_type = F32,
        shape = [queries.shape()[0], queries.shape()[1]],
        block = [WIDTH, CHANNELS],
        index = [tile, head],
    )]
    numerators: &mut Array,
    #[output(
        data_type = F32,
        shape = [queries.shape()[1] / CHANNELS, queries.shape()[0]],
        block = [1, WIDTH],
        index = [head, tile],
    )]
    denominators: &mut Array,
) {
    let query = queries.load();
    let key_tiles = keys.tiles([WIDTH, CHANNELS]).pad(0.0);
    let value_tiles = values.tiles([WIDTH, CHANNELS]).pad(0.0);
    let query_tile = tile as u32;
    let count = query_tile + 1u32;

    let mut maximum = full::<f32>([WIDTH, 1], -3.4028235e38);
    let mut numerator = zeros::<f32>([WIDTH, CHANNELS]);
    let mut denominator = zeros::<f32>([WIDTH, 1]);
    let mut visit = 0u32;

    #[bound(keys.shape()[0] / WIDTH)]
    while visit < count {
        let key = key_tiles.load([visit, head as u32]);
        let value = value_tiles.load([visit, head as u32]);
        let allowed = causal_mask::<WIDTH>(query_tile, visit).transpose([1, 0]);
        let scores = select(allowed, query.dot::<f32>(key.transpose([1, 0])), -3.4028235e38);
        let next = maximum.maximum(scores.max_keep_dims([1]));
        let decay = (maximum - next).exp();
        let weight = weights(scores, next, allowed);

        numerator = numerator * decay + (weight as bf16).dot::<f32>(value);
        denominator = denominator * decay + weight.sum_keep_dims([1]);
        maximum = next;
        visit += 1u32;
    }

    maxima.store(maximum.reshape([1, WIDTH]));
    numerators.store(numerator);
    denominators.store(denominator.reshape([1, WIDTH]));
}

/// One tile's contributions to the sums in the final scale. Put keys on the row axis so the pullback can
/// reuse the same rows for both the key gradient and the query gradient.
#[kernel(inline(weights))]
fn contribution(
    #[input(data_type = BF16, rank = 2)] queries: &Array,
    #[input(data_type = BF16, rank = 2)] keys: &Array,
    #[input(data_type = BF16, rank = 2)] values: &Array,
    #[input(data_type = F32, rank = 2)] maxima: &Array,
    #[input(data_type = Boolean, rank = 2)] mask: &Array,
    #[output(data_type = BF16, shape = [queries.shape()[0], queries.shape()[1]])] numerator: &mut Array,
    #[output(data_type = F32, shape = [1, queries.shape()[0]])] denominator: &mut Array,
) {
    let allowed = mask.load();
    let product = keys.load().dot::<f32>(queries.load(), contracting = ([1], [1]), cotangent = bf16);
    let scores = select(allowed, product, -3.4028235e38);
    let weight = weights(scores, maxima.load(), allowed);
    let weighted = (weight as bf16).dot::<f32>(values.load(), contracting = ([0], [0]), cotangent = bf16);

    // The BF16 result lets the pullback take the rounded seed directly. The forward sums the F32 contributions.
    numerator.store(weighted as bf16);
    denominator.store(weight.sum_keep_dims([0]));
}

/// This runs once while tracing the loop body. Each iteration evaluates the inlined operations on its own tiles.
fn gradients<C>(
    query: &Tile<C>,
    key: &Tile<C>,
    value: &Tile<C>,
    maximum: &Tile<C>,
    mask: &Tile<C>,
    numerator_cotangent: &Tile<C>,
    denominator_cotangent: &Tile<C>,
) -> Result<(Tile<C>, Tile<C>, Tile<C>), ProgramError>
where
    C: StagingContext<Type = ArrayIrType, Constant = ArrayIrValue<Array>, Operation = KernelOperation>,
{
    let definition =
        contribution::definition(&query.r#type(), &key.r#type(), &value.r#type(), &maximum.r#type(), &mask.r#type())
            .map_err(ProgramError::custom)?;

    // Differentiate both outputs with respect to the queries, keys and values. The shift is constant.
    let verified = definition.verify().map_err(ProgramError::custom)?;
    let pullback = verified.pullback(&[0, 1, 2], &[0, 1]).map_err(ProgramError::custom)?;
    let inputs =
        [query, key, value, maximum, mask, numerator_cotangent, denominator_cotangent].map(|tile| tile.value().clone());
    let outputs = pullback.inline_for_accumulation(query.value().context(), &inputs)?;
    let [query, key, value] = outputs.try_into().unwrap_or_else(|_| unreachable!());

    Ok((query.into_projected()?, key.into_projected()?, value.into_projected()?))
}

/// A program owns one column of the diagram within one range of query tiles. With one range it can store the
/// final gradients in `BF16`. With several ranges, use `F32` for the partial sums.
#[kernel(
    inline(causal_mask),
    grid(tile = keys.shape()[0] / WIDTH, head = keys.shape()[1] / CHANNELS, part = PARTS),
    requires = PARTS > 0 && keys.shape()[0] % (PARTS * WIDTH) == 0 && keys.shape()[1] % CHANNELS == 0
        && queries.shape()[0] == keys.shape()[0] && queries.shape()[1] == keys.shape()[1]
        && values.shape()[0] == keys.shape()[0] && values.shape()[1] == keys.shape()[1]
        && maxima.shape()[0] == keys.shape()[1] / CHANNELS && maxima.shape()[1] == queries.shape()[0]
        && numerator_cotangents.shape()[0] == queries.shape()[0] && numerator_cotangents.shape()[1] == keys.shape()[1]
        && denominator_cotangents.shape()[0] == maxima.shape()[0]
        && denominator_cotangents.shape()[1] == maxima.shape()[1]
        && query_gradients.shape()[0] == queries.shape()[0] && query_gradients.shape()[1] == keys.shape()[1],
)]
fn backward<T: ArrayElement, const WIDTH: usize, const CHANNELS: usize, const PARTS: usize>(
    #[input(data_type = BF16, rank = 2)] queries: &Array,
    #[input(data_type = BF16, rank = 2, block = [WIDTH, CHANNELS], index = [tile, head])] keys: &Array,
    #[input(data_type = BF16, rank = 2, block = [WIDTH, CHANNELS], index = [tile, head])] values: &Array,
    #[input(data_type = F32, rank = 2)] maxima: &Array,
    #[input(data_type = BF16, rank = 2)] numerator_cotangents: &Array,
    #[input(data_type = F32, rank = 2)] denominator_cotangents: &Array,
    #[inout(data_type = F32, rank = 2)] query_gradients: &mut Array,
    #[output(
        data_type = T,
        shape = [PARTS * keys.shape()[0], keys.shape()[1]],
        block = [WIDTH, CHANNELS],
        index = [part * (keys.shape()[0] / WIDTH) + tile, head],
    )]
    key_gradients: &mut Array,
    #[output(
        data_type = T,
        shape = [PARTS * keys.shape()[0], keys.shape()[1]],
        block = [WIDTH, CHANNELS],
        index = [part * (keys.shape()[0] / WIDTH) + tile, head],
    )]
    value_gradients: &mut Array,
) {
    let key = keys.load();
    let value = values.load();
    let query_tiles = queries.tiles([WIDTH, CHANNELS]).pad(0.0);
    let maximum_tiles = maxima.tiles([1, WIDTH]).pad(0.0);
    let numerator_tiles = numerator_cotangents.tiles([WIDTH, CHANNELS]).pad(0.0);
    let denominator_tiles = denominator_cotangents.tiles([1, WIDTH]).pad(0.0);
    let updates = query_gradients.tiles([WIDTH, CHANNELS]);

    let mut key_gradient = zeros::<f32>([WIDTH, CHANNELS]);
    let mut value_gradient = zeros::<f32>([WIDTH, CHANNELS]);
    let key_tile = tile as u32;
    let query_head = head as u32;

    // Intersect this range with the causal suffix of the column. A range above the diagonal contributes zeros.
    let tiles = scalar::<u32>(queries.shape()[0] / WIDTH);
    let span = scalar::<u32>(queries.shape()[0] / WIDTH / PARTS);
    let first = (part as u32) * span;
    let start = key_tile.maximum(first).minimum(tiles);
    let stop = (first + span).maximum(start).minimum(tiles);
    let count = stop - start;

    let mut visit = 0u32;
    #[bound(queries.shape()[0] / WIDTH / PARTS)]
    while visit < count {
        let query_tile = start + visit;
        let query = query_tiles.load([query_tile, query_head]);
        let maximum = maximum_tiles.load([query_head, query_tile]);
        let numerator_cotangent = numerator_tiles.load([query_tile, query_head]);
        let denominator_cotangent = denominator_tiles.load([query_head, query_tile]);
        let mask = causal_mask::<WIDTH>(query_tile, key_tile);

        let (dq, dk, dv) = gradients(query, key, value, maximum, mask, numerator_cotangent, denominator_cotangent);
        key_gradient += dk;
        value_gradient += dv;
        updates.reduce_sum([query_tile, query_head], dq);
        visit += 1u32;
    }

    #[specialize]
    if PARTS == 1 {
        key_gradients.store(key_gradient as bf16);
        value_gradients.store(value_gradient as bf16);
    } else {
        key_gradients.store(key_gradient);
        value_gradients.store(value_gradient);
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    // The third query finds its largest score in the second tile. Its earlier contributions underflow when
    // rescaled. Every other query averages the values in its prefix.
    let queries =
        Array::matrix(4, 2, vec![1f32, 0., 1., 0., 1., -128., 1., 0.])?.convert_element_type(DataType::BF16)?;
    let keys = Array::matrix(4, 2, vec![0f32, 0., 0., 1., 0., -1., 0., 1.])?.convert_element_type(DataType::BF16)?;
    let values = Array::matrix(4, 2, vec![1f32, 0., 3., 0., 3., 0., 1., 0.])?.convert_element_type(DataType::BF16)?;
    let (maxima, numerators, denominators) = forward::<2, 2, _>(&queries, &keys, &values)?;

    // The example has one head with two channels. Transpose the denominator inside the differentiated function
    // so the pullback returns its cotangent in the same [heads, tokens] layout that the backward pass reads.
    let (output, pullback) = differentiate_at((numerators, denominators)).vjp(|(numerator, denominator)| {
        let rows = numerator.reshape([4, 1, 2])?;
        let divisor = denominator.transpose([1, 0])?.reshape([4, 1, 1])?;
        rows.div(&divisor)?.convert_element_type(DataType::BF16)?.reshape([4, 2])
    })?;
    let cotangent =
        Array::matrix(4, 2, vec![1f32, 0., 1., 0., 0., 0., 1., 0.])?.convert_element_type(DataType::BF16)?;
    let (numerator_cotangent, denominator_cotangent) = pullback.apply_materialized(cotangent)?;

    // Each tile uses the numerator cotangent for a BF16 product. Keep the denominator cotangent in F32.
    let weighted = numerator_cotangent.convert_element_type(DataType::BF16)?;
    let initial = Array::matrix(4, 2, vec![0f32; 8])?;

    // Use two ranges even in this small example to exercise the empty range above the diagonal.
    let (query, keys, values) =
        backward::<f32, 2, 2, 2, _>(&queries, &keys, &values, &maxima, &weighted, &denominator_cotangent, &initial)?;

    // Each range contributes one matrix. The query gradients were already summed across columns in the kernel.
    let sum = |partials: Array| {
        partials.reshape([2, 4, 2])?.reduce(&[0], ReductionKind::Sum)?.convert_element_type(DataType::BF16)
    };
    let key = sum(keys)?;
    let value = sum(values)?;
    let query = query.convert_element_type(DataType::BF16)?;

    // The first, second and fourth prefixes contribute 1, 1/2 and 1/4 to each visible value, respectively.
    assert_eq!(output.convert_element_type(DataType::F32)?.elements::<f32>()?, [1., 0., 2., 0., 3., 0., 2., 0.]);
    assert_eq!(query.convert_element_type(DataType::F32)?.elements::<f32>()?, [0., 0., 0., 0.5, 0., 0., 0., -0.25]);
    assert_eq!(key.convert_element_type(DataType::F32)?.elements::<f32>()?, [-0.75, 0., 0.75, 0., 0.25, 0., -0.25, 0.]);
    assert_eq!(value.convert_element_type(DataType::F32)?.elements::<f32>()?, [1.75, 0., 0.75, 0., 0.25, 0., 0.25, 0.]);
    println!("{output}");

    Ok(())
}

#[cfg(all(test, feature = "mosaic"))]
mod tests {
    use std::num::NonZeroUsize;

    use ryft::bf16;
    use ryft::kernels::{KernelCompiler, KernelSchedule};
    use ryft::mosaic::kernels::gpu::{Compiler, LoopSchedule, Mma, Options, ProductSchedule, Target};

    use super::*;

    #[test]
    fn test_backward_definition() -> Result<(), Box<dyn Error>> {
        let matrix = ArrayType::new_static(DataType::BF16, [1024, 512]);
        let row = ArrayType::new_static(DataType::F32, [2, 1024]);
        let gradient = matrix.clone().with_data_type(DataType::F32);

        // Require all five derived products to share the two-block loop, including the bulk reduction of dQ.
        let target = Target::new(10, 0)?.with_maximum_shared_memory_bytes(227 * 1024)?;
        let options = Options::default()
            .with_mma(Mma::Tmem)
            .with_loop_schedule(LoopSchedule::Products(ProductSchedule::SplitProducts));
        let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(2).unwrap());
        for definition in [
            backward::definition::<bf16, 128, 256, 1>(&matrix, &matrix, &matrix, &row, &matrix, &row, &gradient)?,
            backward::definition::<f32, 128, 256, 2>(&matrix, &matrix, &matrix, &row, &matrix, &row, &gradient)?,
        ] {
            let kernel = definition.verify()?;
            Compiler.report(&kernel, &target, &options, &schedule).require_applied("split_product_protocol")?;
            kernel.compile(&Compiler, &target, &options, &schedule)?;
        }

        Ok(())
    }
}
