//! Computes causal attention and its query, key and value gradients in the host interpreter.
//!
//! The example splits four tokens into two ranges. Each cell pairs a range of queries with a range of keys and values.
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
//! Read across a row for the forward pass. Queries 2 and 3 can attend to every key in the first range. On the
//! diagonal the mask still excludes future tokens, so query 2 cannot attend to key 3.
//!
//! Each forward program handles one cell. It visits one key at a time in this example, keeping a running maximum
//! and two sums per query. To combine the cells of a row, `merge` rescales both sums to the largest maximum in
//! that row before adding them. A skipped cell contributes zeros.
//!
//! Read down a column for the backward pass. Both query ranges contribute to the gradients of keys and values
//! 0 and 1. Only the second range contributes to those of keys and values 2 and 3. Each visit also contributes to
//! the query gradients of its row. This traversal assumes each visible pair occurs once.
//!
//! Early columns have more work than later ones. Splitting a column across programs lets them process different
//! query ranges in parallel. Each program sums the contributions of all query heads sharing a key/value head.
//! The caller adds the partial gradients in `F32` before rounding. For short sequences, one program per column
//! can store the final gradients directly.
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
    Array, ArrayElement, ArrayIrType, ArrayIrValue, ArrayType, ConvertElementType, DataType, Div, Exp, Mul,
    ProgramError, ProjectedValue, Reduce, ReductionKind, Reshape, StagingContext, Sub, Tracer, Transpose, Typed,
    ValueProjection, differentiate_at, kernel,
};

type Tile<C> = ProjectedValue<ArrayType, Tracer<C>>;

/// Compute the partial softmax sums for one query tile and one range of key tiles.
///
/// Each key/value head serves `MEMBERS` consecutive query heads. The outer grid axis groups programs that
/// read the same keys and values across query tiles. Each head stores its row statistics contiguously by
/// token so the backward pass can load them without a transpose.
#[kernel(
    grid(
        group = keys.shape()[1] / CHANNELS,
        tile = queries.shape()[0] / QUERIES,
        member = MEMBERS,
        part = PARTS,
    ),
    requires = PARTS > 0 && MEMBERS > 0 && QUERIES % KEYS == 0
        && queries.shape()[0] % QUERIES == 0 && keys.shape()[0] % (KEYS * PARTS) == 0
        && keys.shape()[1] % CHANNELS == 0
        && keys.shape()[0] == queries.shape()[0] && keys.shape()[1] * MEMBERS == queries.shape()[1]
        && values.shape()[0] == queries.shape()[0] && values.shape()[1] == keys.shape()[1],
)]
fn forward<const QUERIES: usize, const KEYS: usize, const CHANNELS: usize, const MEMBERS: usize, const PARTS: usize>(
    #[input(data_type = BF16, rank = 2, block = [QUERIES, CHANNELS], index = [tile, group * MEMBERS + member])]
    queries: &Array,
    #[input(data_type = BF16, rank = 2)] keys: &Array,
    #[input(data_type = BF16, rank = 2)] values: &Array,
    #[output(
        data_type = F32,
        shape = [PARTS * (queries.shape()[1] / CHANNELS), queries.shape()[0]],
        block = [1, QUERIES],
        index = [part * (queries.shape()[1] / CHANNELS) + group * MEMBERS + member, tile],
    )]
    maxima: &mut Array,
    #[output(
        data_type = F32,
        shape = [PARTS * queries.shape()[0], queries.shape()[1]],
        block = [QUERIES, CHANNELS],
        index = [part * (queries.shape()[0] / QUERIES) + tile, group * MEMBERS + member],
    )]
    numerators: &mut Array,
    #[output(
        data_type = F32,
        shape = [PARTS * (queries.shape()[1] / CHANNELS), queries.shape()[0]],
        block = [1, QUERIES],
        index = [part * (queries.shape()[1] / CHANNELS) + group * MEMBERS + member, tile],
    )]
    denominators: &mut Array,
) {
    let query = queries.load();
    let key_tiles = keys.tiles([KEYS, CHANNELS]).pad(0.0);
    let value_tiles = values.tiles([KEYS, CHANNELS]).pad(0.0);
    let query_tile = tile as u32;

    // Stop at the end of this range or the last key tile that any query in the program can see.
    let span = scalar::<u32>(keys.shape()[0] / KEYS / PARTS);
    let first = (part as u32) * span;
    let stop = (query_tile + 1u32) * scalar::<u32>(QUERIES / KEYS);
    let count = stop.minimum(first + span).maximum(first) - first;

    let mut maximum = full::<f32>([QUERIES, 1], -3.4028235e38);
    let mut numerator = zeros::<f32>([QUERIES, CHANNELS]);
    let mut denominator = zeros::<f32>([QUERIES, 1]);
    let mut visit = 0u32;

    #[bound(keys.shape()[0] / KEYS / PARTS)]
    while visit < count {
        let key_tile = first + visit;
        let key = key_tiles.load([key_tile, group as u32]);
        let value = value_tiles.load([key_tile, group as u32]);
        let rows = iota::<u32>(QUERIES) + query_tile * scalar::<u32>(QUERIES);
        let columns = iota::<u32>(KEYS) + key_tile * scalar::<u32>(KEYS);
        let allowed = columns.broadcast([QUERIES, KEYS], [1]) <= rows.broadcast([QUERIES, KEYS], [0]);
        let scores = select(allowed, query.dot::<f32>(key.transpose([1, 0])), -3.4028235e38);
        let next = maximum.maximum(scores.max_keep_dims([1]));
        let decay = (maximum - next).exp();
        let weight = select(allowed, (scores - next).exp(), 0.0);

        numerator = numerator * decay + (weight as bf16).dot::<f32>(value);
        denominator = denominator * decay + weight.sum_keep_dims([1]);
        maximum = next;
        visit += 1u32;
    }

    maxima.store(maximum.reshape([1, QUERIES]));
    numerators.store(numerator);
    denominators.store(denominator.reshape([1, QUERIES]));
}

/// Combine partial sums in the scale of the largest score for each query. An empty range has zero sums.
/// The numerator has one entry per channel, while the maximum and denominator have one entry per head and token.
fn merge<V>(
    maxima: &V,
    numerators: &V,
    denominators: &V,
    parts: usize,
    [tokens, heads, channels]: [usize; 3],
) -> Result<(V, V, V), ProgramError>
where
    V: Exp + Mul + Reduce + Reshape + Sub + Transpose,
{
    let maxima = maxima.reshape([parts, heads, tokens])?;
    let maximum = maxima.max(&[0])?;
    let factors = maxima.sub(&maximum.reshape([1, heads, tokens])?)?.exp()?;
    let denominator = denominators.reshape([parts, heads, tokens])?.mul(&factors)?.sum(&[0])?;

    let factors = factors.transpose([0, 2, 1])?.reshape([parts, tokens, heads, 1])?;
    let rows = numerators.reshape([parts, tokens, heads, channels])?;
    let numerator = rows.mul(&factors)?.sum(&[0])?.reshape([tokens, heads * channels])?;

    Ok((maximum, numerator, denominator))
}

/// One tile's contributions to the sums in the final scale. Put keys on the row axis so the pullback can
/// reuse the same rows for both the key gradient and the query gradient.
#[kernel]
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

    // Mask after subtracting the saved maximum so one selection suffices even for a very negative maximum.
    let weight = select(allowed, product - maxima.load(), -3.4028235e38).exp();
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

/// Compute the gradients of one key/value tile over a range of queries. Set `T` to `bf16` for a single range
/// or `f32` for partial sums. `MEMBERS` must be a power of two so a bit mask selects the head within each group.
#[kernel(
    grid(group = keys.shape()[1] / CHANNELS, tile = keys.shape()[0] / WIDTH, part = PARTS),
    requires = (MEMBERS == 1 || MEMBERS == 2 || MEMBERS == 4 || MEMBERS == 8)
        && PARTS > 0 && keys.shape()[0] % (PARTS * WIDTH) == 0 && keys.shape()[1] % CHANNELS == 0
        && queries.shape()[0] == keys.shape()[0] && queries.shape()[1] == keys.shape()[1] * MEMBERS
        && values.shape()[0] == keys.shape()[0] && values.shape()[1] == keys.shape()[1]
        && maxima.shape()[0] == queries.shape()[1] / CHANNELS && maxima.shape()[1] == queries.shape()[0]
        && numerator_cotangents.shape()[0] == queries.shape()[0]
        && numerator_cotangents.shape()[1] == queries.shape()[1]
        && denominator_cotangents.shape()[0] == maxima.shape()[0]
        && denominator_cotangents.shape()[1] == maxima.shape()[1]
        && query_gradients.shape()[0] == queries.shape()[0] && query_gradients.shape()[1] == queries.shape()[1],
)]
fn backward<T: ArrayElement, const WIDTH: usize, const CHANNELS: usize, const MEMBERS: usize, const PARTS: usize>(
    #[input(data_type = BF16, rank = 2)] queries: &Array,
    #[input(data_type = BF16, rank = 2, block = [WIDTH, CHANNELS], index = [tile, group])] keys: &Array,
    #[input(data_type = BF16, rank = 2, block = [WIDTH, CHANNELS], index = [tile, group])] values: &Array,
    #[input(data_type = F32, rank = 2)] maxima: &Array,
    #[input(data_type = BF16, rank = 2)] numerator_cotangents: &Array,
    #[input(data_type = F32, rank = 2)] denominator_cotangents: &Array,
    #[inout(data_type = F32, rank = 2)] query_gradients: &mut Array,
    #[output(
        data_type = T,
        shape = [PARTS * keys.shape()[0], keys.shape()[1]],
        block = [WIDTH, CHANNELS],
        index = [part * (keys.shape()[0] / WIDTH) + tile, group],
    )]
    key_gradients: &mut Array,
    #[output(
        data_type = T,
        shape = [PARTS * keys.shape()[0], keys.shape()[1]],
        block = [WIDTH, CHANNELS],
        index = [part * (keys.shape()[0] / WIDTH) + tile, group],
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
    let first_head = (group as u32) * scalar::<u32>(MEMBERS);

    // Intersect this range with the causal suffix of the column. A range above the diagonal contributes zeros.
    let tiles = scalar::<u32>(queries.shape()[0] / WIDTH);
    let span = scalar::<u32>(queries.shape()[0] / WIDTH / PARTS);
    let first = (part as u32) * span;
    let start = key_tile.maximum(first).minimum(tiles);
    let stop = (first + span).maximum(start).minimum(tiles);
    let count = (stop - start) * scalar::<u32>(MEMBERS);

    let mut visit = 0u32;
    #[bound(queries.shape()[0] / WIDTH / PARTS * MEMBERS)]
    while visit < count {
        // Consecutive visits reuse the same keys and values across the query heads in this group.
        let query_tile = start + visit / scalar::<u32>(MEMBERS);
        let query_head = first_head + (visit & scalar::<u32>(MEMBERS - 1));
        let query = query_tiles.load([query_tile, query_head]);
        let maximum = maximum_tiles.load([query_head, query_tile]);
        let numerator_cotangent = numerator_tiles.load([query_tile, query_head]);
        let denominator_cotangent = denominator_tiles.load([query_head, query_tile]);

        // The backward pass puts the keys on rows so both products can reuse the same scores.
        let rows = iota::<u32>(WIDTH) + key_tile * scalar::<u32>(WIDTH);
        let columns = iota::<u32>(WIDTH) + query_tile * scalar::<u32>(WIDTH);
        let mask = rows.broadcast([WIDTH, WIDTH], [0]) <= columns.broadcast([WIDTH, WIDTH], [1]);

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
    // The third query finds its largest score in the second range. Its earlier contributions underflow when
    // rescaled. Every other query averages the values in its prefix.
    let queries =
        Array::matrix(4, 2, vec![1f32, 0., 1., 0., 1., -128., 1., 0.])?.convert_element_type(DataType::BF16)?;
    let keys = Array::matrix(4, 2, vec![0f32, 0., 0., 1., 0., -1., 0., 1.])?.convert_element_type(DataType::BF16)?;
    let values = Array::matrix(4, 2, vec![1f32, 0., 3., 0., 3., 0., 1., 0.])?.convert_element_type(DataType::BF16)?;

    let (maxima, numerators, denominators) = forward::<2, 1, 2, 1, 2, _>(&queries, &keys, &values)?;
    let (maxima, numerators, denominators) = merge(&maxima, &numerators, &denominators, 2, [4, 1, 2])?;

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
        backward::<f32, 2, 2, 1, 2, _>(&queries, &keys, &values, &maxima, &weighted, &denominator_cotangent, &initial)?;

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

#[cfg(test)]
mod tests {
    #[cfg(feature = "mosaic")]
    use std::num::NonZeroUsize;

    use ryft::bf16;
    #[cfg(feature = "mosaic")]
    use ryft::kernels::{KernelCompiler, KernelSchedule};
    #[cfg(feature = "mosaic")]
    use ryft::mosaic::kernels::gpu::{Compiler, Launch, LoopSchedule, Mma, Options, ProductSchedule, Target};

    use super::*;

    #[cfg(feature = "mosaic")]
    #[test]
    fn test_forward_definition() -> Result<(), Box<dyn Error>> {
        let queries = ArrayType::new_static(DataType::BF16, [1024, 1024]);
        let shared = ArrayType::new_static(DataType::BF16, [1024, 512]);
        let definition = forward::definition::<128, 64, 256, 2, 2>(&queries, &shared, &shared)?;

        // The two ranges must both fit the same three-stage pipeline, including a range with no visible keys.
        let target = Target::new(10, 0)?.with_maximum_shared_memory_bytes(227 * 1024)?;
        let options = Options::default().with_mma(Mma::Tmem).with_launch(Launch::new(192)?);
        let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(3).unwrap());
        let kernel = definition.verify()?;
        Compiler.report(&kernel, &target, &options, &schedule).require_applied("product_pipeline")?;
        kernel.compile(&Compiler, &target, &options, &schedule)?;

        Ok(())
    }

    #[test]
    fn test_backward_grouped_query_heads() -> Result<(), Box<dyn Error>> {
        let queries = Array::matrix(2, 4, vec![1f32; 8])?.convert_element_type(DataType::BF16)?;
        let keys = Array::matrix(2, 2, vec![0f32; 4])?.convert_element_type(DataType::BF16)?;
        let values = Array::matrix(2, 2, vec![2f32, 3., 4., 7.])?.convert_element_type(DataType::BF16)?;
        let (maxima, numerators, denominators) = forward::<2, 1, 1, 2, 2, _>(&queries, &keys, &values)?;
        let (maxima, numerators, _) = merge(&maxima, &numerators, &denominators, 2, [2, 4, 1])?;
        assert_eq!(numerators.elements::<f32>()?, [2., 2., 3., 3., 6., 6., 10., 10.]);

        // Only the second token contributes. Both keys are visible and the scores are zero, so the two
        // query heads in each group contribute 1 + 2 and 4 + 8 to the respective value gradients.
        let weighted =
            Array::matrix(2, 4, vec![0f32, 0., 0., 0., 1., 2., 4., 8.])?.convert_element_type(DataType::BF16)?;
        let scale = Array::matrix(4, 2, vec![0f32; 8])?;
        let initial = Array::matrix(2, 4, vec![0f32; 8])?;
        let (_, keys, values) =
            backward::<bf16, 2, 1, 2, 1, _>(&queries, &keys, &values, &maxima, &weighted, &scale, &initial)?;
        assert_eq!(keys.convert_element_type(DataType::F32)?.elements::<f32>()?, [6., 36., 12., 84.]);
        assert_eq!(values.convert_element_type(DataType::F32)?.elements::<f32>()?, [3., 12., 3., 12.]);

        Ok(())
    }

    #[cfg(feature = "mosaic")]
    #[test]
    fn test_backward_definition() -> Result<(), Box<dyn Error>> {
        let matrix = ArrayType::new_static(DataType::BF16, [1024, 512]);
        let shared = ArrayType::new_static(DataType::BF16, [1024, 256]);
        let row = ArrayType::new_static(DataType::F32, [2, 1024]);
        let gradient = matrix.clone().with_data_type(DataType::F32);

        // Require all five derived products to share the two-block loop, including the bulk reduction of dQ.
        let target = Target::new(10, 0)?.with_maximum_shared_memory_bytes(227 * 1024)?;
        let options = Options::default()
            .with_mma(Mma::Tmem)
            .with_loop_schedule(LoopSchedule::Products(ProductSchedule::SplitProducts));
        let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(2).unwrap());
        for definition in [
            backward::definition::<bf16, 128, 256, 2, 1>(&matrix, &shared, &shared, &row, &matrix, &row, &gradient)?,
            backward::definition::<f32, 128, 256, 2, 2>(&matrix, &shared, &shared, &row, &matrix, &row, &gradient)?,
        ] {
            let kernel = definition.verify()?;
            Compiler.report(&kernel, &target, &options, &schedule).require_applied("split_product_protocol")?;
            kernel.compile(&Compiler, &target, &options, &schedule)?;
        }

        Ok(())
    }
}
