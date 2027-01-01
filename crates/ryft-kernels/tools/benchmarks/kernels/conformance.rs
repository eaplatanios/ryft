//! Kernels that every compiler for CUDA must admit and execute exactly. Each case has inputs and results that do not
//! depend on the staged operations. All values keep sums and exponentials exact, so results are compared by bytes.

use std::collections::HashSet;
use std::path::PathBuf;

use pretty_assertions::assert_eq;

use ryft::cuda::kernels::cutile;
use ryft::kernels::{
    KernelCallContext, KernelCompilationError, KernelCompiler, KernelDefinition, KernelInitializationError,
    KernelSchedule,
};
use ryft::mlir::DialectHandle;
use ryft::mosaic::kernels::gpu;
use ryft::triton::kernels as triton;
use ryft::{Array, ArrayType, DataType, Typed, kernel};

use super::cache::check_bytes;
use super::execution::{Backend, run};
use super::qualification::Sample;

/// Adds independently loaded tiles, including a partial final tile.
#[kernel(requires = left.shape()[0] == right.shape()[0])]
fn vector_add(
    #[input(data_type = F32, rank = 1)] left: &Array,
    #[input(data_type = F32, rank = 1)] right: &Array,
    #[output(data_type = F32, shape = [left.shape()[0]], tile = [256], boundary = masked)] output: &mut Array,
) {
    let [block] = output.tile_index();
    let left_tiles = left.tiles([256]).pad(0.0);
    let right_tiles = right.tiles([256]).pad(0.0);
    output.store(left_tiles.load([block]) + right_tiles.load([block]));
}

/// Reduces a vector to a scalar.
#[kernel]
fn sum(#[input(data_type = F32, rank = 1)] input: &Array, #[output(data_type = F32, shape = [])] output: &mut Array) {
    output.store(input.load().sum([0]));
}

/// Accumulates tiled products in a loop with partial tiles on every axis.
#[kernel(requires = left.shape()[1] == right.shape()[0])]
fn matmul(
    #[input(data_type = F32, rank = 2)] left: &Array,
    #[input(data_type = F32, rank = 2)] right: &Array,
    #[output(data_type = F32, shape = [left.shape()[0], right.shape()[1]], tile = [32, 32], boundary = masked)]
    output: &mut Array,
) {
    let [row, column] = output.tile_index();
    let left_tiles = left.tiles([32, 32]).pad(0.0);
    let right_tiles = right.tiles([32, 32]).pad(0.0);
    let mut accumulator = zeros::<f32>([32, 32]);
    for depth in 0..left.shape()[1].div_ceil(32) {
        accumulator += left_tiles.load([row, depth]).dot(right_tiles.load([depth, column]));
    }
    output.store(accumulator);
}

/// Accumulates one product of complete blocks at each step of the sequential axis.
#[kernel(
    grid(
        i = left.shape()[0].div_ceil(32),
        j = right.shape()[1].div_ceil(32),
        k = sequential(left.shape()[1].div_ceil(32)),
    ),
    requires = left.shape()[1] == right.shape()[0],
)]
fn blocked_matmul(
    #[input(data_type = F32, rank = 2, block = [32, 32], index = [i, k])] left: &Array,
    #[input(data_type = F32, rank = 2, block = [32, 32], index = [k, j])] right: &Array,
    #[output(data_type = F32, shape = [left.shape()[0], right.shape()[1]], block = [32, 32], index = [i, j])]
    output: &mut Array,
) {
    if k == 0 {
        output.store(zeros::<f32>([32, 32]));
    }
    output.accumulate(left.load().dot(right.load()));
}

/// Accumulates products like [`blocked_matmul`]. Masks exclude the padding of partial blocks.
#[kernel(
    grid(
        i = left.shape()[0].div_ceil(32),
        j = right.shape()[1].div_ceil(32),
        k = sequential(left.shape()[1].div_ceil(32)),
    ),
    requires = left.shape()[1] == right.shape()[0],
)]
fn masked_blocked_matmul(
    #[input(data_type = F32, rank = 2, block = [32, 32], index = [i, k], boundary = masked)] left: &Array,
    #[input(data_type = F32, rank = 2, block = [32, 32], index = [k, j], boundary = masked)] right: &Array,
    #[output(
        data_type = F32,
        shape = [left.shape()[0], right.shape()[1]],
        block = [32, 32],
        index = [i, j],
        boundary = masked,
    )]
    output: &mut Array,
) {
    if k == 0 {
        output.store(zeros::<f32>([32, 32]));
    }
    output.accumulate(left.load_or(0.0).dot(right.load_or(0.0)));
}

/// Writes two outputs from the same loaded blocks.
#[kernel(grid(i = left.shape()[0].div_ceil(128)), requires = left.shape()[0] == right.shape()[0])]
fn sum_and_difference(
    #[input(data_type = F32, rank = 1, block = [128], index = [i])] left: &Array,
    #[input(data_type = F32, rank = 1, block = [128], index = [i])] right: &Array,
    #[output(data_type = F32, shape = [left.shape()[0]], block = [128], index = [i])] sum: &mut Array,
    #[output(data_type = F32, shape = [left.shape()[0]], block = [128], index = [i])] difference: &mut Array,
) {
    let first = left.load();
    let second = right.load();
    sum.store(first + second);
    difference.store(first - second);
}

/// Adds the input to an updated parameter.
#[kernel(grid(i = input.shape()[0].div_ceil(128)), requires = input.shape()[0] == accumulator.shape()[0])]
fn add_in_place(
    #[input(data_type = F32, rank = 1, block = [128], index = [i])] input: &Array,
    #[inout(data_type = F32, rank = 1, block = [128], index = [i])] accumulator: &mut Array,
) {
    accumulator.store(accumulator.load() + input.load());
}

/// Stores zeros only where a value is negative.
#[kernel(grid(i = values.shape()[0].div_ceil(128)))]
fn relu_in_place(#[inout(data_type = F32, rank = 1, block = [128], index = [i])] values: &mut Array) {
    let value = values.load();
    values.store_where(zeros::<f32>([128]), value < 0.0f32);
}

/// Updates only the elements of the last block that lie within the vector.
#[kernel(grid(i = values.shape()[0].div_ceil(128)))]
fn double_in_place(
    #[inout(data_type = F32, rank = 1, block = [128], index = [i], boundary = masked)] values: &mut Array,
) {
    let value = values.load_or(0.0);
    values.store_where(value + value, values.window_mask());
}

/// Loads only the values with a positive weight.
#[kernel(grid(i = values.shape()[0].div_ceil(128)), requires = values.shape()[0] == weights.shape()[0])]
fn keep_weighted(
    #[input(data_type = F32, rank = 1, block = [128], index = [i])] values: &Array,
    #[input(data_type = F32, rank = 1, block = [128], index = [i])] weights: &Array,
    #[output(data_type = F32, shape = [values.shape()[0]], block = [128], index = [i])] output: &mut Array,
) {
    output.store(values.load_where(weights.load() > 0.0f32, 0.0));
}

/// Exchanges negative values with zeros and returns them.
#[kernel(grid(i = values.shape()[0].div_ceil(128)))]
fn extract_negatives(
    #[inout(data_type = F32, rank = 1, block = [128], index = [i])] values: &mut Array,
    #[output(data_type = F32, shape = [values.shape()[0]], block = [128], index = [i])] negatives: &mut Array,
) {
    let value = values.load();
    negatives.store(values.swap_where(zeros::<f32>([128]), value < 0.0f32, 0.0));
}

/// Copies the input through scratch storage.
#[kernel]
fn scratch_copy(
    #[input(data_type = F32, rank = 1)] input: &Array,
    #[output(data_type = F32, shape = [input.shape()[0]])] output: &mut Array,
) {
    let staging = scratch::<f32>([input.shape()[0]]);
    staging.store(input.load());
    output.store(staging.load());
}

/// Copies the input asynchronously into aligned scratch storage.
#[kernel]
fn async_copy(
    #[input(data_type = F32, rank = 1)] input: &Array,
    #[output(data_type = F32, shape = [input.shape()[0]])] output: &mut Array,
) {
    let staging = scratch_aligned::<f32>([input.shape()[0]], 16);
    let token = input.copy_to(staging);
    token.wait();
    output.store(staging.load());
}

/// Selects the input window with a scalar that must be specialized before compilation.
#[kernel(grid(i = 1))]
fn gather_block(
    #[input(data_type = F32, rank = 1, block = [128], index = [block])] table: &Array,
    #[prefetch(data_type = I32)] block: &Array,
    #[output(data_type = F32, shape = [128])] output: &mut Array,
) {
    output.store(table.load());
}

/// Reads windows whose offsets decrease along the grid.
#[kernel(grid(i = input.shape()[0].div_ceil(128)))]
fn reverse_blocks(
    #[input(data_type = F32, rank = 1, block = [128], start = [input.shape()[0] - 128 - i * 128])] input: &Array,
    #[output(data_type = F32, shape = [input.shape()[0]], block = [128], index = [i])] output: &mut Array,
) {
    output.store(input.load());
}

/// Every program adds the sum of its block to `total` atomically.
#[kernel(grid(i = input.shape()[0].div_ceil(128)))]
fn parallel_sum(
    #[input(data_type = F32, rank = 1, block = [128], index = [i])] input: &Array,
    #[inout(data_type = F32, rank = 0)] total: &mut Array,
) {
    total.atomic_accumulate(input.load().reduce_sum([0]));
}

/// Loads a static slice of the input.
#[kernel(requires = input.shape()[1] >= 2)]
fn leading_columns(
    #[input(data_type = F32, rank = 2)] input: &Array,
    #[output(data_type = F32, shape = [input.shape()[0], 2])] output: &mut Array,
) {
    output.store(input.slice([.., 0..2]).load());
}

/// Selects exponentials and sums them in `F64`.
#[kernel]
fn non_positive_exp_sum(
    #[input(data_type = F32, rank = 1)] input: &Array,
    #[output(data_type = F32, shape = [])] output: &mut Array,
) {
    let value = input.load();
    let exponentials = select(value <= 0.0f32, value.exp(), zeros::<f32>([input.shape()[0]]));
    output.store((exponentials as f64).reduce_sum([0]) as f32);
}

/// Defines a loop next to a scratch allocation. The definitions differ only in an unused reference to the allocation.
macro_rules! scratch_loop {
    ($name:ident, $slot:ident, $total:ident, $($body:tt)*) => {
        #[kernel]
        fn $name(
            #[input(data_type = F32, rank = 0)] input: &Array,
            #[output(data_type = F32, shape = [])] output: &mut Array,
        ) {
            let $slot = scratch::<f32>([]);
            $slot.store(input.load());
            let mut $total = zeros::<f32>([]);
            for i in 0..2 {
                $($body)*
                $total += 1.0f32;
            }
            output.store($slot.load() + $total);
        }
    };
}

scratch_loop!(baseline, slot, total,);
scratch_loop!(
    disabled,
    slot,
    total,
    #[specialize]
    if false {
        total += slot.load();
    }
);
scratch_loop!(
    empty,
    slot,
    total,
    #[unroll]
    for j in 0..0 {
        total += slot.load();
    }
);

/// Returns the index of the first maximum in each row. The first NaN takes precedence.
#[kernel]
fn row_maxima(
    #[input(data_type = F32, rank = 2)] input: &Array,
    #[output(data_type = I32, shape = [input.shape()[0]])] output: &mut Array,
) {
    output.store(input.load().argmax(-1));
}

/// Returns the index of the first maximum in each column, whose elements are not contiguous.
#[kernel]
fn column_maxima(
    #[input(data_type = F32, rank = 2)] input: &Array,
    #[output(data_type = I32, shape = [input.shape()[1]])] output: &mut Array,
) {
    output.store(input.load().argmax(0));
}

/// Replaces one row with two tiles, of which the second is partial.
#[kernel]
fn update_cache(
    #[input(data_type = I32, rank = 0)] row: &Array,
    #[input(data_type = I32, rank = 1)] values: &Array,
    #[inout(data_type = I32, rank = 2)] cache: &mut Array,
) {
    let destination = cache.dynamic_index(0, row.load()).tiles([4]);
    let source = values.tiles([4]).pad(0);
    destination.store([0i32], source.load([0i32]));
    destination.store([1i32], source.load([1i32]));
}

/// Counts up to a runtime limit or the static bound of the loop.
#[kernel]
fn bounded(
    #[input(data_type = F32, rank = 0)] limit: &Array,
    #[output(data_type = F32, shape = [])] output: &mut Array,
) {
    let mut total = 0.0f32;
    #[bound(4)]
    while total < limit.load() {
        total += 1.0f32;
    }
    output.store(total);
}

/// Updates one counter in the predicate and another in the body, so any additional evaluation changes a result.
#[kernel]
fn predicate_effects(
    #[input(data_type = F32, rank = 0)] initial: &Array,
    #[output(data_type = F32, shape = [])] remaining: &mut Array,
    #[output(data_type = F32, shape = [])] steps: &mut Array,
) {
    remaining.store(initial.load());
    steps.store(5.0f32);
    #[bound(3)]
    while remaining.swap(remaining.load() - 1.0f32) > 0.0f32 {
        steps.store(steps.load() + 1.0f32);
    }
}

/// A definition and all inputs that one executable must handle.
struct Case {
    name: &'static str,
    definition: KernelDefinition,
    samples: Vec<Sample>,
}

impl Case {
    /// Creates a case with one set of inputs.
    fn new(name: &'static str, definition: KernelDefinition, inputs: Vec<Array>, expected: Vec<Array>) -> Self {
        Self { name, definition, samples: vec![Sample::new(inputs, expected)] }
    }
}

/// Returns a vector whose integral elements repeat after `period` elements and start at `-offset`.
fn values(extent: usize, period: usize, offset: f32) -> Vec<f32> {
    (0..extent).map(|index| ((index * 7) % period) as f32 - offset).collect()
}

/// Creates a vector.
fn vector(values: &[f32]) -> Array {
    Array::vector(values.to_vec()).unwrap()
}

/// Creates a scalar.
fn scalar(value: f32) -> Array {
    Array::scalar(value).unwrap()
}

/// Returns the type of a vector.
fn vector_type(extent: usize) -> ArrayType {
    ArrayType::new_static(DataType::F32, [extent])
}

/// Returns the inputs and result of an exact matrix product.
fn product(rows: usize, depth: usize, columns: usize) -> (Vec<Array>, Vec<Array>) {
    let left = values(rows * depth, 11, 5.0);
    let right = values(depth * columns, 13, 6.0);
    let element = |index: usize| {
        let (row, column) = (index / columns, index % columns);
        (0..depth).map(|k| left[row * depth + k] * right[k * columns + column]).sum()
    };
    let expected = (0..rows * columns).map(element).collect::<Vec<f32>>();
    (
        vec![Array::matrix(rows, depth, left).unwrap(), Array::matrix(depth, columns, right).unwrap()],
        vec![Array::matrix(rows, columns, expected).unwrap()],
    )
}

/// Returns cases for tiles, blocks, masks, copies and reductions.
fn tile_cases() -> Vec<Case> {
    let zip = |left: &[f32], right: &[f32], function: fn(f32, f32) -> f32| {
        vector(&left.iter().zip(right).map(|(&left, &right)| function(left, right)).collect::<Vec<_>>())
    };
    let map = |values: &[f32], function: fn(f32) -> f32| {
        vector(&values.iter().map(|&value| function(value)).collect::<Vec<_>>())
    };
    let matrix = |rows: usize, columns: usize| ArrayType::new_static(DataType::F32, [rows, columns]);

    let (left, right) = (values(1003, 37, 11.0), values(1003, 29, 7.0));
    let mut cases = vec![Case::new(
        "vector_add",
        vector_add::definition(&vector_type(1003), &vector_type(1003)).unwrap(),
        vec![vector(&left), vector(&right)],
        vec![zip(&left, &right, |left, right| left + right)],
    )];

    let input = values(257, 13, 5.0);
    let total = input.iter().sum();
    let definition = sum::definition(&vector_type(257)).unwrap();
    cases.push(Case::new("sum", definition, vec![vector(&input)], vec![scalar(total)]));

    let (inputs, expected) = product(33, 35, 34);
    let definition = matmul::definition(&matrix(33, 35), &matrix(35, 34)).unwrap();
    cases.push(Case::new("matmul", definition, inputs, expected));
    let (inputs, expected) = product(64, 96, 32);
    let definition = blocked_matmul::definition(&matrix(64, 96), &matrix(96, 32)).unwrap();
    cases.push(Case::new("blocked_matmul", definition, inputs, expected));
    let (inputs, expected) = product(33, 35, 34);
    let definition = masked_blocked_matmul::definition(&matrix(33, 35), &matrix(35, 34)).unwrap();
    cases.push(Case::new("masked_blocked_matmul", definition, inputs, expected));

    let blocks = vector_type(256);
    let (left, right) = (values(256, 23, 11.0), values(256, 9, 4.0));
    let inputs = vec![vector(&left), vector(&right)];
    let sum = zip(&left, &right, |left, right| left + right);
    cases.push(Case::new(
        "sum_and_difference",
        sum_and_difference::definition(&blocks, &blocks).unwrap(),
        inputs.clone(),
        vec![sum.clone(), zip(&left, &right, |left, right| left - right)],
    ));
    let definition = add_in_place::definition(&blocks, &blocks).unwrap();
    cases.push(Case::new("add_in_place", definition, inputs.clone(), vec![sum]));
    let kept = zip(&left, &right, |value, weight| if weight > 0.0 { value } else { 0.0 });
    let definition = keep_weighted::definition(&blocks, &blocks).unwrap();
    cases.push(Case::new("keep_weighted", definition, inputs, vec![kept]));
    let positive = map(&left, |value| if value < 0.0 { 0.0 } else { value });
    let negative = map(&left, |value| if value < 0.0 { value } else { 0.0 });
    let definition = relu_in_place::definition(&blocks).unwrap();
    cases.push(Case::new("relu_in_place", definition, vec![vector(&left)], vec![positive.clone()]));
    let definition = extract_negatives::definition(&blocks).unwrap();
    cases.push(Case::new("extract_negatives", definition, vec![vector(&left)], vec![positive, negative]));

    let input = values(300, 31, 15.0);
    let doubled = map(&input, |value| 2.0 * value);
    let definition = double_in_place::definition(&vector_type(300)).unwrap();
    cases.push(Case::new("double_in_place", definition, vec![vector(&input)], vec![doubled]));

    let input = vector(&values(67, 67, 31.0));
    for (name, definition) in [
        ("scratch_copy", scratch_copy::definition(&vector_type(67))),
        ("async_copy", async_copy::definition(&vector_type(67))),
    ] {
        cases.push(Case::new(name, definition.unwrap(), vec![input.clone()], vec![input.clone()]));
    }

    let input = (0..512).map(|index| index as f32).collect::<Vec<_>>();
    let definition = gather_block::definition(&vector_type(512), &ArrayType::scalar(DataType::I32))
        .unwrap()
        .specialize_prefetch(&[Array::scalar(2i32).unwrap()])
        .unwrap();
    cases.push(Case::new("gather_block", definition, vec![vector(&input)], vec![vector(&input[256..384])]));
    let input = &input[..384];
    let reversed = input.chunks(128).rev().flatten().copied().collect::<Vec<_>>();
    let definition = reverse_blocks::definition(&vector_type(384)).unwrap();
    cases.push(Case::new("reverse_blocks", definition, vec![vector(input)], vec![vector(&reversed)]));

    // Start from a non-zero total, so overwriting it changes the result.
    let input = values(384, 13, 5.0);
    let total = 10.0 + input.iter().sum::<f32>();
    let definition = parallel_sum::definition(&vector_type(384), &ArrayType::scalar(DataType::F32)).unwrap();
    cases.push(Case::new("parallel_sum", definition, vec![vector(&input), scalar(10.0)], vec![scalar(total)]));

    let input = Array::matrix(3, 4, (0..12).map(|index| index as f32).collect()).unwrap();
    let expected = Array::matrix(3, 2, vec![0.0f32, 1.0, 4.0, 5.0, 8.0, 9.0]).unwrap();
    cases.push(Case::new(
        "leading_columns",
        leading_columns::definition(&matrix(3, 4)).unwrap(),
        vec![input],
        vec![expected],
    ));

    // The exponentials of zero and negative infinity are exact.
    let input = [0.0, 1.5, f32::NEG_INFINITY, -0.0, 2.0];
    let definition = non_positive_exp_sum::definition(&vector_type(5)).unwrap();
    cases.push(Case::new("non_positive_exp_sum", definition, vec![vector(&input)], vec![scalar(2.0)]));
    cases
}

/// Returns cases for runtime indices, bounded loops, unused captures, ties, NaNs and batching.
fn program_cases() -> Vec<Case> {
    let scalar_type = ArrayType::scalar(DataType::F32);
    let mut cases = [
        ("scratch_loop", baseline::definition(&scalar_type)),
        ("disabled_branch", disabled::definition(&scalar_type)),
        ("empty_unroll", empty::definition(&scalar_type)),
    ]
    .into_iter()
    .map(|(name, definition)| Case::new(name, definition.unwrap(), vec![scalar(7.0)], vec![scalar(9.0)]))
    .collect::<Vec<_>>();

    let samples = [(-1.0, 0.0), (2.0, 2.0), (9.0, 4.0)]
        .map(|(limit, expected)| Sample::new(vec![scalar(limit)], vec![scalar(expected)]))
        .into();
    cases.push(Case { name: "bounded", definition: bounded::definition(&scalar_type).unwrap(), samples });
    let samples = [(0.0, -1.0, 5.0), (2.0, -1.0, 7.0), (3.0, 0.0, 8.0), (7.0, 4.0, 8.0)]
        .map(|(initial, remaining, steps)| Sample::new(vec![scalar(initial)], vec![scalar(remaining), scalar(steps)]))
        .into();
    let definition = predicate_effects::definition(&scalar_type).unwrap();
    cases.push(Case { name: "predicate_effects", definition, samples });

    let samples = [
        ([1.0f32, 9.0, 9.0, -0.0, 0.0, -1.0], [1i32, 0]),
        ([f32::INFINITY, -f32::NAN, f32::NAN, f32::NEG_INFINITY, 1.0, f32::INFINITY], [1, 2]),
        ([f32::NAN, f32::NAN, 0.0, -4.0, -5.0, -3.0], [0, 2]),
    ]
    .map(|(values, expected)| {
        let input = Array::matrix(2, 3, values.to_vec()).unwrap();
        Sample::new(vec![input], vec![Array::vector(expected.to_vec()).unwrap()])
    })
    .into();
    let definition = row_maxima::definition(&ArrayType::new_static(DataType::F32, [2, 3])).unwrap();
    cases.push(Case { name: "row_maxima", definition, samples });
    let input = Array::matrix(3, 2, vec![2.0f32, -1.0, f32::NAN, 0.0, f32::NAN, 1.0]).unwrap();
    let expected = Array::vector(vec![1i32, 2]).unwrap();
    let definition = column_maxima::definition(&input.r#type()).unwrap();
    cases.push(Case::new("column_maxima", definition, vec![input], vec![expected]));
    let input = Array::matrix(2, 1, vec![f32::NAN, f32::NEG_INFINITY]).unwrap();
    let expected = Array::vector(vec![0i32, 0]).unwrap();
    let definition = row_maxima::definition(&input.r#type()).unwrap();
    cases.push(Case::new("singleton_maxima", definition, vec![input], vec![expected]));

    // Negative rows count from the end. All other rows outside the cache select the nearest one.
    let update = update_cache::definition(
        &ArrayType::scalar(DataType::I32),
        &ArrayType::new_static(DataType::I32, [6]),
        &ArrayType::new_static(DataType::I32, [3, 6]),
    )
    .unwrap();
    let batched = update.batched(2, &[Some(0), Some(0), Some(0)], 10).unwrap();
    let samples = [(1, 1), (-1, 2), (-3, 0), (-100, 0), (100, 2), (i32::MIN, 0), (i32::MAX, 2)]
        .map(|(row, selected)| {
            let values = vec![-7, -6, -5, -4, -3, -2];
            let mut cache = (1..=18).collect::<Vec<i32>>();
            let original = Array::matrix(3, 6, cache.clone()).unwrap();
            cache[selected * 6..][..6].copy_from_slice(&values);
            let inputs = vec![Array::scalar(row).unwrap(), Array::vector(values).unwrap(), original];
            Sample::new(inputs, vec![Array::matrix(3, 6, cache).unwrap()])
        })
        .into();
    cases.push(Case { name: "update_cache", definition: update, samples });
    let cache_type = ArrayType::new_static(DataType::I32, [2, 3, 6]);
    let mut cache = (0..36).collect::<Vec<i32>>();
    let values = (1..=12).map(|index| -index).collect::<Vec<i32>>();
    let inputs = vec![
        Array::vector(vec![i32::MIN, -1]).unwrap(),
        Array::matrix(2, 6, values.clone()).unwrap(),
        Array::from_elements(cache_type.clone(), &cache).unwrap(),
    ];
    cache[..6].copy_from_slice(&values[..6]);
    cache[30..].copy_from_slice(&values[6..]);
    let expected = Array::from_elements(cache_type, &cache).unwrap();
    cases.push(Case::new("batched_cache", batched, inputs, vec![expected]));

    // Every batch item needs its own scratch storage and offsets.
    let copy = async_copy::definition(&vector_type(67)).unwrap();
    let leading = copy.batched(2, &[Some(0), Some(0)], 10).unwrap();
    let nested = leading.batched(3, &[Some(1), Some(1)], 10).unwrap();
    let interior = copy.batched(2, &[Some(1), Some(1)], 10).unwrap();
    for (name, definition, shape) in [
        ("batched_copy", leading, vec![2, 67]),
        ("interior_copy", interior, vec![67, 2]),
        ("nested_copy", nested, vec![2, 3, 67]),
    ] {
        let elements = (0..shape.iter().product()).map(|index: usize| index as f32 - 500.0).collect::<Vec<_>>();
        let input = Array::from_elements(ArrayType::new_static(DataType::F32, shape), &elements).unwrap();
        cases.push(Case::new(name, definition, vec![input.clone()], vec![input]));
    }
    let input = (0..67).map(|index| 3.0 - index as f32).collect::<Vec<_>>();
    cases.push(Case::new(
        "shared_copy",
        copy.batched(2, &[None, Some(0)], 10).unwrap(),
        vec![vector(&input)],
        vec![Array::matrix(2, 67, input.repeat(2)).unwrap()],
    ));
    cases
}

/// Returns all cases.
fn cases() -> Vec<Case> {
    tile_cases().into_iter().chain(program_cases()).collect()
}

#[test]
fn test_cases() {
    let cases = cases();
    assert_eq!(cases.iter().map(|case| case.name).collect::<HashSet<_>>().len(), cases.len());
    for case in &cases {
        for sample in &case.samples {
            let outputs = case.definition.interpret(sample.inputs().to_vec(), 1024).unwrap();
            assert_eq!(outputs.len(), sample.expected().len(), "{}", case.name);
            for (output, expected) in outputs.iter().zip(sample.expected()) {
                assert_eq!(output.r#type(), expected.r#type(), "{}", case.name);
                assert_eq!(output.logical_bytes(), expected.logical_bytes(), "{}", case.name);
            }
        }
    }

    // Unused captures of the scratch allocation must not reach the staged program.
    let keys = program_cases()[..3]
        .iter()
        .map(|case| case.definition.semantic_key().unwrap())
        .collect::<HashSet<_>>();
    assert_eq!(keys.len(), 1);
}

#[test]
fn test_admission() {
    // No compiler receives a prefetched scalar that is still a runtime value.
    let unspecialized = gather_block::definition(&vector_type(512), &ArrayType::scalar(DataType::I32)).unwrap();
    assert!(matches!(
        unspecialized.verify(),
        Err(KernelInitializationError::UnsupportedLaunch { boundary: "unspecialized scalar prefetch" }),
    ));

    // cuTile lowers a kernel before it looks for its assembler, so this error shows that lowering succeeded.
    let assembler = "/non-existent/ryft/tileiras";
    let cutile = cutile::Compiler::new(PathBuf::from(assembler));
    let schedule = KernelSchedule::default();
    for Case { name, definition, .. } in cases() {
        let kernel = definition.verify().unwrap();
        gpu::Compiler
            .compile(&kernel, &gpu::Target::new(12, 1).unwrap(), &gpu::Options::default(), &schedule)
            .unwrap_or_else(|error| panic!("{name} {error}"));

        let target = cutile::Target::new(12, 1).unwrap();
        let result = cutile.admit(&kernel, &target, &cutile::Options::default(), &schedule);
        assert!(
            matches!(&result, Err(KernelCompilationError::Unavailable { message })
                if message.starts_with(&format!("`{assembler}`:"))),
            "{name} {result:?}",
        );

        // Triton also lowers a kernel before it checks for the native compiler. Archives without that compiler lack
        // the barriers that a masked swap needs.
        let target = triton::Target::Cuda { major: 12, minor: 1 };
        match triton::Compiler::new().admit(&kernel, &target, &triton::Options::default(), &schedule) {
            Ok(()) => {}
            Err(KernelCompilationError::Unavailable { message }) => {
                assert_eq!(message, "linked native archive does not include the requested Triton compiler target");
            }
            Err(KernelCompilationError::Unsupported { operation: "masked_swap", requested, .. })
                if name == "extract_negatives" && DialectHandle::triton_ttg().is_err() =>
            {
                assert_eq!(requested, "the linked native archive lacks TritonGPU barriers");
            }
            Err(error) => panic!("{name} {error}"),
        }
    }
}

#[test]
#[ignore = "requires the CUDA 13 PJRT plugin and a single GPU"]
fn test_conformance_on_cuda() {
    let mut checked = false;
    for backend in [Backend::Triton, Backend::CuTile, Backend::Mosaic] {
        run(backend, |runner| {
            for Case { name, definition, samples } in cases() {
                let binding = runner
                    .binding_for(&[&definition], KernelSchedule::default())
                    .unwrap_or_else(|error| panic!("{backend:?} {name} {error}"));
                let program = runner
                    .compile_inputs(name, definition.operation().input_types(), binding, |inputs| {
                        inputs[0].context().call_kernel(&definition, &inputs)
                    })
                    .unwrap();
                for sample in &samples {
                    let inputs = program.upload_inputs(sample.inputs());

                    // The second call must not observe updates of the first one.
                    for _ in 0..2 {
                        let (outputs, _) = program.invoke(&inputs);
                        assert_eq!(outputs.len(), sample.expected().len(), "{backend:?} {name}");
                        for (output, expected) in outputs.iter().zip(sample.expected()) {
                            check_bytes(&output.copy_to_host_bytes().unwrap(), expected);
                        }
                    }
                }
                eprintln!("{backend:?} {name} matched");
            }
            checked = true;
        });
    }
    assert!(checked, "enable an adapter for this check");
}
