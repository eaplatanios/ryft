//! Portable and explicit GPU kernel experiments with independent numerical oracles.

#[cfg(any(feature = "mosaic-gpu", feature = "cutile", feature = "triton"))]
use std::io::Read;
#[cfg(any(feature = "mosaic-gpu", feature = "cutile", feature = "triton"))]
use std::sync::Arc;
#[cfg(any(feature = "mosaic-gpu", feature = "cutile", feature = "triton"))]
use std::sync::atomic::AtomicBool;
#[cfg(any(feature = "mosaic-gpu", feature = "cutile", feature = "triton"))]
use std::time::Duration;

use pretty_assertions::assert_eq;
use ryft::kernel;
use ryft_core::{
    Array, ArrayIrOperation, ArrayIrType, ArrayOperation, ArrayType, BroadcastOperation, ConstantOperation, Context,
    ConvertElementTypeOperation, DataType, DivOperation, DotInputPrecision, DotOperation, ExpOperation, MulOperation,
    ReduceOperation, ReductionKind, ReferenceRead, ReferenceWrite, SubOperation, Typed, f16,
};
#[cfg(any(feature = "mosaic-gpu", feature = "cutile", feature = "triton"))]
use ryft_core::{Device, DeviceMesh, LogicalMesh, MeshAxis, MeshAxisType};
#[cfg(feature = "mosaic-gpu")]
use ryft_kernels::{AsyncCopyOperation, ScratchOperation, WaitOperation};
use ryft_kernels::{Grid, KernelCallOperation, KernelDefinition, KernelParameter, KernelParameterAccess};
#[cfg(any(feature = "mosaic-gpu", feature = "cutile", feature = "triton"))]
use ryft_pjrt::{Client, KeyValueStore, Plugin};
#[cfg(any(feature = "mosaic-gpu", feature = "cutile", feature = "triton"))]
use ryft_xla::{
    Array as XlaArray, CompilationOptions, CompiledKernel, DistributedKernel, DistributedKernelOptions,
    DistributedRuntime, FromPjrt, KernelCompilerBinding, KernelExecutionFacts,
};
#[cfg(any(feature = "mosaic-gpu", feature = "cutile", feature = "triton"))]
use sha2::{Digest, Sha256};

#[cfg(any(feature = "mosaic-gpu", feature = "cutile", feature = "triton"))]
use crate::tests::cuda_compute_capability;

#[path = "../../../ryft/examples/kernels/paged_decode/kernels.rs"]
mod attention;
#[cfg(all(feature = "cutile", feature = "mosaic-gpu", feature = "triton"))]
mod attention_xla;
#[cfg(all(feature = "cutile", feature = "mosaic-gpu", feature = "triton"))]
mod benchmarks;
mod cache;
#[cfg(all(feature = "cutile", feature = "mosaic-gpu", feature = "triton"))]
mod comparison;
#[cfg(all(feature = "cutile", feature = "mosaic-gpu", feature = "triton"))]
mod execution;
#[cfg(all(feature = "cutile", feature = "mosaic-gpu", feature = "triton"))]
mod matrix;
mod megakernel;
#[cfg(all(feature = "cutile", feature = "mosaic-gpu", feature = "triton"))]
mod overlap;
#[cfg(all(feature = "cutile", feature = "mosaic-gpu", feature = "triton"))]
mod page_kernel;
#[cfg(all(feature = "cutile", feature = "mosaic-gpu", feature = "triton"))]
mod pages;
mod persistent;
#[cfg(feature = "triton")]
mod precision;
mod projections;
mod qualification;
#[cfg(all(feature = "cutile", feature = "mosaic-gpu", feature = "triton"))]
mod readback;
#[cfg(all(feature = "cutile", feature = "mosaic-gpu", feature = "triton"))]
mod replay;
#[cfg(all(feature = "cutile", feature = "mosaic-gpu", feature = "triton"))]
mod selection;
#[cfg(all(feature = "cutile", feature = "mosaic-gpu", feature = "triton"))]
mod service;
mod sweep;
mod tiles;
mod workers;
mod workloads;

/// Adds independently loaded tiles, including a partially populated final output tile.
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

/// Reduces a complete vector to one scalar through the canonical reduction operation.
#[kernel]
fn sum(#[input(data_type = F32, rank = 1)] input: &Array, #[output(data_type = F32, shape = [])] output: &mut Array) {
    output.store(input.load().sum([0]));
}

/// Carries tiled dot products through a staged reduction loop with partial tiles on every axis.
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
        let left_tile = left_tiles.load([row, depth]);
        let right_tile = right_tiles.load([depth, column]);
        accumulator += left_tile.dot(right_tile);
    }
    output.store(accumulator);
}

/// Multiplies two matrices whose extents are multiples of 32 on a grid of blocks. The program `(i, j, k)` adds the
/// product of the input blocks `(i, k)` and `(k, j)` into the output block `(i, j)`, which it zeroes at the first step
/// of the sequential axis `k`, so each output block is initialized once and then accumulates the whole contraction.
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

/// Multiplies two matrices of any shape like [`blocked_matmul`]. The edge blocks are masked, so their padding is
/// loaded as zero, contributes nothing to the products, and is never stored.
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

/// Computes the elementwise sum and difference of two vectors whose length is a multiple of 128 in one pass. The
/// callable returns both results as a tuple in declaration order.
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

/// Adds a vector whose length is a multiple of 128 into another one in place. The `inout` parameter is read and
/// written by the same program, and the callable returns its updated value.
#[kernel(grid(i = input.shape()[0].div_ceil(128)), requires = input.shape()[0] == accumulator.shape()[0])]
fn add_in_place(
    #[input(data_type = F32, rank = 1, block = [128], index = [i])] input: &Array,
    #[inout(data_type = F32, rank = 1, block = [128], index = [i])] accumulator: &mut Array,
) {
    accumulator.store(accumulator.load() + input.load());
}

/// Replaces the negative elements of a vector whose length is a multiple of 128 with zero in place. The store is
/// masked by a mask that the body computes, so the other elements are never written.
#[kernel(grid(i = values.shape()[0].div_ceil(128)))]
fn relu_in_place(#[inout(data_type = F32, rank = 1, block = [128], index = [i])] values: &mut Array) {
    let value = values.load();
    values.store_where(zeros::<f32>([128]), value < 0.0f32);
}

/// Doubles a vector of any length in place. The blocks are masked, and the store is masked by the window mask of the
/// block, which selects exactly the elements of the last block that lie within the vector.
#[kernel(grid(i = values.shape()[0].div_ceil(128)))]
fn double_in_place(
    #[inout(data_type = F32, rank = 1, block = [128], index = [i], boundary = masked)] values: &mut Array,
) {
    let value = values.load_or(0.0);
    values.store_where(value + value, values.window_mask());
}

/// Keeps the elements of `values` whose weight is positive and zeroes the others, for vectors whose length is a
/// multiple of 128. The masked load reads only the selected elements of `values` and fills the rest with zero.
#[kernel(grid(i = values.shape()[0].div_ceil(128)), requires = values.shape()[0] == weights.shape()[0])]
fn keep_weighted(
    #[input(data_type = F32, rank = 1, block = [128], index = [i])] values: &Array,
    #[input(data_type = F32, rank = 1, block = [128], index = [i])] weights: &Array,
    #[output(data_type = F32, shape = [values.shape()[0]], block = [128], index = [i])] output: &mut Array,
) {
    output.store(values.load_where(weights.load() > 0.0f32, 0.0));
}

/// Replaces the negative elements of a vector whose length is a multiple of 128 with zero in place, and returns the
/// replaced elements, with zero at the positions that were kept. The masked swap writes and reads in one access.
#[kernel(grid(i = values.shape()[0].div_ceil(128)))]
fn extract_negatives(
    #[inout(data_type = F32, rank = 1, block = [128], index = [i])] values: &mut Array,
    #[output(data_type = F32, shape = [values.shape()[0]], block = [128], index = [i])] negatives: &mut Array,
) {
    let value = values.load();
    negatives.store(values.swap_where(zeros::<f32>([128]), value < 0.0f32, 0.0));
}

/// Copies a vector through uninitialized scratch storage that the kernel writes before it reads.
#[kernel]
fn scratch_copy(
    #[input(data_type = F32, rank = 1)] input: &Array,
    #[output(data_type = F32, shape = [input.shape()[0]])] output: &mut Array,
) {
    let staging = scratch::<f32>([input.shape()[0]]);
    staging.store(input.load());
    output.store(staging.load());
}

/// Copies a vector asynchronously into scratch storage aligned to 16 bytes and waits for the copy to complete before
/// reading the scratch storage.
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

/// Copies the block of 128 elements of `table` whose block index is the prefetched scalar `block`, which the window
/// mapping of `table` reads before the kernel runs.
#[kernel(grid(i = 1))]
fn gather_block(
    #[input(data_type = F32, rank = 1, block = [128], index = [block])] table: &Array,
    #[prefetch(data_type = I32)] block: &Array,
    #[output(data_type = F32, shape = [128])] output: &mut Array,
) {
    output.store(table.load());
}

/// Reverses the order of the blocks of 128 elements of a vector whose length is a multiple of 128. The input windows
/// start at element offsets that run backwards, which no separable tiling describes, so the verifier enumerates the
/// grid to prove that the windows lie within the input.
#[kernel(grid(i = input.shape()[0].div_ceil(128)))]
fn reverse_blocks(
    #[input(data_type = F32, rank = 1, block = [128], start = [input.shape()[0] - 128 - i * 128])] input: &Array,
    #[output(data_type = F32, shape = [input.shape()[0]], block = [128], index = [i])] output: &mut Array,
) {
    output.store(input.load());
}

/// Sums a vector whose length is a multiple of 128 into `total` on a parallel grid. Every program reduces its own
/// block and adds the partial sum to `total` atomically, so the programs need no ordering.
#[kernel(grid(i = input.shape()[0].div_ceil(128)))]
fn parallel_sum(
    #[input(data_type = F32, rank = 1, block = [128], index = [i])] input: &Array,
    #[inout(data_type = F32, rank = 0)] total: &mut Array,
) {
    total.atomic_accumulate(input.load().reduce_sum([0]));
}

/// Copies the first two columns of a matrix through a static slice of its window.
#[kernel(requires = input.shape()[1] >= 2)]
fn leading_columns(
    #[input(data_type = F32, rank = 2)] input: &Array,
    #[output(data_type = F32, shape = [input.shape()[0], 2])] output: &mut Array,
) {
    output.store(input.slice([.., 0..2]).load());
}

/// Sums the exponentials of the elements of a vector that are not positive, which is the denominator of a softmax
/// restricted to those elements. A comparison selects the exponential or zero per element, and the selected values are
/// summed in F64 and rounded back to F32.
#[kernel]
fn non_positive_exp_sum(
    #[input(data_type = F32, rank = 1)] input: &Array,
    #[output(data_type = F32, shape = [])] output: &mut Array,
) {
    let value = input.load();
    let exponentials = select(value <= 0.0f32, value.exp(), zeros::<f32>([input.shape()[0]]));
    output.store((exponentials as f64).reduce_sum([0]) as f32);
}

/// Stages scaled dot-product attention with a stable row-wise softmax. Half operands request FP32 accumulation and
/// round normalized probabilities back to the operand type before the second dot, making both contractions eligible
/// for Hopper WGMMA. The FP32 variant exercises the same softmax and numerical oracle on the baseline adapter.
fn attention_definition(data_type: DataType, rows: usize, columns: usize, depth: usize) -> KernelDefinition {
    let output_type = ArrayType::new_static(DataType::F32, [rows, depth]);
    let scores_type = ArrayType::new_static(DataType::F32, [rows, columns]);
    let call = KernelCallOperation::new(
        Grid::new(vec![]).unwrap(),
        vec![
            KernelParameter::whole_array(
                ArrayType::new_static(data_type, [rows, depth]),
                KernelParameterAccess::ReadOnly,
            )
            .unwrap(),
            KernelParameter::whole_array(
                ArrayType::new_static(data_type, [depth, columns]),
                KernelParameterAccess::ReadOnly,
            )
            .unwrap(),
            KernelParameter::whole_array(
                ArrayType::new_static(data_type, [columns, depth]),
                KernelParameterAccess::ReadOnly,
            )
            .unwrap(),
            KernelParameter::whole_array(output_type, KernelParameterAccess::WriteOnly).unwrap(),
        ],
    )
    .unwrap();
    KernelDefinition::trace(call, |(references, _)| {
        let context = references[0].context();
        let bind = |operation, inputs: &[_]| {
            context.bind(ArrayIrOperation::Array(operation), vec![], inputs).map(|mut values| values.remove(0))
        };
        let dot = if data_type == DataType::F32 {
            DotOperation::matmul()
        } else {
            DotOperation::matmul().with_accumulation_type(DataType::F32)
        };
        let scores = bind(ArrayOperation::Dot(dot.clone()), &[references[0].read()?, references[1].read()?])?;
        let scale =
            bind(ArrayOperation::Constant(ConstantOperation::new(Array::scalar((depth as f32).sqrt().recip())?)), &[])?;
        let scores = bind(ArrayOperation::Mul(MulOperation::new()), &[scores, scale])?;
        let maximum = bind(
            ArrayOperation::Reduce(ReduceOperation::new(vec![1], ReductionKind::Max)),
            std::slice::from_ref(&scores),
        )?;
        let maximum =
            bind(ArrayOperation::Broadcast(BroadcastOperation::new(scores_type.clone(), vec![0])), &[maximum])?;
        let centered = bind(ArrayOperation::Sub(SubOperation::new()), &[scores, maximum])?;
        let exponentials = bind(ArrayOperation::Exp(ExpOperation::new()), &[centered])?;
        let sum = bind(
            ArrayOperation::Reduce(ReduceOperation::new(vec![1], ReductionKind::Sum)),
            std::slice::from_ref(&exponentials),
        )?;
        let sum = bind(ArrayOperation::Broadcast(BroadcastOperation::new(scores_type, vec![0])), &[sum])?;
        let probabilities = bind(ArrayOperation::Div(DivOperation::new()), &[exponentials, sum])?;
        let probabilities = if data_type == DataType::F32 {
            probabilities
        } else {
            bind(
                ArrayOperation::ConvertElementType(ConvertElementTypeOperation::new(data_type, false)),
                &[probabilities],
            )?
        };
        let output = bind(ArrayOperation::Dot(dot), &[probabilities, references[2].read()?])?;
        references[3].write(&output)
    })
    .unwrap()
}

/// Computes attention independently in F64, including the probability rounding before the second F16 product.
fn attention_case(data_type: DataType) -> KernelCase {
    let (rows, columns) = if data_type == DataType::F16 { (64, 16) } else { (8, 8) };
    let depth = 16;
    let query = (0..rows * depth).map(|index| (index % 7) as f32 * 0.125 - 0.375).collect::<Vec<_>>();
    let key = (0..depth * columns).map(|index| (index % 11) as f32 * 0.125 - 0.625).collect::<Vec<_>>();
    let value = (0..columns * depth).map(|index| (index % 13) as f32 * 0.25 - 1.5).collect::<Vec<_>>();
    let mut expected = vec![0.0; rows * depth];
    for row in 0..rows {
        let mut scores = vec![0.0f64; columns];
        for column in 0..columns {
            for contraction in 0..depth {
                scores[column] += query[row * depth + contraction] as f64 * key[contraction * columns + column] as f64;
            }
            scores[column] /= (depth as f64).sqrt();
        }
        let maximum = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let weights = scores.iter().map(|score| (score - maximum).exp()).collect::<Vec<_>>();
        let total = weights.iter().sum::<f64>();
        for column in 0..depth {
            let mut result = 0.0;
            for contraction in 0..columns {
                let weight = weights[contraction] / total;
                let weight = if data_type == DataType::F16 { f16::from_f64(weight).to_f64() } else { weight };
                result += weight * value[contraction * depth + column] as f64;
            }
            expected[row * depth + column] = result as f32;
        }
    }
    let input = |rows, columns, values: Vec<f32>| match data_type {
        DataType::F16 => Array::matrix(rows, columns, values.into_iter().map(f16::from_f32).collect()).unwrap(),
        DataType::F32 => Array::matrix(rows, columns, values).unwrap(),
        _ => unreachable!(),
    };
    KernelCase {
        name: "attention",
        definition: attention_definition(data_type, rows, columns, depth),
        inputs: vec![input(rows, depth, query), input(depth, columns, key), input(columns, depth, value)],
        expected: Array::matrix(rows, depth, expected).unwrap(),
        comparison: Comparison::ExactBits,
    }
}

/// The same 18 original programs and argument shapes drive admission and compilation checks.
#[cfg(any(feature = "cutile", feature = "triton"))]
fn macro_definitions() -> Vec<(&'static str, KernelDefinition)> {
    let vector = |extent: usize| ArrayType::new_static(DataType::F32, [extent]);
    let matrix = |rows: usize, columns: usize| ArrayType::new_static(DataType::F32, [rows, columns]);
    vec![
        ("vector_add", vector_add::definition(&vector(1003), &vector(1003)).unwrap()),
        ("sum", sum::definition(&vector(257)).unwrap()),
        ("matmul", matmul::definition(&matrix(33, 35), &matrix(35, 34)).unwrap()),
        ("blocked_matmul", blocked_matmul::definition(&matrix(64, 96), &matrix(96, 32)).unwrap()),
        ("masked_blocked_matmul", masked_blocked_matmul::definition(&matrix(33, 35), &matrix(35, 34)).unwrap()),
        ("sum_and_difference", sum_and_difference::definition(&vector(256), &vector(256)).unwrap()),
        ("add_in_place", add_in_place::definition(&vector(256), &vector(256)).unwrap()),
        ("relu_in_place", relu_in_place::definition(&vector(256)).unwrap()),
        ("double_in_place", double_in_place::definition(&vector(300)).unwrap()),
        ("keep_weighted", keep_weighted::definition(&vector(256), &vector(256)).unwrap()),
        ("extract_negatives", extract_negatives::definition(&vector(256)).unwrap()),
        ("scratch_copy", scratch_copy::definition(&vector(67)).unwrap()),
        ("async_copy", async_copy::definition(&vector(67)).unwrap()),
        (
            "gather_block",
            gather_block::definition(&vector(512), &ArrayType::scalar(DataType::I32))
                .unwrap()
                .specialize_prefetch(&[Array::scalar(2i32).unwrap()])
                .unwrap(),
        ),
        ("reverse_blocks", reverse_blocks::definition(&vector(384)).unwrap()),
        ("parallel_sum", parallel_sum::definition(&vector(384), &ArrayType::scalar(DataType::F32)).unwrap()),
        ("leading_columns", leading_columns::definition(&matrix(3, 4)).unwrap()),
        ("non_positive_exp_sum", non_positive_exp_sum::definition(&vector(5)).unwrap()),
    ]
}

/// One immutable source definition and independent scalar oracle shared by host and GPU verification.
pub(crate) struct KernelCase {
    /// Human-readable diagnostic name.
    name: &'static str,

    /// The canonical traced source.
    pub(crate) definition: KernelDefinition,

    /// Host inputs uploaded without changing their element representation.
    pub(crate) inputs: Vec<Array>,

    /// Independent oracle for the single logical output.
    pub(crate) expected: Array,

    /// The numerical contract for comparison with the interpreter and completed device results.
    comparison: Comparison,
}

/// Elementwise contract for comparing the logical bytes of a completed kernel result.
#[derive(Copy, Clone)]
enum Comparison {
    /// Every element must match, including all NaN payload and signed-zero bits.
    ExactBits,

    /// A reduction may return any NaN in positions where its oracle is NaN.
    #[cfg(feature = "cutile")]
    F32Reduction,

    /// A finite exponential reduction with device-dependent last-bit rounding.
    #[cfg(feature = "triton")]
    ExponentialSum,

    /// The discriminating F32 dot fixtures can return their exact F32 or TF32 product on a device.
    DefaultDot,
}

impl KernelCase {
    /// Builds an F32 fixture from logical row-major values, using the definition's complete input and output types.
    fn from_f32(name: &'static str, definition: KernelDefinition, inputs: Vec<Vec<f32>>, expected: Vec<f32>) -> Self {
        let types = definition.operation().input_types();
        assert_eq!(types.len(), inputs.len(), "{name}");
        let inputs = types
            .into_iter()
            .zip(inputs)
            .map(|(r#type, values)| {
                let ArrayIrType::Array(r#type) = r#type else { unreachable!() };
                Array::from_elements(r#type, &values).unwrap()
            })
            .collect();
        let outputs = definition.operation().output_types();
        let [ArrayIrType::Array(output)] = outputs.as_slice() else { panic!("{name} must declare one array output") };
        let expected = Array::from_elements(output.clone(), &expected).unwrap();
        Self { name, definition, inputs, expected, comparison: Comparison::ExactBits }
    }
}

impl Comparison {
    /// Checks the oracle bitwise unless the case allows a specific rounding or NaN representation difference.
    fn check(&self, name: &str, actual: &[u8], expected: &Array) {
        let bytes = expected.logical_bytes();
        assert_eq!(actual.len(), bytes.len(), "{name}");
        match self {
            Self::ExactBits => assert_eq!(actual, bytes.as_slice(), "{name}"),
            #[cfg(feature = "triton")]
            Self::ExponentialSum => {
                let actual = f32::from_ne_bytes(actual.try_into().unwrap());
                let expected = f32::from_ne_bytes(bytes.as_slice().try_into().unwrap());
                // Allow four relative F32 epsilons for device exponential approximation and final rounding.
                assert!((actual - expected).abs() <= 4.0 * f32::EPSILON * expected.abs(), "{name} got {actual}");
            }
            Self::DefaultDot => {
                // These fixtures contain one product of (1 + 2⁻¹²) and (1 + 2⁻¹³) per output.
                // Both operands round to one under TF32. All other products are exactly zero.
                assert_eq!(expected.r#type().data_type(), DataType::F32);
                let mut full_precision = 0;
                for (actual, expected) in actual.as_chunks::<4>().0.iter().zip(bytes.as_chunks::<4>().0) {
                    let value = f32::from_le_bytes(*actual);
                    if actual == expected {
                        full_precision += 1;
                    } else {
                        assert_eq!(value.to_bits(), 1f32.to_bits(), "{name}");
                    }
                }
                eprintln!("{name} retained the FP32 product at {full_precision} of {} positions", bytes.len() / 4);
            }
            #[cfg(feature = "cutile")]
            Self::F32Reduction => {
                assert_eq!(expected.r#type().data_type(), DataType::F32);
                for (actual, expected) in actual.as_chunks::<4>().0.iter().zip(bytes.as_chunks::<4>().0) {
                    let expected = f32::from_le_bytes(*expected);
                    let actual = f32::from_le_bytes(*actual);
                    if expected.is_nan() {
                        assert!(actual.is_nan(), "{name} expected NaN, got {actual}");
                    } else {
                        assert_eq!(actual.to_bits(), expected.to_bits(), "{name}");
                    }
                }
            }
        }
    }
}

/// Explicitly stages the same copy at arbitrary rank for the Mosaic tensor memory accelerator fixtures.
#[cfg(feature = "mosaic-gpu")]
fn tma_copy_case(shape: &[usize]) -> KernelCase {
    let elements = shape.iter().product();
    let input_type = ArrayType::new_static(DataType::F32, shape.to_vec());
    let scratch = ScratchOperation::new(input_type.clone(), 16).unwrap();
    let operation = KernelCallOperation::new(
        Grid::new(vec![]).unwrap(),
        vec![
            KernelParameter::whole_array(input_type.clone(), KernelParameterAccess::ReadOnly).unwrap(),
            KernelParameter::whole_array(input_type.clone(), KernelParameterAccess::WriteOnly).unwrap(),
        ],
    )
    .unwrap();
    let definition = KernelDefinition::trace(operation, |(references, _)| {
        let context = references[0].context();
        let destination = context.bind(scratch, vec![], &[])?.remove(0);
        let token = context
            .bind(AsyncCopyOperation::new(), vec![], &[references[0].clone(), destination.clone()])?
            .remove(0);
        context.bind(WaitOperation, vec![], &[token])?;
        references[1].write(&destination.read()?)
    })
    .unwrap();
    copy_case("async_copy", definition, elements)
}

/// Generates eight fixed compiler cases around warp and tile boundaries. Partial tiles exercise the macro's
/// generated valid-lane masks; this is bounded compiler qualification, not a sustained fuzz campaign. Integer-valued
/// inputs keep the independent scalar oracle exact in FP32, including cancellation, negative values, and zeros.
fn generated_vector_cases() -> Vec<KernelCase> {
    [
        (1, "generated_vector_1"),
        (31, "generated_vector_31"),
        (32, "generated_vector_32"),
        (33, "generated_vector_33"),
        (255, "generated_vector_255"),
        (256, "generated_vector_256"),
        (257, "generated_vector_257"),
        (1003, "generated_vector_1003"),
    ]
    .into_iter()
    .map(|(extent, name)| {
        let r#type = ArrayType::new_static(DataType::F32, [extent]);
        let left = (0..extent).map(|index| ((index * 17) % 37) as f32 - 18.0).collect::<Vec<_>>();
        let right = (0..extent).map(|index| ((index * 13 + 5) % 29) as f32 - 14.0).collect::<Vec<_>>();
        let expected = left.iter().zip(&right).map(|(left, right)| left + right).collect();
        KernelCase::from_f32(name, vector_add::definition(&r#type, &r#type).unwrap(), vec![left, right], expected)
    })
    .collect()
}

/// A partial last tile exercises the masked vector loads and stores.
pub(crate) fn vector_add_case() -> KernelCase {
    let vector_type = ArrayType::new_static(DataType::F32, [1003]);
    let left = (0..1003).map(|index| (index % 11) as f32 - 5.0).collect::<Vec<_>>();
    let right = (0..1003).map(|index| (index % 7) as f32 - 3.0).collect::<Vec<_>>();
    let expected = left.iter().zip(&right).map(|(left, right)| left + right).collect();
    KernelCase::from_f32(
        "vector_add",
        vector_add::definition(&vector_type, &vector_type).unwrap(),
        vec![left, right],
        expected,
    )
}

/// Every output tile has non-zero results and each of the three final reduction entries contributes a distinct weight.
pub(crate) fn matmul_tail_case() -> KernelCase {
    let left_type = ArrayType::new_static(DataType::F32, [33, 35]);
    let right_type = ArrayType::new_static(DataType::F32, [35, 34]);
    let left = (0..33 * 35).map(|index| (1 + index / 35) as f32).collect::<Vec<_>>();
    let right = (0..35 * 34)
        .map(|index| (index % 34 + 1) as f32 * if index / 34 < 32 { 1.0 } else { (index / 34 - 30) as f32 })
        .collect::<Vec<_>>();
    let expected = (0..33 * 34).map(|index| (41 * (index / 34 + 1) * (index % 34 + 1)) as f32).collect();
    KernelCase::from_f32(
        "matmul_tail",
        matmul::definition(&left_type, &right_type).unwrap(),
        vec![left, right],
        expected,
    )
}

fn sum_case() -> KernelCase {
    let input = ArrayType::new_static(DataType::F32, [257]);
    let values = (0..257).map(|index| (index % 13) as f32 - 6.0).collect::<Vec<_>>();
    let expected = vec![values.iter().copied().sum()];
    KernelCase::from_f32("sum", sum::definition(&input).unwrap(), vec![values], expected)
}

/// These periodic operands cancel exactly over 35 products. Pair this with the non-zero tail case.
fn matmul_case() -> KernelCase {
    let (left, right, expected) = matmul_operands(33, 35, 34);
    let definition = matmul::definition(&left.r#type(), &right.r#type()).unwrap();
    KernelCase { name: "matmul", definition, inputs: vec![left, right], expected, comparison: Comparison::ExactBits }
}

fn copy_case(name: &'static str, definition: KernelDefinition, elements: usize) -> KernelCase {
    let values = (0..elements).map(|index| index as f32 - 20.0).collect::<Vec<_>>();
    KernelCase::from_f32(name, definition, vec![values.clone()], values)
}

fn scratch_copy_case() -> KernelCase {
    let input = ArrayType::new_static(DataType::F32, [67]);
    copy_case("scratch_copy", scratch_copy::definition(&input).unwrap(), 67)
}

fn async_copy_case() -> KernelCase {
    let input = ArrayType::new_static(DataType::F32, [67]);
    copy_case("async_copy", async_copy::definition(&input).unwrap(), 67)
}

fn kernel_cases() -> [KernelCase; 9] {
    [
        vector_add_case(),
        sum_case(),
        matmul_case(),
        matmul_tail_case(),
        scratch_copy_case(),
        async_copy_case(),
        precision_case(),
        highest_precision_case(),
        batched_case(),
    ]
}

/// Uses fractional operands that IEEE FP32 retains but TF32 rounds, with a single exact oracle product.
fn precision_case() -> KernelCase {
    let left_type = ArrayType::new_static(DataType::F32, [33, 1]);
    let right_type = ArrayType::new_static(DataType::F32, [1, 34]);
    let left = 1.0f32 + 1.0 / 4096.0;
    let right = 1.0f32 + 1.0 / 8192.0;
    let expected = (f64::from(left) * f64::from(right)) as f32;
    assert_ne!(expected, 1.0);
    let mut case = KernelCase::from_f32(
        "matmul_precision",
        matmul::definition(&left_type, &right_type).unwrap(),
        vec![vec![left; 33], vec![right; 34]],
        vec![expected; 33 * 34],
    );
    case.comparison = Comparison::DefaultDot;
    case
}

/// Requests [`DotInputPrecision::Highest`] on the same operands and requires exact IEEE FP32 product bits.
fn highest_precision_case() -> KernelCase {
    /// Multiplies whole matrices with an explicit precision and the default contraction axes.
    #[kernel]
    fn highest(
        #[input(data_type = F32, rank = 2)] left: &Array,
        #[input(data_type = F32, rank = 2)] right: &Array,
        #[output(data_type = F32, shape = [left.shape()[0], right.shape()[1]])] output: &mut Array,
    ) {
        output.store(left.load().dot(right.load(), precision = DotInputPrecision::Highest));
    }

    let r#type = ArrayType::new_static(DataType::F32, [32, 32]);
    let definition = highest::definition(&r#type, &r#type).unwrap();
    let mut left = vec![0.0f32; 32 * 32];
    let mut right = vec![0.0f32; 32 * 32];
    let left_value = 1.0f32 + 1.0 / 4096.0;
    let right_value = 1.0f32 + 1.0 / 8192.0;
    for index in 0..32 {
        left[index * 32] = left_value;
        right[index] = right_value;
    }
    let expected = (f64::from(left_value) * f64::from(right_value)) as f32;
    assert_ne!(expected, 1.0);
    let call = KernelCallOperation::new(
        Grid::new(vec![]).unwrap(),
        vec![
            KernelParameter::whole_array(r#type.clone(), KernelParameterAccess::ReadOnly).unwrap(),
            KernelParameter::whole_array(r#type.clone(), KernelParameterAccess::ReadOnly).unwrap(),
            KernelParameter::whole_array(r#type, KernelParameterAccess::WriteOnly).unwrap(),
        ],
    )
    .unwrap();
    let explicit: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
        let dot = DotOperation::matmul().with_precision(DotInputPrecision::Highest);
        let product = references[2]
            .context()
            .bind(
                ArrayIrOperation::Array(ArrayOperation::Dot(dot)),
                vec![],
                &[references[0].read()?, references[1].read()?],
            )?
            .remove(0);
        references[2].write(&product)
    })
    .unwrap();
    // The same macro definition reaches the interpreter and each backend's admission check.
    assert_eq!(definition.body().to_string(), explicit.body().to_string());
    assert_eq!(definition.semantic_key().unwrap(), explicit.semantic_key().unwrap());
    KernelCase::from_f32("matmul_highest_precision", definition, vec![left, right], vec![expected; 32 * 32])
}

/// Batches the unchanged vector macro through the canonical reference-index transform.
fn batched_case() -> KernelCase {
    let mut case = vector_add_case();
    case.name = "batched_vector_add";
    case.definition = case.definition.batched(2, &[Some(0), Some(0), Some(0)], 1024).unwrap();
    let r#type = ArrayType::new_static(DataType::F32, [2, 1003]);
    for (index, input) in case.inputs.iter_mut().enumerate() {
        let offset = if index == 0 { 3.0 } else { -1.0 };
        let values = input.elements::<f32>().unwrap();
        let values = values.iter().copied().chain(values.iter().map(|value| value + offset)).collect::<Vec<_>>();
        *input = Array::from_elements(r#type.clone(), &values).unwrap();
    }
    let values = case.expected.elements::<f32>().unwrap();
    let values = values.iter().copied().chain(values.iter().map(|value| value + 2.0)).collect::<Vec<_>>();
    case.expected = Array::from_elements(r#type, &values).unwrap();
    case
}

/// Checks the portable reference interpreter against the independent scalar oracle.
fn interpret_case(case: &KernelCase) -> Array {
    let actual = case.definition.interpret(case.inputs.clone(), 1024).unwrap().remove(0);
    let comparison = match case.comparison {
        Comparison::DefaultDot => Comparison::ExactBits,
        comparison => comparison,
    };
    comparison.check(case.name, &actual.logical_bytes(), &case.expected);
    actual
}

#[test]
fn test_generated_vector_cases() {
    let cases = generated_vector_cases();
    assert_eq!(
        cases.iter().map(|case| Array::element_count(&case.expected.r#type()).unwrap()).collect::<Vec<_>>(),
        vec![1, 31, 32, 33, 255, 256, 257, 1003],
    );
    for case in cases {
        interpret_case(&case);
    }
}

#[test]
fn test_macro_kernels_interpretation() {
    for case in kernel_cases() {
        interpret_case(&case);
    }
}

/// Checks backend admission after portable tracing and verification, without a GPU.
mod math {
    use ryft::kernel;
    use ryft_core::{ArrayType, DataType};
    use ryft_kernels::{KernelCompilationError, KernelCompiler, KernelSchedule};
    use ryft_mosaic::kernels::gpu::{Compiler, Options, Target};

    use super::highest_precision_case;

    #[test]
    fn test_mosaic_math_admission() {
        /// Constructs the conjugate of a complex vector from its real and imaginary parts.
        #[kernel]
        fn conjugate(
            #[input(data_type = F32, rank = 1)] real: &Array,
            #[input(data_type = F32, rank = 1)] imaginary: &Array,
            #[output(data_type = C64, shape = [real.shape()[0]])] output: &mut Array,
        ) {
            output.store(real.load().complex(imaginary.load()).conjugate());
        }

        /// Returns the index of the first maximum along the last axis.
        #[kernel]
        fn index(
            #[input(data_type = F32, rank = 1)] input: &Array,
            #[output(data_type = I32, shape = [])] output: &mut Array,
        ) {
            output.store(input.load().argmax(-1));
        }

        let target = Target::new(12, 1).unwrap();
        let options = Options::default();
        let schedule = KernelSchedule::default();
        let vector = ArrayType::new_static(DataType::F32, [2]);
        let complex = conjugate::definition(&vector, &vector).unwrap();
        assert!(matches!(
            Compiler.admit(&complex.verify().unwrap(), &target, &options, &schedule),
            Err(KernelCompilationError::Unsupported { operation: "array", requested, .. })
                if requested == "unsupported array element type `c64`",
        ));
        let dot = highest_precision_case().definition;
        assert!(matches!(
            Compiler.admit(&dot.verify().unwrap(), &target, &options, &schedule),
            Err(KernelCompilationError::Unsupported { operation: "dot", requested, .. })
                if requested == "operation or its metadata has no baseline scalar implementation",
        ));
        let argmax = index::definition(&vector).unwrap();
        let kernel = argmax.verify().unwrap();
        Compiler.compile(&kernel, &target, &options, &schedule).unwrap();
    }
}

/// Decodes a complete dense F32 result from device readback.
#[cfg(any(feature = "mosaic-gpu", feature = "cutile", feature = "triton"))]
fn decode_f32(bytes: &[u8]) -> Vec<f32> {
    let (elements, remainder) = bytes.as_chunks::<4>();
    assert!(remainder.is_empty());
    elements.iter().copied().map(f32::from_ne_bytes).collect()
}

/// Checks the F32 attention output against the independently accumulated F64 oracle.
fn check_attention(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
        assert!((actual - expected).abs() <= 2e-6, "attention element {index}: {actual} differs from {expected}");
    }
}

#[test]
fn test_attention_interpretation() {
    for data_type in [DataType::F32, DataType::F16] {
        let case = attention_case(data_type);
        let outputs = case.definition.interpret(case.inputs, 1024).unwrap();
        check_attention(&outputs[0].elements::<f32>().unwrap(), &case.expected.elements().unwrap());
    }
}

/// Returns the operands of a `rows` by `depth` by `columns` matrix multiplication and their product. The elements are
/// small integers, so every FP32 product and sum is exact regardless of the accumulation order.
fn matmul_operands(rows: usize, depth: usize, columns: usize) -> (Array, Array, Array) {
    let left = (0..rows * depth).map(|index| (index % 7) as f32 - 3.0).collect::<Vec<_>>();
    let right = (0..depth * columns).map(|index| (index % 5) as f32 - 2.0).collect::<Vec<_>>();
    let mut product = vec![0.0f32; rows * columns];
    for row in 0..rows {
        for column in 0..columns {
            for inner in 0..depth {
                product[row * columns + column] += left[row * depth + inner] * right[inner * columns + column];
            }
        }
    }
    (
        Array::matrix(rows, depth, left).unwrap(),
        Array::matrix(depth, columns, right).unwrap(),
        Array::matrix(rows, columns, product).unwrap(),
    )
}

#[test]
fn test_blocked_matmul() {
    let (left, right, product) = matmul_operands(64, 96, 32);
    assert_eq!(blocked_matmul(&left, &right), Ok(product));
}

#[test]
fn test_masked_blocked_matmul() {
    // The shapes cover a single partial block, partial edge blocks on every axis, and complete blocks only.
    for (rows, depth, columns) in [(1, 1, 1), (33, 35, 34), (64, 96, 32)] {
        let (left, right, product) = matmul_operands(rows, depth, columns);
        assert_eq!(masked_blocked_matmul(&left, &right), Ok(product));
    }
}

#[test]
fn test_sum_and_difference() {
    let left = (0..256).map(|index| index as f32 - 100.0).collect::<Vec<_>>();
    let right = (0..256).map(|index| (index % 7) as f32 - 3.0).collect::<Vec<_>>();
    let sum = left.iter().zip(&right).map(|(left, right)| left + right).collect::<Vec<_>>();
    let difference = left.iter().zip(&right).map(|(left, right)| left - right).collect::<Vec<_>>();
    assert_eq!(
        sum_and_difference(&Array::vector(left).unwrap(), &Array::vector(right).unwrap()),
        Ok((Array::vector(sum).unwrap(), Array::vector(difference).unwrap())),
    );
}

#[test]
fn test_add_in_place() {
    let input = (0..256).map(|index| (index % 11) as f32 - 5.0).collect::<Vec<_>>();
    let accumulator = (0..256).map(|index| index as f32).collect::<Vec<_>>();
    let expected = input.iter().zip(&accumulator).map(|(input, accumulator)| input + accumulator).collect::<Vec<_>>();
    assert_eq!(
        add_in_place(&Array::vector(input).unwrap(), &Array::vector(accumulator).unwrap()),
        Ok(Array::vector(expected).unwrap()),
    );
}

#[test]
fn test_relu_in_place() {
    let values = (0..256).map(|index| (index % 9) as f32 - 4.0).collect::<Vec<_>>();
    let expected = values.iter().map(|value| value.max(0.0)).collect::<Vec<_>>();
    assert_eq!(relu_in_place(&Array::vector(values).unwrap()), Ok(Array::vector(expected).unwrap()));
}

#[test]
fn test_double_in_place() {
    // The last of the three blocks has 44 valid elements.
    let values = (0..300).map(|index| index as f32 - 150.0).collect::<Vec<_>>();
    let expected = values.iter().map(|value| 2.0 * value).collect::<Vec<_>>();
    assert_eq!(double_in_place(&Array::vector(values).unwrap()), Ok(Array::vector(expected).unwrap()));
}

#[test]
fn test_keep_weighted() {
    let values = (0..256).map(|index| index as f32 + 1.0).collect::<Vec<_>>();
    let weights = (0..256).map(|index| (index % 3) as f32 - 1.0).collect::<Vec<_>>();
    let expected = values
        .iter()
        .zip(&weights)
        .map(|(value, weight)| if *weight > 0.0 { *value } else { 0.0 })
        .collect::<Vec<_>>();
    assert_eq!(
        keep_weighted(&Array::vector(values).unwrap(), &Array::vector(weights).unwrap()),
        Ok(Array::vector(expected).unwrap()),
    );
}

#[test]
fn test_extract_negatives() {
    let values = (0..256).map(|index| (index % 9) as f32 - 4.0).collect::<Vec<_>>();
    let kept = values.iter().map(|value| value.max(0.0)).collect::<Vec<_>>();
    let negatives = values.iter().map(|value| value.min(0.0)).collect::<Vec<_>>();
    assert_eq!(
        extract_negatives(&Array::vector(values).unwrap()),
        Ok((Array::vector(kept).unwrap(), Array::vector(negatives).unwrap())),
    );
}

#[test]
fn test_gather_block() {
    let table = Array::vector((0..512).map(|index| index as f32).collect::<Vec<_>>()).unwrap();
    assert_eq!(
        gather_block(&table, &Array::scalar(2i32).unwrap()),
        Ok(Array::vector((256..384).map(|index| index as f32).collect::<Vec<_>>()).unwrap()),
    );
}

#[test]
fn test_reverse_blocks() {
    let input = (0..384).map(|index| index as f32).collect::<Vec<_>>();
    let expected = input.chunks(128).rev().flatten().copied().collect::<Vec<_>>();
    assert_eq!(reverse_blocks(&Array::vector(input).unwrap()), Ok(Array::vector(expected).unwrap()));
}

/// Includes a non-zero initial value so overwriting the accumulator or contributing more than once is observable.
fn parallel_sum_case(programs: usize) -> KernelCase {
    // Retain the original three-block input. In the contention case every block contributes a positive sum.
    let offset = if programs == 3 { 6.0 } else { 5.0 };
    let input = (0..128 * programs).map(|index| (index % 13) as f32 - offset).collect::<Vec<_>>();
    let expected = 10.0 + input.iter().sum::<f32>();
    let vector = ArrayType::new_static(DataType::F32, [input.len()]);
    KernelCase::from_f32(
        "parallel_sum",
        parallel_sum::definition(&vector, &ArrayType::scalar(DataType::F32)).unwrap(),
        vec![input, vec![10.0]],
        vec![expected],
    )
}

#[test]
fn test_parallel_sum() {
    for programs in [3, 29] {
        let case = parallel_sum_case(programs);
        assert_eq!(parallel_sum(&case.inputs[0], &case.inputs[1]), Ok(case.expected.clone()));
        interpret_case(&case);
    }
}

#[test]
fn test_leading_columns() {
    let input = Array::matrix(3, 4, (0..12).map(|index| index as f32).collect()).unwrap();
    assert_eq!(leading_columns(&input), Ok(Array::matrix(3, 2, vec![0.0f32, 1.0, 4.0, 5.0, 8.0, 9.0]).unwrap()));
}

#[test]
fn test_non_positive_exp_sum() {
    // The exponentials of zero and negative infinity are exact, so the expected sum is exact.
    let input = Array::vector(vec![0.0f32, 1.5, f32::NEG_INFINITY, -0.0, 2.0]).unwrap();
    assert_eq!(non_positive_exp_sum(&input), Ok(Array::scalar(2.0f32).unwrap()));
}

/// Returns a session over `client` with the matching CUDA or ROCm kernel runtime when cuTile or Triton is enabled.
/// Sessions do not install either runtime by default.
///
/// # Safety
///
/// Restrict all submissions through this session and its clones to fixture kernels with a trusted image and matching
/// buffer ABI. Coordinate all users of its device contexts to exclude graph capture through teardown. On ROCm, use
/// one HIP runtime for PJRT and the launcher, exclude capture process-wide and allow all streams to finish during
/// session teardown.
#[cfg(any(feature = "mosaic-gpu", feature = "cutile", feature = "triton"))]
unsafe fn kernel_session(client: &'static Client<'static>) -> Result<ryft_xla::Session, ryft_xla::Error> {
    let builder = ryft_xla::Session::builder().client(client);
    #[cfg(any(feature = "cutile", feature = "triton"))]
    let builder = {
        // SAFETY: The caller guarantees the buffer ABI, runtime and device lifetimes, and capture exclusion.
        let provider = unsafe {
            #[cfg(feature = "triton")]
            if client.platform_name()?.eq_ignore_ascii_case("rocm") {
                ryft_rocm::xla::runtime_provider()
            } else {
                ryft_cuda::xla::runtime_provider()
            }
            #[cfg(not(feature = "triton"))]
            ryft_cuda::xla::runtime_provider()
        };
        builder.runtime_extensions(ryft_xla::RuntimeExtensions::new().with_provider(provider)?)
    };
    builder.build()
}

/// Exports a macro-authored whole-array kernel, reloads it in a fresh session, and awaits its native output.
#[cfg(any(feature = "mosaic-gpu", feature = "cutile", feature = "triton"))]
fn execute_aot_case(
    plugin: &Plugin,
    client: &'static Client<'static>,
    binding: KernelCompilerBinding,
    deployment_binding: KernelCompilerBinding,
    backend: &str,
) {
    /// Uses the portable source codec's whole-array subset with no hidden captures or runtime references.
    #[kernel]
    fn add(
        #[input(data_type = F32, rank = 1)] left: &Array,
        #[input(data_type = F32, rank = 1)] right: &Array,
        #[output(data_type = F32, shape = [left.shape()[0]])] output: &mut Array,
    ) {
        output.store(left.load() + right.load());
    }

    let r#type = ArrayType::new_static(DataType::F32, [64]);
    let definition = add::definition(&r#type, &r#type).unwrap();
    let device = client.addressable_devices().unwrap().remove(0);
    let mesh = DeviceMesh::new(
        LogicalMesh::new(vec![MeshAxis::new("device", 1, MeshAxisType::Auto).unwrap()]).unwrap(),
        vec![Device::from_pjrt(&device).unwrap()],
    )
    .unwrap();
    // SAFETY: This session compiles only the fixed add kernel through this test's selected binding, without graph
    // capture.
    let producer = unsafe { kernel_session(client) }.unwrap();
    let options = CompilationOptions::new(mesh.clone()).with_kernel_compiler_binding(binding.clone());
    let bundle = producer.compile_kernel(&definition, options, 1024).unwrap();
    assert!(bundle.stable_hlo().contains("ryft.kernel.semantic"));
    assert_eq!(bundle.report().semantic_digest().len(), 64);
    let report = bundle.report().clone();
    let bytes = bundle.serialize().unwrap();
    drop(bundle);
    drop(producer);
    let restored = CompiledKernel::deserialize(&bytes, 1024).unwrap();
    // SAFETY: This session loads only the bundle the fixture just compiled and serialized. The test never captures
    // graphs.
    let runtime = unsafe { kernel_session(client) }.unwrap();
    let loaded = runtime.load_kernel(&restored, &deployment_binding, &mesh).unwrap();
    let inputs: Vec<_> = [1.0f32, 2.0]
        .into_iter()
        .map(|value| {
            XlaArray::from_host_buffer(
                &runtime.with_device_mesh(mesh.clone()),
                r#type.clone(),
                None,
                None,
                value.to_ne_bytes().repeat(64),
            )
            .unwrap()
        })
        .collect();
    let iterations = std::env::var("RYFT_KERNEL_AOT_ITERATIONS")
        .map(|value| value.parse::<usize>().unwrap())
        .unwrap_or(128);
    assert!((1..=8192).contains(&iterations), "AOT stress iterations must be within `1..=8192`");
    // One completed warmup drains uploads and first-invocation setup before recorded latency samples.
    loaded.execute(inputs.clone()).unwrap();
    let mut samples = Vec::with_capacity(iterations);
    for _ in 0..iterations {
        let start = std::time::Instant::now();
        let outputs = loaded.execute(inputs.clone()).unwrap();
        let output = outputs[0]
            .device_shard(device.id().unwrap())
            .unwrap()
            .buffer()
            .unwrap()
            .copy_to_host(None)
            .unwrap()
            .r#await()
            .unwrap();
        assert_eq!(output, 3.0f32.to_ne_bytes().repeat(64));
        samples.push(u64::try_from(start.elapsed().as_nanos()).unwrap());
    }
    if let Some(directory) = std::env::var_os("RYFT_KERNEL_PROFILE_DIRECTORY") {
        let facts = KernelExecutionFacts::from_target(runtime.target().unwrap(), &mesh).unwrap();
        let lowering = report.lowering_duration();
        let compilation = report.compilation_duration();
        let mut executable = std::fs::File::open(std::env::current_exe().unwrap()).unwrap();
        let executable_bytes = executable.metadata().unwrap().len();
        let mut executable_digest = Sha256::new();
        let mut buffer = [0u8; 8192];
        loop {
            let count = executable.read(&mut buffer).unwrap();
            if count == 0 {
                break;
            }
            executable_digest.update(&buffer[..count]);
        }
        let executable_digest = hex::encode(executable_digest.finalize());
        let source = std::env::var("RYFT_KERNEL_SOURCE_SHA256").unwrap();
        let environment = std::env::var("RYFT_KERNEL_PROFILE_ENVIRONMENT").unwrap();
        assert!(!environment.trim().is_empty());
        assert!(source.len() == 64 && source.bytes().all(|byte| byte.is_ascii_hexdigit()));
        // Independent process runs contribute one robust latency summary; retain all observations separately.
        std::fs::create_dir_all(&directory).unwrap();
        std::fs::write(
            std::path::Path::new(&directory).join(format!("{backend}-samples.json")),
            serde_json::to_vec_pretty(&samples).unwrap(),
        )
        .unwrap();
        samples.sort_unstable();
        let profile = serde_json::json!({
            "schema": 1,
            "identity": {
                "semantic_digest": report.semantic_digest(),
                "configuration_digest": report.configuration_digest(),
                "execution_digest": hex::encode(Sha256::digest(facts.execution_key().unwrap().as_bytes())),
                "environment": format!(
                    "{backend}; {environment}; host={}/{}; fixed-f32-add-64; ordinary-cache; iterations={iterations}",
                    std::env::consts::OS,
                    std::env::consts::ARCH,
                ),
                "methodology": concat!(
                    "one completed warmup; per-process upper median of host completion/readback/oracle samples; ",
                    "one lowering and compile-or-cache sample per process",
                ),
            },
            "provenance": [{ "source_sha256": source, "binary_sha256": executable_digest }],
            "metrics": {
                "host_completion_readback": { "unit": "ns", "samples": [samples[samples.len() / 2]] },
                "lowering": { "unit": "ns", "samples": [u64::try_from(lowering.as_nanos()).unwrap()] },
                "compile_or_cache": { "unit": "ns", "samples": [u64::try_from(compilation.as_nanos()).unwrap()] },
                "aot_bundle": { "unit": "bytes", "samples": [bytes.len()] },
                "test_binary": { "unit": "bytes", "samples": [executable_bytes] },
            },
        });
        std::fs::write(
            std::path::Path::new(&directory).join(format!("{backend}.json")),
            serde_json::to_vec_pretty(&profile).unwrap(),
        )
        .unwrap();
    }
    if let Ok(address) = std::env::var("RYFT_KERNEL_DISTRIBUTED_ADDRESS") {
        let process = std::env::var("RYFT_KERNEL_DISTRIBUTED_PROCESS").unwrap().parse::<usize>().unwrap();
        assert!(process < 2);
        let coordination = DistributedRuntime::initialize(plugin, &address, 2, process).unwrap();
        let options =
            DistributedKernelOptions::new(1024, Duration::from_secs(30)).unwrap().with_chunk_bytes(63).unwrap();
        let mut distributed = DistributedKernel::new(&coordination, &loaded, options).unwrap();
        let inputs = [10.0 + process as f32, 20.0 + process as f32]
            .into_iter()
            .map(|value| {
                XlaArray::from_host_buffer(
                    &runtime.with_device_mesh(mesh.clone()),
                    r#type.clone(),
                    None,
                    None,
                    value.to_ne_bytes().repeat(64),
                )
                .unwrap()
            })
            .collect::<Vec<_>>();
        let canceled = Arc::new(AtomicBool::new(false));
        // Cross-process and local routes must differ numerically; partial chunks exercise exact reassembly.
        for (sources, expected) in
            [([1 - process, process], 31.0f32), ([process, process], 30.0 + 2.0 * process as f32)]
        {
            let pending = distributed.execute_async(inputs.clone(), &sources, Arc::clone(&canceled)).unwrap();
            let outputs = pending.r#await().unwrap();
            let actual = outputs[0]
                .device_shard(device.id().unwrap())
                .unwrap()
                .buffer()
                .unwrap()
                .copy_to_host(None)
                .unwrap()
                .r#await()
                .unwrap();
            assert_eq!(actual, expected.to_ne_bytes().repeat(64));
        }
        for (input, expected) in inputs.iter().zip([10.0 + process as f32, 20.0 + process as f32]) {
            let actual = input
                .device_shard(device.id().unwrap())
                .unwrap()
                .buffer()
                .unwrap()
                .copy_to_host(None)
                .unwrap()
                .r#await()
                .unwrap();
            assert_eq!(actual, expected.to_ne_bytes().repeat(64));
        }
        coordination.key_value_store().put(format!("gpu-finished-{process}").as_bytes(), b"done").unwrap();
        assert_eq!(
            coordination
                .key_value_store()
                .get(format!("gpu-finished-{}", 1 - process).as_bytes(), Duration::from_secs(30))
                .unwrap(),
            b"done"
        );
        eprintln!("distributed GPU passed: backend={backend} process={process} rounds=2");
    }
    eprintln!("AOT: {} bytes; fresh-session reload and {iterations} awaited native outputs verified", bytes.len());
}

#[cfg(feature = "mosaic-gpu")]
mod gpu {
    use std::env;
    use std::num::NonZeroUsize;
    use std::time::Instant;

    use pretty_assertions::assert_eq;
    use ryft_core::{
        AddOperation, ArrayIrOperation, ArrayIrValue, ArrayOperation, CompilationCacheDomain, CompilationTracer,
        Device, DeviceMesh, DimensionBounds, DimensionFromScalarOperation, DimensionVariable, ExecutableFunction,
        LogicalMesh, MeshAxis, MeshAxisType, ProgramError, ScaledDotOperation, StagedFunction, bf16,
    };
    use ryft_kernels::{KernelCallContext, KernelCompilationError, KernelOperation, KernelSchedule};
    use ryft_mlir::{Operation, WalkOrder, WalkResult};
    use ryft_mosaic::kernels::gpu::{
        Compiler, Error as MosaicError, GpuExtension, GpuOperation, Launch, Mma, Options as MosaicOptions, Target,
        tmem_matmul,
    };
    use ryft_mosaic::xla::MosaicGpuCustomCallAdapter;
    use ryft_xla::{
        Array as XlaArray, CompilationOptions, Error, FromPjrt, KernelCompilerBinding, KernelExtension, Session, Value,
    };
    use sha2::{Digest, Sha256};

    use crate::tests::{TestPlatform, test_for_each_platform};

    use super::*;

    /// An explicitly requested device check must not silently skip a build without a CUDA plugin.
    fn require_cuda() {
        #[cfg(not(any(feature = "cuda-12", feature = "cuda-13")))]
        panic!("GPU execution requires a CUDA feature");
    }

    #[test]
    fn test_aot_on_cuda() {
        if env::var("RYFT_PJRT_RUN_MOSAIC_GPU_KERNELS").ok().as_deref() != Some("1") {
            return;
        }
        let mut executed = false;
        test_for_each_platform(|plugin, client, platform| {
            if matches!(platform, TestPlatform::Cuda12 | TestPlatform::Cuda13) {
                let binding = KernelCompilerBinding::new(
                    Compiler,
                    device_target(client),
                    MosaicOptions::default(),
                    KernelSchedule::default(),
                    MosaicGpuCustomCallAdapter,
                    1024,
                )
                .unwrap();
                execute_aot_case(plugin, client, binding.clone(), binding, "mosaic");
                executed = true;
            }
        });
        assert!(executed, "enabled Mosaic AOT qualification did not execute a CUDA platform");
    }

    /// Builds an explicit target from the actual CUDA device's reported compute capability.
    fn device_target(client: &Client<'_>) -> Target {
        let device = client.addressable_devices().unwrap().remove(0);
        let (major, minor) = cuda_compute_capability(&device);
        Target::new(major, minor).unwrap()
    }

    /// Compiles and executes the canonical kernel definition through the selected Mosaic adapter and XLA GPU runtime.
    pub(super) fn execute_case(
        client: &'static Client<'static>,
        case: KernelCase,
        options: MosaicOptions,
    ) -> Result<Vec<f32>, Error> {
        eprintln!(
            "Mosaic {}: semantic={}",
            case.name,
            hex::encode(Sha256::digest(case.definition.semantic_key().unwrap()))
        );
        let bytes = case.inputs.iter().map(Array::logical_bytes).collect();
        execute_definition(client, &case.definition, bytes, device_target(client), options, Execution::Once)
    }

    enum Execution {
        Once,
        Benchmark(usize),
        Reload(KernelSchedule),
    }

    /// Executes a kernel on one CUDA device. Benchmarks measure cached invocation and awaited host readback after
    /// one warmup. Reload checks read-only operands and results on both sides of a fresh-session executable reload.
    fn execute_definition<Extension>(
        client: &'static Client<'static>,
        definition: &KernelDefinition<Extension>,
        input_bytes: Vec<Vec<u8>>,
        target: Target,
        options: MosaicOptions,
        execution: Execution,
    ) -> Result<Vec<f32>, Error>
    where
        Extension: 'static
            + Send
            + Sync
            + GpuExtension
            + Into<KernelExtension>
            + TryFrom<KernelExtension, Error = ProgramError>,
    {
        let (schedule, iterations) = match &execution {
            Execution::Once => (KernelSchedule::default(), 1),
            Execution::Benchmark(iterations) => (KernelSchedule::default(), *iterations),
            Execution::Reload(schedule) => {
                let benchmark = env::var("RYFT_PJRT_RUN_MOSAIC_GPU_BENCHMARKS").as_deref() == Ok("1");
                (*schedule, if benchmark { 32 } else { 1 })
            }
        };
        assert!((1..=128).contains(&iterations));
        let description = format!("{options:?}, {schedule:?}");
        let device = client.addressable_devices().unwrap().remove(0);
        assert_eq!(target.compute_capability(), device_target(client).compute_capability());
        let binding = KernelCompilerBinding::new_with_extensions::<_, _, Extension>(
            Compiler,
            target,
            options,
            schedule,
            MosaicGpuCustomCallAdapter,
            1024,
        )
        .unwrap();
        let mesh = DeviceMesh::new(
            LogicalMesh::new(vec![MeshAxis::new("device", 1, MeshAxisType::Auto).unwrap()]).unwrap(),
            vec![Device::from_pjrt(&device).unwrap()],
        )
        .unwrap();
        let session = Session::builder().client(client).build()?;
        let staged = StagedFunction::<Session, Vec<ArrayIrType>, Vec<ArrayIrType>>::stage(
            |_, _, inputs: Vec<CompilationTracer<Session>>| Ok(inputs[0].context().call_kernel(definition, &inputs)?),
            vec![],
            definition.operation().input_types(),
            CompilationOptions::new(mesh.clone()).with_kernel_compiler_binding(binding),
        )?;
        let start = Instant::now();
        let lowered = staged.lower(&session)?;
        let lowering = start.elapsed();
        let start = Instant::now();
        let compiled = lowered.compile(&session)?;
        if iterations > 1 {
            let compilation = start.elapsed();
            let memory =
                compiled.program().executable().executable().and_then(|executable| executable.memory_statistics());
            eprintln!("lowered in {lowering:?}, compiled in {compilation:?}, memory {memory:?}");
        }

        assert_eq!(definition.operation().parameter_input_types().count(), input_bytes.len());
        let inputs = definition
            .operation()
            .parameter_input_types()
            .cloned()
            .zip(&input_bytes)
            .map(|(r#type, bytes)| {
                XlaArray::from_host_buffer(&session.with_device_mesh(mesh.clone()), r#type, None, None, bytes)
                    .map(Value::Array)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let run = |session: &Session, executable: &ExecutableFunction<Session, Vec<ArrayIrType>, Vec<ArrayIrType>>| {
            let outputs = executable.execute(session, inputs.clone())?;
            let [Value::Array(output)] = outputs.as_slice() else { panic!("expected one array output") };
            output.copy_to_host_bytes()
        };

        let bytes = run(&session, compiled.executable())?;
        if iterations > 1 {
            let start = Instant::now();
            for _ in 0..iterations {
                assert_eq!(run(&session, compiled.executable())?, bytes);
            }
            eprintln!(
                "cached invocation and host readback: {description}; {iterations} iterations; mean {:?}",
                start.elapsed() / iterations as u32
            );
        }

        if matches!(execution, Execution::Reload(_)) {
            let check_inputs = || -> Result<(), Error> {
                for (input, expected) in inputs.iter().zip(&input_bytes) {
                    let Value::Array(input) = input else { unreachable!() };
                    assert_eq!(&input.copy_to_host_bytes()?, expected);
                }
                Ok(())
            };

            check_inputs()?;
            let serialized = session.serialize_program(compiled.program())?.unwrap();
            let runtime = Session::builder().client(client).build()?;
            let restored = runtime.deserialize_program(lowered.lowered_program(), &serialized)?.unwrap();
            let executable = compiled.executable().with_compiled_program(Arc::new(restored));
            assert_eq!(run(&runtime, &executable)?, bytes);
            check_inputs()?;
        }

        Ok(decode_f32(&bytes))
    }

    /// Runs one independent case on every explicitly enabled CUDA plugin.
    fn execute_on_cuda(make_case: fn() -> KernelCase) {
        if env::var("RYFT_PJRT_RUN_MOSAIC_GPU_KERNELS").ok().as_deref() != Some("1") {
            return;
        }
        require_cuda();
        test_for_each_platform(|_plugin, client, platform| {
            if matches!(platform, TestPlatform::Cuda12 | TestPlatform::Cuda13) {
                let case = make_case();
                let name = case.name;
                interpret_case(&case);
                let expected = case.expected.elements::<f32>().unwrap();
                assert_eq!(execute_case(client, case, MosaicOptions::default()).unwrap(), expected, "{name}");
            }
        });
    }

    /// Binds the product to read-only whole arrays and writes its F32 result to one output.
    fn matrix_product(
        input_types: &[ArrayType],
        rows: usize,
        columns: usize,
        operation: KernelOperation<GpuOperation>,
    ) -> KernelDefinition<GpuOperation> {
        let mut parameters = input_types
            .iter()
            .cloned()
            .map(|r#type| KernelParameter::whole_array(r#type, KernelParameterAccess::ReadOnly).unwrap())
            .collect::<Vec<_>>();
        let output = ArrayType::new_static(DataType::F32, [rows, columns]);
        parameters.push(KernelParameter::whole_array(output, KernelParameterAccess::WriteOnly).unwrap());
        let call = KernelCallOperation::new(Grid::empty(), parameters).unwrap();
        KernelDefinition::trace(call, |(references, _)| {
            let (output, inputs) = references.split_last().unwrap();
            let values = inputs.iter().map(|input| input.read()).collect::<Result<Vec<_>, _>>()?;
            let result = output.context().bind(operation, vec![], &values)?.remove(0);
            output.write(&result)
        })
        .unwrap()
    }

    /// Exercises dense and sparse packing with an independent scalar expansion oracle.
    fn run_nvfp4(sparse: bool, invalid_metadata: bool) {
        if !invalid_metadata && env::var("RYFT_PJRT_RUN_MOSAIC_GPU_KERNELS").ok().as_deref() != Some("1") {
            return;
        }
        require_cuda();
        test_for_each_platform(|_plugin, client, platform| {
            if matches!(platform, TestPlatform::Cuda12 | TestPlatform::Cuda13) {
                let target = device_target(client);
                let supported = matches!(target.compute_capability(), (12, 0 | 1));
                assert!(!invalid_metadata || supported, "the metadata trap requires compute capability 12.0 or 12.1");

                for (rows, columns, contraction, tensor_scale, nan_scale) in [
                    (16, 8, 64, true, false),
                    (32, 16, 128, true, false),
                    (16, 8, 64, false, false),
                    (16, 8, 64, true, true),
                ] {
                    if invalid_metadata
                        && (rows, columns, contraction, tensor_scale, nan_scale) != (16, 8, 64, true, false)
                    {
                        continue;
                    }

                    let contraction = if sparse { contraction * 2 } else { contraction };
                    let scale_span = if sparse { 32 } else { 16 };
                    let mut input_types = vec![
                        ArrayType::new_static(DataType::U8, [rows, contraction / if sparse { 4 } else { 2 }]),
                        ArrayType::new_static(DataType::U8, [columns, contraction / 2]),
                        ArrayType::new_static(DataType::F8E4M3FN, [rows, contraction / scale_span]),
                        ArrayType::new_static(DataType::F8E4M3FN, [columns, contraction / scale_span]),
                        ArrayType::new_static(DataType::F32, [rows, columns]),
                    ];
                    if sparse {
                        input_types.push(ArrayType::new_static(DataType::U8, [rows, contraction / 8]));
                    }
                    if tensor_scale {
                        input_types.push(ArrayType::scalar(DataType::F32));
                    }
                    let operation = if sparse {
                        GpuOperation::Nvfp4Sparse { tensor_scale }
                    } else {
                        GpuOperation::Nvfp4 { tensor_scale }
                    };
                    let definition = matrix_product(&input_types, rows, columns, KernelOperation::Extension(operation));

                    let pack = |count: usize, row_factor: usize, contraction_factor: usize, bias: usize| {
                        (0..count)
                            .flat_map(|row| {
                                (0..contraction / 2).map(move |byte| {
                                    let nibble = |element: usize| {
                                        let row = (row * row_factor + 1) as u32;
                                        let element = (element * contraction_factor + bias + 1) as u32;
                                        ((row.wrapping_mul(0x9e37_79b1) ^ element.wrapping_mul(0x85eb_ca77)) >> 13) & 15
                                    };
                                    let low = nibble(byte * 2);
                                    let high = nibble(byte * 2 + 1);
                                    (low | (high << 4)) as u8
                                })
                            })
                            .collect::<Vec<_>>()
                    };
                    let left = pack(rows, 3, 5, 0);
                    let right = pack(columns, 7, 3, 1);

                    let left_encodings = [0x30u8, 0xb8, 0x40, 0xc4];
                    let right_encodings = [0x38u8, 0xb0, 0x44, 0xc0];
                    let mut left_scales = (0..rows)
                        .flat_map(|row| {
                            (0..contraction / scale_span)
                                .map(move |group| left_encodings[(row + row / 8 + group + group / 4) % 4])
                        })
                        .collect::<Vec<_>>();
                    let right_scales = (0..columns)
                        .flat_map(|row| {
                            (0..contraction / scale_span)
                                .map(move |group| right_encodings[(row * 3 + row / 4 + group * 3 + group / 4) % 4])
                        })
                        .collect::<Vec<_>>();

                    let accumulator = (0..rows * columns).map(|index| (index % 5) as f32 - 2.0).collect::<Vec<_>>();
                    let decode = |bytes: &[u8], row: usize, column: usize| {
                        let nibble = (bytes[row * contraction / 2 + column / 2] >> (column % 2 * 4)) & 15;
                        let magnitude = [0.0f32, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0][(nibble & 7) as usize];
                        if nibble & 8 == 0 { magnitude } else { -magnitude }
                    };

                    // The four lanes supply metadata for rows eight apart and for both halves of the contraction.
                    // Give each lane a distinct sequence of selectors so exchanging any two changes the product.
                    let mut metadata = (0..rows)
                        .flat_map(|row| {
                            (0..contraction / 8)
                                .map(move |chunk| [0x4u8, 0x8, 0x9, 0xc, 0xd, 0xe][(row + row / 8 + chunk) % 6])
                        })
                        .collect::<Vec<_>>();
                    let mut compressed = Vec::new();
                    if sparse {
                        for row in 0..rows {
                            for chunk in 0..contraction / 8 {
                                let code = metadata[row * contraction / 8 + chunk];
                                for pair in [code & 3, code >> 2] {
                                    compressed.push(left[row * contraction / 2 + chunk * 4 + pair as usize]);
                                }
                            }
                        }
                    }

                    let mut expected = accumulator.clone();
                    let decode_scale = |byte: u8| {
                        let exponent = (byte >> 3) & 15;
                        let mantissa = (byte & 7) as f32;
                        let magnitude = if exponent == 0 {
                            mantissa * 2.0f32.powi(-9)
                        } else {
                            (1.0 + mantissa / 8.0) * 2.0f32.powi(exponent as i32 - 7)
                        };
                        if byte & 128 == 0 { magnitude } else { -magnitude }
                    };
                    for row in 0..rows {
                        for column in 0..columns {
                            let mut product = 0.0f32;
                            for index in 0..contraction {
                                if sparse {
                                    let code = metadata[row * contraction / 8 + index / 8];
                                    let pair = (index % 8 / 2) as u8;
                                    if pair != code & 3 && pair != code >> 2 {
                                        continue;
                                    }
                                }
                                let left = decode(&left, row, index)
                                    * decode_scale(left_scales[row * contraction / scale_span + index / scale_span]);
                                let right = decode(&right, column, index)
                                    * decode_scale(
                                        right_scales[column * contraction / scale_span + index / scale_span],
                                    );
                                product += left * right;
                            }
                            expected[row * columns + column] += product * if tensor_scale { 0.5 } else { 1.0 };
                        }
                    }
                    if nan_scale {
                        // Folding a negative scale into the packed signs must preserve the NaN magnitude.
                        left_scales[0] = 0xff;
                    }

                    let mut input_bytes = vec![
                        if sparse { compressed } else { left },
                        right,
                        left_scales,
                        right_scales,
                        accumulator.iter().flat_map(|value| value.to_ne_bytes()).collect(),
                    ];
                    if sparse {
                        if invalid_metadata {
                            metadata[0] = 0x5;
                        }
                        input_bytes.push(metadata);
                    }
                    if tensor_scale {
                        input_bytes.push(0.5f32.to_ne_bytes().to_vec());
                    }

                    let execution =
                        if invalid_metadata { Execution::Once } else { Execution::Reload(KernelSchedule::default()) };
                    let result = execute_definition(
                        client,
                        &definition,
                        input_bytes,
                        target.clone(),
                        MosaicOptions::default(),
                        execution,
                    );
                    if !supported {
                        let error = result.unwrap_err().to_string();
                        assert!(
                            error.contains(
                                "native block scaled warp MMA requires compute capability 12.0 or 12.1 and exactly \
                                 32 threads per block"
                            ),
                            "{error}",
                        );
                        continue;
                    }
                    if invalid_metadata {
                        let error = result.unwrap_err().to_string();
                        assert!(
                            error.contains("CUDA_ERROR_ILLEGAL_INSTRUCTION")
                                || error.contains("CUDA_ERROR_LAUNCH_FAILED"),
                            "{error}"
                        );
                        continue;
                    }
                    let result = result.unwrap();
                    if nan_scale {
                        assert!(result[..columns].iter().all(|value| value.is_nan()));
                        assert_eq!(result[columns..], expected[columns..]);
                    } else {
                        assert_eq!(result, expected);
                    }
                }
            }
        });
    }

    #[test]
    fn test_tma_copy_on_cuda() {
        /// Consume the second tile first. Subtraction distinguishes the two tensor maps even if both copies finish.
        #[kernel]
        fn difference(
            #[input(data_type = F32, rank = 1)] x: &Array,
            #[input(data_type = F32, rank = 1)] y: &Array,
            #[output(data_type = F32, shape = [128])] output: &mut Array,
        ) {
            let left = scratch_aligned::<f32>([128], 16);
            let right = scratch_aligned::<f32>([128], 16);
            let first = x.copy_to(left);
            let second = y.copy_to(right);
            second.wait();
            let value = right.load();
            first.wait();
            output.store(left.load() - value);
        }

        if env::var("RYFT_PJRT_RUN_MOSAIC_GPU_KERNELS").ok().as_deref() != Some("1") {
            return;
        }
        require_cuda();
        test_for_each_platform(|_plugin, client, platform| {
            if matches!(platform, TestPlatform::Cuda12 | TestPlatform::Cuda13) {
                let vector = ArrayType::new_static(DataType::F32, [128]);
                let definition = difference::definition(&vector, &vector).unwrap();
                let x = (0..128).map(|i| i as f32).collect();
                let y = (0..128).map(|i| (127 - i) as f32).collect();
                let expected = (0..128).map(|i| (2 * i - 127) as f32).collect();
                let case = KernelCase::from_f32("difference", definition, vec![x, y], expected);
                interpret_case(&case);
                let expected = case.expected.elements::<f32>().unwrap();
                assert_eq!(execute_case(client, case, MosaicOptions::default().with_tma(true)).unwrap(), expected);
            }
        });
    }

    #[test]
    fn test_tma_benchmark_on_cuda() {
        if env::var("RYFT_PJRT_RUN_MOSAIC_GPU_BENCHMARKS").ok().as_deref() != Some("1") {
            return;
        }
        require_cuda();
        test_for_each_platform(|_plugin, client, platform| {
            if matches!(platform, TestPlatform::Cuda12 | TestPlatform::Cuda13) {
                for tma in [false, true] {
                    let case = tma_copy_case(&[16, 256]);
                    let bytes = case.inputs.iter().map(Array::logical_bytes).collect();
                    let result = execute_definition(
                        client,
                        &case.definition,
                        bytes,
                        device_target(client),
                        MosaicOptions::default().with_tma(tma),
                        Execution::Benchmark(32),
                    )
                    .unwrap();
                    assert_eq!(result, case.expected.elements::<f32>().unwrap());
                }
            }
        });
    }

    #[test]
    fn test_cluster_on_cuda() {
        if env::var("RYFT_PJRT_RUN_MOSAIC_GPU_KERNELS").ok().as_deref() != Some("1") {
            return;
        }
        require_cuda();
        test_for_each_platform(|_plugin, client, platform| {
            if matches!(platform, TestPlatform::Cuda12 | TestPlatform::Cuda13) {
                let r#type = ArrayType::new_static(DataType::F32, [128]);
                let call = KernelCallOperation::new(
                    Grid::new(vec![]).unwrap(),
                    vec![KernelParameter::whole_array(r#type.clone(), KernelParameterAccess::ReadWrite).unwrap()],
                )
                .unwrap();
                let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
                    let context = references[0].context();
                    let one =
                        context.lift(ArrayIrValue::Array(Array::from_elements(r#type.clone(), &[1.0f32; 128])?))?;
                    for _ in 0..2 {
                        let input = references[0].read()?;
                        let result = context
                            .bind(
                                ArrayIrOperation::from(ArrayOperation::Add(AddOperation::new())),
                                vec![],
                                &[input, one.clone()],
                            )?
                            .remove(0);
                        references[0].write(&result)?;
                    }
                    Ok(())
                })
                .unwrap();
                let input = (0..128).map(|index| index as f32 - 64.0).collect::<Vec<_>>();
                let bytes = input.iter().flat_map(|value| value.to_ne_bytes()).collect::<Vec<_>>();
                let expected = input.iter().map(|value| value + 2.0).collect::<Vec<_>>();
                let launch = Launch::new(32).unwrap();
                for blocks in [1, 2] {
                    let actual = execute_definition(
                        client,
                        &definition,
                        vec![bytes.clone()],
                        device_target(client),
                        MosaicOptions::default().with_launch(launch.with_blocks_per_cluster(blocks).unwrap()),
                        Execution::Once,
                    )
                    .unwrap();
                    assert_eq!(actual, expected);
                }
                let case = vector_add_case();
                let bytes = case.inputs.iter().map(Array::logical_bytes).collect();
                let actual = execute_definition(
                    client,
                    &case.definition,
                    bytes,
                    device_target(client),
                    MosaicOptions::default().with_launch(launch.with_blocks_per_cluster(2).unwrap()),
                    Execution::Once,
                )
                .unwrap();
                assert_eq!(actual, case.expected.elements::<f32>().unwrap());
            }
        });
    }

    #[test]
    fn test_nvfp4_on_cuda() {
        run_nvfp4(false, false);
    }

    #[test]
    fn test_nvfp4_sparse_on_cuda() {
        run_nvfp4(true, false);
    }

    #[test]
    #[ignore = "device assertion failure must run in a separate process after positive GPU tests"]
    fn test_nvfp4_sparse_invalid_metadata_on_cuda() {
        assert_eq!(env::var("RYFT_PJRT_RUN_MOSAIC_GPU_ASSERTION_FAILURE").as_deref(), Ok("1"));
        run_nvfp4(true, true);
    }

    /// Executes the same eight generated definitions used by cuTile, checking every valid output lane.
    #[test]
    fn test_generated_vectors_on_cuda() {
        if env::var("RYFT_PJRT_RUN_MOSAIC_GPU_KERNELS").ok().as_deref() != Some("1") {
            return;
        }
        let mut executed = false;
        test_for_each_platform(|_plugin, client, platform| {
            if matches!(platform, TestPlatform::Cuda12 | TestPlatform::Cuda13) {
                for case in generated_vector_cases() {
                    let expected = case.expected.elements::<f32>().unwrap();
                    let name = case.name;
                    let actual = execute_case(client, case, MosaicOptions::default()).unwrap();
                    assert_eq!(actual, expected, "{name}");
                }
                executed = true;
            }
        });
        assert!(executed, "enabled generated Mosaic qualification did not execute CUDA");
    }

    #[test]
    fn test_vector_add_on_cuda() {
        execute_on_cuda(vector_add_case);
    }

    #[test]
    fn test_sum_on_cuda() {
        execute_on_cuda(sum_case);
    }

    #[test]
    fn test_matmul_on_cuda() {
        execute_on_cuda(matmul_case);
        execute_on_cuda(matmul_tail_case);
    }

    #[test]
    fn test_matmul_precision_on_cuda() {
        execute_on_cuda(precision_case);
    }

    #[test]
    fn test_batched_vector_add_on_cuda() {
        execute_on_cuda(batched_case);
    }

    #[test]
    fn test_attention_on_cuda() {
        if env::var("RYFT_PJRT_RUN_MOSAIC_GPU_KERNELS").ok().as_deref() != Some("1") {
            return;
        }
        require_cuda();
        test_for_each_platform(|_plugin, client, platform| {
            if matches!(platform, TestPlatform::Cuda12 | TestPlatform::Cuda13) {
                let case = attention_case(DataType::F32);
                let expected = case.expected.elements::<f32>().unwrap();
                let actual = execute_case(client, case, MosaicOptions::default()).unwrap();
                check_attention(&actual, &expected);

                let target = device_target(client);
                if target.compute_capability() == (9, 0) {
                    let case = attention_case(DataType::F16);
                    let actual = execute_definition(
                        client,
                        &case.definition,
                        case.inputs.iter().map(Array::logical_bytes).collect(),
                        target,
                        MosaicOptions::default().with_launch(Launch::new(128).unwrap()).with_mma(Mma::Wgmma),
                        Execution::Reload(KernelSchedule::default()),
                    )
                    .unwrap();
                    check_attention(&actual, &case.expected.elements().unwrap());
                }
            }
        });
    }

    #[test]
    fn test_attention_wgmma_module() {
        let target = Target::new(9, 0).unwrap();
        let options = MosaicOptions::default().with_launch(Launch::new(128).unwrap()).with_mma(Mma::Wgmma);

        // The smaller tile must fit the default XLA limit. The larger one exercises a multi-group second dot.
        for (columns, instructions, target) in
            [(16, 2, target.clone()), (64, 5, target.with_maximum_shared_memory_bytes(192 * 1024).unwrap())]
        {
            let definition = attention_definition(DataType::F16, 64, columns, 16);
            let kernel = definition.verify().unwrap();
            let context = ryft_mlir::Context::new();
            let module = Compiler.module(&context, &kernel, &target, &options, &KernelSchedule::default()).unwrap();
            assert_eq!(module.verify(), Ok(true));
            let mut matrix_instructions = 0;
            let mut exponentials = Vec::new();
            module.as_operation().unwrap().walk(WalkOrder::PreOrder, |operation| {
                match operation.name().as_str().unwrap() {
                    "nvvm.wgmma.mma_async" => matrix_instructions += 1,
                    "math.exp" => exponentials.push(operation.parent_operation().unwrap()),
                    _ => {}
                }
                WalkResult::Advance
            });
            assert_eq!(matrix_instructions, instructions);

            // A single loop computes all exponentials, several of them in each iteration.
            exponentials.dedup();
            assert_eq!(exponentials.len(), 1);
        }
    }

    #[kernel(extension = GpuOperation)]
    fn tensor_memory(
        #[input(data_type = BF16, rank = 2)] left: &Array,
        #[input(data_type = BF16, rank = 2)] right: &Array,
        #[output(data_type = F32, shape = [left.shape()[0], right.shape()[1]])] output: &mut Array,
    ) {
        output.store(tmem_matmul(left.load(), right.load()));
    }

    /// Exercises the same five Hopper schedules as the lowering tests and a Blackwell tensor memory product.
    fn check_native_products(target: Target, client: Option<&'static Client<'static>>) {
        #[derive(Debug)]
        enum Product {
            TensorMemory,
            Dot,
            Wgmma,
            ScaledDot,
        }

        let capability = target.compute_capability();
        for (product, data_type, k, stages) in [
            (Product::TensorMemory, DataType::BF16, 16, 1),
            (Product::Dot, DataType::F16, 32, 1),
            (Product::Dot, DataType::F16, 32, 2),
            // Three groups and two stages require a partial wait before issuing the last group.
            (Product::Dot, DataType::BF16, 48, 2),
            (Product::Wgmma, DataType::F16, 32, 8),
            (Product::ScaledDot, DataType::BF16, 32, 1),
        ] {
            let tensor = matches!(product, Product::TensorMemory);
            let (m, n) = if tensor { (128, 32) } else { (64, 8) };
            let left = ArrayType::new_static(data_type, [m, k]);
            let right = ArrayType::new_static(data_type, [k, n]);
            let definition = match product {
                Product::TensorMemory => tensor_memory::definition(&left, &right).unwrap(),
                Product::Wgmma => {
                    let operation = GpuOperation::Wgmma { accumulate: false };
                    matrix_product(&[left, right], m, n, KernelOperation::Extension(operation))
                }
                Product::Dot => {
                    let dot = DotOperation::matmul().with_accumulation_type(DataType::F32);
                    matrix_product(&[left, right], m, n, ArrayOperation::Dot(dot).into())
                }
                Product::ScaledDot => {
                    let left_scale = ArrayType::new_static(data_type, [m, k / 16]);
                    let right_scale = ArrayType::new_static(data_type, [k / 8, n]);
                    let dimensions = DotOperation::matmul().dimensions().clone();
                    let dot = ScaledDotOperation::new(dimensions, DataType::F32, true, true);
                    matrix_product(&[left, right, left_scale, right_scale], m, n, ArrayOperation::ScaledDot(dot).into())
                }
            };

            let mut options = MosaicOptions::default().with_launch(Launch::new(128).unwrap());
            if matches!(product, Product::Dot | Product::ScaledDot) {
                options = options.with_mma(Mma::Wgmma);
            }
            let mut schedule = KernelSchedule::default();
            if !tensor {
                schedule = schedule.with_pipeline_stages(NonZeroUsize::new(stages).unwrap());
            }
            let kernel = definition.verify().unwrap();
            let compiled = kernel.compile(&Compiler, &target, &options, &schedule);
            let supported =
                if tensor { matches!(capability, (10, 0 | 1 | 3 | 7) | (11, 0)) } else { capability == (9, 0) };
            if !supported {
                // Explicit GPU instructions report missing operation support. A portable dot requests WGMMA
                // through the compiler options, so the same target mismatch invalidates that configuration.
                let wgmma = "`wgmma` requires compute capability `9.0` and exactly 128 threads per block";
                match product {
                    Product::TensorMemory => assert!(matches!(
                        compiled,
                        Err(KernelCompilationError::Unsupported { operation: "mosaic_gpu.tmem", requested, .. })
                            if requested == "`tcgen05` requires compute capability 10.0, 10.1, 10.3, 10.7, or 11.0 \
                                             in the pinned compiler",
                    )),
                    Product::Dot | Product::ScaledDot => assert!(matches!(
                        compiled,
                        Err(KernelCompilationError::Compiler(MosaicError::Invalid { message })) if message == wgmma,
                    )),
                    Product::Wgmma => assert!(matches!(
                        compiled,
                        Err(KernelCompilationError::Unsupported { operation: "mosaic_gpu.wgmma", requested, .. })
                            if requested == wgmma,
                    )),
                }
                continue;
            }
            let compiled = compiled.unwrap();
            let Some(client) = client else { continue };

            // Vary every row and column while keeping partial sums exact in F32 for any reduction order.
            let mut a = (0..m * k).map(|i| ((i + i / 23 + i / 13) % 9) as f32 - 4.0).collect::<Vec<_>>();
            let mut b = (0..k * n).map(|i| ((i + i / 11) % 7) as f32 - 3.0).collect::<Vec<_>>();
            let bytes = |values: &[f32]| {
                values
                    .iter()
                    .flat_map(|&value| match data_type {
                        DataType::F16 => f16::from_f32(value).to_ne_bytes(),
                        DataType::BF16 => bf16::from_f32(value).to_ne_bytes(),
                        _ => unreachable!(),
                    })
                    .collect()
            };
            let mut inputs = vec![bytes(&a), bytes(&b)];
            if matches!(product, Product::ScaledDot) {
                // Use distinct block spans and scales that force BF16 rounding before the multiply.
                let scale = |i: usize| (1.0 + (i % 5) as f32 / 128.0) * if i.is_multiple_of(2) { 1.0 } else { -1.0 };
                let left = (0..m * (k / 16)).map(scale).collect::<Vec<_>>();
                let right = (0..(k / 8) * n).map(scale).collect::<Vec<_>>();
                inputs.extend([bytes(&left), bytes(&right)]);
                for (i, value) in a.iter_mut().enumerate() {
                    *value = bf16::from_f32(*value * left[i / 16]).to_f32();
                }
                for (i, value) in b.iter_mut().enumerate() {
                    *value = bf16::from_f32(*value * right[i / n / 8 * n + i % n]).to_f32();
                }
            }

            let expected = (0..m * n)
                .map(|i| (0..k).map(|j| a[i / n * k + j] * b[j * n + i % n]).sum::<f32>())
                .collect::<Vec<_>>();
            eprintln!(
                "{capability:?} {product:?} {data_type:?} {m}x{k}x{n}, stages={stages}, shared memory={} bytes",
                compiled.shared_memory_bytes()
            );
            let output =
                execute_definition(client, &definition, inputs, target.clone(), options, Execution::Reload(schedule))
                    .unwrap();
            assert_eq!(output, expected);
        }
    }

    #[test]
    fn test_native_products() {
        for (major, minor) in [(9, 0), (10, 0), (10, 1), (10, 3), (10, 7), (11, 0), (12, 1)] {
            check_native_products(Target::new(major, minor).unwrap(), None);
        }
    }

    #[test]
    fn test_native_products_on_cuda() {
        if env::var("RYFT_PJRT_RUN_MOSAIC_GPU_KERNELS").as_deref() != Ok("1") {
            return;
        }
        let mut checked = false;
        test_for_each_platform(|_plugin, client, platform| {
            if matches!(platform, TestPlatform::Cuda12 | TestPlatform::Cuda13) {
                check_native_products(device_target(client), Some(client));
                checked = true;
            }
        });
        assert!(checked, "expected a CUDA device for Mosaic native product qualification");
    }

    #[test]
    fn test_async_copy_on_cuda() {
        execute_on_cuda(async_copy_case);
    }

    #[test]
    fn test_parallel_sum_on_cuda() {
        if env::var("RYFT_PJRT_RUN_MOSAIC_GPU_KERNELS").ok().as_deref() != Some("1") {
            return;
        }
        let mut executed = false;
        test_for_each_platform(|_plugin, client, platform| {
            if matches!(platform, TestPlatform::Cuda12 | TestPlatform::Cuda13) {
                for programs in [3, 29] {
                    for _ in 0..3 {
                        let case = parallel_sum_case(programs);
                        let expected = case.expected.elements::<f32>().unwrap();
                        assert_eq!(execute_case(client, case, MosaicOptions::default()).unwrap(), expected);
                    }
                }
                executed = true;
            }
        });
        assert!(executed, "enabled Mosaic atomic qualification did not execute CUDA");
    }

    #[test]
    #[ignore = "device assertion failure must run in a separate process after positive GPU tests"]
    fn test_assertion_failure_on_cuda() {
        assert_eq!(env::var("RYFT_PJRT_RUN_MOSAIC_GPU_ASSERTION_FAILURE").as_deref(), Ok("1"));
        require_cuda();
        test_for_each_platform(|_plugin, client, platform| {
            if matches!(platform, TestPlatform::Cuda12 | TestPlatform::Cuda13) {
                let r#type = ArrayType::new_static(DataType::F32, [1]);
                let operation = KernelCallOperation::new(
                    Grid::new(vec![]).unwrap(),
                    vec![KernelParameter::whole_array(r#type.clone(), KernelParameterAccess::ReadWrite).unwrap()],
                )
                .unwrap();
                let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _)| {
                    let context = references[0].context();
                    let invalid = context.lift(ArrayIrValue::Array(Array::scalar(-1i64)?))?;
                    context.bind(
                        ArrayIrOperation::DimensionFromScalar(DimensionFromScalarOperation::new(
                            DimensionVariable::new("checked", DimensionBounds::new(0, Some(2))?).into(),
                        )),
                        vec![],
                        &[invalid],
                    )?;
                    references[0].write(&references[0].read()?)
                })
                .unwrap();
                let error = execute_definition(
                    client,
                    &definition,
                    vec![1.0f32.to_le_bytes().to_vec()],
                    device_target(client),
                    MosaicOptions::default(),
                    Execution::Once,
                )
                .unwrap_err()
                .to_string();
                assert!(
                    error.contains("CUDA_ERROR_LAUNCH_FAILED") || error.contains("CUDA_ERROR_ILLEGAL_INSTRUCTION"),
                    "{error}",
                );
            }
        });
    }
}

#[cfg(feature = "cutile")]
mod cutile {
    use std::env;
    use std::path::PathBuf;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};

    use pretty_assertions::assert_eq;
    use ryft_core::{
        AddOperation, ArrayIrOperation, ArrayIrType, ArrayOperation, CompareOperation, ComparisonDirection,
        CompilationCacheDomain, CompilationTracer, ConstantOperation, ConvertElementTypeOperation, Device, DeviceMesh,
        DimensionBounds, DimensionFromScalarOperation, DimensionToScalarOperation, DimensionType, DotOperation,
        LogicalMesh, LogisticOperation, MaxOperation, MeshAxis, MeshAxisType, MinOperation, NotOperation, PowOperation,
        ReduceOperation, ReductionKind, ShardMapOptions, Sharding, ShardingDimension,
        StagedFunction as CoreStagedFunction, Typed, bf16, f8e4m3fn, f8e5m2, f16, shard_map,
    };
    use ryft_cuda::kernels::cutile::{CompiledKernel, Compiler, Options as CuTileOptions, Target};
    use ryft_cuda::xla::CuTileCustomCallAdapter;
    use ryft_kernels::{
        BoundaryPolicy, GridAxis, KernelCallContext, KernelCompilationError, KernelCompiler, KernelSchedule,
        MappingExpression, MaskedLoadOperation, ParameterWindow,
    };
    use ryft_xla::{
        Array as XlaArray, ArrayCompilationTracer, ArrayTracer, CompilationOptions, CompiledFunction, Error, FromPjrt,
        KernelCompilerBinding, Session, Value, compile,
    };
    use sha2::{Digest, Sha256};

    use crate::tests::{TestPlatform, test_for_each_platform};

    use super::*;

    #[test]
    fn test_aot_on_cuda() {
        if env::var("RYFT_PJRT_RUN_CUTILE_KERNELS").ok().as_deref() != Some("1") {
            return;
        }
        let mut executed = false;
        test_for_each_platform(|plugin, client, platform| {
            if matches!(platform, TestPlatform::Cuda13) {
                let device = client.addressable_devices().unwrap().remove(0);
                let (major, minor) = cuda_compute_capability(&device);
                let tileiras = PathBuf::from(env::var_os("RYFT_CUTILE_TILEIRAS").unwrap());
                let binding = KernelCompilerBinding::new(
                    Compiler::new(tileiras),
                    Target::new(major, minor).unwrap(),
                    CuTileOptions::default(),
                    KernelSchedule::default(),
                    CuTileCustomCallAdapter,
                    1024,
                )
                .unwrap();
                execute_aot_case(plugin, client, binding.clone(), binding, "cutile");
                executed = true;
            }
        });
        assert!(executed, "enabled cuTile AOT qualification did not execute a CUDA platform");
    }

    /// Constructs two ordered updates to one read-write root, retaining the declared input/output alias.
    fn alias_case() -> KernelCase {
        let r#type = ArrayType::new_static(DataType::F32, [67]);
        let call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![KernelParameter::whole_array(r#type.clone(), KernelParameterAccess::ReadWrite).unwrap()],
        )
        .unwrap();
        let ones = Array::from_elements(r#type.clone(), &[1.0f32; 67]).unwrap();
        let definition = KernelDefinition::trace(call, |(references, _)| {
            let context = references[0].context();
            let one = context.bind(ArrayOperation::Constant(ConstantOperation::new(ones)), vec![], &[])?.remove(0);
            let first = context
                .bind(ArrayOperation::Add(AddOperation::new()), vec![], &[references[0].read()?, one.clone()])?
                .remove(0);
            references[0].write(&first)?;
            let second = context
                .bind(ArrayOperation::Add(AddOperation::new()), vec![], &[references[0].read()?, one])?
                .remove(0);
            references[0].write(&second)
        })
        .unwrap();
        let values = (0..67).map(|index| index as f32 - 20.0).collect::<Vec<_>>();
        KernelCase::from_f32(
            "alias",
            definition,
            vec![values.clone()],
            values.into_iter().map(|value| value + 2.0).collect(),
        )
    }

    /// Uses the selected adapter, then disables compilation before manifest and executable restoration.
    pub(super) fn execute_case(
        client: &'static Client<'static>,
        case: KernelCase,
        repeated_input: bool,
    ) -> Result<(), Error> {
        let expected = interpret_case(&case);
        let device = client.addressable_devices().unwrap().remove(0);
        let (major, minor) = cuda_compute_capability(&device);
        let target = Target::new(major, minor).unwrap();
        let cancellation = Arc::new(AtomicBool::new(false));
        let tileiras = PathBuf::from(
            env::var_os("RYFT_CUTILE_TILEIRAS").expect("`RYFT_CUTILE_TILEIRAS` must name the pinned `tileiras`"),
        );
        let compiler = Compiler::new(tileiras).with_cancellation(Arc::clone(&cancellation));
        let schedule = KernelSchedule::default();
        let options = CuTileOptions::default();
        eprintln!(
            "cuTile {}: semantic={}",
            case.name,
            hex::encode(Sha256::digest(case.definition.semantic_key().unwrap()))
        );
        let verified = case.definition.verify_with_limit(1024).unwrap();
        let output = verified.compile(&compiler, &target, &options, &schedule).unwrap();
        let binding =
            KernelCompilerBinding::new(compiler, target, options, schedule, CuTileCustomCallAdapter, 1024).unwrap();
        let mesh = DeviceMesh::new(
            LogicalMesh::new(vec![MeshAxis::new("device", 1, MeshAxisType::Auto).unwrap()]).unwrap(),
            vec![Device::from_pjrt(&device).unwrap()],
        )
        .unwrap();
        // SAFETY: Only the selected cuTile compiler supplies code for this verified fixture. The harness excludes graph
        // capture.
        let producer = unsafe { kernel_session(client) }?;
        let staged = CoreStagedFunction::<Session, Vec<ArrayIrType>, Vec<ArrayIrType>>::stage(
            |_, _, inputs: Vec<CompilationTracer<Session>>| {
                Ok(inputs[0].context().call_kernel(&case.definition, &inputs)?)
            },
            vec![],
            case.definition.operation().input_types(),
            CompilationOptions::new(mesh.clone()).with_kernel_compiler_binding(binding),
        )
        .unwrap();
        let lowered = staged.lower(&producer).unwrap();
        let compiled = lowered.compile(&producer).unwrap();
        let executable_bytes = producer.serialize_program(compiled.program()).unwrap().unwrap();
        cancellation.store(true, Ordering::Release);
        let restored_output =
            CompiledKernel::from_manifest(&verified, output.manifest(), output.artifact().bytes().to_vec()).unwrap();
        assert_eq!(restored_output.artifact().bytes(), output.artifact().bytes());
        assert_eq!(restored_output.arguments(), output.arguments());
        // SAFETY: Only the executable just serialized by the producer is restored. The harness excludes graph capture.
        let runtime_session = unsafe { kernel_session(client) }?;
        let runtime = runtime_session.clone();
        let restored = runtime.deserialize_program(lowered.lowered_program(), &executable_bytes).unwrap().unwrap();
        let executable = compiled.executable().with_compiled_program(Arc::new(restored));
        let mut arrays = case
            .inputs
            .iter()
            .map(|array| {
                XlaArray::from_host_buffer(
                    &runtime_session.with_device_mesh(mesh.clone()),
                    array.r#type().into_owned(),
                    None,
                    None,
                    array.logical_bytes(),
                )
            })
            .collect::<Result<Vec<_>, _>>()?;
        if repeated_input {
            arrays[1] = arrays[0].clone();
        }
        let originals = arrays.clone();
        let results = executable.execute(&runtime, arrays.into_iter().map(Value::Array).collect())?;
        let [Value::Array(result)] = results.as_slice() else { panic!("kernel must return one array") };
        assert_eq!(result.r#type().data_type(), expected.r#type().data_type(), "{}", case.name);
        assert_eq!(result.shape(), expected.r#type().static_shape().unwrap(), "{}", case.name);
        case.comparison.check(case.name, &result.copy_to_host_bytes()?, &expected);
        for (original, input) in originals.iter().zip(&case.inputs) {
            Comparison::ExactBits.check(case.name, &original.copy_to_host_bytes()?, input);
        }
        eprintln!(
            "cuTile {}: cubin={}; manifest={}; executable={}; compiler canceled before reload",
            case.name,
            hex::encode(Sha256::digest(output.artifact().bytes())),
            hex::encode(Sha256::digest(output.manifest())),
            hex::encode(Sha256::digest(&executable_bytes)),
        );
        if let Some(directory) = env::var_os("RYFT_CUTILE_ARTIFACT_DIRECTORY") {
            let directory = PathBuf::from(directory);
            std::fs::create_dir_all(&directory).unwrap();
            let name = if repeated_input { "repeated_input" } else { case.name };
            std::fs::write(directory.join(format!("{name}.cubin")), output.artifact().bytes()).unwrap();
            std::fs::write(directory.join(format!("{name}.json")), output.manifest()).unwrap();
            std::fs::write(directory.join(format!("{name}.executable")), executable_bytes).unwrap();
        }
        Ok(())
    }

    /// Selects the pinned CUDA platform explicitly; an enabled GPU request cannot pass without executing it.
    fn run(make_case: fn() -> KernelCase, repeated_input: bool) {
        if env::var("RYFT_PJRT_RUN_CUTILE_KERNELS").ok().as_deref() != Some("1") {
            return;
        }
        let mut executed = false;
        test_for_each_platform(|_plugin, client, platform| {
            if matches!(platform, TestPlatform::Cuda13) {
                let mut case = make_case();
                if repeated_input {
                    case.inputs[1] = case.inputs[0].clone();
                    let values = case.inputs[0]
                        .elements::<f32>()
                        .unwrap()
                        .into_iter()
                        .map(|value| value * 2.0)
                        .collect::<Vec<_>>();
                    case.expected = Array::from_elements(case.expected.r#type().into_owned(), &values).unwrap();
                }
                execute_case(client, case, repeated_input).unwrap();
                executed = true;
            }
        });
        assert!(executed, "cuTile qualification requires the `cuda-13` feature and a CUDA device");
    }

    /// Reuses the generated Mosaic definitions and the existing compile, reload, completion, and oracle checks.
    #[test]
    fn test_generated_vectors_on_cuda() {
        if env::var("RYFT_PJRT_RUN_CUTILE_KERNELS").ok().as_deref() != Some("1") {
            return;
        }
        let mut executed = false;
        test_for_each_platform(|_plugin, client, platform| {
            if matches!(platform, TestPlatform::Cuda13) {
                for case in generated_vector_cases() {
                    execute_case(client, case, false).unwrap();
                }
                executed = true;
            }
        });
        assert!(executed, "enabled generated cuTile qualification did not execute CUDA");
    }

    #[test]
    fn test_vector_add_on_cuda() {
        run(vector_add_case, false);
    }

    #[test]
    fn test_sum_on_cuda() {
        run(sum_case, false);
    }

    #[test]
    fn test_matmul_on_cuda() {
        run(matmul_case, false);
        run(matmul_tail_case, false);
    }

    #[test]
    fn test_masked_blocked_matmul_on_cuda() {
        // Exercise the sequential contraction grid with the same non-zero edge tiles as the tiled loop.
        run(
            || {
                let mut case = matmul_tail_case();
                case.name = "masked_blocked_matmul";
                case.definition =
                    masked_blocked_matmul::definition(&case.inputs[0].r#type(), &case.inputs[1].r#type()).unwrap();
                case
            },
            false,
        );
    }

    #[test]
    fn test_scratch_copy_on_cuda() {
        run(scratch_copy_case, false);
    }

    #[test]
    fn test_async_copy_on_cuda() {
        run(async_copy_case, false);
    }

    #[test]
    fn test_matmul_precision_on_cuda() {
        run(precision_case, false);
    }

    #[test]
    fn test_batched_vector_add_on_cuda() {
        run(batched_case, false);
    }

    #[test]
    fn test_alias_on_cuda() {
        run(alias_case, false);
    }

    #[test]
    fn test_repeated_input_on_cuda() {
        run(vector_add_case, true);
    }

    #[test]
    fn test_shard_map_on_cuda() {
        if env::var("RYFT_PJRT_RUN_CUTILE_KERNELS").ok().as_deref() != Some("1") {
            return;
        }
        let mut executed = false;
        test_for_each_platform(|_plugin, client, platform| {
            if matches!(platform, TestPlatform::Cuda13) {
                let device = client.addressable_devices().unwrap().remove(0);
                let (major, minor) = cuda_compute_capability(&device);
                let target = Target::new(major, minor).unwrap();
                let compiler = Compiler::new(PathBuf::from(env::var_os("RYFT_CUTILE_TILEIRAS").unwrap()));
                let binding = KernelCompilerBinding::new(
                    compiler,
                    target,
                    CuTileOptions::default(),
                    KernelSchedule::default(),
                    CuTileCustomCallAdapter,
                    1024,
                )
                .unwrap();
                let logical_mesh =
                    LogicalMesh::new(vec![MeshAxis::new("device", 1, MeshAxisType::Manual).unwrap()]).unwrap();
                let sharding =
                    Sharding::new(logical_mesh.clone(), vec![ShardingDimension::sharded(["device"])]).unwrap();
                let r#type = ArrayType::new_static(DataType::F32, [17]).with_sharding(sharding.clone()).unwrap();
                let mesh = DeviceMesh::new(logical_mesh.clone(), vec![Device::from_pjrt(&device).unwrap()]).unwrap();
                // SAFETY: The local cuTile compiler supplies the shard-local kernel and its buffer ABI. The test never
                // captures graphs.
                let session = unsafe { kernel_session(client) }.unwrap();
                let compiled: CompiledFunction<ArrayType, ArrayType> = compile(
                    |input: ArrayCompilationTracer| {
                        shard_map(
                            |local: ArrayTracer| {
                                // The kernel is physical, and its call accepts the local shard as it is placed.
                                let physical = local.r#type().into_owned().with_sharding(None::<Sharding>).unwrap();
                                let ones = Array::from_elements(physical.clone(), &[1.0f32; 17]).unwrap();
                                let definition: KernelDefinition = KernelDefinition::trace(
                                    KernelCallOperation::new(
                                        Grid::new(vec![]).unwrap(),
                                        vec![
                                            KernelParameter::whole_array(physical, KernelParameterAccess::ReadWrite)
                                                .unwrap(),
                                        ],
                                    )
                                    .unwrap(),
                                    |(references, _)| {
                                        // The kernel adds one, so that the expected output can only come from
                                        // running it. A plain copy would also pass if the call were skipped.
                                        let context = references[0].context();
                                        let one = ConstantOperation::new(ones.clone());
                                        let one = context.bind(ArrayOperation::Constant(one), vec![], &[])?.remove(0);
                                        let sum = context
                                            .bind(
                                                ArrayOperation::Add(AddOperation::new()),
                                                vec![],
                                                &[references[0].read()?, one],
                                            )?
                                            .remove(0);
                                        references[0].write(&sum)
                                    },
                                )
                                .unwrap();
                                let context = local.value().context();
                                Ok(context.call_projected_kernel(&definition, std::slice::from_ref(&local))?.remove(0))
                            },
                            input,
                            logical_mesh.clone(),
                            sharding.clone(),
                            sharding.clone(),
                            ShardMapOptions::new(),
                        )
                        .unwrap()
                    },
                    r#type.clone(),
                    &session,
                    CompilationOptions::new(mesh.clone()).with_kernel_compiler_binding(binding),
                )
                .unwrap();
                let values = (0..17).map(|value| value as f32 - 8.0).collect::<Vec<_>>();
                let expected = values.iter().map(|value| value + 1.0).collect::<Vec<_>>();
                let input = XlaArray::from_host_buffer(
                    &session.with_device_mesh(mesh),
                    r#type,
                    None,
                    None,
                    values.iter().flat_map(|value| value.to_ne_bytes()).collect::<Vec<_>>(),
                )
                .unwrap();
                let output = compiled.executable().execute(&session, input).unwrap();
                let bytes = output
                    .device_shard(device.id().unwrap())
                    .unwrap()
                    .buffer()
                    .unwrap()
                    .copy_to_host(None)
                    .unwrap()
                    .r#await()
                    .unwrap();
                let (words, remainder) = bytes.as_chunks::<4>();
                assert!(remainder.is_empty());
                let actual = words.iter().copied().map(f32::from_ne_bytes).collect::<Vec<_>>();
                assert_eq!(actual, expected);
                executed = true;
            }
        });
        assert!(executed, "cuTile shard-map qualification requires the `cuda-13` feature and a CUDA device");
    }

    /// Builds one whole-array operation and supplies independently chosen expected elements.
    fn operation_case(
        name: &'static str,
        operation: ArrayOperation<Array>,
        inputs: Vec<Array>,
        expected: Array,
    ) -> KernelCase {
        let mut parameters = inputs
            .iter()
            .map(|input| {
                KernelParameter::whole_array(input.r#type().into_owned(), KernelParameterAccess::ReadOnly).unwrap()
            })
            .collect::<Vec<_>>();
        parameters.push(
            KernelParameter::whole_array(expected.r#type().into_owned(), KernelParameterAccess::WriteOnly).unwrap(),
        );
        let call = KernelCallOperation::new(Grid::new(vec![]).unwrap(), parameters).unwrap();
        let definition = KernelDefinition::trace(call, |(references, _)| {
            let (output, inputs) = references.split_last().unwrap();
            let operands = inputs.iter().map(|input| input.read()).collect::<Result<Vec<_>, _>>()?;
            let result = output.context().bind(operation, vec![], &operands)?.remove(0);
            output.write(&result)
        })
        .unwrap();
        KernelCase { name, definition, inputs, expected, comparison: Comparison::ExactBits }
    }

    /// A U32 scalar covers the entire accepted domain without a dynamic assertion. Preserve its high bit.
    fn dimension_case() -> KernelCase {
        let input = Array::scalar(u32::MAX).unwrap();
        let expected = Array::scalar(i64::from(u32::MAX)).unwrap();
        let call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![
                KernelParameter::whole_array(input.r#type().into_owned(), KernelParameterAccess::ReadOnly).unwrap(),
                KernelParameter::whole_array(expected.r#type().into_owned(), KernelParameterAccess::WriteOnly).unwrap(),
            ],
        )
        .unwrap();
        let definition = KernelDefinition::trace(call, |(references, _)| {
            let context = references[0].context();
            let decode = DimensionFromScalarOperation::new(DimensionType::new("extent", DimensionBounds::unbounded()));
            let value = context
                .bind(ArrayIrOperation::DimensionFromScalar(decode), vec![], &[references[0].read()?])?
                .remove(0);
            let result = context
                .bind(ArrayIrOperation::DimensionToScalar(DimensionToScalarOperation), vec![], &[value])?
                .remove(0);
            references[1].write(&result)
        })
        .unwrap();
        KernelCase {
            name: "u32_dimension",
            definition,
            inputs: vec![input],
            expected,
            comparison: Comparison::ExactBits,
        }
    }

    /// Copies two distinct elements on the sequential axis; the i64 coordinate indexes both windows.
    fn sequential_copy_case() -> KernelCase {
        let input = Array::vector(vec![3i32, 7]).unwrap();
        let r#type = input.r#type().into_owned();
        let window = ParameterWindow::BlockIndices {
            block_shape: vec![1],
            boundary: BoundaryPolicy::InBounds,
            indices: vec![MappingExpression::GridCoordinate(0)],
        };
        let call = KernelCallOperation::from_windows(
            Grid::new(vec![GridAxis::sequential(2usize)]).unwrap(),
            vec![
                (r#type.clone(), KernelParameterAccess::ReadOnly, window.clone()),
                (r#type, KernelParameterAccess::WriteOnly, window),
            ],
            vec![],
        )
        .unwrap();
        let definition =
            KernelDefinition::trace(call, |(references, _)| references[1].write(&references[0].read()?)).unwrap();
        KernelCase {
            name: "sequential_copy",
            definition,
            inputs: vec![input.clone()],
            expected: input,
            comparison: Comparison::ExactBits,
        }
    }

    /// Fills two masked lanes with distinct runtime values supplied by a second input.
    fn tile_padding_case() -> KernelCase {
        let input = Array::vector(vec![10i32, 20, 30, 40]).unwrap();
        let fill = Array::vector(vec![-1i32, -2, -3, -4]).unwrap();
        let mask = Array::vector(vec![true, false, true, false]).unwrap();
        let expected = Array::vector(vec![10i32, -2, 30, -4]).unwrap();
        let call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![
                KernelParameter::whole_array(input.r#type().into_owned(), KernelParameterAccess::ReadOnly).unwrap(),
                KernelParameter::whole_array(fill.r#type().into_owned(), KernelParameterAccess::ReadOnly).unwrap(),
                KernelParameter::whole_array(mask.r#type().into_owned(), KernelParameterAccess::ReadOnly).unwrap(),
                KernelParameter::whole_array(expected.r#type().into_owned(), KernelParameterAccess::WriteOnly).unwrap(),
            ],
        )
        .unwrap();
        let definition = KernelDefinition::trace(call, |(references, _)| {
            let operands = [references[0].clone(), references[2].read()?, references[1].read()?];
            let value = references[0].context().bind(MaskedLoadOperation::new(), vec![], &operands)?.remove(0);
            references[3].write(&value)
        })
        .unwrap();
        KernelCase {
            name: "non_uniform_gather_padding",
            definition,
            inputs: vec![input, fill, mask],
            expected,
            comparison: Comparison::ExactBits,
        }
    }

    /// Exercises the numerical edge cases that select different cuTile operations, types, and NaN rules.
    fn typed_cases() -> Vec<KernelCase> {
        let lhs_nan = f32::from_bits(0xffc0_1234);
        let rhs_nan = f32::from_bits(0x7fc0_5678);
        let extrema = vec![
            Array::vector(vec![lhs_nan, 1.0, lhs_nan, -0.0, 0.0]).unwrap(),
            Array::vector(vec![1.0, rhs_nan, rhs_nan, 0.0, -0.0]).unwrap(),
        ];
        let promoted =
            vec![Array::vector(vec![-1i32, i32::MAX]).unwrap(), Array::vector(vec![2u32, u32::MAX]).unwrap()];
        let mut cases = vec![
            dimension_case(),
            sequential_copy_case(),
            tile_padding_case(),
            operation_case(
                "mixed_i32_u32",
                ArrayOperation::Add(AddOperation::new()),
                promoted.clone(),
                Array::vector(vec![1i64, 6442450942]).unwrap(),
            ),
            operation_case(
                "mixed_i32_u32_compare",
                ArrayOperation::Compare(CompareOperation::new(ComparisonDirection::LessThan)),
                promoted,
                Array::vector(vec![true, true]).unwrap(),
            ),
            operation_case(
                "mixed_i64_u64",
                ArrayOperation::Add(AddOperation::new()),
                vec![Array::scalar(-2i64).unwrap(), Array::scalar(3u64).unwrap()],
                Array::scalar(1f64).unwrap(),
            ),
            operation_case(
                "mixed_i64_f16",
                ArrayOperation::Add(AddOperation::new()),
                vec![Array::scalar(-2i64).unwrap(), Array::scalar(f16::from_f32(2.5)).unwrap()],
                Array::scalar(f16::from_f32(0.5)).unwrap(),
            ),
            operation_case(
                "minimum",
                ArrayOperation::Min(MinOperation::new()),
                extrema.clone(),
                Array::vector(vec![lhs_nan, rhs_nan, lhs_nan, -0.0, -0.0]).unwrap(),
            ),
            operation_case(
                "maximum",
                ArrayOperation::Max(MaxOperation::new()),
                extrema,
                Array::vector(vec![lhs_nan, rhs_nan, lhs_nan, 0.0, 0.0]).unwrap(),
            ),
            operation_case(
                "float_boolean",
                ArrayOperation::ConvertElementType(ConvertElementTypeOperation::new(DataType::Boolean, false)),
                vec![Array::vector(vec![lhs_nan, f32::NEG_INFINITY, f32::INFINITY, -0.25, -0.0, 0.0]).unwrap()],
                Array::vector(vec![true, true, true, true, false, false]).unwrap(),
            ),
            operation_case(
                "integer_boolean",
                ArrayOperation::ConvertElementType(ConvertElementTypeOperation::new(DataType::Boolean, false)),
                vec![Array::vector(vec![0i32, 1, 2, -2, i32::MIN, i32::MAX]).unwrap()],
                Array::vector(vec![false, true, true, true, true, true]).unwrap(),
            ),
            operation_case(
                "f16_sum",
                ArrayOperation::Reduce(ReduceOperation::new(vec![0], ReductionKind::Sum)),
                vec![Array::vector([2048.0, 1.0, -2048.0].map(f16::from_f32).to_vec()).unwrap()],
                Array::scalar(f16::from_f32(1.0)).unwrap(),
            ),
            operation_case(
                "bf16_sum",
                ArrayOperation::Reduce(ReduceOperation::new(vec![0], ReductionKind::Sum)),
                vec![Array::vector([256.0, 1.0, -256.0].map(bf16::from_f32).to_vec()).unwrap()],
                Array::scalar(bf16::from_f32(1.0)).unwrap(),
            ),
            operation_case(
                "f16_dot",
                ArrayOperation::Dot(DotOperation::matmul()),
                vec![
                    Array::from_elements(ArrayType::new_static(DataType::F16, [1, 2]), &[f16::from_f32(256.0); 2])
                        .unwrap(),
                    Array::from_elements(
                        ArrayType::new_static(DataType::F16, [2, 1]),
                        &[256.0, -256.0].map(f16::from_f32),
                    )
                    .unwrap(),
                ],
                Array::from_elements(ArrayType::new_static(DataType::F16, [1, 1]), &[f16::from_f32(0.0)]).unwrap(),
            ),
        ];
        for (name, kind, zero) in
            [("minimum_over_axis", ReductionKind::Min, -0f32), ("maximum_over_axis", ReductionKind::Max, 0f32)]
        {
            let input = Array::from_elements(
                ArrayType::new_static(DataType::F32, [2, 3]),
                &[lhs_nan, rhs_nan, 1.0, -0.0, 0.0, -0.0],
            )
            .unwrap();
            let mut case = operation_case(
                name,
                ArrayOperation::Reduce(ReduceOperation::new(vec![1], kind)),
                vec![input],
                Array::vector(vec![f32::NAN, zero]).unwrap(),
            );
            case.comparison = Comparison::F32Reduction;
            cases.push(case);
        }
        for (name, operation, expected) in [
            ("boolean_minimum", ArrayOperation::Min(MinOperation::new()), vec![false, false, false, true]),
            ("boolean_maximum", ArrayOperation::Max(MaxOperation::new()), vec![false, true, true, true]),
        ] {
            let lhs = Array::vector(vec![false, false, true, true]).unwrap();
            let rhs = Array::vector(vec![false, true, false, true]).unwrap();
            cases.push(operation_case(name, operation, vec![lhs, rhs], Array::vector(expected).unwrap()));
        }
        for (name, size) in [("scalar_tile_dot_precision", 1), ("matrix_tile_dot_precision", 32)] {
            let r#type = ArrayType::new_static(DataType::F32, [size, size]);
            let mut left = vec![0f32; size * size];
            let mut right = vec![0f32; size * size];
            let lhs = 1.0f32 + 1.0 / 4096.0;
            let rhs = 1.0f32 + 1.0 / 8192.0;
            for index in 0..size {
                left[index * size] = lhs;
                right[index] = rhs;
            }
            let expected = Array::from_elements(r#type.clone(), &vec![lhs * rhs; size * size]).unwrap();
            let inputs = vec![
                Array::from_elements(r#type.clone(), &left).unwrap(),
                Array::from_elements(r#type, &right).unwrap(),
            ];
            let mut case = operation_case(name, ArrayOperation::Dot(DotOperation::matmul()), inputs, expected);
            case.comparison = Comparison::DefaultDot;
            cases.push(case);
        }
        let identity = Array::vector(vec![f16::from_bits(0xfe42), f16::NEG_ZERO]).unwrap();
        cases.push(operation_case(
            "minimum_no_axes",
            ArrayOperation::Reduce(ReduceOperation::new(vec![], ReductionKind::Min)),
            vec![identity.clone()],
            identity,
        ));

        // Each row ends with one live column in its third block. Distinct values expose skipped or repeated columns.
        let elements = 0i64..2 * 2049;
        cases.push(operation_case(
            "padded_complement_i64",
            ArrayOperation::Not(NotOperation::new()),
            vec![Array::matrix(2, 2049, elements.clone().collect()).unwrap()],
            Array::matrix(2, 2049, elements.map(|value| !value).collect()).unwrap(),
        ));

        let left = Array::from_elements(ArrayType::new_static(DataType::F32, [32, 64]), &[1f32; 32 * 64]).unwrap();
        let right = Array::from_elements(ArrayType::new_static(DataType::F32, [64, 32]), &[2f32; 64 * 32]).unwrap();
        let definition = blocked_matmul::definition(&left.r#type(), &right.r#type()).unwrap();
        cases.push(KernelCase {
            name: "blocked_matmul",
            definition,
            inputs: vec![left, right],
            expected: Array::from_elements(ArrayType::new_static(DataType::F32, [32, 32]), &[128f32; 32 * 32]).unwrap(),
            comparison: Comparison::ExactBits,
        });

        // Pair each input with its signed and unsigned results. The largest in-range f64 values lie 1024 and
        // 2048 below the respective exclusive upper bounds because neither integer maximum is representable.
        let signed_limit = 2f64.powi(63);
        let unsigned_limit = 2f64.powi(64);
        let conversions = [
            (f64::NAN, 0, 0),
            (-f64::NAN, 0, 0),
            (f64::NEG_INFINITY, i64::MIN, 0),
            ((-signed_limit).next_down(), i64::MIN, 0),
            (-signed_limit, i64::MIN, 0),
            ((-signed_limit).next_up(), i64::MIN + 1024, 0),
            (-1.75, -1, 0),
            (0f64.next_down(), 0, 0),
            (-0.0, 0, 0),
            (0.0, 0, 0),
            (0f64.next_up(), 0, 0),
            (1.75, 1, 1),
            (signed_limit.next_down(), i64::MAX - 1023, (1u64 << 63) - 1024),
            (signed_limit, i64::MAX, 1u64 << 63),
            (signed_limit.next_up(), i64::MAX, (1u64 << 63) + 2048),
            (unsigned_limit.next_down(), i64::MAX, u64::MAX - 2047),
            (unsigned_limit, i64::MAX, u64::MAX),
            (unsigned_limit.next_up(), i64::MAX, u64::MAX),
            (f64::INFINITY, i64::MAX, u64::MAX),
        ];
        let input = Array::vector(conversions.iter().map(|&(value, _, _)| value).collect()).unwrap();
        cases.push(operation_case(
            "f64_to_i64_saturation",
            ArrayOperation::ConvertElementType(ConvertElementTypeOperation::new(DataType::I64, false)),
            vec![input.clone()],
            Array::vector(conversions.iter().map(|&(_, signed, _)| signed).collect()).unwrap(),
        ));
        cases.push(operation_case(
            "f64_to_u64_saturation",
            ArrayOperation::ConvertElementType(ConvertElementTypeOperation::new(DataType::U64, false)),
            vec![input],
            Array::vector(conversions.iter().map(|&(_, _, unsigned)| unsigned).collect()).unwrap(),
        ));

        let fp8_e4m3_inputs = vec![
            0.0f32,
            -0.0,
            448.0,
            464.0,
            -464.0,
            465.0,
            -465.0,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::from_bits(0x7fc0_0000),
            f32::from_bits(0xffc0_0000),
            1.5,
        ];
        let fp8_e4m3_expected =
            fp8_e4m3_inputs.iter().map(|&value| f8e4m3fn::from_f32(value).unwrap()).collect::<Vec<_>>();
        cases.push(operation_case(
            "f32_to_f8e4m3fn_overflow",
            ArrayOperation::ConvertElementType(ConvertElementTypeOperation::new(DataType::F8E4M3FN, false)),
            vec![Array::vector(fp8_e4m3_inputs).unwrap()],
            Array::vector(fp8_e4m3_expected).unwrap(),
        ));
        let fp8_e5m2_inputs = vec![
            0.0f32,
            -0.0,
            57344.0,
            61439.0,
            61440.0,
            -61440.0,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::from_bits(0x7fc0_0000),
            f32::from_bits(0xffc0_0000),
            1.5,
            -2.5,
        ];
        let fp8_e5m2_expected =
            fp8_e5m2_inputs.iter().map(|&value| f8e5m2::from_f32(value).unwrap()).collect::<Vec<_>>();
        cases.push(operation_case(
            "f32_to_f8e5m2_overflow",
            ArrayOperation::ConvertElementType(ConvertElementTypeOperation::new(DataType::F8E5M2, false)),
            vec![Array::vector(fp8_e5m2_inputs).unwrap()],
            Array::vector(fp8_e5m2_expected).unwrap(),
        ));
        let pow_bases = vec![-2.0f32, -2.0, -2.0, 0.0, -0.0, -0.0, 2.0, -4.0];
        let pow_exponents = vec![2.0f32, 3.0, 0.5, 0.0, 2.0, 3.0, -2.0, -2.0];
        let pow_expected = vec![4.0f32, -8.0, f32::NAN, 1.0, 0.0, -0.0, 0.25, 0.0625];
        let mut pow_case = operation_case(
            "pow_f32_special",
            ArrayOperation::Pow(PowOperation::new()),
            vec![Array::vector(pow_bases).unwrap(), Array::vector(pow_exponents).unwrap()],
            Array::vector(pow_expected).unwrap(),
        );
        pow_case.comparison = Comparison::F32Reduction;
        cases.push(pow_case);
        cases.push(operation_case(
            "logistic_f32_vector",
            ArrayOperation::Logistic(LogisticOperation::new()),
            vec![Array::vector(vec![-110.0f32, 0.0, 100.0, f32::INFINITY]).unwrap()],
            Array::vector(vec![0.0f32, 0.5, 1.0, 1.0]).unwrap(),
        ));
        cases.push(operation_case(
            "i32_to_boolean_vector",
            ArrayOperation::ConvertElementType(ConvertElementTypeOperation::new(DataType::Boolean, false)),
            vec![Array::vector(vec![0i32, 1, -1, i32::MIN, i32::MAX]).unwrap()],
            Array::vector(vec![false, true, true, true, true]).unwrap(),
        ));
        let f16_fp8_inputs = [0.0f32, 464.0, 465.0, 61440.0, -61440.0, f32::INFINITY, f32::NAN]
            .into_iter()
            .map(f16::from_f32)
            .collect::<Vec<_>>();
        cases.push(operation_case(
            "f16_to_f8e5m2_overflow",
            ArrayOperation::ConvertElementType(ConvertElementTypeOperation::new(DataType::F8E5M2, false)),
            vec![Array::vector(f16_fp8_inputs.clone()).unwrap()],
            Array::vector(f16_fp8_inputs.iter().map(|&value| f8e5m2::from_f32(value.to_f32()).unwrap()).collect())
                .unwrap(),
        ));
        let bf16_fp8_inputs = [0.0f32, 464.0, 468.0, -468.0, f32::NEG_INFINITY, f32::NAN]
            .into_iter()
            .map(bf16::from_f32)
            .collect::<Vec<_>>();
        cases.push(operation_case(
            "bf16_to_f8e4m3fn_overflow",
            ArrayOperation::ConvertElementType(ConvertElementTypeOperation::new(DataType::F8E4M3FN, false)),
            vec![Array::vector(bf16_fp8_inputs.clone()).unwrap()],
            Array::vector(bf16_fp8_inputs.iter().map(|&value| f8e4m3fn::from_f32(value.to_f32()).unwrap()).collect())
                .unwrap(),
        ));
        let atomic_inputs = (0..384).map(|index| (index % 13) as f32 - 6.0).collect::<Vec<_>>();
        let atomic_expected = 10.0f32 + atomic_inputs.iter().sum::<f32>();
        cases.push(KernelCase {
            name: "parallel_sum_atomic_f32",
            definition: parallel_sum::definition(
                &ArrayType::new_static(DataType::F32, [384]),
                &ArrayType::scalar(DataType::F32),
            )
            .unwrap(),
            inputs: vec![Array::vector(atomic_inputs).unwrap(), Array::scalar(10.0f32).unwrap()],
            expected: Array::scalar(atomic_expected).unwrap(),
            comparison: Comparison::ExactBits,
        });
        cases
    }

    /// Creates kernels whose arrays all use partition views, which cover ranks 1, 3 and 4, narrow data types, tiles of
    /// one row, slices and tile indices inside nested loops and conditions.
    fn complete_tile_cases() -> Vec<KernelCase> {
        #[kernel(grid(i = 4))]
        fn copy_vector(
            #[input(data_type = Boolean, rank = 1)] input: &Array,
            #[output(data_type = Boolean, shape = [16], block = [4], index = [i])] output: &mut Array,
        ) {
            let tiles = input.tiles([4]);
            output.store(tiles.load([i]));
        }

        #[kernel(grid(i = 2, j = 3))]
        fn copy_volume(
            #[input(data_type = F8E4M3FN, rank = 3)] input: &Array,
            #[output(data_type = F8E4M3FN, shape = [4, 3, 4], block = [2, 1, 4], index = [i, j, 0])] output: &mut Array,
        ) {
            let tiles = input.tiles([2, 1, 4]);
            output.store(tiles.load([i, j, 1]));
        }

        #[kernel(grid(group = 2, head = 3))]
        fn copy_heads(
            #[input(data_type = BF16, rank = 4)] input: &Array,
            #[output(data_type = BF16, shape = [4, 3, 1, 4], block = [2, 1, 1, 4], index = [group, head, 0, 0])]
            output: &mut Array,
        ) {
            let tiles = input.tiles([2, 1, 1, 4]);
            output.store(tiles.load([group, head, 1, 0]));
        }

        #[kernel]
        fn select_row(
            #[input(data_type = F32, rank = 2)] rows: &Array,
            #[input(data_type = U8, rank = 0)] row: &Array,
            #[output(data_type = F32, shape = [1, 16])] output: &mut Array,
        ) {
            let tiles = rows.tiles([1, 16]);
            output.store(tiles.load([row.load(), 0]));
        }

        #[kernel]
        fn sum_slice(
            #[input(data_type = F32, rank = 2)] input: &Array,
            #[output(data_type = F32, shape = [16, 16])] output: &mut Array,
        ) {
            let tiles = input.slice([16..48, ..]).tiles([16, 16]);
            let mut total = zeros::<f32>([16, 16]);

            for row in 0..2 {
                for column in 0..2 {
                    if row == column {
                        total += tiles.load([row, column]);
                    }
                }
            }

            output.store(total);
        }

        #[kernel]
        fn sum_products(
            #[input(data_type = BF16, rank = 2)] left: &Array,
            #[input(data_type = BF16, rank = 2)] right: &Array,
            #[input(data_type = U32, rank = 0)] limit: &Array,
            #[output(data_type = F32, shape = [64, 64])] output: &mut Array,
        ) {
            let rows = left.tiles([64, 64]);
            let columns = right.load();
            let count = limit.load();
            let mut total = zeros::<f32>([64, 64]);
            let mut index = 0u32;

            #[bound(2)]
            while index < count {
                total += rows.load([index, 0]).dot::<f32>(columns);
                index += 1u32;
            }

            output.store(total);
        }

        let vector = Array::vector((0..16).map(|index| index % 3 == 0).collect()).unwrap();

        // Both copies select the second group of four elements from each group of eight.
        let volume = (0..96).map(|index| f8e4m3fn::from_f32((index % 32) as f32 - 16.0).unwrap()).collect::<Vec<_>>();
        let heads = (0..96).map(|index| bf16::from_f32(index as f32)).collect::<Vec<_>>();
        let moved_volume = volume.as_chunks::<8>().0.iter().flat_map(|chunk| &chunk[4..]).copied().collect::<Vec<_>>();
        let moved_heads = heads.as_chunks::<8>().0.iter().flat_map(|chunk| &chunk[4..]).copied().collect::<Vec<_>>();
        let volume = Array::from_elements(ArrayType::new_static(DataType::F8E4M3FN, [4, 3, 8]), &volume).unwrap();
        let heads = Array::from_elements(ArrayType::new_static(DataType::BF16, [4, 3, 2, 4]), &heads).unwrap();

        let rows = Array::matrix(256, 16, (0..256 * 16).map(|index| index as f32).collect()).unwrap();
        let row = Array::scalar(200u8).unwrap();
        let selected = Array::matrix(1, 16, (200 * 16..201 * 16).map(|index| index as f32).collect()).unwrap();

        // Add the diagonal tiles of the slice that starts at row 16.
        let matrix = Array::matrix(48, 32, (0..48 * 32).map(|index| index as f32).collect()).unwrap();
        let sums = (0..256)
            .map(|index| {
                let position = (16 + index / 16) * 32 + index % 16;
                (2 * position + 16 * 32 + 16) as f32
            })
            .collect();

        // In the first product, the first two terms encode the row and column. The other 62 terms each add one, giving
        // 128 + 64 * row + column. Every output is distinct and exactly representable.
        let left = (0..128 * 64).map(|index| {
            let row = index / 64;
            let value = if index % 64 == 0 { row % 64 + 1 } else { 1 };
            bf16::from_f32(((1 + row / 64) * value) as f32)
        });
        let left = Array::matrix(128, 64, left.collect()).unwrap();
        let right = (0..64 * 64).map(|index| {
            let value = match index / 64 {
                0 => 64,
                1 => index % 64 + 2,
                _ => 1,
            };
            bf16::from_f32(value as f32)
        });
        let right = Array::matrix(64, 64, right.collect()).unwrap();

        // The unsigned limit exceeds the bound, so both tiles contribute. The second tile is twice the first.
        let limit = Array::scalar(u32::MAX).unwrap();
        let products = (0..64 * 64).map(|index| (3 * (128 + index)) as f32).collect();

        [
            ("complete_tiles_vector", copy_vector::definition(&vector.r#type()).unwrap(), vec![vector.clone()], vector),
            (
                "complete_tiles_volume",
                copy_volume::definition(&volume.r#type()).unwrap(),
                vec![volume],
                Array::from_elements(ArrayType::new_static(DataType::F8E4M3FN, [4, 3, 4]), &moved_volume).unwrap(),
            ),
            (
                "complete_tiles_heads",
                copy_heads::definition(&heads.r#type()).unwrap(),
                vec![heads],
                Array::from_elements(ArrayType::new_static(DataType::BF16, [4, 3, 1, 4]), &moved_heads).unwrap(),
            ),
            (
                "complete_tiles_row",
                select_row::definition(&rows.r#type(), &row.r#type()).unwrap(),
                vec![rows, row],
                selected,
            ),
            (
                "complete_tiles_slice",
                sum_slice::definition(&matrix.r#type()).unwrap(),
                vec![matrix],
                Array::matrix(16, 16, sums).unwrap(),
            ),
            (
                "complete_tiles_products",
                sum_products::definition(&left.r#type(), &right.r#type(), &limit.r#type()).unwrap(),
                vec![left, right, limit],
                Array::matrix(64, 64, products).unwrap(),
            ),
        ]
        .into_iter()
        .map(|(name, definition, inputs, expected)| KernelCase {
            name,
            definition,
            inputs,
            expected,
            comparison: Comparison::ExactBits,
        })
        .collect()
    }

    #[test]
    fn test_complete_tiles() {
        let compiler = Compiler::new(PathBuf::from("/non-existent/ryft/tileiras"));
        let target = Target::new(12, 1).unwrap();
        for case in complete_tile_cases() {
            interpret_case(&case);

            let verified = case.definition.verify().unwrap();
            let report = compiler.report(&verified, &target, &CuTileOptions::default(), &KernelSchedule::default());
            for parameter in 0..=case.inputs.len() {
                report.require_applied(&format!("partition[{parameter}]")).unwrap();
            }
        }
    }

    #[test]
    fn test_checked_dimension_admission() {
        let r#type = ArrayType::scalar(DataType::I64);
        let call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![KernelParameter::whole_array(r#type, KernelParameterAccess::ReadWrite).unwrap()],
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
            let input = references[0].read()?;
            let decode =
                DimensionFromScalarOperation::new(DimensionType::new("checked", DimensionBounds::new(0, Some(2))?));
            references[0].context().bind(
                ArrayIrOperation::DimensionFromScalar(decode),
                vec![],
                std::slice::from_ref(&input),
            )?;
            references[0].write(&input)
        })
        .unwrap();
        let verified = definition.verify().unwrap();
        let compiler = Compiler::new(PathBuf::from("/non-existent/ryft/tileiras"));
        let result = compiler.admit(
            &verified,
            &Target::new(12, 1).unwrap(),
            &CuTileOptions::default(),
            &KernelSchedule::default(),
        );
        assert!(matches!(
            result,
            Err(KernelCompilationError::Unsupported { operation: "dimension_from_scalar", requested, .. })
                if requested
                    == "a running kernel cannot report an invalid index, so prove that the index is valid or limit it \
                        with `Options::with_clamped_indices`",
        ));
    }

    #[test]
    fn test_highest_precision_admission() {
        let case = highest_precision_case();
        let verified = case.definition.verify().unwrap();
        let compiler = Compiler::new(PathBuf::from("/non-existent/ryft/tileiras"));
        let result = compiler.admit(
            &verified,
            &Target::new(12, 1).unwrap(),
            &CuTileOptions::default(),
            &KernelSchedule::default(),
        );
        assert!(matches!(
            result,
            Err(KernelCompilationError::Unsupported { operation: "dot", requested, .. })
                if requested
                    == format!(
                        "precision `{}` has no qualified cuTile MMA conversion",
                        ryft_core::DotPrecision::from(ryft_core::DotInputPrecision::Highest),
                    ),
        ));
    }

    #[test]
    fn test_typed_cases() {
        for case in typed_cases() {
            interpret_case(&case);
        }
    }

    #[test]
    fn test_compile_with_pinned_tileiras() {
        let Some(tileiras) = env::var_os("RYFT_CUTILE_TILEIRAS") else { return };
        let compiler = Compiler::new(PathBuf::from(tileiras));
        let target = Target::new(12, 1).unwrap();
        let mut cases = typed_cases();
        cases.extend(complete_tile_cases());
        cases.push(precision_case());
        let typed = cases.into_iter().map(|case| (case.name, case.definition));
        for (name, definition) in macro_definitions().into_iter().chain(typed) {
            definition
                .verify()
                .unwrap()
                .compile(&compiler, &target, &CuTileOptions::default(), &KernelSchedule::default())
                .unwrap_or_else(|error| panic!("cuTile compilation of {name} failed with {error}"));
            eprintln!("cuTile compiled {name}");
        }
    }

    #[test]
    fn test_typed_cases_on_cuda() {
        if env::var("RYFT_PJRT_RUN_CUTILE_KERNELS").ok().as_deref() != Some("1") {
            return;
        }
        let mut executed = false;
        test_for_each_platform(|_plugin, client, platform| {
            if matches!(platform, TestPlatform::Cuda13) {
                for case in typed_cases().into_iter().chain(complete_tile_cases()) {
                    execute_case(client, case, false).unwrap();
                }
                executed = true;
            }
        });
        assert!(executed, "enabled typed cuTile qualification did not execute CUDA");
    }
}

/// Bounded real-device schedule measurements through [`SessionKernelTuningRunner`](ryft_xla::SessionKernelTuningRunner),
/// followed by an independent oracle check on the winning schedule.
#[cfg(any(feature = "mosaic-gpu", feature = "cutile", feature = "triton"))]
mod tuning {
    use std::env;
    use std::num::NonZeroUsize;
    #[cfg(feature = "cutile")]
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;
    use std::time::Duration;

    use pretty_assertions::assert_eq;
    use ryft_core::{
        ArrayIrType, CompilationTracer, Device, DeviceMesh, LogicalMesh, MeshAxis, MeshAxisType,
        StagedFunction as CoreStagedFunction,
    };
    use ryft_kernels::{KernelCallContext, KernelCompiler, KernelSchedule};
    use ryft_xla::{
        Array as XlaArray, CompilationOptions, FromPjrt, KernelCompilerBinding, KernelCustomCallAdapter, KernelTarget,
        KernelTuner, KernelTuningBudget, Session, SessionKernelTuningRunner, Value,
    };

    use crate::tests::{TestPlatform, test_for_each_platform};

    use super::*;

    /// Requests two schedules, checks how many have distinct effects, and verifies the winning schedule.
    fn measure<Compiler, Adapter>(
        client: &'static Client<'static>,
        compiler: Compiler,
        target: Compiler::Target,
        options: Compiler::Options,
        adapter: Adapter,
        cancellation: &AtomicBool,
        effective_candidates: usize,
    ) where
        Compiler: 'static + Clone + Send + Sync + KernelCompiler<Error: 'static + Send + Sync>,
        Compiler::Target: 'static + Clone + Send + Sync + KernelTarget,
        Compiler::Options: 'static + Clone + Send + Sync,
        Adapter: 'static + Clone + Send + Sync + KernelCustomCallAdapter<Compiler::Output>,
    {
        let case = vector_add_case();
        let device = client.addressable_devices().unwrap().remove(0);
        let mesh = DeviceMesh::new(
            LogicalMesh::new(vec![MeshAxis::new("device", 1, MeshAxisType::Auto).unwrap()]).unwrap(),
            vec![Device::from_pjrt(&device).unwrap()],
        )
        .unwrap();
        // SAFETY: The fixture measures only locally compiled candidates for vector_add. The harness excludes graph
        // capture.
        let session = unsafe { kernel_session(client) }.unwrap();
        let candidates = vec![
            KernelSchedule::default().with_pipeline_stages(NonZeroUsize::new(1).unwrap()),
            KernelSchedule::default().with_pipeline_stages(NonZeroUsize::new(2).unwrap()),
        ];
        let environment = format!(
            "vector-add-1003-integer-f32-v1; fixed-inputs; exclusive-test-process; host={}/{}",
            env::consts::OS,
            env::consts::ARCH,
        );
        let seed_inputs = case.inputs.clone();
        let seed_mesh = mesh.clone();
        let mut runner = SessionKernelTuningRunner::new(
            &session,
            CompilationOptions::new(mesh.clone()),
            &case.definition.verify_with_limit(1024).unwrap(),
            compiler.clone(),
            target.clone(),
            options.clone(),
            adapter.clone(),
            environment.as_bytes(),
            candidates,
            KernelTuningBudget::new(2, 1, 2, Duration::from_secs(120)).unwrap(),
        )
        .unwrap()
        .with_maximum_programs(1024)
        .with_seed_inputs(b"vector-add-1003-integer-f32-v1", move |session| {
            let placed = session.with_device_mesh(seed_mesh.clone());
            seed_inputs
                .iter()
                .map(|array| {
                    XlaArray::from_host_buffer(&placed, array.r#type().into_owned(), None, None, array.logical_bytes())
                })
                .collect()
        })
        .unwrap();
        let tuner = KernelTuner::for_session(&session);
        let result = runner.tune(&tuner, cancellation).unwrap();
        assert_eq!(runner.request().candidates().len(), effective_candidates);
        assert_eq!(result.samples().iter().map(Vec::len).collect::<Vec<_>>(), vec![2; effective_candidates]);
        assert!(result.best_candidate() < runner.request().candidates().len());

        let winning_schedule = runner.request().candidates()[result.best_candidate()];
        let binding = KernelCompilerBinding::new(compiler, target, options, winning_schedule, adapter, 1024).unwrap();
        let staged = CoreStagedFunction::<Session, Vec<ArrayIrType>, Vec<ArrayIrType>>::stage(
            |_, _, inputs: Vec<CompilationTracer<Session>>| {
                Ok(inputs[0].context().call_kernel(&case.definition, &inputs)?)
            },
            vec![],
            case.definition.operation().input_types(),
            CompilationOptions::new(mesh.clone()).with_kernel_compiler_binding(binding),
        )
        .unwrap();
        let compiled = staged.lower(&session).unwrap().compile(&session).unwrap();
        let inputs = case
            .inputs
            .iter()
            .map(|array| {
                Value::Array(
                    XlaArray::from_host_buffer(
                        &session.with_device_mesh(mesh.clone()),
                        array.r#type().into_owned(),
                        None,
                        None,
                        array.logical_bytes(),
                    )
                    .unwrap(),
                )
            })
            .collect();
        let outputs = compiled.executable().execute(&session, inputs).unwrap();
        let Value::Array(output) = &outputs[0] else { panic!("expected an ordinary array output") };
        let bytes = output
            .device_shard(device.id().unwrap())
            .unwrap()
            .buffer()
            .unwrap()
            .copy_to_host(None)
            .unwrap()
            .r#await()
            .unwrap();
        assert_eq!(decode_f32(&bytes), case.expected.elements::<f32>().unwrap());
        eprintln!("tuning: candidate={} execution-samples={:?}", result.best_candidate(), result.samples());
    }

    #[cfg(feature = "triton")]
    #[test]
    fn test_triton_on_cuda() {
        if env::var("RYFT_PJRT_RUN_TRITON_KERNELS").ok().as_deref() != Some("1") {
            return;
        }
        let mut executed = false;
        test_for_each_platform(|_plugin, client, platform| {
            if matches!(platform, TestPlatform::Cuda13) {
                let device = client.addressable_devices().unwrap().remove(0);
                let (major, minor) = cuda_compute_capability(&device);
                let compiler = ryft_triton::kernels::Compiler::new();
                measure(
                    client,
                    compiler,
                    ryft_triton::kernels::Target::Cuda { major, minor },
                    ryft_triton::kernels::Options::default(),
                    ryft_triton::xla::TritonCustomCallAdapter,
                    &AtomicBool::new(false),
                    2,
                );
                executed = true;
            }
        });
        assert!(executed, "enabled Triton tuning did not execute CUDA");
    }

    #[cfg(feature = "mosaic-gpu")]
    #[test]
    fn test_mosaic_on_cuda() {
        if env::var("RYFT_PJRT_RUN_MOSAIC_GPU_KERNELS").ok().as_deref() != Some("1") {
            return;
        }
        let mut executed = false;
        test_for_each_platform(|_plugin, client, platform| {
            if matches!(platform, TestPlatform::Cuda12 | TestPlatform::Cuda13) {
                let device = client.addressable_devices().unwrap().remove(0);
                let (major, minor) = cuda_compute_capability(&device);
                measure(
                    client,
                    ryft_mosaic::kernels::gpu::Compiler,
                    ryft_mosaic::kernels::gpu::Target::new(major, minor).unwrap(),
                    ryft_mosaic::kernels::gpu::Options::default(),
                    ryft_mosaic::xla::MosaicGpuCustomCallAdapter,
                    &AtomicBool::new(false),
                    1,
                );
                executed = true;
            }
        });
        assert!(executed, "enabled Mosaic tuning did not execute CUDA");
    }

    #[cfg(feature = "cutile")]
    #[test]
    fn test_cutile_on_cuda() {
        if env::var("RYFT_PJRT_RUN_CUTILE_KERNELS").ok().as_deref() != Some("1") {
            return;
        }
        let mut executed = false;
        test_for_each_platform(|_plugin, client, platform| {
            if matches!(platform, TestPlatform::Cuda13) {
                let device = client.addressable_devices().unwrap().remove(0);
                let (major, minor) = cuda_compute_capability(&device);
                let cancellation = Arc::new(AtomicBool::new(false));
                let compiler = ryft_cuda::kernels::cutile::Compiler::new(std::path::PathBuf::from(
                    env::var_os("RYFT_CUTILE_TILEIRAS").unwrap(),
                ))
                .with_cancellation(cancellation.clone());
                measure(
                    client,
                    compiler,
                    ryft_cuda::kernels::cutile::Target::new(major, minor).unwrap(),
                    ryft_cuda::kernels::cutile::Options::default(),
                    ryft_cuda::xla::CuTileCustomCallAdapter,
                    &cancellation,
                    1,
                );
                executed = true;
            }
        });
        assert!(executed, "enabled cuTile tuning did not execute CUDA");
    }
}

/// Seeded compiler stress driven in isolated processes by `tools/kernel_stress.py`.
mod stress {
    #[cfg(any(feature = "mosaic-gpu", feature = "cutile"))]
    use std::env;
    use std::path::Path;

    use pretty_assertions::assert_eq;
    use serde::Serialize;

    use super::*;

    // Defines another tile width using the existing portable macro and its canonical valid-lane masking.
    macro_rules! tiled_add {
        ($name:ident, $width:literal) => {
            #[kernel]
            fn $name(
                #[input(data_type = F32, rank = 1)] left: &Array,
                #[input(data_type = F32, rank = 1)] right: &Array,
                #[output(data_type = F32, shape = [left.shape()[0]], tile = [$width], boundary = masked)]
                output: &mut Array,
            ) {
                let [block] = output.tile_index();
                let left_tiles = left.tiles([$width]).pad(0.0);
                let right_tiles = right.tiles([$width]).pad(0.0);
                output.store(left_tiles.load([block]) + right_tiles.load([block]));
            }
        };
    }

    tiled_add!(add32, 32);
    tiled_add!(add128, 128);

    /// A codec-supported mutation source, independent of tile-load codec eligibility.
    #[kernel]
    fn codec_add(
        #[input(data_type = F32, rank = 1)] left: &Array,
        #[input(data_type = F32, rank = 1)] right: &Array,
        #[output(data_type = F32, shape = [left.shape()[0]])] output: &mut Array,
    ) {
        output.store(left.load() + right.load());
    }

    /// Reconstructible generator state; no compiler-generated expected values enter the oracle.
    #[derive(Clone, Debug, PartialEq, Eq, Serialize)]
    struct StressCase {
        /// User-selected deterministic campaign seed.
        seed: u64,

        /// Independently replayable mutation index.
        iteration: u64,

        /// Vector length or matrix row count.
        rows: usize,

        /// Matrix output width; zero selects vector addition.
        columns: usize,

        /// Contraction depth for matrix multiplication.
        depth: usize,

        /// Vector tile width, selected from the three compiled macro forms.
        tile: usize,
    }

    impl StressCase {
        /// Produces bounded edge-biased shapes and reproducible pseudo-random interior dimensions.
        fn new(seed: u64, iteration: u64) -> Self {
            let mut state = seed.wrapping_add(iteration.wrapping_mul(0x9e3779b97f4a7c15));
            let edges = [1, 31, 32, 33, 127, 128, 129, 255, 256, 257, 1003, 2049];
            let rows = if iteration.is_multiple_of(2) {
                edges[(next(&mut state) % edges.len() as u64) as usize]
            } else {
                (next(&mut state) % 2049) as usize + 1
            };
            if iteration % 4 == 3 {
                Self {
                    seed,
                    iteration,
                    rows: rows.min(35),
                    columns: (next(&mut state) % 35) as usize + 1,
                    depth: (next(&mut state) % 65) as usize + 1,
                    tile: 32,
                }
            } else {
                Self {
                    seed,
                    iteration,
                    rows,
                    columns: 0,
                    depth: 0,
                    tile: [32, 128, 256][(next(&mut state) % 3) as usize],
                }
            }
        }

        /// Builds existing macro definitions and an independent exact-integer scalar oracle.
        fn kernel(&self) -> KernelCase {
            let mut state = self.seed ^ self.iteration.rotate_left(17);
            if self.columns == 0 {
                let r#type = ArrayType::new_static(DataType::F32, [self.rows]);
                let left = (0..self.rows).map(|_| (next(&mut state) % 17) as f32 - 8.0).collect::<Vec<_>>();
                let right = (0..self.rows).map(|_| (next(&mut state) % 17) as f32 - 8.0).collect::<Vec<_>>();
                let expected = left.iter().zip(&right).map(|(left, right)| left + right).collect();
                let definition = match self.tile {
                    32 => add32::definition(&r#type, &r#type),
                    128 => add128::definition(&r#type, &r#type),
                    256 => vector_add::definition(&r#type, &r#type),
                    _ => unreachable!(),
                }
                .unwrap();
                KernelCase::from_f32("stress_vector", definition, vec![left, right], expected)
            } else {
                let left_type = ArrayType::new_static(DataType::F32, [self.rows, self.depth]);
                let right_type = ArrayType::new_static(DataType::F32, [self.depth, self.columns]);
                let left = (0..self.rows * self.depth).map(|_| (next(&mut state) % 5) as f32 - 2.0).collect::<Vec<_>>();
                let right =
                    (0..self.depth * self.columns).map(|_| (next(&mut state) % 5) as f32 - 2.0).collect::<Vec<_>>();
                let mut expected = vec![0.0; self.rows * self.columns];
                for row in 0..self.rows {
                    for column in 0..self.columns {
                        for depth in 0..self.depth {
                            expected[row * self.columns + column] +=
                                left[row * self.depth + depth] * right[depth * self.columns + column];
                        }
                    }
                }
                KernelCase::from_f32(
                    "stress_matmul",
                    masked_blocked_matmul::definition(&left_type, &right_type).unwrap(),
                    vec![left, right],
                    expected,
                )
            }
        }

        /// Checks canonical roundtrip plus four rejected mutations, saving every reproducer before decode.
        fn check_codec(&self, directory: Option<&Path>) {
            let r#type = ArrayType::new_static(DataType::F32, [self.rows]);
            let definition = codec_add::definition(&r#type, &r#type).unwrap();
            let bytes = serde_json::to_vec(&definition).unwrap();
            assert!(bytes.len() <= 1024 * 1024);
            let restored: KernelDefinition = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(restored.semantic_key().unwrap(), definition.semantic_key().unwrap());
            for mutation in 0..4 {
                let mut wire: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
                match mutation {
                    0 => wire["version"] = serde_json::json!(999),
                    1 => wire["body"]["entry"] = serde_json::json!(u64::MAX),
                    2 => wire["unexpected"] = serde_json::json!(self.seed),
                    _ => {}
                }
                let mut malformed = serde_json::to_vec(&wire).unwrap();
                if mutation == 3 {
                    malformed.truncate((self.iteration % (malformed.len() - 1) as u64) as usize + 1);
                }
                if let Some(directory) = directory {
                    std::fs::write(directory.join(format!("malformed-{mutation}.json")), &malformed).unwrap();
                }
                let error = serde_json::from_slice::<KernelDefinition>(&malformed).unwrap_err();
                match mutation {
                    0 => assert_eq!(error.to_string(), "unsupported kernel source schema version 999"),
                    1 => {
                        assert_eq!(error.to_string(), "invalid serialized kernel source: entry region is out of bounds")
                    }
                    2 => assert_eq!(error.classify(), serde_json::error::Category::Data),
                    _ => assert!(matches!(
                        error.classify(),
                        serde_json::error::Category::Eof | serde_json::error::Category::Syntax
                    )),
                }
            }
        }
    }

    /// Advances a deterministic wrapping generator; no statistical or cryptographic randomness claim is made.
    fn next(state: &mut u64) -> u64 {
        *state = state.wrapping_add(0x9e3779b97f4a7c15);
        let mut value = *state;
        value = (value ^ (value >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94d049bb133111eb);
        value ^ (value >> 31)
    }

    #[test]
    fn test_stress_case_new() {
        assert_eq!(StressCase::new(7, 13), StressCase::new(7, 13));
        assert_ne!(StressCase::new(7, 13), StressCase::new(8, 13));
        for iteration in 0..32 {
            let case = StressCase::new(7, iteration);
            assert!((1..=2049).contains(&case.rows));
            assert!([32, 128, 256].contains(&case.tile));
            assert!(case.columns <= 35 && case.depth <= 65);
        }
    }

    #[test]
    fn test_stress_case_kernel() {
        for iteration in 0..8 {
            interpret_case(&StressCase::new(7, iteration).kernel());
        }
    }

    #[test]
    fn test_stress_case_check_codec() {
        for iteration in 0..8 {
            StressCase::new(7, iteration).check_codec(None);
        }
    }

    #[cfg(any(feature = "mosaic-gpu", feature = "cutile"))]
    #[test]
    #[ignore = "seeded native compiler stress is launched by tools/kernel_stress.py"]
    fn test_compiler_case_on_cuda() {
        let seed = env::var("RYFT_KERNEL_STRESS_SEED").unwrap().parse().unwrap();
        let iteration = env::var("RYFT_KERNEL_STRESS_ITERATION").unwrap().parse().unwrap();
        let backend = env::var("RYFT_KERNEL_STRESS_BACKEND").unwrap();
        assert!(["mosaic", "cutile", "both"].contains(&backend.as_str()));
        let directory = std::path::PathBuf::from(env::var_os("RYFT_KERNEL_STRESS_CASE_DIRECTORY").unwrap());
        let descriptor = StressCase::new(seed, iteration);
        std::fs::write(directory.join("case.json"), serde_json::to_vec_pretty(&descriptor).unwrap()).unwrap();
        let case = descriptor.kernel();
        std::fs::write(directory.join("source.txt"), case.definition.body().to_string()).unwrap();
        std::fs::write(directory.join("semantic.txt"), case.definition.semantic_key().unwrap()).unwrap();
        descriptor.check_codec(Some(&directory));
        interpret_case(&case);
        let mut executed = false;
        crate::tests::test_for_each_platform(|_plugin, client, platform| {
            if matches!(platform, crate::tests::TestPlatform::Cuda13) {
                if backend == "mosaic" || backend == "both" {
                    #[cfg(feature = "mosaic-gpu")]
                    {
                        let actual = super::gpu::execute_case(
                            client,
                            descriptor.kernel(),
                            ryft_mosaic::kernels::gpu::Options::default(),
                        )
                        .unwrap();
                        assert_eq!(actual, case.expected.elements::<f32>().unwrap());
                    }
                    #[cfg(not(feature = "mosaic-gpu"))]
                    panic!("compiler stress requires the `mosaic-gpu` feature");
                }
                if backend == "cutile" || backend == "both" {
                    #[cfg(feature = "cutile")]
                    super::cutile::execute_case(client, descriptor.kernel(), false).unwrap();
                    #[cfg(not(feature = "cutile"))]
                    panic!("compiler stress requires the `cutile` feature");
                }
                executed = true;
            }
        });
        assert!(executed, "compiler stress must execute the CUDA 13 platform");
        eprintln!("compiler stress passed: seed={seed} iteration={iteration} backend={backend}");
    }
}

#[cfg(feature = "triton")]
mod triton {
    use std::env;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};

    use indoc::indoc;
    use pretty_assertions::assert_eq;
    use ryft_core::{
        ArrayElement, ArrayIrType, CompilationCacheDomain, CompilationTracer, CustomCallInputOutputAlias, Device,
        DeviceMesh, LogicalMesh, MeshAxis, MeshAxisType, StagedFunction as CoreStagedFunction,
    };
    use ryft_cuda::xla::{CUDA_KERNEL_CUSTOM_CALL_TARGET, CudaKernelCustomCallAdapter};
    use ryft_cuda::{
        CudaArtifactFormat, CudaKernelAbi, CudaKernelArtifact, CudaKernelLaunchDimensions, CudaKernelParameterType,
    };
    use ryft_kernels::{
        KernelCallContext, KernelCompilationError, KernelCompiler, KernelCompilerConfiguration, KernelSchedule,
    };
    use ryft_rocm::xla::{ROCM_KERNEL_CUSTOM_CALL_TARGET, RocmKernelCustomCallAdapter};
    use ryft_rocm::{RocmKernelArtifact, RocmKernelLaunchDimensions};
    use ryft_triton::kernels::{Artifact, Compiler, Options as TritonOptions, Target};
    use ryft_triton::xla::TritonCustomCallAdapter;
    use ryft_xla::{
        Array as XlaArray, CompilationOptions, FromPjrt, KernelCallError, KernelCompilerBinding,
        KernelCustomCallAdapter, Session, Value,
    };

    use crate::tests::{TestPlatform, test_for_each_platform};

    use super::*;

    /// The output aliases its incoming buffer. Both native fixtures implement the same three-pointer vector sum.
    #[kernel]
    fn vector_sum_in_place(
        #[input(data_type = F32, rank = 1)] left: &Array,
        #[input(data_type = F32, rank = 1)] right: &Array,
        #[inout(data_type = F32, rank = 1)] destination: &mut Array,
    ) {
        destination.store(left.load() + right.load());
    }

    #[test]
    fn test_cuda_and_rocm_embed_read_write_alias() {
        let vector = ArrayType::new_static(DataType::F32, [256]);
        let definition = vector_sum_in_place::definition(&vector, &vector, &vector).unwrap();
        let verified = definition.verify().unwrap();
        let ptx = indoc! {r#"
            .version 7.0
            .target sm_80
            .address_size 64
            .visible .entry vector_sum(.param .u64 lhs, .param .u64 rhs, .param .u64 result) {
                .reg .u32 index;
                .reg .u64 left, right, output, offset;
                .reg .f32 x, y;
                mov.u32 index, %tid.x;
                mul.wide.u32 offset, index, 4;
                ld.param.u64 left, [lhs];
                ld.param.u64 right, [rhs];
                ld.param.u64 output, [result];
                add.u64 left, left, offset;
                add.u64 right, right, offset;
                add.u64 output, output, offset;
                ld.global.f32 x, [left];
                ld.global.f32 y, [right];
                add.rn.f32 x, x, y;
                st.global.f32 [output], x;
                ret;
            }
        "#};
        let cuda = CudaKernelArtifact::new(
            CudaArtifactFormat::Ptx,
            ptx.as_bytes().to_vec(),
            "vector_sum",
            "compute_80",
            CudaKernelLaunchDimensions::new([1; 3], [256, 1, 1], 0).unwrap(),
            CudaKernelAbi::new("fixture.pointer", 1, vec![CudaKernelParameterType::DevicePointer; 3]).unwrap(),
        )
        .unwrap();
        let rocm = RocmKernelArtifact::new(
            Arc::from(include_bytes!("../../../ryft-rocm/tests/fixtures/vector-gfx942.hsaco").as_slice()),
            "ryft_kernel",
            "gfx942",
            3,
            RocmKernelLaunchDimensions::new([1; 3], [256, 1, 1], 0).unwrap(),
        )
        .unwrap();
        let call = CudaKernelCustomCallAdapter::new(CUDA_KERNEL_CUSTOM_CALL_TARGET.to_owned(), vec![0, 1, 2])
            .custom_call(&verified, &cuda)
            .unwrap();
        assert_eq!(call.input_output_aliases(), &[CustomCallInputOutputAlias::new(2, 0)]);
        assert!(matches!(
            RocmKernelCustomCallAdapter::new(ROCM_KERNEL_CUSTOM_CALL_TARGET).custom_call(&verified, &rocm),
            Err(KernelCallError::Invalid { message })
                if message == "rocm custom call adapter does not support read-write aliases",
        ));
    }

    /// Reads the actual device architecture for explicit compiler selection.
    pub(super) fn device_target(client: &Client<'_>) -> Target {
        let device = client.addressable_devices().unwrap().remove(0);
        if client.platform_name().unwrap().eq_ignore_ascii_case("rocm") {
            let ryft_pjrt::Value::String(architecture) = device.attribute("compute_capability").unwrap() else {
                panic!("missing ROCm architecture");
            };
            return Target::Rocm { architecture: architecture.clone() };
        }
        let (major, minor) = cuda_compute_capability(&device);
        Target::Cuda { major, minor }
    }

    /// Compiles the unchanged portable definition, disables its compiler, and executes a fresh-session reload.
    fn execute_case(
        client: &'static Client<'static>,
        name: &str,
        definition: &KernelDefinition,
        arguments: &[Array],
        expected: &[Array],
        comparison: Comparison,
    ) {
        let interpreted = definition.interpret(arguments.to_vec(), 1024).unwrap();
        assert_eq!(interpreted.len(), expected.len(), "{name}");
        for (output, expected) in interpreted.iter().zip(expected) {
            comparison.check(name, &output.logical_bytes(), expected);
        }
        let semantic = definition.semantic_key().unwrap();
        let cancellation = Arc::new(AtomicBool::new(false));
        let compiler = Compiler::new().with_cancellation(cancellation.clone());
        let binding = KernelCompilerBinding::new(
            compiler,
            device_target(client),
            TritonOptions::default(),
            KernelSchedule::default(),
            TritonCustomCallAdapter,
            1024,
        )
        .unwrap();
        let device = client.addressable_devices().unwrap().remove(0);
        let mesh = DeviceMesh::new(
            LogicalMesh::new(vec![MeshAxis::new("device", 1, MeshAxisType::Auto).unwrap()]).unwrap(),
            vec![Device::from_pjrt(&device).unwrap()],
        )
        .unwrap();
        // SAFETY: Only the selected Triton compiler supplies code for this verified fixture. The harness excludes graph
        // capture.
        let producer = unsafe { kernel_session(client) }.unwrap();
        let staged = CoreStagedFunction::<Session, Vec<ArrayIrType>, Vec<ArrayIrType>>::stage(
            |_, _, inputs: Vec<CompilationTracer<Session>>| Ok(inputs[0].context().call_kernel(definition, &inputs)?),
            vec![],
            definition.operation().input_types(),
            CompilationOptions::new(mesh.clone()).with_kernel_compiler_binding(binding),
        )
        .unwrap();
        let lowered = staged.lower(&producer).unwrap();
        let compiled = lowered.compile(&producer).unwrap();
        let bytes = producer.serialize_program(compiled.program()).unwrap().unwrap();
        cancellation.store(true, Ordering::Release);
        // SAFETY: The fixture restores its own serialized executable and never captures graphs on the shared context.
        let session = unsafe { kernel_session(client) }.unwrap();
        let runtime = session.clone();
        let restored = runtime.deserialize_program(lowered.lowered_program(), &bytes).unwrap().unwrap();
        let executable = compiled.executable().with_compiled_program(Arc::new(restored));
        let inputs = arguments
            .iter()
            .map(|array| {
                XlaArray::from_host_buffer(
                    &session.with_device_mesh(mesh.clone()),
                    array.r#type().into_owned(),
                    None,
                    None,
                    array.logical_bytes(),
                )
                .unwrap()
            })
            .collect::<Vec<_>>();
        for _ in 0..3 {
            let outputs = executable.execute(&runtime, inputs.iter().cloned().map(Value::Array).collect()).unwrap();
            assert_eq!(outputs.len(), expected.len(), "{name}");
            for (output, expected) in outputs.iter().zip(expected) {
                let Value::Array(output) = output else { panic!("expected array output") };
                let bytes = output
                    .device_shard(device.id().unwrap())
                    .unwrap()
                    .buffer()
                    .unwrap()
                    .copy_to_host(None)
                    .unwrap()
                    .r#await()
                    .unwrap();
                comparison.check(name, &bytes, expected);
            }
        }
        for (input, expected) in inputs.iter().zip(arguments) {
            let bytes = input
                .device_shard(device.id().unwrap())
                .unwrap()
                .buffer()
                .unwrap()
                .copy_to_host(None)
                .unwrap()
                .r#await()
                .unwrap();
            assert_eq!(bytes, expected.logical_bytes());
        }
        assert_eq!(definition.semantic_key().unwrap(), semantic);
        eprintln!("Triton {name} matched its oracle and preserved inputs after reload");
    }

    #[test]
    fn test_compiler_on_cuda() {
        if env::var("RYFT_RUN_TRITON_COMPILER_TESTS").ok().as_deref() != Some("1") {
            return;
        }
        let compiler = Compiler::new();
        let target = Target::Cuda { major: 12, minor: 1 };
        for (name, definition) in macro_definitions() {
            let compiled = definition
                .verify()
                .unwrap()
                .compile(&compiler, &target, &TritonOptions::default(), &KernelSchedule::default())
                .unwrap_or_else(|error| panic!("Triton compilation of {name} failed with {error}"));
            assert_eq!(compiled.semantic_key(), definition.semantic_key().unwrap());
            eprintln!("Triton compiled {name}");
        }
    }

    #[test]
    fn test_compiler_on_rocm() {
        /// Uses a whole-array contraction without checked loop dimensions or assertion hostcalls.
        #[kernel]
        fn dot(
            #[input(data_type = F32, rank = 2)] left: &Array,
            #[input(data_type = F32, rank = 2)] right: &Array,
            #[output(data_type = F32, shape = [left.shape()[0], right.shape()[1]])] output: &mut Array,
        ) {
            output.store(left.load().dot(right.load()));
        }

        if env::var("RYFT_RUN_TRITON_COMPILER_TESTS").as_deref() != Ok("1") {
            return;
        }

        let compiler = Compiler::new();
        let input = ArrayType::new_static(DataType::F32, [1003]);
        let vector = vector_add::definition(&input, &input).unwrap();
        let matrix = ArrayType::new_static(DataType::F32, [32, 32]);
        let dot = dot::definition(&matrix, &matrix).unwrap();

        // The compiler supplies dynamic LDS separately from the HSACO descriptor's static allocation.
        for (architecture, definition, shared_memory_bytes) in
            [("gfx90a", &vector, 0), ("gfx942", &vector, 0), ("gfx942", &dot, 4096)]
        {
            let verified = definition.verify().unwrap();
            let output = verified
                .compile(
                    &compiler,
                    &Target::Rocm { architecture: architecture.into() },
                    &TritonOptions::default(),
                    &KernelSchedule::default(),
                )
                .unwrap();
            let Artifact::Rocm(artifact) = output.artifact() else { panic!("ROCm compiler must return HSACO") };

            assert_eq!(artifact.target(), architecture);
            assert_eq!(artifact.entry_name(), "ryft_kernel");
            assert_eq!(artifact.parameter_count(), 3);
            assert_eq!(artifact.launch_dimensions().block(), [256, 1, 1]);
            assert_eq!(artifact.launch_dimensions().dynamic_shared_memory_bytes(), shared_memory_bytes);
            assert_eq!(output.semantic_key(), definition.semantic_key().unwrap());
            eprintln!(
                "ROCm {architecture} validated {} HSACO bytes with {shared_memory_bytes} bytes of dynamic LDS",
                artifact.image().len(),
            );
        }
    }

    #[test]
    fn test_scratch_budget() {
        let case = async_copy_case();
        let verified = case.definition.verify().unwrap();
        let compiler = Compiler::new();
        assert!(matches!(
            compiler.admit(
                &verified,
                &Target::Cuda { major: 12, minor: 1 },
                &TritonOptions::default(),
                &KernelSchedule::new().with_maximum_scratch_bytes(0),
            ),
            Err(KernelCompilationError::Unsupported { operation: "scratch", requested, .. })
                if requested == "aligned allocations exceed the scratch budget",
        ));
    }

    #[test]
    fn test_highest_precision_admission() {
        let case = highest_precision_case();
        let verified = case.definition.verify().unwrap();
        match Compiler::new().admit(
            &verified,
            &Target::Cuda { major: 12, minor: 1 },
            &TritonOptions::default(),
            &KernelSchedule::default(),
        ) {
            Ok(()) => {}
            Err(KernelCompilationError::Unavailable { message })
                if message == "linked native archive does not include the requested Triton compiler target" => {}
            Err(error) => panic!("unexpected Triton admission failure for `DotInputPrecision::Highest`: {error:?}"),
        }
    }

    #[test]
    fn test_portable_kernels_on_cuda() {
        /// Eight programs update the same window. The explicit mask skips its first element and the window clips
        /// the last two additions.
        #[kernel(grid(i = 8))]
        fn masked_addition<T: ArrayElement>(
            #[input(data_type = T, rank = 1)] values: &Array,
            #[inout(data_type = T, rank = 1, block = [5], index = [0], boundary = masked)] total: &mut Array,
        ) {
            total.atomic_accumulate_where(values.load(), iota::<u32>(5) > 0u32);
        }

        /// Replaces one row of `cache` in two tiles, of which the second is clipped at the end of the row.
        #[kernel]
        fn replace_row(
            #[input(data_type = I64, rank = 0)] row: &Array,
            #[input(data_type = I64, rank = 1)] values: &Array,
            #[inout(data_type = I64, rank = 2)] cache: &mut Array,
        ) {
            let destination = cache.dynamic_index(0, row.load()).tiles([4]);
            let source = values.tiles([4]).pad(0);
            destination.store([0i32], source.load([0i32]));
            destination.store([1i32], source.load([1i32]));
        }

        if env::var("RYFT_PJRT_RUN_TRITON_KERNELS").ok().as_deref() != Some("1") {
            return;
        }
        let mut executed = false;
        test_for_each_platform(|_plugin, client, platform| {
            if matches!(platform, TestPlatform::Cuda13) {
                for case in kernel_cases() {
                    execute_case(
                        client,
                        case.name,
                        &case.definition,
                        &case.inputs,
                        &[case.expected],
                        Comparison::ExactBits,
                    );
                }

                // Preserve the masked negative zero and accumulate even the smallest subnormal exactly.
                let values = Array::vector(vec![4.0, f32::from_bits(1), 1.0, 2.0, 3.0]).unwrap();
                let total = Array::vector(vec![-0.0f32, 0.0, -8.0]).unwrap();
                let addition = masked_addition::definition::<f32>(&values.r#type(), &total.r#type()).unwrap();
                execute_case(
                    client,
                    "masked_addition",
                    &addition,
                    &[values, total],
                    &[Array::vector(vec![-0.0, f32::from_bits(8), 0.0]).unwrap()],
                    Comparison::ExactBits,
                );

                // Every addition to the second element carries into its upper 32 bits.
                let values = Array::vector(vec![4i64, i64::from(u32::MAX), 1, 2, 3]).unwrap();
                let total = Array::vector(vec![i64::MIN, 1, -8]).unwrap();
                let addition = masked_addition::definition::<i64>(&values.r#type(), &total.r#type()).unwrap();
                execute_case(
                    client,
                    "masked_addition",
                    &addition,
                    &[values, total],
                    &[Array::vector(vec![i64::MIN, 1 + 8 * i64::from(u32::MAX), 0]).unwrap()],
                    Comparison::ExactBits,
                );

                // Keeping only the lower 32 bits of the last two row indices would select the first row.
                let values = Array::vector((1..7i64).map(|value| (value << 40) + value).collect::<Vec<_>>()).unwrap();
                let original = (0..18i64).map(|value| value - (1 << 33)).collect::<Vec<_>>();
                let cache = Array::matrix(3, 6, original.clone()).unwrap();
                for (row, target) in [(i64::MIN, 0), (-2, 1), (1 << 32, 2), (i64::MAX - i64::from(u32::MAX), 2)] {
                    let row = Array::scalar(row).unwrap();
                    let replacement =
                        replace_row::definition(&row.r#type(), &values.r#type(), &cache.r#type()).unwrap();
                    let mut expected = original.clone();
                    expected[6 * target..6 * (target + 1)].copy_from_slice(&values.elements::<i64>().unwrap());
                    execute_case(
                        client,
                        "replace_row",
                        &replacement,
                        &[row, values.clone(), cache.clone()],
                        &[Array::matrix(3, 6, expected).unwrap()],
                        Comparison::ExactBits,
                    );
                }

                let vector = ArrayType::new_static(DataType::F32, [256]);
                let swap = extract_negatives::definition(&vector).unwrap();
                for values in [
                    (0..256).map(|index| (index % 9) as f32 - 4.0).collect::<Vec<_>>(),
                    vec![-2.0; 256],
                    vec![3.0; 256],
                ] {
                    let kept = values.iter().map(|&value| value.max(0.0)).collect::<Vec<_>>();
                    let negatives = values.iter().map(|&value| value.min(0.0)).collect::<Vec<_>>();
                    execute_case(
                        client,
                        "extract_negatives",
                        &swap,
                        &[Array::vector(values).unwrap()],
                        &[Array::vector(kept).unwrap(), Array::vector(negatives).unwrap()],
                        Comparison::ExactBits,
                    );
                }
                for (values, expected, comparison) in [
                    (vec![0.0f32, 1.5, f32::NEG_INFINITY, -0.0, 2.0], 2.0f32, Comparison::ExactBits),
                    // Both small addends together change the final rounded sum.
                    (vec![0.0, -17.0, -17.0], f32::from_bits(1.0f32.to_bits() + 1), Comparison::ExactBits),
                    (
                        vec![f32::NAN, -1.0, f32::INFINITY, -2.0, -0.0, 3.0, f32::NEG_INFINITY, 0.0],
                        (2.0 + (-1.0f64).exp() + (-2.0f64).exp()) as f32,
                        Comparison::ExponentialSum,
                    ),
                ] {
                    let input = Array::vector(values).unwrap();
                    let definition = non_positive_exp_sum::definition(&input.r#type()).unwrap();
                    execute_case(
                        client,
                        "non_positive_exp_sum",
                        &definition,
                        &[input],
                        &[Array::scalar(expected).unwrap()],
                        comparison,
                    );
                }
                executed = true;
            }
        });
        assert!(executed, "enabled Triton qualification did not execute CUDA");
    }

    #[test]
    fn test_aot_on_cuda() {
        if env::var("RYFT_PJRT_RUN_TRITON_KERNELS").ok().as_deref() != Some("1") {
            return;
        }
        let mut executed = false;
        test_for_each_platform(|plugin, client, platform| {
            if matches!(platform, TestPlatform::Cuda13) {
                let compiler = Compiler::new();
                let target = device_target(client);
                let options = TritonOptions::default();
                let schedule = KernelSchedule::default();
                let configuration = compiler.configuration_key(&target, &options, &schedule).unwrap();
                let deployment = Compiler::from_configuration(&configuration).unwrap();
                let binding = KernelCompilerBinding::new(
                    compiler,
                    target.clone(),
                    options.clone(),
                    schedule,
                    TritonCustomCallAdapter,
                    1024,
                )
                .unwrap();
                let deployment_binding =
                    KernelCompilerBinding::new(deployment, target, options, schedule, TritonCustomCallAdapter, 1024)
                        .unwrap();
                assert_eq!(binding.configuration(), deployment_binding.configuration());
                execute_aot_case(plugin, client, binding, deployment_binding, "triton");
                executed = true;
            }
        });
        assert!(executed, "enabled Triton AOT qualification did not execute CUDA");
    }
}

/// Verifies lowering for CUDA compute capability 12.1 without requiring a GPU or invoking a native compiler.
#[cfg(all(feature = "cutile", feature = "mosaic-gpu", feature = "triton"))]
mod compilers {
    use std::num::NonZeroUsize;
    use std::path::PathBuf;

    use pretty_assertions::assert_eq;
    use ryft_cuda::kernels::cutile::{Compiler as CuTileCompiler, Options as CuTileOptions, Target as CuTileTarget};
    use ryft_kernels::{
        KernelCompilationError, KernelCompiler, KernelCompilerConfiguration, KernelInitializationError, KernelSchedule,
        VerifiedKernel,
    };
    use ryft_mlir::DialectHandle;
    use ryft_mosaic::kernels::gpu::{
        Compiler as MosaicCompiler, Error as MosaicError, Options as MosaicOptions, Target as MosaicTarget,
    };
    use ryft_triton::kernels::{
        Compiler as TritonCompiler, Error as TritonError, Options as TritonOptions, Target as TritonTarget,
    };

    use super::*;

    /// Absolute path of a `tileiras` executable that does not exist. cuTile admission lowers the kernel to Tile IR
    /// before it probes the compiler installation, so failing to find this executable means that lowering succeeded.
    pub(super) const MISSING_TILEIRAS: &str = "/non-existent/ryft/tileiras";

    /// Compilation checks admission and verifies the Mosaic GPU module before serializing it for XLA.
    pub(super) fn check_mosaic(name: &str, kernel: &VerifiedKernel<'_>) {
        let target = MosaicTarget::new(12, 1).unwrap();
        MosaicCompiler
            .compile(kernel, &target, &MosaicOptions::default(), &KernelSchedule::default())
            .unwrap_or_else(|error| panic!("{name} {error}"));
    }

    /// Outcome of probing Triton admission for one verified definition.
    #[derive(Debug)]
    pub(super) enum TritonResult {
        MissingBarrier,
        Lowered,
        Admitted,
    }

    /// Triton checks native compiler availability after verifying the module. A missing barrier dialect fails
    /// earlier and prevents lowering the masked swap even when only inspecting its IR.
    pub(super) fn check_triton(name: &str, kernel: &VerifiedKernel<'_>) -> TritonResult {
        let target = TritonTarget::Cuda { major: 12, minor: 1 };
        let result =
            TritonCompiler::new().admit(kernel, &target, &TritonOptions::default(), &KernelSchedule::default());
        if name == "extract_negatives" && DialectHandle::triton_ttg().is_err() {
            assert!(matches!(
                result,
                Err(KernelCompilationError::Unsupported { operation: "masked_swap", requested, .. })
                    if requested == "the linked native archive lacks TritonGPU barriers"
            ));
            return TritonResult::MissingBarrier;
        }
        match result {
            Ok(()) => TritonResult::Admitted,
            Err(KernelCompilationError::Unavailable { message }) => {
                assert_eq!(message, "linked native archive does not include the requested Triton compiler target");
                TritonResult::Lowered
            }
            Err(error) => panic!("Triton {name} {error}"),
        }
    }

    /// Only the expected compiler probe failure proves that this invocation finished lowering the original case.
    pub(super) fn check_cutile(name: &str, kernel: &VerifiedKernel<'_>) {
        let target = CuTileTarget::new(12, 1).unwrap();
        let compiler = CuTileCompiler::new(PathBuf::from(MISSING_TILEIRAS));
        let result = compiler.admit(kernel, &target, &CuTileOptions::default(), &KernelSchedule::default());
        assert!(
            matches!(&result, Err(KernelCompilationError::Unavailable { message })
                if message.starts_with(&format!("`{MISSING_TILEIRAS}`:"))),
            "cuTile {name} {result:?}",
        );
    }

    #[test]
    fn test_compiler_admission() {
        // Verification requires every prefetched scalar to be specialized into a constant first, so no compiler
        // receives a runtime prefetch, and `macro_definitions` specializes `gather_block` to the block index 2.
        let definition =
            gather_block::definition(&ArrayType::new_static(DataType::F32, [512]), &ArrayType::scalar(DataType::I32))
                .unwrap();
        assert!(matches!(
            definition.verify(),
            Err(KernelInitializationError::UnsupportedLaunch { boundary: "unspecialized scalar prefetch" }),
        ));

        let definitions = macro_definitions();
        assert_eq!(definitions.len(), 18);
        let mut triton_lowered = 0;
        let mut triton_admitted = 0;
        for (name, definition) in &definitions {
            let kernel = definition.verify().unwrap_or_else(|error| panic!("{name} {error}"));
            check_mosaic(name, &kernel);
            check_cutile(name, &kernel);
            let triton = check_triton(name, &kernel);
            triton_lowered += usize::from(!matches!(triton, TritonResult::MissingBarrier));
            triton_admitted += usize::from(matches!(triton, TritonResult::Admitted));
            eprintln!("{name} admitted and serialized by Mosaic GPU, lowered by cuTile, Triton {triton:?}");
        }

        let barriers = DialectHandle::triton_ttg().is_ok();
        let lowered = definitions.len() * 2 + triton_lowered;
        assert_eq!(lowered, if barriers || triton_admitted > 0 { 54 } else { 53 });
        assert!(triton_admitted == 0 || triton_admitted == definitions.len());
        eprintln!("Mosaic GPU admitted 18, cuTile admitted 0 with missing tileiras, Triton admitted {triton_admitted}");
        eprintln!("{lowered}/54 verified lowerings for CUDA compute capability 12.1");

        // The device precision fixture uses the same loop with a contraction width of one.
        let case = precision_case();
        check_cutile(case.name, &case.definition.verify().unwrap());
    }

    #[test]
    fn test_kernel_schedule() {
        /// The tile width determines the program and is independent of the compiler's pipeline depth.
        #[kernel(requires = left.shape()[0] == right.shape()[0])]
        fn tiled_add<const WIDTH: usize>(
            #[input(data_type = F32, rank = 1)] left: &Array,
            #[input(data_type = F32, rank = 1)] right: &Array,
            #[output(data_type = F32, shape = [left.shape()[0]], tile = [WIDTH], boundary = masked)] output: &mut Array,
        ) {
            let [block] = output.tile_index();
            let left_tiles = left.tiles([WIDTH]).pad(0.0);
            let right_tiles = right.tiles([WIDTH]).pad(0.0);
            output.store(left_tiles.load([block]) + right_tiles.load([block]));
        }

        /// Requests a specific stage count and allows up to 4 KiB of scratch storage.
        const fn schedule(stages: NonZeroUsize) -> KernelSchedule {
            KernelSchedule::new().with_pipeline_stages(stages).with_maximum_scratch_bytes(4096)
        }

        let vector = ArrayType::new_static(DataType::F32, [1003]);
        let definition = tiled_add::definition::<256>(&vector, &vector).unwrap();
        let key = definition.semantic_key().unwrap();
        assert_eq!(key, vector_add::definition(&vector, &vector).unwrap().semantic_key().unwrap());
        assert_ne!(key, tiled_add::definition::<128>(&vector, &vector).unwrap().semantic_key().unwrap());
        let kernel = definition.verify().unwrap();
        let one = schedule(NonZeroUsize::new(1).unwrap());
        let eight = schedule(NonZeroUsize::new(8).unwrap());
        let buffered = one.with_buffering_depth(NonZeroUsize::new(2).unwrap());

        // Mosaic records both the stage count and the depth used for pending copy groups.
        let target = MosaicTarget::new(12, 1).unwrap();
        let options = MosaicOptions::default();
        let configuration = |schedule| MosaicCompiler.configuration_key(&target, &options, schedule).unwrap();
        assert_ne!(configuration(&one), configuration(&eight));
        assert_ne!(configuration(&one), configuration(&buffered));

        // The addition uses neither pipeline stages nor copy groups. All three requests can share one trial.
        let tuning_key = |schedule| {
            let report = MosaicCompiler.report(&kernel, &target, &options, schedule);
            let code = MosaicCompiler.code_generation_key(&target, &options, &report).unwrap();
            report.tuning_key(code)
        };
        let trial = tuning_key(&one).unwrap();
        assert_eq!(trial, tuning_key(&eight).unwrap());
        assert_eq!(trial, tuning_key(&buffered).unwrap());
        let required = MosaicCompiler.compile(&kernel, &target, &options, &one).unwrap().shared_memory_bytes();
        assert!(required <= one.maximum_scratch_bytes().unwrap());
        assert_eq!(MosaicCompiler.compile(&kernel, &target, &options, &eight).unwrap().shared_memory_bytes(), required);

        let zero = one.with_maximum_scratch_bytes(0);
        assert_eq!(tuning_key(&zero), None);
        assert!(matches!(
            MosaicCompiler.compile(&kernel, &target, &options, &zero),
            Err(KernelCompilationError::Compiler(MosaicError::SharedMemory { required: bytes, maximum: 0 }))
                if bytes == required,
        ));

        // Triton lowers both endpoint schedules before probing the native target. Invalid schedules fail
        // independently of that target's availability.
        let target = TritonTarget::Cuda { major: 12, minor: 1 };
        let triton = TritonCompiler::new();
        let options = TritonOptions::default();
        for schedule in [&one, &eight] {
            match triton.admit(&kernel, &target, &options, schedule) {
                Ok(()) => {}
                Err(KernelCompilationError::Unavailable { message }) => {
                    assert_eq!(message, "linked native archive does not include the requested Triton compiler target");
                }
                Err(error) => panic!("{error}"),
            }
        }
        for invalid in [schedule(NonZeroUsize::new(9).unwrap()), buffered] {
            assert!(matches!(
                triton.configuration_key(&target, &options, &invalid),
                Err(KernelCompilationError::Compiler(TritonError::Invalid { message }))
                    if message == "Triton supports at most eight pipeline stages and no buffering-depth override",
            ));
        }

        // cuTile cannot guarantee a maximum scratch allocation, including an explicit zero limit.
        let compiler = CuTileCompiler::new(PathBuf::from(MISSING_TILEIRAS));
        assert!(matches!(
            compiler.admit(&kernel, &CuTileTarget::new(12, 1).unwrap(), &CuTileOptions::default(), &zero),
            Err(KernelCompilationError::Unsupported { operation: "kernel_call", requested, .. })
                if requested == "cuTile does not expose a validated compiler scratch-memory bound",
        ));
        assert_eq!(definition.semantic_key().unwrap(), key);
    }
}
