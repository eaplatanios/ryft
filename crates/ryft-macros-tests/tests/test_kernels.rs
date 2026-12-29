extern crate ryft_core as core_alias;
extern crate ryft_kernels as kernels_alias;

use indoc::indoc;
use pretty_assertions::assert_eq;

use core_alias::{
    Abs, AddOperation, Array, ArrayIrOperation, ArrayIrType, ArrayIrValue, ArrayOperation, ArrayType, Atan2,
    BROADCAST_OPERATION_NAME, CONCATENATE_OPERATION_NAME, CONDITION_OPERATION_NAME, Ceil, Clamp, Compare,
    ComparisonDirection, Condition, Context, ConvertElementType, Cos, DOT_OPERATION_NAME, DataType, Dimension,
    DimensionBounds, DimensionError, DimensionVariable, Dot, DotDimensionNumbers, Erf, Exp, ExpM1, Floor, Ln1p, Log,
    LogAddExp, LogicalMesh, Logistic, MAX_DIMENSION_EXTENT, Maximum, Memory, MeshAxis, MeshAxisType, Minimum,
    NestedTracingContext, Operation, Pow, ProgramError, ProjectedValue, REDUCE_OPERATION_NAME,
    REFERENCE_READ_OPERATION_NAME, REFERENCE_WRITE_OPERATION_NAME, RESHAPE_OPERATION_NAME, REVERSE_OPERATION_NAME,
    Reduce, ReductionKind, ReferenceAtomicAddUpdate, ReferenceRead, ReferenceWrite, Reshape, Round, Rsqrt, Select,
    Shape, Sharding, Sign, Sin, Sqrt, TRANSPOSE_OPERATION_NAME, Tan, Tanh, Tracer, TracingContext, TypeError, Typed,
    bf16, f16,
};
use kernels_alias::{
    BoundaryPolicy, Grid, GridAxis, GridExecution, KernelCallOperation, KernelContextExtension, KernelDefinition,
    KernelError, KernelOperation, KernelParameterAccess, MappingExpression, ParameterWindow,
};

mod kernels;

/// Adds two vectors. This is the only kernel that names its namespace with a leading `::`.
#[ryft_macros::kernel(crate = "::kernels_alias", requires = left.shape()[0] == right.shape()[0])]
fn add(
    #[input(data_type = F32, rank = 1)] left: &Array,
    #[input(data_type = F32, rank = 1)] right: &Array,
    #[output(data_type = F32, shape = [left.shape()[0]])] output: &mut Array,
) {
    let first = left.load();
    let second = right.load();
    output.store(first + second);
}

/// Multiplies two matrices using a whole-array kernel body.
#[ryft_macros::kernel(crate = "kernels_alias", requires = left.shape()[1] == right.shape()[0])]
fn matmul(
    #[input(data_type = F32, rank = 2)] left: &Array,
    #[input(data_type = F32, rank = 2)] right: &Array,
    #[output(data_type = F32, shape = [left.shape()[0], right.shape()[1]])] output: &mut Array,
) {
    output.store(left.load().dot(right.load()));
}

/// Contracts the middle axis of a rank-3 array with the first axis of a matrix.
#[ryft_macros::kernel(crate = "kernels_alias")]
fn higher_rank_dot(
    #[input(data_type = F32, rank = 3)] left: &Array,
    #[input(data_type = F32, rank = 2)] right: &Array,
    #[output(data_type = F32, shape = [left.shape()[0], left.shape()[2], right.shape()[1]])] output: &mut Array,
) {
    output.store(left.load().dot(right.load()));
}

/// Multiplies two matrices using padded tile loads on a parallel grid over the output tiles.
#[ryft_macros::kernel(crate = "kernels_alias", requires = left.shape()[1] == right.shape()[0])]
fn tiled_matmul(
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

/// Subtracts the tiles of two vectors, with the tiled output declared before both of its inputs.
#[ryft_macros::kernel(crate = "kernels_alias", requires = left.shape()[0] == right.shape()[0])]
fn tiled_difference_output_first(
    #[output(data_type = F32, shape = [left.shape()[0]], tile = [2], boundary = masked)] output: &mut Array,
    #[input(data_type = F32, rank = 1)] left: &Array,
    #[input(data_type = F32, rank = 1)] right: &Array,
) {
    let [block] = output.tile_index();
    let left_tiles = left.tiles([2]).pad(0.0);
    let right_tiles = right.tiles([2]).pad(0.0);
    output.store(left_tiles.load([block]) - right_tiles.load([block]));
}

/// Subtracts the tiles of two vectors, with the tiled output declared between its inputs.
#[ryft_macros::kernel(crate = "kernels_alias", requires = left.shape()[0] == right.shape()[0])]
fn tiled_difference_output_middle(
    #[input(data_type = F32, rank = 1)] left: &Array,
    #[output(data_type = F32, shape = [left.shape()[0]], tile = [2], boundary = masked)] output: &mut Array,
    #[input(data_type = F32, rank = 1)] right: &Array,
) {
    let [block] = output.tile_index();
    let left_tiles = left.tiles([2]).pad(0.0);
    let right_tiles = right.tiles([2]).pad(0.0);
    output.store(left_tiles.load([block]) - right_tiles.load([block]));
}

/// Subtracts the tiles of two vectors, with the tiled output declared after both of its inputs.
#[ryft_macros::kernel(crate = "kernels_alias", requires = left.shape()[0] == right.shape()[0])]
fn tiled_difference_output_last(
    #[input(data_type = F32, rank = 1)] left: &Array,
    #[input(data_type = F32, rank = 1)] right: &Array,
    #[output(data_type = F32, shape = [left.shape()[0]], tile = [2], boundary = masked)] output: &mut Array,
) {
    let [block] = output.tile_index();
    let left_tiles = left.tiles([2]).pad(0.0);
    let right_tiles = right.tiles([2]).pad(0.0);
    output.store(left_tiles.load([block]) - right_tiles.load([block]));
}

/// Constructs a vector without inputs. Its `#[cfg_attr]` attribute applies only to the generated callable.
#[ryft_macros::kernel(crate = "kernels_alias")]
#[cfg_attr(all(), inline)]
fn zero(#[output(data_type = F32, shape = [2])] output: &mut Array) {
    let value = zeros::<f32>([2]);
    output.store(value);
}

/// Reduces a vector through the canonical sum operation.
#[ryft_macros::kernel(crate = "kernels_alias")]
fn sum(#[input(data_type = F32, rank = 1)] input: &Array, #[output(data_type = F32, shape = [])] output: &mut Array) {
    output.store(input.load().sum([0]));
}

/// Carries an accumulator through a loop whose bound depends on the input shape.
#[ryft_macros::kernel(crate = "kernels_alias")]
fn accumulate(
    #[input(data_type = F32, rank = 1)] input: &Array,
    #[output(data_type = F32, shape = [input.shape()[0]])] output: &mut Array,
) {
    let mut accumulator = zeros::<f32>([input.shape()[0]]);
    for depth in 0..input.shape()[0].div_ceil(1) {
        accumulator += input.load();
    }
    output.store(accumulator);
}

/// Selects additive or subtractive updates inside a staged loop.
#[ryft_macros::kernel(crate = "kernels_alias")]
fn conditional_accumulate(
    #[input(data_type = Boolean, rank = 0)] flag: &Array,
    #[input(data_type = F32, rank = 1)] input: &Array,
    #[output(data_type = F32, shape = [input.shape()[0]])] output: &mut Array,
) {
    let mut accumulator = zeros::<f32>([input.shape()[0]]);
    for depth in 0..3 {
        if flag.load() {
            accumulator += input.load();
        } else {
            accumulator -= input.load();
        }
    }
    output.store(accumulator);
}

/// Multiplies a vector by twice itself through a compound assignment whose right-hand side input is a binary
/// expression.
#[ryft_macros::kernel(crate = "kernels_alias")]
fn compound_assignment(
    #[input(data_type = F32, rank = 1)] input: &Array,
    #[output(data_type = F32, shape = [input.shape()[0]])] output: &mut Array,
) {
    let mut value = input.load();
    value *= input.load() + input.load();
    output.store(value);
}

/// Kernels whose namespace, element type, and shape metadata resolve relative to their declaring modules.
mod relative {
    use kernels_alias as kernels;

    type Element = f32;
    type Accumulator = i32;
    const WIDTH: usize = 3;

    /// Constructs a vector of zeros with the element type `Element`.
    #[ryft_macros::kernel(crate = "kernels")]
    pub(super) fn zero(#[output(data_type = F32, shape = [WIDTH])] output: &mut Array) {
        output.store(zeros::<Element>([WIDTH]));
    }

    /// Accumulates products of signed bytes in a wider integer type.
    #[ryft_macros::kernel(crate = "kernels")]
    pub(super) fn product(
        #[input(data_type = I8, rank = 2)] left: &Array,
        #[input(data_type = I8, rank = 2)] right: &Array,
        #[output(data_type = I32, shape = [left.shape()[0], right.shape()[1]])] output: &mut Array,
    ) {
        output.store(left.load().dot::<self::Accumulator>(right.load()));
    }

    /// Shadows the parent's `WIDTH` so resolving `super` from the generated module would change the result.
    pub(super) mod nested {
        const WIDTH: usize = 2;

        /// Constructs a vector of ones using both widths and the parent's namespace and element type.
        #[ryft_macros::kernel(crate = "super::kernels")]
        pub(crate) fn ones(#[output(data_type = F32, shape = [super::WIDTH + self::WIDTH])] output: &mut Array) {
            output.store(ones::<super::Element>([super::WIDTH + self::WIDTH]));
        }
    }
}

/// Kernel with the default namespace next to a local module named `ryft`, which the generated paths must not name.
mod shadowed {
    mod ryft {}

    /// Copies a vector.
    #[::ryft::kernel]
    pub(super) fn copy(
        #[input(data_type = I32, rank = 1)] input: &Array,
        #[output(data_type = I32, shape = [input.shape()[0]])] output: &mut Array,
    ) {
        output.store(input.load());
    }
}

const LOCATED_SOURCE_LINE: u32 = line!() + 7;
/// Copies a vector, recording the source location of its store.
#[ryft_macros::kernel(crate = "kernels_alias")]
fn located(
    #[input(data_type = F32, rank = 1)] input: &Array,
    #[output(data_type = F32, shape = [input.shape()[0]])] output: &mut Array,
) {
    output.store(input.load());
}

/// Multiplies two matrices whose extents are multiples of 2, accumulating each output block over the sequential grid
/// axis `k` after zeroing it at the first step.
#[ryft_macros::kernel(
    crate = "kernels_alias",
    grid(
        i = left.shape()[0].div_ceil(2),
        j = right.shape()[1].div_ceil(2),
        k = sequential(left.shape()[1].div_ceil(2)),
    ),
    requires = left.shape()[1] == right.shape()[0],
)]
fn carried_matmul(
    #[input(data_type = F32, rank = 2, block = [2, 2], index = [i, k])] left: &Array,
    #[input(data_type = F32, rank = 2, block = [2, 2], index = [k, j])] right: &Array,
    #[output(data_type = F32, shape = [left.shape()[0], right.shape()[1]], block = [2, 2], index = [i, j])]
    output: &mut Array,
) {
    if k == 0 {
        output.store(zeros::<f32>([2, 2]));
    }
    output.accumulate(left.load().dot(right.load()));
}

/// Multiplies two matrices of any shape like [`carried_matmul()`], with masked edge blocks whose padding is zero.
#[ryft_macros::kernel(
    crate = "kernels_alias",
    grid(
        i = parallel(left.shape()[0].div_ceil(2)),
        j = right.shape()[1].div_ceil(2),
        k = sequential(left.shape()[1].div_ceil(2)),
    ),
    requires = left.shape()[1] == right.shape()[0],
)]
fn masked_carried_matmul(
    #[input(data_type = F32, rank = 2, block = [2, 2], index = [i, k], boundary = masked)] left: &Array,
    #[input(data_type = F32, rank = 2, block = [2, 2], index = [k, j], boundary = masked)] right: &Array,
    #[output(
        data_type = F32,
        shape = [left.shape()[0], right.shape()[1]],
        block = [2, 2],
        index = [i, j],
        boundary = masked,
    )]
    output: &mut Array,
) {
    if k == 0 {
        output.store(zeros::<f32>([2, 2]));
    }
    output.accumulate(left.load_or(0.0).dot(right.load_or(0.0)));
}

/// Converts the elements of a vector to integers and keeps the elements above `2.5`, in two outputs.
#[ryft_macros::kernel(crate = "kernels_alias", grid(i = input.shape()[0].div_ceil(2)))]
fn split(
    #[input(data_type = F32, rank = 1, block = [2], index = [i])] input: &Array,
    #[output(data_type = I32, shape = [input.shape()[0]], block = [2], index = [i])] converted: &mut Array,
    #[output(data_type = F32, shape = [input.shape()[0]], block = [2], index = [i])] thresholded: &mut Array,
) {
    let value = input.load();
    converted.store(value as i32);
    let threshold = full([2], 2.5f32);
    let zero = zeros::<f32>([2]);
    thresholded.store(select(value > threshold, value, zero));
}

/// Increments each element of `counts` in place and atomically adds the number of elements to `total`.
#[ryft_macros::kernel(crate = "kernels_alias", grid(i = counts.shape()[0]))]
fn count(
    #[inout(data_type = I32, rank = 1, block = [1], index = [i])] counts: &mut Array,
    #[inout(data_type = I32, rank = 0)] total: &mut Array,
) {
    counts.accumulate(ones::<i32>([1]));
    total.atomic_accumulate(ones::<i32>([]));
}

/// Negates the negative elements of a vector in place, in masked blocks whose padding is never written.
#[ryft_macros::kernel(crate = "kernels_alias", grid(i = values.shape()[0].div_ceil(2)))]
fn absolute(#[inout(data_type = I32, rank = 1, block = [2], index = [i], boundary = masked)] values: &mut Array) {
    let value = values.load_or(0);
    values.store_where(-value, value < 0);
}

/// Returns which elements of the masked blocks of a vector of 3 elements are valid.
#[ryft_macros::kernel(crate = "kernels_alias", grid(i = 2))]
fn validity(
    #[input(data_type = I32, rank = 1, block = [2], index = [i], boundary = masked)] input: &Array,
    #[output(data_type = Boolean, shape = [4], block = [2], index = [i])] output: &mut Array,
) {
    output.store(input.window_mask());
}

/// Loads the elements of a vector of 2 elements that a computed mask selects into a vector of 4 elements, filling the
/// other elements and the padding of the masked window with `7`.
#[ryft_macros::kernel(crate = "kernels_alias", grid(i = 1))]
fn select_elements(
    #[input(data_type = I32, rank = 1, block = [4], index = [i], boundary = masked)] input: &Array,
    #[output(data_type = I32, shape = [4])] output: &mut Array,
) {
    output.store(input.load_where(iota::<i32>(4) != 1, 7));
}

/// Swaps the elements of the masked blocks of `values` that a computed mask selects with `9 + index`, and returns the
/// previous elements with `-1` for the elements that were not swapped.
#[ryft_macros::kernel(crate = "kernels_alias", grid(i = values.shape()[0].div_ceil(4)))]
fn swap(
    #[inout(data_type = I32, rank = 1, block = [4], index = [i], boundary = masked)] values: &mut Array,
    #[output(data_type = I32, shape = [values.shape()[0]], block = [4], index = [i], boundary = masked)]
    previous: &mut Array,
) {
    let indices = iota::<i32>(4);
    let mask = indices != 1;
    previous.store(values.swap_where(indices + full([4], 9), mask, -1));
}

/// Copies a scalar through scratch storage.
#[ryft_macros::kernel(crate = "kernels_alias")]
fn scratch_copy(
    #[input(data_type = I32, rank = 0)] input: &Array,
    #[output(data_type = I32, shape = [])] output: &mut Array,
) {
    let storage = scratch::<i32>([]);
    storage.store(input.load());
    output.store(storage.load());
}

/// Copies a vector asynchronously through aligned scratch storage.
#[ryft_macros::kernel(crate = "kernels_alias")]
fn staged_copy(
    #[input(data_type = I32, rank = 1)] input: &Array,
    #[output(data_type = I32, shape = [input.shape()[0]])] output: &mut Array,
) {
    let staging = scratch_aligned::<i32>([input.shape()[0]], 16);
    let token = input.copy_to(staging);
    token.wait();
    output.store(staging.load());
}

/// Gathers the block of 2 elements of `input` whose block index is the prefetched `offset`.
#[ryft_macros::kernel(crate = "kernels_alias", grid(i = 1))]
fn gather(
    #[prefetch(data_type = I32)] offset: &Array,
    #[input(data_type = I32, rank = 1, block = [2], index = [offset])] input: &Array,
    #[output(data_type = I32, shape = [2])] output: &mut Array,
) {
    output.store(input.load());
}

/// Reverses the blocks of 2 elements of a vector of 6 elements through element starts that run backwards.
#[ryft_macros::kernel(crate = "kernels_alias", grid(i = 3))]
fn reverse_blocks(
    #[input(data_type = I32, rank = 1, block = [2], start = [4 - i * 2])] input: &Array,
    #[output(data_type = I32, shape = [6], block = [2], index = [i])] output: &mut Array,
) {
    output.store(input.load());
}

/// Copies the block of 2 elements at block index `COORDINATE_BLOCK` and the block of 2 elements that starts at element
/// `COORDINATE_BLOCK` of a vector of 6 elements, through window metadata that names a constant.
#[ryft_macros::kernel(crate = "kernels_alias", grid(i = 1))]
fn constant_windows(
    #[input(data_type = I32, rank = 1, block = [2], index = [i + COORDINATE_BLOCK])] blocks: &Array,
    #[input(data_type = I32, rank = 1, block = [2], start = [COORDINATE_BLOCK])] elements: &Array,
    #[output(data_type = I32, shape = [2], block = [2], index = [i])] block_output: &mut Array,
    #[output(data_type = I32, shape = [2], block = [2], index = [i])] element_output: &mut Array,
) {
    block_output.store(blocks.load());
    element_output.store(elements.load());
}

/// Copies the last two columns of a matrix through a static slice.
#[ryft_macros::kernel(crate = "kernels_alias")]
fn columns(
    #[input(data_type = I32, rank = 2)] input: &Array,
    #[output(data_type = I32, shape = [input.shape()[0], 2])] output: &mut Array,
) {
    let tail = input.slice([.., 1..input.shape()[1]]);
    output.store(tail.load());
}

/// Adds a vector into the first elements of an `inout` vector through a slice.
#[ryft_macros::kernel(crate = "kernels_alias")]
fn add_prefix(
    #[input(data_type = I32, rank = 1)] input: &Array,
    #[inout(data_type = I32, rank = 1)] output: &mut Array,
) {
    output.slice([0..input.shape()[0]]).accumulate(input.load());
}

/// Swaps each valid element with `7` and adds the previous element into the same slice.
#[ryft_macros::kernel(crate = "kernels_alias", grid(i = values.shape()[0].div_ceil(2)))]
fn accumulate_after_swap(
    #[inout(data_type = I32, rank = 1, block = [2], index = [i], boundary = masked)] values: &mut Array,
) {
    let block = values.slice([..]);
    block.accumulate(block.swap_where(full::<i32>([2], 7), values.window_mask(), 0));
}

/// Loads the last two elements of a masked window, filling any padding with `-1`.
#[ryft_macros::kernel(crate = "kernels_alias", grid(i = 1))]
fn padded_tail(
    #[input(data_type = I32, rank = 1, block = [3], index = [i], boundary = masked)] input: &Array,
    #[output(data_type = I32, shape = [2])] output: &mut Array,
) {
    output.store(input.slice([1..3]).load_or(-1));
}

/// Loads the second element of `first` through a slice of a local that is rebound to `second` after the slice is
/// declared, followed by the second element of `second` through the rebound local.
#[ryft_macros::kernel(crate = "kernels_alias")]
fn rebound_slice_load(
    #[input(data_type = I32, rank = 1)] first: &Array,
    #[input(data_type = I32, rank = 1)] second: &Array,
    #[output(data_type = I32, shape = [2])] output: &mut Array,
) {
    let mut source = first;
    let element = source.slice([1..2]);
    source = second;
    output.slice([0..1]).store(element.load());
    output.slice([1..2]).store(source.slice([1..2]).load());
}

/// Stores `7` into the first element of `values` through a slice of a local that is rebound to scratch storage after
/// the slice is declared, then increments that element through `values`. `observed` records the element through
/// `values` after the store and through the slice after the increment.
#[ryft_macros::kernel(crate = "kernels_alias")]
fn rebound_slice_store(
    #[inout(data_type = I32, rank = 1)] values: &mut Array,
    #[output(data_type = I32, shape = [2])] observed: &mut Array,
) {
    let mut target = values;
    let head = target.slice([0..1]);
    target = scratch::<i32>([2]);
    target.store(zeros::<i32>([2]));
    head.store(full([1], 7i32));
    observed.slice([0..1]).store(values.slice([0..1]).load());
    values.slice([0..1]).accumulate(ones::<i32>([1]));
    observed.slice([1..2]).store(head.load());
}

/// Sums the second elements of `first` and the first elements of `second` twice in a staged loop, through a slice of
/// a local that is rebound to `second` after the slice is declared and through a slice of the rebound local that the
/// loop body declares. After the loop, loads through the first slice and through the rebound local.
#[ryft_macros::kernel(crate = "kernels_alias")]
fn rebound_slice_loop(
    #[input(data_type = I32, rank = 1)] first: &Array,
    #[input(data_type = I32, rank = 1)] second: &Array,
    #[output(data_type = I32, shape = [3])] output: &mut Array,
) {
    let mut source = first;
    let element = source.slice([1..2]);
    source = second;
    let mut total = zeros::<i32>([1]);
    for step in 0..2 {
        let inner = source.slice([0..1]);
        total += element.load() + inner.load();
    }
    output.slice([0..1]).store(total);
    output.slice([1..2]).store(element.load());
    output.slice([2..3]).store(source.slice([1..2]).load());
}

/// Loads the second element of `first` through a slice of a local that is rebound to `second` after the slice is
/// declared, inside the `true` branch of a staged condition and after it. The `false` branch loads the second element
/// of `second` through the rebound local instead.
#[ryft_macros::kernel(crate = "kernels_alias")]
fn rebound_slice_condition(
    #[input(data_type = Boolean, rank = 0)] flag: &Array,
    #[input(data_type = I32, rank = 1)] first: &Array,
    #[input(data_type = I32, rank = 1)] second: &Array,
    #[output(data_type = I32, shape = [3])] output: &mut Array,
) {
    let mut source = first;
    let element = source.slice([1..2]);
    source = second;
    let mut inside = zeros::<i32>([1]);
    if flag.load() {
        inside = element.load();
    } else {
        inside = source.slice([1..2]).load();
    }
    output.slice([0..1]).store(inside);
    output.slice([1..2]).store(element.load());
    output.slice([2..3]).store(source.slice([1..2]).load());
}

/// Loads the first element of `first` through a slice of a local that is declared with a raw identifier and sliced
/// through its ordinary spelling, and through a slice of a mutable local that is declared with an ordinary identifier,
/// sliced through its raw spelling, and rebound to `second` through its raw spelling after the slice is declared,
/// followed by the first element of `second` through the rebound local.
#[ryft_macros::kernel(crate = "kernels_alias")]
fn raw_identifier_slices(
    #[input(data_type = I32, rank = 1)] first: &Array,
    #[input(data_type = I32, rank = 1)] second: &Array,
    #[output(data_type = I32, shape = [3])] output: &mut Array,
) {
    let r#source = first;
    let element = source.slice([0..1]);
    let mut target = first;
    let saved = r#target.slice([0..1]);
    r#target = second;
    output.slice([0..1]).store(element.load());
    output.slice([1..2]).store(saved.load());
    output.slice([2..3]).store(target.slice([0..1]).load());
}

/// Copies a vector.
#[ryft_macros::kernel(crate = "kernels_alias")]
fn copy(
    #[input(data_type = I32, rank = 1)] input: &Array,
    #[output(data_type = I32, shape = [input.shape()[0]])] output: &mut Array,
) {
    output.store(input.load());
}

/// Combines constant vectors of 3 elements.
#[ryft_macros::kernel(crate = "kernels_alias")]
fn constants(#[output(data_type = I32, shape = [3])] output: &mut Array) {
    output.store(iota::<i32>(3) + ones::<i32>([3]) * full::<i32>([3], 2));
}

/// Stores the smallest signed byte, whose positive magnitude does not fit in an `i8`.
#[ryft_macros::kernel(crate = "kernels_alias")]
fn minimum_signed_byte(#[output(data_type = I8, shape = [])] output: &mut Array) {
    output.store(-128i8);
}

/// Applies elementwise logic to two Boolean vectors.
#[ryft_macros::kernel(crate = "kernels_alias")]
fn logic(
    #[input(data_type = Boolean, rank = 1)] left: &Array,
    #[input(data_type = Boolean, rank = 1)] right: &Array,
    #[output(data_type = Boolean, shape = [left.shape()[0]])] output: &mut Array,
) {
    output.store((left.load() & right.load()) ^ !(left.load() | right.load()));
}

/// Negates the remainder of two integer vectors.
#[ryft_macros::kernel(crate = "kernels_alias")]
fn negated_remainder(
    #[input(data_type = I32, rank = 1)] left: &Array,
    #[input(data_type = I32, rank = 1)] right: &Array,
    #[output(data_type = I32, shape = [left.shape()[0]])] output: &mut Array,
) {
    output.store(-(left.load() % right.load()));
}

/// Combines a vector with unsuffixed literals, which take its element type, as either input of an operation.
#[ryft_macros::kernel(crate = "kernels_alias")]
fn unsuffixed_literals(
    #[input(data_type = F32, rank = 1)] input: &Array,
    #[output(data_type = F32, shape = [input.shape()[0]])] scaled: &mut Array,
    #[output(data_type = F32, shape = [input.shape()[0]])] rectified: &mut Array,
    #[output(data_type = F32, shape = [input.shape()[0]])] complemented: &mut Array,
    #[output(data_type = Boolean, shape = [input.shape()[0]])] positive: &mut Array,
) {
    scaled.store(input.load() * 2.0);
    rectified.store(input.load().maximum(0.0));
    complemented.store(1 - input.load());
    positive.store(0.5 < input.load());
}

/// Adds an integer literal beyond the `i32` range to a 64-bit integer vector.
#[ryft_macros::kernel(crate = "kernels_alias")]
fn wide_integer_literal(
    #[input(data_type = I64, rank = 1)] input: &Array,
    #[output(data_type = I64, shape = [input.shape()[0]])] output: &mut Array,
) {
    output.store(input.load() + 3_000_000_000);
}

/// Compares a byte vector with an integer literal that its element type cannot represent.
#[ryft_macros::kernel(crate = "kernels_alias")]
fn out_of_range_integer_literal(
    #[input(data_type = U8, rank = 1)] input: &Array,
    #[output(data_type = Boolean, shape = [input.shape()[0]])] output: &mut Array,
) {
    output.store(input.load() < 256);
}

/// Compares a single-precision vector of two elements with a floating-point literal just above the midpoint of two of
/// its values, and fills the elements that a slice and scratch storage do not select with that literal.
#[ryft_macros::kernel(crate = "kernels_alias")]
fn midpoint_floating_point_literal(
    #[input(data_type = F32, rank = 1)] input: &Array,
    #[input(data_type = Boolean, rank = 1)] mask: &Array,
    #[output(data_type = Boolean, shape = [input.shape()[0]])] below: &mut Array,
    #[output(data_type = F32, shape = [input.shape()[0]])] filled: &mut Array,
    #[output(data_type = F32, shape = [input.shape()[0]])] staged: &mut Array,
) {
    below.store(input.load() < 1.0000000596046448);
    let values = input.slice([..]);
    filled.store(values.load_where(mask.load(), 1.0000000596046448));
    let storage = scratch::<f32>([2]);
    storage.store(input.load());
    staged.store(storage.load_where(mask.load(), 1.0000000596046448));
}

/// Adds an integer literal that exceeds every Rust integer type (i.e., `2^129`) to a double-precision vector, in its
/// decimal and in its hexadecimal spelling.
#[ryft_macros::kernel(crate = "kernels_alias")]
fn wide_literals(
    #[input(data_type = F64, rank = 1)] input: &Array,
    #[output(data_type = F64, shape = [input.shape()[0]])] decimal: &mut Array,
    #[output(data_type = F64, shape = [input.shape()[0]])] hexadecimal: &mut Array,
) {
    decimal.store(input.load() + 680564733841876926926749214863536422912);
    hexadecimal.store(input.load() + 0x200000000000000000000000000000000);
}

/// Divides a single-precision vector by the negation of an integer zero and by a negative floating-point zero.
#[ryft_macros::kernel(crate = "kernels_alias")]
fn zero_divisors(
    #[input(data_type = F32, rank = 1)] input: &Array,
    #[output(data_type = F32, shape = [input.shape()[0]])] integer: &mut Array,
    #[output(data_type = F32, shape = [input.shape()[0]])] floating_point: &mut Array,
) {
    integer.store(input.load() / -0);
    floating_point.store(input.load() / -0.0);
}

/// Fills the elements of a 64-bit integer vector that a mask does not select with an integer literal that `f64` cannot
/// represent and with a floating-point literal, through the parameter itself, a slice of it, and scratch storage.
#[ryft_macros::kernel(crate = "kernels_alias")]
fn integer_fills(
    #[input(data_type = I64, rank = 1)] input: &Array,
    #[input(data_type = Boolean, rank = 1)] mask: &Array,
    #[output(data_type = I64, shape = [input.shape()[0]])] parameter_integer: &mut Array,
    #[output(data_type = I64, shape = [input.shape()[0]])] slice_integer: &mut Array,
    #[output(data_type = I64, shape = [input.shape()[0]])] scratch_integer: &mut Array,
    #[output(data_type = I64, shape = [input.shape()[0]])] parameter_float: &mut Array,
    #[output(data_type = I64, shape = [input.shape()[0]])] slice_float: &mut Array,
    #[output(data_type = I64, shape = [input.shape()[0]])] scratch_float: &mut Array,
) {
    let values = input.slice([..]);
    let storage = scratch::<i64>([2]);
    storage.store(input.load());
    parameter_integer.store(input.load_where(mask.load(), 9007199254740993));
    slice_integer.store(values.load_where(mask.load(), 9007199254740993));
    scratch_integer.store(storage.load_where(mask.load(), 9007199254740993));
    parameter_float.store(input.load_where(mask.load(), 9007199254740993.0));
    slice_float.store(values.load_where(mask.load(), 9007199254740993.0));
    scratch_float.store(storage.load_where(mask.load(), 9007199254740993.0));
}

/// Fills the elements of a single-precision vector that a mask does not select with integer literals and with a
/// floating-point literal just above the midpoint of two of its values, through the parameter itself, a slice of it,
/// and scratch storage.
#[ryft_macros::kernel(crate = "kernels_alias")]
fn floating_point_fills(
    #[input(data_type = F32, rank = 1)] input: &Array,
    #[input(data_type = Boolean, rank = 1)] mask: &Array,
    #[output(data_type = F32, shape = [input.shape()[0]])] parameter_integer: &mut Array,
    #[output(data_type = F32, shape = [input.shape()[0]])] slice_integer: &mut Array,
    #[output(data_type = F32, shape = [input.shape()[0]])] scratch_integer: &mut Array,
    #[output(data_type = F32, shape = [input.shape()[0]])] parameter_zero: &mut Array,
    #[output(data_type = F32, shape = [input.shape()[0]])] slice_zero: &mut Array,
    #[output(data_type = F32, shape = [input.shape()[0]])] scratch_zero: &mut Array,
    #[output(data_type = F32, shape = [input.shape()[0]])] parameter_float: &mut Array,
) {
    let values = input.slice([..]);
    let storage = scratch::<f32>([2]);
    storage.store(input.load());
    parameter_integer.store(input.load_where(mask.load(), 16777217));
    slice_integer.store(values.load_where(mask.load(), 16777217));
    scratch_integer.store(storage.load_where(mask.load(), 16777217));
    parameter_zero.store(input.load_where(mask.load(), -0));
    slice_zero.store(values.load_where(mask.load(), -0));
    scratch_zero.store(storage.load_where(mask.load(), -0));
    parameter_float.store(input.load_where(mask.load(), 1.0000000596046448));
}

/// Fills a byte vector with an integer literal that its element type cannot represent.
#[ryft_macros::kernel(crate = "kernels_alias")]
fn out_of_range_parameter_fill(
    #[input(data_type = U8, rank = 1)] input: &Array,
    #[input(data_type = Boolean, rank = 1)] mask: &Array,
    #[output(data_type = U8, shape = [input.shape()[0]])] output: &mut Array,
) {
    output.store(input.load_where(mask.load(), 256));
}

/// Fills a slice of a byte vector with an integer literal that its element type cannot represent.
#[ryft_macros::kernel(crate = "kernels_alias")]
fn out_of_range_slice_fill(
    #[input(data_type = U8, rank = 1)] input: &Array,
    #[input(data_type = Boolean, rank = 1)] mask: &Array,
    #[output(data_type = U8, shape = [input.shape()[0]])] output: &mut Array,
) {
    output.store(input.slice([..]).load_where(mask.load(), 256));
}

/// Fills byte scratch storage with an integer literal that its element type cannot represent.
#[ryft_macros::kernel(crate = "kernels_alias")]
fn out_of_range_scratch_fill(
    #[input(data_type = U8, rank = 1)] input: &Array,
    #[input(data_type = Boolean, rank = 1)] mask: &Array,
    #[output(data_type = U8, shape = [input.shape()[0]])] output: &mut Array,
) {
    let storage = scratch::<u8>([2]);
    storage.store(input.load());
    output.store(storage.load_where(mask.load(), 256));
}

/// Adds literals under casts to a single-precision vector and to a 64-bit integer vector. The first literal lies just
/// above the midpoint of two `f32` values, which its nearest `f64` does not, the second exceeds `i32`, and the third
/// is a floating-point literal under a cast to an integer type.
#[ryft_macros::kernel(crate = "kernels_alias", requires = single.shape()[0] == wide.shape()[0])]
fn cast_literals(
    #[input(data_type = F32, rank = 1)] single: &Array,
    #[input(data_type = I64, rank = 1)] wide: &Array,
    #[output(data_type = F32, shape = [single.shape()[0]])] rounded: &mut Array,
    #[output(data_type = I64, shape = [wide.shape()[0]])] exact: &mut Array,
    #[output(data_type = I64, shape = [wide.shape()[0]])] truncated: &mut Array,
) {
    rounded.store(single.load() + 1.0000000596046448 as f32);
    exact.store(wide.load() + 3_000_000_000 as i64);
    truncated.store(wide.load() + -1.5 as i64);
}

/// Adds an integer literal under a cast to a type that cannot represent it.
#[ryft_macros::kernel(crate = "kernels_alias")]
fn out_of_range_cast(
    #[input(data_type = U8, rank = 1)] input: &Array,
    #[output(data_type = U8, shape = [input.shape()[0]])] output: &mut Array,
) {
    output.store(input.load() + 256 as u8);
}

/// Selects the elements of a single-precision vector that a mask selects and a literal for every other element.
#[ryft_macros::kernel(crate = "kernels_alias", requires = input.shape()[0] == mask.shape()[0])]
fn select_literal(
    #[input(data_type = F32, rank = 1)] input: &Array,
    #[input(data_type = Boolean, rank = 1)] mask: &Array,
    #[output(data_type = F32, shape = [input.shape()[0]])] output: &mut Array,
) {
    output.store(select(mask.load(), input.load(), 1.0000000596046448));
}

/// Kernels that are compiled without any capability trait in scope, which generated code must not rely on.
mod unimported {
    /// Loads a vector through a slice, with a fill for the elements that a mask does not select.
    #[ryft_macros::kernel(crate = "kernels_alias", requires = input.shape()[0] == mask.shape()[0])]
    pub(super) fn slice_fill(
        #[input(data_type = F32, rank = 1)] input: &Array,
        #[input(data_type = Boolean, rank = 1)] mask: &Array,
        #[output(data_type = F32, shape = [input.shape()[0]])] output: &mut Array,
    ) {
        output.store(input.slice([..]).load_where(mask.load(), 1.5));
    }
}

/// Scales an integer vector by a floating-point literal, which keeps its own element type.
#[ryft_macros::kernel(crate = "kernels_alias")]
fn floating_point_literal_scaled_integers(
    #[input(data_type = I32, rank = 1)] input: &Array,
    #[output(data_type = I32, shape = [input.shape()[0]])] output: &mut Array,
) {
    output.store(input.load() * 2.0);
}

/// Compares two vectors with each comparison operator, comparing with an integer literal on either side in two cases.
#[ryft_macros::kernel(crate = "kernels_alias", requires = left.shape()[0] == right.shape()[0])]
fn comparisons(
    #[input(data_type = I32, rank = 1)] left: &Array,
    #[input(data_type = I32, rank = 1)] right: &Array,
    #[output(data_type = Boolean, shape = [left.shape()[0]])] equal: &mut Array,
    #[output(data_type = Boolean, shape = [left.shape()[0]])] not_equal: &mut Array,
    #[output(data_type = Boolean, shape = [left.shape()[0]])] less: &mut Array,
    #[output(data_type = Boolean, shape = [left.shape()[0]])] less_or_equal: &mut Array,
    #[output(data_type = Boolean, shape = [left.shape()[0]])] greater: &mut Array,
    #[output(data_type = Boolean, shape = [left.shape()[0]])] greater_or_equal: &mut Array,
) {
    equal.store(left.load() == right.load());
    not_equal.store(left.load() != right.load());
    less.store(left.load() < right.load());
    less_or_equal.store(left.load() <= 2);
    greater.store(left.load() > right.load());
    greater_or_equal.store(2 >= right.load());
}

/// Keeps the elements of `left` that are less than those of `right` and replaces the others with the literal `9`.
#[ryft_macros::kernel(crate = "kernels_alias", requires = left.shape()[0] == right.shape()[0])]
fn select_less(
    #[input(data_type = I32, rank = 1)] left: &Array,
    #[input(data_type = I32, rank = 1)] right: &Array,
    #[output(data_type = I32, shape = [left.shape()[0]])] output: &mut Array,
) {
    output.store(select(left.load() < right.load(), left.load(), 9));
}

/// Selects with a predicate that swaps the flags which the selected value input loads afterwards, next to a literal
/// that takes the type of that value input.
#[ryft_macros::kernel(crate = "kernels_alias")]
fn select_after_swap(
    #[inout(data_type = Boolean, rank = 1)] flags: &mut Array,
    #[output(data_type = I32, shape = [flags.shape()[0]])] output: &mut Array,
) {
    output.store(select(flags.swap(full::<bool>([flags.shape()[0]], false)), flags.load() as i32, 5));
}

/// Compares the grid coordinate `i` with constants, with the coordinate on either side, and records each comparison
/// of every program as `1` or `0` in its element of one output per comparison operator.
#[ryft_macros::kernel(crate = "kernels_alias", grid(i = 4))]
fn coordinate_comparisons(
    #[output(data_type = I32, shape = [4], block = [1], index = [i])] equal: &mut Array,
    #[output(data_type = I32, shape = [4], block = [1], index = [i])] not_equal: &mut Array,
    #[output(data_type = I32, shape = [4], block = [1], index = [i])] less: &mut Array,
    #[output(data_type = I32, shape = [4], block = [1], index = [i])] less_or_equal: &mut Array,
    #[output(data_type = I32, shape = [4], block = [1], index = [i])] greater: &mut Array,
    #[output(data_type = I32, shape = [4], block = [1], index = [i])] greater_or_equal: &mut Array,
) {
    equal.store(select(i == 1, ones::<i32>([1]), zeros::<i32>([1])));
    not_equal.store(select(1 != i, ones::<i32>([1]), zeros::<i32>([1])));
    less.store(select(i < 2, ones::<i32>([1]), zeros::<i32>([1])));
    less_or_equal.store(select(2 <= i, ones::<i32>([1]), zeros::<i32>([1])));
    greater.store(select(i > 2, ones::<i32>([1]), zeros::<i32>([1])));
    greater_or_equal.store(select(2 >= i, ones::<i32>([1]), zeros::<i32>([1])));
}

/// Casts a grid coordinate forwarded through a branch-local binding or directly by a staged condition.
#[ryft_macros::kernel(crate = "kernels_alias", grid(i = 3))]
fn forwarded_coordinate(#[output(data_type = I32, shape = [3], block = [1], index = [i])] output: &mut Array) {
    let coordinate = if i == 0 {
        let first = i;
        first
    } else {
        i
    };
    output.store((coordinate as i32).broadcast([1], []));
}

/// Kernels that apply one capability function of kernel body values to vectors, each named after that function.
mod capabilities {
    use core_alias::{Array, RoundingMethod, Typed};
    use indoc::indoc;
    use pretty_assertions::assert_eq;

    /// Defines one kernel per unary capability function.
    macro_rules! unary {
        ($($function:ident),* $(,)?) => {
            $(
                /// Applies one unary capability function.
                #[ryft_macros::kernel(crate = "kernels_alias")]
                pub(super) fn $function(
                    #[input(data_type = F32, rank = 1)] input: &Array,
                    #[output(data_type = F32, shape = [input.shape()[0]])] output: &mut Array,
                ) {
                    output.store(input.load().$function());
                }
            )*
        };
    }

    /// Defines one kernel per binary elementwise capability function.
    macro_rules! binary {
        ($($function:ident),* $(,)?) => {
            $(
                /// Applies one binary elementwise capability function.
                #[ryft_macros::kernel(crate = "kernels_alias")]
                pub(super) fn $function(
                    #[input(data_type = F32, rank = 1)] left: &Array,
                    #[input(data_type = F32, rank = 1)] right: &Array,
                    #[output(data_type = F32, shape = [left.shape()[0]])] output: &mut Array,
                ) {
                    output.store(left.load().$function(right.load()));
                }
            )*
        };
    }

    /// Defines one kernel per reduction capability function over a vector of the provided data type.
    macro_rules! reduction {
        ($data_type:ident: $($function:ident),* $(,)?) => {
            $(
                /// Reduces a vector through one reduction capability function.
                #[ryft_macros::kernel(crate = "kernels_alias")]
                pub(super) fn $function(
                    #[input(data_type = $data_type, rank = 1)] input: &Array,
                    #[output(data_type = $data_type, shape = [])] output: &mut Array,
                ) {
                    output.store(input.load().$function([0]));
                }
            )*
        };
    }

    unary!(abs, ceil, cos, erf, exp, exp_m1, floor, ln_1p, log, logistic, round, rsqrt, sign, sin, sqrt, tan, tanh);
    unary!(stop_gradient);

    /// Rounds the same input with both halfway tie policies.
    #[ryft_macros::kernel(crate = "kernels_alias")]
    pub(super) fn round_with_method(
        #[input(data_type = F32, rank = 1)] input: &Array,
        #[output(data_type = F32, shape = [input.shape()[0]])] even: &mut Array,
        #[output(data_type = F32, shape = [input.shape()[0]])] away: &mut Array,
    ) {
        let value = input.load();
        even.store(value.round_with_method(core_alias::RoundingMethod::ToNearestEven));
        away.store(value.round_with_method(RoundingMethod::AwayFromZero));
    }

    binary!(atan2, log_add_exp, maximum, minimum, pow);

    /// Clamps a vector between two elementwise bounds.
    #[ryft_macros::kernel(crate = "kernels_alias")]
    pub(super) fn clamp(
        #[input(data_type = F32, rank = 1)] input: &Array,
        #[input(data_type = F32, rank = 1)] lower: &Array,
        #[input(data_type = F32, rank = 1)] upper: &Array,
        #[output(data_type = F32, shape = [input.shape()[0]])] output: &mut Array,
    ) {
        output.store(input.load().clamp(lower.load(), upper.load()));
    }

    reduction!(F32: sum, product, mean, log_sum_exp, max, min);
    reduction!(Boolean: any, all);

    /// Ordinary method lookup prefers this caller's by-value receiver over a borrowed receiver.
    mod owned {
        use core_alias::ProgramError;
        use kernels_alias::KernelTracer;

        /// Competes with built-in capabilities during method lookup.
        #[expect(dead_code)]
        trait CallerMath: Sized {
            /// Has the same name as the capability that stages both forms of `if`.
            fn condition(self) {}

            /// Returns the input unchanged.
            fn exp(self) -> Result<Self, ProgramError> {
                Ok(self)
            }

            /// Returns the input unchanged.
            fn exp_m1(self) -> Result<Self, ProgramError> {
                Ok(self)
            }

            /// Returns only the first input.
            fn log_add_exp(self, other: &Self) -> Result<Self, ProgramError> {
                let _ = other;
                Ok(self)
            }
        }

        impl CallerMath for KernelTracer {}

        unary!(exp, exp_m1);
        binary!(log_add_exp);

        /// Stages a value-producing condition followed by a conditional assignment.
        #[ryft_macros::kernel(crate = "kernels_alias")]
        pub(super) fn branches(
            #[input(data_type = Boolean, rank = 0)] flag: &Array,
            #[output(data_type = I32, shape = [])] output: &mut Array,
        ) {
            let predicate = flag.load();
            let mut result = if predicate { 1 } else { 2 };
            if predicate {
                result += 2;
            }
            output.store(result);
        }
    }

    /// An explicit borrow still leaves two candidates when the caller's receiver is also borrowed.
    mod borrowed {
        use core_alias::ProgramError;
        use kernels_alias::KernelTracer;

        /// Competes with the built-in exponential during method lookup.
        #[expect(dead_code)]
        trait CallerExp: Clone {
            /// Returns the input unchanged.
            fn exp(&self) -> Result<Self, ProgramError> {
                Ok(self.clone())
            }
        }

        impl CallerExp for KernelTracer {}

        unary!(exp);
    }

    #[test]
    fn test_kernel_capabilities_caller_method_collisions() {
        assert_eq!(owned::branches(&Array::scalar(true).unwrap()), Ok(Array::scalar(3i32).unwrap()));
        assert_eq!(owned::branches(&Array::scalar(false).unwrap()), Ok(Array::scalar(2i32).unwrap()));

        let input = Array::vector(vec![0f32, 1.0]).unwrap();
        assert_eq!(owned::exp(&input), exp(&input));
        assert_eq!(borrowed::exp(&input), exp(&input));
        assert_eq!(owned::exp_m1(&input), exp_m1(&input));
        assert_eq!(owned::log_add_exp(&input, &input), log_add_exp(&input, &input));

        let r#type = input.r#type();
        let expected = indoc! {"
            lambda %0:ref<f32[2]>, %1:ref<f32[2]> .
            let %2:f32[2] = reference_read %0
                %3:f32[2] = exp %2
                () = reference_write %1 %3
            in ()"
        };
        assert_eq!(owned::exp::definition(&r#type).unwrap().body().to_string(), expected);
        assert_eq!(borrowed::exp::definition(&r#type).unwrap().body().to_string(), expected);
    }
}

const BF16_TILE: usize = 2;
const COORDINATE_BLOCK: usize = 2;
const COORDINATE_TILE: &[usize; 1] = &[COORDINATE_BLOCK];

/// Loads a masked input through a parenthesized local alias and accumulates it into a masked `inout` parameter
/// through both a parenthesized receiver and a local alias.
#[ryft_macros::kernel(
    crate = "kernels_alias",
    grid(i = values.shape()[0].div_ceil(2)),
    requires = input.shape()[0] == values.shape()[0],
)]
fn aliased_masked_accumulate(
    #[input(data_type = F32, rank = 1, block = [2], index = [i], boundary = masked)] input: &Array,
    #[inout(data_type = F32, rank = 1, block = [2], index = [i], boundary = masked)] values: &mut Array,
) {
    let input_alias = (input);
    let loaded = (input_alias).load_or(0.0);
    (values).accumulate(loaded);
    let values_alias = values;
    values_alias.accumulate(loaded);
}

/// Multiplies two `bf16` matrices in `f32` precision, adds `0.5`, and stores the rounded `bf16` tiles.
#[ryft_macros::kernel(crate = "kernels_alias", requires = left.shape()[1] == right.shape()[0])]
fn bf16_tiled_matmul_bias(
    #[input(data_type = BF16, rank = 2)] left: &Array,
    #[input(data_type = BF16, rank = 2)] right: &Array,
    #[output(
        data_type = BF16,
        shape = [left.shape()[0], right.shape()[1]],
        tile = [BF16_TILE, BF16_TILE],
        boundary = masked,
    )]
    output: &mut Array,
) {
    let [row, column] = output.tile_index();
    let left_tiles = left.tiles([BF16_TILE, BF16_TILE]).pad(0.0);
    let right_tiles = right.tiles([BF16_TILE, BF16_TILE]).pad(0.0);
    let mut accumulator = zeros::<f32>([BF16_TILE, BF16_TILE]);
    for depth in 0..left.shape()[1].div_ceil(BF16_TILE) {
        let left_tile = left_tiles.load([row, depth]);
        let right_tile = right_tiles.load([depth, column]);
        accumulator += left_tile.dot::<f32>(right_tile);
    }
    let bias = full::<bf16>([BF16_TILE, BF16_TILE], 0.5) as f32;
    output.store((accumulator + bias) as bf16);
}

/// Multiplies two `f16` matrices with masked edge blocks using `load_or(0.0)` and `dot::<f32>`.
#[ryft_macros::kernel(
    crate = "kernels_alias",
    grid(
        i = left.shape()[0].div_ceil(2),
        j = right.shape()[1].div_ceil(2),
        k = sequential(left.shape()[1].div_ceil(2)),
    ),
    requires = left.shape()[1] == right.shape()[0],
)]
fn f16_masked_matmul(
    #[input(data_type = F16, rank = 2, block = [2, 2], index = [i, k], boundary = masked)] left: &Array,
    #[input(data_type = F16, rank = 2, block = [2, 2], index = [k, j], boundary = masked)] right: &Array,
    #[output(
        data_type = F32,
        shape = [left.shape()[0], right.shape()[1]],
        block = [2, 2],
        index = [i, j],
        boundary = masked,
    )]
    output: &mut Array,
) {
    if k == 0 {
        output.store(zeros::<f32>([2, 2]));
    }
    output.accumulate(left.load_or(0.0).dot::<f32>(right.load_or(0.0)));
}

/// Loads the current tile and the next tile along axis `0`, shifts the current tile by `row as i32`, and concatenates
/// both into an output of shape `[input.shape()[0] * COORDINATE_BLOCK]`.
#[ryft_macros::kernel(crate = "kernels_alias")]
fn shifted_coordinate_tiles(
    #[input(data_type = I32, rank = 1)] input: &Array,
    #[output(
        data_type = I32,
        shape = [input.shape()[0] * COORDINATE_BLOCK],
        tile = [COORDINATE_BLOCK * 2],
        boundary = masked,
    )]
    output: &mut Array,
) {
    let [row] = output.tile_index();
    let tiles = input.tiles(COORDINATE_TILE).pad(0);
    let current = tiles.load([row]);
    let next = tiles.load([row + 1]);
    let offset = (row as i32).broadcast([COORDINATE_BLOCK], []);
    output.store(concatenate([current + offset, next], 0));
}

/// Copies every element of a vector except its last one, whose output extent overflows for an empty vector.
#[ryft_macros::kernel(crate = "kernels_alias")]
fn drop_last(
    #[input(data_type = F32, rank = 1)] input: &Array,
    #[output(data_type = F32, shape = [input.shape()[0] - 1])] output: &mut Array,
) {
    output.store(input.slice([0..input.shape()[0] - 1]).load());
}

/// Copies the first column of a matrix, truncated to its number of rows divided by its number of columns, which
/// divides by zero for a matrix without columns.
#[ryft_macros::kernel(crate = "kernels_alias")]
fn rows_per_column(
    #[input(data_type = F32, rank = 2)] input: &Array,
    #[output(data_type = F32, shape = [input.shape()[0] / input.shape()[1]])] output: &mut Array,
) {
    let column = input.slice([0..input.shape()[0] / input.shape()[1], 0..1]);
    output.store(column.load().reshape([input.shape()[0] / input.shape()[1]]));
}

/// Uses small input extents to exercise shape arithmetic at the limit of `usize` without allocating large arrays.
#[ryft_macros::kernel(
    crate = "kernels_alias",
    requires = (usize::MAX * input.shape()[0] + input.shape()[1]).div_ceil(input.shape()[2]) == usize::MAX / 2 + 1,
)]
fn checked_shape_limits(
    #[input(data_type = F32, rank = 3)] input: &Array,
    #[output(data_type = F32, shape = [])] output: &mut Array,
) {
    output.store(input.load().sum([0, 1, 2]));
}

/// Sums the elements left over after splitting a matrix into square blocks along its first axis.
#[ryft_macros::kernel(crate = "kernels_alias")]
fn sum_remaining_rows(
    #[input(data_type = F32, rank = 2)] input: &Array,
    #[output(data_type = F32, shape = [])] output: &mut Array,
) {
    let tail = input.slice([input.shape()[0] - input.shape()[0] % input.shape()[1]..input.shape()[0], ..]);
    output.store(tail.load().sum([0, 1]));
}

/// Computes an attention block `softmax(queries · keysᵀ) · values` with optional causal masking through a
/// value-producing `if` expression, reshapes the output block, and atomically accumulates masked row sums.
#[ryft_macros::kernel(
    crate = "kernels_alias",
    grid(i = queries.shape()[0].div_ceil(2)),
    requires = queries.shape()[1] == keys.shape()[1] && keys.shape()[0] == values.shape()[0],
)]
fn attention_softmax_block(
    #[input(data_type = Boolean, rank = 0)] causal: &Array,
    #[input(data_type = F32, rank = 2, block = [2, 2], index = [i, 0])] queries: &Array,
    #[input(data_type = F32, rank = 2)] keys: &Array,
    #[input(data_type = F32, rank = 2)] values: &Array,
    #[inout(data_type = F32, rank = 1)] row_totals: &mut Array,
    #[output(data_type = F32, shape = [queries.shape()[0], values.shape()[1]], block = [2, 2], index = [i, 0])]
    output: &mut Array,
) {
    let q = queries.load();
    let k_t = keys.load().transpose([1, 0]);
    let raw_scores = q.dot(k_t);
    let scores = if causal.load() {
        let row_index = iota_nd::<i32>([2, 2], 0);
        let column_index = iota_nd::<i32>([2, 2], 1);
        select(column_index <= row_index, raw_scores, -1.0e9f32)
    } else {
        raw_scores
    };
    let max_scores = scores.reduce_max_keep_dims([1]);
    let weights = (scores - max_scores).exp();
    let normalizer = weights.sum_keep_dims([1]);
    let probabilities = weights / normalizer;
    let context = probabilities.dot(values.load()).reshape([4]).reshape([2, 2]);
    output.store(context);
    let row_sum = context.sum([1]);
    let active = iota::<i32>(2) == 0;
    row_totals.atomic_accumulate_where(row_sum, active);
}

/// Applies `reverse`, `clamp`, `saturating_sub`, `swap`, and bitwise/remainder compound assignments.
#[ryft_macros::kernel(crate = "kernels_alias")]
fn manipulations_and_compound_assignments(
    #[input(data_type = U32, rank = 1)] input: &Array,
    #[inout(data_type = U32, rank = 1)] state: &mut Array,
    #[output(data_type = U32, shape = [input.shape()[0].max(1).min(input.shape()[0])])] previous: &mut Array,
) {
    let mut values = input.load().reverse([0]).saturating_sub(full::<u32>([input.shape()[0]], 2)).clamp(1u32, 10u32);
    values %= 7u32;
    values |= 1u32;
    values &= 7u32;
    values ^= 2u32;
    previous.store(state.swap(values));
}

/// Returns the inputs of a `rows` by `depth` by `columns` matrix multiplication and its expected result.
fn matmul_case(rows: usize, depth: usize, columns: usize) -> (Array, Array, Array) {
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
        Array::from_elements(ArrayType::new_static(DataType::F32, [rows, depth]), &left).unwrap(),
        Array::from_elements(ArrayType::new_static(DataType::F32, [depth, columns]), &right).unwrap(),
        Array::from_elements(ArrayType::new_static(DataType::F32, [rows, columns]), &product).unwrap(),
    )
}

/// Builds the definition of a matrix product of `f32[m, k]` and `f32[k, n]` inputs with blocks of 2 by 2 elements over
/// the grid `(i, j, k)`, where only `k` is sequential. It uses [`KernelCallOperation::from_windows`] and the authoring
/// functions to reproduce the definition that [`carried_matmul()`] and [`masked_carried_matmul()`] generate. Only the
/// output reference is needed in the branch that initializes the accumulator.
fn carried_matmul_definition(shape: [usize; 3], boundary: BoundaryPolicy) -> KernelDefinition {
    type BranchTracer = Tracer<NestedTracingContext<TracingContext<ArrayIrValue<Array>, KernelOperation>>>;
    let [m, k, n] = shape;
    let window = |axes: [usize; 2]| ParameterWindow::BlockIndices {
        block_shape: vec![2, 2],
        boundary,
        indices: axes.map(MappingExpression::GridCoordinate).to_vec(),
    };
    let grid = Grid::new(vec![
        GridAxis::new(m.div_ceil(2), GridExecution::Parallel).with_name("i").unwrap(),
        GridAxis::new(n.div_ceil(2), GridExecution::Parallel).with_name("j").unwrap(),
        GridAxis::new(k.div_ceil(2), GridExecution::Sequential).with_name("k").unwrap(),
    ])
    .unwrap();
    let operation = KernelCallOperation::from_windows(
        grid,
        vec![
            (ArrayType::new_static(DataType::F32, [m, k]), KernelParameterAccess::ReadOnly, window([0, 2])),
            (ArrayType::new_static(DataType::F32, [k, n]), KernelParameterAccess::ReadOnly, window([2, 1])),
            (ArrayType::new_static(DataType::F32, [m, n]), KernelParameterAccess::WriteOnly, window([0, 1])),
        ],
        vec![],
    )
    .unwrap();
    KernelDefinition::trace(operation, |(references, coordinates)| {
        let context = references[0].context();
        let first = context.compare_dimension(&coordinates[2], ComparisonDirection::Equal, 0)?;
        first.condition(
            |values: Vec<BranchTracer>| values[0].write(&values[0].context().zeros::<f32>([2, 2])?),
            |_: Vec<BranchTracer>| Ok(()),
            vec![references[2].clone()],
        )?;
        let tiles = references[..2]
            .iter()
            .map(|reference| match boundary {
                BoundaryPolicy::InBounds => reference.read(),
                BoundaryPolicy::Masked => context.masked_load_or(reference, 0f32),
            })
            .collect::<Result<Vec<_>, _>>()?;
        let product = tiles[0].dot(&tiles[1], &DotDimensionNumbers::matmul())?;
        context.accumulate(&references[2], &product, boundary)
    })
    .unwrap()
}

/// Returns the error a callable reports when tracing a literal that exceeds the range of `u8`.
fn out_of_range_literal_error() -> ProgramError {
    let error = TypeError::invalid("kernel literal `256` is out of range for the element data type `u8`");
    ProgramError::custom(KernelError::Program(ProgramError::Type(error)))
}

#[test]
fn test_kernel_callable() {
    let left = Array::vector(vec![1.0f32, 2.0]).unwrap();
    let right = Array::vector(vec![3.0f32, 5.0]).unwrap();
    assert_eq!(add(&left, &right), Ok(Array::vector(vec![4.0f32, 7.0]).unwrap()));
    assert_eq!(zero::<Array>(), Ok(Array::vector(vec![0.0f32, 0.0]).unwrap()));
    assert_eq!(sum(&Array::vector(vec![1.0f32, -2.0, 4.0]).unwrap()), Ok(Array::scalar(3.0f32).unwrap()));
    assert_eq!(sum(&Array::vector(Vec::<f32>::new()).unwrap()), Ok(Array::scalar(0.0f32).unwrap()));
}

#[test]
fn test_kernel_callable_stages() {
    // Projected staged values bind the kernel call into their context instead of interpreting it.
    let r#type = ArrayType::new_static(DataType::F32, [2]);
    let (_, program) = TracingContext::<ArrayIrValue<Array>, KernelOperation>::trace(
        |inputs: Vec<_>| {
            let left = ProjectedValue::new(inputs[0].clone(), r#type.clone());
            let right = ProjectedValue::new(inputs[1].clone(), r#type.clone());
            Ok(vec![add(&left, &right)?.into_value()])
        },
        vec![ArrayIrType::Array(r#type.clone()); 2],
    )
    .unwrap();
    assert_eq!(
        program.to_string(),
        indoc! {"
            lambda %0:f32[2], %1:f32[2] .
            let %2:f32[2] = kernel_call [
                grid=[],
                parameter_0=read-only f32[2] [2] InBounds,
                mapping_0={
                    lambda  .
                    let %0:dimension<0> = const 0
                    in (%0)
                },
                parameter_1=read-only f32[2] [2] InBounds,
                mapping_1={
                    lambda  .
                    let %0:dimension<0> = const 0
                    in (%0)
                },
                parameter_2=write-only f32[2] [2] InBounds,
                mapping_2={
                    lambda  .
                    let %0:dimension<0> = const 0
                    in (%0)
                },
            ] %0 %1 [
                body={
                    lambda %0:ref<f32[2]>, %1:ref<f32[2]>, %2:ref<f32[2]> .
                    let %3:f32[2] = reference_read %0
                        %4:f32[2] = reference_read %1
                        %5:f32[2] = add %3 %4
                        () = reference_write %2 %5
                    in ()
                },
            ]
            in (%2)"
        },
    );
    assert_eq!(
        program.interpret(vec![
            ArrayIrValue::Array(Array::vector(vec![1.0f32, 2.0]).unwrap()),
            ArrayIrValue::Array(Array::vector(vec![3.0f32, 5.0]).unwrap()),
        ]),
        Ok(vec![ArrayIrValue::Array(Array::vector(vec![4.0f32, 7.0]).unwrap())]),
    );
}

#[test]
fn test_kernel_facade_namespace() {
    // Facade callers rely on the default `::ryft::kernels` namespace at both of the facade's attribute paths.
    #[ryft::macros::kernel(requires = left.shape()[0] == right.shape()[0])]
    fn facade_add(
        #[input(data_type = F32, rank = 1)] left: &Array,
        #[input(data_type = F32, rank = 1)] right: &Array,
        #[output(data_type = F32, shape = [left.shape()[0]])] output: &mut Array,
    ) {
        let first = left.load();
        let second = right.load();
        output.store(first + second);
    }

    #[ryft::kernel(requires = left.shape()[0] == right.shape()[0])]
    fn top_level_add(
        #[input(data_type = F32, rank = 1)] left: &Array,
        #[input(data_type = F32, rank = 1)] right: &Array,
        #[output(data_type = F32, shape = [left.shape()[0]])] output: &mut Array,
    ) {
        let first = left.load();
        let second = right.load();
        output.store(first + second);
    }

    let left = Array::vector(vec![1.0f32, 2.0]).unwrap();
    let right = Array::vector(vec![3.0f32, 5.0]).unwrap();
    let expected = Ok(Array::vector(vec![4.0f32, 7.0]).unwrap());
    assert_eq!(facade_add(&left, &right), expected);
    assert_eq!(top_level_add(&left, &right), expected);
    let r#type = ArrayType::new_static(DataType::F32, [2]);
    let key = add::definition(&r#type, &r#type).unwrap().semantic_key().unwrap();
    assert_eq!(facade_add::definition(&r#type, &r#type).unwrap().semantic_key().unwrap(), key);
    assert_eq!(top_level_add::definition(&r#type, &r#type).unwrap().semantic_key().unwrap(), key);

    // The default namespace is an absolute path, which a local module named `ryft` does not shadow.
    let input = Array::vector(vec![1i32, 2]).unwrap();
    assert_eq!(shadowed::copy(&input), Ok(input));
}

#[test]
fn test_kernel_relative_paths() {
    assert_eq!(relative::zero::<Array>(), Ok(Array::vector(vec![0.0f32; 3]).unwrap()));
    assert_eq!(relative::nested::ones::<Array>(), Ok(Array::vector(vec![1.0f32; 5]).unwrap()));
}

#[test]
fn test_kernel_definition() {
    // Generated definitions stage the same programs as explicitly traced definitions.
    let r#type = ArrayType::new_static(DataType::F32, [2, 2]);
    let generated = matmul::definition(&r#type, &r#type).unwrap();
    let explicit: KernelDefinition = KernelDefinition::trace(generated.operation().clone(), |(references, _)| {
        let product = references[0].read()?.dot(&references[1].read()?, &DotDimensionNumbers::matmul())?;
        references[2].write(&product)
    })
    .unwrap();
    assert_eq!(generated.semantic_key().unwrap(), explicit.semantic_key().unwrap());

    // A reduction capability stages one canonical reduction.
    let definition = sum::definition(&ArrayType::new_static(DataType::F32, [3])).unwrap();
    assert_eq!(
        definition.body().to_string(),
        indoc! {"
            lambda %0:ref<f32[3]>, %1:ref<f32[]> .
            let %2:f32[3] = reference_read %0
                %3:f32[] = reduce [kind=sum, axes=[0]] %2
                () = reference_write %1 %3
            in ()"
        },
    );
}

#[test]
fn test_kernel_definition_identity_operations() {
    /// Keeps each explicitly requested operation in the traced body, even when it preserves its input.
    #[ryft_macros::kernel(crate = "kernels_alias")]
    fn identity(
        #[input(data_type = F32, rank = 1)] input: &Array,
        #[output(data_type = F32, shape = [2])] output: &mut Array,
    ) {
        let value = input.load().reshape([2]).transpose([0]).reverse([]).broadcast([2], [0]);
        output.store(concatenate([value.sum_keep_dims([])], 0));
    }

    let definition = identity::definition(&ArrayType::new_static(DataType::F32, [2])).unwrap();
    let operations = definition
        .body()
        .instructions()
        .iter()
        .map(|instruction| instruction.operation().name())
        .collect::<Vec<_>>();
    assert_eq!(
        operations,
        [
            REFERENCE_READ_OPERATION_NAME,
            RESHAPE_OPERATION_NAME,
            TRANSPOSE_OPERATION_NAME,
            REVERSE_OPERATION_NAME,
            BROADCAST_OPERATION_NAME,
            REDUCE_OPERATION_NAME,
            RESHAPE_OPERATION_NAME,
            CONCATENATE_OPERATION_NAME,
            REFERENCE_WRITE_OPERATION_NAME,
        ]
    );
}

#[test]
fn test_kernel_definition_validation() {
    /// Concatenates a single vector along an axis outside its rank.
    #[ryft_macros::kernel(crate = "kernels_alias")]
    fn invalid_axis(
        #[input(data_type = F32, rank = 1)] input: &Array,
        #[output(data_type = F32, shape = [2])] output: &mut Array,
    ) {
        output.store(concatenate([input.load()], 1));
    }

    // Concatenation validates its axis even when the result is identical to its single input.
    assert_eq!(
        invalid_axis::definition(&ArrayType::new_static(DataType::F32, [2])).map(|_| ()),
        Err(KernelError::Program(ProgramError::Type(TypeError::invalid(format!(
            "`{CONCATENATE_OPERATION_NAME}` axis 1 is out of bounds for inputs of rank 1",
        ))))),
    );

    // Input types are checked against the annotations before the `requires` constraint is evaluated.
    assert_eq!(
        matmul::definition(&ArrayType::scalar(DataType::F32), &ArrayType::new_static(DataType::F32, [2, 2]))
            .map(|_| ()),
        Err(KernelError::Type(TypeError::invalid("kernel input `left` requires data type `F32` and rank `2`"))),
    );
    assert_eq!(
        matmul::definition(
            &ArrayType::new_static(DataType::F32, [2, 3]),
            &ArrayType::new_static(DataType::F32, [4, 2]),
        )
        .map(|_| ()),
        Err(KernelError::Type(TypeError::invalid("kernel shape requirement is not satisfied"))),
    );
}

#[test]
fn test_kernel_definition_partially_dynamic_shape() {
    let keys = ArrayType::new(
        DataType::F32,
        Shape::new(vec![DimensionVariable::new("rows", DimensionBounds::unbounded()).into(), Dimension::Static(2)]),
    );
    let definition = |width| {
        attention_softmax_block::definition(
            &ArrayType::scalar(DataType::Boolean),
            &ArrayType::new_static(DataType::F32, [2, width]),
            &keys,
            &ArrayType::new_static(DataType::F32, [2, 2]),
            &ArrayType::new_static(DataType::F32, [2]),
        )
        .map(|_| ())
    };

    // A width mismatch short-circuits the requirement before it reads the dynamic row count.
    assert_eq!(definition(3), Err(KernelError::Type(TypeError::invalid("kernel shape requirement is not satisfied"))));
    assert_eq!(
        definition(2),
        Err(KernelError::Type(TypeError::invalid("kernel shape metadata requires a static axis extent"))),
    );
}

#[test]
fn test_kernel_matmul() {
    for (rows, depth, columns) in [(0, 0, 0), (0, 2, 3), (2, 0, 3), (2, 3, 0), (1, 1, 1), (2, 3, 4), (3, 2, 5)] {
        let (left, right, product) = matmul_case(rows, depth, columns);
        assert_eq!(matmul(&left, &right), Ok(product));
    }
}

#[test]
fn test_kernel_dot_with_accumulation_type() {
    // Both products exceed the input type's range, so widening only the result would lose information.
    let left = Array::matrix(1, 2, vec![100i8, 100]).unwrap();
    let right = Array::matrix(2, 1, vec![2i8, 3]).unwrap();
    assert_eq!(relative::product(&left, &right), Ok(Array::matrix(1, 1, vec![500i32]).unwrap()));
}

#[test]
fn test_kernel_higher_rank_dot() {
    let left =
        Array::from_elements(ArrayType::new_static(DataType::F32, [1, 2, 3]), &[1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0])
            .unwrap();
    let right = Array::matrix(2, 1, vec![5.0f32, 6.0]).unwrap();
    let expected =
        Array::from_elements(ArrayType::new_static(DataType::F32, [1, 3, 1]), &[29.0f32, 40.0, 51.0]).unwrap();
    assert_eq!(higher_rank_dot(&left, &right), Ok(expected));
}

#[test]
fn test_kernel_higher_rank_dot_invalid_contraction() {
    // Without a `requires` clause, the generated definition propagates the contraction error from the dot operation.
    let error = TypeError::invalid(format!(
        "`{DOT_OPERATION_NAME}` contracting dimension sizes do not match (left-hand side axis 1, right-hand side \
         axis 0)",
    ));
    assert_eq!(
        higher_rank_dot::definition(
            &ArrayType::new_static(DataType::F32, [1, 2, 3]),
            &ArrayType::new_static(DataType::F32, [3, 1]),
        )
        .map(|_| ()),
        Err(KernelError::Program(ProgramError::Type(error))),
    );
}

#[test]
fn test_kernel_tiled_matmul() {
    // The shapes cover empty outputs, partial edge tiles, and reductions over several tiles.
    for (rows, depth, columns) in [
        (0, 0, 0),
        (0, 2, 3),
        (2, 0, 3),
        (2, 3, 0),
        (1, 1, 1),
        (2, 3, 4),
        (3, 2, 5),
        (1, 32, 2),
        (1, 33, 2),
        (33, 35, 34),
    ] {
        let (left, right, product) = matmul_case(rows, depth, columns);
        assert_eq!(tiled_matmul(&left, &right), Ok(product));
    }

    let generated = tiled_matmul::definition(
        &ArrayType::new_static(DataType::F32, [3, 5]),
        &ArrayType::new_static(DataType::F32, [5, 4]),
    )
    .unwrap();
    let explicit: KernelDefinition =
        KernelDefinition::trace(generated.operation().clone(), |(references, coordinates)| {
            let context = references[0].context();
            let accumulator = context.zeros::<f32>([32, 32])?;
            let state = vec![
                references[0].clone(),
                references[1].clone(),
                coordinates[0].clone(),
                coordinates[1].clone(),
                accumulator,
            ];
            let values = context.for_loop(0..1, None, state, |depth, mut values| {
                let context = depth.context();
                let left =
                    context.tile_load(&values[0], vec![32, 32], &[values[2].clone(), depth.clone()], Some(0.0f32))?;
                let right =
                    context.tile_load(&values[1], vec![32, 32], &[depth.clone(), values[3].clone()], Some(0.0f32))?;
                let product = left.dot(&right, &DotDimensionNumbers::matmul())?;
                let operation = ArrayIrOperation::from(ArrayOperation::Add(AddOperation::new()));
                values[4] = context.bind(operation, vec![], &[values[4].clone(), product])?.remove(0);
                Ok(values)
            })?;
            references[2].write(&values[4])
        })
        .unwrap();
    assert_eq!(generated.semantic_key().unwrap(), explicit.semantic_key().unwrap());
}

#[test]
fn test_kernel_tiled_output_position() {
    // The tiled output keeps its declared position among the body references. The subtraction and the partial edge
    // tile make a swapped binding of the inputs or of the output visible.
    let left = Array::vector(vec![10.0f32, 20.0, 30.0]).unwrap();
    let right = Array::vector(vec![1.0f32, 2.0, 3.0]).unwrap();
    let difference = Array::vector(vec![9.0f32, 18.0, 27.0]).unwrap();
    assert_eq!(tiled_difference_output_first(&left, &right), Ok(difference.clone()));
    assert_eq!(tiled_difference_output_middle(&left, &right), Ok(difference.clone()));
    assert_eq!(tiled_difference_output_last(&left, &right), Ok(difference.clone()));

    let r#type = ArrayType::new_static(DataType::F32, [3]);
    let read = KernelParameterAccess::ReadOnly;
    let write = KernelParameterAccess::WriteOnly;
    for (definition, accesses) in [
        (tiled_difference_output_first::definition(&r#type, &r#type).unwrap(), [write, read, read]),
        (tiled_difference_output_middle::definition(&r#type, &r#type).unwrap(), [read, write, read]),
        (tiled_difference_output_last::definition(&r#type, &r#type).unwrap(), [read, read, write]),
    ] {
        let parameters = definition.operation().parameters();
        assert_eq!(parameters.iter().map(|parameter| parameter.access()).collect::<Vec<_>>(), accesses);
        assert_eq!(definition.interpret(vec![left.clone(), right.clone()], 16), Ok(vec![difference.clone()]));
    }
}

#[test]
fn test_kernel_loops() {
    let input = Array::vector(vec![1.0f32, 2.0]).unwrap();
    assert_eq!(accumulate(&input), Ok(Array::vector(vec![2.0f32, 4.0]).unwrap()));
    let empty = Array::vector(Vec::<f32>::new()).unwrap();
    assert_eq!(accumulate(&empty), Ok(empty));

    // Loops stage one `while` operation regardless of their trip count, carrying only the input and accumulator.
    let definition = accumulate::definition(&ArrayType::new_static(DataType::F32, [1000])).unwrap();
    assert_eq!(
        definition.body().to_string(),
        indoc! {"
            lambda %0:ref<f32[1000]>, %1:ref<f32[1000]> .
            let %2:f32[1000] = zero [type=f32[1000]]
                %3:i64[] = const 0
                %4:i64[], %5:ref<f32[1000]>, %6:f32[1000] = while [iteration_bound=1000] %3 %0 %2 [
                    condition={
                        lambda %0:i64[], %1:ref<f32[1000]>, %2:f32[1000] .
                        let %3:i64[] = const 1000
                            %4:bool[] = compare [direction=LessThan] %0 %3
                        in (%4)
                    },
                    body={
                        lambda %0:i64[], %1:ref<f32[1000]>, %2:f32[1000] .
                        let %3:f32[1000] = reference_read %1
                            %4:f32[1000] = add %2 %3
                            %5:i64[] = const 1
                            %6:i64[] = add %0 %5
                        in (%6, %1, %4)
                    },
                ]
                () = reference_write %1 %6
            in ()"
        },
    );
    let generated = accumulate::definition(&ArrayType::new_static(DataType::F32, [2])).unwrap();
    let explicit: KernelDefinition = KernelDefinition::trace(generated.operation().clone(), |(references, _)| {
        let context = references[0].context();
        let accumulator = context.zeros::<f32>([2])?;
        let state = vec![references[0].clone(), accumulator];
        let values = context.for_loop(0..2, None, state, |_, mut values| {
            let input = values[0].read()?;
            let operation = ArrayIrOperation::from(ArrayOperation::Add(AddOperation::new()));
            values[1] = values[0].context().bind(operation, vec![], &[values[1].clone(), input])?.remove(0);
            Ok(values)
        })?;
        references[1].write(&values[1])
    })
    .unwrap();
    assert_eq!(generated.semantic_key().unwrap(), explicit.semantic_key().unwrap());
}

#[test]
fn test_kernel_conditions() {
    let input = Array::vector(vec![1.0f32, 2.0]).unwrap();
    assert_eq!(
        conditional_accumulate(&Array::scalar(true).unwrap(), &input),
        Ok(Array::vector(vec![3.0f32, 6.0]).unwrap()),
    );
    assert_eq!(
        conditional_accumulate(&Array::scalar(false).unwrap(), &input),
        Ok(Array::vector(vec![-3.0f32, -6.0]).unwrap()),
    );
}

#[test]
fn test_kernel_compound_assignment_grouping() {
    // The right-hand side input is evaluated as a whole, so each element `x` becomes `x * (x + x)` and not `x * x + x`.
    let input = Array::vector(vec![1.0f32, 2.0]).unwrap();
    assert_eq!(compound_assignment(&input), Ok(Array::vector(vec![2.0f32, 8.0]).unwrap()));
}

#[test]
fn test_kernel_source_provenance() {
    let definition = located::definition(&ArrayType::new_static(DataType::F32, [2])).unwrap();
    let write = definition.body().instructions().last().unwrap();
    let (scope, origin) = write.provenance().as_scope().unwrap();
    assert_eq!(scope.name(), format!("{}:{}:5", file!(), LOCATED_SOURCE_LINE));
    assert!(origin.is_unknown());
    let input = Array::vector(vec![1.0f32, 2.0]).unwrap();
    assert_eq!(located(&input), Ok(input));
}

#[test]
fn test_kernel_declarative_macro_fragments() {
    // Literals and expressions that declarative macros forward into kernels arrive wrapped in invisible groups.
    macro_rules! tiled_scale {
        ($width:literal, $scale:expr) => {
            /// Scales a vector tile by tile, with a partially populated final tile.
            #[ryft_macros::kernel(crate = "kernels_alias")]
            fn scale(
                #[input(data_type = F32, rank = 1)] input: &Array,
                #[output(data_type = F32, shape = [input.shape()[0]], tile = [$width], boundary = masked)]
                output: &mut Array,
            ) {
                let [block] = output.tile_index();
                let tiles = input.tiles([$width]).pad(0.0);
                output.store(tiles.load([block]) * $scale);
            }
        };
    }
    tiled_scale!(32, (2.0f32));
    let input = Array::vector((0..33).map(|index| index as f32 - 16.0).collect::<Vec<_>>()).unwrap();
    let expected = Array::vector((0..33).map(|index| 2.0 * (index as f32 - 16.0)).collect::<Vec<_>>()).unwrap();
    assert_eq!(scale(&input), Ok(expected));
}

#[test]
fn test_kernel_declarative_macro_types_and_statements() {
    macro_rules! transform {
        // Both the type and the conditional statement arrive wrapped in invisible groups.
        ($array:ty, $element:ty, $value:ident, $update:expr) => {
            /// Casts the input and updates the result inside a loop.
            #[ryft_macros::kernel(crate = "kernels_alias")]
            fn transform(
                #[input(data_type = F32, rank = 1)] input: &$array,
                #[output(data_type = I32, shape = [(input.shape())[(0)]])] output: &mut $array,
            ) {
                let mut $value = input.load() as $element;
                (for _index in 0..2 {
                    $update;
                });
                output.store($value);
            }
        };
    }
    transform!(
        Array,
        i32,
        value,
        if true {
            (value += 1);
        }
    );
    let input = Array::vector(vec![1.0f32, 3.0]).unwrap();
    assert_eq!(transform(&input), Ok(Array::vector(vec![3i32, 5]).unwrap()));
}

#[test]
#[deny(unused_variables, unused_assignments)]
fn test_kernel_generated_bindings() {
    /// Uses the input only for its shape and reads a mutable local in both branches without updating it.
    #[ryft_macros::kernel(crate = "kernels_alias")]
    fn fill(
        #[input(data_type = I32, rank = 1)] input: &Array,
        #[output(data_type = I32, shape = [input.shape()[0]])] output: &mut Array,
    ) {
        let mut value = zeros::<::core::primitive::i32>([input.shape()[0]]);
        value += 1;
        if true {
            output.store(value);
        } else {
            output.store(value);
        }
    }
    let input = Array::vector(vec![4i32, 5]).unwrap();
    assert_eq!(fill(&input), Ok(Array::vector(vec![1i32, 1]).unwrap()));
}

#[test]
fn test_kernel_carried_matmul() {
    let r#type = ArrayType::new_static(DataType::F32, [4, 4]);
    let generated = carried_matmul::definition(&r#type, &r#type).unwrap();
    let explicit = carried_matmul_definition([4, 4, 4], BoundaryPolicy::InBounds);
    assert_eq!(generated.semantic_key().unwrap(), explicit.semantic_key().unwrap());
}

#[test]
fn test_kernel_carried_matmul_masked_edges() {
    for (rows, depth, columns) in [(3, 4, 3), (1, 1, 1), (2, 3, 4), (3, 5, 2)] {
        let (left, right, product) = matmul_case(rows, depth, columns);
        assert_eq!(masked_carried_matmul(&left, &right), Ok(product));
    }

    let generated = masked_carried_matmul::definition(
        &ArrayType::new_static(DataType::F32, [3, 4]),
        &ArrayType::new_static(DataType::F32, [4, 3]),
    )
    .unwrap();
    let explicit = carried_matmul_definition([3, 4, 3], BoundaryPolicy::Masked);
    assert_eq!(generated.semantic_key().unwrap(), explicit.semantic_key().unwrap());
}

#[test]
fn test_kernel_carried_output_mirrored_comparison() {
    /// Initializes the output only on the first sequential step, with the coordinate on the right.
    #[ryft_macros::kernel(crate = "kernels_alias", grid(k = sequential(2)))]
    fn count(#[output(data_type = I32, shape = [])] output: &mut Array) {
        if 0 == k {
            output.store(zeros::<i32>([]));
        }
        output.accumulate(ones::<i32>([]));
    }

    count::definition().unwrap().verify().unwrap();
    assert_eq!(count::<Array>(), Ok(Array::scalar(2i32).unwrap()));
}

#[test]
fn test_kernel_two_outputs() {
    // Several results are returned as a tuple in declaration order.
    assert_eq!(
        split(&Array::vector(vec![1.5f32, 2.0, 3.5, 4.0]).unwrap()),
        Ok((Array::vector(vec![1i32, 2, 3, 4]).unwrap(), Array::vector(vec![0f32, 0.0, 3.5, 4.0]).unwrap())),
    );

    let generated = split::definition(&ArrayType::new_static(DataType::F32, [4])).unwrap();
    let window = || ParameterWindow::BlockIndices {
        block_shape: vec![2],
        boundary: BoundaryPolicy::InBounds,
        indices: vec![MappingExpression::GridCoordinate(0)],
    };
    let operation = KernelCallOperation::from_windows(
        Grid::new(vec![GridAxis::new(2usize, GridExecution::Parallel).with_name("i").unwrap()]).unwrap(),
        vec![
            (ArrayType::new_static(DataType::F32, [4]), KernelParameterAccess::ReadOnly, window()),
            (ArrayType::new_static(DataType::I32, [4]), KernelParameterAccess::WriteOnly, window()),
            (ArrayType::new_static(DataType::F32, [4]), KernelParameterAccess::WriteOnly, window()),
        ],
        vec![],
    )
    .unwrap();
    let explicit: KernelDefinition = KernelDefinition::trace(operation, |(references, _)| {
        let context = references[0].context();
        let input = references[0].read()?;
        references[1].write(&input.convert_element_type(DataType::I32)?)?;
        let threshold = context.full::<f32>([2], 2.5f32)?;
        let zero = context.zeros::<f32>([2])?;
        let mask = input.compare(&threshold, ComparisonDirection::GreaterThan)?;
        references[2].write(&mask.select(&input, &zero)?)
    })
    .unwrap();
    assert_eq!(generated.semantic_key().unwrap(), explicit.semantic_key().unwrap());
}

#[test]
fn test_kernel_inout() {
    // Each grid point increments its own element of `counts` and atomically increments the whole of `total`.
    assert_eq!(
        count(&Array::vector(vec![1i32, 2, 3]).unwrap(), &Array::scalar(10i32).unwrap()),
        Ok((Array::vector(vec![2i32, 3, 4]).unwrap(), Array::scalar(13i32).unwrap())),
    );

    let generated =
        count::definition(&ArrayType::new_static(DataType::I32, [3]), &ArrayType::scalar(DataType::I32)).unwrap();
    assert_eq!(generated.operation().aliases(), vec![(0, 0), (1, 1)]);
    let operation = KernelCallOperation::from_windows(
        Grid::new(vec![GridAxis::new(3usize, GridExecution::Parallel).with_name("i").unwrap()]).unwrap(),
        vec![
            (
                ArrayType::new_static(DataType::I32, [3]),
                KernelParameterAccess::ReadWrite,
                ParameterWindow::BlockIndices {
                    block_shape: vec![1],
                    boundary: BoundaryPolicy::InBounds,
                    indices: vec![MappingExpression::GridCoordinate(0)],
                },
            ),
            (ArrayType::scalar(DataType::I32), KernelParameterAccess::ReadWrite, ParameterWindow::WholeArray),
        ],
        vec![],
    )
    .unwrap();
    let explicit: KernelDefinition = KernelDefinition::trace(operation, |(references, _)| {
        let context = references[0].context();
        context.accumulate(&references[0], &context.ones::<i32>([1])?, BoundaryPolicy::InBounds)?;
        references[1].atomic_add_update(&context.ones::<i32>([])?)
    })
    .unwrap();
    assert_eq!(generated.semantic_key().unwrap(), explicit.semantic_key().unwrap());
}

#[test]
fn test_kernel_masked_store() {
    // The padding of the last block is loaded as zero and never stored.
    assert_eq!(
        absolute(&Array::vector(vec![3i32, -1, 4, -5, -2]).unwrap()),
        Ok(Array::vector(vec![3i32, 1, 4, 5, 2]).unwrap()),
    );
}

#[test]
fn test_kernel_window_mask() {
    // The window of the second grid point has one valid element.
    assert_eq!(
        validity(&Array::vector(vec![1i32, 2, 3]).unwrap()),
        Ok(Array::vector(vec![true, true, true, false]).unwrap()),
    );

    let generated = validity::definition(&ArrayType::new_static(DataType::I32, [3])).unwrap();
    let window = |boundary| ParameterWindow::BlockIndices {
        block_shape: vec![2],
        boundary,
        indices: vec![MappingExpression::GridCoordinate(0)],
    };
    let operation = KernelCallOperation::from_windows(
        Grid::new(vec![GridAxis::new(2usize, GridExecution::Parallel).with_name("i").unwrap()]).unwrap(),
        vec![
            (
                ArrayType::new_static(DataType::I32, [3]),
                KernelParameterAccess::ReadOnly,
                window(BoundaryPolicy::Masked),
            ),
            (
                ArrayType::new_static(DataType::Boolean, [4]),
                KernelParameterAccess::WriteOnly,
                window(BoundaryPolicy::InBounds),
            ),
        ],
        vec![],
    )
    .unwrap();
    let explicit: KernelDefinition = KernelDefinition::trace(operation, |(references, _)| {
        references[1].write(&references[0].context().window_mask(&references[0])?)
    })
    .unwrap();
    assert_eq!(generated.semantic_key().unwrap(), explicit.semantic_key().unwrap());
}

#[test]
fn test_kernel_masked_load_and_swap() {
    // The mask is computed in the body, and the padding of masked windows takes the fill value.
    assert_eq!(
        select_elements(&Array::vector(vec![1i32, 2]).unwrap()),
        Ok(Array::vector(vec![1i32, 7, 7, 7]).unwrap()),
    );
    assert_eq!(
        swap(&Array::vector(vec![1i32, 2, 3, 4, 5]).unwrap()),
        Ok((Array::vector(vec![9i32, 2, 11, 12, 9]).unwrap(), Array::vector(vec![1i32, -1, 3, 4, 5]).unwrap())),
    );
}

#[test]
fn test_kernel_scratch() {
    assert_eq!(scratch_copy(&Array::scalar(23i32).unwrap()), Ok(Array::scalar(23i32).unwrap()));

    let generated = scratch_copy::definition(&ArrayType::scalar(DataType::I32)).unwrap();
    let explicit: KernelDefinition = KernelDefinition::trace(generated.operation().clone(), |(references, _)| {
        let storage = references[0].context().scratch::<i32>([], 4)?;
        storage.write(&references[0].read()?)?;
        references[1].write(&storage.read()?)
    })
    .unwrap();
    assert_eq!(generated.semantic_key().unwrap(), explicit.semantic_key().unwrap());
}

#[test]
fn test_kernel_async_copy() {
    let input = Array::vector(vec![17i32, 29]).unwrap();
    assert_eq!(staged_copy(&input), Ok(input));

    let generated = staged_copy::definition(&ArrayType::new_static(DataType::I32, [2])).unwrap();
    let explicit: KernelDefinition = KernelDefinition::trace(generated.operation().clone(), |(references, _)| {
        let context = references[0].context();
        let staging = context.scratch::<i32>([2], 16)?;
        let token = context.async_copy(&references[0], &staging)?;
        context.wait(&token)?;
        references[1].write(&staging.read()?)
    })
    .unwrap();
    assert_eq!(generated.semantic_key().unwrap(), explicit.semantic_key().unwrap());
}

#[test]
fn test_kernel_prefetch() {
    // The callable and definition take the prefetched scalar first, in declaration order. The underlying kernel
    // call takes it after the ordinary inputs and uses its value as the block index.
    let input = Array::vector((0..8i32).collect::<Vec<_>>()).unwrap();
    assert_eq!(gather(&Array::scalar(1i32).unwrap(), &input), Ok(Array::vector(vec![2i32, 3]).unwrap()));
    assert_eq!(gather(&Array::scalar(3i32).unwrap(), &input), Ok(Array::vector(vec![6i32, 7]).unwrap()));

    let generated =
        gather::definition(&ArrayType::scalar(DataType::I32), &ArrayType::new_static(DataType::I32, [8])).unwrap();
    let operation = KernelCallOperation::from_windows(
        Grid::new(vec![GridAxis::new(1usize, GridExecution::Parallel).with_name("i").unwrap()]).unwrap(),
        vec![
            (
                ArrayType::new_static(DataType::I32, [8]),
                KernelParameterAccess::ReadOnly,
                ParameterWindow::BlockIndices {
                    block_shape: vec![2],
                    boundary: BoundaryPolicy::InBounds,
                    indices: vec![MappingExpression::Prefetch(0)],
                },
            ),
            (ArrayType::new_static(DataType::I32, [2]), KernelParameterAccess::WriteOnly, ParameterWindow::WholeArray),
        ],
        vec![ArrayType::scalar(DataType::I32)],
    )
    .unwrap();
    let explicit: KernelDefinition =
        KernelDefinition::trace(operation, |(references, _)| references[1].write(&references[0].read()?)).unwrap();
    assert_eq!(generated.semantic_key().unwrap(), explicit.semantic_key().unwrap());
}

#[test]
fn test_kernel_element_starts() {
    // The input windows run backwards, which no separable tiling proof describes, so the grid is enumerated.
    assert_eq!(
        reverse_blocks(&Array::vector(vec![0i32, 1, 2, 3, 4, 5]).unwrap()),
        Ok(Array::vector(vec![4i32, 5, 2, 3, 0, 1]).unwrap()),
    );

    let generated = reverse_blocks::definition(&ArrayType::new_static(DataType::I32, [6])).unwrap();
    let operation = KernelCallOperation::from_windows(
        Grid::new(vec![GridAxis::new(3usize, GridExecution::Parallel).with_name("i").unwrap()]).unwrap(),
        vec![
            (
                ArrayType::new_static(DataType::I32, [6]),
                KernelParameterAccess::ReadOnly,
                ParameterWindow::ElementStarts {
                    block_shape: vec![2],
                    boundary: BoundaryPolicy::InBounds,
                    starts: vec![
                        MappingExpression::Constant(4)
                            - MappingExpression::GridCoordinate(0) * MappingExpression::Constant(2),
                    ],
                },
            ),
            (
                ArrayType::new_static(DataType::I32, [6]),
                KernelParameterAccess::WriteOnly,
                ParameterWindow::BlockIndices {
                    block_shape: vec![2],
                    boundary: BoundaryPolicy::InBounds,
                    indices: vec![MappingExpression::GridCoordinate(0)],
                },
            ),
        ],
        vec![],
    )
    .unwrap();
    let explicit: KernelDefinition =
        KernelDefinition::trace(operation, |(references, _)| references[1].write(&references[0].read()?)).unwrap();
    assert_eq!(generated.semantic_key().unwrap(), explicit.semantic_key().unwrap());
}

#[test]
fn test_kernel_element_starts_constants() {
    // Named constants in window metadata become constant mapping expressions.
    let input = Array::vector(vec![0i32, 1, 2, 3, 4, 5]).unwrap();
    assert_eq!(
        constant_windows(&input, &input),
        Ok((Array::vector(vec![4i32, 5]).unwrap(), Array::vector(vec![2i32, 3]).unwrap())),
    );
}

#[test]
fn test_kernel_slices() {
    assert_eq!(
        columns(&Array::matrix(2, 3, vec![1i32, 2, 3, 4, 5, 6]).unwrap()),
        Ok(Array::matrix(2, 2, vec![2i32, 3, 5, 6]).unwrap()),
    );
    assert_eq!(
        add_prefix(&Array::vector(vec![10i32, 20]).unwrap(), &Array::vector(vec![1i32, 2, 3]).unwrap()),
        Ok(Array::vector(vec![11i32, 22, 3]).unwrap()),
    );
}

#[test]
fn test_kernel_slices_masked_accumulation() {
    // The increment swaps each element before accumulation reads its target. Reading the target first would double
    // the original values, including the single valid element of the last block.
    let values = Array::vector(vec![1i32, 2, 3]).unwrap();
    assert_eq!(accumulate_after_swap(&values), Ok(Array::vector(vec![8i32, 9, 10]).unwrap()));
}

#[test]
fn test_kernel_slices_masked_load_placement() {
    // The fill and the all-true mask must share the memory placement of the sliced window.
    let r#type = ArrayType::new_static(DataType::I32, [2]).with_memory(Memory::Host { pinned: true });
    let input = Array::from_elements(r#type.clone(), &[3i32, 5]).unwrap();
    assert_eq!(padded_tail(&input), Ok(Array::from_elements(r#type, &[5i32, -1]).unwrap()));
}

#[test]
fn test_kernel_slices_rebound_source() {
    // A slice stays attached to the allocation that its source named where the slice was declared, so rebinding the
    // source afterwards changes neither its loads nor its stores, while writes to that allocation stay visible.
    let first = Array::vector(vec![0i32, 8]).unwrap();
    let second = Array::vector(vec![1i32, 9]).unwrap();
    assert_eq!(rebound_slice_load(&first, &second), Ok(Array::vector(vec![8i32, 9]).unwrap()));
    assert_eq!(
        rebound_slice_store(&Array::vector(vec![8i32, 9]).unwrap()),
        Ok((Array::vector(vec![8i32, 9]).unwrap(), Array::vector(vec![7i32, 8]).unwrap())),
    );

    // Staged loops and conditions carry the original reference, so the slice keeps its allocation inside each region
    // and after it.
    assert_eq!(rebound_slice_loop(&first, &second), Ok(Array::vector(vec![18i32, 8, 9]).unwrap()));
    assert_eq!(
        rebound_slice_condition(&Array::scalar(true).unwrap(), &first, &second),
        Ok(Array::vector(vec![8i32, 8, 9]).unwrap()),
    );
    assert_eq!(
        rebound_slice_condition(&Array::scalar(false).unwrap(), &first, &second),
        Ok(Array::vector(vec![9i32, 8, 9]).unwrap()),
    );

    // Raw and ordinary spellings of an identifier name the same binding, so both reach the declared source, and
    // shadowing a binding through the other spelling is rejected like any other shadowing.
    let first = Array::vector(vec![8i32]).unwrap();
    let second = Array::vector(vec![9i32]).unwrap();
    assert_eq!(raw_identifier_slices(&first, &second), Ok(Array::vector(vec![8i32, 8, 9]).unwrap()));
}

#[test]
fn test_kernel_callable_placed_inputs() {
    let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
    let r#type = ArrayType::new_static(DataType::I32, [2]).with_sharding(Sharding::replicated(mesh, 1)).unwrap();
    let placed = Array::from_elements(r#type, &[3i32, 5]).unwrap();
    let unplaced = Array::vector(vec![3i32, 5]).unwrap();

    // The definition is built for the physical parameter types, and the call receives the placed argument, so the
    // callable returns what calling the physical definition with that argument returns.
    let definition = copy::definition(&ArrayType::new_static(DataType::I32, [2])).unwrap();
    assert_eq!(definition.interpret(vec![placed.clone()], 16), Ok(vec![unplaced.clone()]));
    assert_eq!(copy(&placed), Ok(unplaced.clone()));

    // Unplaced calls are unchanged.
    assert_eq!(copy(&unplaced), Ok(unplaced));

    // Non-default input memory placement propagates onto constructed output parameter types.
    let host_type = ArrayType::new_static(DataType::I32, [2]).with_memory(Memory::Host { pinned: true });
    let host_input = Array::from_elements(host_type.clone(), &[3i32, 5]).unwrap();
    assert_eq!(copy(&host_input), Ok(host_input));
    let definition = copy::definition(&host_type).unwrap();
    assert_eq!(definition.operation().parameters()[1].r#type().memory(), Memory::Host { pinned: true });
}

#[test]
fn test_kernel_constants() {
    assert_eq!(constants::<Array>(), Ok(Array::vector(vec![2i32, 3, 4]).unwrap()));
    assert_eq!(minimum_signed_byte::<Array>(), Ok(Array::scalar(i8::MIN).unwrap()));
}

#[test]
fn test_kernel_logic_and_negation() {
    let left = Array::vector(vec![true, true, false, false]).unwrap();
    let right = Array::vector(vec![true, false, true, false]).unwrap();
    assert_eq!(logic(&left, &right), Ok(Array::vector(vec![true, false, false, true]).unwrap()));

    let left = Array::vector(vec![7i32, -7, 9]).unwrap();
    let right = Array::vector(vec![3i32, 3, 4]).unwrap();
    assert_eq!(negated_remainder(&left, &right), Ok(Array::vector(vec![-1i32, 1, -1]).unwrap()));
}

#[test]
fn test_kernel_unsuffixed_literals() {
    // Unsuffixed literals take the element type of the other input of their operation, on either side of it.
    let input = Array::vector(vec![-1.5f32, 2.0]).unwrap();
    assert_eq!(
        unsuffixed_literals(&input),
        Ok((
            Array::vector(vec![-3.0f32, 4.0]).unwrap(),
            Array::vector(vec![0.0f32, 2.0]).unwrap(),
            Array::vector(vec![2.5f32, -1.0]).unwrap(),
            Array::vector(vec![false, true]).unwrap(),
        )),
    );

    // An integer literal keeps the value that it spells next to a wider integer input.
    assert_eq!(
        wide_integer_literal(&Array::vector(vec![1i64, -3_000_000_000]).unwrap()),
        Ok(Array::vector(vec![3_000_000_001i64, 0]).unwrap()),
    );

    // An integer literal that the element type of the other input cannot represent is rejected instead of wrapping.
    assert_eq!(
        out_of_range_integer_literal(&Array::vector(vec![1u8, 255]).unwrap()),
        Err(out_of_range_literal_error()),
    );

    // A floating-point literal keeps its own element type next to an integer input, so the product cannot be stored.
    let error = TypeError::invalid(format!(
        "`{REFERENCE_WRITE_OPERATION_NAME}` replacement type `f64[2]` must exactly match reference referent type \
         `i32[2]`",
    ));
    assert_eq!(
        floating_point_literal_scaled_integers(&Array::vector(vec![1i32, 2]).unwrap()),
        Err(ProgramError::custom(KernelError::Program(ProgramError::Type(error)))),
    );

    // A floating-point literal is rounded once to the element type that it takes, like a suffixed literal is, and not
    // through `f64` first, where this literal is the midpoint that rounds down to one. That holds for the fill of a
    // parameter slice and for the fill of scratch storage, which takes the element type of the storage.
    let next = 1.0f32 + f32::EPSILON;
    assert_eq!(
        midpoint_floating_point_literal(
            &Array::vector(vec![1.0f32, next]).unwrap(),
            &Array::vector(vec![true, false]).unwrap(),
        ),
        Ok((
            Array::vector(vec![true, false]).unwrap(),
            Array::vector(vec![1.0f32, next]).unwrap(),
            Array::vector(vec![1.0f32, next]).unwrap(),
        )),
    );

    // An integer literal that takes a floating-point element type may exceed every Rust integer type, as `2^129`
    // does, whatever its radix.
    let sum = Array::vector(vec![2f64.powi(129), 2f64.powi(130)]).unwrap();
    assert_eq!(wide_literals(&Array::vector(vec![0.0f64, 2f64.powi(129)]).unwrap()), Ok((sum.clone(), sum)));

    // The negation of an integer zero is an integer zero, so only the floating-point literal is a negative zero.
    assert_eq!(
        zero_divisors(&Array::vector(vec![1.0f32, -1.0]).unwrap()),
        Ok((
            Array::vector(vec![f32::INFINITY, f32::NEG_INFINITY]).unwrap(),
            Array::vector(vec![f32::NEG_INFINITY, f32::INFINITY]).unwrap(),
        )),
    );
}

#[test]
fn test_kernel_unsuffixed_fills() {
    // An unsuffixed fill has the same value whether the masked access reads a parameter, a slice, or scratch storage.
    // An integer fill of integer storage is exact, as this `2^53 + 1` is, and a floating-point fill of integer storage
    // is the `f64` nearest to its literal, like the same literal with an `f64` suffix, which is `2^53` here.
    let mask = Array::vector(vec![true, false]).unwrap();
    let integer = Array::vector(vec![7i64, 9007199254740993]).unwrap();
    let float = Array::vector(vec![7i64, 9007199254740992]).unwrap();
    assert_eq!(
        integer_fills(&Array::vector(vec![7i64, 8]).unwrap(), &mask),
        Ok((integer.clone(), integer.clone(), integer, float.clone(), float.clone(), float)),
    );

    // A fill of floating-point storage is rounded once to its element type. `16777217` is the midpoint of two `f32`
    // values, an integer zero has no sign, and the floating-point literal is the midpoint that `f64` rounds to one.
    let integer = Array::vector(vec![7.0f32, 16777216.0]).unwrap();
    let zero = Array::vector(vec![7.0f32, 0.0]).unwrap();
    let float = Array::vector(vec![7.0f32, 1.0 + f32::EPSILON]).unwrap();
    let outputs = floating_point_fills(&Array::vector(vec![7.0f32, 8.0]).unwrap(), &mask).unwrap();
    assert_eq!(outputs, (integer.clone(), integer.clone(), integer, zero.clone(), zero.clone(), zero.clone(), float));
    for output in [&outputs.3, &outputs.4, &outputs.5] {
        assert_eq!(output.logical_bytes(), zero.logical_bytes());
    }

    // An integer fill that the element type cannot represent is rejected instead of wrapping, for every receiver.
    let input = Array::vector(vec![1u8, 255]).unwrap();
    for fill in [out_of_range_parameter_fill, out_of_range_slice_fill, out_of_range_scratch_fill] {
        assert_eq!(fill(&input, &mask), Err(out_of_range_literal_error()));
    }
}

#[test]
fn test_kernel_unsuffixed_literal_casts() {
    // A literal under a cast is converted once from its spelling to the target type of the cast, as in Rust.
    let single = Array::vector(vec![0.0f32, 1.0]).unwrap();
    let wide = Array::vector(vec![0i64, 1]).unwrap();
    assert_eq!(
        cast_literals(&single, &wide),
        Ok((
            Array::vector(vec![1.0000001f32, 2.0]).unwrap(),
            Array::vector(vec![3_000_000_000i64, 3_000_000_001]).unwrap(),
            Array::vector(vec![-1i64, 0]).unwrap(),
        )),
    );
    assert_eq!(out_of_range_cast(&Array::vector(vec![1u8, 2]).unwrap()), Err(out_of_range_literal_error()));
}

#[test]
fn test_kernel_unsuffixed_select_literals() {
    // A literal value input of `select` takes the element type of the other value input.
    let input = Array::vector(vec![2.0f32, 3.0]).unwrap();
    let mask = Array::vector(vec![true, false]).unwrap();
    assert_eq!(select_literal(&input, &mask), Ok(Array::vector(vec![2.0f32, 1.0000001]).unwrap()));
}

#[test]
fn test_kernel_unimported_capabilities() {
    // Generated code names every capability trait by its path, so a kernel compiles where none of them is imported.
    let input = Array::vector(vec![2.0f32, 3.0]).unwrap();
    let mask = Array::vector(vec![true, false]).unwrap();
    assert_eq!(unimported::slice_fill(&input, &mask), Ok(Array::vector(vec![2.0f32, 1.5]).unwrap()));
}

#[test]
fn test_kernel_comparisons() {
    // Each comparison operator stages a `compare` with its direction, and a literal input broadcasts as a scalar.
    let left = Array::vector(vec![1i32, 2, 3, 4]).unwrap();
    let right = Array::vector(vec![2i32, 2, 1, 5]).unwrap();
    let flags = |elements: [bool; 4]| Array::vector(elements.to_vec()).unwrap();
    assert_eq!(
        comparisons(&left, &right),
        Ok((
            flags([false, true, false, false]),
            flags([true, false, true, true]),
            flags([true, false, false, true]),
            flags([true, true, false, false]),
            flags([false, false, true, false]),
            flags([true, true, true, false]),
        )),
    );

    let r#type = ArrayType::new_static(DataType::I32, [4]);
    let generated = comparisons::definition(&r#type, &r#type).unwrap();
    let explicit: KernelDefinition = KernelDefinition::trace(generated.operation().clone(), |(references, _)| {
        let context = references[0].context();
        let two = || context.lift(ArrayIrValue::Array(Array::scalar(2i32).unwrap()));
        let equal = references[0].read()?.compare(&references[1].read()?, ComparisonDirection::Equal)?;
        references[2].write(&equal)?;
        let not_equal = references[0].read()?.compare(&references[1].read()?, ComparisonDirection::NotEqual)?;
        references[3].write(&not_equal)?;
        let less = references[0].read()?.compare(&references[1].read()?, ComparisonDirection::LessThan)?;
        references[4].write(&less)?;
        let less_or_equal = references[0].read()?.compare(&two()?, ComparisonDirection::LessThanOrEqual)?;
        references[5].write(&less_or_equal)?;
        let greater = references[0].read()?.compare(&references[1].read()?, ComparisonDirection::GreaterThan)?;
        references[6].write(&greater)?;
        // The other input of an unsuffixed literal is staged before the literal, which takes its element type.
        let right = references[1].read()?;
        let greater_or_equal = two()?.compare(&right, ComparisonDirection::GreaterThanOrEqual)?;
        references[7].write(&greater_or_equal)
    })
    .unwrap();
    assert_eq!(generated.semantic_key().unwrap(), explicit.semantic_key().unwrap());
}

#[test]
fn test_kernel_select() {
    // The literal branch broadcasts to the shape of the mask and of the other branch.
    let left = Array::vector(vec![1i32, 2, 3, 4]).unwrap();
    let right = Array::vector(vec![2i32, 2, 1, 5]).unwrap();
    assert_eq!(select_less(&left, &right), Ok(Array::vector(vec![1i32, 9, 9, 4]).unwrap()));

    let r#type = ArrayType::new_static(DataType::I32, [4]);
    let generated = select_less::definition(&r#type, &r#type).unwrap();
    let explicit: KernelDefinition = KernelDefinition::trace(generated.operation().clone(), |(references, _)| {
        let context = references[0].context();
        let mask = references[0].read()?.compare(&references[1].read()?, ComparisonDirection::LessThan)?;
        let kept = references[0].read()?;
        let other = context.lift(ArrayIrValue::Array(Array::scalar(9i32)?))?;
        references[2].write(&mask.select(&kept, &other)?)
    })
    .unwrap();
    assert_eq!(generated.semantic_key().unwrap(), explicit.semantic_key().unwrap());

    // The inputs are evaluated in source order, so the predicate swaps the flags before the value input loads them,
    // although the literal takes the type of that value input.
    assert_eq!(
        select_after_swap(&Array::vector(vec![true, false]).unwrap()),
        Ok((Array::vector(vec![false, false]).unwrap(), Array::vector(vec![0i32, 5]).unwrap())),
    );
}

#[test]
fn test_kernel_coordinate_comparisons() {
    // Comparisons of a grid coordinate with a constant stage `compare_dimension`, which mirrors the direction when
    // the constant is the left-hand side input, and their rank-0 results broadcast through `select`.
    let values = |elements: [i32; 4]| Array::vector(elements.to_vec()).unwrap();
    assert_eq!(
        coordinate_comparisons::<Array>(),
        Ok((
            values([0, 1, 0, 0]),
            values([1, 0, 1, 1]),
            values([1, 1, 0, 0]),
            values([0, 0, 1, 1]),
            values([0, 0, 0, 1]),
            values([1, 1, 1, 0]),
        )),
    );

    let generated = coordinate_comparisons::definition().unwrap();
    let explicit: KernelDefinition =
        KernelDefinition::trace(generated.operation().clone(), |(references, coordinates)| {
            let context = references[0].context();
            let flag = |direction, constant| {
                let mask = context.compare_dimension(&coordinates[0], direction, constant)?;
                mask.select(&context.ones::<i32>([1])?, &context.zeros::<i32>([1])?)
            };
            references[0].write(&flag(ComparisonDirection::Equal, 1)?)?;
            references[1].write(&flag(ComparisonDirection::NotEqual, 1)?)?;
            references[2].write(&flag(ComparisonDirection::LessThan, 2)?)?;
            references[3].write(&flag(ComparisonDirection::GreaterThanOrEqual, 2)?)?;
            references[4].write(&flag(ComparisonDirection::GreaterThan, 2)?)?;
            references[5].write(&flag(ComparisonDirection::LessThanOrEqual, 2)?)
        })
        .unwrap();
    assert_eq!(generated.semantic_key().unwrap(), explicit.semantic_key().unwrap());
}

#[test]
fn test_kernel_coordinate_arithmetic() {
    /// Combines a grid coordinate with integer literals and other dimensions before converting it to an array.
    #[ryft_macros::kernel(crate = "kernels_alias", grid(i = 5))]
    fn offsets(#[output(data_type = I32, shape = [5], block = [1], index = [i])] output: &mut Array) {
        let offset = (3 + i * 2) / 2 - 1;
        let coordinate = (offset % 3).maximum(i.saturating_sub(1)).minimum(3);
        output.store((coordinate as i32).broadcast([1], []));
    }

    assert_eq!(offsets::<Array>(), Ok(Array::vector(vec![0i32, 1, 2, 2, 3]).unwrap()));

    /// Applies the array-only kernel power operation to a pair of grid coordinates.
    #[ryft_macros::kernel(crate = "kernels_alias", grid(i = 2, j = 2))]
    fn power(#[output(data_type = I32, shape = [2, 2], block = [1, 1], index = [i, j])] output: &mut Array) {
        output.store((i.pow(j) as i32).broadcast([1, 1], []));
    }

    let error = TypeError::invalid("expected array type but got dimension type");
    assert_eq!(power::definition().map(|_| ()), Err(KernelError::Program(ProgramError::Type(error))));
}

#[test]
fn test_kernel_coordinate_arithmetic_static_inputs() {
    /// Combines each grid coordinate with a const parameter, an extent, a named constant and an unrolled index.
    #[ryft_macros::kernel(crate = "kernels_alias", grid(group = 2))]
    fn windows<const N: usize>(
        #[input(data_type = I32, rank = 1)] input: &Array,
        #[output(data_type = I32, shape = [2], block = [1], index = [group])] output: &mut Array,
        #[output(data_type = I32, shape = [2], block = [1], index = [group])] offsets: &mut Array,
    ) {
        let tiles = input.tiles([1]).pad(0);
        let mut total = zeros::<i32>([1]);

        #[unroll]
        for window in 0..N {
            total = total * 10 + tiles.load([group * N + window]);
        }
        output.store(total);

        let offset = (N - 1 + group * 4u8) * COORDINATE_BLOCK + input.shape()[0].div_ceil(4) - (2 * N + 1) / 4;
        offsets.store((offset.minimum(N * 4) as i32).broadcast([1], []));
    }

    let input = Array::vector((1..=6).collect::<Vec<i32>>()).unwrap();
    assert_eq!(
        windows::<3, _>(&input),
        Ok((Array::vector(vec![123i32, 456]).unwrap(), Array::vector(vec![5i32, 12]).unwrap())),
    );

    /// Adds a static expression that is negative for small values of `N`.
    #[ryft_macros::kernel(crate = "kernels_alias", grid(i = 2))]
    fn checked<const N: usize>(#[output(data_type = I32, shape = [2], block = [1], index = [i])] output: &mut Array) {
        output.store(((i + (N - 2)) as i32).broadcast([1], []));
    }

    assert_eq!(checked::<3, Array>(), Ok(Array::vector(vec![1i32, 2]).unwrap()));
    assert_eq!(
        checked::definition::<1>().unwrap_err(),
        KernelError::Program(ProgramError::custom(KernelError::Type(TypeError::invalid(
            "kernel shape metadata arithmetic `1 - 2` overflows",
        )))),
    );
    if usize::MAX > MAX_DIMENSION_EXTENT {
        assert_eq!(
            checked::definition::<{ usize::MAX }>().unwrap_err(),
            KernelError::Program(ProgramError::custom(DimensionError::ExtentExceedsBackendWidth {
                value: usize::MAX - 2,
                maximum: MAX_DIMENSION_EXTENT,
            })),
        );
    }
}

#[test]
fn test_kernel_dimension_assignment() {
    /// A literal assigned inside a static branch keeps the declared kind after the branch.
    #[ryft_macros::kernel(crate = "kernels_alias")]
    fn assigned<const SIZE: usize>(#[output(data_type = I32, shape = [])] output: &mut Array) {
        let mut index: Dimension = 0;

        #[specialize]
        if SIZE > 1 {
            index = 1;
        }

        // The branches agree on the same constant dimension for both supported sizes.
        index = if index < SIZE { index } else { SIZE - 1 };
        let mut inferred = index;
        let value = inferred as usize;
        inferred = value as i32;
        output.store(inferred);
    }

    assert_eq!(assigned::<1, Array>(), Ok(Array::scalar(0i32).unwrap()));
    assert_eq!(assigned::<2, Array>(), Ok(Array::scalar(1i32).unwrap()));

    /// The type of a loaded value is checked when tracing the assignment.
    #[ryft_macros::kernel(crate = "kernels_alias")]
    fn invalid(
        #[input(data_type = I32, rank = 0)] input: &Array,
        #[output(data_type = I32, shape = [])] output: &mut Array,
    ) {
        let mut index: Dimension = 0;
        let first = index as i32;
        index = input.load();
        output.store(first + index as i32);
    }

    let error = TypeError::invalid("expected dimension type but got array type");
    assert_eq!(
        invalid::definition(&ArrayType::scalar(DataType::I32)).unwrap_err(),
        KernelError::Program(ProgramError::Type(error)),
    );
}

#[test]
fn test_kernel_static_tile_indices() {
    /// Loads and stores tiles whose indices are known during tracing.
    #[ryft_macros::kernel(crate = "kernels_alias")]
    fn selected<const N: usize>(
        #[input(data_type = I32, rank = 1)] input: &Array,
        #[output(data_type = I32, shape = [6])] output: &mut Array,
    ) {
        let tiles = input.tiles([2]).pad(0);
        let destination = output.tiles([2]);
        output.store(zeros::<i32>([6]));

        destination.store([0u32], tiles.load([N]));
        #[unroll]
        for window in 1..3 {
            destination.store([window], tiles.load([(window - 1) * 2]));
        }
    }

    let input = Array::vector((1..=6).collect::<Vec<i32>>()).unwrap();
    assert_eq!(selected::<1, _>(&input), Ok(Array::vector(vec![3i32, 4, 1, 2, 5, 6]).unwrap()));
    assert_eq!(selected::<7, _>(&input), Ok(Array::vector(vec![0i32, 0, 1, 2, 5, 6]).unwrap()));

    /// Narrow array arithmetic wraps before indexing. A wide unsigned index selects only padding.
    #[ryft_macros::kernel(crate = "kernels_alias")]
    fn scalar_indices(
        #[input(data_type = I32, rank = 1)] input: &Array,
        #[output(data_type = I32, shape = [2])] output: &mut Array,
    ) {
        let tiles = input.tiles([1]).pad(-1);
        let wrapped = tiles.load([200u8 + 60u8]);
        let wide = tiles.load([0xffff_ffff_ffff_ffffu64]);
        output.store(concatenate([wrapped, wide], 0));
    }

    assert_eq!(scalar_indices(&input), Ok(Array::vector(vec![5i32, -1]).unwrap()));
}

#[test]
fn test_kernel_static_scopes_with_dimensions() {
    /// Carries a dimension out of a specialized branch and through unrolled iterations.
    #[ryft_macros::kernel(crate = "kernels_alias", grid(i = 3))]
    fn coordinates<const SHIFT: usize>(
        #[output(data_type = I32, shape = [3], block = [1], index = [i])] output: &mut Array,
    ) {
        #[specialize]
        let mut tile = if SHIFT > 0 { i + SHIFT } else { i };

        #[unroll]
        for step in 0..2 {
            tile = tile * 2;
            tile += step;
        }

        #[specialize]
        if SHIFT == 2 {
            tile = tile - 1;
        }

        output.store(((tile + i) as i32).broadcast([1], []));
    }

    assert_eq!(coordinates::<0, Array>(), Ok(Array::vector(vec![1i32, 6, 11]).unwrap()));
    assert_eq!(coordinates::<1, Array>(), Ok(Array::vector(vec![5i32, 10, 15]).unwrap()));
    assert_eq!(coordinates::<2, Array>(), Ok(Array::vector(vec![8i32, 13, 18]).unwrap()));
}

#[test]
fn test_kernel_coordinate_cast_after_condition() {
    assert_eq!(forwarded_coordinate::<Array>(), Ok(Array::vector(vec![0i32, 1, 2]).unwrap()));

    /// Carries the result of dimension arithmetic through a condition before combining it with another dimension.
    #[ryft_macros::kernel(crate = "kernels_alias", grid(i = 3, j = 2))]
    fn joined(#[output(data_type = I32, shape = [3, 2], block = [1, 1], index = [i, j])] output: &mut Array) {
        let offset = (i + 1) + (1 + i);
        let coordinate = if i == 0 {
            let first = offset;
            first
        } else {
            offset
        };
        output.store(((coordinate + i.maximum(j)) as i32).broadcast([1, 1], []));
    }

    assert_eq!(joined::<Array>(), Ok(Array::matrix(3, 2, vec![2i32, 3, 5, 5, 8, 8]).unwrap()));

    /// Equal bounds alone do not make two different dimension expressions the same branch result type.
    #[ryft_macros::kernel(crate = "kernels_alias", grid(i = 3))]
    fn mismatched(#[output(data_type = I32, shape = [3], block = [1], index = [i])] output: &mut Array) {
        let coordinate = if i == 0 { i + 1 } else { 1 + i };
        output.store((coordinate as i32).broadcast([1], []));
    }

    let error = TypeError::invalid(format!(
        "`{CONDITION_OPERATION_NAME}` branch output type signature mismatch: expected [dimension<program_0 + 1 ∈ [1, 4)>] \
         but got [dimension<1 + program_0 ∈ [1, 4)>]",
    ));
    assert_eq!(mismatched::definition().map(|_| ()), Err(KernelError::Program(ProgramError::Type(error))));
}

#[test]
fn test_kernel_capabilities() {
    // Each kernel agrees with the capability function of the same name applied to host arrays.
    let input = Array::vector(vec![0.25f32, 0.5, 0.75]).unwrap();
    let other = Array::vector(vec![0.5f32, 0.25, 2.0]).unwrap();
    assert_eq!(capabilities::abs(&input), input.abs());
    assert_eq!(capabilities::ceil(&input), input.ceil());
    assert_eq!(capabilities::cos(&input), input.cos());
    assert_eq!(capabilities::erf(&input), input.erf());
    assert_eq!(capabilities::exp(&input), input.exp());
    assert_eq!(capabilities::exp_m1(&input), input.exp_m1());
    assert_eq!(capabilities::floor(&input), input.floor());
    assert_eq!(capabilities::ln_1p(&input), input.ln_1p());
    assert_eq!(capabilities::log(&input), input.log());
    assert_eq!(capabilities::logistic(&input), input.logistic());
    assert_eq!(capabilities::round(&input), input.round());
    assert_eq!(capabilities::rsqrt(&input), input.rsqrt());
    assert_eq!(capabilities::sign(&input), input.sign());
    assert_eq!(capabilities::sin(&input), input.sin());
    assert_eq!(capabilities::sqrt(&input), input.sqrt());
    assert_eq!(capabilities::tan(&input), input.tan());
    assert_eq!(capabilities::tanh(&input), input.tanh());
    assert_eq!(capabilities::atan2(&input, &other), input.atan2(&other));
    assert_eq!(capabilities::log_add_exp(&input, &other), input.log_add_exp(&other));
    assert_eq!(capabilities::maximum(&input, &other), Maximum::maximum(&input, &other));
    assert_eq!(capabilities::minimum(&input, &other), Minimum::minimum(&input, &other));
    assert_eq!(capabilities::pow(&input, &other), input.pow(&other));
    assert_eq!(capabilities::sum(&input), input.reduce(&[0], ReductionKind::Sum));
    assert_eq!(capabilities::product(&input), input.reduce(&[0], ReductionKind::Product));
    assert_eq!(capabilities::mean(&input), input.reduce(&[0], ReductionKind::Mean));
    assert_eq!(capabilities::log_sum_exp(&input), input.reduce(&[0], ReductionKind::LogSumExp));
    assert_eq!(capabilities::max(&input), Ok(Array::scalar(0.75f32).unwrap()));
    assert_eq!(capabilities::min(&input), Ok(Array::scalar(0.25f32).unwrap()));
    let flags = Array::vector(vec![true, false, true]).unwrap();
    assert_eq!(capabilities::any(&flags), Ok(Array::scalar(true).unwrap()));
    assert_eq!(capabilities::all(&flags), Ok(Array::scalar(false).unwrap()));
}

#[test]
fn test_kernel_stop_gradient() {
    let input = Array::vector(vec![2f32, -3.]).unwrap();
    assert_eq!(capabilities::stop_gradient(&input), Ok(input.clone()));

    let definition = capabilities::stop_gradient::definition(&input.r#type()).unwrap();
    let jvp = definition.verify().unwrap().jvp(&[0]).unwrap();
    let tangent = Array::vector(vec![5f32, 7.]).unwrap();
    let zero = Array::vector(vec![0f32, 0.]).unwrap();
    assert_eq!(jvp.interpret(vec![input.clone(), tangent], 1), Ok(vec![input, zero]));
}

#[test]
fn test_kernel_reduction_keep_dims() {
    /// Reduces each row to one element while preserving the rank of the input.
    #[ryft_macros::kernel(crate = "kernels_alias")]
    fn row_sums(
        #[input(data_type = I32, rank = 2)] input: &Array,
        #[output(data_type = I32, shape = [input.shape()[0], 1])] output: &mut Array,
    ) {
        output.store(input.load().sum_keep_dims([1]));
    }

    let generated = row_sums::definition(&ArrayType::new_static(DataType::I32, [2, 3])).unwrap();
    let explicit: KernelDefinition = KernelDefinition::trace(generated.operation().clone(), |(references, _)| {
        let sums = references[0].read()?.reduce(&[1], ReductionKind::Sum)?;
        references[1].write(&sums.reshape([2, 1])?)
    })
    .unwrap();
    assert_eq!(generated.semantic_key().unwrap(), explicit.semantic_key().unwrap());

    /// Reduces a vector along an axis outside its rank.
    #[ryft_macros::kernel(crate = "kernels_alias")]
    fn invalid_axis(
        #[input(data_type = I32, rank = 1)] input: &Array,
        #[output(data_type = I32, shape = [1])] output: &mut Array,
    ) {
        output.store(input.load().sum_keep_dims([1]));
    }

    // An invalid reduction axis must fail before the reshape uses it to restore the original rank.
    assert_eq!(
        invalid_axis::definition(&ArrayType::new_static(DataType::I32, [3])).map(|_| ()),
        Err(KernelError::Program(ProgramError::Type(TypeError::invalid(format!(
            "`{REDUCE_OPERATION_NAME}` axis 1 is out of bounds for rank 1",
        ))))),
    );
}

#[test]
fn test_kernel_clamp() {
    // Swapping the input and lower bound preserves the elementwise maximum, but changes the staged operation.
    // Evaluate the three reads in source order and let the capability place the bounds around the input.
    let r#type = ArrayType::new_static(DataType::F32, [3]);
    let generated = capabilities::clamp::definition(&r#type, &r#type, &r#type).unwrap();
    let explicit: KernelDefinition = KernelDefinition::trace(generated.operation().clone(), |(references, _)| {
        let input = references[0].read()?;
        let lower = references[1].read()?;
        let upper = references[2].read()?;
        references[3].write(&Clamp::clamp(&input, &lower, &upper)?)
    })
    .unwrap();
    assert_eq!(generated.semantic_key().unwrap(), explicit.semantic_key().unwrap());
}

#[test]
fn test_kernel_round_with_method() {
    let input = Array::vector(vec![-2.5f32, -1.5, 1.5, 2.5]).unwrap();
    let (even, away) = capabilities::round_with_method(&input).unwrap();
    assert_eq!(even, Array::vector(vec![-2.0f32, -2.0, 2.0, 2.0]).unwrap());
    assert_eq!(away, Array::vector(vec![-3.0f32, -2.0, 2.0, 3.0]).unwrap());
}

#[test]
fn test_kernel_aliased_and_parenthesized_masked_accesses() {
    let input = Array::vector(vec![1.0f32, 2.0, 3.0]).unwrap();
    let values = Array::vector(vec![10.0f32, 20.0, 30.0]).unwrap();
    assert_eq!(aliased_masked_accumulate(&input, &values), Ok(Array::vector(vec![12.0f32, 24.0, 36.0]).unwrap()));
}

#[test]
fn test_kernel_low_precision_tiled_and_masked_matmul() {
    let left_bf16 = Array::from_elements(
        ArrayType::new_static(DataType::BF16, [3, 3]),
        &[1.0f32, 2.0, 1.0, 0.5, 1.0, 2.0, 2.0, 0.5, 1.0].map(bf16::from_f32),
    )
    .unwrap();
    let right_bf16 = Array::from_elements(
        ArrayType::new_static(DataType::BF16, [3, 2]),
        &[1.0f32, 0.5, 2.0, 1.0, 0.5, 2.0].map(bf16::from_f32),
    )
    .unwrap();
    let expected_bf16 = Array::from_elements(
        ArrayType::new_static(DataType::BF16, [3, 2]),
        &[6.0f32, 5.0, 4.0, 5.75, 4.0, 4.0].map(bf16::from_f32),
    )
    .unwrap();
    assert_eq!(bf16_tiled_matmul_bias(&left_bf16, &right_bf16), Ok(expected_bf16));

    let left_f16 = Array::from_elements(
        ArrayType::new_static(DataType::F16, [3, 3]),
        &[1.0f32, 2.0, 1.0, 0.5, 1.0, 2.0, 2.0, 0.5, 1.0].map(f16::from_f32),
    )
    .unwrap();
    let right_f16 = Array::from_elements(
        ArrayType::new_static(DataType::F16, [3, 2]),
        &[1.0f32, 0.5, 2.0, 1.0, 0.5, 2.0].map(f16::from_f32),
    )
    .unwrap();
    assert_eq!(
        f16_masked_matmul(&left_f16, &right_f16),
        Ok(Array::matrix(3, 2, vec![5.5f32, 4.5, 3.5, 5.25, 3.5, 3.5]).unwrap()),
    );
}

#[test]
fn test_kernel_coordinate_and_shape_arithmetic() {
    let input = Array::vector(vec![10i32, 20, 30]).unwrap();
    assert_eq!(shifted_coordinate_tiles(&input), Ok(Array::vector(vec![10i32, 20, 30, 0, 31, 1]).unwrap()));
}

#[test]
fn test_kernel_checked_shape_arithmetic() {
    // Shape metadata arithmetic that overflows or divides by zero returns an error instead of panicking.
    assert_eq!(
        drop_last(&Array::vector(vec![1.0f32, 2.0, 3.0]).unwrap()),
        Ok(Array::vector(vec![1.0f32, 2.0]).unwrap()),
    );
    let overflow = KernelError::Type(TypeError::invalid("kernel shape metadata arithmetic `0 - 1` overflows"));
    assert_eq!(drop_last::definition(&ArrayType::new_static(DataType::F32, [0])).map(|_| ()), Err(overflow.clone()));
    assert_eq!(drop_last(&Array::vector(Vec::<f32>::new()).unwrap()), Err(ProgramError::custom(overflow)));
    assert_eq!(
        rows_per_column(&Array::matrix(4, 2, vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]).unwrap()),
        Ok(Array::vector(vec![1.0f32, 3.0]).unwrap()),
    );
    let division = KernelError::Type(TypeError::invalid("kernel shape metadata arithmetic `4 / 0` divides by zero"));
    assert_eq!(
        rows_per_column::definition(&ArrayType::new_static(DataType::F32, [4, 0])).map(|_| ()),
        Err(division.clone()),
    );
    assert_eq!(rows_per_column(&Array::matrix(4, 0, Vec::<f32>::new()).unwrap()), Err(ProgramError::custom(division)));
}

#[test]
fn test_kernel_checked_shape_limits() {
    let definition =
        |shape: [usize; 3]| checked_shape_limits::definition(&ArrayType::new_static(DataType::F32, shape)).map(|_| ());
    let maximum = usize::MAX;
    assert_eq!(definition([1, 0, 2]), Ok(()));

    // The numerator must be evaluated before the zero divisor is rejected.
    assert_eq!(
        definition([2, 0, 0]),
        Err(KernelError::Type(TypeError::invalid(format!(
            "kernel shape metadata arithmetic `{maximum} * 2` overflows",
        )))),
    );
    assert_eq!(
        definition([1, 1, 0]),
        Err(KernelError::Type(TypeError::invalid(format!(
            "kernel shape metadata arithmetic `{maximum} + 1` overflows",
        )))),
    );
    assert_eq!(
        definition([1, 0, 0]),
        Err(KernelError::Type(TypeError::invalid("kernel shape ceiling division requires a positive divisor"))),
    );
}

#[test]
fn test_kernel_traced_shape_arithmetic() {
    let input = Array::matrix(3, 2, vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
    assert_eq!(sum_remaining_rows(&input), Ok(Array::scalar(11.0f32).unwrap()));
    let error = KernelError::Type(TypeError::invalid("kernel shape metadata arithmetic `4 % 0` divides by zero"));
    assert_eq!(
        sum_remaining_rows::definition(&ArrayType::new_static(DataType::F32, [4, 0])).map(|_| ()),
        Err(KernelError::Program(ProgramError::custom(error))),
    );
}

#[test]
fn test_kernel_unused_view_metadata() {
    /// Evaluates a slice bound and a tile shape without staging any accesses through either view.
    #[ryft_macros::kernel(crate = "kernels_alias")]
    fn copy(
        #[input(data_type = I32, rank = 1)] input: &Array,
        #[output(data_type = I32, shape = [input.shape()[0]])] output: &mut Array,
    ) {
        let head = input.slice([0..input.shape()[0] - 1]);
        let tiles = input.tiles([2 / (input.shape()[0] - 1)]).pad(0);
        output.store(input.load());
    }
    let definition = |size| copy::definition(&ArrayType::new_static(DataType::I32, [size])).map(|_| ());
    for (size, message) in [
        (0, "kernel shape metadata arithmetic `0 - 1` overflows"),
        (1, "kernel shape metadata arithmetic `2 / 0` divides by zero"),
    ] {
        let error = KernelError::Type(TypeError::invalid(message));
        assert_eq!(definition(size), Err(KernelError::Program(ProgramError::custom(error))));
    }
    let input = Array::vector(vec![2i32, 3]).unwrap();
    assert_eq!(copy(&input), Ok(input));
}

#[test]
fn test_kernel_attention_softmax_block() {
    let queries = Array::matrix(2, 2, vec![1.0f32, 0.0, 0.0, 1.0]).unwrap();
    let keys = Array::matrix(2, 2, vec![1.0f32, 0.0, 1.0, 0.0]).unwrap();
    let values = Array::matrix(2, 2, vec![2.0f32, 4.0, 6.0, 8.0]).unwrap();
    let totals = Array::vector(vec![10.0f32, 20.0]).unwrap();
    assert_eq!(
        attention_softmax_block(&Array::scalar(false).unwrap(), &queries, &keys, &values, &totals),
        Ok((Array::vector(vec![20.0f32, 20.0]).unwrap(), Array::matrix(2, 2, vec![4.0f32, 6.0, 4.0, 6.0]).unwrap())),
    );
    assert_eq!(
        attention_softmax_block(&Array::scalar(true).unwrap(), &queries, &keys, &values, &totals),
        Ok((Array::vector(vec![16.0f32, 20.0]).unwrap(), Array::matrix(2, 2, vec![2.0f32, 4.0, 4.0, 6.0]).unwrap())),
    );
}

#[test]
fn test_kernel_manipulations_and_compound_assignments() {
    let input = Array::vector(vec![0u32, 5, 20]).unwrap();
    let state = Array::vector(vec![90u32, 91, 92]).unwrap();
    assert_eq!(
        manipulations_and_compound_assignments(&input, &state),
        Ok((Array::vector(vec![1u32, 1, 3]).unwrap(), Array::vector(vec![90u32, 91, 92]).unwrap())),
    );
}

#[test]
fn test_errors() {
    let test_cases = trybuild::TestCases::new();
    test_cases.compile_fail("tests/kernels/error_signatures.rs");
    test_cases.compile_fail("tests/kernels/error_metadata.rs");
    test_cases.compile_fail("tests/kernels/error_bodies.rs");
    test_cases.compile_fail("tests/kernels/error_helpers.rs");
    test_cases.compile_fail("tests/kernels/error_inline.rs");
    test_cases.compile_fail("tests/kernels/error_specialization.rs");
    test_cases.compile_fail("tests/kernels/error_while.rs");
    test_cases.compile_fail("tests/kernels/error_extensions.rs");
}
