//! Composition of reference transforms, dynamic tile accesses, and their verification.

use pretty_assertions::assert_eq;

use ryft_core::{
    Array, ArrayIrValue, ArrayType, Context, DIMENSION_FROM_SCALAR_OPERATION_NAME, DataType, DimensionError,
    DimensionValue, InstructionId, Operation, ProgramError, ReferenceRead, ReferenceRoot, ReferenceView, TypeError,
};
use ryft_kernels::{
    ASYNC_COPY_OPERATION_NAME, KernelContextExtension, KernelDefinition, KernelError, KernelInitializationError,
    KernelMemoryError, KernelReferenceTarget, PeerBinding, TILE_LOAD_OPERATION_NAME, TILE_STORE_OPERATION_NAME,
};
use ryft_macros::kernel;

/// Width of one tile in the shape metadata tests.
const WIDTH: usize = 2;

#[test]
#[allow(non_snake_case)] // The view deliberately uses the exact spelling of the constant.
fn test_view_shape_scope() {
    /// The definition resolves `WIDTH` before the body introduces its view. Inside the body a qualified path still
    /// names the Rust constant, and the bare name selects the view.
    #[kernel(crate = "kernels_alias", requires = input.shape()[AXIS] == 2 * WIDTH)]
    fn sum_tiles<const AXIS: usize>(
        #[input(data_type = I32, rank = 1)] input: &Array,
        #[output(data_type = I32, shape = [WIDTH])] output: &mut Array,
    ) {
        let WIDTH = input.slice([..]);
        let tiles = WIDTH.tiles([self::WIDTH]).pad(0);
        let mut total = zeros::<i32>([self::WIDTH]);
        #[unroll]
        for i in 0..input.shape()[AXIS] / self::WIDTH {
            total += tiles.load([scalar::<i32>(i)]).reshape([self::WIDTH]);
        }
        output.store(total);
    }

    let input = Array::vector(vec![1i32, 2, 3, 4]).unwrap();
    assert_eq!(sum_tiles::<0, _>(&input), Ok(Array::vector(vec![4i32, 6]).unwrap()));
}

#[test]
fn test_kernel_peer_ring() {
    /// Each rank keeps its predecessor's value and forwards a copy to its successor.
    #[kernel(crate = "kernels_alias")]
    fn relay<const RANKS: usize>(
        #[input(data_type = I32, rank = 0)] local: &Array,
        #[input(peer = local)] previous: &Array,
        #[output(data_type = I32, shape = [])] received: &mut Array,
        #[output(peer, ranks = RANKS, data_type = I32, shape = [])] forwarded: &mut Array,
    ) {
        let value = previous.load();
        received.store(value);
        forwarded.store(value);
    }

    let kernel = relay::definition::<3>(&ArrayType::new_static(DataType::I32, [])).unwrap();
    let inputs = [1i32, 2, 3].map(|value| [Array::scalar(value).unwrap()]);
    let expected = [[3i32, 2], [1, 3], [2, 1]].map(|pair| Vec::from(pair.map(|value| Array::scalar(value).unwrap())));
    assert_eq!(kernel.interpret(inputs.each_ref().map(|rank| rank.as_slice()), 1), Ok(expected));
}

#[test]
fn test_kernel_staged_inputs() {
    /// The output separates the sources from the staged inputs, which use different chunk sizes in reverse order.
    #[kernel(crate = "kernels_alias", grid(row = 2, column = 2))]
    fn subtract<const CHUNK: usize>(
        #[input(data_type = I32, rank = 2)] left: &Array,
        #[input(data_type = I32, rank = 2)] right: &Array,
        #[output(data_type = I32, shape = [4, 8], block = [2, 4], index = [row, column])] output: &mut Array,
        #[input(peer = right, chunk_elements = CHUNK, block = [2, 4], index = [row, column])] second: &Array,
        #[input(peer = left, chunk_elements = CHUNK / 2, block = [2, 4], index = [row, column])] first: &Array,
    ) {
        output.store(first.load() - second.load());
    }

    let matrix = ArrayType::new_static(DataType::I32, [4, 8]);
    let kernel = subtract::definition::<4>(&matrix, &matrix).unwrap();
    assert_eq!(
        kernel.peers(),
        &[
            PeerBinding::StagedInput { parameter: 3, source: 1, chunk_elements: 4 },
            PeerBinding::StagedInput { parameter: 4, source: 0, chunk_elements: 2 },
        ],
    );
}

#[test]
fn test_kernel_gathered_input_shape() {
    /// The full gathered shape determines the grid and output even when the output precedes both inputs.
    #[kernel(crate = "kernels_alias", grid(row = gathered.shape()[0]))]
    fn double(
        #[output(data_type = I32, shape = [gathered.shape()[0], WIDTH], block = [1, WIDTH], index = [row, 0])]
        output: &mut Array,
        #[input(data_type = I32, rank = 2)] local: &Array,
        #[input(gather = local, chunk_elements = self::WIDTH, block = [1, WIDTH], index = [row, 0])] gathered: &Array,
    ) {
        output.store(gathered.load() * 2i32);
    }

    let local = ArrayType::new_static(DataType::I32, [3, WIDTH]);
    let kernel = double::definition(&local).unwrap();
    assert_eq!(kernel.ranks(), 2);
    assert_eq!(kernel.peers(), &[PeerBinding::GatheredInput { parameter: 2, source: 1, chunk_elements: Some(WIDTH) }]);
    assert_eq!(kernel.definition().operation().grid().static_extents(), Some(vec![6]));
    kernel.definition().verify_with_limit(0).unwrap();
}

#[test]
fn test_kernel_gathered_input_ranks() {
    /// Each device holds one tile of samples and offsets for every tile in the group.
    #[kernel(crate = "kernels_alias", grid(tile = gathered.shape()[0] / WIDTH))]
    fn shift<const AXIS: usize>(
        #[input(data_type = I32, rank = 1)] local: &Array,
        #[input(gather = local, ranks = offsets.shape()[AXIS] / self::WIDTH, block = [WIDTH], index = [tile])]
        gathered: &Array,
        #[input(data_type = I32, rank = 1, block = [WIDTH], index = [tile])] offsets: &Array,
        #[output(data_type = I32, shape = [gathered.shape()[0]], block = [WIDTH], index = [tile])] output: &mut Array,
    ) {
        output.store(gathered.load() + offsets.load());
    }

    let local = ArrayType::new_static(DataType::I32, [WIDTH]);
    let offsets = ArrayType::new_static(DataType::I32, [4 * WIDTH]);
    let kernel = shift::definition::<0>(&local, &offsets).unwrap();
    assert_eq!(kernel.ranks(), 4);
    assert_eq!(kernel.peers(), &[PeerBinding::GatheredInput { parameter: 1, source: 0, chunk_elements: None }]);
    assert_eq!(kernel.definition().operation().grid().static_extents(), Some(vec![4]));

    let inputs = [1i32, 3, 5, 7]
        .map(|first| [Array::vector(vec![first, first + 1]).unwrap(), Array::vector(vec![10i32; 8]).unwrap()]);
    let gathered = Array::vector((1i32..=8).collect()).unwrap();
    let shifted = Array::vector((11i32..=18).collect()).unwrap();
    assert_eq!(
        kernel.interpret(inputs.each_ref().map(|rank| rank.as_slice()), 4),
        Ok(std::array::from_fn(|_| vec![gathered.clone(), shifted.clone()])),
    );

    assert_eq!(
        shift::definition::<0>(&local, &local).unwrap_err(),
        KernelError::Type(TypeError::invalid("peer kernels require 2 to 8 ranks but got 1")),
    );
    assert_eq!(
        shift::definition::<0>(&local, &ArrayType::new_static(DataType::I32, [])).unwrap_err(),
        KernelError::Type(TypeError::invalid("kernel input `offsets` requires data type `I32` and rank `1`")),
    );
}

#[test]
fn test_kernel_summed_input() {
    /// All devices use the same histogram bins. Return only the contributions from the other devices.
    #[kernel(crate = "kernels_alias", grid(tile = total.shape()[0] / WIDTH))]
    fn other_counts<const PAIRS: usize>(
        #[input(data_type = U32, rank = 1, block = [WIDTH], index = [tile])] counts: &Array,
        #[input(sum = counts, ranks = PAIRS * self::WIDTH, block = [WIDTH], index = [tile])] total: &Array,
        #[output(data_type = U32, shape = [total.shape()[0]], block = [WIDTH], index = [tile])] others: &mut Array,
    ) {
        others.store(total.load() - counts.load());
    }

    let counts = ArrayType::new_static(DataType::U32, [4]);
    let kernel = other_counts::definition::<2>(&counts).unwrap();
    assert_eq!(kernel.ranks(), 4);
    assert_eq!(kernel.peers(), &[PeerBinding::SummedInput { parameter: 1, source: 0 }]);
    assert_eq!(kernel.definition().operation().grid().static_extents(), Some(vec![2]));

    let inputs = [1u32, 2, 3, 4].map(|count| [Array::vector(vec![count; 4]).unwrap()]);
    let expected = [9u32, 8, 7, 6].map(|count| vec![Array::vector(vec![count; 4]).unwrap()]);
    assert_eq!(kernel.interpret(inputs.each_ref().map(|rank| rank.as_slice()), 2), Ok(expected));
}

#[test]
fn test_kernel_multicast_output() {
    /// The rank count depends on the input shape and a constant resolved at the definition site.
    #[kernel(crate = "kernels_alias")]
    fn publish(
        #[input(data_type = U32, rank = 2)] local: &Array,
        #[output(multicast, ranks = local.shape()[0] + self::WIDTH, data_type = U32, shape = [1, WIDTH])]
        shared: &mut Array,
    ) {
        shared.store(local.load());
    }

    let shard = ArrayType::new_static(DataType::U32, [1, WIDTH]);
    let kernel = publish::definition(&shard).unwrap();
    assert_eq!(kernel.ranks(), 3);
    assert_eq!(kernel.peers(), &[PeerBinding::MulticastOutput { parameter: 1 }]);

    let inputs = [[3u32, 1], [0, 2], [5, 4]].map(|row| [Array::matrix(1, WIDTH, row.to_vec()).unwrap()]);
    let result = Array::matrix(3, WIDTH, vec![3u32, 1, 0, 2, 5, 4]).unwrap();
    assert_eq!(
        kernel.interpret(inputs.each_ref().map(|rank| rank.as_slice()), 1),
        Ok(std::array::from_fn(|_| vec![result.clone()])),
    );
}

/// Updates six elements of one cache row. Both accesses to the second tile cross the end of their view.
#[kernel(crate = "kernels_alias")]
pub(super) fn update_cache(
    #[input(data_type = I32, rank = 0)] row: &Array,
    #[input(data_type = I32, rank = 1)] values: &Array,
    #[inout(data_type = I32, rank = 2)] cache: &mut Array,
) {
    let dst = cache.dynamic_index(0, row.load()).tiles([4]);
    let src = values.tiles([4]).pad(0);
    dst.store([0i32], src.load([0i32]));
    dst.store([1i32], src.load([1i32]));
}

/// Selects the second row of the chosen plane, then the last two columns of a sliced row.
#[kernel(crate = "kernels_alias")]
fn composed_selection(
    #[input(data_type = I32, rank = 3)] input: &Array,
    #[input(data_type = I32, rank = 0)] plane: &Array,
    #[output(data_type = I32, shape = [2])] output: &mut Array,
) {
    let matrix = input.dynamic_index(0, plane.load());
    let row = matrix.slice([.., 1..5]).index(0, 1);
    output.store(row.slice([1..4]).slice([1..3]).load());
}

/// Captures the temporary reference and its runtime index before both are rebound. Inside a staged loop and condition,
/// the selected row first receives a clipped write and then reads through the same view.
#[kernel(crate = "kernels_alias")]
fn captured_row(
    #[input(data_type = I32, rank = 0)] row: &Array,
    #[inout(data_type = I32, rank = 2)] cache: &mut Array,
    #[output(data_type = I32, shape = [4])] observed: &mut Array,
) {
    let mut target = cache;
    let mut position = row.load();
    let chosen = target.dynamic_index(0, position);
    let tiles = chosen.slice([1..4]).tiles([4]).pad(-1);
    target = scratch::<i32>([2, 4]);
    target.store(zeros::<i32>([2, 4]));
    position = 0i32;
    let mut result = zeros::<i32>([4]);
    for step in 0..2 {
        if step as i32 == position {
            tiles.store([position], full::<i32>([4], 9));
        } else {
            result = tiles.load([position]);
        }
    }
    observed.store(result + target.index(0, 0).load());
}

/// The two dynamic indices are captured in order. Reusing a view must not repeat a side effect in its declaration.
#[kernel(crate = "kernels_alias")]
fn capture_index_effect(
    #[inout(data_type = I32, rank = 0)] row: &mut Array,
    #[input(data_type = I32, rank = 2)] matrix: &Array,
    #[output(data_type = I32, shape = [])] output: &mut Array,
) {
    let selected = matrix.dynamic_index(0, row.swap(0i32)).dynamic_index(0, row.swap(2i32));
    output.store(selected.load() + selected.load());
}

/// Selects a clipped two-element tile in the interior of a vector.
#[kernel(crate = "kernels_alias")]
fn store_at(#[input(data_type = I64, rank = 0)] slot: &Array, #[inout(data_type = I32, rank = 1)] state: &mut Array) {
    let dst = state.slice([1..4]).tiles([2]);
    dst.store([slot.load()], full::<i32>([2], 7));
}

/// Writes and reads through a slice of a scratch allocation whose element type is known only during tracing.
#[kernel(crate = "kernels_alias")]
fn scratch_tile(
    #[input(data_type = I32, rank = 1)] input: &Array,
    #[output(data_type = I32, shape = [4])] output: &mut Array,
) {
    let working = scratch::<i32>([4]);
    working.store(input.load());
    let tiles = working.slice([1..4]).tiles([4]).pad(-1);
    tiles.store([0], tiles.load([0]) + 1);
    output.store(tiles.load([0]));
}

/// Copies two columns of each selected row. The table supplies the only index that needs a runtime check.
#[kernel(crate = "kernels_alias")]
fn selected_rows(
    #[input(data_type = I32, rank = 1)] table: &Array,
    #[input(data_type = I32, rank = 2)] values: &Array,
    #[output(data_type = I32, shape = [table.shape()[0], WIDTH], tile = [1, WIDTH], boundary = in_bounds)]
    output: &mut Array,
) {
    let [entry, _column] = output.tile_index();
    let entries = table.tiles([1]);
    let rows = values.tiles([1, WIDTH]);
    let row = entries.load([entry]).reshape([]);
    output.store(rows.load([row, 1i32]));
}

/// The boundary of the destination window and the end of the selected view can both clip the same write.
#[kernel(crate = "kernels_alias", grid(i = 2))]
fn masked_tile_store(
    #[inout(data_type = I32, rank = 1, block = [3], index = [i], boundary = masked)] state: &mut Array,
) {
    let dst = state.slice([1..3]).tiles([4]);
    dst.store([0], full::<i32>([4], 9));
}

/// Padding a dynamic tile handles the edge of its view. Padding inside the window still requires a masked load.
#[kernel(crate = "kernels_alias", grid(i = 2))]
fn masked_tile_load(
    #[input(data_type = I32, rank = 1, block = [2], index = [i], boundary = masked)] state: &Array,
    #[output(data_type = I32, shape = [4], block = [2], index = [i])] output: &mut Array,
) {
    let src = state.slice([..]).tiles([2]).pad(-1);
    output.store(src.load([0]));
}

/// A dynamic tile access can cover the entire window at runtime without proving definite initialization.
#[kernel(crate = "kernels_alias")]
fn tile_output(#[output(data_type = I32, shape = [2])] output: &mut Array) {
    let dst = output.tiles([2]);
    dst.store([0], ones::<i32>([2]));
}

/// Declaring a tile view performs no access. The whole-window store initializes the subsequent tile load.
#[kernel(crate = "kernels_alias")]
fn initialized_output(#[output(data_type = I32, shape = [4])] output: &mut Array) {
    let tiles = output.tiles([4]).pad(0);
    output.store(ones::<i32>([4]));
    output.store(tiles.load([0]) + 1);
}

/// The same tile read fails when the output has not yet been initialized.
#[kernel(crate = "kernels_alias")]
fn uninitialized_output(#[output(data_type = I32, shape = [4])] output: &mut Array) {
    let tiles = output.tiles([4]).pad(0);
    output.store(tiles.load([0]) + 1);
}

/// The same read can select any element of the allocation even when the staged index happens to be zero.
#[kernel(crate = "kernels_alias")]
fn partial_read(#[output(data_type = I32, shape = [])] output: &mut Array) {
    let storage = scratch::<i32>([2]);
    storage.index(0, 0).store(1i32);
    output.store(storage.dynamic_index(0, 0i32).load());
}

/// Dynamic writes cannot prove that programs targeting the same mutable window are disjoint.
#[kernel(crate = "kernels_alias", grid(i = 2))]
fn overlap(#[inout(data_type = I32, rank = 1)] cache: &mut Array) {
    let tiles = cache.tiles([2]);
    tiles.store([i], ones::<i32>([2]));
}

/// A store through a view conflicts with an outstanding copy to its root.
#[kernel(crate = "kernels_alias")]
fn copy_conflict(
    #[input(data_type = I32, rank = 2)] source: &Array,
    #[inout(data_type = I32, rank = 2)] cache: &mut Array,
) {
    let token = source.copy_to(cache);
    let tiles = cache.dynamic_index(0, 0i32).tiles([2]);
    tiles.store([0], ones::<i32>([2]));
    token.wait();
}

/// Tests failure at a dynamically indexed access to an empty axis.
#[kernel(crate = "kernels_alias")]
fn read_empty(
    #[input(data_type = I32, rank = 1)] values: &Array,
    #[output(data_type = I32, shape = [])] output: &mut Array,
) {
    output.store(values.dynamic_index(0, 0i32).load());
}

/// Uses a statically invalid index after removing one axis.
#[kernel(crate = "kernels_alias")]
fn invalid_static_index(
    #[input(data_type = I32, rank = 2)] matrix: &Array,
    #[output(data_type = I32, shape = [])] output: &mut Array,
) {
    output.store(matrix.index(0, 0).index(0, 2).load());
}

/// A dynamic index must be a scalar integer.
#[kernel(crate = "kernels_alias")]
fn invalid_dynamic_index(
    #[input(data_type = I32, rank = 1)] values: &Array,
    #[output(data_type = I32, shape = [])] output: &mut Array,
) {
    output.store(values.dynamic_index(0, 1.0f32).load());
}

/// The destination rank is known but its block shape is not compatible with that rank.
#[kernel(crate = "kernels_alias")]
fn invalid_tile_rank(#[inout(data_type = I32, rank = 1)] state: &mut Array) {
    let dst = state.tiles([1, 2]);
    dst.store([0], ones::<i32>([1, 2]));
}

/// A valid edge store still requires a complete tile value.
#[kernel(crate = "kernels_alias")]
fn short_tile(#[inout(data_type = I32, rank = 1)] state: &mut Array) {
    let dst = state.tiles([2]);
    dst.store([1], ones::<i32>([1]));
}

/// Copies a row into scratch, then splits it between two static views of the output.
#[kernel(crate = "kernels_alias")]
fn copy_slices(
    #[input(data_type = I32, rank = 2)] input: &Array,
    #[output(data_type = I32, shape = [4])] output: &mut Array,
) {
    let row = input.index(0, 1);
    let staging = scratch_aligned::<i32>([4], 16);
    let load = row.copy_to(staging);
    load.wait();
    let first = output.slice([0..2]);
    let left = staging.slice([2..4]).copy_to(first);
    let right = staging.slice([0..2]).copy_to(output.slice([2..4]));
    right.wait();
    left.wait();
}

#[test]
fn test_update_cache() {
    let generated = update_cache::definition(
        &ArrayType::scalar(DataType::I32),
        &ArrayType::new_static(DataType::I32, [6]),
        &ArrayType::new_static(DataType::I32, [3, 6]),
    )
    .unwrap();
    let explicit: KernelDefinition = KernelDefinition::trace(generated.operation().clone(), |(references, _)| {
        let context = references[0].context();
        let row = ReferenceView::new(references[2].clone())?.dynamic_index(0, &references[0].read()?)?;

        for index in [0, 1] {
            let destination = context.lift(ArrayIrValue::Dimension(DimensionValue::constant(index)?))?;
            let source = context.lift(ArrayIrValue::Dimension(DimensionValue::constant(index)?))?;
            let tile = context.tile_load(&references[1], [4], &[source], Some(0i32))?;
            context.tile_store(&row, [4], &[destination], &tile)?;
        }

        Ok(())
    })
    .unwrap();
    assert_eq!(generated.semantic_key().unwrap(), explicit.semantic_key().unwrap());

    let values = Array::vector(vec![20i32, 21, 22, 23, 24, 25]).unwrap();
    let cache = Array::matrix(3, 6, (0i32..18).collect()).unwrap();
    for (index, offset) in [(1i32, 6), (-1, 12), (-3, 0), (-100, 0), (100, 12)] {
        let mut expected = (0i32..18).collect::<Vec<_>>();
        expected[offset..offset + 6].copy_from_slice(&[20, 21, 22, 23, 24, 25]);
        let expected = Array::matrix(3, 6, expected).unwrap();
        let row = Array::scalar(index).unwrap();
        assert_eq!(update_cache(&row, &values, &cache), Ok(expected.clone()));
        assert_eq!(explicit.interpret(vec![row, values.clone(), cache.clone()], 1), Ok(vec![expected]));
    }
}

#[test]
fn test_composed_selection() {
    let input =
        Array::from_elements(ArrayType::new_static(DataType::I32, [2, 2, 5]), &(0i32..20).collect::<Vec<_>>()).unwrap();
    assert_eq!(composed_selection(&input, &Array::scalar(-1i32).unwrap()), Ok(Array::vector(vec![18i32, 19]).unwrap()));
    assert_eq!(composed_selection(&input, &Array::scalar(0i32).unwrap()), Ok(Array::vector(vec![8i32, 9]).unwrap()));

    let matrix = Array::matrix(2, 4, (1i32..=8).collect()).unwrap();
    assert_eq!(
        captured_row(&Array::scalar(1i32).unwrap(), &matrix),
        Ok((
            Array::matrix(2, 4, vec![1i32, 2, 3, 4, 5, 9, 9, 9]).unwrap(),
            Array::vector(vec![9i32, 9, 9, -1]).unwrap()
        )),
    );
    assert_eq!(
        capture_index_effect(&Array::scalar(1i32).unwrap(), &matrix),
        Ok((Array::scalar(2i32).unwrap(), Array::scalar(10i32).unwrap())),
    );
}

#[test]
fn test_tile_coordinates() {
    let initial = Array::vector(vec![1i32, 2, 3, 4, 5]).unwrap();
    assert_eq!(store_at(&Array::scalar(0i64).unwrap(), &initial), Ok(Array::vector(vec![1i32, 7, 7, 4, 5]).unwrap()));
    assert_eq!(store_at(&Array::scalar(1i64).unwrap(), &initial), Ok(Array::vector(vec![1i32, 2, 3, 7, 5]).unwrap()));
    assert_eq!(store_at(&Array::scalar(i64::MAX).unwrap(), &initial), Ok(initial.clone()));
    assert_eq!(
        store_at(&Array::scalar(-1i64).unwrap(), &initial),
        Err(ProgramError::custom(DimensionError::RequirementViolation {
            message: format!(
                "`{DIMENSION_FROM_SCALAR_OPERATION_NAME}` failed: input dimension `tile_index_0` = -1 is outside \
                 its declared bounds [0, 3)",
            ),
        })),
    );
    assert_eq!(
        scratch_tile(&Array::vector(vec![1i32, 2, 3, 4]).unwrap()),
        Ok(Array::vector(vec![3i32, 4, 5, -1]).unwrap()),
    );
}

#[test]
fn test_complete_tile_loads() {
    let values = Array::matrix(3, 5, (0i32..15).collect()).unwrap();
    let table = Array::vector(vec![2i32, 0]).unwrap();
    assert_eq!(selected_rows(&table, &values), Ok(Array::matrix(2, 2, vec![12i32, 13, 2, 3]).unwrap()));

    for row in [-1i32, 3] {
        assert_eq!(
            selected_rows(&Array::vector(vec![0, row]).unwrap(), &values),
            Err(ProgramError::custom(DimensionError::RequirementViolation {
                message: format!(
                    "`{DIMENSION_FROM_SCALAR_OPERATION_NAME}` failed: input dimension `tile_index_0` = {row} is \
                     outside its declared bounds [0, 3)",
                ),
            })),
        );
    }

    // One column is too narrow for a tile of two, so tracing rejects the kernel.
    let vector = ArrayType::new_static(DataType::I32, [2]);
    assert_eq!(
        selected_rows::definition(&vector, &ArrayType::new_static(DataType::I32, [3, 1])).unwrap_err(),
        KernelError::Program(ProgramError::Type(TypeError::invalid(
            "kernel tile load without padding requires a complete tile of extent 2 along axis 1 of extent 1",
        ))),
    );
}

#[test]
fn test_masked_tile_boundaries() {
    let input = Array::vector(vec![1i32, 2, 3, 4, 5]).unwrap();
    assert_eq!(masked_tile_store(&input), Ok(Array::vector(vec![1i32, 9, 9, 4, 9]).unwrap()));
    let valid = Array::vector(vec![1i32, 2, 3, 4]).unwrap();
    assert_eq!(masked_tile_load(&valid), Ok(valid));
    let padded = masked_tile_load::definition(&ArrayType::new_static(DataType::I32, [3])).unwrap();
    assert_eq!(
        padded.validate_for_staging(),
        Err(KernelInitializationError::Memory(KernelMemoryError::UnmaskedWindowAccess {
            operation: TILE_LOAD_OPERATION_NAME,
        })),
    );
}

#[test]
fn test_tile_atomic_accumulate() {
    // Two programs select the same partial tile, and a fourth selects a tile beyond the parameter window.
    #[kernel(crate = "kernels_alias", grid(i = 4))]
    fn accumulate(
        #[input(data_type = I32, rank = 1, block = [1], index = [i])] indices: &Array,
        #[inout(data_type = I32, rank = 1, block = [4], index = [0], boundary = masked)] state: &mut Array,
    ) {
        let tiles = state.tiles([2]);
        tiles.atomic_accumulate([indices.load().reshape([])], ones::<i32>([2]));
    }

    let indices = Array::vector(vec![0i32, 1, 1, 99]).unwrap();
    let state = Array::vector(vec![2i32, 4, 6]).unwrap();
    assert_eq!(accumulate(&indices, &state), Ok(Array::vector(vec![3i32, 5, 8]).unwrap()));
}

#[test]
fn test_tile_reduce_sum() {
    #[kernel(crate = "kernels_alias", grid(i = 3))]
    fn reduce(
        #[input(data_type = U32, rank = 1, block = [1], index = [i])] indices: &Array,
        #[inout(data_type = F32, rank = 1)] state: &mut Array,
    ) {
        let tiles = state.tiles([2]);
        let values = ones::<f32>([2]);
        tiles.reduce_sum([indices.load().reshape([])], values);
        tiles.sum([0], values);
    }

    let indices = Array::vector(vec![1u32, 1, 2]).unwrap();
    let state = Array::vector(vec![2.0f32, 4.0, 6.0]).unwrap();
    assert_eq!(reduce(&indices, &state), Ok(Array::vector(vec![5.0f32, 7.0, 8.0]).unwrap()));
}

#[test]
fn test_view_verification() {
    let output = tile_output::definition().unwrap();
    assert_eq!(output.validate_for_staging(), Err(KernelInitializationError::IncompleteBody { parameter: 0 }));
    assert_eq!(initialized_output::<Array>(), Ok(Array::vector(vec![2i32; 4]).unwrap()));
    let uninitialized = uninitialized_output::definition().unwrap();
    let region = uninitialized.body().entry_region_ref();
    let load = region
        .instructions()
        .iter()
        .position(|instruction| instruction.operation().name() == TILE_LOAD_OPERATION_NAME)
        .unwrap();
    assert_eq!(
        uninitialized.validate_for_staging(),
        Err(KernelInitializationError::UninitializedRead {
            instruction: InstructionId::new(region.id(), load),
            root: ReferenceRoot::RegionInput { region: region.id(), input_index: 0 },
        }),
    );
    let read = partial_read::definition().unwrap();
    assert!(matches!(
        read.validate_for_staging(),
        Err(KernelInitializationError::UnknownSelection { input_index: 0, .. }),
    ));
    let overlap = overlap::definition(&ArrayType::new_static(DataType::I32, [4])).unwrap();
    assert_eq!(overlap.validate_for_staging(), Err(KernelInitializationError::OverlappingWindows { parameter: 0 }));
    let matrix = ArrayType::new_static(DataType::I32, [2, 2]);
    let copy = copy_conflict::definition(&matrix, &matrix).unwrap();
    assert!(matches!(copy.validate_for_staging(), Err(KernelInitializationError::PendingCopyAccess { .. })));
}

#[test]
fn test_copy_slices() {
    let generated = copy_slices::definition(&ArrayType::new_static(DataType::I32, [2, 4])).unwrap();
    let explicit: KernelDefinition = KernelDefinition::trace(generated.operation().clone(), |(references, _)| {
        let context = references[0].context();
        let staging = context.scratch::<i32>([4], 16)?;
        let row = ReferenceView::new(references[0].clone())?.index(0, 1)?;
        let load = context.async_copy(&row, &staging)?;
        context.wait(&load)?;
        let left =
            context.async_copy(&staging.slice_ranges(&[Some(2..4)])?, &references[1].slice_ranges(&[Some(0..2)])?)?;
        let right =
            context.async_copy(&staging.slice_ranges(&[Some(0..2)])?, &references[1].slice_ranges(&[Some(2..4)])?)?;
        context.wait(&right)?;
        context.wait(&left)
    })
    .unwrap();
    assert_eq!(generated.semantic_key().unwrap(), explicit.semantic_key().unwrap());
    assert_eq!(generated.body().to_string(), explicit.body().to_string());
    assert_eq!(generated.references(), explicit.references());
    assert_eq!(generated.effects(), explicit.effects());
    let input = Array::matrix(2, 4, (1i32..=8).collect()).unwrap();
    let expected = Array::vector(vec![7i32, 8, 5, 6]).unwrap();
    assert_eq!(copy_slices(&input), Ok(expected.clone()));
    assert_eq!(explicit.interpret(vec![input], 1), Ok(vec![expected]));
}

#[test]
fn test_copy_dynamic_indices() {
    /// Two swaps make repeated or out-of-order evaluation of either selection visible.
    #[kernel(crate = "kernels_alias")]
    fn exchange(
        #[inout(data_type = I32, rank = 0)] row: &mut Array,
        #[input(data_type = I32, rank = 2)] source: &Array,
        #[inout(data_type = I32, rank = 2)] destination: &mut Array,
    ) {
        let token = source
            .dynamic_index(0, row.swap(1i32))
            .slice([1..3])
            .copy_to(destination.dynamic_index(0, row.swap(2i32)).slice([0..2]));
        token.wait();
    }

    /// Captured row indices and roots are carried into a nested region even when their source bindings change.
    #[kernel(crate = "kernels_alias")]
    fn captured(
        #[input(data_type = I32, rank = 0)] row: &Array,
        #[input(data_type = I32, rank = 2)] source: &Array,
        #[inout(data_type = I32, rank = 2)] destination: &mut Array,
    ) {
        let mut index = row.load();
        let first = source.dynamic_index(0, index);
        index += 1;
        let second = destination.dynamic_index(0, index);
        index += 1;
        for i in 0..2 {
            if i as i32 + 1 == index {
                let token = first.slice([1..3]).copy_to(second.slice([0..2]));
                token.wait();
            }
        }
    }

    let row = Array::scalar(0i32).unwrap();
    let source = Array::matrix(3, 3, (1i32..=9).collect()).unwrap();
    let destination = Array::matrix(3, 3, (10i32..=18).collect()).unwrap();
    let expected = Array::matrix(3, 3, vec![10i32, 11, 12, 2, 3, 15, 16, 17, 18]).unwrap();
    assert_eq!(exchange(&row, &source, &destination), Ok((Array::scalar(2i32).unwrap(), expected.clone())));
    assert_eq!(captured(&row, &source, &destination), Ok(expected));
}

#[test]
fn test_copy_overlap() {
    /// The source remains readable until the wait, and the destination is readable after it.
    #[kernel(crate = "kernels_alias")]
    fn disjoint(
        #[inout(data_type = I32, rank = 1)] data: &mut Array,
        #[output(data_type = I32, shape = [2])] observed: &mut Array,
    ) {
        let left = data.slice([0..2]);
        let right = data.slice([2..4]);
        let token = left.copy_to(right);
        let original = left.load();
        token.wait();
        observed.store(original + right.load());
    }

    /// The selected subranges have one element in common.
    #[kernel(crate = "kernels_alias")]
    fn overlapping(#[inout(data_type = I32, rank = 1)] data: &mut Array) {
        let token = data.slice([0..2]).copy_to(data.slice([1..3]));
        token.wait();
    }

    /// Distinct dynamic index operands do not establish disjointness.
    #[kernel(crate = "kernels_alias")]
    fn uncertain(#[inout(data_type = I32, rank = 1)] data: &mut Array) {
        let token = data.dynamic_index(0, 0i32).copy_to(data.dynamic_index(0, 1i32));
        token.wait();
    }

    let data = Array::vector(vec![1i32, 2, 3, 4]).unwrap();
    assert_eq!(
        disjoint(&data),
        Ok((Array::vector(vec![1i32, 2, 1, 2]).unwrap(), Array::vector(vec![2i32, 4]).unwrap())),
    );
    let vector = ArrayType::new_static(DataType::I32, [4]);
    for definition in [overlapping::definition(&vector).unwrap(), uncertain::definition(&vector).unwrap()] {
        let region = definition.body().entry_region_ref();
        assert_eq!(
            definition.validate_for_staging(),
            Err(KernelInitializationError::OverlappingCopy { instruction: InstructionId::new(region.id(), 0) }),
        );
    }
}

#[test]
fn test_copy_initialization() {
    /// Completing one slice does not initialize its neighbors.
    #[kernel(crate = "kernels_alias")]
    fn partial(#[input(data_type = I32, rank = 1)] x: &Array, #[output(data_type = I32, shape = [3])] y: &mut Array) {
        let token = x.copy_to(y.slice([1..3]));
        token.wait();
    }

    /// A dynamic selection gets no definite coverage even for a constant index in a singleton dimension.
    #[kernel(crate = "kernels_alias")]
    fn dynamic(
        #[input(data_type = I32, rank = 1)] x: &Array,
        #[output(data_type = I32, shape = [1, 2])] y: &mut Array,
    ) {
        let token = x.copy_to(y.dynamic_index(0, 0i32));
        token.wait();
    }

    /// Only initialized elements of a scratch allocation can be copied out of it.
    #[kernel(crate = "kernels_alias")]
    fn uninitialized(#[output(data_type = I32, shape = [2])] y: &mut Array) {
        let x = scratch::<i32>([3]);
        x.slice([0..2]).store(ones::<i32>([2]));
        let token = x.slice([1..3]).copy_to(y);
        token.wait();
    }

    let vector = ArrayType::new_static(DataType::I32, [2]);
    for definition in [partial::definition(&vector).unwrap(), dynamic::definition(&vector).unwrap()] {
        assert_eq!(definition.validate_for_staging(), Err(KernelInitializationError::IncompleteBody { parameter: 1 }));
    }
    let definition = uninitialized::definition().unwrap();
    assert!(matches!(
        definition.validate_for_staging(),
        Err(KernelInitializationError::UninitializedRead { root: ReferenceRoot::Allocation { .. }, .. }),
    ));
}

#[test]
fn test_copy_masked_windows() {
    /// The first element of both masked windows is valid.
    #[kernel(crate = "kernels_alias", grid(i = 2))]
    fn prefix(
        #[input(data_type = I32, rank = 1, block = [2], index = [i], boundary = masked)] x: &Array,
        #[output(data_type = I32, shape = [2], block = [1], index = [i])] y: &mut Array,
    ) {
        let token = x.slice([0..1]).copy_to(y);
        token.wait();
    }

    /// Copying a source view that can include private padding is an unmasked read.
    #[kernel(crate = "kernels_alias", grid(i = 2))]
    fn suffix(
        #[input(data_type = I32, rank = 1, block = [2], index = [i], boundary = masked)] x: &Array,
        #[output(data_type = I32, shape = [2], block = [1], index = [i])] y: &mut Array,
    ) {
        let token = x.slice([1..2]).copy_to(y);
        token.wait();
    }

    /// A dynamic selection requires the entire source window to be free of padding, even for a constant operand.
    #[kernel(crate = "kernels_alias", grid(i = 2))]
    fn dynamic(
        #[input(data_type = I32, rank = 1, block = [2], index = [i], boundary = masked)] x: &Array,
        #[output(data_type = I32, shape = [2], block = [1], index = [i])] y: &mut Array,
    ) {
        let token = x.dynamic_index(0, 0i32).copy_to(y.index(0, 0));
        token.wait();
    }

    /// A wait publishes only valid elements of the destination window to the output.
    #[kernel(crate = "kernels_alias", grid(i = 2))]
    fn clipped(
        #[input(data_type = I32, rank = 1, block = [2], index = [i])] x: &Array,
        #[output(data_type = I32, shape = [3], block = [2], index = [i], boundary = masked)] y: &mut Array,
    ) {
        let token = x.copy_to(y.slice([..]));
        token.wait();
    }

    let input = Array::vector(vec![1i32, 2, 3]).unwrap();
    assert_eq!(prefix(&input), Ok(Array::vector(vec![1i32, 3]).unwrap()));
    let vector = ArrayType::new_static(DataType::I32, [3]);
    for invalid in [suffix::definition(&vector).unwrap(), dynamic::definition(&vector).unwrap()] {
        assert_eq!(
            invalid.validate_for_staging(),
            Err(KernelInitializationError::Memory(KernelMemoryError::UnmaskedWindowAccess {
                operation: ASYNC_COPY_OPERATION_NAME,
            })),
        );
    }
    assert_eq!(clipped(&Array::vector(vec![1i32, 2, 3, 4]).unwrap()), Ok(input));
}

#[test]
fn test_view_validation() {
    let matrix = ArrayType::new_static(DataType::I32, [2, 2]);
    let vector = ArrayType::new_static(DataType::I32, [3]);
    assert_eq!(
        invalid_static_index::definition(&matrix).map(|_| ()),
        Err(KernelError::Program(ProgramError::Type(TypeError::invalid(
            "reference index 2 on axis 0 is out of bounds for size 2",
        )))),
    );
    assert_eq!(
        invalid_dynamic_index::definition(&vector).map(|_| ()),
        Err(KernelError::Program(ProgramError::Type(TypeError::invalid(
            "reference transform requires a scalar integer index but received `f32[]`",
        )))),
    );
    assert_eq!(
        invalid_tile_rank::definition(&vector).map(|_| ()),
        Err(KernelError::Program(ProgramError::Type(TypeError::invalid(
            "kernel tile indices and block shape must match the destination rank",
        )))),
    );
    assert_eq!(
        short_tile::definition(&vector).map(|_| ()),
        Err(KernelError::Program(ProgramError::Type(TypeError::invalid(format!(
            "`{TILE_STORE_OPERATION_NAME}` tile value shape `[1]` must match block shape `[2]`",
        ))))),
    );
    assert_eq!(
        read_empty(&Array::vector(Vec::<i32>::new()).unwrap()),
        Err(ProgramError::Type(TypeError::invalid("cannot dynamically index an empty reference axis"))),
    );
}
