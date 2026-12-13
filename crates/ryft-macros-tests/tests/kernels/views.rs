//! Composition of reference transforms, dynamic tile accesses, and their verification.

use pretty_assertions::assert_eq;
use ryft_core::{
    Array, ArrayIrValue, ArrayType, Context, DIMENSION_FROM_SCALAR_OPERATION_NAME, DataType, DimensionError,
    InstructionId, Operation, ProgramError, ReferenceRead, ReferenceRoot, ReferenceView, TypeError,
};
use ryft_kernels::{
    KernelContextExtension, KernelDefinition, KernelError, KernelInitializationError, KernelMemoryError,
    TILE_LOAD_OPERATION_NAME, TILE_STORE_OPERATION_NAME,
};
use ryft_macros::kernel;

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

/// Captures the temporary reference and its runtime index before both are rebound. Inside a staged loop and
/// condition, the selected row first receives a clipped write and then reads through the same view.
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
        for index in [0i32, 1] {
            let coordinate = || context.lift(ArrayIrValue::Array(Array::scalar(index)?));
            let destination = coordinate()?;
            let tile = context.tile_load(&references[1], [4], &[coordinate()?], 0i32)?;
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
