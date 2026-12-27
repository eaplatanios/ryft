//! Symbolic launch extents, cyclic tasks and grouped grids over statically shaped buffers.

use pretty_assertions::assert_eq;
use ryft_macros::kernel;

use core_alias::{
    Add, Array, ArrayIrValue, ArrayType, Context, DataType, DimensionBounds, DimensionError, DimensionValue,
    DimensionVariable, MAX_DIMENSION_EXTENT, ProgramError, ReferenceRead, ReferenceWrite, TypeError, Typed,
};
use kernels_alias::{
    BlockMappingError, BoundaryPolicy, Grid, GridAxis, GridError, KernelCallOperation, KernelDefinition, KernelError,
    KernelInitializationError, KernelParameterAccess, MappingExpression, ParameterWindow,
};

/// Adds each task's index to the element selected by its block mapping, masking the final partial round.
#[kernel(crate = "kernels_alias", grid(task = cyclic(WORKERS, x.shape()[0].div_ceil(WORKERS * CHUNK), CHUNK)))]
fn enumerate<const WORKERS: usize, const CHUNK: usize>(
    #[input(data_type = I32, rank = 1, block = [1], start = [task], boundary = masked)] x: &Array,
    #[output(data_type = I32, shape = [x.shape()[0]], block = [1], index = [task], boundary = masked)] y: &mut Array,
) {
    y.store(x.load_or(0i32) + (task as i32));
}

#[test]
fn test_kernel_cyclic_grid() {
    let x = Array::vector((0i32..13).rev().collect()).unwrap();
    let y = Array::vector(vec![12i32; 13]).unwrap();
    let definition = enumerate::definition::<3, 2>(&x.r#type()).unwrap();
    let grid = Grid::new(vec![
        GridAxis::parallel(3).with_name("task").unwrap(),
        GridAxis::sequential(3).with_name("task.round").unwrap(),
        GridAxis::sequential(2).with_name("task.offset").unwrap(),
    ])
    .unwrap();
    assert_eq!(definition.operation().grid(), &grid);
    for parameter in definition.operation().parameters() {
        assert!(parameter.mapping().has_mixed_radix_tiling(&grid));
        for (coordinates, index) in [([2, 1, 1], 11), ([0, 2, 0], 12), ([0, 2, 1], 13), ([2, 2, 1], 17)] {
            let inputs = coordinates.map(|extent| DimensionValue::constant(extent).unwrap());
            let window = parameter.mapping().evaluate(&inputs, &[13]).unwrap();
            assert_eq!(window.starts(), &[index]);
            assert_eq!(window.requires_mask(), index >= 13);
        }
    }
    definition.verify_with_limit(0).unwrap();
    let restored = KernelDefinition::from_source(definition.to_source().unwrap()).unwrap();
    assert_eq!(restored.semantic_key().unwrap(), definition.semantic_key().unwrap());
    assert_eq!(restored.interpret(vec![x.clone()], 18), Ok(vec![y.clone()]));
    assert_eq!(enumerate::<3, 2, _>(&x), Ok(y));

    let empty = Array::vector(Vec::<i32>::new()).unwrap();
    let definition = enumerate::definition::<3, 2>(&empty.r#type()).unwrap();
    assert_eq!(definition.operation().grid().static_extents(), Some(vec![3, 0, 2]));
    assert_eq!(definition.interpret(vec![empty.clone()], 0), Ok(vec![empty]));
}

#[test]
fn test_kernel_cyclic_grid_validation() {
    /// Two rounds of three workers cover exactly six elements.
    #[kernel(crate = "kernels_alias", grid(task = cyclic(3, 2)))]
    fn fill<const N: usize>(#[output(data_type = I32, shape = [N], block = [1], index = [task])] y: &mut Array) {
        y.store(ones::<i32>([1]));
    }

    assert_eq!(
        fill::definition::<5>().unwrap().verify().map(|_| ()),
        Err(KernelInitializationError::Mapping(BlockMappingError::OutOfBounds {
            axis: 0,
            start: 5,
            limit: 6,
            extent: 5,
        })),
    );
    assert_eq!(
        fill::definition::<7>().unwrap().verify().map(|_| ()),
        Err(KernelInitializationError::IncompleteOutput { parameter: 0 }),
    );

    /// Two parallel workers would write the same element in each round.
    #[kernel(crate = "kernels_alias", grid(task = cyclic(2, 2)))]
    fn overlap(#[output(data_type = I32, shape = [2], block = [1], index = [task / 2])] y: &mut Array) {
        y.store(ones::<i32>([1]));
    }

    assert_eq!(
        overlap::definition().unwrap().verify().map(|_| ()),
        Err(KernelInitializationError::OverlappingWindows { parameter: 0 }),
    );

    /// Adjacent tasks at a chunk boundary are incomparable even on a single worker. The round advances but the offset
    /// goes back to zero, so tasks one and two cannot both write the middle element.
    #[kernel(crate = "kernels_alias", grid(task = cyclic(1, 2, 2)))]
    fn chunk_boundary(#[output(data_type = I32, shape = [3], block = [1], index = [(task + 1) / 2])] y: &mut Array) {
        y.store(ones::<i32>([1]));
    }

    assert_eq!(
        chunk_boundary::definition().unwrap().verify().map(|_| ()),
        Err(KernelInitializationError::OverlappingWindows { parameter: 0 }),
    );
}

#[test]
fn test_kernel_cyclic_grid_batched() {
    /// An omitted chunk size gives one task per worker per round.
    #[kernel(crate = "kernels_alias", grid(task = cyclic(2, 2)))]
    fn unchunked(
        #[input(data_type = I32, rank = 1, block = [1], start = [task], boundary = masked)] x: &Array,
        #[output(data_type = I32, shape = [x.shape()[0]], block = [1], index = [task], boundary = masked)]
        y: &mut Array,
    ) {
        y.store(x.load_or(0i32) + (task as i32));
    }

    let vector = ArrayType::new_static(DataType::I32, [4]);
    let definition = unchunked::definition(&vector).unwrap();
    let key = definition.semantic_key().unwrap();
    assert_eq!(key, enumerate::definition::<2, 1>(&vector).unwrap().semantic_key().unwrap());
    assert_ne!(key, enumerate::definition::<1, 2>(&vector).unwrap().semantic_key().unwrap());
    let batched = definition.batched(2, &[Some(0), Some(0)], 8).unwrap();
    let input = Array::matrix(2, 4, (0i32..8).collect()).unwrap();
    let expected = Array::matrix(2, 4, vec![0i32, 2, 4, 6, 4, 6, 8, 10]).unwrap();
    assert_eq!(batched.interpret(vec![input], 8), Ok(vec![expected]));
}

#[test]
fn test_kernel_cyclic_grid_prefetch() {
    /// Ordinary axes on both sides of the cyclic axis keep their original logical coordinates.
    #[kernel(crate = "kernels_alias", grid(row = symbolic(rows), task = cyclic(2, 1, 2), column = 2))]
    fn shift(
        #[prefetch(data_type = I32)] offset: &Array,
        #[inout(data_type = I32, rank = 2, block = [1, 1], index = [row, task * 2 + column + offset])] x: &mut Array,
    ) {
        x.store(x.load() + (row as i32) + (task as i32) + (column as i32));
    }

    let x = Array::matrix(2, 9, vec![0i32; 18]).unwrap();
    let offset = Array::scalar(1i32).unwrap();
    let rows = DimensionVariable::new("rows", DimensionBounds::non_negative(Some(3)).unwrap());
    let definition = shift::definition(&offset.r#type(), &x.r#type(), &rows).unwrap();
    let definition = definition.specialize_grid(&[2, 2, 1, 2, 2]).unwrap().specialize_prefetch(&[offset]).unwrap();
    let expected = Array::matrix(2, 9, vec![0i32, 0, 1, 1, 2, 2, 3, 3, 4, 0, 1, 2, 2, 3, 3, 4, 4, 5]).unwrap();
    assert_eq!(definition.interpret(vec![x], 16), Ok(vec![expected]));
}

/// Consecutive programs select different rows of the same column and source. The input and output mappings use
/// different orders for columns and sources.
#[kernel(crate = "kernels_alias", grid(row = grouped(2 * ROWS, GROUP), column = 2, source = 2))]
fn grouped_rows<const ROWS: usize, const GROUP: usize>(
    #[input(data_type = I32, rank = 2, block = [1, 1], start = [row, source * 2 + column])] x: &Array,
    #[output(data_type = I32, shape = [2 * ROWS, 4], block = [1, 1], index = [row, column * 2 + source])] y: &mut Array,
) {
    y.store(x.load() + (row as i32) * 100 + (column as i32) * 10 + (source as i32));
}

#[test]
fn test_kernel_grouped_grid() {
    let input = Array::matrix(6, 4, (0i32..24).collect()).unwrap();
    let definition = grouped_rows::definition::<3, 3>(&input.r#type()).unwrap();
    let grid = Grid::new(vec![
        GridAxis::parallel(2).with_name("row").unwrap(),
        GridAxis::parallel(2).with_name("column").unwrap(),
        GridAxis::parallel(2).with_name("source").unwrap(),
        GridAxis::parallel(3).with_name("row.offset").unwrap(),
    ])
    .unwrap();
    assert_eq!(definition.operation().grid(), &grid);
    let parameters = definition.operation().parameters();
    for outer in 0..2 {
        for offset in 0..3 {
            let coordinates = [outer, 1, 0, offset].map(|extent| DimensionValue::constant(extent).unwrap());
            let row = outer * 3 + offset;
            assert_eq!(parameters[0].mapping().evaluate(&coordinates, &[6, 4]).unwrap().starts(), &[row, 1]);
            assert_eq!(parameters[1].mapping().evaluate(&coordinates, &[6, 4]).unwrap().starts(), &[row, 2]);
        }
    }
    definition.verify_with_limit(0).unwrap();
    let expected = (0i32..6).flat_map(|row| [0, 3, 11, 14].map(|value| 104 * row + value)).collect();
    let expected = Array::matrix(6, 4, expected).unwrap();
    let restored = KernelDefinition::from_source(definition.to_source().unwrap()).unwrap();
    assert_eq!(restored.semantic_key().unwrap(), definition.semantic_key().unwrap());
    assert_eq!(restored.interpret(vec![input.clone()], 24), Ok(vec![expected.clone()]));
    let plain = grouped_rows::definition::<3, 1>(&input.r#type()).unwrap();
    assert_eq!(plain.operation().grid().static_extents(), Some(vec![6, 2, 2]));
    assert_ne!(plain.semantic_key().unwrap(), definition.semantic_key().unwrap());
    assert_eq!(grouped_rows::<3, 1, _>(&input), Ok(expected));

    let empty = Array::matrix(0, 4, Vec::<i32>::new()).unwrap();
    let definition = grouped_rows::definition::<0, 3>(&empty.r#type()).unwrap();
    assert_eq!(definition.operation().grid().static_extents(), Some(vec![0, 2, 2, 3]));
    assert_eq!(definition.interpret(vec![empty.clone()], 0), Ok(vec![empty]));
}

#[test]
fn test_kernel_grouped_grid_composition() {
    /// Cyclic tasks expand in place. Both group offsets follow all the other physical axes.
    #[kernel(crate = "kernels_alias", grid(row = grouped(6, 3), task = cyclic(2, 1), col = parallel(grouped(4, 2))))]
    fn fill(#[output(data_type = I32, shape = [6, 8], block = [1, 1], index = [row, task * 4 + col])] y: &mut Array) {
        y.store(zeros::<i32>([1, 1]) + (row as i32) * 8 + (task as i32) * 4 + (col as i32));
    }

    let definition = fill::definition().unwrap();
    assert_eq!(definition.operation().grid().static_extents(), Some(vec![2, 2, 1, 2, 3, 2]));
    assert_eq!(definition.interpret(vec![], 48), Ok(vec![Array::matrix(6, 8, (0i32..48).collect()).unwrap()]));
}

#[test]
fn test_kernel_prefetched_grid() {
    /// Updates a prefix. The length is the third argument but the second prefetched scalar.
    #[kernel(crate = "kernels_alias", grid(i = prefetch(count, state.shape()[0])))]
    fn shift(
        #[prefetch(data_type = I32)] offset: &Array,
        #[inout(data_type = I32, rank = 1, block = [1], index = [i])] state: &mut Array,
        #[prefetch(data_type = U32)] count: &Array,
    ) {
        state.store(state.load() + offset);
    }

    let state = Array::vector(vec![1i32, 2, 3]).unwrap();
    let offset = Array::scalar(10i32).unwrap();
    let scalar = ArrayType::scalar(DataType::U32);
    let generated = shift::definition(&offset.r#type(), &state.r#type(), &scalar).unwrap();
    let bounds = DimensionBounds::non_negative(Some(4)).unwrap();
    let count = DimensionVariable::new("count", bounds);
    let grid = Grid::new(vec![GridAxis::parallel(count).with_name("i").unwrap().with_prefetch(1)]).unwrap();
    let window = ParameterWindow::BlockIndices {
        block_shape: vec![1],
        boundary: BoundaryPolicy::InBounds,
        indices: vec![MappingExpression::GridCoordinate(0)],
    };
    let operation = KernelCallOperation::from_windows(
        grid,
        vec![(state.r#type().into_owned(), KernelParameterAccess::ReadWrite, window)],
        vec![offset.r#type().into_owned(), scalar],
    )
    .unwrap();
    let explicit: KernelDefinition = KernelDefinition::trace_with_prefetch(operation, |(references, _, values)| {
        references[0].write(&references[0].read()?.add(&values[0])?)
    })
    .unwrap();
    assert_eq!(generated.semantic_key().unwrap(), explicit.semantic_key().unwrap());

    for (length, values) in [(0u32, [1i32, 2, 3]), (2, [11, 12, 3]), (3, [11, 12, 13])] {
        let count = Array::scalar(length).unwrap();
        let expected = Array::vector(values.to_vec()).unwrap();
        assert_eq!(shift(&offset, &state, &count), Ok(expected.clone()));
        assert_eq!(explicit.interpret(vec![state.clone(), offset.clone(), count], 3), Ok(vec![expected]));
    }
    assert_eq!(
        generated.specialize_prefetch(&[offset, Array::scalar(4u32).unwrap()]).unwrap_err(),
        KernelError::Grid(GridError::Dimension(DimensionError::BindingOutOfBounds {
            variable: "count".to_owned(),
            value: 4,
            bounds,
        })),
    );
}

#[test]
fn test_kernel_prefetched_grid_bounds() {
    /// Repeats the update at most `LIMIT` times.
    #[kernel(crate = "kernels_alias", grid(i = sequential(prefetch(count, LIMIT))))]
    fn repeat<const LIMIT: usize>(
        #[inout(data_type = I32, rank = 0)] state: &mut Array,
        #[prefetch(data_type = I32)] count: &Array,
    ) {
        state.store(state.load() + 1);
    }

    let state = Array::scalar(3i32).unwrap();
    assert_eq!(repeat::<0, _>(&state, &Array::scalar(0i32).unwrap()), Ok(state.clone()));
    assert_eq!(repeat::<2, _>(&state, &Array::scalar(2i32).unwrap()), Ok(Array::scalar(5i32).unwrap()));
    let scalar = ArrayType::scalar(DataType::I32);
    assert_eq!(
        repeat::definition::<{ usize::MAX }>(&scalar, &scalar).unwrap_err(),
        KernelError::Type(TypeError::invalid(format!(
            "kernel shape metadata arithmetic `{} + 1` overflows",
            usize::MAX
        ))),
    );
}

/// Increments each selected cell once per sequential step. The row and step axes have the same extent but independent
/// coordinates. The column axis takes a second extent.
#[kernel(
    crate = "kernels_alias",
    grid(row = symbolic(rows), step = sequential(symbolic(r#rows)), column = parallel(symbolic(columns))),
)]
fn update(#[inout(data_type = I32, rank = 2, block = [1, 1], index = [row, column])] state: &mut Array) {
    state.store(state.load() + 1i32);
}

#[test]
fn test_kernel_symbolic_grid() {
    let matrix = ArrayType::new_static(DataType::I32, [3, 3]);
    let bounds = DimensionBounds::non_negative(Some(4)).unwrap();
    let rows = DimensionVariable::new("size", bounds);
    let columns = DimensionVariable::new("size", bounds);
    let generated = update::definition(&matrix, &rows, &columns).unwrap();

    // Equal display names do not identify variables. Reusing the rows argument does.
    let grid = Grid::new(vec![
        GridAxis::parallel(rows.clone()).with_name("row").unwrap(),
        GridAxis::sequential(rows.clone()).with_name("step").unwrap(),
        GridAxis::parallel(columns.clone()).with_name("column").unwrap(),
    ])
    .unwrap();
    assert_eq!(generated.operation().grid(), &grid);
    let window = ParameterWindow::BlockIndices {
        block_shape: vec![1, 1],
        boundary: BoundaryPolicy::InBounds,
        indices: vec![MappingExpression::GridCoordinate(0), MappingExpression::GridCoordinate(2)],
    };
    let operation = KernelCallOperation::from_windows(
        grid.clone(),
        vec![(matrix.clone(), KernelParameterAccess::ReadWrite, window)],
        vec![],
    )
    .unwrap();
    let explicit: KernelDefinition = KernelDefinition::trace(operation, |(references, _)| {
        let value = references[0].read()?;
        let one = value.context().lift(ArrayIrValue::Array(Array::scalar(1i32)?))?;
        references[0].write(&value.add(&one)?)
    })
    .unwrap();
    assert_eq!(generated.body().to_string(), explicit.body().to_string());
    let key = generated.semantic_key().unwrap();
    assert_eq!(explicit.semantic_key().unwrap(), key);
    let other = DimensionVariable::new("width", bounds);
    assert_eq!(update::definition(&matrix, &rows, &other).unwrap().semantic_key().unwrap(), key);
    assert_ne!(update::definition(&matrix, &rows, &rows).unwrap().semantic_key().unwrap(), key);
    let restored = KernelDefinition::from_source(generated.to_source().unwrap()).unwrap();
    assert_eq!(restored.semantic_key().unwrap(), key);

    let input = Array::matrix(3, 3, (0i32..9).collect()).unwrap();
    let error = KernelInitializationError::UnsupportedLaunch { boundary: "grid extents" };
    assert_eq!(generated.verify().map(|_| ()), Err(error.clone()));
    assert_eq!(generated.interpret(vec![input.clone()], 4), Err(ProgramError::custom(error)));

    // Specialization retains the traced body. The two active rows get two increments in just the first column.
    let extents = [2, 2, 1];
    let specialized = generated.specialize_grid(&extents).unwrap();
    assert_eq!(specialized.operation().grid(), &grid.specialize(&extents).unwrap());
    assert_eq!(
        specialized.body().entry_region().content_identity(),
        generated.body().entry_region().content_identity()
    );
    let specialized_key = specialized.semantic_key().unwrap();
    assert_ne!(specialized_key, key);
    assert_eq!(explicit.specialize_grid(&extents).unwrap().semantic_key().unwrap(), specialized_key);
    assert_eq!(restored.specialize_grid(&extents).unwrap().semantic_key().unwrap(), specialized_key);
    specialized.verify().unwrap();
    let expected = Array::matrix(3, 3, vec![2i32, 1, 2, 5, 4, 5, 6, 7, 8]).unwrap();
    assert_eq!(specialized.interpret(vec![input.clone()], 4), Ok(vec![expected]));
    let empty = generated.specialize_grid(&[0, 0, 1]).unwrap();
    empty.verify().unwrap();
    assert_eq!(empty.interpret(vec![input.clone()], 0), Ok(vec![input]));
}

#[test]
fn test_kernel_symbolic_grid_validation() {
    let matrix = ArrayType::new_static(DataType::I32, [3, 3]);
    let unbounded = DimensionVariable::new("rows", DimensionBounds::unbounded());
    let bounds = DimensionBounds::non_negative(Some(4)).unwrap();
    let rows = DimensionVariable::new("rows", bounds);
    let columns = DimensionVariable::new("columns", bounds);
    assert_eq!(
        update::definition(&matrix, &unbounded, &columns).unwrap_err(),
        KernelError::Grid(GridError::Dimension(DimensionError::Unbounded { dimension: "rows".to_owned() })),
    );

    let definition = update::definition(&matrix, &rows, &columns).unwrap();
    assert_eq!(
        definition.specialize_grid(&[1, 1]).unwrap_err(),
        KernelError::Grid(GridError::RankMismatch { expected: 3, actual: 2 }),
    );
    assert_eq!(
        definition.specialize_grid(&[1, 1, 1, 1]).unwrap_err(),
        KernelError::Grid(GridError::RankMismatch { expected: 3, actual: 4 }),
    );
    assert_eq!(
        definition.specialize_grid(&[1, 1, 4]).unwrap_err(),
        KernelError::Grid(GridError::Dimension(DimensionError::BindingOutOfBounds {
            variable: "columns".to_owned(),
            value: 4,
            bounds,
        })),
    );
    let mismatch = KernelError::Grid(GridError::Dimension(DimensionError::InputDimensionMismatch {
        dimension: "rows".to_owned(),
        expected: 1,
        actual: 2,
    }));
    assert_eq!(definition.specialize_grid(&[1, 2, 1]).unwrap_err(), mismatch);
    let restored = KernelDefinition::from_source(definition.to_source().unwrap()).unwrap();
    assert_eq!(restored.specialize_grid(&[1, 2, 1]).unwrap_err(), mismatch);
    let shared = update::definition(&matrix, &rows, &rows).unwrap();
    assert_eq!(shared.specialize_grid(&[1, 1, 2]).unwrap_err(), mismatch);

    let width = MAX_DIMENSION_EXTENT / 2;
    let wide = DimensionVariable::new("width", DimensionBounds::non_negative(Some(width + 1)).unwrap());
    let definition = update::definition(&matrix, &wide, &columns).unwrap();
    assert_eq!(
        definition.specialize_grid(&[width, width, 0]).unwrap_err(),
        KernelError::Grid(GridError::ProgramCountOverflow)
    );
}

#[test]
fn test_kernel_symbolic_grid_prefetch() {
    /// Selects the starting position with a prefetched scalar and the number of positions with the grid.
    #[kernel(crate = "kernels_alias", grid(i = symbolic(count), j = 1))]
    fn shift(
        #[prefetch(data_type = I32)] offset: &Array,
        #[inout(data_type = I32, rank = 1, block = [1], index = [i + offset])] state: &mut Array,
    ) {
        state.store(state.load() + offset);
    }

    let input = Array::vector(vec![1i32, 2, 3, 4]).unwrap();
    let offset = Array::scalar(1i32).unwrap();
    let count = DimensionVariable::new("count", DimensionBounds::non_negative(Some(4)).unwrap());
    let definition = shift::definition(&offset.r#type(), &input.r#type(), &count).unwrap();
    assert_eq!(
        definition.specialize_grid(&[2, 2]).unwrap_err(),
        KernelError::Grid(GridError::ExtentMismatch { axis: 1, expected: 1, actual: 2 }),
    );
    let concrete = definition.specialize_grid(&[2, 1]).unwrap();
    let error = KernelInitializationError::UnsupportedLaunch { boundary: "unspecialized scalar prefetch" };
    assert_eq!(concrete.verify().map(|_| ()), Err(error));
    let specialized = concrete.specialize_prefetch(&[offset]).unwrap();
    specialized.verify().unwrap();
    assert_eq!(specialized.interpret(vec![input], 2), Ok(vec![Array::vector(vec![1i32, 3, 4, 4]).unwrap()]));
}

#[test]
fn test_kernel_symbolic_grid_output_coverage() {
    /// All elements of a write-only output must be initialized by the concrete launch.
    #[kernel(crate = "kernels_alias", grid(i = symbolic(count)))]
    fn fill<const LENGTH: usize>(
        #[output(data_type = I32, shape = [LENGTH], block = [1], index = [i])] output: &mut Array,
    ) {
        output.store(ones::<i32>([1]));
    }

    let count = DimensionVariable::new("count", DimensionBounds::non_negative(Some(4)).unwrap());
    let definition = fill::definition::<3>(&count).unwrap();
    let incomplete = definition.specialize_grid(&[2]).unwrap();
    let error = KernelInitializationError::IncompleteOutput { parameter: 0 };
    assert_eq!(incomplete.verify().map(|_| ()), Err(error.clone()));
    assert_eq!(incomplete.interpret(vec![], 2), Err(ProgramError::custom(error)));
    let complete = definition.specialize_grid(&[3]).unwrap();
    complete.verify().unwrap();
    assert_eq!(complete.interpret(vec![], 3), Ok(vec![Array::vector(vec![1i32; 3]).unwrap()]));
}
