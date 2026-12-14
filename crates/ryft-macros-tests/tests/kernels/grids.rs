//! Symbolic launch extents over statically shaped buffers.

use pretty_assertions::assert_eq;
use ryft_macros::kernel;

use core_alias::{
    Add, Array, ArrayIrValue, ArrayType, Context, DataType, DimensionBounds, DimensionError, DimensionVariable,
    MAX_DIMENSION_EXTENT, ProgramError, ReferenceRead, ReferenceWrite, Typed,
};
use kernels_alias::{
    BoundaryPolicy, Grid, GridAxis, GridError, KernelCallOperation, KernelDefinition, KernelError,
    KernelInitializationError, KernelParameterAccess, MappingExpression, ParameterWindow,
};

/// Increments each selected cell once per sequential step. The row and step axes have the same extent but
/// independent coordinates. The column axis takes a second extent.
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
