//! Connects the portable definitions with the PTX kernels that schedule them.
//!
//! The PTX kernels decide when and where each part of the computation runs. What they compute comes from a
//! [`VerifiedKernel`](ryft::kernels::VerifiedKernel), which can be the result of automatic differentiation:
//!
//! ```text
//!                      ┌──▶ products, windows, layouts, loop ──▶ compared with the tables of the schedule
//!  VerifiedKernel ─────┤
//!                      └──▶ formulas, constants, mask ─────────▶ bindings ──▶ schedule of the PTX kernel
//! ```
//!
//! The bindings start at the stores of the definition and follow the data. They do not use the names or the order of
//! instructions. A missing or ambiguous match, a different index and an instruction without a role in the schedule are
//! errors. So is every attribute of an operation, a parameter or a type that the bindings do not interpret, unless it
//! has its default value. Nothing falls back to the handwritten formulas.
//!
//! The backward pass adds to accumulators, and its bindings prove what each cluster adds and where, but not the
//! initial values. The result is the gradient if every accumulator starts at zero. The preprocess kernel clears the
//! one of the queries, and the zero kernel clears those of the keys and values.
//!
//! The bindings ignore these attributes, because they have no effect on the result:
//!
//!   - The number of pipeline stages of the loop is a hint, and the element type for cotangents of a product only
//!     matters for another differentiation.
//!   - The padding of a tile, the boundary policies of tiles and parameters, and the bounds checks of tiles and of
//!     dimensions that come from scalars have no effect inside an array. The bindings prove that every window lies
//!     inside its array and that every index fits its type.
//!   - The names of grid axes and dimensions, and the provenance of instructions, only describe the definition.
//!
//! The results may round differently from the definition. Exponentials and logarithms use base two and share a
//! rounding with sums (see [`ElementwiseArithmetic`](ryft::cuda::kernels::ptx::ElementwiseArithmetic)), the reciprocal
//! of a row sum is approximate, and sums over a row or over several products use the order of the PTX kernel.
//! A polynomial replaces some of the exponentials only if the caller asks for it (see [`Exponentials`]).
//! The normalizers, the probabilities and all products must be finite, since a hidden score only then has a
//! probability of zero.

mod backward;
mod conversion;
mod forward;
mod statistics;

pub(super) use backward::BackwardBindings;
pub(super) use conversion::ConversionBindings;
pub(super) use forward::{Exponentials, ForwardBindings};
pub(super) use statistics::StatisticsBindings;

use ryft::cuda::kernels::ptx::Elementwise;
use ryft::kernels::{KernelOperation, KernelParameterAccess};
use ryft::{
    ArrayIrOperation, ArrayOperation, ArrayType, ComparisonDirection, DataType, DotDimensionNumbers, DotOperation,
    InstructionId, ReduceOperation, ReductionKind, Typed, ValueId,
};

use super::dataflow::{Affine, Dataflow, Result, mismatch, one};
use super::workload::{Array, CHANNELS, Workload};

/// Axes of a source with the shape of the result of a formula.
const MATRIX_AXES: [Option<usize>; 2] = [Some(0), Some(1)];

/// Window of an array that each visit reads or that the cluster updates.
#[derive(Copy, Clone, Debug)]
struct Window {
    /// Array.
    array: Array,

    /// Position of the first element in row-major order.
    start: Affine,

    /// First column.
    column: Affine,

    /// Largest column at which a complete block can start.
    last_column: i64,
}

impl Window {
    /// Covers a load or a reduction and the computation of its position. The block must have the given shape, and its
    /// parameter must have the role of `array`.
    ///
    /// The position is relative to the window of the parameter. [`validate_window`] shows that this window is the
    /// whole array. The callers show that the block lies inside it, so its padding and its boundary have no effect.
    fn new(
        flow: &mut Dataflow,
        id: InstructionId,
        block: [u32; 2],
        array: Array,
        parameters: &[Array],
    ) -> Result<Self> {
        let (shape, transforms) = match flow.instruction(id).operation() {
            KernelOperation::TileLoad(load) => (load.block_shape(), load.transforms()),
            KernelOperation::TileStore(store) if store.is_reduction() => (store.block_shape(), store.transforms()),
            _ => return Err(flow.unsupported(id, "a load or a reduction of a tile")),
        };

        let parameter = flow.parameter(flow.input(id, 0));
        let parameter = parameter.filter(|parameter| parameters[*parameter] == array);
        let (Some(parameter), true, true) =
            (parameter, transforms.is_empty(), shape == block.map(|extent| extent as usize))
        else {
            return Err(flow.unsupported(id, format!("blocks of {} by {} in {:?}", block[0], block[1], array)));
        };

        flow.claim(id)?;

        let [row, column] = [1, 2].map(|position| flow.affine(flow.input(id, position)));
        let (row, column) = (row?, column?);
        let columns = flow.parameters()[parameter].r#type().static_dimensions().unwrap()[1] as i64;
        Ok(Self { array, start: row * columns + column, column, last_column: columns - i64::from(block[1]) })
    }
}

/// Covers the loads of matrices, whose rows and columns have to be in the order of the parameters. A matrix without a
/// block is the complete window of its parameter. The others change with the visit, and their windows are returned.
fn matrix_windows(
    flow: &mut Dataflow,
    parameters: &[Array],
    matrices: &[(Array, ValueId, Option<[u32; 2]>)],
) -> Result<Vec<Window>> {
    let mut windows = Vec::new();
    for (array, value, block) in matrices {
        let (rows, order) = flow.arrangement(*value)?;
        let load = flow.producer(rows).filter(|_| order.is_sorted());
        let load = load.ok_or_else(|| mismatch("matrix", format!("{array:?} in the order of its parameter")))?;
        match (block, flow.read(rows)) {
            (None, Some(parameter)) if parameters[parameter] == *array => flow.claim(load)?,
            (Some(block), None) => windows.push(Window::new(flow, load, *block, *array, parameters)?),
            _ => return Err(flow.unsupported(load, format!("the matrix {array:?}"))),
        }
    }

    Ok(windows)
}

/// Covers the only store to the complete window of an output. Returns the stored value before changes of its layout,
/// and the position in it of each element of the window.
fn written(flow: &mut Dataflow, parameters: &[Array], array: Array) -> Result<(ValueId, Vec<u32>)> {
    let is_write = |operation: &KernelOperation| {
        let KernelOperation::Portable(ArrayIrOperation::ReferenceWrite(write)) = operation else { return false };
        write.transforms().is_empty()
    };

    let writes = flow
        .instructions(flow.entry(), is_write)
        .into_iter()
        .filter(|write| flow.parameter(flow.input(*write, 0)).is_some_and(|parameter| parameters[parameter] == array));
    let write = one(writes, "store of an output")?;
    flow.claim(write)?;
    flow.arrangement(flow.input(write, 1))
}

/// Returns the direction of a comparison of arrays.
fn comparison(flow: &Dataflow, id: InstructionId) -> Option<ComparisonDirection> {
    match flow.array_operation(id) {
        Some(ArrayOperation::Compare(comparison)) => Some(comparison.direction()),
        _ => None,
    }
}

/// Covers the broadcast of a vector along one axis of a comparison of `U32` matrices, and returns its elements.
/// `shape` is the shape of the matrices.
fn compared(
    flow: &mut Dataflow,
    comparison: InstructionId,
    position: usize,
    axis: usize,
    shape: [u32; 2],
) -> Result<Affine> {
    let broadcast = flow.producer(flow.input(comparison, position)).filter(|id| match flow.array_operation(*id) {
        Some(ArrayOperation::Broadcast(broadcast)) => broadcast.output_axes() == [axis],
        _ => false,
    });

    let broadcast = broadcast.ok_or_else(|| flow.unsupported(comparison, "a key and a query for each score"))?;
    let extents = shape.map(|extent| extent as usize);
    if flow.shape(flow.output(broadcast)) != Some((DataType::U32, extents.to_vec()))
        || flow.shape(flow.input(broadcast, 0)) != Some((DataType::U32, vec![extents[axis]]))
    {
        return Err(flow.unsupported(broadcast, format!("one `U32` element for each of {} positions", extents[axis])));
    }
    flow.cover(broadcast);
    flow.affine(flow.input(broadcast, 0))
}

/// Covers a reduction over the columns of each row, and returns the `F32` matrix. The result can keep the reduced
/// dimension, but the rows have to stay in their order.
fn reduced(flow: &mut Dataflow, value: ValueId, kind: ReductionKind) -> Result<ValueId> {
    let (value, order) = flow.arrangement(value)?;
    let id = flow.producer(value).ok_or_else(|| mismatch("statistic", "a reduction"))?;
    if !order.is_sorted() {
        return Err(flow.unsupported(id, "a reduction whose results stay in the order of the rows"));
    }

    let matrix = flow.input(id, 0);
    match flow.array_operation(id) {
        Some(ArrayOperation::Reduce(reduction))
            if *reduction == ReduceOperation::new(vec![1], kind)
                && flow.shape(matrix).is_some_and(|(data_type, _)| data_type == DataType::F32) =>
        {
            flow.claim(id)?;
            Ok(matrix)
        }
        _ => Err(flow.unsupported(id, format!("a reduction with {kind:?} over the columns of each row"))),
    }
}

/// Returns whether each element of a result is the element of a source at the same position.
fn is_source(formula: &Elementwise, source: usize) -> bool {
    formula.identity() == Some(source) && formula.axes(source) == MATRIX_AXES
}

/// Returns whether an instruction is a matrix product.
fn is_product(flow: &Dataflow, id: InstructionId) -> bool {
    matches!(flow.array_operation(id), Some(ArrayOperation::Dot(_)))
}

/// Covers the instructions of formulas.
fn cover(flow: &mut Dataflow, formulas: &[&Elementwise]) {
    formulas.iter().flat_map(|formula| formula.instructions()).for_each(|id| flow.cover(id));
}

/// Checks that a product sums over the given axes of two `BF16` matrices with the given shapes, and rounds in `F32`.
fn validate_product(flow: &Dataflow, id: InstructionId, shapes: [[u32; 2]; 2], contracted: [usize; 2]) -> Result<()> {
    let Some(ArrayOperation::Dot(dot)) = flow.array_operation(id) else {
        return Err(flow.unsupported(id, "a matrix product"));
    };

    let [left, right] = contracted.map(|axis| vec![axis]);
    let expected = DotOperation::new(DotDimensionNumbers::new(left, right, vec![], vec![]))
        .with_accumulation_type(DataType::F32)
        .with_cotangent_type(dot.cotangent_type());
    let has_shape = |value, data_type, shape: [u32; 2]| {
        flow.shape(value) == Some((data_type, shape.map(|extent| extent as usize).to_vec()))
    };

    if *dot != expected
        || ![0, 1].into_iter().all(|side| has_shape(flow.input(id, side), DataType::BF16, shapes[side]))
        || !has_shape(flow.output(id), DataType::F32, [0, 1].map(|side| shapes[side][1 - contracted[side]]))
    {
        let capability = format!("the sum over the axes {contracted:?} of `BF16` matrices of the shapes {shapes:?}");
        return Err(flow.unsupported(id, capability));
    }
    Ok(())
}

/// Returns the extents of an array in a definition, which has two dimensions. Accumulators have one row for each row
/// of their tiles, and the other arrays have one for each entry of their first dimension.
fn matrix(workload: &Workload, array: Array) -> [usize; 2] {
    let shape = workload.shape(array).into_iter().map(|extent| extent as usize).collect::<Vec<_>>();
    let elements = shape.iter().product::<usize>();
    let rows = match array {
        Array::QueryAccumulator | Array::KeyAccumulator | Array::ValueAccumulator => elements / CHANNELS as usize,
        _ => shape[0],
    };

    [rows, elements / rows]
}

/// Checks that the grid and the parameters of a definition have the extents and types of a workload. The definition
/// reads the first `inputs` parameters, and has the given access to the others.
fn validate_signature(
    flow: &Dataflow,
    workload: &Workload,
    grid: &[u32],
    parameters: &[Array],
    inputs: usize,
    access: KernelParameterAccess,
) -> Result<()> {
    if !flow.grid().into_iter().eq(grid.iter().map(|extent| *extent as usize)) {
        return Err(mismatch("grid", format!("the extents {grid:?}")));
    }

    if flow.parameters().len() != parameters.len() {
        return Err(mismatch("parameters", format!("{} arrays", parameters.len())));
    }

    for (index, (parameter, array)) in flow.parameters().iter().zip(parameters).enumerate() {
        let extents = matrix(workload, *array);
        let is_half = workload.size_bytes(*array) == 2 * extents[0] * extents[1];
        let r#type = ArrayType::new_static(if is_half { DataType::BF16 } else { DataType::F32 }, extents);
        if *parameter.r#type() != r#type {
            return Err(mismatch("parameters", format!("the type {type} of {array:?}")));
        }

        let access = if index < inputs { KernelParameterAccess::ReadOnly } else { access };
        if parameter.access() != access {
            return Err(mismatch("parameters", format!("the access {access} to {array:?}")));
        }
    }

    Ok(())
}

/// Checks the window that a parameter has at a point of the grid. `tile` is the first element and the shape of a
/// window, or [`None`] for the whole array.
fn validate_window(
    flow: &Dataflow,
    workload: &Workload,
    parameter: usize,
    array: Array,
    coordinates: &[i64],
    tile: Option<([u32; 2], [u32; 2])>,
) -> Result<()> {
    let window = flow.window(parameter, coordinates)?;
    let (start, extents) = match tile {
        Some((start, extents)) => (start.map(|start| start as usize), extents.map(|extent| extent as usize)),
        None => ([0; 2], matrix(workload, array)),
    };

    // The valid part of a window is smaller than its block if the window crosses the end of the array.
    let block = flow.parameters()[parameter].mapping().block_shape();
    if window.starts() != start || block != extents || window.valid_shape() != extents {
        let part = if tile.is_some() { "the rows of the tile in" } else { "the whole array" };
        return Err(mismatch("window", format!("{part} {array:?}")));
    }

    Ok(())
}

/// Returns the operation and the missing capability of an error.
#[cfg(test)]
fn describe(error: ryft::kernels::KernelCompilationError<ryft::cuda::kernels::ptx::Error>) -> (String, String) {
    let ryft::kernels::KernelCompilationError::Unsupported { operation, capability, .. } = error else {
        panic!("{error}")
    };

    (operation.to_string(), capability.to_string())
}

#[cfg(test)]
mod tests {
    use super::super::definitions::{self, Derivation, STATISTICS_PARAMETERS};
    use super::*;

    #[test]
    fn test_matrix() {
        let workload = Workload::new(512, 8, 2, CHANNELS).unwrap();
        assert_eq!(matrix(&workload, Array::Query), [512, 1024]);
        assert_eq!(matrix(&workload, Array::RowSum), [4, 1024]);
        assert_eq!(matrix(&workload, Array::KeyAccumulator), [1024, 128]);
    }

    #[test]
    fn test_validate_signature() {
        let workload = Workload::new(512, 8, 2, CHANNELS).unwrap();
        let definition = definitions::statistics(&workload, Derivation::Explicit).unwrap();
        let flow = Dataflow::new(definition.verify().unwrap()).unwrap();
        let validate = |grid: &[u32], parameters: &[Array], inputs, access| {
            validate_signature(&flow, &workload, grid, parameters, inputs, access).map_err(describe)
        };
        let (read, write) = (KernelParameterAccess::ReadOnly, KernelParameterAccess::WriteOnly);
        assert_eq!(validate(&[4, 8], &STATISTICS_PARAMETERS, 3, write), Ok(()));

        let mut exchanged = STATISTICS_PARAMETERS;
        exchanged.swap(1, 2);
        for (result, operation, capability) in [
            (validate(&[8, 4], &STATISTICS_PARAMETERS, 3, write), "grid", "the extents [8, 4]"),
            (validate(&[4, 8], &STATISTICS_PARAMETERS[1..], 3, write), "parameters", "5 arrays"),
            (validate(&[4, 8], &exchanged, 3, write), "parameters", "the type f32[8, 512] of LogNormalizer"),
            (
                validate(&[4, 8], &STATISTICS_PARAMETERS, 3, KernelParameterAccess::ReadWrite),
                "parameters",
                "the access read-write to OutputCotangent",
            ),
            (
                validate(&[4, 8], &STATISTICS_PARAMETERS, 4, read),
                "parameters",
                "the access read-only to OutputCotangent",
            ),
        ] {
            assert_eq!(result, Err((operation.to_string(), capability.to_string())));
        }
    }
}
