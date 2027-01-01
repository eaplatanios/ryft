//! Matrix views and products in explicit GPU kernels.

use ryft_core::{
    Array, ArrayIrType, ArrayIrValue, ArrayMemberType, DataType, DimensionValue, NamedAxes, ProgramError,
    ReferenceMemberType, ReferenceRead, ReferenceWrite, Reshape, StagingContext, Tracer, Transpose, TypeError, Typed,
};
use ryft_kernels::{KernelContextExtension, KernelOperation};

use crate::kernels::gpu::{GpuOperation, TmemOperation};

/// A matrix borrowed from a kernel reference. Forming a view stages no memory access. Each [load](Self::load) observes
/// the reference at that point in the trace. The same view can therefore serve successive copies into a shared slot,
/// once the kernel has waited for each copy.
///
/// The layout describes the bytes in the selected window. A load restores the logical matrix before applying any
/// [transpose](Self::transpose). A [store](Self::store) performs the inverse steps.
///
/// ```text
/// parameter or scratch ─▶ tile or panel ─▶ restore cells or swizzle ─▶ transpose ─▶ product
///                         └─────────────── each step is optional ───────────────┘
/// ```
///
/// On Hopper, [`Self::wgmma`] starts from zero or from a supplied accumulator. After tracing, use
/// [`Schedule::with_wgmma`](crate::kernels::gpu::scheduling::Schedule::with_wgmma) to group instructions and choose
/// where the warpgroup waits.
///
/// For a Blackwell product, pass the views to [`TmemOperation::issue`] with the destination and any scale or metadata
/// allocations. The compiler checks whether a product can read a tile directly or needs a separate packing buffer.
pub struct MatrixRef<'o, C: StagingContext> {
    /// Rank-2 reference with a static shape that holds the matrix. For tensor memory, this is the allocation itself.
    reference: &'o Tracer<C>,

    /// Physical rows and columns of the selected window, in elements. Neither the layout nor a transpose changes them.
    shape: [usize; 2],

    /// Part of the reference that the view covers, which also determines the operations that access it.
    storage: Storage<C>,

    /// Order of the elements in the selected window. Loads undo it and stores apply it.
    layout: Layout,

    /// Whether the logical matrix is the transpose of the matrix that the layout describes.
    transposed: bool,
}

impl<'o, C> MatrixRef<'o, C>
where
    C: NamedAxes
        + StagingContext<Type = ArrayIrType, Constant = ArrayIrValue<Array>, Operation = KernelOperation<GpuOperation>>,
{
    /// Views a whole parameter or scratch matrix in ordinary row order. For tensor memory use [`Self::tmem`].
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] unless the reference holds a statically shaped matrix.
    pub fn new(reference: &'o Tracer<C>) -> Result<Self, ProgramError> {
        let r#type = reference.r#type();
        let Some(shape) = r#type.referent().and_then(|array| array.static_shape()) else {
            return Err(TypeError::invalid("a matrix view requires a statically shaped reference").into());
        };

        let &[rows, columns] = shape.dimensions() else {
            return Err(TypeError::invalid("a matrix view requires a rank-2 reference").into());
        };

        Ok(Self { reference, shape: [rows, columns], storage: Storage::Whole, layout: Layout::Rows, transposed: false })
    }

    /// Selects one physical tile. Each index counts whole tiles along its axis, before any layout changes.
    ///
    /// # Errors
    ///
    /// Requires a [matrix reference](Self::new) large enough for a complete tile of positive extents. The
    /// [load](Self::load) or [store](Self::store) checks the indices.
    pub fn tile(reference: &'o Tracer<C>, shape: [usize; 2], indices: [&Tracer<C>; 2]) -> Result<Self, ProgramError> {
        let matrix = Self::new(reference)?;
        if shape.into_iter().zip(matrix.shape).any(|(size, extent)| size == 0 || size > extent) {
            return Err(TypeError::invalid("a matrix tile must have positive extents that fit its reference").into());
        }
        Ok(Self { shape, storage: Storage::Tile(indices.map(Clone::clone)), ..matrix })
    }

    /// Selects a column panel of the given width, spanning every row of the reference.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] for an invalid [tile](Self::tile) or a staging failure.
    pub fn panel(reference: &'o Tracer<C>, columns: usize, index: &Tracer<C>) -> Result<Self, ProgramError> {
        let rows = Self::new(reference)?.shape[0];
        let zero = reference.context().lift(ArrayIrValue::Dimension(DimensionValue::constant(0)?))?;
        Self::tile(reference, [rows, columns], [&zero, index])
    }

    /// Views a whole tensor memory allocation. A [store](TmemOperation::Store) initializes an accumulator or a left
    /// input and a [load](TmemOperation::Load) reads it back. Pass the left input directly to [`TmemOperation::Mma`] or
    /// another product with `left_in_tmem`, without a layout change or transpose.
    ///
    /// The caller owns the allocation and must wait for outstanding products before accessing or releasing it.
    ///
    /// # Errors
    ///
    /// Requires a [matrix reference](Self::new). Kernel admission checks the allocation and its placement.
    pub fn tmem(reference: &'o Tracer<C>) -> Result<Self, ProgramError> {
        Ok(Self { storage: Storage::Tmem, ..Self::new(reference)? })
    }

    /// Interprets the selected bytes as packed 128-byte cells of a logical matrix of the given shape. Each cell has
    /// eight rows. For `F16` or `BF16`, cells have eight columns and consecutive cells cover consecutive rows. For
    /// `F8E4M3FN`, cells have sixteen columns and consecutive cells cover consecutive columns. This replaces any
    /// previous [swizzle](Self::swizzled) or cell layout on the view.
    ///
    /// # Errors
    ///
    /// Requires a supported element type, complete cells and the same element count as the selected window.
    pub fn cells(mut self, shape: [usize; 2]) -> Result<Self, ProgramError> {
        let [rows, columns] = shape;
        let width = match self.reference.r#type().referent().unwrap().data_type() {
            DataType::F16 | DataType::BF16 => 8,
            DataType::F8E4M3FN => 16,
            _ => return Err(TypeError::invalid("matrix cells require `f16`, `bf16` or `f8e4m3fn` elements").into()),
        };

        if rows == 0
            || columns == 0
            || !rows.is_multiple_of(8)
            || !columns.is_multiple_of(width)
            || rows
                .checked_mul(columns)
                .is_none_or(|count| self.shape[0].checked_mul(self.shape[1]) != Some(count))
        {
            return Err(TypeError::invalid("matrix cells must exactly cover the selected window").into());
        }

        self.layout = Layout::Cells { shape, width };

        Ok(self)
    }

    /// Interprets the selected matrix in the [swizzled layout](GpuOperation::Swizzle) with `bytes` bytes per tile row.
    /// Each tile has eight rows. For example, with 32 bytes the two 16-byte sectors of rows 4–7 exchange places. The
    /// packed tiles follow one another in row-major order.
    ///
    /// This replaces any previous layout on the view. Loads and stores require complete tiles and a width of 16, 32,
    /// 64, or 128 bytes.
    pub fn swizzled(mut self, bytes: u8) -> Self {
        self.layout = Layout::Swizzled(bytes);
        self
    }

    /// Exchanges the logical rows and columns without reading the reference.
    pub fn transpose(mut self) -> Self {
        self.transposed = !self.transposed;
        self
    }

    /// Reads the logical matrix. A tiled load must select a complete tile.
    ///
    /// # Errors
    ///
    /// Propagates [reference](ReferenceRead), [tile](KernelContextExtension::tile_load) and layout errors.
    pub fn load(&self) -> Result<Tracer<C>, ProgramError> {
        let context = self.reference.context();
        let input = match &self.storage {
            Storage::Whole => self.reference.read()?,
            Storage::Tile(indices) => context.tile_load(self.reference, self.shape, indices, None::<u8>)?,
            Storage::Tmem => {
                let operation = KernelOperation::Extension(GpuOperation::Tmem(TmemOperation::Load.into()));
                context.bind(operation, vec![], std::slice::from_ref(self.reference))?.remove(0)
            }
        };

        let matrix = match self.layout {
            Layout::Rows => input,
            Layout::Cells { shape: [rows, columns], width: 8 } => {
                input.reshape([columns / 8, rows / 8, 8, 8])?.transpose([1, 2, 0, 3])?.reshape([rows, columns])?
            }
            Layout::Cells { shape: [rows, columns], .. } => {
                input.reshape([rows / 8, columns / 16, 8, 16])?.transpose([0, 2, 1, 3])?.reshape([rows, columns])?
            }
            Layout::Swizzled(bytes) => {
                let operation = GpuOperation::Swizzle { bytes, inverse: true };
                context.bind(KernelOperation::Extension(operation), vec![], &[input])?.remove(0)
            }
        };

        if self.transposed { matrix.matrix_transpose() } else { Ok(matrix) }
    }

    /// Writes a logical matrix into the reference. A [tile store](KernelContextExtension::tile_store) clips writes at
    /// the physical boundary.
    ///
    /// # Errors
    ///
    /// Propagates reference, tile and layout errors, including a mismatched matrix shape.
    pub fn store(&self, matrix: &Tracer<C>) -> Result<(), ProgramError> {
        let context = self.reference.context();
        let matrix = if self.transposed { matrix.matrix_transpose()? } else { matrix.clone() };
        let value = match self.layout {
            Layout::Rows => matrix,
            Layout::Cells { shape: [rows, columns], width } => {
                if matrix.r#type().as_array_type()?.static_dimensions().as_deref() != Some(&[rows, columns]) {
                    return Err(TypeError::invalid("stored matrix shape must match the packed cells").into());
                }
                let order = if width == 8 { [2, 0, 1, 3] } else { [0, 2, 1, 3] };
                matrix.reshape([rows / 8, 8, columns / width, width])?.transpose(order)?.reshape(self.shape)?
            }
            Layout::Swizzled(bytes) => {
                let operation = GpuOperation::Swizzle { bytes, inverse: false };
                context.bind(KernelOperation::Extension(operation), vec![], &[matrix])?.remove(0)
            }
        };

        match &self.storage {
            Storage::Whole => self.reference.write(&value),
            Storage::Tile(indices) => context.tile_store(self.reference, self.shape, indices, &value),
            Storage::Tmem => {
                let operation = KernelOperation::Extension(GpuOperation::Tmem(TmemOperation::Store.into()));
                context.bind(operation, vec![], &[value, self.reference.clone()])?;
                Ok(())
            }
        }
    }

    /// Reads both matrices and issues a [warpgroup product](GpuOperation::Wgmma) on Hopper. The whole warpgroup
    /// completes the product before the kernel uses the returned matrix.
    ///
    /// The product starts from zero unless `accumulator` supplies initial values, which the first instruction updates.
    /// Pass a previous product as `accumulator` to continue the same sum. The result has `I32` elements for `I8`
    /// matrices and `F32` elements otherwise. To sum products of `F16`, `F8E4M3FN` or `F8E5M2` matrices in `F16`,
    /// start from an `F16` accumulator, which can contain zeros.
    ///
    /// # Errors
    ///
    /// Propagates [load](Self::load), input type and staging errors. An accumulator must have the exact type of the
    /// returned matrix.
    pub fn wgmma(&self, right: &Self, accumulator: Option<&Tracer<C>>) -> Result<Tracer<C>, ProgramError> {
        let mut inputs = accumulator.into_iter().cloned().collect::<Vec<_>>();
        inputs.extend([self.load()?, right.load()?]);

        let operation = KernelOperation::Extension(GpuOperation::Wgmma { accumulate: accumulator.is_some() });
        Ok(self.reference.context().bind(operation, vec![], &inputs)?.remove(0))
    }

    /// Tensor memory instructions need the original allocation and cannot address a transformed input.
    pub(crate) fn tmem_input(&self) -> Result<Tracer<C>, ProgramError> {
        if !matches!(self.storage, Storage::Tmem) || !matches!(self.layout, Layout::Rows) || self.transposed {
            return Err(TypeError::invalid("a tensor memory input must use its entire allocation").into());
        }
        Ok(self.reference.clone())
    }
}

/// Which operations can access the selected window.
enum Storage<C: StagingContext> {
    /// The whole parameter or scratch reference, accessed with ordinary reference reads and writes.
    Whole,

    /// One tile of a parameter or scratch reference, accessed with tile loads and stores. The row and column indices
    /// count whole tiles of the view's window shape.
    Tile([Tracer<C>; 2]),

    /// A whole tensor memory allocation, accessed with [`TmemOperation::Load`] and [`TmemOperation::Store`].
    Tmem,
}

/// Physical order within one selected matrix, before any logical transpose.
#[derive(Copy, Clone)]
enum Layout {
    /// Ordinary row-major order, which loads and stores leave unchanged.
    Rows,

    /// Packed 128-byte cells of eight rows each. Cells of width 8 follow one another down the rows of the logical
    /// matrix, while cells of width 16 follow one another across its columns.
    Cells {
        /// Rows and columns of the logical matrix before any transpose. They are multiples of the cell extents and
        /// cover as many elements as the selected window.
        shape: [usize; 2],

        /// Columns per cell, which is 8 for `F16` and `BF16` elements and 16 for `F8E4M3FN` elements.
        width: usize,
    },

    /// The tiled order of [`GpuOperation::Swizzle`] with the given number of bytes per tile row. Staging the load or
    /// store checks that the number is 16, 32, 64 or 128.
    Swizzled(u8),
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;

    use pretty_assertions::assert_eq;

    use ryft_core::{
        Add, ArrayIrOperation, ArraySliceAxis, ArrayType, Broadcast, Compare, Context, ConvertElementType,
        DimensionToScalar, Mul, ReferenceView, Select, Sub,
    };
    use ryft_kernels::MappingExpression::{Constant, GridCoordinate};
    use ryft_kernels::{
        BoundaryPolicy, Grid, GridAxis, KernelCallOperation, KernelCompiler, KernelCompilerConfiguration,
        KernelDefinition, KernelError, KernelParameter, KernelParameterAccess, KernelSchedule, ParameterWindow,
        VerifiedKernel,
    };
    use ryft_mlir::dialects::arith::IntegerComparisonPredicate;
    use ryft_mlir::{
        Block, Context as MlirContext, Operation, OperationRef, OperationResultRef, Region, Type, Value, ValueRef,
        VectorTypeDimension, VectorTypeRef, WalkOrder, WalkResult,
    };

    #[cfg(feature = "xla")]
    use ryft_xla::KernelCompilerBinding;

    use crate::kernels::gpu::scheduling::{LoopSchedule, LoopWork, Schedule};
    use crate::kernels::gpu::tests::{named_operations, operations, wgmma_accumulate_definition};
    use crate::kernels::gpu::{Compiler, ExplicitKernel, Launch, Options, Target};

    #[cfg(feature = "xla")]
    use crate::kernels::gpu::tests::{gpu_session, run_gpu_kernel};
    #[cfg(feature = "xla")]
    use crate::xla::MosaicGpuCustomCallAdapter;

    use super::*;

    /// A single program reads the input matrices and writes the last parameter.
    fn call(inputs: &[Array], output: ArrayType) -> KernelCallOperation {
        let mut parameters = inputs
            .iter()
            .map(|input| {
                KernelParameter::whole_array(input.r#type().into_owned(), KernelParameterAccess::ReadOnly).unwrap()
            })
            .collect::<Vec<_>>();
        parameters.push(KernelParameter::whole_array(output, KernelParameterAccess::WriteOnly).unwrap());
        KernelCallOperation::new(Grid::empty(), parameters).unwrap()
    }

    // Ports of the Blackwell matrix product examples of Pallas at JAX revision
    // `532b404d77afa5b5748d1d100b61af2b43439488`.
    //
    // | Pallas source                                           | Kernel            | Tests                           |
    // | ------------------------------------------------------- | ----------------- | ------------------------------- |
    // | `ops/gpu/blackwell_matmul_mgpu.py`                      | `matmul`          | `test_blackwell_matmul`         |
    // | `ops/gpu/blackwell_ragged_dot_mgpu.py`                  | `ragged_dot`      | `test_blackwell_ragged_dot*`    |
    // | `mgpu_examples_test.py`, `matmul0` to `4` and `matmul6` | `matmul`          | `test_tutorial_matmul*`         |
    // | `mgpu_examples_test.py`, `matmul5`                      | `buffered_matmul` | `test_tutorial_matmul_buffered` |
    //
    // Every program computes one output tile, except in `buffered_matmul`. Each contraction step copies one slice of
    // both inputs to shared memory and adds their product to an accumulator in tensor memory. After the last step, the
    // program stores the accumulator. With two blocks in a cluster, each block copies half of both slices and stores
    // half of the tile. The first block issues the products for both.
    //
    // ```text
    //  global memory         shared memory        tensor memory         global memory
    // ┌──────────────┐ copy ┌──────────────┐
    // │ rows of A    ├─────►│ slice of A   ├─┐
    // └──────────────┘      └──────────────┘ │  ┌─────────────┐ store ┌─────────────┐
    //                                product ├─►│ accumulator ├──────►│ output tile │
    // ┌──────────────┐ copy ┌──────────────┐ │  └─────────────┘       └─────────────┘
    // │ columns of B ├─────►│ slice of B   ├─┘
    // └──────────────┘      └──────────────┘
    // ```
    //
    // Pallas writes a different kernel for each assignment of tiles to blocks. Here the kernel fixes only the order of
    // the tiles, and the compiler configuration selects the assignment. In `matmul5`, one warpgroup stores a tile while
    // another one computes the next tile. All threads of a Ryft block follow the same program order instead, so the
    // store overlaps only the first product of the next tile.

    /// Order in which consecutive programs visit the output tiles.
    #[derive(Copy, Clone)]
    enum Order {
        /// Uses one grid axis per output axis and follows the order in which the hardware launches blocks.
        Grid,

        /// Follows [`KernelContextExtension::snake_tile_indices`] along a single grid axis, in strips of `width` tiles
        /// of the minor axis.
        Snake { minor_axis: usize, width: usize },
    }

    impl Order {
        /// Returns the grid that covers an output of `shape` tiles and the output window of each program.
        fn output(self, shape: [usize; 2], tile: [usize; 2]) -> (Grid, ParameterWindow) {
            let (axes, indices) = match self {
                Self::Grid => (shape.map(GridAxis::parallel).to_vec(), vec![GridCoordinate(0), GridCoordinate(1)]),
                Self::Snake { minor_axis, width } => {
                    let [minor, major] = [shape[minor_axis], shape[1 - minor_axis]];
                    let strip = GridCoordinate(0) / Constant(major * width);
                    let offset = GridCoordinate(0) % Constant(major * width);
                    let start = strip.clone() * Constant(width);
                    let extent = Constant(minor).saturating_sub(start.clone()).min(Constant(width)).max(Constant(1));

                    // The bounds of these expressions must prove that every window lies in the output. The two minima
                    // never change a value. At most one direction is non-zero, and a maximum has a tighter bound than a
                    // sum.
                    let forward = (offset.clone() / extent.clone()).min(Constant(major - 1));
                    let backward = Constant(major - 1).saturating_sub(forward.clone());
                    let odd = strip % Constant(2);
                    let major_index = (forward * (Constant(1) - odd.clone())).max(backward * odd);
                    let minor_index = (start + offset % extent).min(Constant(minor - 1));

                    let mut indices = vec![major_index];
                    indices.insert(minor_axis, minor_index);
                    (vec![GridAxis::parallel(minor * major)], indices)
                }
            };

            let window = ParameterWindow::BlockIndices {
                block_shape: tile.to_vec(),
                boundary: BoundaryPolicy::InBounds,
                indices,
            };
            (Grid::new(axes).unwrap(), window)
        }

        /// Stages the row and column of the output tile that [`output`](Self::output) assigns to the calling program.
        fn indices<C>(self, coordinates: &[Tracer<C>], shape: [usize; 2]) -> Result<[Tracer<C>; 2], ProgramError>
        where
            C: NamedAxes
                + StagingContext<
                    Type = ArrayIrType,
                    Constant = ArrayIrValue<Array>,
                    Operation = KernelOperation<GpuOperation>,
                >,
        {
            match self {
                Self::Grid => {
                    let index = |axis: usize| coordinates[axis].to_scalar()?.convert_element_type(DataType::U32);
                    Ok([index(0)?, index(1)?])
                }
                Self::Snake { minor_axis, width } => {
                    coordinates[0].context().snake_tile_indices(&coordinates[0], shape, minor_axis, width)
                }
            }
        }
    }

    /// Assignment of the programs to blocks.
    #[derive(Copy, Clone)]
    enum Traversal {
        /// Launches one block or cluster per program.
        Static,

        /// Also lets a running block or cluster take over programs whose launch is still pending.
        Dynamic,

        /// Launches the given number of blocks or clusters, which divide the programs evenly in advance.
        Resident(usize),
    }

    /// Describes a read-only parameter that every program can access as a whole.
    fn input(data_type: DataType, shape: Vec<usize>) -> (ArrayType, KernelParameterAccess, ParameterWindow) {
        (ArrayType::new_static(data_type, shape), KernelParameterAccess::ReadOnly, ParameterWindow::WholeArray)
    }

    /// Stages one tensor memory operation.
    fn tmem<C>(context: &C, operation: TmemOperation, inputs: &[Tracer<C>]) -> Result<Vec<Tracer<C>>, ProgramError>
    where
        C: StagingContext<
                Type = ArrayIrType,
                Constant = ArrayIrValue<Array>,
                Operation = KernelOperation<GpuOperation>,
            >,
    {
        context.bind(KernelOperation::Extension(GpuOperation::Tmem(operation.into())), vec![], inputs)
    }

    /// Multiplies two tiles and waits until the accumulator holds the result.
    fn multiply<C>(
        left: &MatrixRef<'_, C>,
        right: &MatrixRef<'_, C>,
        accumulator: &Tracer<C>,
        accumulate: bool,
    ) -> Result<(), ProgramError>
    where
        C: NamedAxes
            + StagingContext<
                Type = ArrayIrType,
                Constant = ArrayIrValue<Array>,
                Operation = KernelOperation<GpuOperation>,
            >,
    {
        let product = TmemOperation::Mma { accumulate: accumulate.into(), left_in_tmem: false };
        let token = [product.issue(left, right, None, None, accumulator, None)?];
        tmem(accumulator.context(), TmemOperation::Commit, &token)?;
        tmem(accumulator.context(), TmemOperation::Wait, &token)?;
        Ok(())
    }

    /// Multiplies an `[m, k]` matrix by a `[k, n]` matrix.
    ///
    /// # Parameters
    ///
    ///   - `data_type`: Element type of both inputs and the output, either `F16` or `BF16`. Sums use `F32`.
    ///   - `shape`: Extents `[m, n, k]`, which must be multiples of the extents of `tile`.
    ///   - `tile`: Rows and columns of an output tile and the number of contraction elements per step. Use 128 rows per
    ///     block of the cluster.
    ///   - `order`: Order in which consecutive programs visit the output tiles.
    fn matmul(
        data_type: DataType,
        [m, n, k]: [usize; 3],
        [rows, columns, depth]: [usize; 3],
        order: Order,
    ) -> KernelDefinition<GpuOperation> {
        let tiles = [m / rows, n / columns];
        let (grid, window) = order.output(tiles, [rows, columns]);
        let parameters = vec![
            input(data_type, vec![m, k]),
            input(data_type, vec![k, n]),
            (ArrayType::new_static(data_type, [m, n]), KernelParameterAccess::WriteOnly, window),
        ];
        let call = KernelCallOperation::from_windows(grid, parameters, vec![]).unwrap();

        KernelDefinition::trace(call, |(references, coordinates)| {
            let [left, right, output] = references.as_slice() else { unreachable!() };
            let context = left.context();
            let [row, column] = order.indices(&coordinates, tiles)?;
            let allocation =
                TmemOperation::Allocate { rows: rows as u16, columns: columns as u16, data_type: DataType::F32 };
            let accumulator = tmem(context, allocation, &[])?.remove(0);

            // The first product replaces the contents of the accumulator, so nothing has to clear it.
            let step = context.scalar::<i64>(0)?;
            let left_tile = MatrixRef::tile(left, [rows, depth], [&row, &step])?;
            let right_tile = MatrixRef::tile(right, [depth, columns], [&step, &column])?;
            multiply(&left_tile, &right_tile, &accumulator, false)?;

            let state = vec![accumulator, left.clone(), right.clone(), row, column];
            let state = context.for_loop(1..k / depth, None, state, |step, state| {
                let [accumulator, left, right, row, column] = state.as_slice() else { unreachable!() };
                let left_tile = MatrixRef::tile(left, [rows, depth], [row, &step])?;
                let right_tile = MatrixRef::tile(right, [depth, columns], [&step, column])?;
                multiply(&left_tile, &right_tile, accumulator, true)?;
                Ok(state)
            })?;

            output.write(&MatrixRef::tmem(&state[0])?.load()?.convert_element_type(data_type)?)?;
            tmem(context, TmemOperation::Release, &state[..1])?;
            Ok(())
        })
        .unwrap()
    }

    /// Multiplies an `[m, k]` matrix by a `[k, n]` matrix of `F16` elements using two accumulators.
    ///
    /// One program computes a whole row of output tiles from left to right and alternates between the accumulators. It
    /// loads and stores each finished tile while the first product of the next tile runs in the other accumulator.
    /// Pallas instead computes one tile per iteration of a persistent loop and uses a separate barrier to signal that a
    /// store has finished. Here the block barriers order the store before the accumulator is reused.
    ///
    /// # Parameters
    ///
    ///   - `shape`: Extents `[m, n, k]`, which must be multiples of the extents of `tile`.
    ///   - `tile`: Rows and columns of an output tile and the number of contraction elements per step.
    fn buffered_matmul([m, n, k]: [usize; 3], [rows, columns, depth]: [usize; 3]) -> KernelDefinition<GpuOperation> {
        let (grid, window) = Order::Grid.output([m / rows, 1], [rows, n]);
        let parameters = vec![
            input(DataType::F16, vec![m, k]),
            input(DataType::F16, vec![k, n]),
            (ArrayType::new_static(DataType::F16, [m, n]), KernelParameterAccess::WriteOnly, window),
        ];
        let call = KernelCallOperation::from_windows(grid, parameters, vec![]).unwrap();

        KernelDefinition::trace(call, |(references, coordinates)| {
            let [left, right, output] = references.as_slice() else { unreachable!() };
            let context = left.context();
            let [row, _] = Order::Grid.indices(&coordinates, [m / rows, 1])?;
            let step = context.scalar::<i64>(0)?;
            let allocation =
                TmemOperation::Allocate { rows: rows as u16, columns: columns as u16, data_type: DataType::F32 };
            let accumulators = [tmem(context, allocation, &[])?.remove(0), tmem(context, allocation, &[])?.remove(0)];
            let store = |tile: usize| {
                let result = MatrixRef::tmem(&accumulators[tile % 2])?.load()?.convert_element_type(DataType::F16)?;
                let window = [ArraySliceAxis::new(0, rows, 1), ArraySliceAxis::new(tile * columns, columns, 1)];
                ReferenceView::new(output.clone())?.slice(&window)?.write(&result)
            };

            for tile in 0..n / columns {
                let accumulator = &accumulators[tile % 2];
                let column = context.scalar::<u32>(tile)?;
                let left_tile = MatrixRef::tile(left, [rows, depth], [&row, &step])?;
                let right_tile = MatrixRef::tile(right, [depth, columns], [&step, &column])?;
                let product = TmemOperation::Mma { accumulate: false.into(), left_in_tmem: false };
                let token = [product.issue(&left_tile, &right_tile, None, None, accumulator, None)?];
                tmem(context, TmemOperation::Commit, &token)?;
                if tile > 0 {
                    store(tile - 1)?;
                }
                tmem(context, TmemOperation::Wait, &token)?;

                let state = vec![accumulator.clone(), left.clone(), right.clone(), row.clone(), column];
                context.for_loop(1..k / depth, None, state, |step, state| {
                    let [accumulator, left, right, row, column] = state.as_slice() else { unreachable!() };
                    let left_tile = MatrixRef::tile(left, [rows, depth], [row, &step])?;
                    let right_tile = MatrixRef::tile(right, [depth, columns], [&step, column])?;
                    multiply(&left_tile, &right_tile, accumulator, true)?;
                    Ok(state)
                })?;
            }

            store(n / columns - 1)?;
            for accumulator in accumulators {
                tmem(context, TmemOperation::Release, &[accumulator])?;
            }
            Ok(())
        })
        .unwrap()
    }

    /// Configurations of [`buffered_matmul`], as the blocks in a cluster, the columns and contraction elements of a
    /// tile and the tiles per program. A third tile reuses the accumulator of the first one. The narrower tile
    /// exercises copies whose rows are shorter than a full TMA swizzle.
    const BUFFERED_CASES: [(usize, usize, usize); 2] = [(1, 64, 3), (2, 32, 2)];

    /// Extents `[m, n, k]` and number of groups of the [`ragged_dot`] whose stores a second warpgroup defers. The grid
    /// has 256 programs with one block each or 128 with two blocks each.
    const DEFERRED_SHAPE: [usize; 4] = [2048, 2048, 128, 3];

    /// Stages the product of a tile's rows with the right matrix of one group of [`ragged_dot`]. The result must have
    /// one use, which then stores it directly from tensor memory.
    ///
    /// # Parameters
    ///
    ///   - `group`: Index of the group.
    ///   - `inputs`: Accumulator, left matrix, right matrices, tile row and tile column.
    ///   - `steps`: Number of steps along the contraction.
    ///   - `tile`: Rows and columns of an output tile and the number of contraction elements per step.
    fn group_product<C>(
        group: &Tracer<C>,
        inputs: &[Tracer<C>],
        steps: usize,
        [rows, columns, depth]: [usize; 3],
    ) -> Result<Tracer<C>, ProgramError>
    where
        C: NamedAxes
            + StagingContext<
                Type = ArrayIrType,
                Constant = ArrayIrValue<Array>,
                Operation = KernelOperation<GpuOperation>,
            >,
    {
        let [accumulator, left, right, row, column] = inputs else { unreachable!() };
        let context = group.context();
        let step = context.scalar::<i64>(0)?;
        let base = group.convert_element_type(DataType::I64)?.mul(&context.scalar::<i64>(steps)?)?;

        // Include the zero step in the right tile index so the ring can match it to the loop's first iteration.
        let left_tile = MatrixRef::tile(left, [rows, depth], [row, &step])?;
        let right_tile = MatrixRef::tile(right, [depth, columns], [&base.add(&step)?, column])?;
        multiply(&left_tile, &right_tile, accumulator, false)?;

        let state = [inputs, &[base]].concat();
        let state = context.for_loop(1..steps, None, state, |step, state| {
            let [accumulator, left, right, row, column, base] = state.as_slice() else { unreachable!() };
            let left_tile = MatrixRef::tile(left, [rows, depth], [row, &step])?;
            let right_tile = MatrixRef::tile(right, [depth, columns], [&base.add(&step)?, column])?;
            multiply(&left_tile, &right_tile, accumulator, true)?;
            Ok(state)
        })?;

        MatrixRef::tmem(&state[0])?.load()?.convert_element_type(DataType::F16)
    }

    /// Multiplies consecutive groups of rows of an `[m, k]` matrix by different `[k, n]` matrices of `F16` elements.
    ///
    /// The parameters are the left matrix, the right matrices concatenated along their rows, the `U32` number of rows
    /// in each group and the output. The sizes must add up to `m`. A program computes its whole tile once for every
    /// group that reaches it. The product of the first one initializes the tile. The product of each later group
    /// replaces all rows from the first row of the group onward, so every row ends with the product of its own group.
    /// Both stores read from tensor memory. The full store can stream through shared memory in slabs of 64 columns.
    ///
    /// # Parameters
    ///
    ///   - `shape`: Extents `[m, n, k]` and the number of groups. The extents must be multiples of the extents of
    ///     `tile`.
    ///   - `tile`: Rows and columns of an output tile and the number of contraction elements per step. Use 128 rows per
    ///     block of the cluster.
    ///   - `order`: Order in which consecutive programs visit the output tiles.
    fn ragged_dot(
        [m, n, k, groups]: [usize; 4],
        [rows, columns, depth]: [usize; 3],
        order: Order,
    ) -> KernelDefinition<GpuOperation> {
        let tiles = [m / rows, n / columns];
        let (grid, window) = order.output(tiles, [rows, columns]);
        let parameters = vec![
            input(DataType::F16, vec![m, k]),
            input(DataType::F16, vec![groups * k, n]),
            input(DataType::U32, vec![groups]),
            (ArrayType::new_static(DataType::F16, [m, n]), KernelParameterAccess::WriteOnly, window),
        ];
        let call = KernelCallOperation::from_windows(grid, parameters, vec![]).unwrap();

        KernelDefinition::trace(call, |(references, coordinates)| {
            let [left, right, sizes, output] = references.as_slice() else { unreachable!() };
            let context = left.context();
            let [row, column] = order.indices(&coordinates, tiles)?;
            let first_row = row.convert_element_type(DataType::U32)?.mul(&context.scalar::<u32>(rows)?)?;
            let end_row = first_row.add(&context.scalar::<u32>(rows)?)?;

            // Count the groups ending before the tile and before its last row. The final group ends with the matrix.
            let zero = context.scalar::<u32>(0)?;
            let one = context.scalar::<u32>(1)?;
            let mut first = zero.clone();
            let mut last = zero.clone();
            let mut end = zero.clone();
            let mut starts = vec![];
            for index in 0..groups - 1 {
                let size = context.tile_load(sizes, [1], &[context.scalar::<i64>(index)?], None::<u32>)?.reshape([])?;
                end = end.add(&size)?;
                first = first.add(&end.less_than_or_equal(&first_row)?.select(&one, &zero)?)?;
                last = last.add(&end.less_than(&end_row)?.select(&one, &zero)?)?;
                starts.push(end.clone());
            }

            let allocation =
                TmemOperation::Allocate { rows: rows as u16, columns: columns as u16, data_type: DataType::F32 };
            let accumulator = tmem(context, allocation, &[])?.remove(0);
            let inputs = [&accumulator, left, right, &row, &column].map(Clone::clone);
            output.write(&group_product(&first, &inputs, k / depth, [rows, columns, depth])?)?;

            // Only groups after the first need a row mask. Each end above is the start of the next group.
            let mut state = vec![zero, last.sub(&first)?, first, first_row, output.clone()];
            state.extend(inputs);
            state.extend(starts);
            let state = context.while_loop(
                groups,
                None,
                state,
                |_, state| state[0].less_than(&state[1]),
                |context, mut state| {
                    let [index, _, first, first_row, output, rest @ ..] = state.as_slice() else { unreachable!() };
                    let (inputs, starts) = rest.split_at(5);
                    let next = index.add(&context.scalar::<u32>(1)?)?;
                    let group = first.add(&next)?;
                    let mut start = context.scalar::<u32>(0)?;
                    for (index, offset) in starts.iter().enumerate() {
                        start = group.equal(&context.scalar::<u32>(index + 1)?)?.select(offset, &start)?;
                    }

                    let mask = context.iota::<u32>([rows, 1], 0)?.greater_than_or_equal(&start.sub(first_row)?)?;
                    let mask = mask.broadcast_to([rows, columns])?;
                    let product = group_product(&group, inputs, k / depth, [rows, columns, depth])?;
                    context.masked_store(output, &product, &mask)?;
                    state[0] = next;
                    Ok(state)
                },
            )?;

            tmem(context, TmemOperation::Release, &state[5..6])?;
            Ok(())
        })
        .unwrap()
    }

    /// Returns a Blackwell target with room for the shared memory of every example.
    fn target() -> Target {
        Target::new(10, 0).unwrap().with_maximum_shared_memory_bytes(227 * 1024).unwrap()
    }

    /// Each program runs on one block or on a pair of cooperating blocks.
    fn launch(blocks: usize, threads: u32) -> Launch {
        Launch::new(threads).unwrap().with_blocks_per_cluster(blocks as u32).unwrap()
    }

    /// Returns the compiler configuration that copies the input tiles with TMA and assigns the programs as requested.
    fn schedule(
        kernel: &VerifiedKernel<'_, GpuOperation>,
        launch: Launch,
        traversal: Traversal,
    ) -> (Options, KernelSchedule) {
        let options = Options::default().with_launch(launch).with_tma(true);
        let schedule = KernelSchedule::new();
        match traversal {
            Traversal::Static => (options, schedule),
            Traversal::Dynamic => {
                let dynamic = Schedule::ordinary(&LoopWork::new(kernel).unwrap()).with_dynamic_grid().unwrap();
                (options.with_loop_schedule(dynamic), schedule)
            }
            Traversal::Resident(count) => {
                (options, schedule.with_persistent_workers(NonZeroUsize::new(count).unwrap()))
            }
        }
    }

    /// Asynchronous operation or wait, with the thread that performs it and the number of blocks of the cluster that
    /// do.
    type Event = (&'static str, i64, usize);

    /// Structure of the generated launch.
    #[derive(Debug, PartialEq)]
    struct GeneratedLaunch {
        /// Number of launched blocks.
        blocks: i64,

        /// Number of blocks per cluster.
        blocks_per_cluster: i64,

        /// Whether running blocks request further programs from the hardware.
        dynamic: bool,

        /// Number of 32-column strips that each thread loads from tensor memory.
        loads: usize,

        /// Number of these strips that each thread loads between the commit of a product and its wait.
        overlapping_loads: usize,

        /// Number of slabs of 64 columns that each block writes to global memory with TMA.
        slabs: usize,

        /// Events in program order, split at loop boundaries, with the number of loops around each part.
        events: Vec<(usize, Vec<Event>)>,
    }

    impl GeneratedLaunch {
        /// Compiles the kernel and inspects the module.
        fn new(definition: &KernelDefinition<GpuOperation>, dimensions: Launch, traversal: Traversal) -> Self {
            let kernel = definition.verify().unwrap();
            let (mut options, schedule) = schedule(&kernel, dimensions, traversal);

            // The tutorials exercise step-by-step issue. Selecting only dynamic traversal still lets the compiler
            // overlap the copies and products of successive contraction steps in a ring.
            if !matches!(traversal, Traversal::Dynamic) {
                options = options.with_loop_schedule(LoopSchedule::Ordinary);
            }

            let context = MlirContext::new();
            let module = Compiler.module(&context, &kernel, &target(), &options, &schedule).unwrap();
            let [gpu] = named_operations(&module, "gpu.launch");
            let body = gpu.region(0).unwrap().blocks().unwrap().next().unwrap().unwrap();
            let thread = body.argument(3).unwrap().as_ref();
            let mut launch = Self {
                blocks: constant(gpu.operand_value(1).unwrap()),
                blocks_per_cluster: if dimensions.blocks_per_cluster() > 1 {
                    constant(gpu.operand_value(7).unwrap())
                } else {
                    1
                },
                dynamic: false,
                loads: 0,
                overlapping_loads: 0,
                slabs: 0,
                events: vec![],
            };

            module.as_operation().unwrap().walk(WalkOrder::PreOrder, |operation| {
                let intrinsic = operation.string_attribute("intrin");
                let name = operation.name();
                let kind = match &intrinsic {
                    Ok(attribute) => attribute.string().as_str().unwrap(),
                    Err(_) => name.as_str().unwrap(),
                };
                let kind = match kind {
                    "nvvm.cp.async.bulk.tensor.shared.cluster.global" => "copy",
                    "llvm.nvvm.tcgen05.mma.shared" => "product",
                    "llvm.nvvm.mbarrier.try.wait.parity.scope.cluster.space.cta" => "cluster wait",
                    "nvvm.tcgen05.commit" => "commit",
                    "nvvm.mbarrier.try_wait.parity" => "wait",
                    name => {
                        launch.dynamic |= name == "nvvm.clusterlaunchcontrol.try.cancel";
                        launch.slabs += usize::from(name == "nvvm.cp.async.bulk.tensor.global.shared.cta");
                        if name == "nvvm.tcgen05.ld" {
                            let words = operation.result(0).unwrap().r#type().unwrap().cast::<VectorTypeRef>().unwrap();
                            let VectorTypeDimension::Fixed(columns) = words.dimension(0).unwrap() else {
                                unreachable!()
                            };
                            let last = launch.events.last().and_then(|(_, events)| events.last());
                            launch.loads += columns / 32;
                            if last.is_some_and(|(kind, ..)| *kind == "commit") {
                                launch.overlapping_loads += columns / 32;
                            }
                        }
                        return WalkResult::Advance;
                    }
                };

                // The ring selects an issuing warp outside its loop with a broadcast index and elects a thread inside.
                // Report the first thread of the warp. The condition around the wait for a reused slot compares the
                // iteration, not the thread. Exclude the retry loop of a cluster wait.
                let mut loops = 0;
                let mut issuer = None;
                let mut parent = operation.parent_operation().unwrap();
                if kind == "cluster wait" {
                    let retry = parent.unwrap();
                    assert_eq!(retry.name().as_str(), Ok("scf.while"));
                    parent = retry.parent_operation().unwrap();
                }
                while let Some(guard) = parent {
                    parent = guard.parent_operation().unwrap();
                    loops += usize::from(matches!(guard.name().as_str(), Ok("scf.for" | "scf.while")));
                    if guard.name().as_str() != Ok("scf.if") {
                        continue;
                    }

                    let mut comparison = producer(guard.operand_value(0).unwrap());
                    let first_block = comparison.name().as_str() == Ok("arith.andi");
                    if first_block {
                        comparison = producer(comparison.operand_value(0).unwrap());
                    }

                    if comparison.name().as_str() != Ok("arith.cmpi") {
                        continue;
                    }

                    let selected = comparison.operand_value(0).unwrap();
                    let broadcast = selected != thread
                        && selected.cast::<OperationResultRef>().is_some_and(|_| {
                            let cast = producer(selected);
                            cast.name().as_str() == Ok("arith.index_cast")
                                && producer(cast.operand_value(0).unwrap())
                                    .string_attribute("intrin")
                                    .is_ok_and(|name| name.string().as_str() == Ok("llvm.nvvm.shfl.sync.idx.i32"))
                        });
                    if selected != thread && !broadcast {
                        continue;
                    }

                    let width = if broadcast { 32 } else { 1 };
                    let limit = width * constant(comparison.operand_value(1).unwrap());
                    let predicate = comparison.integer_attribute("predicate").unwrap().signless_value();
                    let index = if predicate == IntegerComparisonPredicate::Equal as i64 { limit } else { limit - 1 };
                    let blocks = if first_block { 1 } else { dimensions.blocks_per_cluster() as usize };
                    issuer = Some((index, blocks));
                }

                // Every thread waits for the response to a dynamic request, so that wait has no guard.
                let Some((thread, blocks)) = issuer else {
                    assert!(launch.dynamic && matches!(kind, "wait" | "cluster wait"));
                    return WalkResult::Advance;
                };

                if launch.events.last().is_none_or(|(depth, _)| *depth != loops) {
                    launch.events.push((loops, vec![]));
                }
                launch.events.last_mut().unwrap().1.push((kind, thread, blocks));
                WalkResult::Advance
            });

            launch
        }
    }

    /// Returns the operation that defines `value`.
    fn producer<'o, 'c, 't>(value: ValueRef<'o, 'c, 't>) -> OperationRef<'o, 'c, 't> {
        value.cast::<OperationResultRef>().unwrap().operation().unwrap()
    }

    /// Returns the value of an integer constant.
    fn constant(value: ValueRef<'_, '_, '_>) -> i64 {
        producer(value).integer_attribute("value").unwrap().signless_value()
    }

    /// Returns the kind of a wait for a barrier that any of the cooperating `blocks` can complete.
    fn completion_wait(blocks: usize) -> &'static str {
        if blocks == 1 { "wait" } else { "cluster wait" }
    }

    /// Returns the events of one step along the contraction, where `issuer` is the thread that issues the products. A
    /// step copies both slices, waits for them, issues four products of 16 contraction elements and waits for their
    /// sum. Only the first block of a cluster issues products.
    fn step_events(issuer: i64, blocks: usize) -> Vec<Event> {
        let mut step = vec![("copy", 0, blocks), ("copy", 0, blocks), ("wait", 0, blocks)];
        step.extend([("product", issuer, 1); 4]);
        step.extend([("commit", issuer, 1), (completion_wait(blocks), issuer, blocks)]);
        step
    }

    /// The copy warp of each block, reported as thread 96, copies both tiles and drains the slots. The product warp of
    /// the first block, reported as thread zero, waits for the copies, issues the product and signals each block before
    /// the final commit and wait.
    fn ring_events(loops: usize, blocks: usize) -> Vec<(usize, Vec<Event>)> {
        let wait = completion_wait(blocks);
        let mut ring = vec![(wait, 96, blocks), ("copy", 96, blocks), ("copy", 96, blocks), (wait, 96, blocks)];
        ring.push((wait, 0, 1));
        ring.extend([("product", 0, 1); 4]);
        ring.push(("commit", 0, 1));
        vec![(loops + 1, ring), (loops, vec![("commit", 0, 1), (wait, 0, blocks)])]
    }

    /// Returns the events of [`matmul`], where `loops` counts the loops around its contraction loop.
    fn matmul_events(loops: usize, issuer: i64, blocks: usize) -> Vec<(usize, Vec<Event>)> {
        let step = step_events(issuer, blocks);
        vec![(loops, step.clone()), (loops + 1, step)]
    }

    /// Returns the events of [`ragged_dot`], where `loops` counts the loops around the product of the first group. The
    /// contraction loop of that product and the loop over the later groups have the same depth.
    fn ragged_dot_events(loops: usize, blocks: usize) -> Vec<(usize, Vec<Event>)> {
        let step = step_events(0, blocks);
        vec![(loops, step.clone()), (loops + 1, [step.clone(), step.clone()].concat()), (loops + 2, step)]
    }

    /// Returns `count` pseudorandom elements between -1 and 1. All sums of up to 256 products of them are exact in
    /// `BF16`.
    fn elements(count: usize, seed: u32) -> Vec<i32> {
        (0..count as u32)
            .map(|index| (((index ^ seed).wrapping_mul(0x9e37_79b1) >> 16) % 3) as i32 - 1)
            .collect()
    }

    /// Converts integers to a matrix with the given number of columns.
    fn matrix(data_type: DataType, columns: usize, elements: &[i32]) -> Array {
        let elements = elements.iter().map(|&element| element as f32).collect::<Vec<_>>();
        let matrix = Array::matrix(elements.len() / columns, columns, elements).unwrap();
        matrix.convert_element_type(data_type).unwrap()
    }

    /// Returns the inputs of a product and its expected elements as integer sums. `groups` holds the number of rows in
    /// each group of a ragged product.
    fn product_case(data_type: DataType, [m, n, k]: [usize; 3], groups: Option<&[u32]>) -> (Vec<Array>, Vec<i32>) {
        let sizes = groups.map_or(vec![m as u32], <[u32]>::to_vec);
        let left = elements(m * k, 1);
        let right = elements(sizes.len() * k * n, 2);

        let mut expected: Vec<i32> = Vec::with_capacity(m * n);
        let mut rows = left.chunks(k);
        for (&size, right) in sizes.iter().zip(right.chunks(k * n)) {
            for row in rows.by_ref().take(size as usize) {
                for column in 0..n {
                    expected.push((0..k).map(|index| row[index] * right[index * n + column]).sum());
                }
            }
        }

        let mut inputs = vec![matrix(data_type, k, &left), matrix(data_type, n, &right)];
        if groups.is_some() {
            inputs.push(Array::vector(sizes).unwrap());
        }
        (inputs, expected)
    }

    /// Interprets a kernel and compares its output with the integer sums of [`product_case`].
    fn assert_product(
        definition: &KernelDefinition<GpuOperation>,
        data_type: DataType,
        [m, n, k]: [usize; 3],
        groups: Option<&[u32]>,
    ) {
        let (inputs, expected) = product_case(data_type, [m, n, k], groups);

        // Report the row and column of the first wrong element, since a comparison of the matrices would print both.
        let output = definition.interpret(inputs, 4).unwrap().remove(0);
        let output = output.convert_element_type(DataType::F32).unwrap().elements::<f32>().unwrap();
        let mismatch = output.iter().zip(&expected).position(|(&actual, &expected)| actual != expected as f32);
        assert_eq!(output.len(), expected.len());
        assert_eq!(mismatch.map(|index| [index / n, index % n]), None);
    }

    #[test]
    fn test_matrix_ref_new() {
        let operation =
            KernelCallOperation::from_windows(Grid::empty(), vec![input(DataType::F32, vec![6])], vec![]).unwrap();
        let result = KernelDefinition::trace(operation, |(references, _)| MatrixRef::new(&references[0]).map(|_| ()));
        assert_eq!(
            result.unwrap_err(),
            KernelError::Program(ProgramError::Type(TypeError::invalid("a matrix view requires a rank-2 reference"))),
        );
    }

    #[test]
    fn test_matrix_ref_tile() {
        let operation =
            KernelCallOperation::from_windows(Grid::empty(), vec![input(DataType::F32, vec![2, 3])], vec![]).unwrap();
        for shape in [[0, 3], [2, 4]] {
            let result = KernelDefinition::trace(operation.clone(), |(references, _)| {
                let zero = references[0].context().scalar::<i64>(0)?;
                MatrixRef::tile(&references[0], shape, [&zero, &zero]).map(|_| ())
            });
            assert_eq!(
                result.unwrap_err(),
                KernelError::Program(ProgramError::Type(TypeError::invalid(
                    "a matrix tile must have positive extents that fit its reference",
                ))),
            );
        }
    }

    #[test]
    fn test_matrix_ref_panel() {
        let input = Array::matrix(2, 3, vec![1i32, 2, 3, 4, 5, 6]).unwrap();
        let parameter =
            KernelParameter::whole_array(input.r#type().into_owned(), KernelParameterAccess::ReadWrite).unwrap();
        let operation = KernelCallOperation::new(Grid::empty(), vec![parameter]).unwrap();
        let kernel = KernelDefinition::trace(operation, |(references, _)| {
            let context = references[0].context();
            let one = context.lift(ArrayIrValue::Dimension(DimensionValue::constant(1)?))?;
            let update = context.lift(ArrayIrValue::Array(Array::matrix(2, 2, vec![7i32, 8, 9, 10])?))?;
            MatrixRef::panel(&references[0], 2, &one)?.store(&update)
        })
        .unwrap();

        // The second panel starts at column two. Only the first column of the update fits in each row.
        let expected = Array::matrix(2, 3, vec![1i32, 2, 7, 4, 5, 9]).unwrap();
        assert_eq!(kernel.interpret(vec![input], 1), Ok(vec![expected]));
    }

    #[test]
    fn test_matrix_ref_tmem() {
        let input = Array::matrix(64, 16, (0..1024).map(|value| value as f32).collect::<Vec<_>>()).unwrap();
        let operation = call(std::slice::from_ref(&input), input.r#type().into_owned());
        let kernel = KernelDefinition::trace(operation, |(references, _)| {
            let context = references[0].context();
            let allocate = TmemOperation::Allocate { rows: 64, columns: 16, data_type: DataType::F32 };
            let allocation = tmem(context, allocate, &[])?;
            let view = MatrixRef::tmem(&allocation[0])?;
            view.store(&references[0].read()?)?;
            references[1].write(&view.load()?)?;
            tmem(context, TmemOperation::Release, &allocation)?;
            Ok(())
        })
        .unwrap();

        Compiler
            .admit(&kernel.verify().unwrap(), &target(), &Options::default(), &KernelSchedule::new())
            .unwrap();
        assert_eq!(kernel.interpret(vec![input.clone()], 1), Ok(vec![input]));
    }

    #[test]
    fn test_matrix_ref_cells() {
        // Restore one packed row and write its transpose in the same cell order.
        let target = Target::new(10, 0).unwrap();
        let launch = Launch::new(32).unwrap();
        let input = Array::matrix(2, 512, (0..1024).map(|n| (n / 64) as f32).collect::<Vec<_>>()).unwrap();
        for data_type in [DataType::BF16, DataType::F8E4M3FN] {
            let input = input.convert_element_type(data_type).unwrap();
            let operation = call(std::slice::from_ref(&input), ArrayType::new_static(data_type, [1, 512]));
            let (kernel, schedule) = ExplicitKernel::trace(operation, launch, |_, references, _| {
                let context = references[0].context();
                let zero = context.lift(ArrayIrValue::Dimension(DimensionValue::constant(0)?))?;
                let one = context.lift(ArrayIrValue::Dimension(DimensionValue::constant(1)?))?;
                let source = MatrixRef::tile(&references[0], [1, 512], [&one, &zero])?.cells([16, 32])?;
                let destination = MatrixRef::new(&references[1])?.cells([32, 16])?.transpose();
                destination.store(&source.load()?)
            })
            .unwrap();
            let options = Options::default().with_loop_schedule(schedule);
            Compiler.compile(&kernel.verify().unwrap(), &target, &options, &KernelSchedule::default()).unwrap();

            let values = if data_type == DataType::BF16 {
                [8.0f32, 10.0, 12.0, 14.0, 9.0, 11.0, 13.0, 15.0].into_iter().flat_map(|n| [n; 64]).collect()
            } else {
                let top = [[8.0f32; 4], [9.0; 4], [12.0; 4], [13.0; 4]].concat();
                let bottom = [[10.0f32; 4], [11.0; 4], [14.0; 4], [15.0; 4]].concat();
                [top.repeat(16), bottom.repeat(16)].concat()
            };
            let expected = Array::matrix(1, 512, values).unwrap().convert_element_type(data_type).unwrap();
            assert_eq!(kernel.interpret(vec![input], 1), Ok(vec![expected]));
        }
    }

    #[test]
    fn test_matrix_ref_swizzled() {
        // Distinct sector numbers expose both the order of the tiles and every permutation within a tile.
        let target = Target::new(10, 0).unwrap();
        let launch = Launch::new(32).unwrap();
        let input = Array::matrix(16, 256, (0..=255u8).flat_map(|n| [n; 16]).collect::<Vec<_>>()).unwrap();
        for bytes in [16, 32, 64, 128] {
            let sectors = usize::from(bytes) / 16;
            let mut packed = Vec::new();
            for row in [0, 8] {
                for column in (0..16).step_by(sectors) {
                    for offset in 0..8 {
                        for sector in 0..sectors {
                            let source = column + (sector ^ (offset * sectors / 8));
                            packed.extend([(16 * (row + offset) + source) as u8; 16]);
                        }
                    }
                }
            }
            let packed = Array::matrix(16, 256, packed).unwrap();
            for (inverse, source, expected) in [(false, &input, &packed), (true, &packed, &input)] {
                let operation = call(std::slice::from_ref(source), expected.r#type().into_owned());
                let (kernel, schedule) = ExplicitKernel::trace(operation, launch, |_, references, _| {
                    let from = MatrixRef::new(&references[0])?;
                    let to = MatrixRef::new(&references[1])?;
                    if inverse {
                        to.store(&from.swizzled(bytes).load()?)
                    } else {
                        to.swizzled(bytes).store(&from.load()?)
                    }
                })
                .unwrap();
                let options = Options::default().with_loop_schedule(schedule);
                Compiler.compile(&kernel.verify().unwrap(), &target, &options, &KernelSchedule::default()).unwrap();
                assert_eq!(kernel.interpret(vec![source.clone()], 1), Ok(vec![expected.clone()]));
            }
        }
    }

    #[test]
    fn test_matrix_ref_transpose() {
        let input = Array::matrix(2, 3, vec![1i32, 2, 3, 4, 5, 6]).unwrap();
        let expected = Array::matrix(3, 2, vec![1i32, 4, 2, 5, 3, 6]).unwrap();
        let operation = call(std::slice::from_ref(&input), expected.r#type().into_owned());
        let kernel = KernelDefinition::trace(operation, |(references, _)| {
            references[1].write(&MatrixRef::new(&references[0])?.transpose().load()?)
        })
        .unwrap();

        assert_eq!(kernel.interpret(vec![input], 1), Ok(vec![expected]));
    }

    #[test]
    fn test_matrix_ref_load() {
        let input = Array::matrix(1, 2, vec![2i32, 5]).unwrap();
        let parameter =
            KernelParameter::whole_array(input.r#type().into_owned(), KernelParameterAccess::ReadWrite).unwrap();
        let operation = KernelCallOperation::new(Grid::empty(), vec![parameter]).unwrap();
        let kernel = KernelDefinition::trace(operation, |(references, _)| {
            let view = MatrixRef::new(&references[0])?;
            let first = view.load()?;
            references[0].write(&first.add(&first)?)?;
            references[0].write(&first.add(&view.load()?)?)
        })
        .unwrap();

        // The first load keeps the original values. The second observes the intervening write.
        assert_eq!(kernel.interpret(vec![input], 1), Ok(vec![Array::matrix(1, 2, vec![6i32, 15]).unwrap()]));
    }

    #[test]
    fn test_matrix_ref_store() {
        let input = Array::matrix(2, 3, vec![1i32, 2, 3, 4, 5, 6]).unwrap();
        let expected = Array::matrix(3, 2, vec![1i32, 4, 2, 5, 3, 6]).unwrap();
        let operation = call(std::slice::from_ref(&input), expected.r#type().into_owned());
        let kernel = KernelDefinition::trace(operation, |(references, _)| {
            MatrixRef::new(&references[1])?.transpose().store(&references[0].read()?)
        })
        .unwrap();

        assert_eq!(kernel.interpret(vec![input], 1), Ok(vec![expected]));
    }

    #[test]
    fn test_matrix_ref_wgmma() {
        // The packed left input represents eight ones and eight twos per row. The second panel of the transposed
        // weights selects only the first eight elements and gives each column a different multiplier.
        let target = Target::new(9, 0).unwrap();
        let left = (0..64)
            .flat_map(|row| if row % 8 < 4 { [[1.0f32; 8], [2.0; 8]].concat() } else { [[2.0; 8], [1.0; 8]].concat() });
        let right = (1..=8).flat_map(|column| [[-1.0f32; 16].as_slice(), &[column as f32; 8], &[0.0; 8]].concat());
        let inputs = [
            Array::matrix(64, 16, left.collect::<Vec<_>>()).unwrap(),
            Array::matrix(8, 32, right.collect::<Vec<_>>()).unwrap(),
        ]
        .map(|input| input.convert_element_type(DataType::F16).unwrap());
        let operation = call(&inputs, ArrayType::new_static(DataType::F32, [64, 8]));
        let (kernel, schedule) = ExplicitKernel::trace(operation, Launch::new(128).unwrap(), |_, references, _| {
            let one = references[0].context().lift(ArrayIrValue::Dimension(DimensionValue::constant(1)?))?;
            let left = MatrixRef::new(&references[0])?.swizzled(32);
            let right = MatrixRef::panel(&references[1], 16, &one)?.transpose();
            references[2].write(&left.wgmma(&right, None)?)
        })
        .unwrap();
        let options = Options::default().with_loop_schedule(schedule);
        Compiler.compile(&kernel.verify().unwrap(), &target, &options, &KernelSchedule::default()).unwrap();

        let expected = Array::matrix(64, 8, [8.0f32, 16.0, 24.0, 32.0, 40.0, 48.0, 56.0, 64.0].repeat(64)).unwrap();
        assert_eq!(kernel.interpret(inputs.into(), 1), Ok(vec![expected]));
    }

    #[test]
    fn test_matrix_ref_wgmma_accumulate() {
        // Canceling the accumulator in the first group preserves the half contributed by the second. Adding the
        // accumulator at the end would give zero in every column.
        let initial = [16_777_216.0f32, -16_777_216.0].repeat(8);
        let accumulator = Array::matrix(64, 16, initial.repeat(64)).unwrap();
        let left = Array::matrix(64, 32, vec![1.0f32; 64 * 32]).unwrap().convert_element_type(DataType::BF16).unwrap();
        let mut right = vec![0.0f32; 32 * 16];
        right[..16].copy_from_slice(&[-16_777_216.0f32, 16_777_216.0].repeat(8));
        right[256..272].fill(0.5);
        let right = Array::matrix(32, 16, right).unwrap().convert_element_type(DataType::BF16).unwrap();
        let expected = Array::matrix(64, 16, vec![0.5f32; 64 * 16]).unwrap();
        let kernel = wgmma_accumulate_definition(64, [DataType::BF16; 2]);
        assert_eq!(kernel.interpret(vec![accumulator, left, right], 1), Ok(vec![expected]));
    }

    #[test]
    fn test_matrix_ref_wgmma_accumulate_fp8() {
        let definition = wgmma_accumulate_definition(64, [DataType::F8E4M3FN, DataType::F8E5M2]);
        let kernel = definition.verify().unwrap();
        let work = LoopWork::new(&kernel).unwrap();
        let product = work.entry().product(0).unwrap();
        let order = Schedule::ordinary(&work)
            .with_wgmma(&product, |groups| {
                groups.issue()?;
                groups.issue()?;
                groups.commit()?;
                groups.wait(0)
            })
            .unwrap();
        let target = Target::new(9, 0).unwrap();
        let options = Options::default().with_launch(Launch::new(128).unwrap()).with_loop_schedule(order);
        let schedule = KernelSchedule::default();
        Compiler.compile(&kernel, &target, &options, &schedule).unwrap();

        // The first 32-element instruction rounds -2^24 + 0.5 to -2^24 before canceling the initial value. Only the
        // next instruction's contribution survives, even when both share a commit.
        let accumulator = Array::matrix(64, 16, vec![16_777_216.0f32; 64 * 16]).unwrap();
        let mut row = [1.0f32; 64];
        row[..2].fill(256.0);
        let left = Array::matrix(64, 64, row.repeat(64)).unwrap().convert_element_type(DataType::F8E4M3FN).unwrap();
        let mut right = vec![0.0f32; 64 * 16];
        right[..32].fill(-32_768.0);
        right[256..272].fill(0.5);
        right[512..528].fill(0.25);
        let right = Array::matrix(64, 16, right).unwrap().convert_element_type(DataType::F8E5M2).unwrap();
        let expected = Array::matrix(64, 16, vec![0.25f32; 64 * 16]).unwrap();
        let inputs = vec![accumulator, left, right];
        assert_eq!(Compiler.interpret(&kernel, &target, &options, &schedule, inputs, 1).unwrap(), vec![expected]);
    }

    #[test]
    fn test_blackwell_matmul() {
        // Blocks and clusters request tiles dynamically and visit them along the columns of a snake traversal.
        let order = Order::Snake { minor_axis: 1, width: 1 };
        for (data_type, blocks, columns, k) in [(DataType::F16, 1, 64, 192), (DataType::BF16, 2, 128, 128)] {
            let tile = [128 * blocks, columns, 64];
            let shape = [2 * tile[0], 2 * tile[1], k];
            let definition = matmul(data_type, shape, tile, order);
            assert_product(&definition, data_type, shape, None);

            assert_eq!(
                GeneratedLaunch::new(&definition, launch(blocks, 128), Traversal::Dynamic),
                GeneratedLaunch {
                    blocks: 4 * blocks as i64,
                    blocks_per_cluster: blocks as i64,
                    dynamic: true,
                    loads: columns / 32,
                    overlapping_loads: 0,
                    slabs: columns / 64,
                    events: ring_events(1, blocks),
                },
            );
        }

        // Two blocks have no room for a shared copy of a tile of the size that Pallas uses.
        let definition = matmul(DataType::BF16, [1024, 1024, 256], [256, 256, 64], order);
        let launch = GeneratedLaunch::new(&definition, launch(2, 128), Traversal::Dynamic);
        assert_eq!((launch.blocks, launch.loads), (32, 8));
    }

    #[test]
    fn test_blackwell_ragged_dot() {
        // Groups can cover several tiles, start inside a tile or at its boundary, share a tile with others and be
        // empty. With two blocks they can also start in either half of a tile or at the row where the second block
        // takes over.
        let order = Order::Snake { minor_axis: 1, width: 1 };
        let small = vec![5, 11, 16, 0, 1, 31, 64, 7, 25, 40, 3, 9, 12, 20, 2, 10];
        for (blocks, sizes, traversal, launched, loops) in [
            (1, vec![256], Traversal::Static, 4, 0),
            (1, vec![100, 0, 156], Traversal::Resident(3), 3, 1),
            (1, small, Traversal::Dynamic, 4, 1),
            (2, vec![512], Traversal::Static, 8, 0),
            (2, vec![100, 0, 28, 72, 230, 82], Traversal::Dynamic, 8, 1),
        ] {
            let tile = [128 * blocks, 64 * blocks, 64];
            let [m, n, k] = [2 * tile[0], 2 * tile[1], 128];
            let definition = ragged_dot([m, n, k, sizes.len()], tile, order);
            assert_product(&definition, DataType::F16, [m, n, k], Some(&sizes));
            assert_eq!(
                GeneratedLaunch::new(&definition, launch(blocks, 128), traversal),
                GeneratedLaunch {
                    blocks: launched,
                    blocks_per_cluster: blocks as i64,
                    dynamic: matches!(traversal, Traversal::Dynamic),
                    loads: 2 * tile[1] / 32,
                    overlapping_loads: 0,
                    slabs: tile[1] / 64,
                    events: if matches!(traversal, Traversal::Dynamic) {
                        [ring_events(loops, blocks), ring_events(loops + 1, blocks)].concat()
                    } else {
                        ragged_dot_events(loops, blocks)
                    },
                },
            );
        }
    }

    #[test]
    fn test_blackwell_ragged_dot_deferred_store() {
        let context = MlirContext::new();
        for blocks in [1, 2] {
            let definition = ragged_dot(DEFERRED_SHAPE, [128 * blocks, 128, 64], Order::Grid);
            let kernel = definition.verify().unwrap();
            let (options, schedule) = schedule(&kernel, launch(blocks, 256), Traversal::Dynamic);
            let module = Compiler.module(&context, &kernel, &target(), &options, &schedule).unwrap();
            let [gpu] = named_operations(&module, "gpu.launch");
            let body = gpu.region(0).unwrap().blocks().unwrap().next().unwrap().unwrap();
            let thread = body.argument(3).unwrap().as_ref();

            let predicate = |op: OperationRef<'_, '_, '_>| op.integer_attribute("predicate").unwrap().signless_value();
            let [_, drain, _] = named_operations(&module, "nvvm.cp.async.bulk.wait_group");
            let mut parents = std::iter::successors(Some(drain), |op| op.parent_operation().unwrap());
            let updates = parents.find(|op| matches!(op.name().as_str(), Ok("scf.for" | "scf.while"))).unwrap();

            let mut events = vec![];
            for operation in operations(&module) {
                let parent = operation.parent_operation().unwrap();
                let name = operation.name();
                let event = match name.as_str().unwrap() {
                    // Both warpgroups must join after thread 128 drains the full store and before any masked write.
                    "gpu.barrier" if parent == Some(updates) && events.last() == Some(&("drain", 2)) => "join",
                    "nvvm.cp.async.bulk.tensor.global.shared.cta" | "nvvm.cp.async.bulk.wait_group" => {
                        let issuer = parent.unwrap();
                        let election = producer(issuer.operand_value(0).unwrap());
                        assert_eq!(predicate(election), IntegerComparisonPredicate::Equal as i64);
                        assert_eq!(election.operand_value(0).unwrap(), thread);
                        assert_eq!(constant(election.operand_value(1).unwrap()), 128);
                        if name.as_str() == Ok("nvvm.cp.async.bulk.wait_group") {
                            assert_eq!(operation.integer_attribute("group").unwrap().signless_value(), 0);
                            assert!(!operation.has_attribute("read"));
                            "drain"
                        } else {
                            "store"
                        }
                    }
                    "llvm.store" if parent.unwrap().name().as_str() == Ok("scf.if") => {
                        let mask = producer(parent.unwrap().operand_value(0).unwrap());
                        if mask.name().as_str() != Ok("arith.cmpi") {
                            continue;
                        }
                        assert_eq!(predicate(mask), IntegerComparisonPredicate::UnsignedGreaterThanOrEqual as i64);
                        "update"
                    }
                    _ => continue,
                };

                let depth = std::iter::successors(parent, |op| op.parent_operation().unwrap())
                    .filter(|parent| matches!(parent.name().as_str(), Ok("scf.for" | "scf.while")))
                    .count();
                events.push((event, depth));
            }

            // The grid stores the previous tile. The first update stores the full tile before its four masked
            // strips. A tile with no updates may still need a store after the grid loop.
            let store = |depth| ["store", "store", "drain"].map(|event| (event, depth));
            let mut expected = store(1).to_vec();
            expected.extend(store(2));
            expected.push(("join", 2));
            expected.extend([("update", 2); 4]);
            expected.extend(store(0));
            assert_eq!(events, expected);
            assert!(module.verify().unwrap());
        }
    }

    #[cfg(feature = "xla")]
    #[test]
    #[ignore = "requires a GPU with compute capability 10.0 and PJRT_PLUGIN_CUDA_13_LIB"]
    fn test_blackwell_ragged_dot_deferred_store_gpu() {
        // The second group is empty and the third starts inside a row of tiles. Only the programs of that row update
        // their tiles after the full store. The programs outnumber the clusters that can run at once, and neighboring
        // tiles hold different values, so a tile that is stored late, twice or not at all gives a wrong result.
        let session = gpu_session();
        let [m, n, k, groups] = DEFERRED_SHAPE;
        let sizes = [700, 0, 1348];
        assert_eq!(sizes.len(), groups);
        let (inputs, expected) = product_case(DataType::F16, [m, n, k], Some(&sizes));
        let expected = matrix(DataType::F16, n, &expected);
        let expected = expected.storage_bytes();

        for blocks in [1, 2] {
            let definition = ragged_dot(DEFERRED_SHAPE, [128 * blocks, 128, 64], Order::Grid);
            let (options, schedule) = schedule(&definition.verify().unwrap(), launch(blocks, 256), Traversal::Dynamic);
            let binding = KernelCompilerBinding::new_with_extensions::<_, _, GpuOperation>(
                Compiler,
                target(),
                options,
                schedule,
                MosaicGpuCustomCallAdapter,
                256,
            )
            .unwrap();
            let output = run_gpu_kernel(&session, &definition, binding, &inputs);
            assert_eq!(output.len(), expected.len());
            assert_eq!(output.iter().zip(expected).position(|(actual, expected)| actual != expected), None);
        }
    }

    #[test]
    fn test_tutorial_matmul_fixed_workers() {
        let context = MlirContext::new();
        let options = Options::default().with_tma(true);
        let definition = matmul(DataType::F16, [4096, 4096, 1600], [256, 256, 64], Order::Grid);
        let kernel = definition.verify().unwrap();
        let resident = KernelSchedule::new().with_persistent_workers(NonZeroUsize::new(37).unwrap());
        let key = |options: &Options| {
            let report = Compiler.report(&kernel, &target(), options, &resident);
            Compiler.code_generation_key(&target(), options, &report).unwrap()
        };
        let pinned = options.clone().with_launch(launch(2, 192));
        assert_eq!(key(&options), key(&pinned));
        for options in [&options, &pinned] {
            let module = Compiler.module(&context, &kernel, &target(), options, &resident).unwrap();
            let [gpu] = named_operations(&module, "gpu.launch");
            assert_eq!(constant(gpu.operand_value(1).unwrap()), 74);
            let _: [_; 16] = named_operations(&module, "nvvm.mbarrier.init");
            let _: [_; 3] = named_operations(&module, "nvvm.cluster.wait");
        }

        // Keep a pinned store warpgroup, a requested depth and a tighter scratch budget. With 129 or more
        // workers some pairs lack a second visit. A limit of 256 leaves the entire grid unchanged.
        let deferred = options.clone().with_launch(launch(2, 256));
        let depth = resident.with_pipeline_stages(NonZeroUsize::new(6).unwrap());
        let crowded = resident.with_persistent_workers(NonZeroUsize::new(129).unwrap());
        let full = resident.with_persistent_workers(NonZeroUsize::new(256).unwrap());
        let limited = resident.with_maximum_scratch_bytes(229560);
        let cases =
            [(&deferred, &resident), (&options, &depth), (&options, &crowded), (&options, &full), (&options, &limited)];
        for (choice, schedule) in cases {
            let module = Compiler.module(&context, &kernel, &target(), choice, schedule).unwrap();
            let _: [_; 13] = named_operations(&module, "nvvm.mbarrier.init");
        }
    }

    #[test]
    fn test_tutorial_matmul_shared_issuers() {
        let context = MlirContext::new();
        let snake = Order::Snake { minor_axis: 1, width: 5 };
        let resident = Traversal::Resident(37);
        for (order, traversal) in [(Order::Grid, Traversal::Static), (snake, resident)] {
            // The last rotation is partial, and the resident pairs do not all have the same number of visits.
            let definition = matmul(DataType::F16, [4096, 4096, 1600], [256, 256, 64], order);
            let kernel = definition.verify().unwrap();
            let (options, schedule) = schedule(&kernel, launch(2, 128), traversal);
            let module = Compiler.module(&context, &kernel, &target(), &options, &schedule).unwrap();
            let [gpu] = named_operations(&module, "gpu.launch");
            assert_eq!(
                constant(gpu.operand_value(1).unwrap()),
                if matches!(traversal, Traversal::Static) { 512 } else { 74 }
            );
            let _: [_; 3] = named_operations(&module, "nvvm.cluster.wait");
            let key = |schedule: &KernelSchedule| {
                let report = Compiler.report(&kernel, &target(), &options, schedule);
                Compiler.code_generation_key(&target(), &options, &report).unwrap()
            };
            assert_ne!(key(&schedule), key(&schedule.with_pipeline_stages(NonZeroUsize::new(6).unwrap())));
            let _: [_; 20] = named_operations(&module, "nvvm.mbarrier.init");
            let _: [_; 3] = named_operations(&module, "nvvm.cp.async.bulk.wait_group");
        }

        // A loop-local hint has the same force as a launch-wide pipeline depth.
        let definition = matmul(DataType::F16, [4096, 4096, 1600], [256, 256, 64], snake);
        let body = definition
            .body()
            .map_operations(|operation| {
                let mut operation = operation.clone();
                if let KernelOperation::Portable(ArrayIrOperation::While(while_loop)) = &mut operation {
                    *while_loop = (*while_loop).with_pipeline_stages(NonZeroUsize::new(6).unwrap());
                }
                Ok(operation)
            })
            .unwrap();
        let hinted = KernelDefinition::new(definition.operation().clone(), body).unwrap();
        let kernel = hinted.verify().unwrap();
        let (options, hints) = schedule(&kernel, launch(2, 128), resident);
        let module = Compiler.module(&context, &kernel, &target(), &options, &hints).unwrap();
        let _: [_; 5] = named_operations(&module, "nvvm.cluster.wait");

        // A pinned depth, a scratch limit that fits just the ordinary ring and a short contraction
        // must all keep the original launch and its per-visit joins.
        for (k, depth, limit) in [(1600, true, None), (1600, false, Some(229560)), (640, false, None)] {
            let definition = matmul(DataType::F16, [4096, 4096, k], [256, 256, 64], snake);
            let kernel = definition.verify().unwrap();
            let (options, mut schedule) = schedule(&kernel, launch(2, 128), resident);
            if depth {
                schedule = schedule.with_pipeline_stages(NonZeroUsize::new(6).unwrap());
            }
            if let Some(bytes) = limit {
                schedule = schedule.with_maximum_scratch_bytes(bytes);
            }
            let module = Compiler.module(&context, &kernel, &target(), &options, &schedule).unwrap();
            let [gpu] = named_operations(&module, "gpu.launch");
            assert_eq!(constant(gpu.operand_value(1).unwrap()), 74);
            let _: [_; 5] = named_operations(&module, "nvvm.cluster.wait");
            let _: [_; 3] = named_operations(&module, "nvvm.cp.async.bulk.wait_group");
        }
    }

    #[test]
    fn test_tutorial_matmul() {
        let snake = Order::Snake { minor_axis: 0, width: 1 };
        for (blocks, tiles, columns, k, order, launches) in [
            // `matmul0` to `matmul2`: One block runs all steps. With 128 threads it writes the accumulator in slabs of
            // 64 columns. With 192 threads, a warp of its own issues the products and each thread stores its row in
            // strips of 32 columns.
            (
                1,
                [3, 1],
                64,
                192,
                Order::Grid,
                vec![(128, Traversal::Static, 3, 0, 0), (192, Traversal::Static, 3, 0, 128)],
            ),
            // `matmul3` and `matmul4`: Two blocks share each tile. Resident clusters compute more than one tile.
            (
                2,
                [2, 2],
                128,
                128,
                Order::Grid,
                vec![(128, Traversal::Static, 8, 0, 0), (128, Traversal::Resident(3), 6, 1, 0)],
            ),
            // `matmul6`: Resident clusters follow a snake traversal.
            (2, [2, 2], 128, 128, snake, vec![(128, Traversal::Resident(3), 6, 1, 0)]),
        ] {
            let tile = [128 * blocks, columns, 64];
            let shape = [tiles[0] * tile[0], tiles[1] * tile[1], k];
            let definition = matmul(DataType::F16, shape, tile, order);
            assert_product(&definition, DataType::F16, shape, None);
            for (threads, traversal, launched, loops, issuer) in launches {
                assert_eq!(
                    GeneratedLaunch::new(&definition, launch(blocks, threads), traversal),
                    GeneratedLaunch {
                        blocks: launched,
                        blocks_per_cluster: blocks as i64,
                        dynamic: false,
                        loads: columns / 32,
                        overlapping_loads: 0,
                        slabs: if threads == 128 { columns / 64 } else { 0 },
                        events: matmul_events(loops, issuer, blocks),
                    },
                );
            }
        }
    }

    #[test]
    fn test_tutorial_matmul_buffered() {
        // Each tile alone would need 256 KiB to materialize its accumulator in shared memory. The full row fits
        // because each load converts its own rows and writes directly into its slice of the output.
        let definition = buffered_matmul([4096, 8192, 4096], [256, 256, 64]);
        let kernel = definition.verify().unwrap();
        let (options, schedule) = schedule(&kernel, launch(2, 128), Traversal::Static);
        Compiler.admit(&kernel, &target(), &options, &schedule).unwrap();

        for (blocks, width, tiles) in BUFFERED_CASES {
            let tile = [128 * blocks, width, width];
            let shape = [2 * tile[0], tiles * width, 2 * width];
            let definition = buffered_matmul(shape, tile);
            assert_product(&definition, DataType::F16, shape, None);

            // The compiler copies matrices with TMA only if their rows span 128 bytes. The program writes each tile to
            // a slice of its output window, so the threads store their own rows.
            let mut step = if width == 64 { vec![("copy", 0, 1), ("copy", 0, 1), ("wait", 0, 1)] } else { vec![] };
            step.resize(step.len() + width / 16, ("product", 0, 1));
            step.extend([("commit", 0, 1), (completion_wait(blocks), 0, blocks)]);
            assert_eq!(
                GeneratedLaunch::new(&definition, launch(blocks, 128), Traversal::Static),
                GeneratedLaunch {
                    blocks: 2 * blocks as i64,
                    blocks_per_cluster: blocks as i64,
                    dynamic: false,
                    loads: tiles * width / 32,
                    overlapping_loads: (tiles - 1) * width / 32,
                    slabs: 0,
                    events: vec![vec![(0, step.clone()), (1, step)]; tiles].concat(),
                },
            );
        }
    }

    #[cfg(feature = "xla")]
    #[test]
    #[ignore = "requires a Blackwell GPU and PJRT_PLUGIN_CUDA_13_LIB"]
    fn test_tutorial_matmul_buffered_gpu() {
        let session = gpu_session();

        for (blocks, width, tiles) in BUFFERED_CASES {
            let tile = [128 * blocks, width, width];
            let [m, n, k] = [2 * tile[0], tiles * width, 2 * width];
            let definition = buffered_matmul([m, n, k], tile);
            let inputs =
                vec![matrix(DataType::F16, k, &elements(m * k, 1)), matrix(DataType::F16, n, &elements(k * n, 2))];
            let expected = definition.interpret(inputs.clone(), 2).unwrap().remove(0);
            let expected = expected.storage_bytes();

            // A single resident worker runs both programs with the same tensor memory allocations.
            for traversal in [Traversal::Static, Traversal::Resident(1)] {
                let (options, schedule) = schedule(&definition.verify().unwrap(), launch(blocks, 128), traversal);
                let binding = KernelCompilerBinding::new_with_extensions::<_, _, GpuOperation>(
                    Compiler,
                    target(),
                    options,
                    schedule,
                    MosaicGpuCustomCallAdapter,
                    2,
                )
                .unwrap();
                let output = run_gpu_kernel(&session, &definition, binding, &inputs);

                // All sums are small integers, so the compiled kernel and the interpreter must agree exactly. Report
                // the position of the first wrong byte, since a comparison of the buffers would print both.
                assert_eq!(output.len(), expected.len());
                assert_eq!(output.iter().zip(expected).position(|(actual, expected)| actual != expected), None);
            }
        }
    }

    #[test]
    fn test_tutorial_matmul_snake_traversal() {
        // Each strip holds two rows of tiles. The last one is narrower, and the second one runs from right to left.
        let order = Order::Snake { minor_axis: 0, width: 2 };
        let definition = matmul(DataType::F16, [5 * 128, 3 * 64, 128], [128, 64, 64], order);
        let window = definition.operation().parameters()[2].mapping();
        let mut visits = [[0; 3]; 5];
        for program in 0..15 {
            let coordinate = DimensionValue::constant(program).unwrap();
            let tile = window.evaluate(&[coordinate], &[5 * 128, 3 * 64]).unwrap();
            visits[tile.starts()[0] / 128][tile.starts()[1] / 64] = program;
        }
        assert_eq!(visits, [[0, 2, 4], [1, 3, 5], [10, 8, 6], [11, 9, 7], [12, 13, 14]]);
    }
}
