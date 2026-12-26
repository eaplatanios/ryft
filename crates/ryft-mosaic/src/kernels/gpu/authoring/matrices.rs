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
    /// input. Only an accumulator supports a [load](TmemOperation::Load). Pass the left input directly to
    /// [`TmemOperation::MmaFromTmem`] without a layout change or transpose.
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
                let operation = KernelOperation::Extension(GpuOperation::Tmem(TmemOperation::Load));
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
                let operation = KernelOperation::Extension(GpuOperation::Tmem(TmemOperation::Store));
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
    use pretty_assertions::assert_eq;

    use ryft_core::{ArrayType, Context, ConvertElementType};
    use ryft_kernels::{
        Grid, KernelCallOperation, KernelCompiler, KernelParameter, KernelParameterAccess, KernelSchedule,
    };

    use crate::kernels::gpu::scheduling::{LoopWork, Schedule};
    use crate::kernels::gpu::tests::wgmma_accumulate_definition;
    use crate::kernels::gpu::{Compiler, ExplicitKernel, Options, Target};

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

    #[test]
    fn test_matrix_ref_cells() {
        // Restore one packed row and write its transpose in the same cell order.
        let target = Target::new(10, 0).unwrap();
        let input = Array::matrix(2, 512, (0..1024).map(|n| (n / 64) as f32).collect::<Vec<_>>()).unwrap();
        for data_type in [DataType::BF16, DataType::F8E4M3FN] {
            let input = input.convert_element_type(data_type).unwrap();
            let operation = call(std::slice::from_ref(&input), ArrayType::new_static(data_type, [1, 512]));
            let (kernel, schedule) = ExplicitKernel::trace(operation, &target, |_, references, _| {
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
                let (kernel, schedule) = ExplicitKernel::trace(operation, &target, |_, references, _| {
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
    fn test_matrix_ref_wgmma() {
        // The packed left input represents eight ones and eight twos per row. The second panel of the transposed
        // weights selects only the first eight elements and gives each column a different multiplier.
        let target = Target::new(9, 0).unwrap().with_threads_per_block(128).unwrap();
        let left = (0..64)
            .flat_map(|row| if row % 8 < 4 { [[1.0f32; 8], [2.0; 8]].concat() } else { [[2.0; 8], [1.0; 8]].concat() });
        let right = (1..=8).flat_map(|column| [[-1.0f32; 16].as_slice(), &[column as f32; 8], &[0.0; 8]].concat());
        let inputs = [
            Array::matrix(64, 16, left.collect::<Vec<_>>()).unwrap(),
            Array::matrix(8, 32, right.collect::<Vec<_>>()).unwrap(),
        ]
        .map(|input| input.convert_element_type(DataType::F16).unwrap());
        let operation = call(&inputs, ArrayType::new_static(DataType::F32, [64, 8]));
        let (kernel, schedule) = ExplicitKernel::trace(operation, &target, |_, references, _| {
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
        let target = Target::new(9, 0).unwrap().with_threads_per_block(128).unwrap();
        let options = Options::default().with_loop_schedule(order);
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
}
