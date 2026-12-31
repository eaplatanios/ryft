//! Matrix products of the tensor cores, which [`MatrixProduct`] describes, and their operands in shared memory.

use std::fmt::{Debug, Formatter};
use std::marker::PhantomData;

use crate::CudaTensorMapSwizzle;
use crate::kernels::ptx::instructions::tensor_cores::{
    ProductInput, ProductOperation, TensorCoreGroup, TensorCoreOperation,
};
use crate::kernels::ptx::instructions::warps::ShuffleMode;
use crate::kernels::ptx::instructions::{Operand, Operation};
use crate::kernels::ptx::tensor_memory::{STEP_COLUMNS, TensorColumns};
use crate::kernels::ptx::types::{ElementType, HalfPrecision, Pair, Shared};
use crate::kernels::ptx::values::{Coordinate, Pointer, Predicate, Value};

/// Number of elements that one instruction contracts.
const STEP_ELEMENTS: u32 = 2 * STEP_COLUMNS;

/// Size of an element of either input in bytes.
const ELEMENT_BYTES: u32 = 2;

/// Alignment of the first column of a result. B200 reports a misaligned address for other columns.
const RESULT_ALIGNMENT: u32 = 2;

/// Alignment of the first column of a left-hand side input in tensor memory. B200 reports a misaligned address for
/// other columns.
const LEFT_ALIGNMENT: u32 = 4;

/// Unit of addresses and offsets in matrix descriptors in bytes.
const DESCRIPTOR_UNIT_BYTES: u32 = 16;

/// Dimension along which the elements of a matrix in shared memory are contiguous.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum MatrixOrder {
    /// Contracted dimension, which the inputs share (i.e., K-major). A row-major left-hand side input has this order.
    Contracted,

    /// Rows of the left-hand side input or columns of the right-hand side input (i.e., MN-major). A row-major
    /// right-hand side input has this order.
    Outer,
}

impl CudaTensorMapSwizzle {
    /// Returns the position of a chunk of 16 bytes within its row, as the table of [`Self::permute_offset`] shows.
    ///
    /// # Parameters
    ///
    ///   - `row`: Number of the row, counted from an address that is a multiple of eight spans.
    ///   - `chunk`: Index of the chunk in the row without a swizzle.
    #[track_caller]
    pub fn chunk_position<I: Coordinate>(self, row: I, chunk: u32) -> I {
        let (group, patterns) = match self {
            Self::None => (row, 1),
            Self::Bytes32 => (row / 4, 2),
            Self::Bytes64 => (row / 2, 4),
            Self::Bytes128 => (row, 8),
        };

        (group % patterns) ^ chunk
    }
}

/// Arrangement of one input of a matrix product in the shared memory of a block. Both a [`MatrixProduct`] and a
/// [`RegisterMatrix`](crate::kernels::ptx::RegisterMatrix) use it.
///
/// The matrix consists of slabs. A slab is as wide as the swizzle span along the contiguous dimension and contains the
/// full extent of the other dimension. The swizzle then permutes the chunks of 16 bytes in each row of a slab as
/// [`CudaTensorMapSwizzle::permute_offset`] shows. A bulk copy with a
/// [`CudaTensorMapLayout`](crate::CudaTensorMapLayout) of the same swizzle writes one slab, or several slabs in this
/// order if its third tile dimension counts them.
///
/// Without a swizzle, a slab is only 16 bytes wide. A copy whose tile is wider than that writes complete rows instead,
/// so its result does not have this layout. Use a swizzle or tiles with a first dimension of 16 bytes.
///
/// ```text
///   contiguous dimension ──▶
///  ┌─ slab 0 ─┬─ slab 1 ─┐       shared memory
///  │ row 0    │ row 0    │       ┌───────────────────┬───────────────────┐
///  │ row 1    │ row 1    │  ──▶  │ slab 0: row 0, 1… │ slab 1: row 0, 1… │
///  │ ...      │ ...      │       └───────────────────┴───────────────────┘
///  └──────────┴──────────┘
/// ```
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct SharedMatrixLayout {
    /// Contiguous dimension.
    order: MatrixOrder,

    /// Permutation within each row of a slab.
    swizzle: CudaTensorMapSwizzle,

    /// Rows of the left-hand side input or columns of the right-hand side input in one block.
    extent: u32,

    /// Extent of the contracted dimension.
    contracted: u32,
}

impl SharedMatrixLayout {
    /// Creates the layout of a matrix of 16-bit elements.
    ///
    /// # Parameters
    ///
    ///   - `order`: Contiguous dimension.
    ///   - `swizzle`: Permutation that the copy into shared memory applies.
    ///   - `extent`: Number of rows of the left-hand side input or columns of the right-hand side input that one block
    ///     holds. For a pair of blocks, this is half of the extent of the product.
    ///   - `contracted`: Extent of the contracted dimension, which is a multiple of 16.
    pub const fn new(order: MatrixOrder, swizzle: CudaTensorMapSwizzle, extent: u32, contracted: u32) -> Self {
        Self { order, swizzle, extent, contracted }
    }

    /// Returns the size of the matrix in bytes.
    pub const fn size_bytes(self) -> u32 {
        let (major, rows) = self.extents();
        (major * ELEMENT_BYTES).next_multiple_of(self.span_bytes()) * rows
    }

    /// Returns the alignment of the first byte that the descriptor requires, which is the period of the swizzle.
    pub const fn alignment(self) -> u32 {
        match self.swizzle {
            CudaTensorMapSwizzle::None => DESCRIPTOR_UNIT_BYTES,
            _ => 8 * self.span_bytes(),
        }
    }

    /// Returns the number of products that contract the complete matrix.
    pub const fn steps(self) -> u32 {
        self.contracted / STEP_ELEMENTS
    }

    /// Returns the distance in bytes from the start of the matrix to the element with index `outer` along the rows of
    /// the left-hand side input or the columns of the right-hand side input and index `contracted` along the contracted
    /// dimension.
    ///
    /// This includes the swizzle. [`CudaTensorMapSwizzle::permute_offset`] shows its pattern, and
    /// [`CudaTensorMapSwizzle::chunk_position`] applies it to device values.
    pub const fn offset_bytes(self, outer: u32, contracted: u32) -> u32 {
        let (major, minor) = match self.order {
            MatrixOrder::Contracted => (contracted, outer),
            MatrixOrder::Outer => (outer, contracted),
        };

        let (_, rows) = self.extents();
        let span = self.span_bytes();
        let position = major * ELEMENT_BYTES;
        self.swizzle.permute_offset((position / span * rows + minor) * span + position % span)
    }

    /// Returns the contiguous dimension.
    pub(super) const fn order(self) -> MatrixOrder {
        self.order
    }

    /// Returns the extent of the dimension that the inputs do not share.
    pub(super) const fn extent(self) -> u32 {
        self.extent
    }

    /// Returns the number of rows of a slab.
    pub(super) const fn slab_rows(self) -> u32 {
        self.extents().1
    }

    /// Returns the extent of the contiguous dimension and the number of rows of a slab.
    const fn extents(self) -> (u32, u32) {
        match self.order {
            MatrixOrder::Contracted => (self.contracted, self.extent),
            MatrixOrder::Outer => (self.extent, self.contracted),
        }
    }

    /// Returns the width of a slab in bytes.
    pub(super) const fn span_bytes(self) -> u32 {
        match self.swizzle {
            CudaTensorMapSwizzle::None => 16,
            CudaTensorMapSwizzle::Bytes32 => 32,
            CudaTensorMapSwizzle::Bytes64 => 64,
            CudaTensorMapSwizzle::Bytes128 => 128,
        }
    }

    /// Returns the distance from the start of the matrix to the first element of a step. The hardware applies the
    /// swizzle on its own, so this distance ignores it.
    const fn step_offset_bytes(self, step: u32) -> u32 {
        let first = step * STEP_ELEMENTS;
        let (_, rows) = self.extents();
        let span = self.span_bytes();
        match self.order {
            MatrixOrder::Contracted => first * ELEMENT_BYTES / span * rows * span + first * ELEMENT_BYTES % span,
            MatrixOrder::Outer => first * span,
        }
    }

    /// Returns the low and high halves of the matrix descriptor of a step, without the address of the matrix.
    ///
    /// The fields are part of the PTX specification of `tcgen05`. The low half holds the address and the leading
    /// dimension stride, and the high half holds the other stride and the swizzle.
    const fn descriptor(self, step: u32) -> [u32; 2] {
        let (major, rows) = self.extents();
        let span = self.span_bytes();
        let (leading, stride) = match (self.order, self.swizzle) {
            (MatrixOrder::Contracted, CudaTensorMapSwizzle::None) => {
                // Without a swizzle, the leading stride leads to the next 16 bytes of the contracted dimension.
                (rows * span, 8 * span)
            }
            (MatrixOrder::Contracted, _) => {
                // The hardware ignores the leading stride here, and the specification asks for a value of one unit.
                (DESCRIPTOR_UNIT_BYTES, 8 * span)
            }
            (MatrixOrder::Outer, CudaTensorMapSwizzle::None) => {
                // Without a swizzle, the two strides exchange their roles.
                (8 * span, rows * span)
            }
            (MatrixOrder::Outer, _) if major * ELEMENT_BYTES <= span => {
                // A single slab has no successor to which a stride could lead.
                (0, 8 * span)
            }
            (MatrixOrder::Outer, _) => (rows * span, 8 * span),
        };

        let swizzle = match self.swizzle {
            CudaTensorMapSwizzle::None => 0,
            CudaTensorMapSwizzle::Bytes128 => 2,
            CudaTensorMapSwizzle::Bytes64 => 4,
            CudaTensorMapSwizzle::Bytes32 => 6,
        };

        let version = 1;
        [
            (self.step_offset_bytes(step) / DESCRIPTOR_UNIT_BYTES) | ((leading / DESCRIPTOR_UNIT_BYTES) << 16),
            (stride / DESCRIPTOR_UNIT_BYTES) | (version << 14) | (swizzle << 29),
        ]
    }

    /// Checks that the hardware supports the extents.
    pub(super) fn validate(self) -> Result<(), String> {
        let Self { extent, contracted, .. } = self;
        if extent == 0 || !extent.is_multiple_of(8) {
            return Err(format!("the extent of a matrix in shared memory is a positive multiple of 8, got {extent}"));
        }

        if contracted == 0 || !contracted.is_multiple_of(STEP_ELEMENTS) {
            return Err(format!("the contracted extent is a positive multiple of {STEP_ELEMENTS}, got {contracted}"));
        }

        Ok(())
    }
}

/// Matrix in shared memory from which products read. It names one step of the contraction, initially the first.
pub struct SharedMatrix<'k, T> {
    /// Start of the matrix in units of 16 bytes.
    start: Value<'k, u32>,

    /// Arrangement of the elements.
    layout: SharedMatrixLayout,

    /// Step that a product reads.
    step: u32,

    /// Matrix descriptor of the step.
    descriptor: Value<'k, u64>,

    /// Memory operand of the complete matrix for the verifier.
    memory: Operand,

    /// Element type.
    marker: PhantomData<T>,
}

impl<'k, T: HalfPrecision> SharedMatrix<'k, T> {
    /// Describes the matrix that starts at `pointer`, which must be a multiple of [`SharedMatrixLayout::alignment`].
    ///
    /// For a pair of blocks, both must store their halves at the same offset.
    #[track_caller]
    pub fn new(pointer: Pointer<'k, Shared, T>, layout: SharedMatrixLayout) -> Self {
        let kernel = pointer.kernel();
        if let Err(message) = layout.validate() {
            kernel.fail("tcgen05.mma", message);
        }

        // Descriptors hold only 18 bits of an address. The bits above can contain the rank of the block.
        let memory = pointer.memory("tcgen05.mma", layout.size_bytes(), layout.alignment());
        let address = Value::<u32>::from_operand(kernel, Operand::Register(pointer.address()));
        Self::with_start(address.extract_bits(4, 14), layout, 0, memory)
    }

    /// Returns the part of the matrix with elements `16 * index..16 * (index + 1)` of the contracted dimension.
    ///
    /// This function computes the descriptor of the step. Call it before [`KernelBuilder::when`] to keep only the
    /// product under the predicate.
    ///
    /// [`KernelBuilder::when`]: crate::kernels::ptx::KernelBuilder::when
    #[track_caller]
    pub fn step(self, index: u32) -> Self {
        if index >= self.layout.steps() {
            let message = format!("step {} is outside the {} steps of the matrix", index, self.layout.steps());
            self.start.kernel().fail("step", message);
            return self;
        }

        Self::with_start(self.start, self.layout, index, self.memory)
    }

    /// Returns the same matrix with the address that the first thread of the warp holds.
    ///
    /// All threads of the warp must call this function together. Tensor cores read descriptors from registers that a
    /// warp shares. If the address depends on a loop, the assembler can fail to see that the threads agree, and then
    /// moves every descriptor before every product. This function proves it.
    #[track_caller]
    pub fn broadcast(self) -> Self {
        Self::with_start(self.start.shuffle(ShuffleMode::Index, 0), self.layout, self.step, self.memory)
    }

    /// Creates the handle of a step of the matrix that starts at `start`, which counts units of 16 bytes.
    #[track_caller]
    fn with_start(start: Value<'k, u32>, layout: SharedMatrixLayout, step: u32, memory: Operand) -> Self {
        let [low, high] = layout.descriptor(step);
        let descriptor = (start + low).concatenate(high);
        Self { start, layout, step, descriptor, memory, marker: PhantomData }
    }
}

impl<T> Copy for SharedMatrix<'_, T> {}

impl<T> Clone for SharedMatrix<'_, T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Debug for SharedMatrix<'_, T> {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        let Self { layout, step, .. } = self;
        formatter
            .debug_struct("SharedMatrix")
            .field("layout", layout)
            .field("step", step)
            .finish_non_exhaustive()
    }
}

/// Left-hand side input of a [`MatrixProduct`].
#[derive(Copy, Clone, Debug)]
pub enum LeftMatrix<'k, T> {
    /// Matrix in shared memory.
    Shared(SharedMatrix<'k, T>),

    /// Matrix in tensor memory. Each word holds two elements that are adjacent along the contracted dimension.
    Tensor(TensorColumns<'k, Pair<T>>),
}

impl<T: HalfPrecision> LeftMatrix<'_, T> {
    /// Returns the part of the matrix with elements `16 * index..16 * (index + 1)` of the contracted dimension.
    /// See [`SharedMatrix::step`] and [`TensorColumns::step`].
    #[track_caller]
    pub fn step(self, index: u32) -> Self {
        match self {
            Self::Shared(matrix) => Self::Shared(matrix.step(index)),
            Self::Tensor(columns) => Self::Tensor(columns.step(index)),
        }
    }
}

impl<'k, T> From<SharedMatrix<'k, T>> for LeftMatrix<'k, T> {
    fn from(value: SharedMatrix<'k, T>) -> Self {
        Self::Shared(value)
    }
}

impl<'k, T> From<TensorColumns<'k, Pair<T>>> for LeftMatrix<'k, T> {
    fn from(value: TensorColumns<'k, Pair<T>>) -> Self {
        Self::Tensor(value)
    }
}

/// Shape of a matrix product `D = A * B` or `D = A * B + D` with `F16` or `BF16` inputs and an `f32` result.
///
/// One instruction contracts 16 elements, so a product with a larger contracted dimension takes a sequence of steps.
/// The shape holds the extents of `D`. The operands know everything else, and [`Self::issue`] derives the descriptors
/// of the instruction from them.
///
/// ```text
///                         N                                     operand  resides in
///                  ┌─────────────┐                              ───────  ────────────────────────
///               16 │ B, step `i` │                              A        shared or tensor memory
///                  └─────────────┘                              B        shared memory
///           16                                                  D        tensor memory
///        ┌───────┐ ┌─────────────┐
///        │  A,   │ │             │
///      M │ step  │ │      D      │
///        │  `i`  │ │             │
///        └───────┘ └─────────────┘
/// ```
///
/// A product of a [`TensorCoreGroup::BlockPair`] reads shared memory of both blocks at the same offsets. Each block
/// provides half of the rows of `A` and half of the columns of `B`.
///
/// GPUs without tensor memory multiply matrices in the registers of a warp (see
/// [`RegisterMatrix`](crate::kernels::ptx::RegisterMatrix)).
///
/// ```
/// use ryft_cuda::CudaTensorMapSwizzle;
/// use ryft_cuda::kernels::ptx::{
///     BF16, Cursor, Error, KernelSignature, MatrixOrder, MatrixProduct, Program, SharedMatrix, SharedMatrixLayout,
///     Target, TensorCoreGroup, TensorFence, WarpLayout,
/// };
///
/// # fn main() -> Result<(), Error> {
/// let program = Program::trace(&KernelSignature::new("product"), &WarpLayout::uniform(1), |k| {
///     let memory = k.tensor_memory(TensorCoreGroup::Block);
///     memory.allocate();
///     let result = memory.columns::<f32>(0..128);
///
///     // Both matrices store 64 contracted elements in each row of 128 bytes.
///     let layout = SharedMatrixLayout::new(MatrixOrder::Contracted, CudaTensorMapSwizzle::Bytes128, 128, 64);
///     let left = SharedMatrix::new(k.shared::<BF16>(128 * 64, 1024), layout);
///     let right = SharedMatrix::new(k.shared::<BF16>(128 * 64, 1024), layout);
///     let finished = k.transaction_barrier(1);
///     k.initialize_transaction_barriers();
///     // ... fill the matrices and wait until they are complete ...
///
///     k.tensor_fence(TensorFence::AfterSynchronization);
///     k.when(k.elect(), || {
///         let product = MatrixProduct::new(TensorCoreGroup::Block, 128, 128);
///         for step in 0..layout.steps() {
///             product.issue(result, left.step(step), right.step(step), k.predicate(step > 0));
///         }
///         memory.commit(finished);
///     });
///     let _ = finished.wait(Cursor::new(k));
///     k.tensor_fence(TensorFence::AfterSynchronization);
///     // ... load the result and wait for the loads ...
///
///     memory.release();
///     Ok(())
/// })?;
/// program.verify(Target::Sm100a)?;
/// # Ok(())
/// # }
/// ```
// TODO(eaplatanios): Hopper GPUs also read both inputs from shared memory, but their products (i.e., `wgmma`) leave the
//  result in the registers of a warpgroup. They need functions of their own next to this type.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct MatrixProduct {
    /// Blocks that hold the result.
    group: TensorCoreGroup,

    /// Rows of the result.
    rows: u32,

    /// Columns of the result.
    columns: u32,
}

impl MatrixProduct {
    /// Creates a product whose result has the given extents over all blocks of `group`.
    ///
    /// A single block supports 64 or 128 rows and up to 256 columns in multiples of 8. A pair supports 128 or 256 rows
    /// and up to 256 columns in multiples of 16.
    pub const fn new(group: TensorCoreGroup, rows: u32, columns: u32) -> Self {
        Self { group, rows, columns }
    }

    /// Returns the number of tensor memory columns that the result occupies in each block.
    pub const fn result_columns(self) -> u32 {
        if self.is_folded() { self.columns / 2 } else { self.columns }
    }

    /// Returns the rank of a block within the group and the row and column in its tensor memory that hold the element
    /// of the result with the given indices. The column is relative to the first column of the result. A left-hand
    /// side input in tensor memory has its rows in the same positions.
    ///
    /// | Group                          | Rows | Row in Tensor Memory                                              | Column             |
    /// | ------------------------------ | ---- | ----------------------------------------------------------------- | ------------------ |
    /// | [`TensorCoreGroup::Block`]     | 128  | `row`                                                             | `column`           |
    /// | [`TensorCoreGroup::Block`]     | 64   | `row % 16` of the 32 rows of warp `row / 16`                      | `column`           |
    /// | [`TensorCoreGroup::BlockPair`] | 256  | `row % 128`, block `row / 128`                                    | `column`           |
    /// | [`TensorCoreGroup::BlockPair`] | 128  | `row % 64`, or 64 more for columns from `N / 2`, block `row / 64` | `column % (N / 2)` |
    pub const fn result_position(self, row: u32, column: u32) -> (u32, u32, u32) {
        // The smaller product of one block uses only half of the rows, which it spreads over all warps.
        if matches!(self.group, TensorCoreGroup::Block) && self.rows == 64 {
            return (0, row / 16 * 32 + row % 16, column);
        }

        let rows = self.rows / self.group.blocks();
        let columns = self.result_columns();
        (row / rows, column / columns * rows + row % rows, column % columns)
    }

    /// Issues one step of the product from the executing thread.
    ///
    /// The product reads its inputs and writes `result` later. Products of one thread with the same shape and the same
    /// result columns happen in order. [`TensorMemory::commit`] reports when they are complete, and the inputs must
    /// stay unchanged until then. Call this function under [`KernelBuilder::elect`] so that exactly one thread issues
    /// the step. For a pair of blocks, only one of them issues it.
    ///
    /// [`KernelBuilder::elect`]: crate::kernels::ptx::KernelBuilder::elect
    /// [`TensorMemory::commit`]: crate::kernels::ptx::TensorMemory::commit
    ///
    /// # Parameters
    ///
    ///   - `result`: Columns of the result. Their number is [`Self::result_columns`], and the first one has an even
    ///     index.
    ///   - `left`: Step of the left-hand side input in shared memory or its eight columns in tensor memory, which
    ///     start at a multiple of four. In tensor memory, its rows have the positions that [`Self::result_position`]
    ///     returns. A pair with 128 rows reads each of them twice, so its input has to be stored in both positions.
    ///   - `right`: Step of the right-hand side input.
    ///   - `accumulate`: Whether to add the product to the old contents of `result` instead of replacing them.
    #[track_caller]
    pub fn issue<'k, T: HalfPrecision>(
        self,
        result: TensorColumns<'k, f32>,
        left: impl Into<LeftMatrix<'k, T>>,
        right: SharedMatrix<'k, T>,
        accumulate: Predicate<'k>,
    ) {
        let instruction = "tcgen05.mma";
        let left = left.into();
        let kernel = right.start.kernel();
        if let Err(message) = self.validate(result, left, right) {
            kernel.fail(instruction, message);
        }

        let address = result.memory().base();
        let (left_operand, left_order, left_input) = match left {
            LeftMatrix::Shared(matrix) => {
                (matrix.descriptor.operand(), matrix.layout.order, ProductInput::Shared(matrix.layout.size_bytes()))
            }
            LeftMatrix::Tensor(columns) => {
                (address.operand(), MatrixOrder::Contracted, ProductInput::Tensor(columns.range()))
            }
        };

        let descriptor = self.descriptor(T::TYPE, [left_order, right.layout.order]);
        let right_bytes = right.layout.size_bytes();
        let operation = ProductOperation::new(self.group, descriptor, result.range(), left_input, right_bytes);
        let mut inputs =
            vec![address.operand(), left_operand, right.descriptor.operand(), accumulate.operand(), right.memory];
        if let LeftMatrix::Shared(matrix) = left {
            inputs.push(matrix.memory);
        }

        kernel.record(Operation::TensorCore(TensorCoreOperation::Multiply(operation)), inputs);
    }

    /// Returns whether the result keeps the second half of its columns below the first half. The hardware arranges the
    /// smaller products of a pair of blocks like this to use all of its rows.
    const fn is_folded(self) -> bool {
        matches!(self.group, TensorCoreGroup::BlockPair) && self.rows == 128
    }

    /// Returns the instruction descriptor, whose fields are part of the PTX specification of `tcgen05`.
    fn descriptor(self, input: ElementType, [left, right]: [MatrixOrder; 2]) -> u32 {
        let input = u32::from(input == ElementType::BF16);

        // Bit 4 selects `f32` results.
        1 << 4
            | input << 7
            | input << 10
            | u32::from(left == MatrixOrder::Outer) << 15
            | u32::from(right == MatrixOrder::Outer) << 16
            | ((self.columns / 8) << 17)
            | ((self.rows / 16) << 24)
    }

    /// Checks the shape of the product and its operands.
    fn validate<T: HalfPrecision>(
        self,
        result: TensorColumns<'_, f32>,
        left: LeftMatrix<'_, T>,
        right: SharedMatrix<'_, T>,
    ) -> Result<(), String> {
        let Self { group, rows, columns } = self;
        let blocks = group.blocks();
        if rows != 64 * blocks && rows != 128 * blocks {
            let expected = [64 * blocks, 128 * blocks];
            return Err(format!("a product has {} or {} rows, got {}", expected[0], expected[1], rows));
        }

        if columns == 0 || columns > 256 || !columns.is_multiple_of(8 * blocks) {
            return Err(format!("a product has up to 256 columns in multiples of {}, got {}", 8 * blocks, columns));
        }

        if result.memory().group() != group {
            return Err("the product and its result belong to different groups of blocks".to_string());
        }

        if result.is_selected() || matches!(left, LeftMatrix::Tensor(columns) if columns.is_selected()) {
            return Err("a product needs tensor memory columns that are known while tracing".to_string());
        }

        let length = result.columns().len() as u32;
        if length != self.result_columns() {
            return Err(format!("the result needs {} columns, got {}", self.result_columns(), length));
        }

        let start = result.columns().start;
        if !start.is_multiple_of(RESULT_ALIGNMENT) {
            return Err(format!("the result starts at a multiple of {RESULT_ALIGNMENT} columns, got {start}"));
        }

        match left {
            LeftMatrix::Shared(matrix) if matrix.layout.extent != rows / blocks => {
                return Err(format!(
                    "the left-hand side input needs {} rows in each block, got {}",
                    rows / blocks,
                    matrix.layout.extent,
                ));
            }
            LeftMatrix::Tensor(input) => {
                let length = input.columns().len() as u32;
                if length != STEP_COLUMNS {
                    return Err(format!(
                        "the left-hand side input of one step has {STEP_COLUMNS} columns, got {length}",
                    ));
                }

                let start = input.columns().start;
                if !start.is_multiple_of(LEFT_ALIGNMENT) {
                    return Err(format!(
                        "the left-hand side input starts at a multiple of {LEFT_ALIGNMENT} columns, got {start}",
                    ));
                }

                if input.range().overlaps(result.range()) {
                    return Err("the result overlaps the left-hand side input".to_string());
                }
            }
            LeftMatrix::Shared(_) => {}
        }

        if right.layout.extent != columns / blocks {
            return Err(format!(
                "the right-hand side input needs {} columns in each block, got {}",
                columns / blocks,
                right.layout.extent,
            ));
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::array::from_fn;
    use std::ops::Range;

    use indoc::indoc;
    use pretty_assertions::assert_eq;

    use crate::kernels::ptx::tests::{Device, element, encode, error, instructions};
    use crate::kernels::ptx::{
        BF16, Cursor, Element, F16, Global, KernelBuilder, KernelSignature, Program, SpecialRegister, Target,
        TensorFence, WarpLayout,
    };

    use super::*;

    /// Layout with 128 rows or columns and 128 contracted elements.
    const fn layout(order: MatrixOrder, swizzle: CudaTensorMapSwizzle) -> SharedMatrixLayout {
        SharedMatrixLayout::new(order, swizzle, 128, 128)
    }

    /// Issues `product` with a left-hand side input of `rows` rows, a right-hand side input of `columns` columns and a
    /// result in `result_columns` columns. Returns the message of the first mistake.
    fn product_error<T: HalfPrecision>(product: MatrixProduct, [rows, columns, result_columns]: [u32; 3]) -> String {
        let program = Program::trace(&KernelSignature::new("test"), &WarpLayout::uniform(1), |k| {
            let result = k.tensor_memory(TensorCoreGroup::Block).columns(0..result_columns);
            let matrix = |extent| {
                let swizzle = CudaTensorMapSwizzle::Bytes128;
                let layout = SharedMatrixLayout::new(MatrixOrder::Contracted, swizzle, extent, 64);
                SharedMatrix::<T>::new(k.shared(layout.size_bytes() / 2, 1024), layout)
            };
            product.issue(result, matrix(rows), matrix(columns), k.predicate(false));
            Ok(())
        });
        error(program).2
    }

    #[test]
    fn test_cuda_tensor_map_swizzle_chunk_position() {
        // The host pattern places the same chunks.
        for (swizzle, span) in [
            (CudaTensorMapSwizzle::None, 32),
            (CudaTensorMapSwizzle::Bytes32, 32),
            (CudaTensorMapSwizzle::Bytes64, 64),
            (CudaTensorMapSwizzle::Bytes128, 128),
        ] {
            for (row, chunk) in (0..32).flat_map(|row| (0..span / 16).map(move |chunk| (row, chunk))) {
                let offset = swizzle.permute_offset(row * span + chunk * 16);
                assert_eq!(row * span + swizzle.chunk_position(row, chunk) * 16, offset, "{swizzle:?}");
            }
        }

        // A device value takes two or three instructions.
        assert_eq!(
            instructions(|_, data, sink| {
                let row = data.load();
                sink.keep([
                    CudaTensorMapSwizzle::Bytes64.chunk_position(row, 3),
                    CudaTensorMapSwizzle::Bytes128.chunk_position(row, 5),
                ]);
            }),
            indoc! {"
                ld.param.b64 %rd2, [test_data];
                ld.global.b32 %r1, [%rd2];
                shr.u32 %r2, %r1, 1;
                and.b32 %r3, %r2, 3;
                xor.b32 %r4, %r3, 3;
                and.b32 %r5, %r1, 7;
                xor.b32 %r6, %r5, 5;
            "},
        );
    }

    #[test]
    fn test_shared_matrix_layout_size_bytes() {
        assert_eq!(layout(MatrixOrder::Contracted, CudaTensorMapSwizzle::Bytes128).size_bytes(), 32_768);

        // A slab always has its full width.
        assert_eq!(
            SharedMatrixLayout::new(MatrixOrder::Outer, CudaTensorMapSwizzle::Bytes128, 16, 64).size_bytes(),
            8_192
        );
        assert_eq!(SharedMatrixLayout::new(MatrixOrder::Outer, CudaTensorMapSwizzle::None, 16, 64).size_bytes(), 2_048);
    }

    #[test]
    fn test_shared_matrix_layout_alignment() {
        assert_eq!(layout(MatrixOrder::Contracted, CudaTensorMapSwizzle::None).alignment(), 16);
        assert_eq!(layout(MatrixOrder::Contracted, CudaTensorMapSwizzle::Bytes32).alignment(), 256);
        assert_eq!(layout(MatrixOrder::Contracted, CudaTensorMapSwizzle::Bytes64).alignment(), 512);
        assert_eq!(layout(MatrixOrder::Contracted, CudaTensorMapSwizzle::Bytes128).alignment(), 1_024);
    }

    #[test]
    fn test_shared_matrix_layout_offset_bytes() {
        // Row 1 swaps neighboring chunks, and contracted index 64 starts the second slab.
        let contracted = layout(MatrixOrder::Contracted, CudaTensorMapSwizzle::Bytes128);
        assert_eq!(contracted.offset_bytes(0, 9), 18);
        assert_eq!(contracted.offset_bytes(1, 0), 128 + 16);
        assert_eq!(contracted.offset_bytes(7, 8), 7 * 128 + 6 * 16);
        assert_eq!(contracted.offset_bytes(8, 0), 1_024);
        assert_eq!(contracted.offset_bytes(0, 65), 16_384 + 2);

        // The other order exchanges the two indices.
        let outer = layout(MatrixOrder::Outer, CudaTensorMapSwizzle::Bytes128);
        assert_eq!(outer.offset_bytes(65, 9), contracted.offset_bytes(9, 65));

        // Every element has its own place in the matrix.
        for swizzle in [
            CudaTensorMapSwizzle::None,
            CudaTensorMapSwizzle::Bytes32,
            CudaTensorMapSwizzle::Bytes64,
            CudaTensorMapSwizzle::Bytes128,
        ] {
            let layout = SharedMatrixLayout::new(MatrixOrder::Contracted, swizzle, 24, 64);
            let mut offsets = (0..24 * 64).map(|index| layout.offset_bytes(index / 64, index % 64)).collect::<Vec<_>>();
            offsets.sort_unstable();
            assert_eq!(offsets, (0..24 * 64).map(|index| 2 * index).collect::<Vec<_>>());
        }
    }

    #[test]
    fn test_shared_matrix_layout_descriptor() {
        // These steps advance along a row of a slab and then to the next slab.
        let contracted = layout(MatrixOrder::Contracted, CudaTensorMapSwizzle::Bytes128);
        assert_eq!(
            [0, 1, 2, 3, 4, 7].map(|step| contracted.descriptor(step)),
            [
                [0x0001_0000, 0x4000_4040],
                [0x0001_0002, 0x4000_4040],
                [0x0001_0004, 0x4000_4040],
                [0x0001_0006, 0x4000_4040],
                [0x0001_0400, 0x4000_4040],
                [0x0001_0406, 0x4000_4040],
            ]
        );

        // These steps advance by 16 rows of a slab. The leading stride leads to the next slab if there is one.
        let outer = layout(MatrixOrder::Outer, CudaTensorMapSwizzle::Bytes128);
        assert_eq!(
            [0, 1, 7].map(|step| outer.descriptor(step)),
            [[0x0400_0000, 0x4000_4040], [0x0400_0080, 0x4000_4040], [0x0400_0380, 0x4000_4040],]
        );
        let outer = SharedMatrixLayout::new(MatrixOrder::Outer, CudaTensorMapSwizzle::Bytes128, 64, 128);
        assert_eq!(outer.descriptor(1), [0x0000_0080, 0x4000_4040]);

        // Narrower swizzles have shorter strides and other codes.
        let contracted = layout(MatrixOrder::Contracted, CudaTensorMapSwizzle::Bytes64);
        assert_eq!(contracted.descriptor(2), [0x0001_0200, 0x8000_4020]);
        let contracted = layout(MatrixOrder::Contracted, CudaTensorMapSwizzle::Bytes32);
        assert_eq!(contracted.descriptor(1), [0x0001_0100, 0xc000_4010]);

        // Without a swizzle, both strides matter in either order.
        let contracted = layout(MatrixOrder::Contracted, CudaTensorMapSwizzle::None);
        assert_eq!(contracted.descriptor(1), [0x0080_0100, 0x0000_4008]);
        let outer = layout(MatrixOrder::Outer, CudaTensorMapSwizzle::None);
        assert_eq!(outer.descriptor(1), [0x0008_0010, 0x0000_4080]);
    }

    #[test]
    fn test_shared_matrix_new() {
        let error = |layout: SharedMatrixLayout, alignment| {
            let program = Program::trace(&KernelSignature::new("test"), &WarpLayout::uniform(1), |k| {
                SharedMatrix::<BF16>::new(k.shared(8_192, alignment), layout);
                Ok(())
            });
            error(program).2
        };
        let swizzle = CudaTensorMapSwizzle::Bytes128;
        assert_eq!(
            error(SharedMatrixLayout::new(MatrixOrder::Contracted, swizzle, 12, 64), 1_024),
            "the extent of a matrix in shared memory is a positive multiple of 8, got 12",
        );
        assert_eq!(
            error(SharedMatrixLayout::new(MatrixOrder::Contracted, swizzle, 64, 72), 1_024),
            "the contracted extent is a positive multiple of 16, got 72",
        );
        assert_eq!(
            error(SharedMatrixLayout::new(MatrixOrder::Contracted, swizzle, 64, 64), 512),
            "the access needs an address that is a multiple of 1024 bytes, but only 512 is known",
        );
        assert_eq!(
            error(layout(MatrixOrder::Contracted, swizzle), 1_024),
            "the access to bytes 0..32768 is outside the allocation of 16384 bytes",
        );
    }

    #[test]
    fn test_shared_matrix_step() {
        let program = Program::trace(&KernelSignature::new("test"), &WarpLayout::uniform(1), |k| {
            let layout = SharedMatrixLayout::new(MatrixOrder::Contracted, CudaTensorMapSwizzle::Bytes128, 128, 64);
            SharedMatrix::<BF16>::new(k.shared(8_192, 1_024), layout).step(4);
            Ok(())
        });
        assert_eq!(error(program).2, "step 4 is outside the 4 steps of the matrix");
    }

    #[test]
    fn test_shared_matrix_broadcast() {
        // The first thread provides the address of the step, and the descriptor follows from it.
        let program = Program::trace(&KernelSignature::new("test"), &WarpLayout::uniform(1), |k| {
            let layout = SharedMatrixLayout::new(MatrixOrder::Contracted, CudaTensorMapSwizzle::Bytes128, 64, 64);
            let matrix = SharedMatrix::<BF16>::new(k.shared(4_096, 1_024), layout).step(1).broadcast();
            assert_eq!(matrix.step, 1);
            let output = k.shared::<u64>(1, 8);
            output.store(matrix.descriptor);
            Ok(())
        });
        let ptx = program.unwrap().verify(Target::Sm100a).unwrap().emit(None).unwrap();
        assert_eq!(
            ptx.text().rsplit_once(">;\n\n").unwrap().1,
            indoc! {"
                mov.b32 %r1, ryft_shared;
                bfe.u32 %r2, %r1, 4, 14;
                shfl.sync.idx.b32 %r3, %r2, 0, 31, -1;
                add.u32 %r4, %r3, 65538;
                mov.b64 %rd1, {%r4, 1073758272};
                st.shared.b64 [ryft_shared+8192], %rd1;
                ret;
            }
            "}
        );
    }

    #[test]
    fn test_left_matrix_step() {
        let program = Program::trace(&KernelSignature::new("test"), &WarpLayout::uniform(1), |k| {
            let layout = SharedMatrixLayout::new(MatrixOrder::Contracted, CudaTensorMapSwizzle::Bytes128, 128, 64);
            let shared = LeftMatrix::from(SharedMatrix::<BF16>::new(k.shared(8_192, 1_024), layout));
            assert!(matches!(shared.step(3), LeftMatrix::Shared(matrix) if matrix.step == 3));

            let columns = k.tensor_memory(TensorCoreGroup::Block).columns::<Pair<BF16>>(64..96);
            let tensor = LeftMatrix::from(columns);
            assert!(matches!(tensor.step(3), LeftMatrix::Tensor(columns) if columns.columns() == (88..96)));
            tensor.step(4);
            Ok(())
        });
        assert_eq!(error(program).2, "columns 32..40 are not part of a range of 32 columns");
    }

    #[test]
    fn test_matrix_product_result_position() {
        let position = |group, rows, row, column| MatrixProduct::new(group, rows, 128).result_position(row, column);
        assert_eq!(position(TensorCoreGroup::Block, 128, 127, 5), (0, 127, 5));
        assert_eq!(position(TensorCoreGroup::BlockPair, 256, 130, 5), (1, 2, 5));

        // A block with 64 rows gives 16 of them to each warp.
        assert_eq!(position(TensorCoreGroup::Block, 64, 15, 5), (0, 15, 5));
        assert_eq!(position(TensorCoreGroup::Block, 64, 63, 5), (0, 111, 5));

        // A pair with 128 rows keeps the second half of the columns below the first one.
        assert_eq!(MatrixProduct::new(TensorCoreGroup::BlockPair, 128, 128).result_columns(), 64);
        assert_eq!(position(TensorCoreGroup::BlockPair, 128, 70, 5), (1, 6, 5));
        assert_eq!(position(TensorCoreGroup::BlockPair, 128, 70, 69), (1, 70, 5));
    }

    #[test]
    fn test_matrix_product_issue() {
        let warps = WarpLayout::uniform(1).with_blocks_per_cluster(2);
        let program = Program::trace(&KernelSignature::new("test"), &warps, |k| {
            let swizzle = CudaTensorMapSwizzle::Bytes128;
            let left = SharedMatrix::<BF16>::new(k.shared(16_384, 1_024), layout(MatrixOrder::Contracted, swizzle));
            let right = SharedMatrix::<BF16>::new(k.shared(16_384, 1_024), layout(MatrixOrder::Outer, swizzle));

            // The barrier of each block receives the second commit of both blocks.
            let (own, common) = (k.transaction_barrier(1), k.transaction_barrier(2));
            k.initialize_transaction_barriers();
            let memory = k.tensor_memory(TensorCoreGroup::Block);
            memory.allocate();
            let (first, second) = (memory.columns::<f32>(0..128), memory.columns::<f32>(128..256));
            let weights = memory.columns::<Pair<BF16>>(256..320);

            let leader = k.elect();
            let product = MatrixProduct::new(TensorCoreGroup::Block, 128, 128);
            k.tensor_fence(TensorFence::AfterSynchronization);
            k.when(leader, || product.issue(first, left, left, k.predicate(false)));
            k.when(leader, || product.issue(second, weights.step(1), right, leader));
            k.when(leader, || memory.commit(own));
            k.when(leader, || memory.commit_to_blocks(common, 3u16));
            let _ = own.wait(Cursor::new(k));
            let _ = common.wait(Cursor::new(k));
            memory.release();
            Ok(())
        });
        let ptx = program.unwrap().verify(Target::Sm100a).unwrap().emit(None).unwrap();
        assert_eq!(
            ptx.text().rsplit_once(">;\n\n").unwrap().1,
            indoc! {"
                mov.b32 %r1, ryft_shared;
                bfe.u32 %r2, %r1, 4, 14;
                add.u32 %r3, %r2, 65536;
                mov.b64 %rd1, {%r3, 1073758272};
                add.u32 %r4, %r1, 32768;
                bfe.u32 %r5, %r4, 4, 14;
                add.u32 %r6, %r5, 67108864;
                mov.b64 %rd2, {%r6, 1073758272};
                mov.u32 %r7, %tid.x;
                setp.eq.u32 %p1, %r7, 0;
                @!%p1 bra $L2;
                mbarrier.init.shared.b64 [ryft_shared+65536], 1;
                mbarrier.init.shared.b64 [ryft_shared+65544], 2;
            $L2:
                fence.mbarrier_init.release.cluster;
                barrier.cluster.arrive.release;
                barrier.cluster.wait.acquire;
                mov.b32 %r8, 0;
                tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [ryft_shared+65552], 512;
                elect.sync _|%p2, -1;
                tcgen05.fence::after_thread_sync;
                @%p2 tcgen05.mma.cta_group::1.kind::f16 [%r8], %rd1, %rd1, 0x08200490, 0;
                @%p2 tcgen05.mma.cta_group::1.kind::f16 [%r8+128], [%r8+264], %rd2, 0x08210490, %p2;
                @%p2 tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [ryft_shared+65536];
                @!%p2 bra $L4;
                mov.b16 %rs1, 3;
                tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [ryft_shared+65544], %rs1;
            $L4:
            $L5:
                .pragma \"nounroll\";
                mbarrier.try_wait.parity.shared.b64 %p3, [ryft_shared+65536], 0, 10000000;
                @!%p3 bra.uni $L5;
            $L6:
            $L7:
                .pragma \"nounroll\";
                mbarrier.try_wait.parity.shared.b64 %p4, [ryft_shared+65544], 0, 10000000;
                @!%p4 bra.uni $L7;
            $L8:
                ld.shared.b32 %r9, [ryft_shared+65552];
                tcgen05.dealloc.cta_group::1.sync.aligned.b32 %r9, 512;
                ret;
            }
            "}
        );
    }

    #[test]
    fn test_matrix_product_descriptor() {
        let descriptor = |group, rows, columns, orders| {
            MatrixProduct::new(group, rows, columns).descriptor(ElementType::BF16, orders)
        };
        assert_eq!(
            descriptor(TensorCoreGroup::Block, 128, 128, [MatrixOrder::Contracted, MatrixOrder::Contracted]),
            0x0820_0490
        );
        assert_eq!(
            descriptor(TensorCoreGroup::Block, 128, 128, [MatrixOrder::Contracted, MatrixOrder::Outer]),
            0x0821_0490
        );
        assert_eq!(
            descriptor(TensorCoreGroup::BlockPair, 256, 128, [MatrixOrder::Contracted, MatrixOrder::Contracted]),
            0x1020_0490
        );
        assert_eq!(
            descriptor(TensorCoreGroup::BlockPair, 256, 128, [MatrixOrder::Contracted, MatrixOrder::Outer]),
            0x1021_0490
        );
        assert_eq!(
            descriptor(TensorCoreGroup::BlockPair, 128, 128, [MatrixOrder::Outer, MatrixOrder::Outer]),
            0x0821_8490
        );

        // Bit 7 and bit 10 distinguish the types of the inputs.
        let product = MatrixProduct::new(TensorCoreGroup::Block, 64, 8);
        assert_eq!(product.descriptor(ElementType::F16, [MatrixOrder::Contracted; 2]), 0x0402_0010);
    }

    #[test]
    fn test_matrix_product_validate() {
        let product = |rows, columns| MatrixProduct::new(TensorCoreGroup::Block, rows, columns);
        assert_eq!(product_error::<BF16>(product(96, 64), [96, 64, 64]), "a product has 64 or 128 rows, got 96");
        assert_eq!(
            product_error::<BF16>(product(64, 12), [64, 16, 12]),
            "a product has up to 256 columns in multiples of 8, got 12",
        );
        assert_eq!(
            product_error::<BF16>(MatrixProduct::new(TensorCoreGroup::BlockPair, 128, 64), [64, 32, 32]),
            "the product and its result belong to different groups of blocks",
        );
        assert_eq!(product_error::<F16>(product(64, 64), [64, 64, 32]), "the result needs 64 columns, got 32");
        assert_eq!(
            product_error::<F16>(product(64, 64), [128, 64, 64]),
            "the left-hand side input needs 64 rows in each block, got 128",
        );
        assert_eq!(
            product_error::<F16>(product(64, 64), [64, 32, 64]),
            "the right-hand side input needs 64 columns in each block, got 32",
        );

        // A left-hand side input in tensor memory has its own rules.
        let tensor_error = |result: u32, columns: Range<u32>| {
            let program = Program::trace(&KernelSignature::new("test"), &WarpLayout::uniform(1), |k| {
                let memory = k.tensor_memory(TensorCoreGroup::Block);
                let layout = SharedMatrixLayout::new(MatrixOrder::Contracted, CudaTensorMapSwizzle::Bytes128, 64, 64);
                let right = SharedMatrix::<BF16>::new(k.shared(4_096, 1_024), layout);
                let left = memory.columns::<Pair<BF16>>(columns.clone());
                product(64, 64).issue(memory.columns::<f32>(result..result + 64), left, right, k.predicate(false));
                Ok(())
            });
            error(program).2
        };
        assert_eq!(tensor_error(1, 128..136), "the result starts at a multiple of 2 columns, got 1");
        assert_eq!(tensor_error(0, 66..74), "the left-hand side input starts at a multiple of 4 columns, got 66");
        assert_eq!(tensor_error(0, 64..80), "the left-hand side input of one step has 8 columns, got 16");
        assert_eq!(tensor_error(0, 56..64), "the result overlaps the left-hand side input");

        // The columns of a product cannot depend on a device value.
        let program = Program::trace(&KernelSignature::new("test"), &WarpLayout::uniform(1), |k| {
            let memory = k.tensor_memory(TensorCoreGroup::Block);
            let layout = SharedMatrixLayout::new(MatrixOrder::Contracted, CudaTensorMapSwizzle::Bytes128, 64, 64);
            let matrix = SharedMatrix::<BF16>::new(k.shared(4_096, 1_024), layout);
            let candidates = [0, 64].map(|start| memory.columns::<f32>(start..start + 64));
            let result = TensorColumns::select(candidates, k.special(SpecialRegister::ClusterBlockCount));
            product(64, 64).issue(result, matrix, matrix, k.predicate(false));
            Ok(())
        });
        assert_eq!(error(program).2, "a product needs tensor memory columns that are known while tracing");
    }

    /// Roles of the device test.
    #[derive(Copy, Clone, Debug, PartialEq, Eq)]
    enum Role {
        /// Four warps that provide the inputs and read the result.
        Compute,

        /// Warp that allocates and multiplies.
        Matrix,
    }

    /// Product to compute on a device.
    #[derive(Copy, Clone, Debug)]
    struct ProductCase {
        /// Shape.
        product: MatrixProduct,

        /// Arrangement of the left-hand side input in shared memory, or [`None`] for tensor memory.
        left: Option<(MatrixOrder, CudaTensorMapSwizzle)>,

        /// Arrangement of the right-hand side input.
        right: (MatrixOrder, CudaTensorMapSwizzle),
    }

    /// Copies the image of a matrix for the executing block from global to shared memory with 128 threads.
    fn copy_image<'k>(
        k: KernelBuilder<'k>,
        input: Pointer<'k, Global, u32>,
        target: Pointer<'k, Shared, u32>,
        bytes: u32,
    ) {
        let input = input.offset(k.special(SpecialRegister::ClusterBlockRank) * (bytes / 4));
        let thread = k.special(SpecialRegister::ThreadIndex);
        k.repeat(k.value(0u32), |iteration, index| {
            let position = index * 128 + thread;
            k.when(position.less_than(bytes / 4), || target.offset(position).store(input.offset(position).load()));
            let next = index + 1;
            iteration.exit_when(next.equal(bytes.div_ceil(512)), next);
            next
        });
    }

    /// Computes `2 * A * B` in tensor memory with `2 * WORDS` contracted elements and compares it with integer
    /// arithmetic on the host. The result accumulates two complete products and replaces older contents.
    fn verify_product<T: HalfPrecision, const WORDS: usize>(device: &Device, case: ProductCase)
    where
        Pair<T>: Element,
    {
        let ProductCase { product, left, right } = case;
        let contracted = 2 * WORDS as u32;
        let blocks = product.group.blocks();
        let (rows, columns) = (product.rows / blocks, product.columns / blocks);
        let left_layout = left.map(|(order, swizzle)| SharedMatrixLayout::new(order, swizzle, rows, contracted));
        let right_layout = SharedMatrixLayout::new(right.0, right.1, columns, contracted);

        let mut signature = KernelSignature::new("product");
        let left_input = signature.pointer::<u32>("left", 16);
        let right_input = signature.pointer::<u32>("right", 16);
        let output = signature.pointer::<u32>("output", 16);
        let layout = WarpLayout::new()
            .with_role(0..4, Role::Compute)
            .with_role(4..5, Role::Matrix)
            .with_blocks_per_cluster(blocks);
        let program = Program::trace(&signature, &layout, |k| {
            let memory = k.tensor_memory(product.group);
            let result = memory.columns(130..130 + product.result_columns());
            let weights = memory.columns::<Pair<T>>(0..contracted / 2);
            let left_matrix = left_layout.map(|layout| {
                let pointer = k.shared::<u32>(layout.size_bytes() / 4, layout.alignment());
                (pointer, layout, SharedMatrix::<T>::new(pointer.cast(), layout))
            });
            let right_pointer = k.shared::<u32>(right_layout.size_bytes() / 4, right_layout.alignment());
            let right_matrix = SharedMatrix::<T>::new(right_pointer.cast(), right_layout);
            let finished = k.transaction_barrier(1);
            k.initialize_transaction_barriers();

            let start = k.named_barrier([Role::Compute, Role::Matrix]);
            let filled = k.named_barrier([Role::Compute, Role::Matrix]);
            let end = k.named_barrier([Role::Compute, Role::Matrix]);
            let rank = k.special(SpecialRegister::ClusterBlockRank);
            let thread = k.special(SpecialRegister::ThreadIndex);
            let words = result.reuse::<u32>(0..product.result_columns());

            // Every block waits until the other block of its pair gets here.
            let synchronize = || {
                if blocks > 1 {
                    k.arrive_at_cluster_barrier();
                    k.wait_for_cluster_barrier();
                }
            };

            k.on(Role::Compute, || {
                copy_image(k, k.parameter(right_input), right_pointer, right_layout.size_bytes());
                if let Some((pointer, layout, _)) = left_matrix {
                    copy_image(k, k.parameter(left_input), pointer, layout.size_bytes());
                }
                k.proxy_fence();

                start.join();
                k.tensor_fence(TensorFence::AfterSynchronization);
                for column in (0..product.result_columns()).step_by(8) {
                    words.store(column, [k.value(0x42c8_5640u32); 8]);
                }
                if left_matrix.is_none() {
                    let input = k.parameter(left_input).offset((rank * 128 + thread) * WORDS as u32);
                    let row = from_fn::<_, WORDS, _>(|index| input.offset(index as i64).load());
                    weights.store(0, row.map(|word| word.reinterpret::<Pair<T>>()));
                }
                k.wait_for_tensor_stores();
                k.tensor_fence(TensorFence::BeforeSynchronization);
                filled.join();
            });
            k.on(Role::Matrix, || {
                memory.allocate();
                start.join();
                filled.join();
            });

            synchronize();
            k.on(Role::Compute, || {
                let _ = finished.wait(Cursor::new(k));
                k.tensor_fence(TensorFence::AfterSynchronization);
                let output = k.parameter(output).offset((rank * 128 + thread) * product.result_columns());
                for column in (0..product.result_columns()).step_by(8) {
                    for (index, word) in words.load::<8>(column).into_iter().enumerate() {
                        output.offset(i64::from(column) + index as i64).store(word);
                    }
                }
                k.wait_for_tensor_loads();
                k.tensor_fence(TensorFence::BeforeSynchronization);
                end.join();
            });
            k.on(Role::Matrix, || {
                let leader = match product.group {
                    TensorCoreGroup::Block => k.elect(),
                    TensorCoreGroup::BlockPair => k.elect() & rank.equal(0),
                };
                let left = left_matrix.map_or(LeftMatrix::from(weights), |(_, _, matrix)| matrix.into());
                k.tensor_fence(TensorFence::AfterSynchronization);
                for step in 0..2 * right_layout.steps() {
                    let index = step % right_layout.steps();
                    let right = right_matrix.step(index);
                    k.when(leader, || product.issue(result, left.step(index), right, k.predicate(step > 0)));
                }
                k.when(leader, || match product.group {
                    TensorCoreGroup::Block => memory.commit(finished),
                    TensorCoreGroup::BlockPair => memory.commit_to_blocks(finished, 3u16),
                });
                end.join();
            });

            // The other block can still load, so both blocks release together.
            synchronize();
            k.on(Role::Compute, || {});
            k.on(Role::Matrix, || memory.release());
            Ok(())
        });

        // Arrange the inputs of each block exactly as the layouts describe.
        let image = |layout: SharedMatrixLayout, value: &dyn Fn(u32, u32) -> i32| {
            let mut elements = vec![0u16; (blocks * layout.size_bytes() / 2) as usize];
            for index in 0..blocks * layout.extent {
                let (block, outer) = (index / layout.extent, index % layout.extent);
                for step in 0..contracted {
                    let offset = block * layout.size_bytes() + layout.offset_bytes(outer, step);
                    elements[(offset / 2) as usize] = encode::<T>(value(index, step));
                }
            }
            elements
        };
        let left_image = match left_layout {
            Some(layout) => image(layout, &|row, step| element(row, step, 1)),
            None => {
                // Products ignore the rows of tensor memory that hold no part of the result.
                let mut elements = vec![encode::<T>(9); (blocks * 128 * contracted) as usize];
                for (row, column) in
                    (0..product.rows).flat_map(|row| [0, product.columns - 1].map(|column| (row, column)))
                {
                    let (block, position, _) = product.result_position(row, column);
                    for step in 0..contracted {
                        let index = (block * 128 + position) * contracted + step;
                        elements[index as usize] = encode::<T>(element(row, step, 1));
                    }
                }
                elements
            }
        };
        let left_buffer = device.upload(&left_image);
        let right_buffer = device.upload(&image(right_layout, &|column, step| element(step, column, 2)));
        let width = product.result_columns() as usize;
        let count = blocks as usize * 128 * width;
        let output_buffer = device.upload(&vec![0u32; count]);
        let arguments = vec![left_buffer.into(), right_buffer.into(), output_buffer.into()];
        device.launch(program.unwrap(), [blocks, 1, 1], arguments);

        let output = device.download::<u32>(output_buffer, count);
        for row in 0..product.rows {
            for column in 0..product.columns {
                let terms = (0..contracted).map(|step| element(row, step, 1) * element(step, column, 2));
                let expected = (2 * terms.sum::<i32>()) as f32;
                let (block, row_position, column_position) = product.result_position(row, column);
                let word = output[(block * 128 + row_position) as usize * width + column_position as usize];
                assert_eq!(word, expected.to_bits(), "row {row} and column {column} of {case:?}");
            }
        }
    }

    #[test]
    #[ignore = "requires a B200 and ptxas"]
    fn test_matrix_product_issue_gpu() {
        let device = Device::new();
        let block = |rows, columns| MatrixProduct::new(TensorCoreGroup::Block, rows, columns);
        let pair = |rows, columns| MatrixProduct::new(TensorCoreGroup::BlockPair, rows, columns);
        let orders = [MatrixOrder::Contracted, MatrixOrder::Outer];

        // Both orders on either side with every swizzle.
        for swizzle in [
            CudaTensorMapSwizzle::None,
            CudaTensorMapSwizzle::Bytes32,
            CudaTensorMapSwizzle::Bytes64,
            CudaTensorMapSwizzle::Bytes128,
        ] {
            for (left, right) in orders.into_iter().flat_map(|left| orders.map(|right| (left, right))) {
                for product in [block(128, 128), pair(256, 128), pair(128, 128)] {
                    let case = ProductCase { product, left: Some((left, swizzle)), right: (right, swizzle) };
                    verify_product::<BF16, 64>(&device, case);
                }
            }
        }

        // Both placements of the left-hand side input with other extents and types.
        let swizzle = CudaTensorMapSwizzle::Bytes128;
        for (left, right) in [None, Some((MatrixOrder::Contracted, swizzle))]
            .into_iter()
            .flat_map(|left| orders.map(|right| (left, (right, swizzle))))
        {
            for product in [
                block(128, 128),
                block(64, 128),
                block(128, 8),
                block(128, 72),
                pair(256, 48),
                pair(256, 256),
                pair(128, 64),
                pair(128, 256),
            ] {
                verify_product::<BF16, 64>(&device, ProductCase { product, left, right });
                verify_product::<F16, 32>(&device, ProductCase { product, left, right });
            }
        }
    }
}
