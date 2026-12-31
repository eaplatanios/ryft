//! Matrix products on the registers of a warp, which [`RegisterMatrix`] describes.

use std::array::from_fn;

use crate::kernels::ptx::builder::KernelBuilder;
use crate::kernels::ptx::instructions::register_products::RegisterProductOperation;
use crate::kernels::ptx::instructions::registers::SpecialRegister;
use crate::kernels::ptx::instructions::warps::ShuffleMode;
use crate::kernels::ptx::instructions::{AddressBase, InstructionFamily, Operand, Operation};
use crate::kernels::ptx::matrix_products::{MatrixOrder, SharedMatrixLayout};
use crate::kernels::ptx::types::{Element, HalfPrecision, Pair, Pairable, Shared};
use crate::kernels::ptx::values::{AnyValue, Carried, IntoValue, Pointer, Value};

/// Rows and columns of a block, which one instruction loads or stores. A thread holds eight of its elements.
const BLOCK_EXTENT: u32 = 16;

/// Distance after which the assignment of rows and of columns to threads repeats. In shared memory, this many elements
/// of half precision form one chunk of 16 bytes.
const CHUNK_ELEMENTS: u32 = 8;

/// Matrix in the registers of a warp, whose tensor cores multiply such matrices.
///
/// Unlike a [`MatrixProduct`](crate::kernels::ptx::MatrixProduct), these products need no tensor memory and work on
/// every [`Target`](crate::kernels::ptx::Target). They are ordinary instructions, so a result is available right away.
///
/// # Arrangement
///
/// Each thread holds two of every 16 rows and a quarter of the columns. Its elements form pairs of neighboring columns.
/// Thread `t` has row `t / 4` of each half of 8 rows and the columns `2 * (t % 4)` and `2 * (t % 4) + 1` of each block
/// of 8 columns:
///
/// ```text
///              columns
///           0 1   2 3   4 5   6 7    8 9  ...  14 15
///         ┌─────┬─────┬─────┬─────┬─────┬─────┬─────┐
///   row 0 │ t0  │ t1  │ t2  │ t3  │ t0  │ ... │ t3  │
///       1 │ t4  │ t5  │ t6  │ t7  │ t4  │ ... │ t7  │
///     ... │ ... │ ... │ ... │ ... │ ... │ ... │ ... │
///       7 │ t28 │ t29 │ t30 │ t31 │ t28 │ ... │ t31 │
///         ├─────┼─────┼─────┼─────┼─────┼─────┼─────┤
///       8 │ t0  │ t1  │ t2  │ t3  │ t0  │ ... │ t3  │
///     ... │ ... │ ... │ ... │ ... │ ... │ ... │ ... │
///      15 │ t28 │ t29 │ t30 │ t31 │ t28 │ ... │ t31 │
///         └─────┴─────┴─────┴─────┴─────┴─────┴─────┘
/// ```
///
/// Both inputs and the result of a product have this arrangement. The rows of an input are its outer dimension and the
/// columns its contracted dimension, as in [`SharedMatrixLayout`]. For the right-hand side input, this is the transpose
/// of the matrix `B` in `A * B`. A rounded result can therefore be the left-hand side input of the next product.
///
/// # Example
///
/// This kernel multiplies two matrices of 64 by 64 elements. Each of its four warps computes 16 rows of the result.
///
/// ```
/// # use ryft_cuda::CudaTensorMapSwizzle;
/// # use ryft_cuda::kernels::ptx::{
/// #     BF16, Cursor, Error, KernelSignature, MatrixOrder, Pair, ProductSide, Program, RegisterMatrix,
/// #     SharedMatrixLayout, SpecialRegister, Target, WarpLayout,
/// # };
/// # fn main() -> Result<(), Error> {
/// let mut signature = KernelSignature::new("product");
/// let left = signature.tensor_map("left");
/// let right = signature.tensor_map("right");
/// let result = signature.pointer::<f32>("result", 8);
///
/// let program = Program::trace(&signature, &WarpLayout::uniform(4), |k| {
///     // The tensor maps describe tiles of 64 by 64 elements with a swizzle of 128 bytes. The contracted dimension is
///     // contiguous in both matrices.
///     let layout = SharedMatrixLayout::new(MatrixOrder::Contracted, CudaTensorMapSwizzle::Bytes128, 64, 64);
///     let inputs = [left, right].map(|map| k.parameter(map).tiles::<BF16, 2>([64, 64]));
///     let buffers = [(); 2].map(|()| k.shared::<BF16>(64 * 64, layout.alignment()));
///     let full = k.transaction_barrier(1);
///     k.initialize_transaction_barriers();
///
///     let warp = k.special(SpecialRegister::WarpIndex);
///     k.when(k.special(SpecialRegister::ThreadIndex).equal(0), || {
///         full.arrive_expecting(2 * layout.size_bytes());
///         for (tiles, buffer) in inputs.into_iter().zip(buffers) {
///             tiles.load([k.value(0), k.value(0)], buffer, full);
///         }
///     });
///     let _ = full.wait(Cursor::new(k));
///
///     let first_row = warp * 16;
///     let mut product = RegisterMatrix::zeros(k, 16, 64);
///     for step in 0..layout.steps() {
///         let left = RegisterMatrix::load(ProductSide::Left, buffers[0], layout, first_row, 16, step);
///         let right = RegisterMatrix::load(ProductSide::Right, buffers[1], layout, 0, 64, step);
///         product = product.add_product(&left, &right);
///     }
///
///     let result = k.parameter(result);
///     product.for_each(|position, pair| {
///         let index = (first_row + position.row()) * 64 + position.column();
///         result.offset(index).cast::<Pair<f32>>().store(pair);
///     });
///     Ok(())
/// })?;
/// program.verify(Target::Sm121)?;
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Debug)]
pub struct RegisterMatrix<'k, T> {
    /// Builder that records the kernel.
    kernel: KernelBuilder<'k>,

    /// Number of rows, which is a multiple of 16.
    rows: u32,

    /// Number of columns, which is a multiple of 16.
    columns: u32,

    /// Pairs of the executing thread in each block of 16 by 16 elements, with the blocks in row-major order. In a
    /// block, the two pairs of the first 8 columns come first, and the pair in the smaller row precedes the other one.
    blocks: Vec<[Value<'k, Pair<T>>; 4]>,
}

impl<'k, T: HalfPrecision + Pairable> RegisterMatrix<'k, T>
where
    Pair<T>: Element,
{
    /// Loads rows `first_row..first_row + rows` and the elements `16 * step..16 * (step + 1)` of the contracted
    /// dimension of a matrix in shared memory.
    ///
    /// All threads of the warp must call this function together. The verifier does not know what the memory contains,
    /// as for a [`SharedMatrix`](crate::kernels::ptx::SharedMatrix).
    ///
    /// # Parameters
    ///
    ///   - `side`: Side of the products that read the matrix. This changes only how fast they are.
    ///   - `pointer`: Start of the matrix, which must be a multiple of [`SharedMatrixLayout::alignment`]. The threads
    ///     of the warp must agree on it.
    ///   - `layout`: Arrangement of the matrix in shared memory.
    ///   - `first_row`: First index along the outer dimension. The threads of the warp must agree on it, and it must
    ///     be known to be a multiple of 16. This holds for `index * 16`, but not for a loop state that grows by 16.
    ///     A value of the device is not compared with the extent of the matrix, so the author ensures that all rows
    ///     exist.
    ///   - `rows`: Number of rows, which is a multiple of 16.
    ///   - `step`: Index of the elements along the contracted dimension.
    // TODO(eaplatanios): On Ampere and Ada GPUs, shared memory needs asynchronous copies of 16 bytes (i.e., `cp.async`)
    //  from the threads of a warp, because they have no bulk copies.
    #[track_caller]
    pub fn load(
        side: ProductSide,
        pointer: Pointer<'k, Shared, T>,
        layout: SharedMatrixLayout,
        first_row: impl IntoValue<'k, u32>,
        rows: u32,
        step: u32,
    ) -> Self {
        let kernel = pointer.kernel();
        let transposed = layout.order() == MatrixOrder::Outer;
        let operation = RegisterProductOperation::Load { transposed };
        let first_row = first_row.into_value(kernel);
        if let Err(message) = validate_rows(layout, first_row, rows) {
            kernel.fail(&operation.mnemonic(), message);
            return Self::empty(kernel);
        }

        if step >= layout.steps() {
            let message = format!("step {} is outside the {} steps of the matrix", step, layout.steps());
            kernel.fail(&operation.mnemonic(), message);
            return Self::empty(kernel);
        }

        let start = matrix_start(&operation, pointer, layout);
        let mut blocks = Vec::new();
        for block in 0..rows / BLOCK_EXTENT {
            let memory = chunk_memory(&operation, side, pointer, layout, first_row, block, step);
            let inputs = vec![memory, start, first_row.operand()];
            let registers = kernel.record(Operation::RegisterProduct(operation), inputs);
            let pair = |index: usize| Value::from_operand(kernel, Operand::Register(registers[index]));
            blocks.push(side.register_order().map(pair));
        }

        Self { kernel, rows, columns: BLOCK_EXTENT, blocks }
    }

    /// Stores the matrix into the rows of shared memory that start at `first_row`. The columns become the contracted
    /// dimension of `layout`, and both must have the same extent.
    ///
    /// The requirements for the pointer, the first row and the calling threads are those of [`Self::load`]. The other
    /// rules for shared memory are those of [`Pointer::store`]. For example, a bulk copy needs a
    /// [`KernelBuilder::proxy_fence`] before it reads the result.
    // TODO(eaplatanios): Ampere and Ada GPUs have no `stmatrix`, so each thread has to store its pairs on its own
    //  there.
    #[track_caller]
    pub fn store(
        &self,
        pointer: Pointer<'k, Shared, T>,
        layout: SharedMatrixLayout,
        first_row: impl IntoValue<'k, u32>,
    ) {
        let transposed = layout.order() == MatrixOrder::Outer;
        let operation = RegisterProductOperation::Store { transposed };
        let first_row = first_row.into_value(self.kernel);
        if let Err(message) = validate_rows(layout, first_row, self.rows) {
            return self.kernel.fail(&operation.mnemonic(), message);
        }

        let contracted = layout.steps() * BLOCK_EXTENT;
        if self.columns != contracted {
            let message = format!("{} columns do not fill {} contracted elements", self.columns, contracted);
            return self.kernel.fail(&operation.mnemonic(), message);
        }

        let start = matrix_start(&operation, pointer, layout);

        // The result of a product is often also the left-hand side input of the next one.
        let side = ProductSide::Left;
        for (index, pairs) in self.blocks.iter().enumerate() {
            let (block, step) = (index as u32 / layout.steps(), index as u32 % layout.steps());
            let memory = chunk_memory(&operation, side, pointer, layout, first_row, block, step);
            let mut inputs = vec![memory, start, first_row.operand()];
            inputs.extend(side.register_order().map(|index| pairs[index].operand()));
            self.kernel.record(Operation::RegisterProduct(operation), inputs);
        }
    }
}

impl<'k> RegisterMatrix<'k, f32> {
    /// Creates a matrix of zeros. Both extents are multiples of 16.
    #[track_caller]
    pub fn zeros(kernel: KernelBuilder<'k>, rows: u32, columns: u32) -> Self {
        if let Err(message) = validate_extent("rows", rows).and_then(|()| validate_extent("columns", columns)) {
            kernel.fail("zeros", message);
            return Self::empty(kernel);
        }

        let count = (rows / BLOCK_EXTENT) as usize * (columns / BLOCK_EXTENT) as usize;
        Self { kernel, rows, columns, blocks: vec![[kernel.value(Pair::new(0.0, 0.0)); 4]; count] }
    }

    /// Returns the sum of this matrix and `left * transpose(right)`. The rows of `right` are the columns of the result,
    /// and both inputs have the same number of columns.
    ///
    /// All threads of the warp must call this function together. A product with more than 16 contracted elements adds
    /// one step after the other, in the order of the columns.
    #[must_use]
    #[track_caller]
    pub fn add_product<T: HalfPrecision + Pairable>(
        self,
        left: &RegisterMatrix<'k, T>,
        right: &RegisterMatrix<'k, T>,
    ) -> Self
    where
        Pair<T>: Element,
    {
        let Self { kernel, rows, columns, mut blocks } = self;
        let operation = RegisterProductOperation::MultiplyAdd(T::TYPE);
        if [left.rows, right.rows, right.columns] != [rows, columns, left.columns] {
            let message = format!(
                "inputs with {} x {} and {} x {} elements do not have a result with {} x {} elements",
                left.rows, left.columns, right.rows, right.columns, rows, columns,
            );
            kernel.fail(&operation.mnemonic(), message);
            return Self::empty(kernel);
        }

        // Each instruction gives 8 columns of the result, which are 8 rows of the right-hand side input.
        let (steps, width) = ((left.columns / BLOCK_EXTENT) as usize, (columns / BLOCK_EXTENT) as usize);
        for step in 0..steps {
            for (index, sums) in blocks.iter_mut().enumerate() {
                let left = left.blocks[index / width * steps + step];
                let right = right.blocks[index % width * steps + step];
                for half in 0..2 {
                    let sums = &mut sums[2 * half..][..2];
                    let mut inputs = left.map(Value::operand).to_vec();
                    inputs.extend([right[half], right[half + 2]].map(Value::operand));
                    for sum in sums.iter() {
                        inputs.extend(sum.unpack().map(Value::operand));
                    }

                    let registers = kernel.record(Operation::RegisterProduct(operation), inputs);
                    let registers = registers.into_iter().map(Operand::Register).collect::<Vec<_>>();
                    for (index, sum) in sums.iter_mut().enumerate() {
                        let first = Value::<f32>::from_operand(kernel, registers[2 * index]);
                        *sum = first.pair(Value::from_operand(kernel, registers[2 * index + 1]));
                    }
                }
            }
        }
        Self { kernel, rows, columns, blocks }
    }

    /// Combines the elements of each row (e.g., into their sum or their maximum). `combine` must be associative and
    /// commutative up to rounding.
    ///
    /// Four threads hold each row. All of them must call this function together and receive the same result.
    #[track_caller]
    pub fn reduce_rows(&self, combine: impl Fn(Value<'k, f32>, Value<'k, f32>) -> Value<'k, f32>) -> RegisterRows<'k> {
        let mut values = Vec::new();
        for blocks in self.blocks.chunks((self.columns / BLOCK_EXTENT) as usize) {
            for half in 0..2 {
                let mut elements = Vec::new();
                for block in blocks {
                    elements.extend(block[half].unpack());
                    elements.extend(block[half + 2].unpack());
                }

                // The threads that hold a row differ in the two lowest bits of their index.
                let mut value = elements.into_iter().reduce(&combine).unwrap();
                for distance in [1, 2] {
                    value = combine(value, value.shuffle(ShuffleMode::Exchange, distance));
                }
                values.push(value);
            }
        }
        RegisterRows { kernel: self.kernel, values }
    }
}

impl<'k, T: Pairable> RegisterMatrix<'k, T>
where
    Pair<T>: Element,
{
    /// Returns the columns `16 * index..16 * (index + 1)`. If the matrix is an input of a product, these are the
    /// elements of one step along the contracted dimension. This function records no instruction.
    #[track_caller]
    pub fn step(&self, index: u32) -> Self {
        let steps = self.columns / BLOCK_EXTENT;
        if index >= steps {
            self.kernel.fail("step", format!("step {index} is outside the {steps} steps of the matrix"));
            return Self::empty(self.kernel);
        }

        let blocks = self.blocks.iter().skip(index as usize).step_by(steps as usize).copied().collect();
        Self { columns: BLOCK_EXTENT, blocks, ..*self }
    }

    /// Returns the matrix of the results of `function`, which receives each pair of the executing thread with its
    /// position. For example, `function` can round a result for the next product.
    pub fn map<U: Pairable>(
        &self,
        mut function: impl FnMut(RegisterPosition<'k>, Value<'k, Pair<T>>) -> Value<'k, Pair<U>>,
    ) -> RegisterMatrix<'k, U> {
        let mut blocks = Vec::with_capacity(self.blocks.len());
        for (index, pairs) in self.blocks.iter().enumerate() {
            blocks.push(from_fn(|pair| function(self.position(index, pair), pairs[pair])));
        }
        RegisterMatrix { kernel: self.kernel, rows: self.rows, columns: self.columns, blocks }
    }

    /// Calls `function` with each pair of the executing thread and its position.
    pub fn for_each(&self, mut function: impl FnMut(RegisterPosition<'k>, Value<'k, Pair<T>>)) {
        for (index, pairs) in self.blocks.iter().enumerate() {
            for (pair, value) in pairs.iter().enumerate() {
                function(self.position(index, pair), *value);
            }
        }
    }

    /// Returns the position of a pair in the block with the given index.
    fn position(&self, block: usize, pair: usize) -> RegisterPosition<'k> {
        let (block, pair, width) = (block as u32, pair as u32, self.columns / BLOCK_EXTENT);
        let row = block / width * BLOCK_EXTENT + pair % 2 * CHUNK_ELEMENTS;
        RegisterPosition { kernel: self.kernel, row, column: block % width * BLOCK_EXTENT + pair / 2 * CHUNK_ELEMENTS }
    }

    /// Returns a matrix without elements, which stands for the result of a function that has reported an error.
    fn empty(kernel: KernelBuilder<'k>) -> Self {
        Self { kernel, rows: 0, columns: BLOCK_EXTENT, blocks: vec![] }
    }
}

impl<'k, T: Pairable> Carried<'k> for RegisterMatrix<'k, T>
where
    Pair<T>: Element,
{
    fn map_values(self, map: &mut dyn FnMut(AnyValue<'k>) -> AnyValue<'k>) -> Self {
        let blocks = self.blocks.into_iter().map(|pairs| pairs.map_values(map)).collect();
        Self { blocks, ..self }
    }
}

/// Side of a product for which [`RegisterMatrix::load`] arranges the registers of an input.
///
/// The tensor cores read neighboring registers, and the two sides need the elements of a thread in different orders. An
/// input that is loaded for the other side gives the same result, but `ptxas` then adds about two to four moves for
/// each `mma.sync`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum ProductSide {
    /// The matrix `A` in `A * B`.
    Left,

    /// The matrix `B` in `A * B`.
    Right,
}

impl ProductSide {
    /// Returns the positions among the four registers of a load or store that hold the pairs in the order of
    /// [`RegisterMatrix::blocks`]. The left-hand side has the rows next to each other and the right-hand side the
    /// contracted elements.
    const fn register_order(self) -> [usize; 4] {
        match self {
            Self::Left => [0, 1, 2, 3],
            Self::Right => [0, 2, 1, 3],
        }
    }
}

/// Position of a pair of elements in a [`RegisterMatrix`].
#[derive(Copy, Clone, Debug)]
pub struct RegisterPosition<'k> {
    /// Builder that records the kernel.
    kernel: KernelBuilder<'k>,

    /// Row of the pair in the first thread of the warp, which is a multiple of 8.
    row: u32,

    /// Column of the first element in the first thread of the warp, which is a multiple of 8.
    column: u32,
}

impl<'k> RegisterPosition<'k> {
    /// Returns the row of both elements. Only the four threads that hold parts of this row agree on it.
    #[track_caller]
    pub fn row(self) -> Value<'k, u32> {
        self.kernel.special(SpecialRegister::WarpThreadIndex) / 4 + self.row
    }

    /// Returns the column of the first element, which differs between the four threads that hold parts of a row.
    #[track_caller]
    pub fn column(self) -> Value<'k, u32> {
        self.kernel.special(SpecialRegister::WarpThreadIndex) % 4 * 2 + self.column
    }

    /// Returns the first column of the block of 8 columns that contains the pair. All threads agree on it, so a kernel
    /// can choose between instructions with it while it is traced.
    pub fn first_column(self) -> u32 {
        self.column
    }
}

/// One value for each row of a [`RegisterMatrix`], such as the results of [`RegisterMatrix::reduce_rows`]. A thread
/// holds the values of its own rows.
///
/// # Example
///
/// This function computes `softmax(queries * transpose(keys)) * values` for 16 queries in each warp. The keys and
/// values come in tiles of 64 rows and 64 channels. The function keeps the largest score of each row so far and scales
/// the older results down when it grows. Each row needs a finite score in the first tile.
///
/// ```
/// # use std::f32::consts::LOG2_E;
/// # use ryft_cuda::CudaTensorMapSwizzle;
/// # use ryft_cuda::kernels::ptx::{
/// #     BF16, Error, KernelBuilder, KernelSignature, MatrixOrder, Pair, Pointer, ProductSide, Program, RegisterMatrix,
/// #     RegisterRows, Rounding, Shared, SharedMatrixLayout, SpecialRegister, Subnormals, Target, Value, WarpLayout,
/// # };
/// fn attend<'k>(
///     k: KernelBuilder<'k>,
///     [queries, keys, values]: [Pointer<'k, Shared, BF16>; 3],
///     tiles: Value<'k, u32>,
/// ) -> RegisterMatrix<'k, f32> {
///     // The channels are contiguous. They are the contracted dimension of the scores and the outer one of the output.
///     let [score_layout, value_layout] = [MatrixOrder::Contracted, MatrixOrder::Outer]
///         .map(|order| SharedMatrixLayout::new(order, CudaTensorMapSwizzle::Bytes128, 64, 64));
///     let first_row = k.special(SpecialRegister::WarpIndex) * 16;
///
///     let maxima = RegisterRows::new(k, 16, f32::NEG_INFINITY);
///     let sums = RegisterRows::new(k, 16, 0.0);
///     let state = (k.value(0u32), maxima, sums, RegisterMatrix::zeros(k, 16, 64));
///     let (_, _, sums, output) = k.repeat(state, |iteration, (tile, old_maxima, old_sums, output)| {
///         let state = (tile, old_maxima.clone(), old_sums.clone(), output.clone());
///         iteration.exit_when(tile.equal(tiles), state);
///
///         let (keys, values) = (keys.offset(tile * 4096), values.offset(tile * 4096));
///         let mut scores = RegisterMatrix::zeros(k, 16, 64);
///         for step in 0..score_layout.steps() {
///             let left = RegisterMatrix::load(ProductSide::Left, queries, score_layout, first_row, 16, step);
///             let right = RegisterMatrix::load(ProductSide::Right, keys, score_layout, 0, 64, step);
///             scores = scores.add_product(&left, &right);
///         }
///
///         // The hardware computes exponentials with base 2.
///         let scores = scores.map(|_, pair| pair * Pair::new(LOG2_E, LOG2_E));
///         let maxima = scores
///             .reduce_rows(|left, right| left.maximum(right))
///             .map(|position, maximum| maximum.maximum(old_maxima.at(position)));
///         let scales = maxima.map(|position, maximum| (old_maxima.at(position) - maximum).exp2(Subnormals::Flush));
///         let weights = scores.map(|position, pair| {
///             let maximum = maxima.at(position);
///             let [first, second] = (pair - maximum.pair(maximum)).unpack();
///             first.exp2(Subnormals::Flush).pair(second.exp2(Subnormals::Flush))
///         });
///         let sums = weights
///             .reduce_rows(|left, right| left + right)
///             .map(|position, sum| sum + old_sums.at(position) * scales.at(position));
///
///         let rounded = weights.map(|_, pair| {
///             let [first, second] = pair.unpack();
///             first.round_pair::<BF16>(second, Rounding::NearestEven)
///         });
///         let mut output = output.map(|position, pair| pair * scales.at(position).pair(scales.at(position)));
///         for step in 0..value_layout.steps() {
///             let right = RegisterMatrix::load(ProductSide::Right, values, value_layout, 0, 64, step);
///             output = output.add_product(&rounded.step(step), &right);
///         }
///         (tile + 1, maxima, sums, output)
///     });
///
///     let scales = sums.map(|_, sum| sum.reciprocal(Subnormals::Flush));
///     output.map(|position, pair| pair * scales.at(position).pair(scales.at(position)))
/// }
/// #
/// # fn main() -> Result<(), Error> {
/// # let program = Program::trace(&KernelSignature::new("attention"), &WarpLayout::uniform(4), |k| {
/// #     let inputs = [1, 3, 3].map(|tiles| k.shared::<BF16>(tiles * 4096, 1024));
/// #     attend(k, inputs, k.value(3));
/// #     Ok(())
/// # })?;
/// # program.verify(Target::Sm121)?;
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Debug)]
pub struct RegisterRows<'k> {
    /// Builder that records the kernel.
    kernel: KernelBuilder<'k>,

    /// Values of the executing thread, one for each block of 8 rows.
    values: Vec<Value<'k, f32>>,
}

impl<'k> RegisterRows<'k> {
    /// Creates the same value for every row of a matrix with `rows` rows, which are a multiple of 16. For example, a
    /// running maximum starts with negative infinity.
    #[track_caller]
    pub fn new(kernel: KernelBuilder<'k>, rows: u32, value: impl IntoValue<'k, f32>) -> Self {
        if let Err(message) = validate_extent("rows", rows) {
            kernel.fail("new", message);
            return Self { kernel, values: vec![] };
        }

        Self { kernel, values: vec![value.into_value(kernel); (rows / CHUNK_ELEMENTS) as usize] }
    }

    /// Returns the value of the row that contains `position`, which must come from a matrix with the same number of
    /// rows.
    #[track_caller]
    pub fn at(&self, position: RegisterPosition<'k>) -> Value<'k, f32> {
        let index = position.row / CHUNK_ELEMENTS;
        let Some(value) = self.values.get(index as usize) else {
            let rows = self.values.len() as u32 * CHUNK_ELEMENTS;
            self.kernel.fail("at", format!("a position of a larger matrix has no value in {rows} rows"));
            return self.kernel.value(0.0);
        };
        *value
    }

    /// Returns the results of `function`, which receives each value of the executing thread and a position in its row.
    /// Only the row of the position has a meaning. `function` can use it to read other values with [`Self::at`].
    pub fn map(&self, mut function: impl FnMut(RegisterPosition<'k>, Value<'k, f32>) -> Value<'k, f32>) -> Self {
        let mut values = Vec::with_capacity(self.values.len());
        for (index, value) in self.values.iter().enumerate() {
            values.push(function(self.position(index), *value));
        }
        Self { kernel: self.kernel, values }
    }

    /// Calls `function` with each row and its value under the condition that the executing thread is the first of the
    /// four that hold the row. A store in `function` therefore happens once for each row.
    #[track_caller]
    pub fn for_each(&self, mut function: impl FnMut(Value<'k, u32>, Value<'k, f32>)) {
        // A closure would hide the line of the author, so everything here is computed before the condition.
        let mut rows = Vec::with_capacity(self.values.len());
        for index in 0..self.values.len() {
            rows.push(self.position(index).row());
        }

        let first = (self.kernel.special(SpecialRegister::WarpThreadIndex) % 4).equal(0);
        self.kernel
            .when(first, || rows.into_iter().zip(&self.values).for_each(|(row, value)| function(row, *value)));
    }

    /// Returns the position in the first columns of the row with the given index in the executing thread.
    const fn position(&self, index: usize) -> RegisterPosition<'k> {
        RegisterPosition { kernel: self.kernel, row: index as u32 * CHUNK_ELEMENTS, column: 0 }
    }
}

impl<'k> Carried<'k> for RegisterRows<'k> {
    fn map_values(self, map: &mut dyn FnMut(AnyValue<'k>) -> AnyValue<'k>) -> Self {
        let values = self.values.into_iter().map(|value| value.map_values(map)).collect();
        Self { values, ..self }
    }
}

/// Checks that a matrix in registers can have this extent along one dimension, which `name` describes.
fn validate_extent(name: &str, extent: u32) -> Result<(), String> {
    if extent == 0 || !extent.is_multiple_of(BLOCK_EXTENT) {
        return Err(format!(
            "the number of {name} in registers is a positive multiple of {BLOCK_EXTENT}, got {extent}",
        ));
    }

    Ok(())
}

/// Checks that rows `first_row..first_row + rows` exist in shared memory and that instructions can access them.
/// Only the start of a row that is known while tracing is compared with the extent.
fn validate_rows(layout: SharedMatrixLayout, first_row: Value<'_, u32>, rows: u32) -> Result<(), String> {
    layout.validate()?;
    validate_extent("rows", rows)?;

    let (start, zeros) = match first_row.operand() {
        Operand::Constant { bits, .. } => (bits as u32, bits.trailing_zeros()),
        operand => (0, operand.register().map_or(0, |register| first_row.kernel().trailing_zeros(register))),
    };
    if zeros < BLOCK_EXTENT.trailing_zeros() {
        return Err(format!(
            "the first row must be known to be a multiple of {BLOCK_EXTENT}, like `index * {BLOCK_EXTENT}`"
        ));
    }

    let end = start.saturating_add(rows);
    if end > layout.extent() {
        return Err(format!(
            "rows {start}..{end} are outside the {} rows of the matrix in shared memory",
            layout.extent(),
        ));
    }

    Ok(())
}

/// Checks the start of a matrix in shared memory and returns its register, or 0 if the start is known while tracing.
/// The instructions access only parts of the matrix, but the swizzle needs an aligned start.
#[track_caller]
fn matrix_start<T: Element>(
    operation: &RegisterProductOperation,
    pointer: Pointer<'_, Shared, T>,
    layout: SharedMatrixLayout,
) -> Operand {
    match pointer.memory(&operation.mnemonic(), layout.size_bytes(), layout.alignment()) {
        Operand::Address { base: AddressBase::Register(register), .. } => Operand::Register(register),
        _ => pointer.kernel().value(0u32).operand(),
    }
}

/// Returns the memory operand of the executing thread for a load or store of the 16 rows with index `block` behind
/// `first_row` and one step.
///
/// Each thread names one chunk of 16 bytes, which are eight contiguous elements. Eight threads together name a quarter
/// of the block, which belongs to one of the four registers. This function assigns the quarters so that the registers
/// have the order of `side`. Everything that is known while tracing becomes a constant offset, so the loads of a
/// product share a few addresses.
#[track_caller]
fn chunk_memory<'k, T: Element>(
    operation: &RegisterProductOperation,
    side: ProductSide,
    pointer: Pointer<'k, Shared, T>,
    layout: SharedMatrixLayout,
    first_row: Value<'k, u32>,
    block: u32,
    step: u32,
) -> Operand {
    let kernel = pointer.kernel();
    let thread = kernel.special(SpecialRegister::WarpThreadIndex);

    // The first two of the four registers receive either both halves of the rows of shared memory or both chunks.
    let is_row_first = match side {
        ProductSide::Left => layout.order() == MatrixOrder::Contracted,
        ProductSide::Right => layout.order() == MatrixOrder::Outer,
    };

    let (row, chunk) = if is_row_first {
        (thread % BLOCK_EXTENT, thread / BLOCK_EXTENT)
    } else {
        (thread % CHUNK_ELEMENTS + thread / BLOCK_EXTENT * CHUNK_ELEMENTS, thread / CHUNK_ELEMENTS % 2)
    };

    let (span, slab_rows) = (layout.span_bytes() / T::TYPE.size_bytes(), layout.slab_rows());

    let (base, first_row) = match first_row.operand() {
        Operand::Constant { bits, .. } => (None, bits as u32),
        _ => (Some(first_row), 0),
    };
    let (outer, contracted) = (first_row + block * BLOCK_EXTENT, step * BLOCK_EXTENT);
    let (major, minor) = match layout.order() {
        MatrixOrder::Contracted => (contracted, outer),
        MatrixOrder::Outer => (outer, contracted),
    };

    // Distance of the first chunk of the first row from the start of the matrix, without its position in the slab.
    let mut start = pointer;
    let position = match base {
        Some(base) if layout.order() == MatrixOrder::Outer => {
            let major = base + major;
            start = start.offset(major / span * (slab_rows * span)).offset(minor * span);
            major % span
        }
        _ => {
            if let Some(base) = base {
                start = start.offset(base * span);
            }
            start = start.offset((major / span * slab_rows + minor) * span);
            kernel.value(major % span)
        }
    };

    // The second chunk is in the next slab if a slab is only one chunk wide. Otherwise, the swizzle exchanges chunks.
    let row = row * span;
    let chunk = if span == CHUNK_ELEMENTS {
        chunk * (slab_rows * span)
    } else {
        ((row / CHUNK_ELEMENTS) & (span - CHUNK_ELEMENTS)) ^ (chunk * CHUNK_ELEMENTS) ^ position
    };

    start.offset(row + chunk).assume_aligned(16).memory(&operation.mnemonic(), 16, 16)
}

#[cfg(test)]
mod tests {
    use indoc::indoc;
    use pretty_assertions::assert_eq;

    use crate::kernels::ptx::tests::{Device, element, encode, instructions, trace, trace_error};
    use crate::kernels::ptx::{BF16, Cursor, F16, Float, KernelSignature, Program, Rounding, Target, WarpLayout};
    use crate::{CudaKernelArgument, CudaScalarType, CudaTensorMapLayout, CudaTensorMapSwizzle};

    use super::*;

    /// Error of an instruction that needs all threads of a warp.
    const MISSING_THREADS: &str = "some threads of the warp can be missing because an enclosing condition, an earlier \
                                   exit or a retirement depends on the thread";

    /// Layout with 64 rows, 64 contracted elements and a swizzle of 128 bytes.
    const fn layout(order: MatrixOrder) -> SharedMatrixLayout {
        SharedMatrixLayout::new(order, CudaTensorMapSwizzle::Bytes128, 64, 64)
    }

    /// Returns the start of a matrix with this layout.
    fn matrix(k: KernelBuilder<'_>) -> Pointer<'_, Shared, BF16> {
        k.shared(64 * 64, 1024)
    }

    #[test]
    fn test_register_matrix_load() {
        // The first row is known only on the device, and the second block of 16 rows adds a constant offset.
        assert_eq!(
            instructions(|k, _, sink| {
                let first_row = k.special(SpecialRegister::WarpIndex) * 32;
                let layout = layout(MatrixOrder::Contracted);
                sink.keep(RegisterMatrix::load(ProductSide::Left, matrix(k), layout, first_row, 32, 1));
            }),
            indoc! {"
                mov.u32 %r1, %tid.x;
                shr.u32 %r1, %r1, 5;
                mul.lo.u32 %r2, %r1, 32;
                mov.u32 %r3, %laneid;
                and.b32 %r4, %r3, 15;
                shr.u32 %r5, %r3, 4;
                mul.lo.u32 %r6, %r2, 64;
                mul.lo.u32 %r7, %r6, 2;
                mov.b32 %r8, ryft_shared;
                add.u32 %r9, %r8, %r7;
                mul.lo.u32 %r10, %r4, 64;
                shr.u32 %r11, %r10, 3;
                and.b32 %r12, %r11, 56;
                mul.lo.u32 %r13, %r5, 8;
                xor.b32 %r14, %r12, %r13;
                xor.b32 %r15, %r14, 16;
                add.u32 %r16, %r10, %r15;
                mul.lo.u32 %r17, %r16, 2;
                add.u32 %r18, %r9, %r17;
                ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%r19, %r20, %r21, %r22}, [%r18];
                ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%r23, %r24, %r25, %r26}, [%r18+2048];
            "},
        );

        // The outer dimension is contiguous in shared memory, so the hardware transposes what it loads.
        assert_eq!(
            instructions(|k, _, sink| {
                sink.keep(RegisterMatrix::load(ProductSide::Left, matrix(k), layout(MatrixOrder::Outer), 16, 16, 3));
            }),
            indoc! {"
                mov.u32 %r1, %laneid;
                and.b32 %r2, %r1, 7;
                shr.u32 %r3, %r1, 4;
                mul.lo.u32 %r4, %r3, 8;
                add.u32 %r5, %r2, %r4;
                shr.u32 %r6, %r1, 3;
                and.b32 %r7, %r6, 1;
                mul.lo.u32 %r8, %r5, 64;
                shr.u32 %r9, %r8, 3;
                and.b32 %r10, %r9, 56;
                mul.lo.u32 %r11, %r7, 8;
                xor.b32 %r12, %r10, %r11;
                xor.b32 %r13, %r12, 16;
                add.u32 %r14, %r8, %r13;
                mul.lo.u32 %r15, %r14, 2;
                mov.b32 %r16, ryft_shared;
                add.u32 %r17, %r16, %r15;
                ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%r18, %r19, %r20, %r21}, [%r17+6144];
            "},
        );
    }

    #[test]
    fn test_register_matrix_load_errors() {
        /// Returns the message of the error in a load with these extents.
        fn error(extent: u32, first_row: u32, rows: u32, step: u32) -> String {
            let layout = SharedMatrixLayout::new(MatrixOrder::Contracted, CudaTensorMapSwizzle::Bytes128, extent, 64);
            trace_error(|k, _, _| {
                RegisterMatrix::load(ProductSide::Left, matrix(k), layout, first_row, rows, step);
            })
            .1
        }

        assert_eq!(error(20, 0, 16, 0), "the extent of a matrix in shared memory is a positive multiple of 8, got 20");
        assert_eq!(error(64, 0, 0, 0), "the number of rows in registers is a positive multiple of 16, got 0");
        assert_eq!(error(64, 0, 24, 0), "the number of rows in registers is a positive multiple of 16, got 24");
        assert_eq!(error(64, 8, 16, 0), "the first row must be known to be a multiple of 16, like `index * 16`");
        assert_eq!(error(64, 48, 32, 0), "rows 48..80 are outside the 64 rows of the matrix in shared memory");
        assert_eq!(error(64, 0, 16, 4), "step 4 is outside the 4 steps of the matrix");
        assert_eq!(error(72, 0, 16, 0), "the access to bytes 0..9216 is outside the allocation of 8192 bytes");

        /// Returns the error of a load of 16 rows from the first row that `row` computes.
        fn row_error(row: impl for<'k> FnOnce(KernelBuilder<'k>) -> Value<'k, u32>) -> (String, String) {
            trace_error(|k, _, _| {
                RegisterMatrix::load(ProductSide::Left, matrix(k), layout(MatrixOrder::Outer), row(k), 16, 0);
            })
        }

        let mnemonic = "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16".to_string();
        assert_eq!(
            row_error(|k| k.special(SpecialRegister::WarpIndex) * 8),
            (mnemonic.clone(), "the first row must be known to be a multiple of 16, like `index * 16`".to_string()),
        );
        assert_eq!(
            row_error(|k| k.special(SpecialRegister::WarpThreadIndex) * 16),
            (mnemonic.clone(), "the first row can differ between the threads of a warp".to_string()),
        );

        assert_eq!(
            trace_error(|k, _, _| {
                k.when(k.special(SpecialRegister::WarpThreadIndex).equal(0), || {
                    RegisterMatrix::load(ProductSide::Left, matrix(k), layout(MatrixOrder::Outer), 0, 16, 0);
                });
            }),
            (mnemonic.clone(), MISSING_THREADS.to_string()),
        );

        // Threads with different matrices would load a mixture of them.
        assert_eq!(
            trace_error(|k, _, _| {
                let matrix = k.shared(4 * 64 * 64, 1024).offset(k.special(SpecialRegister::WarpThreadIndex) / 8 * 4096);
                RegisterMatrix::<BF16>::load(ProductSide::Left, matrix, layout(MatrixOrder::Outer), 0, 16, 0);
            }),
            (mnemonic.clone(), "the start of the matrix can differ between the threads of a warp".to_string()),
        );

        // Different warps can load different matrices.
        instructions(|k, _, sink| {
            let matrix = k.shared(4 * 64 * 64, 1024).offset(k.special(SpecialRegister::WarpIndex) * 4096);
            sink.keep(RegisterMatrix::<BF16>::load(ProductSide::Left, matrix, layout(MatrixOrder::Outer), 0, 16, 0));
        });

        // The swizzle depends on the address.
        assert_eq!(
            trace_error(|k, _, _| {
                let layout = layout(MatrixOrder::Outer);
                RegisterMatrix::<BF16>::load(ProductSide::Left, k.shared(64 * 64, 512), layout, 0, 16, 0);
            }),
            (
                mnemonic,
                "the access needs an address that is a multiple of 1024 bytes, but only 512 is known".to_string(),
            ),
        );
    }

    /// Returns 16 rows of zeros in half precision.
    fn half_zeros(k: KernelBuilder<'_>, columns: u32) -> RegisterMatrix<'_, BF16> {
        let zero = BF16::from_bits(0);
        RegisterMatrix::zeros(k, 16, columns).map(|_, _| k.value(Pair::new(zero, zero)))
    }

    #[test]
    fn test_register_matrix_store() {
        let instructions = instructions(|k, data, _| {
            let layout = SharedMatrixLayout::new(MatrixOrder::Outer, CudaTensorMapSwizzle::None, 16, 32);
            let values = RegisterMatrix::zeros(k, 16, 32).map(|_, _| data.cast::<Pair<BF16>>().load());
            values.store(k.shared(16 * 32, 16), layout, 0);
        });
        assert_eq!(
            instructions,
            indoc! {"
                ld.param.b64 %rd1, [test_data];
                ld.global.b32 %r1, [%rd1];
                ld.global.b32 %r2, [%rd1];
                ld.global.b32 %r3, [%rd1];
                ld.global.b32 %r4, [%rd1];
                ld.global.b32 %r5, [%rd1];
                ld.global.b32 %r6, [%rd1];
                ld.global.b32 %r7, [%rd1];
                ld.global.b32 %r8, [%rd1];
                mov.u32 %r9, %laneid;
                and.b32 %r10, %r9, 7;
                shr.u32 %r11, %r9, 4;
                mul.lo.u32 %r12, %r11, 8;
                add.u32 %r13, %r10, %r12;
                shr.u32 %r14, %r9, 3;
                and.b32 %r15, %r14, 1;
                mul.lo.u32 %r16, %r13, 8;
                mul.lo.u32 %r17, %r15, 256;
                add.u32 %r18, %r16, %r17;
                mul.lo.u32 %r19, %r18, 2;
                mov.b32 %r20, ryft_shared;
                add.u32 %r21, %r20, %r19;
                stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%r21], {%r1, %r2, %r3, %r4};
                stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%r21+256], {%r5, %r6, %r7, %r8};
            "},
        );
    }

    #[test]
    fn test_register_matrix_store_errors() {
        let mnemonic = "stmatrix.sync.aligned.m8n8.x4.shared.b16".to_string();
        let layout = layout(MatrixOrder::Contracted);
        assert_eq!(
            trace_error(|k, _, _| half_zeros(k, 32).store(matrix(k), layout, 0)),
            (mnemonic.clone(), "32 columns do not fill 64 contracted elements".to_string()),
        );
        assert_eq!(
            trace_error(|k, _, _| half_zeros(k, 64).store(k.shared(64 * 64, 512), layout, 0)),
            (
                mnemonic.clone(),
                "the access needs an address that is a multiple of 1024 bytes, but only 512 is known".to_string(),
            ),
        );
        assert_eq!(
            trace_error(|k, _, _| {
                let values = half_zeros(k, 64);
                k.when(k.special(SpecialRegister::WarpThreadIndex).equal(0), || values.store(matrix(k), layout, 0));
            }),
            (mnemonic.clone(), MISSING_THREADS.to_string()),
        );
        assert_eq!(
            trace_error(|k, _, _| {
                let matrix = k.shared(4 * 64 * 64, 1024).offset(k.special(SpecialRegister::WarpThreadIndex) / 8 * 4096);
                half_zeros(k, 64).store(matrix, layout, 0);
            }),
            (mnemonic, "the start of the matrix can differ between the threads of a warp".to_string()),
        );

        // A bulk copy does not see what the threads have stored before a fence.
        let (_, message) = trace_error(|k, data, _| {
            let matrix = matrix(k);
            half_zeros(k, 64).store(matrix, layout, 0);
            k.block_barrier().join();
            k.when(k.elect(), || {
                matrix.store_bulk(data.cast(), 8);
                k.commit_bulk_group();
                k.wait_for_bulk_writes(0);
            });
        });
        assert_eq!(
            message,
            "asynchronous hardware does not see ordinary stores to this shared memory before the storing threads call \
             `proxy_fence`",
        );
    }

    #[test]
    fn test_register_matrix_step() {
        assert_eq!(
            trace_error(|k, _, _| {
                RegisterMatrix::zeros(k, 16, 32).step(2);
            }),
            ("step".to_string(), "step 2 is outside the 2 steps of the matrix".to_string()),
        );
    }

    #[test]
    fn test_register_matrix_zeros() {
        for (rows, columns, message) in [
            (8, 16, "the number of rows in registers is a positive multiple of 16, got 8"),
            (16, 0, "the number of columns in registers is a positive multiple of 16, got 0"),
        ] {
            let error = trace_error(|k, _, _| {
                RegisterMatrix::zeros(k, rows, columns);
            });
            assert_eq!(error, ("zeros".to_string(), message.to_string()));
        }
    }

    #[test]
    fn test_register_matrix_add_product() {
        // Each instruction gives 8 columns and reads neighboring registers of both inputs. The second step adds to the
        // results of the first one.
        let instructions = instructions(|k, _, sink| {
            let layout = layout(MatrixOrder::Contracted);
            let left = RegisterMatrix::load(ProductSide::Left, matrix(k), layout, 0, 16, 0);
            let right = RegisterMatrix::load(ProductSide::Right, matrix(k), layout, 0, 16, 0);
            let product = RegisterMatrix::zeros(k, 16, 16).add_product(&left, &right);
            sink.keep(product.add_product(&left, &right));
        });
        assert_eq!(
            instructions,
            indoc! {"
                mov.u32 %r1, %laneid;
                and.b32 %r2, %r1, 15;
                shr.u32 %r3, %r1, 4;
                mul.lo.u32 %r4, %r2, 64;
                shr.u32 %r5, %r4, 3;
                and.b32 %r6, %r5, 56;
                mul.lo.u32 %r7, %r3, 8;
                xor.b32 %r8, %r6, %r7;
                xor.b32 %r9, %r8, 0;
                add.u32 %r10, %r4, %r9;
                mul.lo.u32 %r11, %r10, 2;
                mov.b32 %r12, ryft_shared;
                add.u32 %r13, %r12, %r11;
                ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%r14, %r15, %r16, %r17}, [%r13];
                and.b32 %r18, %r1, 7;
                add.u32 %r19, %r18, %r7;
                shr.u32 %r20, %r1, 3;
                and.b32 %r21, %r20, 1;
                mul.lo.u32 %r22, %r19, 64;
                shr.u32 %r23, %r22, 3;
                and.b32 %r24, %r23, 56;
                mul.lo.u32 %r25, %r21, 8;
                xor.b32 %r26, %r24, %r25;
                xor.b32 %r27, %r26, 0;
                add.u32 %r28, %r22, %r27;
                mul.lo.u32 %r29, %r28, 2;
                add.u32 %r30, %r12, %r29;
                ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%r31, %r32, %r33, %r34}, [%r30+8192];
                mov.b64 %rd2, 0x0;
                mov.b64 {%r35, %r36}, %rd2;
                mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%r37, %r38, %r39, %r40}, {%r14, %r15, %r16, %r17}, {%r31, %r32}, {%r35, %r36, %r35, %r36};
                mov.b64 %rd3, {%r37, %r38};
                mov.b64 %rd4, {%r39, %r40};
                mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%r41, %r42, %r43, %r44}, {%r14, %r15, %r16, %r17}, {%r33, %r34}, {%r35, %r36, %r35, %r36};
                mov.b64 %rd5, {%r41, %r42};
                mov.b64 %rd6, {%r43, %r44};
                mov.b64 {%r45, %r46}, %rd3;
                mov.b64 {%r47, %r48}, %rd4;
                mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%r49, %r50, %r51, %r52}, {%r14, %r15, %r16, %r17}, {%r31, %r32}, {%r45, %r46, %r47, %r48};
                mov.b64 %rd7, {%r49, %r50};
                mov.b64 %rd8, {%r51, %r52};
                mov.b64 {%r53, %r54}, %rd5;
                mov.b64 {%r55, %r56}, %rd6;
                mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%r57, %r58, %r59, %r60}, {%r14, %r15, %r16, %r17}, {%r33, %r34}, {%r53, %r54, %r55, %r56};
                mov.b64 %rd9, {%r57, %r58};
                mov.b64 %rd10, {%r59, %r60};
            "},
        );

        let mnemonic = "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32".to_string();
        assert_eq!(
            trace_error(|k, _, _| {
                let layout = layout(MatrixOrder::Contracted);
                let input = RegisterMatrix::<F16>::load(ProductSide::Left, matrix(k).cast(), layout, 0, 32, 0);
                let _ = RegisterMatrix::zeros(k, 32, 16).add_product(&input, &input);
            }),
            (
                mnemonic.clone(),
                "inputs with 32 x 16 and 32 x 16 elements do not have a result with 32 x 16 elements".to_string(),
            ),
        );

        // All threads of the warp contribute to a product.
        assert_eq!(
            trace_error(|k, _, _| {
                let layout = layout(MatrixOrder::Contracted);
                let input = RegisterMatrix::<F16>::load(ProductSide::Left, matrix(k).cast(), layout, 0, 16, 0);
                k.when(k.special(SpecialRegister::WarpThreadIndex).equal(0), || {
                    let _ = RegisterMatrix::zeros(k, 16, 16).add_product(&input, &input);
                });
            }),
            (mnemonic, MISSING_THREADS.to_string(),),
        );

        // Each thread has other results.
        assert_eq!(
            trace_error(|k, _, _| {
                let input = half_zeros(k, 16);
                RegisterMatrix::zeros(k, 16, 16).add_product(&input, &input).for_each(|_, pair| {
                    let [first, _] = pair.unpack();
                    k.when(first.greater_than(0.0), || k.warp_barrier());
                });
            }),
            ("bar.warp.sync".to_string(), MISSING_THREADS.to_string()),
        );
    }

    #[test]
    fn test_register_matrix_add_product_steps() {
        // Several steps in one call are the same as one call for each step.
        let product =
            |body: for<'k> fn(&RegisterMatrix<'k, BF16>, &RegisterMatrix<'k, BF16>) -> RegisterMatrix<'k, f32>| {
                instructions(|k, data, sink| {
                    let mut index = 0;
                    let mut input = |rows| {
                        RegisterMatrix::zeros(k, rows, 32).map(|_, _| {
                            index += 1;
                            data.offset(index).cast::<Pair<BF16>>().load()
                        })
                    };
                    sink.keep(body(&input(16), &input(32)));
                })
            };
        assert_eq!(
            product(|left, right| RegisterMatrix::zeros(left.kernel, 16, 32).add_product(left, right)),
            product(|left, right| {
                RegisterMatrix::zeros(left.kernel, 16, 32)
                    .add_product(&left.step(0), &right.step(0))
                    .add_product(&left.step(1), &right.step(1))
            }),
        );
    }

    #[test]
    fn test_register_matrix_reduce_rows() {
        let instructions = instructions(|k, data, _| {
            let values = RegisterMatrix::zeros(k, 16, 16).map(|_, _| data.cast::<Pair<f32>>().load());
            values
                .reduce_rows(|left, right| left + right)
                .for_each(|row, sum| data.offset(row).cast().store(sum));
        });
        assert_eq!(
            instructions,
            indoc! {"
                ld.param.b64 %rd1, [test_data];
                ld.global.b64 %rd2, [%rd1];
                ld.global.b64 %rd3, [%rd1];
                ld.global.b64 %rd4, [%rd1];
                ld.global.b64 %rd5, [%rd1];
                mov.b64 {%r1, %r2}, %rd2;
                mov.b64 {%r3, %r4}, %rd4;
                add.f32 %r5, %r1, %r2;
                add.f32 %r6, %r5, %r3;
                add.f32 %r7, %r6, %r4;
                shfl.sync.bfly.b32 %r8, %r7, 1, 31, -1;
                add.f32 %r9, %r7, %r8;
                shfl.sync.bfly.b32 %r10, %r9, 2, 31, -1;
                add.f32 %r11, %r9, %r10;
                mov.b64 {%r12, %r13}, %rd3;
                mov.b64 {%r14, %r15}, %rd5;
                add.f32 %r16, %r12, %r13;
                add.f32 %r17, %r16, %r14;
                add.f32 %r18, %r17, %r15;
                shfl.sync.bfly.b32 %r19, %r18, 1, 31, -1;
                add.f32 %r20, %r18, %r19;
                shfl.sync.bfly.b32 %r21, %r20, 2, 31, -1;
                add.f32 %r22, %r20, %r21;
                mov.u32 %r23, %laneid;
                shr.u32 %r24, %r23, 2;
                add.u32 %r25, %r24, 0;
                add.u32 %r26, %r24, 8;
                and.b32 %r27, %r23, 3;
                setp.eq.u32 %p1, %r27, 0;
                @!%p1 bra $L2;
                mul.wide.u32 %rd6, %r25, 4;
                add.u64 %rd7, %rd1, %rd6;
                st.global.b32 [%rd7], %r11;
                mul.wide.u32 %rd8, %r26, 4;
                add.u64 %rd9, %rd1, %rd8;
                st.global.b32 [%rd9], %r22;
                $L2:
            "},
        );
    }

    #[test]
    fn test_register_matrix_for_each() {
        let mut columns = vec![];
        let instructions = instructions(|k, data, _| {
            RegisterMatrix::zeros(k, 16, 16).for_each(|position, _| {
                columns.push(position.first_column());
                data.offset(position.row() * 16 + position.column()).store(1);
            });
        });
        assert_eq!(columns, [0, 0, 8, 8]);
        assert_eq!(
            instructions,
            indoc! {"
                ld.param.b64 %rd1, [test_data];
                mov.u32 %r1, %laneid;
                shr.u32 %r2, %r1, 2;
                add.u32 %r3, %r2, 0;
                mul.lo.u32 %r4, %r3, 16;
                and.b32 %r5, %r1, 3;
                mul.lo.u32 %r6, %r5, 2;
                add.u32 %r7, %r6, 0;
                add.u32 %r8, %r4, %r7;
                mul.wide.u32 %rd2, %r8, 4;
                add.u64 %rd3, %rd1, %rd2;
                st.global.b32 [%rd3], 1;
                add.u32 %r9, %r2, 8;
                mul.lo.u32 %r10, %r9, 16;
                add.u32 %r11, %r10, %r7;
                mul.wide.u32 %rd4, %r11, 4;
                add.u64 %rd5, %rd1, %rd4;
                st.global.b32 [%rd5], 1;
                add.u32 %r12, %r6, 8;
                add.u32 %r13, %r4, %r12;
                mul.wide.u32 %rd6, %r13, 4;
                add.u64 %rd7, %rd1, %rd6;
                st.global.b32 [%rd7], 1;
                add.u32 %r14, %r10, %r12;
                mul.wide.u32 %rd8, %r14, 4;
                add.u64 %rd9, %rd1, %rd8;
                st.global.b32 [%rd9], 1;
            "},
        );
    }

    #[test]
    fn test_register_rows_new() {
        assert_eq!(
            instructions(|k, _, sink| {
                let rows = RegisterRows::new(k, 32, f32::NEG_INFINITY);
                assert_eq!(rows.values.len(), 4);
                sink.keep(rows.map(|_, value| value + 1.0));
            }),
            "add.f32 %r1, 0fff800000, 0f3f800000;\n",
        );
        assert_eq!(
            trace_error(|k, _, _| {
                RegisterRows::new(k, 8, 0.0);
            }),
            ("new".to_string(), "the number of rows in registers is a positive multiple of 16, got 8".to_string()),
        );
    }

    #[test]
    fn test_register_rows_at() {
        assert_eq!(
            trace_error(|k, _, _| {
                let rows = RegisterMatrix::zeros(k, 16, 16).reduce_rows(|left, right| left + right);
                RegisterMatrix::zeros(k, 32, 16).map(|position, _| rows.at(position).pair(0f32));
            }),
            ("at".to_string(), "a position of a larger matrix has no value in 16 rows".to_string()),
        );
    }

    #[test]
    fn test_register_rows_map() {
        let instructions = instructions(|k, _, sink| {
            let rows = RegisterMatrix::zeros(k, 16, 16).reduce_rows(|left, _| left);
            sink.keep(rows.map(|position, value| value * rows.at(position)));
        });
        assert_eq!(
            instructions,
            indoc! {"
                mov.b64 %rd2, 0x0;
                mov.b64 {%r1, %r2}, %rd2;
                shfl.sync.bfly.b32 %r3, %r1, 1, 31, -1;
                shfl.sync.bfly.b32 %r4, %r1, 2, 31, -1;
                shfl.sync.bfly.b32 %r5, %r1, 1, 31, -1;
                shfl.sync.bfly.b32 %r6, %r1, 2, 31, -1;
                mul.f32 %r7, %r1, %r1;
            "},
        );

        // Each value has the position of its own row.
        let instructions = self::instructions(|k, _, sink| {
            let rows = RegisterRows::new(k, 16, 0.0);
            sink.keep(rows.map(|position, _| position.row().round(Rounding::NearestEven)));
        });
        assert_eq!(
            instructions,
            indoc! {"
                mov.u32 %r1, %laneid;
                shr.u32 %r2, %r1, 2;
                add.u32 %r3, %r2, 0;
                cvt.rn.f32.u32 %r4, %r3;
                add.u32 %r5, %r2, 8;
                cvt.rn.f32.u32 %r6, %r5;
            "},
        );
    }

    #[test]
    fn test_register_matrix_origins() {
        // Instructions must name a line of the author and not one of the functions above.
        let first_line = line!();
        let program = trace(|k, data, _| {
            let layout = layout(MatrixOrder::Contracted);
            let first_row = k.special(SpecialRegister::WarpIndex) * 16;
            let input = RegisterMatrix::load(ProductSide::Left, matrix(k), layout, first_row, 16, 0);
            let product = RegisterMatrix::zeros(k, 16, 16).add_product(&input, &input);
            let sums = product.reduce_rows(|left, right| left + right);
            product.for_each(|position, pair| {
                let sum = sums.at(position);
                data.offset(position.row() + position.column()).assume_aligned(8).cast().store(pair + sum.pair(sum));
            });
            let sums = sums.map(|_, sum| sum + 1f32);
            sums.for_each(|row, sum| data.offset(row).cast().store(sum));
        });
        let ptx = program.unwrap().verify(Target::Sm121).unwrap().emit(None).unwrap();
        for location in ptx.origins().iter().map(|origin| origin.location()) {
            assert!(location.file() != file!() || location.line() > first_line, "{location}");
        }
    }

    /// Computes `D = A * B` and `E = 2 * D * transpose(B)` on a device and compares all results with integer arithmetic
    /// on the host. Bulk copies fill shared memory, and `orders` are the contiguous dimensions of `A`, `B` and the
    /// rounded `D` there.
    ///
    /// Four warps compute 32 rows each. The extents are 128 rows, 96 contracted elements and 80 columns, so that slabs
    /// of 128 bytes can be incomplete and matrices can have several slabs.
    fn verify_products<T: HalfPrecision + Pairable>(
        device: &Device,
        r#type: CudaScalarType,
        swizzle: CudaTensorMapSwizzle,
        orders: [MatrixOrder; 3],
    ) where
        Pair<T>: Float,
    {
        const ROWS: u32 = 128;
        const CONTRACTED: u32 = 96;
        const COLUMNS: u32 = 80;
        let shapes = [[ROWS, CONTRACTED], [COLUMNS, CONTRACTED], [ROWS, COLUMNS]];
        let layouts = [0, 1, 2].map(|index| {
            let [outer, contracted] = shapes[index];
            SharedMatrixLayout::new(orders[index], swizzle, outer, contracted)
        });

        // The second product contracts the columns of `D` with those of `B`, whose bytes stay the same.
        let order = match orders[1] {
            MatrixOrder::Contracted => MatrixOrder::Outer,
            MatrixOrder::Outer => MatrixOrder::Contracted,
        };
        let transposed = SharedMatrixLayout::new(order, swizzle, CONTRACTED, COLUMNS);

        let mut signature = KernelSignature::new("products");
        let maps = ["left", "right", "rounded"].map(|name| signature.tensor_map(name));
        let output = signature.pointer::<f32>("output", 8);
        let rows = signature.pointer::<f32>("rows", 4);
        let program = Program::trace(&signature, &WarpLayout::uniform(4), |k| {
            let tiles = [0, 1, 2].map(|index| {
                let layout = layouts[index];
                let extents = [layout.span_bytes() / 2, layout.slab_rows()];
                (k.parameter(maps[index]).tiles::<T, 2>(extents), layout.size_bytes() / 2 / (extents[0] * extents[1]))
            });
            let buffers = layouts.map(|layout| k.shared::<T>(layout.size_bytes() / 2, layout.alignment().max(128)));
            let full = k.transaction_barrier(1);
            k.initialize_transaction_barriers();

            // Each tile is one slab of a matrix.
            let position = |index: usize, slab: u32| {
                let layout = layouts[index];
                let width = layout.span_bytes() / 2;
                (buffers[index].offset(slab * width * layout.slab_rows()), [k.value(slab * width), k.value(0)])
            };
            let leader = k.special(SpecialRegister::ThreadIndex).equal(0);
            k.when(leader, || {
                full.arrive_expecting(layouts[0].size_bytes() + layouts[1].size_bytes());
                for (index, (tiles, slabs)) in tiles.into_iter().enumerate().take(2) {
                    for slab in 0..slabs {
                        let (buffer, coordinates) = position(index, slab);
                        tiles.load(coordinates, buffer, full);
                    }
                }
            });
            let _ = full.wait(Cursor::new(k));

            let first_row = k.special(SpecialRegister::WarpIndex) * 32;
            let mut product = RegisterMatrix::zeros(k, 32, COLUMNS);
            for step in 0..layouts[0].steps() {
                let left = RegisterMatrix::load(ProductSide::Left, buffers[0], layouts[0], first_row, 32, step);
                let right = RegisterMatrix::load(ProductSide::Right, buffers[1], layouts[1], 0, COLUMNS, step);
                product = product.add_product(&left, &right);
            }
            let rounded = product.map(|_, pair| {
                let [first, second] = pair.unpack();
                first.round_pair::<T>(second, Rounding::NearestEven)
            });
            rounded.store(buffers[2], layouts[2], first_row);

            // The loop accumulates two equal products and keeps the largest element of each row so far, starting at 0.
            let zeros = RegisterMatrix::zeros(k, 32, CONTRACTED);
            let maximum = zeros.reduce_rows(|left, right| left.maximum(right));
            let state = (k.value(0u32), zeros, maximum);
            let (_, product, maximum) = k.repeat(state, |iteration, (index, mut product, maximum)| {
                for step in 0..transposed.steps() {
                    let right = RegisterMatrix::load(ProductSide::Right, buffers[1], transposed, 0, CONTRACTED, step);
                    product = product.add_product(&rounded.step(step), &right);
                }

                let current = product.reduce_rows(|left, right| left.maximum(right));
                let maximum = maximum.map(|position, previous| previous.maximum(current.at(position)));
                let state = (index + 1, product, maximum);
                iteration.exit_when(index.equal(1), state.clone());
                state
            });
            product.for_each(|position, pair| {
                let index = (first_row + position.row()) * CONTRACTED + position.column();
                let maximum = maximum.at(position);
                k.parameter(output).offset(index).cast::<Pair<f32>>().store(pair - maximum.pair(maximum));
            });
            product.reduce_rows(|left, right| left + right).for_each(|row, sum| {
                k.parameter(rows).offset(first_row + row).store(sum);
            });

            k.proxy_fence();
            k.block_barrier().join();
            k.when(leader, || {
                let (tiles, slabs) = tiles[2];
                for slab in 0..slabs {
                    let (buffer, coordinates) = position(2, slab);
                    tiles.store(buffer, coordinates);
                }
                k.commit_bulk_group();
                k.wait_for_bulk_writes(0);
            });
            Ok(())
        });

        let dense = |index: usize, value: &dyn Fn(u32, u32) -> i32| {
            let [outer, contracted] = shapes[index];
            let count = outer * contracted;
            (0..count)
                .map(|position| match orders[index] {
                    MatrixOrder::Contracted => value(position / contracted, position % contracted),
                    MatrixOrder::Outer => value(position % outer, position / outer),
                })
                .map(encode::<T>)
                .collect::<Vec<_>>()
        };
        // Elements are -1, 0 or 1, so that every element of `D` is exact in half precision.
        let left = |row, index| element(row, index, 1) % 2;
        let right = |column, index| element(index, column, 2) % 2;
        let product = |row, column| (0..CONTRACTED).map(|index| left(row, index) * right(column, index)).sum::<i32>();
        let images = [dense(0, &left), dense(1, &right), vec![0u16; (ROWS * COLUMNS) as usize]];
        let arrays = images.map(|image| device.upload(&image));
        let mut arguments = vec![];
        for (index, array) in arrays.into_iter().enumerate() {
            let layout = layouts[index];
            let [outer, contracted] = shapes[index];
            let extents = match orders[index] {
                MatrixOrder::Contracted => [contracted, outer],
                MatrixOrder::Outer => [outer, contracted],
            };
            let tile = [layout.span_bytes() / 2, layout.slab_rows()];
            let strides = [2 * u64::from(extents[0])];
            let layout = CudaTensorMapLayout::new(r#type, extents.map(u64::from), strides, tile).with_swizzle(swizzle);
            arguments.push(CudaKernelArgument::from(device.launcher().encode_tensor_map(array, &layout).unwrap()));
        }
        let output = device.upload(&vec![0f32; (ROWS * CONTRACTED) as usize]);
        let sums = device.upload(&vec![0f32; ROWS as usize]);
        arguments.extend([output, sums].map(CudaKernelArgument::from));
        device.launch(program.unwrap(), [1; 3], arguments);

        let context = format!("{type:?}, {swizzle:?}, {orders:?}");
        assert_eq!(device.download::<u16>(arrays[2], (ROWS * COLUMNS) as usize), dense(2, &product), "{context}");
        let output = device.download::<f32>(output, (ROWS * CONTRACTED) as usize);
        let sums = device.download::<f32>(sums, ROWS as usize);
        for row in 0..ROWS {
            let products = (0..COLUMNS).map(|column| product(row, column)).collect::<Vec<_>>();
            let expected = (0..CONTRACTED)
                .map(|index| {
                    (0..COLUMNS).map(|column| 2 * products[column as usize] * right(column, index)).sum::<i32>()
                })
                .collect::<Vec<_>>();
            let maximum = *expected.iter().max().unwrap().max(&0);
            let actual = &output[(row * CONTRACTED) as usize..][..CONTRACTED as usize];
            let differences = expected.iter().map(|value| (value - maximum) as f32).collect::<Vec<_>>();
            assert_eq!(actual, differences, "row {row}: {context}");
            assert_eq!(sums[row as usize], expected.iter().sum::<i32>() as f32, "row {row}: {context}");
        }
    }

    #[test]
    #[ignore = "requires a B200 or DGX Spark and ptxas"]
    fn test_register_matrix_add_product_gpu() {
        let device = Device::new();
        let orders = [MatrixOrder::Contracted, MatrixOrder::Outer];
        for swizzle in [
            CudaTensorMapSwizzle::None,
            CudaTensorMapSwizzle::Bytes32,
            CudaTensorMapSwizzle::Bytes64,
            CudaTensorMapSwizzle::Bytes128,
        ] {
            for left in orders {
                for right in orders {
                    // The store has the order of the right-hand side input to limit the number of launches.
                    verify_products::<BF16>(&device, CudaScalarType::BF16, swizzle, [left, right, right]);
                }
            }
        }
        verify_products::<F16>(&device, CudaScalarType::F16, CudaTensorMapSwizzle::Bytes128, [orders[0]; 3]);
    }
}
