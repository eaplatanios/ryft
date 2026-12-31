//! Explicit kernels, matrix views and array helpers that stage Mosaic operations.
//!
//! [`ExplicitKernel`] assigns instructions to warps while it traces a kernel. [`MatrixRef`] selects and transforms the
//! matrices of explicit products. Use [`trace_event`] to record when a program reaches a point in the kernel.
//!
//! Each product helper uses the caller's [`StagingContext`] to stage a [`GpuOperation`]. A kernel can stage a product
//! in its entry region or a nested trace. The compiler checks the target and region when it admits the kernel. It can
//! lower tensor memory operations in the entry region and in bounded loop bodies.
//!
//! Use [`tmem_matmul`] for `F16`, `BF16`, `I8`, `F8E4M3FN` or `F8E5M2` matrices without block scales and
//! [`tmem_scaled_matmul`] for `MXFP8` or `NVFP4` matrices. To sum several products without block scales in a single
//! tensor memory allocation, pass input references to [`tmem_matmul_sum`] or control the reads and waits inside
//! [`with_tmem_accumulator`]. On compute capabilities 12.0 and 12.1, use [`nvfp4_matmul`] for packed `NVFP4` inputs.

use ryft_core::{
    ArrayIrType, ArrayType, DataType, ProgramError, ProjectedValue, StagingContext, Tracer, TypeError, Typed,
    ValueProjection,
};
use ryft_kernels::{KernelOperation, KernelRead};

use crate::kernels::gpu::accumulation_type;
use crate::kernels::gpu::operations::GpuOperation;
use crate::kernels::gpu::tmem::TmemOperation;

mod explicit;
mod matrices;

pub use explicit::ExplicitKernel;
pub use matrices::MatrixRef;

/// Records `id` and the device time at the current point in a single-block program.
///
/// Pass a read-write parameter that maps each program to a disjoint, in-bounds `U64` vector. Its first word counts
/// events and each remaining pair holds one identifier and timestamp. For example, a five-word window records two
/// events. Initialize the count to zero before the first launch.
///
/// ```text
///   count | id₀ | time₀ | id₁ | time₁
/// ```
///
/// The count stops at one past capacity to signal overflow. A full window keeps its earliest events. A one-word
/// window therefore reports overflow on the first event. Only the count and the appended pairs change.
///
/// All threads in the block synchronize around the update. One thread samples the GPU global timer in nanoseconds.
/// To measure completion of asynchronous work, wait for it before recording the event. Host interpretation records
/// the same identifiers with zero timestamps. Omit the calls and their buffer when timing an uninstrumented kernel.
///
/// The compiler neither moves the read of a matrix past an event nor overlaps the product loops of a kernel that
/// records one, so such a kernel can need more shared memory and run slower than without events.
///
/// # Errors
///
/// Returns a [`ProgramError`] if `buffer` is not a reference to a static `U64` vector of odd length or staging fails.
/// The compiler checks the mapping and requires an ordinary single-block schedule without peer transfers or
/// pipelined loops.
pub fn trace_event<C>(buffer: &Tracer<C>, id: u32) -> Result<(), ProgramError>
where
    C: StagingContext<Type = ArrayIrType, Operation = KernelOperation<GpuOperation>>,
{
    let operation = KernelOperation::Extension(GpuOperation::Trace { id });
    buffer.context().bind(operation, vec![], std::slice::from_ref(buffer))?;
    Ok(())
}

/// Stages a dense [`GpuOperation::Nvfp4`] product with a tensor scale and an `F32` addend. Pack the `E2M1` inputs into
/// `U8` arrays of shape `[M, K / 2]` and `[N, K / 2]`. Store the `F8E4M3FN` scales in arrays of shape `[M, K / 16]` and
/// `[N, K / 16]`. The right-hand side input and its scales are transposed.
///
/// The operation scales the product by the `F32` scalar `tensor_scale`, then adds `addend` of shape `[M, N]`. Native
/// execution requires complete 16-by-8-by-64 tiles, compute capability 12.0 or 12.1 and one warp per block.
///
/// # Errors
///
/// Returns a [`ProgramError`] if the inputs belong to different traces, their shapes or element types violate the
/// operation's contract, or staging the product fails.
pub fn nvfp4_matmul<C>(
    left: &ProjectedValue<ArrayType, Tracer<C>>,
    right: &ProjectedValue<ArrayType, Tracer<C>>,
    left_scales: &ProjectedValue<ArrayType, Tracer<C>>,
    right_scales: &ProjectedValue<ArrayType, Tracer<C>>,
    addend: &ProjectedValue<ArrayType, Tracer<C>>,
    tensor_scale: &ProjectedValue<ArrayType, Tracer<C>>,
) -> Result<ProjectedValue<ArrayType, Tracer<C>>, ProgramError>
where
    C: StagingContext<Type = ArrayIrType, Operation = KernelOperation<GpuOperation>>,
{
    let inputs = [left, right, left_scales, right_scales, addend, tensor_scale].map(|input| input.value().clone());
    let operation = KernelOperation::Extension(GpuOperation::Nvfp4 { tensor_scale: true });
    let result = left.value().context().bind(operation, vec![], &inputs)?.remove(0);
    Ok(ValueProjection::<ArrayType>::into_projected(result)?)
}

/// Multiplies a tile of shape `[M, K]` by the transpose of a weight tile of shape `[N, K]` with native tensor memory
/// rounding. Returns an `F32` array of shape `[M, N]`. Pass both element tiles followed by both scale tiles.
///
///   - For `NVFP4`, pass packed `U8` elements `[M, K / 2]` and `[N, K / 2]` and `F8E4M3FN` block scales `[M, K / 16]`
///     and `[N, K / 16]`. Use the first two outputs of [`nvfp4_quantize`](crate::kernels::gpu::nvfp4_quantize).
///   - For `MXFP8`, pass `F8E4M3FN` elements `[M, K]` and `[K, N]` and `F8E8M0FNU` block scales `[M, K / 32]` and
///     `[N, K / 32]`. After [`mxfp8_quantize`](crate::kernels::gpu::mxfp8_quantize) on the weights, transpose only
///     the elements.
///
/// Native execution requires [`Mma::Tmem`](crate::kernels::gpu::Mma::Tmem), one block per 128 rows in the cluster and
/// the tile sizes of [`GpuOperation::BlockScaledMatmul`]. Apply any outer scales explicitly to the product or to the
/// completed sum. For logical elements and portable rounding, use [`ScaledDot`](ryft_core::ScaledDot) through
/// `left.scaled_dot(right, left_scales, right_scales)` in a kernel body.
///
/// # Errors
///
/// Returns a [`ProgramError`] for incompatible input types or traces, or if staging the product fails.
pub fn tmem_scaled_matmul<C>(
    left: &ProjectedValue<ArrayType, Tracer<C>>,
    right: &ProjectedValue<ArrayType, Tracer<C>>,
    left_scales: &ProjectedValue<ArrayType, Tracer<C>>,
    right_scales: &ProjectedValue<ArrayType, Tracer<C>>,
) -> Result<ProjectedValue<ArrayType, Tracer<C>>, ProgramError>
where
    C: StagingContext<Type = ArrayIrType, Operation = KernelOperation<GpuOperation>>,
{
    let inputs = [left, right, left_scales, right_scales].map(|input| input.value().clone());
    let operation = KernelOperation::Extension(GpuOperation::BlockScaledMatmul);
    let result = left.value().context().bind(operation, vec![], &inputs)?.remove(0);
    Ok(ValueProjection::<ArrayType>::into_projected(result)?)
}

/// Multiplies matrices of shapes `[M, K]` and `[K, N]` into a fresh array of shape `[M, N]` with `F32` elements,
/// or `I32` elements for `I8` inputs. The [`TmemOperation::Mma`] contract requires 64, 128 or 256 rows, a positive
/// multiple of 32 bytes per row for `K`, and a multiple of 8 up to 256 or exactly 512 for `N`. `I8` inputs, 64 rows and
/// two blocks need larger multiples, as that operation describes. Both inputs must have the same `F32`, `F16`, `BF16`,
/// or `I8` type, or each can independently use `F8E4M3FN` or `F8E5M2`. `F32` inputs lose their low 13 mantissa bits.
///
/// The accumulator and its completion token are private to this call. The helper commits and waits for the
/// multiplication, loads the result, then releases the accumulator before returning. A staging error must abort the
/// enclosing trace. Use [`with_tmem_accumulator`] to sum several products in the same allocation.
///
/// Use this helper in the kernel entry region or in a bounded loop body. Each iteration gets its own accumulator.
/// Native lowering requires compute capability 10.0, 10.1, 10.3, 10.7 or 11.0. Only 10.0, 10.1 and 11.0 support
/// `I8` products. Each cluster needs one block of 128 threads per 64 or 128 rows, or 256 threads per block when a
/// second warpgroup stores the preceding result. A single block can also use 192 threads to dedicate separate warps to
/// matrix instructions and copies. Two blocks with 192 threads each reject this helper, because they only admit sums
/// of several products that a loop adds to one accumulator.
///
/// # Errors
///
/// Returns a [`ProgramError`] for incompatible input types or traces, or if any step of the allocation, product,
/// completion, load or release fails.
#[inline]
pub fn tmem_matmul<C>(
    left: &ProjectedValue<ArrayType, Tracer<C>>,
    right: &ProjectedValue<ArrayType, Tracer<C>>,
) -> Result<ProjectedValue<ArrayType, Tracer<C>>, ProgramError>
where
    C: StagingContext<Type = ArrayIrType, Operation = KernelOperation<GpuOperation>>,
{
    with_tmem_accumulator(left, right, |_| Ok(()))
}

/// Accumulates `left[i] × right[i]` in increasing index order using one tensor memory allocation. For example,
/// `tmem_matmul_sum([&a, &c], [&b, &d])` computes `a × b + c × d`. The sequence must be non-empty and each pair must
/// meet the [`tmem_matmul`] requirements and produce the same output shape.
///
/// The array length is fixed at staging time. Each subsequent pair loads between the previous product's commit and
/// wait. Native lowering requires these reads to qualify for prefetch as described in [`with_tmem_accumulator`]. Use
/// that function to supply previously loaded values or to wait explicitly before loading a pair.
///
/// # Errors
///
/// Returns a [`ProgramError`] for an empty sequence, an invalid load or product, or a failure to stage the tensor
/// memory operations. Propagate failures to abort the enclosing trace.
pub fn tmem_matmul_sum<C, const N: usize>(
    left: [&impl KernelRead<ProjectedValue<ArrayType, Tracer<C>>>; N],
    right: [&impl KernelRead<ProjectedValue<ArrayType, Tracer<C>>>; N],
) -> Result<ProjectedValue<ArrayType, Tracer<C>>, ProgramError>
where
    C: StagingContext<Type = ArrayIrType, Operation = KernelOperation<GpuOperation>>,
{
    let mut pairs = left.into_iter().zip(right);
    let Some((left, right)) = pairs.next() else {
        return Err(TypeError::invalid("tensor memory accumulation requires at least one product").into());
    };

    with_tmem_accumulator(&left.load()?, &right.load()?, |accumulator| {
        for (left, right) in pairs {
            accumulator.accumulate(&left.load()?, &right.load()?)?;
        }
        Ok(())
    })
}

/// Stages the product of `left` and `right` and lends its [`TmemAccumulator`] to `function` for additional products.
/// Each pair of matrices must satisfy the [`tmem_matmul`] contract and yield the same shape and accumulator type. The
/// contraction length and the floating-point element types can change between products.
///
/// The first multiplication initializes one private allocation. Each multiplication commits immediately.
/// [`TmemAccumulator::accumulate`] waits before issuing the next product. On success, this function waits for the final
/// product, loads the sum once, releases the allocation and returns the resulting immutable array.
///
/// In the entry region with one block per cluster, the compiler can prefetch the next pair of inputs while the
/// previous product runs. Immediately after a commit, load two complete windows directly from read-only parameters
/// in left-to-right order. Each row must start on a four-byte boundary. Pass both values immediately to
/// [`TmemAccumulator::accumulate`] to enable prefetch. Reusing either input later keeps its snapshot live.
///
/// On one or two blocks, independent array operations such as transposing a previously loaded input, complete writes,
/// tile stores and loads of other accumulators can run between a commit and its wait. Call [`TmemAccumulator::wait`]
/// before any other work that needs a block barrier, including loops, conditions, masked and atomic reference updates,
/// other tensor memory operations, quantization and reads that do not qualify for prefetch.
///
/// Use this function inside an ordinary Rust helper for a kernel with [`GpuOperation`] extensions. For example,
/// the following helper computes the sum of two matrix products:
///
/// ```
/// use ryft_core::{ArrayIrType, ArrayType, ProgramError, ProjectedValue, StagingContext, Tracer};
/// use ryft_kernels::KernelOperation;
/// use ryft_mosaic::kernels::gpu::{GpuOperation, with_tmem_accumulator};
///
/// type Matrix<C> = ProjectedValue<ArrayType, Tracer<C>>;
///
/// fn sum<C>(a: &Matrix<C>, b: &Matrix<C>, c: &Matrix<C>, d: &Matrix<C>) -> Result<Matrix<C>, ProgramError>
/// where
///     C: StagingContext<Type = ArrayIrType, Operation = KernelOperation<GpuOperation>>,
/// {
///     with_tmem_accumulator(a, b, |accumulator| accumulator.accumulate(c, d))
/// }
/// ```
///
/// # Errors
///
/// Returns a [`ProgramError`] if a product has incompatible types or traces, if `function` fails, or if staging any
/// tensor memory operation fails. Errors invalidate the enclosing trace even if caught by the caller. Staging does not
/// roll back operations already emitted into the failed trace.
pub fn with_tmem_accumulator<C>(
    left: &ProjectedValue<ArrayType, Tracer<C>>,
    right: &ProjectedValue<ArrayType, Tracer<C>>,
    function: impl FnOnce(&mut TmemAccumulator<'_, C>) -> Result<(), ProgramError>,
) -> Result<ProjectedValue<ArrayType, Tracer<C>>, ProgramError>
where
    C: StagingContext<Type = ArrayIrType, Operation = KernelOperation<GpuOperation>>,
{
    let context = left.value().context();
    let rows = matrix_extent(&left.r#type(), 0).map_err(|error| context.error(error.into()))?;
    let columns = matrix_extent(&right.r#type(), 1).map_err(|error| context.error(error.into()))?;
    let data_type = accumulation_type(left.r#type().data_type(), None);
    let allocation = Allocation::allocate(context, rows, columns, data_type)?;
    let token = allocation.issue(left.value(), right.value(), false)?;
    let mut accumulator = TmemAccumulator { allocation: &allocation, pending: Ok(Some(token)) };

    // The callback can fail independently of the builder. Record its error so that catching it outside this scope
    // cannot leave a trace with an outstanding product and an unreleased allocation.
    function(&mut accumulator).map_err(|error| context.error(error))?;

    accumulator.wait()?;
    let result = allocation.load()?;
    allocation.release()?;

    Ok(result)
}

/// Exclusive access to a sum of products inside [`with_tmem_accumulator`]. Pass this handle by mutable borrow to other
/// Rust helpers in the same trace. The scope owns the allocation and controls the final load and release. Rust prevents
/// retaining the handle beyond the callback.
///
/// ```compile_fail,E0521
/// # use ryft_core::{ArrayType, ProgramError, ProjectedValue};
/// # use ryft_kernels::KernelTracer;
/// # use ryft_mosaic::kernels::gpu::{GpuOperation, with_tmem_accumulator};
/// # type Matrix = ProjectedValue<ArrayType, KernelTracer<GpuOperation>>;
/// # fn invalid(left: &Matrix, right: &Matrix) -> Result<(), ProgramError> {
/// let mut saved = None;
/// with_tmem_accumulator(left, right, |accumulator| {
///     saved = Some(accumulator);
///     Ok(())
/// })?;
/// # Ok(())
/// # }
/// ```
///
/// A staged loop body cannot borrow this handle from its enclosing trace. To update one allocation across iterations,
/// carry its reference explicitly as described under [matrix resources](crate::kernels::gpu#matrix-resources).
///
/// ```compile_fail,E0308
/// # use ryft_core::{ArrayType, ProgramError, ProjectedValue, ValueProjection};
/// # use ryft_kernels::{KernelContextExtension, KernelTracer};
/// # use ryft_mosaic::kernels::gpu::{GpuOperation, with_tmem_accumulator};
/// # type Matrix = ProjectedValue<ArrayType, KernelTracer<GpuOperation>>;
/// # fn invalid(left: &Matrix, right: &Matrix) -> Result<Matrix, ProgramError> {
/// with_tmem_accumulator(left, right, |accumulator| {
///     let inputs = vec![left.value().clone(), right.value().clone()];
///     left.value().context().for_loop(0..2, None, inputs, |_, state| {
///         let a = ValueProjection::<ArrayType>::into_projected(state[0].clone())?;
///         let b = ValueProjection::<ArrayType>::into_projected(state[1].clone())?;
///         accumulator.accumulate(&a, &b)?;
///         Ok(state)
///     })?;
///     Ok(())
/// })
/// # }
/// ```
pub struct TmemAccumulator<'o, C: StagingContext> {
    /// The scope retains ownership so even a nested helper cannot move the allocation out of it.
    allocation: &'o Allocation<C>,

    /// The committed token until its wait, or the first error that prevented a wait or a new product.
    pending: Result<Option<Tracer<C>>, ProgramError>,
}

impl<C> TmemAccumulator<'_, C>
where
    C: StagingContext<Type = ArrayIrType, Operation = KernelOperation<GpuOperation>>,
{
    /// Waits for the preceding product, then issues and commits the addition of `left` times `right` to the
    /// accumulator. Both inputs must belong to the same trace as the initial product and satisfy the matrix
    /// requirements of [`with_tmem_accumulator`].
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] for incompatible inputs or a staging failure. Subsequent waits and accumulations
    /// return the same error. The enclosing scope fails even if the callback catches it.
    pub fn accumulate(
        &mut self,
        left: &ProjectedValue<ArrayType, Tracer<C>>,
        right: &ProjectedValue<ArrayType, Tracer<C>>,
    ) -> Result<(), ProgramError> {
        self.wait()?;

        // Retain the first failure so a callback that catches it cannot publish a partial sum.
        self.pending = self.allocation.issue(left.value(), right.value(), true).map(Some);
        self.pending.as_ref().map(|_| ()).map_err(Clone::clone)
    }

    /// Stages a wait for the current product, keeping its allocation available for further accumulation. Call this
    /// before staging work that needs a block barrier. Repeated calls without an intervening [`Self::accumulate`]
    /// stage just one wait, including the automatic wait at the end of the scope.
    ///
    /// # Errors
    ///
    /// Returns the first [`ProgramError`] encountered while waiting or accumulating. The enclosing scope fails even
    /// if the callback catches the error.
    pub fn wait(&mut self) -> Result<(), ProgramError> {
        let Some(token) = self.pending.as_ref().map_err(Clone::clone)? else { return Ok(()) };
        let operation = KernelOperation::Extension(GpuOperation::Tmem(TmemOperation::Wait.into()));
        self.pending = token.context().bind(operation, vec![], std::slice::from_ref(token)).map(|_| None);
        self.pending.as_ref().map(|_| ()).map_err(Clone::clone)
    }
}

/// Owns one allocation in the current trace.
struct Allocation<C: StagingContext> {
    /// Reference created by [`TmemOperation::Allocate`].
    root: Tracer<C>,
}

impl<C> Allocation<C>
where
    C: StagingContext<Type = ArrayIrType, Operation = KernelOperation<GpuOperation>>,
{
    /// Allocates one uninitialized destination.
    fn allocate(context: &C, rows: u16, columns: u16, data_type: DataType) -> Result<Self, ProgramError> {
        let operation = GpuOperation::Tmem(TmemOperation::Allocate { rows, columns, data_type }.into());
        let root = context.bind(KernelOperation::Extension(operation), vec![], &[])?.remove(0);
        Ok(Self { root })
    }

    /// Reserves the allocation and commits the product. Its token remains private until the next wait.
    fn issue(&self, left: &Tracer<C>, right: &Tracer<C>, accumulate: bool) -> Result<Tracer<C>, ProgramError> {
        let inputs = [left.clone(), right.clone(), self.root.clone()];
        let operation =
            GpuOperation::Tmem(TmemOperation::Mma { accumulate: accumulate.into(), left_in_tmem: false }.into());
        let token = self.root.context().bind(KernelOperation::Extension(operation), vec![], &inputs)?.remove(0);
        let commit = KernelOperation::Extension(GpuOperation::Tmem(TmemOperation::Commit.into()));
        self.root.context().bind(commit, vec![], std::slice::from_ref(&token))?;
        Ok(token)
    }

    /// Loads an immutable result independent of the allocation's subsequent release.
    fn load(&self) -> Result<ProjectedValue<ArrayType, Tracer<C>>, ProgramError> {
        let operation = KernelOperation::Extension(GpuOperation::Tmem(TmemOperation::Load.into()));
        let value = self.root.context().bind(operation, vec![], std::slice::from_ref(&self.root))?.remove(0);
        Ok(ValueProjection::<ArrayType>::into_projected(value)?)
    }

    /// Consumes the handle explicitly so a failed release propagates to the trace.
    fn release(self) -> Result<(), ProgramError> {
        let operation = KernelOperation::Extension(GpuOperation::Tmem(TmemOperation::Release.into()));
        self.root.context().bind(operation, vec![], std::slice::from_ref(&self.root))?;
        Ok(())
    }
}

/// Reads an allocation dimension and checks the width of the operation's payload.
fn matrix_extent(input: &ArrayType, axis: usize) -> Result<u16, TypeError> {
    let shape = input
        .static_shape()
        .filter(|shape| shape.dimensions().len() == 2)
        .ok_or_else(|| TypeError::invalid("tensor memory multiplication requires two statically shaped matrices"))?;
    u16::try_from(shape.dimensions()[axis])
        .map_err(|_| TypeError::invalid("tensor memory accumulator extent exceeds the `u16` allocation range"))
}

#[cfg(test)]
mod tests {
    use std::f32::consts::{LN_2, LOG2_E};
    use std::num::NonZeroUsize;
    use std::ops::Range;

    use indoc::indoc;
    use pretty_assertions::assert_eq;

    use ryft_core::{
        Add, And, Array, ArrayIrValue, Broadcast, Compare, Context, ConvertElementType, DataType, DimensionToScalar,
        Div, Exp, InstructionId, Log, Maximum, Minimum, Mul, Reduce, ReferenceRead, ReferenceRoot, ReferenceWrite,
        Reshape, Select, Sub, TracingContext, Transpose, bf16, f16,
    };
    use ryft_kernels::KernelParameterAccess::{ReadOnly, WriteOnly};
    use ryft_kernels::MappingExpression::{Constant, GridCoordinate};
    use ryft_kernels::authoring::references::KernelReference;
    use ryft_kernels::{
        BoundaryPolicy, Grid, GridAxis, KernelCallOperation, KernelCompiler, KernelContextExtension, KernelDefinition,
        KernelError, KernelInitializationError, KernelParameter, KernelParameterAccess, KernelReferenceTarget,
        KernelSchedule, KernelValidationError, MappingExpression, ParameterWindow,
    };
    use ryft_macros::kernel;
    use ryft_mlir::dialects::nvvm::WgmmaType;
    use ryft_mlir::{Attribute, Context as MlirContext, IntegerAttributeRef, Operation};

    use crate::kernels::gpu::scheduling::{LoopWork, Schedule};
    use crate::kernels::gpu::tests::{dense_definition, operations};
    use crate::kernels::gpu::{Compiler, Exponential, Launch, Options, Target};

    use super::*;

    /// Context for a kernel trace with Mosaic operations.
    type TestContext = TracingContext<ArrayIrValue<Array>, KernelOperation<GpuOperation>>;

    /// Array argument of a helper that also works inside nested regions.
    type Matrix<C> = ProjectedValue<ArrayType, Tracer<C>>;

    /// Ordinary Rust wrapper that selects the same operation family as its caller.
    fn product<C>(left: &Matrix<C>, right: &Matrix<C>) -> Result<Matrix<C>, ProgramError>
    where
        C: StagingContext<Type = ArrayIrType, Operation = KernelOperation<GpuOperation>>,
    {
        tmem_matmul(left, right)
    }

    /// Stages the same product as [`product`] through an inline kernel helper.
    #[kernel(inline, crate = "ryft_kernels", extension = self::GpuOperation)]
    #[inline]
    fn inline_product(left: &Array, right: &Array) -> Array {
        tmem_matmul(left, right)
    }

    /// Combines two tensor scales using portable arithmetic in the caller's operation family.
    #[kernel(inline, crate = "ryft_kernels")]
    fn scale(left: &Array, right: &Array) -> Array {
        left * right
    }

    /// Calls a portable helper from an inline kernel specialized to [`GpuOperation`].
    #[kernel(inline, crate = "ryft_kernels", extension = self::GpuOperation)]
    fn scaled_product(
        left: &Array,
        right: &Array,
        left_scales: &Array,
        right_scales: &Array,
        addend: &Array,
        first: &Array,
        second: &Array,
    ) -> Array {
        nvfp4_matmul(left, right, left_scales, right_scales, addend, scale(first, second))
    }

    /// Adds a product on behalf of the scope owner.
    fn add_product<C>(
        accumulator: &mut TmemAccumulator<'_, C>,
        left: &Matrix<C>,
        right: &Matrix<C>,
    ) -> Result<(), ProgramError>
    where
        C: StagingContext<Type = ArrayIrType, Operation = KernelOperation<GpuOperation>>,
    {
        accumulator.accumulate(left, right)
    }

    /// Whole-array inputs read by the helper in source order.
    fn call(inputs: impl IntoIterator<Item = ArrayType>) -> KernelCallOperation {
        let parameters = inputs
            .into_iter()
            .map(|input| KernelParameter::whole_array(input, KernelParameterAccess::ReadOnly).unwrap())
            .collect();
        KernelCallOperation::new(Grid::empty(), parameters).unwrap()
    }

    /// Stages a single product through the public tensor memory helper.
    #[kernel(crate = "ryft_kernels", extension = self::GpuOperation)]
    fn direct(
        #[input(data_type = F16, rank = 2)] left: &Array,
        #[input(data_type = F16, rank = 2)] right: &Array,
        #[output(data_type = F32, shape = [128, 32])] output: &mut Array,
    ) {
        output.store(tmem_matmul(left.load(), right.load()));
    }

    /// Checks that staging through a helper preserves the direct product and its kernel contract.
    fn assert_same_product(definition: &KernelDefinition<GpuOperation>, direct: &KernelDefinition<GpuOperation>) {
        definition.verify().unwrap();
        assert_eq!(definition.body().to_string(), direct.body().to_string());
        assert_eq!(definition.operation().output_types(), direct.operation().output_types());
        assert_eq!(definition.effects(), direct.effects());
        assert_eq!(definition.references(), direct.references());
        assert_eq!(definition.semantic_key().unwrap(), direct.semantic_key().unwrap());
    }

    // Ports of the Pallas examples that multiply matrices on Hopper, taken from JAX revision
    // [`532b404d`](https://github.com/jax-ml/jax/tree/532b404d77afa5b5748d1d100b61af2b43439488/jax/experimental/pallas/ops/gpu).
    //
    //   - `test_hopper_matmul` ports `hopper_matmul_mgpu.py`, with and without an addend.
    //   - `test_hopper_mixed_matmul` ports `hopper_mixed_type_matmul_mgpu.py`, which has a signed 8-bit left matrix.
    //   - `test_ragged_dot` ports `ragged_dot_mgpu.py` for both layouts of the right matrix.
    //   - `test_transposed_ragged_dot` ports `transposed_ragged_dot_mgpu.py`.
    //
    // Every kernel contracts 64 elements per step and carries an `F32` sum from one step to the next. The tiles of the
    // next step arrive in one slot while the warpgroup multiplies those in the other.
    //
    // ```text
    // left tile  ─▶ slot 0 or 1 ─┐
    //                            ├─▶ 4 instructions ─▶ 1 commit ─▶ wait for all ─▶ sum ─▶ epilogue ─▶ output tile
    // right tile ─▶ slot 0 or 1 ─┘          ▲                                       │
    //                                       └─────────────── next step ─────────────┘
    // ```
    //
    // The tests compare the host interpretation with sums that are exact in `F32` and then inspect the SM90 module.

    /// Number of output rows and of contracted elements in one product tile.
    const SIZE: usize = 64;

    /// Number of output columns in one product tile.
    const WIDTH: usize = 16;

    /// Number of contracted tiles. A third step has to reuse the first of the two slots.
    const STEPS: usize = 3;

    /// Number of output rows.
    const ROWS: usize = 2 * SIZE;

    /// Number of output columns.
    const COLUMNS: usize = 2 * WIDTH;

    /// Number of contracted elements.
    const CONTRACTED: usize = STEPS * SIZE;

    /// Number of groups in a ragged product.
    const GROUPS: usize = 3;

    /// Returns an element of the left matrix. The first row and [`right_element`]'s first column have the product 257.
    fn left_element(row: usize, index: usize) -> f32 {
        match (row, index) {
            (0, 0) => 256.0,
            (0, _) => 1.0,
            _ => ((5 * row + 7 * index) % 11) as f32 - 5.0,
        }
    }

    /// Returns an element of the right matrix that belongs to `group`.
    fn right_element(group: usize, index: usize, column: usize) -> f32 {
        match (group, index, column) {
            (0, 0 | 1, 0) => 1.0,
            (0, _, 0) => 0.0,
            _ => ((3 * group + 2 * index + 5 * column) % 13) as f32 * 0.25 - 1.5,
        }
    }

    /// Creates a matrix from the values of its elements and rounds them to `data_type`.
    fn matrix_from_fn(
        rows: usize,
        columns: usize,
        data_type: DataType,
        element: impl Fn(usize, usize) -> f32,
    ) -> Array {
        let elements = (0..rows * columns).map(|index| element(index / columns, index % columns)).collect();
        Array::matrix(rows, columns, elements).unwrap().convert_element_type(data_type).unwrap()
    }

    /// Describes a parameter of which each program accesses one complete block.
    fn block_parameter<const RANK: usize>(
        data_type: DataType,
        shape: [usize; RANK],
        access: KernelParameterAccess,
        block_shape: [usize; RANK],
        indices: [MappingExpression; RANK],
    ) -> (ArrayType, KernelParameterAccess, ParameterWindow) {
        let window = ParameterWindow::BlockIndices {
            block_shape: block_shape.into(),
            boundary: BoundaryPolicy::InBounds,
            indices: indices.into(),
        };
        (ArrayType::new_static(data_type, shape), access, window)
    }

    /// Creates a call with one program per output tile.
    fn output_tile_call(
        grid: impl IntoIterator<Item = usize>,
        parameters: Vec<(ArrayType, KernelParameterAccess, ParameterWindow)>,
    ) -> KernelCallOperation {
        let grid = Grid::new(grid.into_iter().map(GridAxis::parallel).collect()).unwrap();
        KernelCallOperation::from_windows(grid, parameters, vec![]).unwrap()
    }

    /// Returns an SM90 target with enough shared memory for the warpgroup products.
    fn hopper_target() -> Target {
        Target::new(9, 0).unwrap().with_maximum_shared_memory_bytes(227 * 1024).unwrap()
    }

    /// Stages a warpgroup product of two matrices with 16-bit elements, optionally added to an `F32` accumulator.
    fn multiply<C>(
        accumulator: Option<&Tracer<C>>,
        left: &Tracer<C>,
        right: &Tracer<C>,
    ) -> Result<Tracer<C>, ProgramError>
    where
        C: StagingContext<
                Type = ArrayIrType,
                Constant = ArrayIrValue<Array>,
                Operation = KernelOperation<GpuOperation>,
            >,
    {
        let operation = GpuOperation::Wgmma { accumulate: accumulator.is_some() };
        let inputs = accumulator.into_iter().chain([left, right]).cloned().collect::<Vec<_>>();
        Ok(left.context().bind(KernelOperation::Extension(operation), vec![], &inputs)?.remove(0))
    }

    /// Interprets each case and checks its output. Then checks the element types and the wait bound of the only
    /// warpgroup product in the generated module. Returns the numbers of product instructions, product commits, product
    /// waits, asynchronous copies, signed conversions, floating-point additions, tensor map copies for one block and
    /// tensor map copies for two blocks.
    fn check_hopper_kernel(
        (definition, schedule): &(KernelDefinition<GpuOperation>, Schedule),
        data_type: WgmmaType,
        cases: Vec<(Vec<Array>, Array)>,
    ) -> [usize; 8] {
        let kernel = definition.verify().unwrap();
        let work = LoopWork::new(&kernel).unwrap();
        let mut region = work.entry();
        while region.products().next().is_none() {
            region = region.only_loop().unwrap().body();
        }

        // One instruction contracts 16 elements. Commit all four together, as Pallas does for each of its products.
        let schedule = schedule
            .clone()
            .with_wgmma(&region.product(0).unwrap(), |groups| {
                for _ in 0..4 {
                    groups.issue()?;
                }
                groups.commit()?;
                groups.wait(0)
            })
            .unwrap();
        let options = Options::default().with_loop_schedule(schedule);

        // The epilogue of the matrix product with an addend has two copies in flight.
        let schedule = KernelSchedule::new().with_buffering_depth(2.try_into().unwrap());
        let target = hopper_target();
        for (inputs, expected) in cases {
            assert_eq!(Compiler.interpret(&kernel, &target, &options, &schedule, inputs, 6).unwrap(), vec![expected]);
        }

        let context = MlirContext::new();
        let module = Compiler.module(&context, &kernel, &target, &options, &schedule).unwrap();
        assert!(module.verify().unwrap());

        let data_type = context.nvvm_wgmma_type_attribute(data_type).unwrap();
        let mut counts = [0; 8];
        for operation in operations(&module) {
            let position = match operation.name().as_str().unwrap() {
                "nvvm.wgmma.mma_async" => {
                    for input in ["typeA", "typeB"] {
                        assert_eq!(operation.attribute(input).unwrap().unwrap(), data_type.as_ref());
                    }
                    0
                }
                "nvvm.wgmma.commit.group.sync.aligned" => 1,
                "nvvm.wgmma.wait.group.sync.aligned" => {
                    let bound = operation.attribute("group").unwrap().unwrap().cast::<IntegerAttributeRef>().unwrap();
                    assert_eq!(bound.signless_value(), 0);
                    2
                }
                "nvgpu.device_async_copy" => 3,
                "arith.sitofp" => 4,
                "arith.addf" => 5,
                "nvvm.cp.async.bulk.tensor.shared.cluster.global" => {
                    // Only a copy for both blocks has a seventh operand, which is the mask of its destinations.
                    6 + usize::from(operation.operand_count() == 7)
                }
                _ => continue,
            };
            counts[position] += 1;
        }

        counts
    }

    /// Multiplies two matrices and adds the optional addend, whose type is then also the type of the output. Pallas
    /// gives each block one warpgroup for the copies and two for the products. Here, a single warpgroup does both,
    /// since a product requires a block of exactly 128 threads. As in Pallas, two blocks can compute neighboring output
    /// tiles and share the copies of the input that both of them read. The `launch` requests this with one block per
    /// program. The grid axes for the rows and the columns of the output then select the shared input. It is the left
    /// one if the columns vary along the last axis and the right one if the rows do.
    fn matmul(
        left_type: DataType,
        right_type: DataType,
        addend_type: Option<DataType>,
        launch: Launch,
        [row_axis, column_axis]: [usize; 2],
    ) -> (KernelDefinition<GpuOperation>, Schedule) {
        let output_type = addend_type.unwrap_or(right_type);
        let output = |access| {
            let indices = [GridCoordinate(row_axis), GridCoordinate(column_axis)];
            block_parameter(output_type, [ROWS, COLUMNS], access, [SIZE, WIDTH], indices)
        };
        let mut parameters = vec![
            block_parameter(
                left_type,
                [ROWS, CONTRACTED],
                ReadOnly,
                [SIZE, CONTRACTED],
                [GridCoordinate(row_axis), Constant(0)],
            ),
            block_parameter(
                right_type,
                [CONTRACTED, COLUMNS],
                ReadOnly,
                [CONTRACTED, WIDTH],
                [Constant(0), GridCoordinate(column_axis)],
            ),
            output(WriteOnly),
        ];
        if addend_type.is_some() {
            parameters.push(output(ReadOnly));
        }

        ExplicitKernel::trace(output_tile_call([2, 2], parameters), launch, |_, references, _| {
            let context = references[0].context();
            let mut state = vec![context.scalar::<i64>(0)?, context.zeros::<f32>([SIZE, WIDTH])?];
            state.extend_from_slice(&references[..2]);
            let state = context.while_loop(
                STEPS,
                Some(2),
                state,
                |context, state| state[0].less_than(&context.scalar::<i64>(STEPS)?),
                |context, state| {
                    let [step, sum, left, right]: [_; 4] = state.try_into().unwrap();
                    let zero = context.scalar::<i64>(0)?;
                    let mut left_tile =
                        context.tile_load(&left, [SIZE, SIZE], &[zero.clone(), step.clone()], None::<bf16>)?;
                    let right_tile = context.tile_load(&right, [SIZE, WIDTH], &[step.clone(), zero], None::<bf16>)?;

                    // The slots hold the original bytes. There is no direct conversion from `I8` to a 16-bit type.
                    if left_type != right_type {
                        left_tile = left_tile.convert_element_type(DataType::F32)?.convert_element_type(right_type)?;
                    }

                    let sum = multiply(Some(&sum), &left_tile, &right_tile)?;
                    Ok(vec![step.add(&context.scalar::<i64>(1)?)?, sum, left, right])
                },
            )?;

            // Without an addend, the whole product is a single epilogue tile.
            let product = state[1].convert_element_type(output_type)?;
            let Some(addend) = references.get(3) else { return references[2].write(&product) };

            // Pallas rounds the product before the addition. Two epilogue tiles then add their columns of the addend,
            // which arrive in separate slots.
            let rounded = context.scratch::<f32>([SIZE, WIDTH], 16)?;
            rounded.write(&product.convert_element_type(DataType::F32)?)?;
            let mut copies = Vec::new();
            for columns in [0..WIDTH / 2, WIDTH / 2..WIDTH] {
                let columns = [None, Some(columns)];
                let slot = if output_type == DataType::F32 {
                    context.scratch::<f32>([SIZE, WIDTH / 2], 16)?
                } else {
                    context.scratch::<bf16>([SIZE, WIDTH / 2], 16)?
                };
                let token = context.async_copy(&addend.slice_ranges(&columns)?, &slot)?;
                copies.push((columns, slot, token));
            }

            for (columns, slot, token) in copies {
                context.wait(&token)?;
                let addend = slot.read()?.convert_element_type(DataType::F32)?;
                let sum = rounded.slice_ranges(&columns)?.read()?.add(&addend)?;
                references[2].slice_ranges(&columns)?.write(&sum.convert_element_type(output_type)?)?;
            }

            Ok(())
        })
        .unwrap()
    }

    /// Returns the launches and grid axes for [`matmul`] and the numbers of input copies with copy groups, with tensor
    /// maps for one block and with tensor maps for two blocks.
    fn hopper_launches() -> [(Launch, [usize; 2], [usize; 3]); 3] {
        let block = Launch::new(128).unwrap();
        let cluster = block.with_blocks_per_cluster(2).unwrap().with_blocks_per_program(1).unwrap();
        [(block, [0, 1], [4, 0, 0]), (cluster, [0, 1], [0, 2, 2]), (cluster, [1, 0], [0, 2, 2])]
    }

    /// Multiplies the rows of each group with the matrix of that group. The transposed right matrix stores its columns
    /// before the contracted elements. Pallas distributes the pairs of a group and a row tile over the blocks. Here,
    /// one program owns each output tile and visits its groups in order, since concurrent programs must write disjoint
    /// tiles.
    fn ragged_dot(right_transposed: bool) -> (KernelDefinition<GpuOperation>, Schedule) {
        let (right_shape, right_block, right_indices) = if right_transposed {
            let indices = [Constant(0), GridCoordinate(1), Constant(0)];
            ([GROUPS, COLUMNS, CONTRACTED], [GROUPS, WIDTH, CONTRACTED], indices)
        } else {
            let indices = [Constant(0), Constant(0), GridCoordinate(1)];
            ([GROUPS, CONTRACTED, COLUMNS], [GROUPS, CONTRACTED, WIDTH], indices)
        };
        let left_block = [SIZE, CONTRACTED];
        let output_indices = [GridCoordinate(0), GridCoordinate(1)];
        let parameters = vec![
            block_parameter(DataType::BF16, [ROWS, CONTRACTED], ReadOnly, left_block, [GridCoordinate(0), Constant(0)]),
            block_parameter(DataType::BF16, right_shape, ReadOnly, right_block, right_indices),
            block_parameter(DataType::U32, [GROUPS], ReadOnly, [GROUPS], [Constant(0)]),
            block_parameter(DataType::BF16, [ROWS, COLUMNS], WriteOnly, [SIZE, WIDTH], output_indices),
        ];

        let launch = Launch::new(128).unwrap();
        ExplicitKernel::trace(output_tile_call([2, 2], parameters), launch, |_, references, coordinates| {
            let context = references[0].context();
            let size = context.scalar::<u32>(SIZE)?;
            let first_row = coordinates[0].to_scalar()?.convert_element_type(DataType::U32)?.mul(&size)?;
            let mut state = vec![context.scalar::<u32>(0)?, first_row, context.zeros::<f32>([SIZE, WIDTH])?];
            state.extend_from_slice(&references[..3]);
            let state = context.for_loop(0..GROUPS, None, state, |group, state| {
                let [start, first_row, output, left, right, lengths]: [_; 6] = state.try_into().unwrap();
                let context = group.context();
                let zero = context.scalar::<u32>(0)?;
                let length = context.tile_load(&lengths, [1], std::slice::from_ref(&group), None::<u32>)?.reshape([])?;
                let end = start.add(&length)?;

                // Skip the contraction if the group has no rows in this tile.
                let last_row = end.minimum(&first_row.add(&context.scalar::<u32>(SIZE)?)?)?;
                let steps =
                    start.maximum(&first_row)?.less_than(&last_row)?.select(&context.scalar::<u32>(STEPS)?, &zero)?;
                let sum = context.zeros::<f32>([SIZE, WIDTH])?;
                let state = context.while_loop(
                    STEPS,
                    Some(2),
                    vec![zero, steps, sum, group.clone(), left.clone(), right.clone()],
                    |_, state| state[0].less_than(&state[1]),
                    |context, state| {
                        let [step, steps, sum, group, left, right]: [_; 6] = state.try_into().unwrap();
                        let zero = context.scalar::<u32>(0)?;
                        let left_tile =
                            context.tile_load(&left, [SIZE, SIZE], &[zero.clone(), step.clone()], None::<bf16>)?;
                        let right_tile = if right_transposed {
                            let indices = [group.clone(), zero, step.clone()];
                            let tile = context.tile_load(&right, [1, WIDTH, SIZE], &indices, None::<bf16>)?;
                            tile.reshape([WIDTH, SIZE])?.transpose([1, 0])?
                        } else {
                            let indices = [group.clone(), step.clone(), zero];
                            context
                                .tile_load(&right, [1, SIZE, WIDTH], &indices, None::<bf16>)?
                                .reshape([SIZE, WIDTH])?
                        };

                        let sum = multiply(Some(&sum), &left_tile, &right_tile)?;
                        Ok(vec![step.add(&context.scalar::<u32>(1)?)?, steps, sum, group, left, right])
                    },
                )?;

                let rows = context.iota::<u32>([SIZE, 1], 0)?.add(&first_row)?;
                let owned = rows.greater_than_or_equal(&start)?.and(&rows.less_than(&end)?)?;
                Ok(vec![end, first_row, owned.select(&state[2], &output)?, left, right, lengths])
            })?;

            references[3].write(&state[2].convert_element_type(DataType::BF16)?)
        })
        .unwrap()
    }

    // Ports of the Hopper flash attention kernels in `jax/experimental/pallas/ops/gpu/attention_mgpu.py` at JAX
    // revision `532b404d77afa5b5748d1d100b61af2b43439488`. They cover the forward pass with and without a causal mask
    // and both backward kernels. The backward pass has no causal mask in Pallas either.
    //
    // ```text
    // forward     Q ──► S = Q Kᵀ ──► P = exp(S - m) ──► O = a O + P V ──► O / l, log2 Σ exp(S)
    //                       ▲                                    ▲
    //                    K tiles                              V tiles
    //
    // queries     Q, dO ──► S = Q Kᵀ ──► P ──► dP = dO Vᵀ ──► dS = P (dP - δ) ──► dQ += dS K
    // keys        K, V ──► Sᵀ = K Qᵀ ──► Pᵀ ──► dV += Pᵀ dO ──► dPᵀ = V dOᵀ ──► dSᵀ ──► dK += dSᵀ Q
    // ```
    //
    // Here `m` and `l` are the running maximum and sum of each row, `a` rescales earlier tiles to the new maximum and
    // `δ` is the sum of `O dO` over each row. As in Pallas, asynchronous copies fill two slots per streamed array, so
    // the next tile arrives while the current one is multiplied. The ports differ from Pallas in these ways:
    //
    //   - Each block has one warpgroup and one query tile, because an explicit warpgroup product takes all 128 threads
    //     of its block. Pallas adds a warpgroup for the copies, and its forward kernel shares them between two query
    //     tiles.
    //   - Each product finishes before its result is visible. Pallas lets the products for `dV` and `dPᵀ` share one
    //     wait.
    //   - One loop masks every causal tile, up to the diagonal. Pallas has a separate loop for the tiles before it.
    //   - The backward kernels stream 32 rows at a time instead of 64, which would not fit in shared memory.
    //
    // The batch axis would only repeat the grid and is left out. The backward kernels return one gradient per query
    // head. Pallas also sums the gradients of query heads with a common key head outside its kernels.

    /// Number of tokens in the attention layer.
    const TOKENS: usize = 128;

    /// Number of query heads.
    const QUERY_HEADS: usize = 4;

    /// Number of key heads, each of which serves the same number of consecutive query heads.
    const KEY_HEADS: usize = 2;

    /// Number of elements per head of each query, key and value.
    const HEAD_SIZE: usize = 64;

    /// Rows of the array that stays in registers or shared memory for a whole program.
    const TILE: usize = 64;

    /// Rows that the backward kernels stream per iteration.
    const STEP: usize = 32;

    /// Relative error of a sum whose terms and result are each rounded to `F16`, which has 11 significant bits. The
    /// last term covers `F32` arithmetic. A sum of 128 terms contributes less than 2⁻¹⁷ and each exponential less than
    /// 2⁻¹⁸.
    const F16_ERROR: f32 = 1.0 / 2048.0 + 1.0 / 2048.0 + 1.0 / 16384.0;

    /// Returns the type of a matrix with one row per token and `heads` consecutive groups of columns.
    fn matrix_type(heads: usize) -> ArrayType {
        ArrayType::new_static(DataType::F16, [TOKENS, heads * HEAD_SIZE])
    }

    /// Returns the type of an array with one row per query head and one column per token.
    fn residual_type() -> ArrayType {
        ArrayType::new_static(DataType::F32, [QUERY_HEADS, TOKENS])
    }

    /// Returns pseudorandom multiples of 1/8 in `[-0.75, 0.75]`, so that `F32` represents every sum of products
    /// exactly.
    fn random_matrix(mut state: u64, heads: usize) -> Vec<f32> {
        (0..TOKENS * heads * HEAD_SIZE)
            .map(|_| {
                state = state.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(1);
                ((state >> 33) % 13) as f32 / 8.0 - 0.75
            })
            .collect()
    }

    /// Converts a matrix to its `F16` kernel input.
    fn attention_matrix(elements: &[f32]) -> Array {
        let r#type = matrix_type(elements.len() / (TOKENS * HEAD_SIZE));
        Array::from_fn_elements(r#type, |index| Ok(f16::from_f32(elements[index]))).unwrap()
    }

    /// Returns the row of `token` within the columns of one of `heads` heads.
    fn head_row(token: usize, heads: usize, head: usize) -> Range<usize> {
        let start = (token * heads + head) * HEAD_SIZE;
        start..start + HEAD_SIZE
    }

    /// Inputs and results of one attention layer, computed in `F32` from the definition of attention and its
    /// derivatives without tiles or running sums. Each matrix is paired with the sum of the absolute values of its
    /// terms, which scales the rounding error of a kernel.
    struct Attention {
        queries: Vec<f32>,
        keys: Vec<f32>,
        values: Vec<f32>,
        output: Vec<[f32; 2]>,
        output_gradient: Vec<f32>,
        normalizers: Vec<f32>,
        deltas: Vec<f32>,
        query_gradient: Vec<[f32; 2]>,
        key_gradient: Vec<[f32; 2]>,
        value_gradient: Vec<[f32; 2]>,
    }

    impl Attention {
        /// Computes every result. Row `i` of a causal layer attends to the first `i + 1` tokens.
        fn new(causal: bool) -> Self {
            fn dot(left: &[f32], right: &[f32]) -> f32 {
                left.iter().zip(right).map(|(left, right)| left * right).sum()
            }

            fn accumulate(sums: &mut [[f32; 2]], factor: f32, magnitude: f32, terms: &[f32]) {
                for (sum, term) in sums.iter_mut().zip(terms) {
                    sum[0] += factor * term;
                    sum[1] += magnitude * term.abs();
                }
            }

            let [queries, output_gradient] = [1, 2].map(|seed| random_matrix(seed, QUERY_HEADS));
            let [keys, values] = [3, 4].map(|seed| random_matrix(seed, KEY_HEADS));
            let zeros = vec![[0.0; 2]; queries.len()];
            let [mut output, mut query_gradient, mut key_gradient, mut value_gradient] = [(); 4].map(|_| zeros.clone());
            let mut normalizers = Vec::new();
            let mut deltas = Vec::new();

            for head in 0..QUERY_HEADS {
                let key_row = |token| head_row(token, KEY_HEADS, head * KEY_HEADS / QUERY_HEADS);
                for token in 0..TOKENS {
                    let row = head_row(token, QUERY_HEADS, head);
                    let (query, gradient) = (&queries[row.clone()], &output_gradient[row.clone()]);
                    let count = if causal { token + 1 } else { TOKENS };

                    let scores = (0..count).map(|key| dot(query, &keys[key_row(key)])).collect::<Vec<_>>();
                    let maximum = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let weights = scores.iter().map(|score| (score - maximum).exp()).collect::<Vec<_>>();
                    let sum = weights.iter().sum::<f32>();
                    normalizers.push((maximum + sum.ln()) * LOG2_E);

                    // The derivative of a softmax subtracts the weighted mean of the incoming gradients. This mean
                    // equals the sum of `O dO` over the row, which Pallas passes to its backward kernels.
                    let weights = weights.iter().map(|weight| weight / sum).collect::<Vec<_>>();
                    let gradients = (0..count).map(|key| dot(gradient, &values[key_row(key)])).collect::<Vec<_>>();
                    let delta = dot(&weights, &gradients);
                    deltas.push(delta);

                    for key in 0..count {
                        let weight = weights[key];
                        let score_gradient = weight * (gradients[key] - delta);
                        let magnitude = weight * (gradients[key].abs() + delta.abs());
                        accumulate(&mut output[row.clone()], weight, weight, &values[key_row(key)]);
                        accumulate(&mut query_gradient[row.clone()], score_gradient, magnitude, &keys[key_row(key)]);

                        let key = head_row(key, QUERY_HEADS, head);
                        accumulate(&mut key_gradient[key.clone()], score_gradient, magnitude, query);
                        accumulate(&mut value_gradient[key], weight, weight, gradient);
                    }
                }
            }

            Self {
                queries,
                keys,
                values,
                output,
                output_gradient,
                normalizers,
                deltas,
                query_gradient,
                key_gradient,
                value_gradient,
            }
        }

        /// Returns the normalizers and `δ`, which a backward kernel receives in addition to its four matrices.
        fn residuals(&self) -> [Array; 2] {
            [&self.normalizers, &self.deltas].map(|elements| Array::from_elements(residual_type(), elements).unwrap())
        }
    }

    /// Checks each element against its reference within `error` times the magnitude of its terms. The absolute part of
    /// the bound covers 128 weights or gradients below the smallest normal `F16`, each of which rounds by up to 2⁻²⁵.
    fn assert_close(actual: &Array, expected: &[[f32; 2]], error: f32) {
        let actual = actual.converted_to(DataType::F32).unwrap().elements::<f32>().unwrap();
        assert_eq!(actual.len(), expected.len());
        for (index, (actual, [expected, magnitude])) in actual.iter().zip(expected).enumerate() {
            let bound = error * magnitude + 1.0 / 131072.0;
            assert!(
                (actual - expected).abs() <= bound,
                "element {index}: {actual} is not within {bound} of {expected}"
            );
        }
    }

    /// Returns the window of a matrix that starts at a multiple of its shape on both axes.
    fn block_window(block_shape: [usize; 2], indices: [MappingExpression; 2]) -> ParameterWindow {
        ParameterWindow::BlockIndices {
            block_shape: block_shape.to_vec(),
            boundary: BoundaryPolicy::InBounds,
            indices: indices.to_vec(),
        }
    }

    /// Creates a call with one program per key head, query head of that key head, and tile. The closure receives the
    /// key head, the query head and the tile.
    fn attention_call(
        parameters: impl FnOnce([MappingExpression; 3]) -> Vec<(ArrayType, KernelParameterAccess, ParameterWindow)>,
    ) -> KernelCallOperation {
        let heads = QUERY_HEADS / KEY_HEADS;
        let grid = Grid::new([KEY_HEADS, heads, TOKENS / TILE].map(GridAxis::parallel).to_vec()).unwrap();
        let query_head = GridCoordinate(0) * Constant(heads) + GridCoordinate(1);
        let parameters = parameters([GridCoordinate(0), query_head, GridCoordinate(2)]);
        KernelCallOperation::from_windows(grid, parameters, vec![]).unwrap()
    }

    /// Runs a kernel on the host and returns its outputs. The module must contain `products`, given as the number of
    /// native instructions per product in issue order. Each product has one commit and waits for all of its
    /// instructions.
    fn run_attention_kernel(
        definition: &KernelDefinition<GpuOperation>,
        inputs: Vec<Array>,
        products: &[usize],
    ) -> Vec<Array> {
        let target = hopper_target();
        let kernel = definition.verify().unwrap();
        let work = LoopWork::new(&kernel).unwrap();
        let mut choice = Schedule::ordinary(&work);
        for product in work.entry().only_loop().unwrap().body().products() {
            // Issue until the contraction is complete, then commit once as Pallas does.
            choice = choice
                .with_wgmma(&product, |groups| {
                    while groups.issue().is_ok() {}
                    groups.commit()?;
                    groups.wait(0)
                })
                .unwrap();
        }
        let options = Options::default()
            .with_launch(Launch::new(128).unwrap())
            .with_loop_schedule(choice)
            .with_exponential(Exponential::Approximate);
        let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(2).unwrap());

        let context = MlirContext::new();
        let module = Compiler.module(&context, &kernel, &target, &options, &schedule).unwrap();
        let mut groups = vec![[0; 2]];
        let mut copies = 0;
        for operation in operations(&module) {
            match operation.name().as_str().unwrap() {
                "nvvm.wgmma.mma_async" => groups.last_mut().unwrap()[0] += 1,
                "nvvm.wgmma.commit.group.sync.aligned" => groups.last_mut().unwrap()[1] += 1,
                "nvvm.wgmma.wait.group.sync.aligned" => {
                    let remaining =
                        operation.attribute("group").unwrap().unwrap().cast::<IntegerAttributeRef>().unwrap();
                    assert_eq!(remaining.signless_value(), 0);
                    groups.push([0; 2]);
                }
                "nvvm.cp.async.commit.group" => copies += 1,
                _ => {}
            }
        }
        let expected = products.iter().map(|&issues| [issues, 1]).chain([[0; 2]]).collect::<Vec<_>>();
        assert_eq!(groups, expected);

        // One copy group fills the first slots before the loop and the other runs ahead in each iteration.
        assert_eq!(copies, 2);

        let programs = QUERY_HEADS * TOKENS / TILE;
        Compiler.interpret(&kernel, &target, &options, &schedule, inputs, programs).unwrap()
    }

    #[test]
    fn test_compiler_compile_tile_helpers() {
        // The portable helpers stage unsigned division, clamped dimensions and masked loads. All of them must lower.
        let inputs = [[5, 3].as_slice(), &[2, 2, 2, 3]].map(|shape| ArrayType::new_static(DataType::U32, shape));
        let output = ArrayType::new_static(DataType::U32, [9, 3]);
        let call =
            KernelCallOperation::from_tiled_output(&inputs, output, 2, vec![1, 3], BoundaryPolicy::InBounds).unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(call, |(references, coordinates)| {
            let context = references[0].context();
            let indices = context.snake_tile_indices(&coordinates[0], [5, 3], 0, 2)?;
            let tile = context.tile_load(&references[0], [1, 1], &indices, Some(0u32))?;
            let image = context.image_windows(&references[1], [2, 2], [(1, 0), (0, 1)])?;
            let one = context.scalar::<u32>(1)?;
            let channels = image.load(&coordinates[0], [&one, &one], &one, 3)?;
            references[2].write(&channels.reshape([1, 3])?.add(&tile)?)
        })
        .unwrap();

        let kernel = definition.verify().unwrap();
        let target = Target::new(10, 0).unwrap();
        Compiler.compile(&kernel, &target, &Options::default(), &KernelSchedule::default()).unwrap();
    }

    #[test]
    fn test_trace_event() {
        // Each event reads the count before it updates the buffer, so the buffer must be writable and initialized.
        let trace = |access| {
            let buffer = ArrayType::new_static(DataType::U64, [5]);
            let parameter = KernelParameter::whole_array(buffer, access).unwrap();
            let call = KernelCallOperation::new(Grid::empty(), vec![parameter]).unwrap();
            KernelDefinition::trace(call, |(references, _)| trace_event(&references[0], 3))
        };
        assert!(matches!(
            trace(ReadOnly),
            Err(KernelError::Validation(KernelValidationError::DisallowedAccess {
                input_index: 0,
                operation: "mosaic_gpu.trace",
                ..
            }))
        ));

        let definition = trace(WriteOnly).unwrap();
        let region = definition.body().entry_region_ref().id();
        assert_eq!(
            definition.verify().unwrap_err(),
            KernelInitializationError::UninitializedRead {
                instruction: InstructionId::new(region, 0),
                root: ReferenceRoot::RegionInput { region, input_index: 0 },
            },
        );
    }

    #[test]
    fn test_nvfp4_matmul() {
        let definition = dense_definition();
        let explicit = KernelDefinition::trace(definition.operation().clone(), |(references, _)| {
            let inputs = references[..6].iter().map(ReferenceRead::read).collect::<Result<Vec<_>, _>>()?;
            let operation = KernelOperation::Extension(GpuOperation::Nvfp4 { tensor_scale: true });
            let result = references[0].context().bind(operation, vec![], &inputs)?.remove(0);
            references[6].write(&result)
        })
        .unwrap();

        explicit.verify().unwrap();
        assert_same_product(&definition, &explicit);
    }

    #[test]
    fn test_nvfp4_matmul_invalid_tensor_scale() {
        let operation = call([
            ArrayType::new_static(DataType::U8, [16, 32]),
            ArrayType::new_static(DataType::U8, [8, 32]),
            ArrayType::new_static(DataType::F8E4M3FN, [16, 4]),
            ArrayType::new_static(DataType::F8E4M3FN, [8, 4]),
            ArrayType::new_static(DataType::F32, [16, 8]),
            ArrayType::new_static(DataType::F32, [1]),
        ]);
        let result = KernelDefinition::trace(operation, |(references, _)| {
            let inputs = references
                .iter()
                .map(|reference| Ok(ValueProjection::<ArrayType>::into_projected(reference.read()?)?))
                .collect::<Result<Vec<_>, ProgramError>>()?;
            nvfp4_matmul(&inputs[0], &inputs[1], &inputs[2], &inputs[3], &inputs[4], &inputs[5])?;
            Ok(())
        });
        assert_eq!(
            result.unwrap_err(),
            KernelError::Program(ProgramError::Type(TypeError::invalid(
                "`mosaic_gpu.nvfp4` tensor scale must be a scalar `f32` array",
            ))),
        );
    }

    #[test]
    fn test_nvfp4_matmul_inline() {
        /// Calls both a portable inline helper and one specialized to [`GpuOperation`] in a nested trace.
        #[kernel(crate = "ryft_kernels", extension = self::GpuOperation)]
        fn nested(
            #[input(data_type = U8, rank = 2)] left: &Array,
            #[input(data_type = U8, rank = 2)] right: &Array,
            #[input(data_type = F8E4M3FN, rank = 2)] left_scales: &Array,
            #[input(data_type = F8E4M3FN, rank = 2)] right_scales: &Array,
            #[inout(data_type = F32, rank = 2)] accumulator: &mut Array,
            #[input(data_type = F32, rank = 0)] first: &Array,
            #[input(data_type = F32, rank = 0)] second: &Array,
        ) {
            let mut result = accumulator.load();
            for i in 0..2 {
                result = scaled_product(
                    left.load(),
                    right.load(),
                    left_scales.load(),
                    right_scales.load(),
                    result,
                    first.load(),
                    second.load(),
                );
            }
            accumulator.store(result);
        }

        let definition = nested::definition(
            &ArrayType::new_static(DataType::U8, [16, 32]),
            &ArrayType::new_static(DataType::U8, [8, 32]),
            &ArrayType::new_static(DataType::F8E4M3FN, [16, 4]),
            &ArrayType::new_static(DataType::F8E4M3FN, [8, 4]),
            &ArrayType::new_static(DataType::F32, [16, 8]),
            &ArrayType::scalar(DataType::F32),
            &ArrayType::scalar(DataType::F32),
        )
        .unwrap();

        definition.verify().unwrap();
        assert_eq!(
            definition.body().to_string(),
            indoc! {"
                lambda %0:ref<u8[16, 32]>, %1:ref<u8[8, 32]>, %2:ref<f8e4m3fn[16, 4]>, %3:ref<f8e4m3fn[8, 4]>, \
                    %4:ref<f32[16, 8]>, %5:ref<f32[]>, %6:ref<f32[]> .
                let %7:f32[16, 8] = reference_read %4
                    %8:i64[] = const 0
                    %9:i64[], %10:ref<u8[16, 32]>, %11:ref<u8[8, 32]>, %12:ref<f8e4m3fn[16, 4]>, \
                        %13:ref<f8e4m3fn[8, 4]>, %14:ref<f32[]>, %15:ref<f32[]>, \
                        %16:f32[16, 8] = while [iteration_bound=2] %8 %0 %1 %2 %3 %5 %6 %7 [
                        condition={
                            lambda %0:i64[], %1:ref<u8[16, 32]>, %2:ref<u8[8, 32]>, %3:ref<f8e4m3fn[16, 4]>, \
                                %4:ref<f8e4m3fn[8, 4]>, %5:ref<f32[]>, %6:ref<f32[]>, %7:f32[16, 8] .
                            let %8:i64[] = const 2
                                %9:bool[] = compare [direction=LessThan] %0 %8
                            in (%9)
                        },
                        body={
                            lambda %0:i64[], %1:ref<u8[16, 32]>, %2:ref<u8[8, 32]>, %3:ref<f8e4m3fn[16, 4]>, \
                                %4:ref<f8e4m3fn[8, 4]>, %5:ref<f32[]>, %6:ref<f32[]>, %7:f32[16, 8] .
                            let %8:u8[16, 32] = reference_read %1
                                %9:u8[8, 32] = reference_read %2
                                %10:f8e4m3fn[16, 4] = reference_read %3
                                %11:f8e4m3fn[8, 4] = reference_read %4
                                %12:f32[] = reference_read %5
                                %13:f32[] = reference_read %6
                                %14:f32[] = mul %12 %13
                                %15:f32[16, 8] = mosaic_gpu.nvfp4 [tensor_scale=true] %8 %9 %10 %11 %7 %14
                                %16:i64[] = const 1
                                %17:i64[] = add %0 %16
                            in (%17, %1, %2, %3, %4, %5, %6, %15)
                        },
                    ]
                    () = reference_write %4 %16
                in ()"
            },
        );
    }

    #[test]
    fn test_tmem_scaled_matmul() {
        /// Multiplies packed pairs with the right elements and scales transposed.
        #[kernel(crate = "ryft_kernels", extension = self::GpuOperation)]
        fn packed(
            #[input(data_type = U8, rank = 2)] left: &Array,
            #[input(data_type = U8, rank = 2)] right: &Array,
            #[input(data_type = F8E4M3FN, rank = 2)] left_scales: &Array,
            #[input(data_type = F8E4M3FN, rank = 2)] right_scales: &Array,
            #[output(data_type = F32, shape = [128, 32])] output: &mut Array,
        ) {
            output.store(tmem_scaled_matmul(left.load(), right.load(), left_scales.load(), right_scales.load()));
        }

        /// Multiplies the corresponding logical elements with portable rounding.
        #[kernel(crate = "ryft_kernels", extension = self::GpuOperation)]
        fn logical(
            #[input(data_type = F4E2M1FN, rank = 2)] left: &Array,
            #[input(data_type = F4E2M1FN, rank = 2)] right: &Array,
            #[input(data_type = F8E4M3FN, rank = 2)] left_scales: &Array,
            #[input(data_type = F8E4M3FN, rank = 2)] right_scales: &Array,
            #[output(data_type = F32, shape = [128, 32])] output: &mut Array,
        ) {
            output.store(left.load().scaled_dot(right.load(), left_scales.load(), right_scales.load()));
        }

        let left_scales = ArrayType::new_static(DataType::F8E4M3FN, [128, 8]);
        let packed = packed::definition(
            &ArrayType::new_static(DataType::U8, [128, 64]),
            &ArrayType::new_static(DataType::U8, [32, 64]),
            &left_scales,
            &ArrayType::new_static(DataType::F8E4M3FN, [32, 8]),
        )
        .unwrap();
        let logical = logical::definition(
            &ArrayType::new_static(DataType::F4E2M1FN, [128, 128]),
            &ArrayType::new_static(DataType::F4E2M1FN, [128, 32]),
            &left_scales,
            &ArrayType::new_static(DataType::F8E4M3FN, [8, 32]),
        )
        .unwrap();

        packed.verify().unwrap();
        logical.verify().unwrap();
        assert_eq!(packed.operation().output_types(), logical.operation().output_types());
        assert_ne!(packed.semantic_key().unwrap(), logical.semantic_key().unwrap());
    }

    #[test]
    fn test_tmem_matmul() {
        /// Calls an ordinary helper with an explicit constraint on the operation family.
        #[kernel(crate = "ryft_kernels", extension = self::GpuOperation)]
        fn ordinary(
            #[input(data_type = F16, rank = 2)] left: &Array,
            #[input(data_type = F16, rank = 2)] right: &Array,
            #[output(data_type = F32, shape = [128, 32])] output: &mut Array,
        ) {
            output.store(product(left.load(), right.load()));
        }

        /// Calls an inline helper with the same constraint.
        #[kernel(crate = "ryft_kernels", extension = self::GpuOperation)]
        fn wrapped(
            #[input(data_type = F16, rank = 2)] left: &Array,
            #[input(data_type = F16, rank = 2)] right: &Array,
            #[output(data_type = F32, shape = [128, 32])] output: &mut Array,
        ) {
            output.store(inline_product(left.load(), right.load()));
        }

        let left = ArrayType::new_static(DataType::F16, [128, 16]);
        let right = ArrayType::new_static(DataType::F16, [16, 32]);
        let direct = direct::definition(&left, &right).unwrap();

        direct.verify().unwrap();
        assert_eq!(
            direct.body().to_string(),
            indoc! {"
                lambda %0:ref<f16[128, 16]>, %1:ref<f16[16, 32]>, %2:ref<f32[128, 32]> .
                let %3:f16[128, 16] = reference_read %0
                    %4:f16[16, 32] = reference_read %1
                    %5:ref<f32[128, 32]> = mosaic_gpu.tmem.allocate [rows=128, columns=32, data_type=f32]
                    %6:ref<token[]> = mosaic_gpu.tmem.mma [accumulate=false, left_in_tmem=false] %3 %4 %5
                    () = mosaic_gpu.tmem.commit %6
                    () = mosaic_gpu.tmem.wait %6
                    %7:f32[128, 32] = mosaic_gpu.tmem.load %5
                    () = mosaic_gpu.tmem.release %5
                    () = reference_write %2 %7
                in ()"
            },
        );

        assert_same_product(&ordinary::definition(&left, &right).unwrap(), &direct);
        assert_same_product(&wrapped::definition(&left, &right).unwrap(), &direct);
    }

    #[test]
    fn test_tmem_matmul_i8() {
        let left = ArrayType::new_static(DataType::I8, [128, 32]);
        let right = ArrayType::new_static(DataType::I8, [32, 32]);
        let output = ArrayType::new_static(DataType::I32, [128, 32]);
        let parameters = [
            (left, KernelParameterAccess::ReadOnly),
            (right, KernelParameterAccess::ReadOnly),
            (output, KernelParameterAccess::WriteOnly),
        ];
        let parameters = parameters.map(|(array, access)| KernelParameter::whole_array(array, access).unwrap());
        let call = KernelCallOperation::new(Grid::empty(), parameters.into()).unwrap();
        let definition = KernelDefinition::trace(call, |(references, _)| {
            let left = ValueProjection::<ArrayType>::into_projected(references[0].read()?)?;
            let right = ValueProjection::<ArrayType>::into_projected(references[1].read()?)?;
            references[2].write(&tmem_matmul(&left, &right)?.into_value())
        })
        .unwrap();
        let target = Target::new(10, 0).unwrap();
        let options = Options::default().with_launch(Launch::new(128).unwrap());
        Compiler
            .compile(&definition.verify().unwrap(), &target, &options, &KernelSchedule::default())
            .unwrap();

        let left = Array::matrix(128, 32, vec![127i8; 128 * 32]).unwrap();
        let right = Array::matrix(32, 32, vec![-127i8; 32 * 32]).unwrap();
        let expected = Array::matrix(128, 32, vec![-516_128i32; 128 * 32]).unwrap();
        assert_eq!(definition.interpret(vec![left, right], 1), Ok(vec![expected]));
    }

    #[test]
    fn test_tmem_matmul_invalid_inputs() {
        let right = ArrayType::new_static(DataType::F16, [16, 32]);
        for (left, message) in [
            // Truncating this extent would silently request a valid 128-row allocation.
            (
                ArrayType::new_static(DataType::F16, [65536 + 128, 16]),
                "tensor memory accumulator extent exceeds the `u16` allocation range",
            ),
            (
                ArrayType::new_static(DataType::BF16, [128, 16]),
                "`mosaic_gpu.tmem.mma` requires matching `i8`, `f16`, `bf16` or `f32` or two `fp8` inputs of shapes \
                 `[M, K]` and `[K, N]` and a destination `[M, N]`, with `M` in `{64, 128, 256}`, positive `K` \
                 divisible by 16, or 32 for 8-bit elements and 8 for `f32`, and `N` either 512 or divisible by 8 in \
                 `[8, 256]`, where `i8` elements and `M = 64` each double the divisor",
            ),
        ] {
            let definition = KernelDefinition::trace(call([left, right.clone()]), |(references, _)| {
                let left = ValueProjection::<ArrayType>::into_projected(references[0].read()?)?;
                let right = ValueProjection::<ArrayType>::into_projected(references[1].read()?)?;
                tmem_matmul(&left, &right)?;
                Ok(())
            });
            assert_eq!(definition.unwrap_err(), KernelError::Program(ProgramError::Type(TypeError::invalid(message))));
        }
    }

    #[test]
    fn test_tmem_matmul_sum() {
        /// A singleton series has the operation sequence of a direct product.
        #[kernel(crate = "ryft_kernels", extension = self::GpuOperation)]
        fn single(
            #[input(data_type = F16, rank = 2)] left: &Array,
            #[input(data_type = F16, rank = 2)] right: &Array,
            #[output(data_type = F32, shape = [128, 32])] output: &mut Array,
        ) {
            output.store(tmem_matmul_sum([&left], [&right]));
        }

        let left = ArrayType::new_static(DataType::F16, [128, 16]);
        let right = ArrayType::new_static(DataType::F16, [16, 32]);
        let direct = direct::definition(&left, &right).unwrap();
        assert_same_product(&single::definition(&left, &right).unwrap(), &direct);

        let empty: [&KernelReference<'_, TestContext>; 0] = [];
        assert_eq!(
            tmem_matmul_sum(empty, empty).unwrap_err(),
            ProgramError::Type(TypeError::invalid("tensor memory accumulation requires at least one product")),
        );
    }

    #[test]
    fn test_with_tmem_accumulator() {
        let operation = call([
            ArrayType::new_static(DataType::F16, [128, 16]),
            ArrayType::new_static(DataType::F16, [16, 32]),
            ArrayType::new_static(DataType::BF16, [128, 32]),
            ArrayType::new_static(DataType::BF16, [32, 32]),
        ]);
        let definition = KernelDefinition::trace(operation, |(references, _)| {
            let left = ValueProjection::<ArrayType>::into_projected(references[0].read()?)?;
            let right = ValueProjection::<ArrayType>::into_projected(references[1].read()?)?;
            let result = with_tmem_accumulator(&left, &right, |accumulator| {
                // Both reads must occur after the first commit and before the corresponding wait.
                let next_left = ValueProjection::<ArrayType>::into_projected(references[2].read()?)?;
                let next_right = ValueProjection::<ArrayType>::into_projected(references[3].read()?)?;
                add_product(accumulator, &next_left, &next_right)?;
                add_product(accumulator, &left, &right)
            })?;
            assert_eq!(result.r#type().as_ref(), &ArrayType::new_static(DataType::F32, [128, 32]));
            Ok(())
        })
        .unwrap();

        definition.verify().unwrap();
        assert_eq!(
            definition.body().to_string(),
            indoc! {"
                lambda %0:ref<f16[128, 16]>, %1:ref<f16[16, 32]>, %2:ref<bf16[128, 32]>, %3:ref<bf16[32, 32]> .
                let %4:f16[128, 16] = reference_read %0
                    %5:f16[16, 32] = reference_read %1
                    %6:ref<f32[128, 32]> = mosaic_gpu.tmem.allocate [rows=128, columns=32, data_type=f32]
                    %7:ref<token[]> = mosaic_gpu.tmem.mma [accumulate=false, left_in_tmem=false] %4 %5 %6
                    () = mosaic_gpu.tmem.commit %7
                    %8:bf16[128, 32] = reference_read %2
                    %9:bf16[32, 32] = reference_read %3
                    () = mosaic_gpu.tmem.wait %7
                    %10:ref<token[]> = mosaic_gpu.tmem.mma [accumulate=true, left_in_tmem=false] %8 %9 %6
                    () = mosaic_gpu.tmem.commit %10
                    () = mosaic_gpu.tmem.wait %10
                    %11:ref<token[]> = mosaic_gpu.tmem.mma [accumulate=true, left_in_tmem=false] %4 %5 %6
                    () = mosaic_gpu.tmem.commit %11
                    () = mosaic_gpu.tmem.wait %11
                    %12:f32[128, 32] = mosaic_gpu.tmem.load %6
                    () = mosaic_gpu.tmem.release %6
                in ()"
            },
        );
    }

    #[test]
    fn test_with_tmem_accumulator_invalid_rank() {
        let vector = ArrayType::new_static(DataType::F16, [16]);
        let left = ArrayType::new_static(DataType::F16, [128, 16]);
        let right = ArrayType::new_static(DataType::F16, [16, 32]);
        let failure = ProgramError::Type(TypeError::invalid(
            "tensor memory multiplication requires two statically shaped matrices",
        ));
        for inputs in [[vector.clone(), right], [left, vector]] {
            let definition = KernelDefinition::trace(call(inputs), |(references, _)| {
                let left = ValueProjection::<ArrayType>::into_projected(references[0].read()?)?;
                let right = ValueProjection::<ArrayType>::into_projected(references[1].read()?)?;
                let result = with_tmem_accumulator(&left, &right, |_| panic!("invalid product reached the callback"));
                assert_eq!(result.unwrap_err(), failure);
                Ok(())
            });
            assert_eq!(definition.unwrap_err(), KernelError::Program(failure.clone()));
        }
    }

    #[test]
    fn test_with_tmem_accumulator_callback_error() {
        let operation =
            call([ArrayType::new_static(DataType::F16, [128, 16]), ArrayType::new_static(DataType::F16, [16, 32])]);
        let failure = ProgramError::Type(TypeError::invalid("failed to stage the next product"));
        let definition = KernelDefinition::trace(operation, |(references, _)| {
            let left = ValueProjection::<ArrayType>::into_projected(references[0].read()?)?;
            let right = ValueProjection::<ArrayType>::into_projected(references[1].read()?)?;
            let result = with_tmem_accumulator(&left, &right, |accumulator| {
                add_product(accumulator, &left, &right)?;
                Err(failure.clone())
            });
            assert_eq!(result.unwrap_err(), failure);

            // Catching the callback's error must not let the enclosing trace succeed.
            Ok(())
        });
        assert_eq!(definition.unwrap_err(), KernelError::Program(failure));
    }

    #[test]
    fn test_tmem_accumulator_accumulate() {
        let operation =
            call([ArrayType::new_static(DataType::BF16, [256, 16]), ArrayType::new_static(DataType::BF16, [16, 32])]);
        let definition = KernelDefinition::trace(operation, |(references, _)| {
            let left = ValueProjection::<ArrayType>::into_projected(references[0].read()?)?;
            let right = ValueProjection::<ArrayType>::into_projected(references[1].read()?)?;
            with_tmem_accumulator(&left, &right, |accumulator| accumulator.accumulate(&left, &right))?;
            Ok(())
        })
        .unwrap();

        definition.verify().unwrap();
        assert_eq!(
            definition.body().to_string(),
            indoc! {"
                lambda %0:ref<bf16[256, 16]>, %1:ref<bf16[16, 32]> .
                let %2:bf16[256, 16] = reference_read %0
                    %3:bf16[16, 32] = reference_read %1
                    %4:ref<f32[256, 32]> = mosaic_gpu.tmem.allocate [rows=256, columns=32, data_type=f32]
                    %5:ref<token[]> = mosaic_gpu.tmem.mma [accumulate=false, left_in_tmem=false] %2 %3 %4
                    () = mosaic_gpu.tmem.commit %5
                    () = mosaic_gpu.tmem.wait %5
                    %6:ref<token[]> = mosaic_gpu.tmem.mma [accumulate=true, left_in_tmem=false] %2 %3 %4
                    () = mosaic_gpu.tmem.commit %6
                    () = mosaic_gpu.tmem.wait %6
                    %7:f32[256, 32] = mosaic_gpu.tmem.load %4
                    () = mosaic_gpu.tmem.release %4
                in ()"
            },
        );
    }

    #[test]
    fn test_tmem_accumulator_accumulate_incompatible_shape() {
        let operation = call([
            ArrayType::new_static(DataType::F16, [128, 16]),
            ArrayType::new_static(DataType::F16, [16, 32]),
            ArrayType::new_static(DataType::F16, [16, 64]),
        ]);
        let definition = KernelDefinition::trace(operation, |(references, _)| {
            let left = ValueProjection::<ArrayType>::into_projected(references[0].read()?)?;
            let right = ValueProjection::<ArrayType>::into_projected(references[1].read()?)?;
            let wider = ValueProjection::<ArrayType>::into_projected(references[2].read()?)?;
            with_tmem_accumulator(&left, &right, |accumulator| {
                // Catching a failure cannot revive the accumulator or publish a partial sum.
                let error = accumulator.accumulate(&left, &wider).unwrap_err();
                assert_eq!(accumulator.wait(), Err(error.clone()));
                assert_eq!(accumulator.accumulate(&left, &right), Err(error));
                Ok(())
            })?;
            Ok(())
        });
        assert_eq!(
            definition.unwrap_err(),
            KernelError::Program(ProgramError::Type(TypeError::invalid(
                "`mosaic_gpu.tmem.mma` requires matching `i8`, `f16`, `bf16` or `f32` or two `fp8` inputs of shapes \
                 `[M, K]` and `[K, N]` and a destination `[M, N]`, with `M` in `{64, 128, 256}`, positive `K` \
                 divisible by 16, or 32 for 8-bit elements and 8 for `f32`, and `N` either 512 or divisible by 8 in \
                 `[8, 256]`, where `i8` elements and `M = 64` each double the divisor",
            ))),
        );
    }

    #[test]
    fn test_tmem_accumulator_accumulate_foreign_trace() {
        let left = ArrayType::new_static(DataType::F16, [128, 16]);
        let right = ArrayType::new_static(DataType::F16, [16, 32]);
        let foreign = TestContext::new();
        let other = ValueProjection::<ArrayType>::into_projected(foreign.input(right.clone().into())).unwrap();
        let definition = KernelDefinition::trace(call([left, right]), |(references, _)| {
            let left = ValueProjection::<ArrayType>::into_projected(references[0].read()?)?;
            let right = ValueProjection::<ArrayType>::into_projected(references[1].read()?)?;
            with_tmem_accumulator(&left, &right, |accumulator| accumulator.accumulate(&left, &other))?;
            Ok(())
        });
        assert_eq!(definition.unwrap_err(), KernelError::Program(ProgramError::MismatchedProgramBuilders));
    }

    #[test]
    fn test_tmem_accumulator_wait() {
        let operation =
            call([ArrayType::new_static(DataType::F16, [128, 16]), ArrayType::new_static(DataType::F16, [16, 32])]);
        let definition = KernelDefinition::trace(operation, |(references, _)| {
            let left = ValueProjection::<ArrayType>::into_projected(references[0].read()?)?;
            let right = ValueProjection::<ArrayType>::into_projected(references[1].read()?)?;
            with_tmem_accumulator(&left, &right, |accumulator| {
                accumulator.wait()?;
                accumulator.wait()?;
                let next = ValueProjection::<ArrayType>::into_projected(references[0].read()?)?;
                accumulator.accumulate(&next, &right)?;
                accumulator.wait()
            })?;
            Ok(())
        })
        .unwrap();

        // Each token is consumed once, and the first wait precedes the ordinary read.
        definition.verify().unwrap();
        assert_eq!(
            definition.body().to_string(),
            indoc! {"
                lambda %0:ref<f16[128, 16]>, %1:ref<f16[16, 32]> .
                let %2:f16[128, 16] = reference_read %0
                    %3:f16[16, 32] = reference_read %1
                    %4:ref<f32[128, 32]> = mosaic_gpu.tmem.allocate [rows=128, columns=32, data_type=f32]
                    %5:ref<token[]> = mosaic_gpu.tmem.mma [accumulate=false, left_in_tmem=false] %2 %3 %4
                    () = mosaic_gpu.tmem.commit %5
                    () = mosaic_gpu.tmem.wait %5
                    %6:f16[128, 16] = reference_read %0
                    %7:ref<token[]> = mosaic_gpu.tmem.mma [accumulate=true, left_in_tmem=false] %6 %3 %4
                    () = mosaic_gpu.tmem.commit %7
                    () = mosaic_gpu.tmem.wait %7
                    %8:f32[128, 32] = mosaic_gpu.tmem.load %4
                    () = mosaic_gpu.tmem.release %4
                in ()"
            },
        );
    }

    #[test]
    fn test_hopper_matmul() {
        // Adding -256 to the first element gives 0 if the kernel first rounds its product of 257 to `BF16`, and 1 for
        // the `F32` output. Each addend tile has one copy, while each streamed input has one before and one inside the
        // loop. Two blocks with separate programs share the copies of one input. The loop that adds the tile covers
        // four elements per iteration.
        for (data_type, addend_type, product_type, addends) in [
            (DataType::F16, None, WgmmaType::F16, 0),
            (DataType::BF16, None, WgmmaType::Bf16, 0),
            (DataType::BF16, Some(DataType::BF16), WgmmaType::Bf16, 2),
            (DataType::BF16, Some(DataType::F32), WgmmaType::Bf16, 2),
        ] {
            let mut inputs = vec![
                matrix_from_fn(ROWS, CONTRACTED, data_type, left_element),
                matrix_from_fn(CONTRACTED, COLUMNS, data_type, |index, column| right_element(0, index, column)),
            ];
            inputs.extend(addend_type.map(|data_type| matrix_from_fn(ROWS, COLUMNS, data_type, |_, _| -256.0)));
            let expected = matrix_from_fn(ROWS, COLUMNS, addend_type.unwrap_or(data_type), |row, column| {
                let sum = (0..CONTRACTED).map(|index| left_element(row, index) * right_element(0, index, column)).sum();
                match addend_type {
                    Some(DataType::BF16) => bf16::from_f32(sum).to_f32() - 256.0,
                    Some(_) => sum - 256.0,
                    None => sum,
                }
            });

            for (launch, axes, [copies, private, shared]) in hopper_launches() {
                let kernel = matmul(data_type, data_type, addend_type, launch, axes);
                assert_eq!(
                    check_hopper_kernel(&kernel, product_type, vec![(inputs.clone(), expected.clone())]),
                    [4, 1, 1, copies + addends, 0, 4 * addends, private, shared],
                );
            }
        }
    }

    #[test]
    fn test_hopper_mixed_matmul() {
        // Every contracted tile contains all signed 8-bit values. The loop that converts them covers 16 per iteration.
        let left_element = |row: usize, index: usize| ((row * CONTRACTED + index) % 256) as f32 - 128.0;
        for (data_type, product_type) in [(DataType::F16, WgmmaType::F16), (DataType::BF16, WgmmaType::Bf16)] {
            let inputs = vec![
                matrix_from_fn(ROWS, CONTRACTED, DataType::I8, left_element),
                matrix_from_fn(CONTRACTED, COLUMNS, data_type, |index, column| right_element(0, index, column)),
            ];
            let expected = matrix_from_fn(ROWS, COLUMNS, data_type, |row, column| {
                (0..CONTRACTED).map(|index| left_element(row, index) * right_element(0, index, column)).sum()
            });

            for (launch, axes, [copies, private, shared]) in hopper_launches() {
                let kernel = matmul(DataType::I8, data_type, None, launch, axes);
                assert_eq!(
                    check_hopper_kernel(&kernel, product_type, vec![(inputs.clone(), expected.clone())]),
                    [4, 1, 1, copies, 16, 0, private, shared],
                );
            }
        }
    }

    #[test]
    fn test_ragged_dot() {
        // Boundaries lie inside a row tile and on its edge. The empty group comes second, first and last.
        let lengths = [[13u32, 0, 115], [0, 64, 64], [31, 97, 0]];
        for right_transposed in [false, true] {
            let right = if right_transposed {
                let element = |row, index| right_element(row / COLUMNS, index, row % COLUMNS);
                matrix_from_fn(GROUPS * COLUMNS, CONTRACTED, DataType::BF16, element)
                    .reshape([GROUPS, COLUMNS, CONTRACTED])
            } else {
                let element = |row, column| right_element(row / CONTRACTED, row % CONTRACTED, column);
                matrix_from_fn(GROUPS * CONTRACTED, COLUMNS, DataType::BF16, element)
                    .reshape([GROUPS, CONTRACTED, COLUMNS])
            };
            let right = right.unwrap();
            let cases = lengths.map(|lengths| {
                let groups = (0..GROUPS).flat_map(|group| vec![group; lengths[group] as usize]).collect::<Vec<_>>();
                let expected = matrix_from_fn(ROWS, COLUMNS, DataType::BF16, |row, column| {
                    (0..CONTRACTED)
                        .map(|index| left_element(row, index) * right_element(groups[row], index, column))
                        .sum()
                });
                let left = matrix_from_fn(ROWS, CONTRACTED, DataType::BF16, left_element);
                (vec![left, right.clone(), Array::vector(lengths.to_vec()).unwrap()], expected)
            });

            assert_eq!(
                check_hopper_kernel(&ragged_dot(right_transposed), WgmmaType::Bf16, cases.into()),
                [4, 1, 1, 4, 0, 0, 0, 0]
            );
        }
    }

    #[test]
    fn test_transposed_ragged_dot() {
        // Each group contracts its own range of the leading axis and has its own output matrix. The loop visits only
        // the tiles that contain the group, and the tiles at either end mask the elements of its neighbors.
        let right_block = [CONTRACTED, WIDTH];
        let output_indices = [GridCoordinate(0), Constant(0), GridCoordinate(1)];
        let parameters = vec![
            block_parameter(
                DataType::BF16,
                [CONTRACTED, SIZE],
                ReadOnly,
                [CONTRACTED, SIZE],
                [Constant(0), Constant(0)],
            ),
            block_parameter(
                DataType::BF16,
                [CONTRACTED, COLUMNS],
                ReadOnly,
                right_block,
                [Constant(0), GridCoordinate(1)],
            ),
            block_parameter(DataType::U32, [GROUPS], ReadOnly, [GROUPS], [Constant(0)]),
            block_parameter(DataType::BF16, [GROUPS, SIZE, COLUMNS], WriteOnly, [1, SIZE, WIDTH], output_indices),
        ];
        let trace = ExplicitKernel::trace(
            output_tile_call([GROUPS, 2], parameters),
            Launch::new(128).unwrap(),
            |_, references, coordinates| {
                let context = references[0].context();
                let zero = context.scalar::<u32>(0)?;
                let size = context.scalar::<u32>(SIZE)?;
                let group = coordinates[0].to_scalar()?.convert_element_type(DataType::U32)?;
                let previous = context.iota::<u32>([GROUPS], 0)?.less_than(&group)?;
                let start = previous.select(&references[2].read()?, &zero)?.sum(&[0])?;
                let length = context.tile_load(&references[2], [1], &[group], None::<u32>)?.reshape([])?;
                let end = start.add(&length)?;

                // The compiler cannot see that the lengths add up to the number of rows. The minimum proves that a copy
                // for a later step stays inside both matrices. An empty group has no tiles.
                let end_tile = end.add(&context.scalar::<u32>(SIZE - 1)?)?.div(&size)?;
                let end_tile = length.greater_than(&zero)?.select(&end_tile, &zero)?;
                let end_tile = end_tile.minimum(&context.scalar::<u32>(STEPS)?)?;
                let mut state = vec![start.div(&size)?, end_tile, start, end, context.zeros::<f32>([SIZE, WIDTH])?];
                state.extend_from_slice(&references[..2]);
                let state = context.while_loop(
                    STEPS,
                    Some(2),
                    state,
                    |_, state| state[0].less_than(&state[1]),
                    |context, state| {
                        let [tile, end_tile, start, end, sum, left, right]: [_; 7] = state.try_into().unwrap();
                        let indices = [tile.clone(), context.scalar::<u32>(0)?];
                        let left_tile = context.tile_load(&left, [SIZE, SIZE], &indices, None::<bf16>)?;
                        let right_tile = context.tile_load(&right, [SIZE, WIDTH], &indices, None::<bf16>)?;

                        let offset = tile.mul(&context.scalar::<u32>(SIZE)?)?;
                        let positions = context.iota::<u32>([SIZE, 1], 0)?.add(&offset)?;
                        let owned = positions.greater_than_or_equal(&start)?.and(&positions.less_than(&end)?)?;
                        let left_tile = owned.select(&left_tile, &context.scalar::<bf16>(0)?)?.transpose([1, 0])?;

                        let sum = multiply(Some(&sum), &left_tile, &right_tile)?;
                        Ok(vec![tile.add(&context.scalar::<u32>(1)?)?, end_tile, start, end, sum, left, right])
                    },
                )?;

                references[3].write(&state[4].convert_element_type(DataType::BF16)?.reshape([1, SIZE, WIDTH])?)
            },
        );

        // The groups cover one to three tiles. The middle group of the last case starts and ends in the same tile.
        let cases = [[13u32, 0, 179], [64, 128, 0], [70, 51, 71]].map(|lengths| {
            let expected = matrix_from_fn(GROUPS * SIZE, COLUMNS, DataType::BF16, |row, column| {
                let group = row / SIZE;
                let start = lengths[..group].iter().sum::<u32>() as usize;
                (start..start + lengths[group] as usize)
                    .map(|index| left_element(row % SIZE, index) * right_element(0, index, column))
                    .sum()
            });
            let inputs = vec![
                matrix_from_fn(CONTRACTED, SIZE, DataType::BF16, |index, row| left_element(row, index)),
                matrix_from_fn(CONTRACTED, COLUMNS, DataType::BF16, |index, column| right_element(0, index, column)),
                Array::vector(lengths.to_vec()).unwrap(),
            ];
            (inputs, expected.reshape([GROUPS, SIZE, COLUMNS]).unwrap())
        });

        // The loop starts at the first tile of the group. As in the other ports, each matrix has one copy before and
        // one inside the loop.
        assert_eq!(check_hopper_kernel(&trace.unwrap(), WgmmaType::Bf16, cases.into()), [4, 1, 1, 4, 0, 0, 0, 0]);
    }

    #[test]
    fn test_attention_forward() {
        let call = attention_call(|[key_head, query_head, tile]| {
            let rows = block_window([TILE, HEAD_SIZE], [tile.clone(), query_head.clone()]);
            let stream = block_window([TOKENS, HEAD_SIZE], [Constant(0), key_head]);
            vec![
                (matrix_type(QUERY_HEADS), ReadOnly, rows.clone()),
                (matrix_type(KEY_HEADS), ReadOnly, stream.clone()),
                (matrix_type(KEY_HEADS), ReadOnly, stream),
                (matrix_type(QUERY_HEADS), WriteOnly, rows),
                (residual_type(), WriteOnly, block_window([1, TILE], [query_head, tile])),
            ]
        });

        for causal in [false, true] {
            let definition = KernelDefinition::trace(call.clone(), |(references, coordinates)| {
                let context = references[0].context();
                let zero = context.scalar::<f32>(0)?;
                let minimum = context.lift(ArrayIrValue::Array(Array::scalar(f32::NEG_INFINITY)?))?;

                // A causal program stops after the tile on its diagonal.
                let tile = coordinates[2].to_scalar()?.convert_element_type(DataType::I64)?;
                let end = if causal {
                    tile.add(&context.scalar::<i64>(1)?)?
                } else {
                    context.scalar::<i64>(TOKENS / TILE)?
                };
                let inputs = vec![
                    context.scalar::<i64>(0)?,
                    end,
                    tile,
                    references[0].read()?,
                    references[1].clone(),
                    references[2].clone(),
                    minimum.broadcast_to([TILE])?,
                    zero.broadcast_to([TILE])?,
                    zero.broadcast_to([TILE, HEAD_SIZE])?,
                ];

                let outputs = context.while_loop(
                    TOKENS / TILE,
                    None,
                    inputs,
                    |_, state| state[0].less_than(&state[1]),
                    |context, state| {
                        let [index, end, tile, query, keys, values, maxima, sums, output]: [_; 9] =
                            state.try_into().unwrap();
                        let zero = context.scalar::<i64>(0)?;
                        let indices = [index.clone(), zero];
                        let key = context.tile_load(&keys, [TILE, HEAD_SIZE], &indices, None::<f16>)?;
                        let value = context.tile_load(&values, [TILE, HEAD_SIZE], &indices, None::<f16>)?;
                        let mut scores = multiply(None, &query, &key.transpose([1, 0])?)?;
                        if causal {
                            let size = context.scalar::<i64>(TILE)?;
                            let row = context.iota::<i64>([TILE, 1], 0)?.add(&tile.mul(&size)?)?;
                            let column = context.iota::<i64>([1, TILE], 1)?.add(&index.mul(&size)?)?;
                            let minimum = context.lift(ArrayIrValue::Array(Array::scalar(f32::NEG_INFINITY)?))?;
                            scores = row.greater_than_or_equal(&column)?.select(&scores, &minimum)?;
                        }

                        let next = maxima.maximum(&scores.max(&[1])?)?;
                        let correction = maxima.sub(&next)?.exp()?;
                        let weights = scores.sub(&next.reshape([TILE, 1])?)?.exp()?;
                        let sums = sums.mul(&correction)?.add(&weights.sum(&[1])?)?;
                        let output = output.mul(&correction.reshape([TILE, 1])?)?;
                        let output = multiply(Some(&output), &weights.convert_element_type(DataType::F16)?, &value)?;

                        let index = index.add(&context.scalar::<i64>(1)?)?;

                        Ok(vec![index, end, tile, query, keys, values, next, sums, output])
                    },
                )?;

                let [.., maxima, sums, output] = outputs.as_slice() else { unreachable!() };
                references[3].write(&output.div(&sums.reshape([TILE, 1])?)?.convert_element_type(DataType::F16)?)?;
                let scale = context.lift(ArrayIrValue::Array(Array::scalar(LOG2_E)?))?;
                references[4].write(&maxima.add(&sums.log()?)?.mul(&scale)?.reshape([1, TILE])?)
            })
            .unwrap();

            // Two products contract 64 elements each, 16 per instruction.
            let expected = Attention::new(causal);
            let inputs = [&expected.queries, &expected.keys, &expected.values].map(|input| attention_matrix(input));
            let outputs = run_attention_kernel(&definition, inputs.to_vec(), &[4, 4]);
            let [output, normalizers] = outputs.as_slice() else { panic!() };
            assert_close(output, &expected.output, F16_ERROR);

            // The logarithms stay in `F32`. Two sums of 128 rounded terms change them by less than 2⁻¹⁵.
            let expected = expected.normalizers.iter().map(|&normalizer| [normalizer, 1.0]).collect::<Vec<_>>();
            assert_close(normalizers, &expected, 1.0 / 32768.0);
        }
    }

    #[test]
    fn test_attention_backward_queries() {
        let call = attention_call(|[key_head, query_head, tile]| {
            let rows = block_window([TILE, HEAD_SIZE], [tile.clone(), query_head.clone()]);
            let stream = block_window([TOKENS, HEAD_SIZE], [Constant(0), key_head]);
            let residual = block_window([1, TILE], [query_head, tile]);
            vec![
                (matrix_type(QUERY_HEADS), ReadOnly, rows.clone()),
                (matrix_type(QUERY_HEADS), ReadOnly, rows.clone()),
                (matrix_type(KEY_HEADS), ReadOnly, stream.clone()),
                (matrix_type(KEY_HEADS), ReadOnly, stream),
                (residual_type(), ReadOnly, residual.clone()),
                (residual_type(), ReadOnly, residual),
                (matrix_type(QUERY_HEADS), WriteOnly, rows),
            ]
        });

        let definition = KernelDefinition::trace(call, |(references, _)| {
            let context = references[0].context();
            let scale = context.lift(ArrayIrValue::Array(Array::scalar(LN_2)?))?;
            let inputs = vec![
                references[0].read()?,
                references[1].read()?,
                references[2].clone(),
                references[3].clone(),
                references[4].read()?.reshape([TILE, 1])?.mul(&scale)?,
                references[5].read()?.reshape([TILE, 1])?,
                context.scalar::<f32>(0)?.broadcast_to([TILE, HEAD_SIZE])?,
            ];

            let outputs = context.for_loop(0..TOKENS / STEP, None, inputs, |index, state| {
                let [query, output_gradient, keys, values, normalizers, deltas, gradient]: [_; 7] =
                    state.try_into().unwrap();
                let context = index.context();
                let indices = [index.clone(), context.scalar::<i64>(0)?];
                let key = context.tile_load(&keys, [STEP, HEAD_SIZE], &indices, None::<f16>)?;
                let value = context.tile_load(&values, [STEP, HEAD_SIZE], &indices, None::<f16>)?;

                let scores = multiply(None, &query, &key.transpose([1, 0])?)?;
                let weights = scores.sub(&normalizers)?.exp()?;
                let weight_gradient = multiply(None, &output_gradient, &value.transpose([1, 0])?)?;
                let score_gradient =
                    weights.mul(&weight_gradient.sub(&deltas)?)?.convert_element_type(DataType::F16)?;
                let gradient = multiply(Some(&gradient), &score_gradient, &key)?;

                Ok(vec![query, output_gradient, keys, values, normalizers, deltas, gradient])
            })?;

            references[6].write(&outputs[6].convert_element_type(DataType::F16)?)
        })
        .unwrap();

        // The scores and `dP` contract 64 elements. The update contracts the 32 streamed rows.
        let expected = Attention::new(false);
        let matrices = [&expected.queries, &expected.output_gradient, &expected.keys, &expected.values];
        let inputs = matrices.into_iter().map(|input| attention_matrix(input)).chain(expected.residuals()).collect();
        let outputs = run_attention_kernel(&definition, inputs, &[4, 4, 2]);
        let [gradient] = outputs.as_slice() else { panic!() };
        assert_close(gradient, &expected.query_gradient, F16_ERROR);
    }

    #[test]
    fn test_attention_backward_keys_and_values() {
        let call = attention_call(|[key_head, query_head, tile]| {
            let rows = block_window([TILE, HEAD_SIZE], [tile.clone(), key_head]);
            let stream = block_window([TOKENS, HEAD_SIZE], [Constant(0), query_head.clone()]);
            let residual = block_window([1, TOKENS], [query_head.clone(), Constant(0)]);
            let gradient = block_window([TILE, HEAD_SIZE], [tile, query_head]);
            vec![
                (matrix_type(KEY_HEADS), ReadOnly, rows.clone()),
                (matrix_type(KEY_HEADS), ReadOnly, rows),
                (matrix_type(QUERY_HEADS), ReadOnly, stream.clone()),
                (matrix_type(QUERY_HEADS), ReadOnly, stream),
                (residual_type(), ReadOnly, residual.clone()),
                (residual_type(), ReadOnly, residual),
                (matrix_type(QUERY_HEADS), WriteOnly, gradient.clone()),
                (matrix_type(QUERY_HEADS), WriteOnly, gradient),
            ]
        });

        let definition = KernelDefinition::trace(call, |(references, _)| {
            let context = references[0].context();
            let zeros = context.scalar::<f32>(0)?.broadcast_to([TILE, HEAD_SIZE])?;
            let mut inputs = vec![references[0].read()?, references[1].read()?];
            inputs.extend(references[2..6].iter().cloned());
            inputs.extend([zeros.clone(), zeros]);

            let outputs = context.for_loop(0..TOKENS / STEP, None, inputs, |index, state| {
                let [key, value, queries, output_gradients, normalizers, deltas, key_gradient, value_gradient]: [_; 8] =
                    state.try_into().unwrap();
                let context = index.context();
                let zero = context.scalar::<i64>(0)?;
                let rows = [index.clone(), zero.clone()];
                let columns = [zero, index.clone()];
                let query = context.tile_load(&queries, [STEP, HEAD_SIZE], &rows, None::<f16>)?;
                let output_gradient = context.tile_load(&output_gradients, [STEP, HEAD_SIZE], &rows, None::<f16>)?;
                let normalizer = context.tile_load(&normalizers, [1, STEP], &columns, None::<f32>)?;
                let delta = context.tile_load(&deltas, [1, STEP], &columns, None::<f32>)?;

                let scale = context.lift(ArrayIrValue::Array(Array::scalar(LN_2)?))?;
                let scores = multiply(None, &key, &query.transpose([1, 0])?)?;
                let weights = scores.sub(&normalizer.mul(&scale)?)?.exp()?;
                let rounded = weights.convert_element_type(DataType::F16)?;
                let value_gradient = multiply(Some(&value_gradient), &rounded, &output_gradient)?;
                let weight_gradient = multiply(None, &value, &output_gradient.transpose([1, 0])?)?;
                let score_gradient = weights.mul(&weight_gradient.sub(&delta)?)?.convert_element_type(DataType::F16)?;
                let key_gradient = multiply(Some(&key_gradient), &score_gradient, &query)?;

                Ok(vec![key, value, queries, output_gradients, normalizers, deltas, key_gradient, value_gradient])
            })?;

            references[6].write(&outputs[6].convert_element_type(DataType::F16)?)?;
            references[7].write(&outputs[7].convert_element_type(DataType::F16)?)
        })
        .unwrap();

        // The scores and `dPᵀ` contract 64 elements. The updates of `dV` and `dK` contract the 32 streamed rows.
        let expected = Attention::new(false);
        let matrices = [&expected.keys, &expected.values, &expected.queries, &expected.output_gradient];
        let inputs = matrices.into_iter().map(|input| attention_matrix(input)).chain(expected.residuals()).collect();
        let outputs = run_attention_kernel(&definition, inputs, &[4, 2, 4, 2]);
        let [key_gradient, value_gradient] = outputs.as_slice() else { panic!() };
        assert_close(key_gradient, &expected.key_gradient, F16_ERROR);
        assert_close(value_gradient, &expected.value_gradient, F16_ERROR);
    }
}
