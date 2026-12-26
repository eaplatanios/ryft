//! Explicit kernels, matrix views and array helpers that stage Mosaic operations.
//!
//! [`ExplicitKernel`] assigns instructions to warps while it traces a kernel. [`MatrixRef`] selects and transforms the
//! matrices of explicit products.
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

/// Multiplies matrices of shapes `[M, K]` and `[K, N]` into a fresh array of shape `[M, N]` with `F32` elements, or
/// `I32` elements for `I8` inputs. The [`TmemOperation::Mma`] contract requires 128 or 256 rows, a positive multiple of
/// 32 bytes per row for `K`, and a power of two from 32 through 256 for `N`. Both inputs must have the same `F16`,
/// `BF16` or `I8` type, or each can independently use `F8E4M3FN` or `F8E5M2`.
///
/// The accumulator and its completion token are private to this call. The helper commits and waits for the
/// multiplication, loads the result, then releases the accumulator before returning. A staging error must abort the
/// enclosing trace. Use [`with_tmem_accumulator`] to sum several products in the same allocation.
///
/// Use this helper in the kernel entry region or in a bounded loop body. Each iteration gets its own accumulator.
/// Native lowering requires compute capability 10.0, 10.1 or 11.0 and one block of 128 threads per 128 rows in each
/// cluster. A single block can also use 192 threads to dedicate separate warps to matrix instructions and copies.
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
        let operation = KernelOperation::Extension(GpuOperation::Tmem(TmemOperation::Wait));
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
        let operation = GpuOperation::Tmem(TmemOperation::Allocate { rows, columns, data_type });
        let root = context.bind(KernelOperation::Extension(operation), vec![], &[])?.remove(0);
        Ok(Self { root })
    }

    /// Reserves the allocation and commits the product. Its token remains private until the next wait.
    fn issue(&self, left: &Tracer<C>, right: &Tracer<C>, accumulate: bool) -> Result<Tracer<C>, ProgramError> {
        let inputs = [left.clone(), right.clone(), self.root.clone()];
        let operation = GpuOperation::Tmem(TmemOperation::Mma { accumulate });
        let token = self.root.context().bind(KernelOperation::Extension(operation), vec![], &inputs)?.remove(0);

        let commit = KernelOperation::Extension(GpuOperation::Tmem(TmemOperation::Commit));
        self.root.context().bind(commit, vec![], std::slice::from_ref(&token))?;
        Ok(token)
    }

    /// Loads an immutable result independent of the allocation's subsequent release.
    fn load(&self) -> Result<ProjectedValue<ArrayType, Tracer<C>>, ProgramError> {
        let operation = KernelOperation::Extension(GpuOperation::Tmem(TmemOperation::Load));
        let value = self.root.context().bind(operation, vec![], std::slice::from_ref(&self.root))?.remove(0);
        Ok(ValueProjection::<ArrayType>::into_projected(value)?)
    }

    /// Consumes the handle explicitly so a failed release propagates to the trace.
    fn release(self) -> Result<(), ProgramError> {
        let operation = KernelOperation::Extension(GpuOperation::Tmem(TmemOperation::Release));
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
    use indoc::indoc;
    use pretty_assertions::assert_eq;

    use ryft_core::{
        Add, Array, ArrayIrValue, Context, DataType, ReferenceRead, ReferenceWrite, Reshape, TracingContext,
    };
    use ryft_kernels::authoring::references::KernelReference;
    use ryft_kernels::{
        BoundaryPolicy, Grid, KernelCallOperation, KernelCompiler, KernelContextExtension, KernelDefinition,
        KernelError, KernelParameter, KernelParameterAccess, KernelSchedule,
    };
    use ryft_macros::kernel;

    use crate::kernels::gpu::tests::dense_definition;
    use crate::kernels::gpu::{Compiler, Options, Target};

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
                    %6:ref<token[]> = mosaic_gpu.tmem.mma [accumulate=false] %3 %4 %5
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
        let target = Target::new(10, 0).unwrap().with_threads_per_block(128).unwrap();
        let options = Options::default();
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
                concat!(
                    "tensor memory multiplication requires matching `i8`, `f16` or `bf16` or two `fp8` arrays of ",
                    "shape `[M, K]` and `[K, N]` and a reference `[M, N]`, with `M` in `{128, 256}`, positive `K` ",
                    "divisible by 16, or 32 for 8-bit elements, and `N` a power of two in `[32, 256]`",
                ),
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
                    %7:ref<token[]> = mosaic_gpu.tmem.mma [accumulate=false] %4 %5 %6
                    () = mosaic_gpu.tmem.commit %7
                    %8:bf16[128, 32] = reference_read %2
                    %9:bf16[32, 32] = reference_read %3
                    () = mosaic_gpu.tmem.wait %7
                    %10:ref<token[]> = mosaic_gpu.tmem.mma [accumulate=true] %8 %9 %6
                    () = mosaic_gpu.tmem.commit %10
                    () = mosaic_gpu.tmem.wait %10
                    %11:ref<token[]> = mosaic_gpu.tmem.mma [accumulate=true] %4 %5 %6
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
                    %5:ref<token[]> = mosaic_gpu.tmem.mma [accumulate=false] %2 %3 %4
                    () = mosaic_gpu.tmem.commit %5
                    () = mosaic_gpu.tmem.wait %5
                    %6:ref<token[]> = mosaic_gpu.tmem.mma [accumulate=true] %2 %3 %4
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
            KernelError::Program(ProgramError::Type(TypeError::invalid(concat!(
                "tensor memory multiplication requires matching `i8`, `f16` or `bf16` or two `fp8` arrays of shape ",
                "`[M, K]` and `[K, N]` and a reference `[M, N]`, with `M` in `{128, 256}`, positive `K` divisible by ",
                "16, or 32 for 8-bit elements, and `N` a power of two in `[32, 256]`",
            )))),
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
                    %5:ref<token[]> = mosaic_gpu.tmem.mma [accumulate=false] %2 %3 %4
                    () = mosaic_gpu.tmem.commit %5
                    () = mosaic_gpu.tmem.wait %5
                    %6:f16[128, 16] = reference_read %0
                    %7:ref<token[]> = mosaic_gpu.tmem.mma [accumulate=true] %6 %3 %4
                    () = mosaic_gpu.tmem.commit %7
                    () = mosaic_gpu.tmem.wait %7
                    %8:f32[128, 32] = mosaic_gpu.tmem.load %4
                    () = mosaic_gpu.tmem.release %4
                in ()"
            },
        );
    }
}
