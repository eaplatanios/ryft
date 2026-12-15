//! Array helpers that stage Mosaic operations in the caller's kernel region.
//!
//! The operation family stays fixed as [`GpuOperation`], while [`StagingContext`] can be the kernel's outer trace
//! or a nested trace. Target admission is separate from staging. In particular, the native tensor memory protocol
//! currently requires the entry region.

use ryft_core::{
    ArrayIrType, ArrayType, ProgramError, ProjectedValue, StagingContext, Tracer, TypeError, Typed, ValueProjection,
};
use ryft_kernels::{KernelOperation, KernelRead};

use crate::kernels::gpu::operations::GpuOperation;
use crate::kernels::gpu::tmem::TmemOperation;

/// Stages the dense [`GpuOperation::Nvfp4`] product with a tensor scale and an F32 accumulator. The packed E2M1
/// inputs are U8 arrays of shapes `[M, K / 2]` and `[N, K / 2]`. Their F8E4M3FN scales have shapes `[M, K / 16]` and
/// `[N, K / 16]`. Store the right operand and its scales transposed. The product is multiplied by the scalar F32
/// `tensor_scale` before adding `accumulator` of shape `[M, N]`. The native instruction requires complete
/// 16-by-8-by-64 tiles, compute capability 12.0 or 12.1 and one warp per block.
///
/// # Errors
///
/// Returns a [`ProgramError`] if the inputs belong to different traces, their shapes or element types violate
/// the operation's contract, or staging the product fails.
pub fn nvfp4_matmul<C>(
    left: &ProjectedValue<ArrayType, Tracer<C>>,
    right: &ProjectedValue<ArrayType, Tracer<C>>,
    left_scales: &ProjectedValue<ArrayType, Tracer<C>>,
    right_scales: &ProjectedValue<ArrayType, Tracer<C>>,
    accumulator: &ProjectedValue<ArrayType, Tracer<C>>,
    tensor_scale: &ProjectedValue<ArrayType, Tracer<C>>,
) -> Result<ProjectedValue<ArrayType, Tracer<C>>, ProgramError>
where
    C: StagingContext<Type = ArrayIrType, Operation = KernelOperation<GpuOperation>>,
{
    let inputs = [left, right, left_scales, right_scales, accumulator, tensor_scale].map(|input| input.value().clone());
    let operation = KernelOperation::Extension(GpuOperation::Nvfp4 { tensor_scale: true });
    let result = left.value().context().bind(operation, vec![], &inputs)?.remove(0);
    Ok(ValueProjection::<ArrayType>::into_projected(result)?)
}

/// Multiplies F16 or BF16 matrices of shapes `[M, K]` and `[K, N]` into a fresh F32 array of shape `[M, N]`.
/// The [`TmemOperation::Mma`] contract requires 128 or 256 rows, a positive multiple of 16 for `K`, and a power
/// of two from 32 through 256 for `N`. Both inputs must have the same element type.
///
/// The accumulator and its completion token are private to this call. The helper commits and waits for the
/// multiplication, loads the result, then releases the accumulator before returning. A staging error must abort
/// the enclosing trace. Use [`with_tmem_accumulator`] to sum several products in the same allocation.
///
/// The native lowering requires the kernel entry region, compute capability 10.0, 10.1 or 11.0, 128 threads per
/// block and one block per 128 rows in each cluster.
///
/// # Errors
///
/// Returns a [`ProgramError`] for incompatible input types or traces, or if any step of the allocation, product,
/// completion, load or release fails.
pub fn tmem_matmul<C>(
    left: &ProjectedValue<ArrayType, Tracer<C>>,
    right: &ProjectedValue<ArrayType, Tracer<C>>,
) -> Result<ProjectedValue<ArrayType, Tracer<C>>, ProgramError>
where
    C: StagingContext<Type = ArrayIrType, Operation = KernelOperation<GpuOperation>>,
{
    with_tmem_accumulator(left, right, |_| Ok(()))
}

/// Accumulates a nonempty sequence of matrix products in one tensor memory allocation, in argument order.
/// For example, `tmem_matmul_sum([&a, &c], [&b, &d])` in a kernel computes `a × b + c × d`. Each corresponding
/// pair must satisfy the [`tmem_matmul`] contract and produce the same output shape.
///
/// The array length is fixed at staging time. Each pair loads after the previous product commits and before
/// its completion wait. This lets the compiler overlap eligible reads with matrix execution. Use
/// [`with_tmem_accumulator`] to stage custom work between products or supply previously loaded values.
///
/// # Errors
///
/// Returns a [`ProgramError`] for an empty sequence, an invalid load or product, or a failure to stage the
/// tensor memory operations. Propagate failures to abort the enclosing trace.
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
/// Each pair of matrices must satisfy the [`tmem_matmul`] contract and yield the same F32 shape. The contraction
/// length and choice of F16 or BF16 can change between products.
///
/// The first multiplication initializes one private allocation. Each multiplication commits immediately and waits
/// just before the next multiplication or the final load. This lets `function` stage independent work (e.g., prepare
/// the next pair of matrices) before waiting. The hardware determines how much of that work overlaps. On success,
/// the helper loads the sum once, releases the allocation and returns the resulting immutable array.
///
/// Use this function inside an ordinary Rust helper for a kernel with [`GpuOperation`] extensions. For example,
/// the following helper computes the sum of two matrix products.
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
/// Returns a [`ProgramError`] if a product has incompatible types or traces, if `function` fails, or if staging
/// any tensor memory operation fails. Errors invalidate the enclosing trace even if caught by the caller.
/// Staging does not roll back operations already emitted into the failed trace.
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
    let allocation = Allocation::allocate(context, rows, columns)?;
    let token = allocation.issue(left.value(), right.value(), false)?;
    let mut accumulator = TmemAccumulator { allocation: &allocation, pending: Ok(token) };
    // The callback can return a user error independently of the builder. Record it so that catching the
    // error outside this scope cannot leave a trace with an outstanding product and an unreleased allocation.
    function(&mut accumulator).map_err(|error| context.error(error))?;
    accumulator.wait()?;
    let result = allocation.load()?;
    allocation.release()?;
    Ok(result)
}

/// Exclusive access to a sum of products inside [`with_tmem_accumulator`]. Pass this handle by mutable borrow
/// to other Rust helpers in the same trace. The scope owns the allocation and controls the final load and release.
/// Rust prevents retaining the handle beyond the callback.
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
/// A nested region must own its own scope. Values from a staged loop cannot update an outer accumulator.
///
/// ```compile_fail,E0308
/// # use ryft_core::{ArrayType, ProgramError, ProjectedValue, ValueProjection};
/// # use ryft_kernels::{KernelContextExtension, KernelTracer};
/// # use ryft_mosaic::kernels::gpu::{GpuOperation, with_tmem_accumulator};
/// # type Matrix = ProjectedValue<ArrayType, KernelTracer<GpuOperation>>;
/// # fn invalid(left: &Matrix, right: &Matrix) -> Result<Matrix, ProgramError> {
/// with_tmem_accumulator(left, right, |accumulator| {
///     let inputs = vec![left.value().clone(), right.value().clone()];
///     left.value().context().for_loop(0..2, inputs, |_, state| {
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

    /// The current product's committed token, or the first error that prevented staging the next product.
    pending: Result<Tracer<C>, ProgramError>,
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
    /// Returns a [`ProgramError`] for incompatible inputs or a staging failure. Any subsequent accumulation
    /// and the enclosing scope return the same error.
    pub fn accumulate(
        &mut self,
        left: &ProjectedValue<ArrayType, Tracer<C>>,
        right: &ProjectedValue<ArrayType, Tracer<C>>,
    ) -> Result<(), ProgramError> {
        // Remember a failed transition even if the callback catches its error. Retrying could consume the
        // previous completion token twice or silently return a partial sum.
        self.pending = self.wait().and_then(|()| self.allocation.issue(left.value(), right.value(), true));
        self.pending.as_ref().map(|_| ()).map_err(Clone::clone)
    }

    /// Waits once before replacing the token or ending the scope.
    fn wait(&self) -> Result<(), ProgramError> {
        let token = self.pending.as_ref().map_err(Clone::clone)?;
        let operation = KernelOperation::Extension(GpuOperation::Tmem(TmemOperation::Wait));
        token.context().bind(operation, vec![], std::slice::from_ref(token))?;
        Ok(())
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
    fn allocate(context: &C, rows: u16, columns: u16) -> Result<Self, ProgramError> {
        let operation = GpuOperation::Tmem(TmemOperation::Allocate { rows, columns });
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
        Array, ArrayIrOperation, ArrayIrValue, ArrayOperation, Context, DataType, InstructionId, ReferenceRead,
        ReferenceRoot, RegionId, TracingContext,
    };
    use ryft_kernels::{
        Grid, KernelCallOperation, KernelDefinition, KernelError, KernelInitializationError, KernelParameter,
        KernelParameterAccess, WaitOperation,
    };
    use ryft_macros::kernel;

    use super::*;

    /// Array argument of a helper that also works inside nested regions.
    type Matrix<C> = ProjectedValue<ArrayType, Tracer<C>>;

    /// Ordinary Rust wrapper that selects the same operation family as its caller.
    fn product<C>(left: &Matrix<C>, right: &Matrix<C>) -> Result<Matrix<C>, ProgramError>
    where
        C: StagingContext<Type = ArrayIrType, Operation = KernelOperation<GpuOperation>>,
    {
        tmem_matmul(left, right)
    }

    /// Tests relative paths and imported operation and helper names in a family-specific inline helper.
    mod helpers {
        use ryft_macros::kernel;

        use super::{GpuOperation as Family, nvfp4_matmul, tmem_matmul as multiply};

        /// Portable arithmetic reached through a helper that selects the Mosaic family.
        #[kernel(inline, crate = "ryft_kernels")]
        fn scale(left: &Array, right: &Array) -> Array {
            left * right
        }

        /// Combines two tensor scales before staging a native product.
        #[kernel(inline, crate = "ryft_kernels", extension = self::Family)]
        pub(super) fn scaled(
            left: &Array,
            right: &Array,
            left_scales: &Array,
            right_scales: &Array,
            accumulator: &Array,
            first: &Array,
            second: &Array,
        ) -> Array {
            nvfp4_matmul(left, right, left_scales, right_scales, accumulator, scale(first, second))
        }

        /// The projection context is inferred independently at each call site.
        #[kernel(inline, crate = "ryft_kernels", extension = self::Family)]
        #[inline]
        pub(super) fn product(left: &Array, right: &Array) -> Array {
            multiply(left, right)
        }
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
        KernelCallOperation::new(Grid::new(vec![]).unwrap(), parameters).unwrap()
    }

    /// Bypasses the private ownership protocol after issue to test the verifier's handling of malformed traces.
    fn product_with_steps(steps: &[TmemOperation]) -> Result<KernelDefinition<GpuOperation>, KernelError> {
        let operation =
            call([ArrayType::new_static(DataType::F16, [128, 16]), ArrayType::new_static(DataType::F16, [16, 32])]);
        KernelDefinition::trace(operation, |(references, _)| {
            let context = references[0].context();
            let left = references[0].read()?;
            let right = references[1].read()?;
            let allocation = Allocation::allocate(context, 128, 32)?;
            let operation = KernelOperation::Extension(GpuOperation::Tmem(TmemOperation::Mma { accumulate: false }));
            let token = context.bind(operation, vec![], &[left, right, allocation.root.clone()])?.remove(0);
            for &step in steps {
                let input = match step {
                    TmemOperation::Commit | TmemOperation::Wait => &token,
                    TmemOperation::Release | TmemOperation::Load => &allocation.root,
                    _ => panic!("expected an operation on the token or its destination"),
                };
                context.bind(
                    KernelOperation::Extension(GpuOperation::Tmem(step)),
                    vec![],
                    std::slice::from_ref(input),
                )?;
            }
            Ok(())
        })
    }

    #[test]
    fn test_nvfp4_matmul() {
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
                "`mosaic_gpu.nvfp4` tensor scale must be a scalar F32 array",
            ))),
        );
    }

    #[test]
    fn test_nvfp4_matmul_inline() {
        /// Calls both a portable and a family-specific inline helper in a nested trace.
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
                result = self::helpers::scaled(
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
        let entry = definition.body().entry_region_ref();
        let mut products = entry
            .instructions_in_closure()
            .filter(|(_, instruction)| matches!(instruction.operation(), KernelOperation::Extension(_)));
        let (id, product) = products.next().unwrap();
        assert!(products.next().is_none());
        assert_ne!(id.region(), entry.id());
        assert_eq!(product.operation(), &KernelOperation::Extension(GpuOperation::Nvfp4 { tensor_scale: true }));
        let body = entry.with_id(id.region()).unwrap();
        let scale = &body.instructions()[id.index() - 1];
        assert!(matches!(
            scale.operation(),
            KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Mul(_)))
        ));
        assert_eq!(product.inputs()[5], scale.outputs()[0]);
    }

    #[test]
    fn test_tmem_matmul() {
        let product = |left: ArrayType, right: ArrayType| {
            KernelDefinition::trace(call([left, right]), |(references, _)| {
                let left = ValueProjection::<ArrayType>::into_projected(references[0].read()?)?;
                let right = ValueProjection::<ArrayType>::into_projected(references[1].read()?)?;
                tmem_matmul(&left, &right)?;
                Ok(())
            })
        };
        let right = ArrayType::new_static(DataType::F16, [16, 32]);
        assert_eq!(
            product(ArrayType::new_static(DataType::F16, [128]), right.clone()).unwrap_err(),
            KernelError::Program(ProgramError::Type(TypeError::invalid(
                "tensor memory multiplication requires two statically shaped matrices",
            ))),
        );
        // Truncating this extent would silently request a valid 128-row allocation.
        assert_eq!(
            product(ArrayType::new_static(DataType::F16, [65536 + 128, 16]), right.clone()).unwrap_err(),
            KernelError::Program(ProgramError::Type(TypeError::invalid(
                "tensor memory accumulator extent exceeds the `u16` allocation range",
            ))),
        );
        assert_eq!(
            product(ArrayType::new_static(DataType::BF16, [128, 16]), right).unwrap_err(),
            KernelError::Program(ProgramError::Type(TypeError::invalid(concat!(
                "tensor-memory multiplication requires F16 or BF16 [M, K] and [K, N] arrays ",
                "and an F32 [M, N] reference, with M in {128, 256}, positive K divisible by 16 ",
                "and power-of-two N in [32, 256]",
            )))),
        );
    }

    #[test]
    fn test_tmem_matmul_inline() {
        /// Calls the Mosaic helper directly.
        #[kernel(crate = "ryft_kernels", extension = self::GpuOperation)]
        fn direct(
            #[input(data_type = F16, rank = 2)] left: &Array,
            #[input(data_type = F16, rank = 2)] right: &Array,
            #[output(data_type = F32, shape = [128, 32])] output: &mut Array,
        ) {
            output.store(tmem_matmul(left.load(), right.load()));
        }

        /// Calls an ordinary helper with an explicit constraint on the operation family.
        #[kernel(crate = "ryft_kernels", extension = self::GpuOperation)]
        fn ordinary(
            #[input(data_type = F16, rank = 2)] left: &Array,
            #[input(data_type = F16, rank = 2)] right: &Array,
            #[output(data_type = F32, shape = [128, 32])] output: &mut Array,
        ) {
            output.store(product(left.load(), right.load()));
        }

        /// A singleton series has the operation sequence of a direct product.
        #[kernel(crate = "ryft_kernels", extension = self::GpuOperation)]
        fn single(
            #[input(data_type = F16, rank = 2)] left: &Array,
            #[input(data_type = F16, rank = 2)] right: &Array,
            #[output(data_type = F32, shape = [128, 32])] output: &mut Array,
        ) {
            output.store(tmem_matmul_sum([&left], [&right]));
        }

        /// Calls an inline helper with the same constraint.
        #[kernel(crate = "ryft_kernels", extension = self::GpuOperation)]
        fn wrapped(
            #[input(data_type = F16, rank = 2)] left: &Array,
            #[input(data_type = F16, rank = 2)] right: &Array,
            #[output(data_type = F32, shape = [128, 32])] output: &mut Array,
        ) {
            output.store(self::helpers::product(left.load(), right.load()));
        }

        let left = ArrayType::new_static(DataType::F16, [128, 16]);
        let right = ArrayType::new_static(DataType::F16, [16, 32]);
        let direct = direct::definition(&left, &right).unwrap();
        direct.verify().unwrap();
        for definition in [
            ordinary::definition(&left, &right).unwrap(),
            single::definition(&left, &right).unwrap(),
            wrapped::definition(&left, &right).unwrap(),
        ] {
            definition.verify().unwrap();
            assert_eq!(definition.body().to_string(), direct.body().to_string());
            assert_eq!(definition.effects(), direct.effects());
            assert_eq!(definition.references(), direct.references());
            assert_eq!(definition.semantic_key().unwrap(), direct.semantic_key().unwrap());
        }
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
                    %6:ref<f32[128, 32]> = mosaic_gpu.tmem.allocate [rows=128, columns=32]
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
        let instructions = definition.body().instructions();
        let destination = instructions[2].outputs()[0];
        for (index, accumulate) in [(3, false), (6, true)] {
            let product = &instructions[index];
            assert_eq!(
                product.operation(),
                &KernelOperation::Extension(GpuOperation::Tmem(TmemOperation::Mma { accumulate }))
            );
            assert_eq!(product.inputs()[2], destination);
            assert_eq!(instructions[index + 1].inputs(), product.outputs());
            assert_eq!(instructions[index + 2].inputs(), product.outputs());
        }
        assert_eq!(instructions[9].inputs(), [destination]);
        assert_eq!(instructions[10].inputs(), [destination]);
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
                assert_eq!(accumulator.accumulate(&left, &right), Err(error));
                Ok(())
            })?;
            Ok(())
        });
        assert_eq!(
            definition.unwrap_err(),
            KernelError::Program(ProgramError::Type(TypeError::invalid(concat!(
                "tensor-memory multiplication requires F16 or BF16 [M, K] and [K, N] arrays ",
                "and an F32 [M, N] reference, with M in {128, 256}, positive K divisible by 16 ",
                "and power-of-two N in [32, 256]",
            )))),
        );
    }

    #[test]
    fn test_tmem_accumulator_accumulate_foreign_trace() {
        let left = ArrayType::new_static(DataType::F16, [128, 16]);
        let right = ArrayType::new_static(DataType::F16, [16, 32]);
        let foreign = TracingContext::<ArrayIrValue<Array>, KernelOperation<GpuOperation>>::new();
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
        let region = RegionId::new(0);
        let token = ReferenceRoot::Allocation { instruction: InstructionId::new(region, 3), output_index: 0 };
        let wait = TmemOperation::Wait;
        let commit = TmemOperation::Commit;
        let load = TmemOperation::Load;
        let release = TmemOperation::Release;
        assert_eq!(
            product_with_steps(&[commit]).unwrap().verify().unwrap_err(),
            KernelInitializationError::UnwaitedCopy { token },
        );
        assert_eq!(
            product_with_steps(&[commit, commit, wait]).unwrap().verify().unwrap_err(),
            KernelInitializationError::IncompatibleCompletion { instruction: InstructionId::new(region, 5), token },
        );
        assert_eq!(
            product_with_steps(&[wait]).unwrap().verify().unwrap_err(),
            KernelInitializationError::IncompatibleCompletion { instruction: InstructionId::new(region, 4), token },
        );
        assert_eq!(
            product_with_steps(&[commit, load, wait, release]).unwrap().verify().unwrap_err(),
            KernelInitializationError::PendingCopyAccess { instruction: InstructionId::new(region, 5), token },
        );
        assert_eq!(
            product_with_steps(&[commit, release, wait]).unwrap().verify().unwrap_err(),
            KernelInitializationError::PendingCopyAccess { instruction: InstructionId::new(region, 5), token },
        );
        assert_eq!(
            product_with_steps(&[commit, wait, wait]).unwrap_err(),
            KernelError::Program(ProgramError::MalformedProgram(
                "`mosaic_gpu.tmem.wait` consumes a reference whose alias family `mosaic_gpu.tmem.wait` already consumed"
                    .to_owned(),
            )),
        );
        assert_eq!(
            product_with_steps(&[commit, wait, release, load]).unwrap_err(),
            KernelError::Program(ProgramError::MalformedProgram(
                "`mosaic_gpu.tmem.load` reads a reference whose alias family `mosaic_gpu.tmem.release` already consumed"
                    .to_owned(),
            )),
        );
    }

    #[test]
    fn test_tmem_accumulator_wait_rejects_portable_wait() {
        let operation =
            call([ArrayType::new_static(DataType::F16, [128, 16]), ArrayType::new_static(DataType::F16, [16, 32])]);
        let definition = KernelDefinition::trace(operation, |(references, _)| {
            let context = references[0].context();
            let left = references[0].read()?;
            let right = references[1].read()?;
            let allocation = Allocation::allocate(context, 128, 32)?;
            let token = allocation.issue(&left, &right, false)?;
            context.bind(KernelOperation::Wait(WaitOperation), vec![], &[token])?;
            Ok(())
        })
        .unwrap();
        let region = RegionId::new(0);
        assert_eq!(
            definition.verify().unwrap_err(),
            KernelInitializationError::IncompatibleCompletion {
                instruction: InstructionId::new(region, 5),
                token: ReferenceRoot::Allocation { instruction: InstructionId::new(region, 3), output_index: 0 },
            },
        );
    }
}
