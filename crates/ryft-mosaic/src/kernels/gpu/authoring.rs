//! Array helpers that stage Mosaic operations in the caller's kernel region.
//!
//! The operation family stays fixed as [`GpuOperation`], while [`StagingContext`] can be the kernel's outer trace
//! or a nested trace. Target admission is separate from staging. In particular, the native tensor memory protocol
//! currently requires the entry region.

use ryft_core::{
    ArrayIrType, ArrayType, ProgramError, ProjectedValue, StagingContext, Tracer, TypeError, Typed, ValueProjection,
};
use ryft_kernels::KernelOperation;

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
/// the enclosing trace. Use explicit operations when one allocation must span several products.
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
    let rows = matrix_extent(&left.r#type(), 0)?;
    let columns = matrix_extent(&right.r#type(), 1)?;
    let accumulator = Accumulator::allocate(left.value().context(), rows, columns)?;
    let pending = accumulator.multiply(left.value(), right.value())?;
    let accumulator = pending.complete()?;
    let result = accumulator.load()?;
    accumulator.release()?;
    Ok(result)
}

/// Owns one allocation in the current trace. Only a completed product can return the handle after issue.
struct Accumulator<C: StagingContext> {
    /// Reference created by [`TmemOperation::Allocate`].
    root: Tracer<C>,
}

impl<C> Accumulator<C>
where
    C: StagingContext<Type = ArrayIrType, Operation = KernelOperation<GpuOperation>>,
{
    /// Allocates one uninitialized destination.
    fn allocate(context: &C, rows: u16, columns: u16) -> Result<Self, ProgramError> {
        let operation = GpuOperation::Tmem(TmemOperation::Allocate { rows, columns });
        let root = context.bind(KernelOperation::Extension(operation), vec![], &[])?.remove(0);
        Ok(Self { root })
    }

    /// Reserves the allocation until the completion token has been committed and consumed.
    fn multiply(self, left: &Tracer<C>, right: &Tracer<C>) -> Result<PendingProduct<C>, ProgramError> {
        let inputs = [left.clone(), right.clone(), self.root.clone()];
        let operation = GpuOperation::Tmem(TmemOperation::Mma { accumulate: false });
        let token = self.root.context().bind(KernelOperation::Extension(operation), vec![], &inputs)?.remove(0);
        Ok(PendingProduct { accumulator: self, token })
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

/// Holds the outstanding product's destination and its single completion token together.
struct PendingProduct<C: StagingContext> {
    /// Destination unavailable until completion.
    accumulator: Accumulator<C>,

    /// Token for this product in the same region as the allocation.
    token: Tracer<C>,
}

impl<C> PendingProduct<C>
where
    C: StagingContext<Type = ArrayIrType, Operation = KernelOperation<GpuOperation>>,
{
    /// Commits and waits once, returning ownership of the destination.
    fn complete(self) -> Result<Accumulator<C>, ProgramError> {
        for operation in [TmemOperation::Commit, TmemOperation::Wait] {
            self.token.context().bind(
                KernelOperation::Extension(GpuOperation::Tmem(operation)),
                vec![],
                std::slice::from_ref(&self.token),
            )?;
        }
        Ok(self.accumulator)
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
    use pretty_assertions::assert_eq;
    use ryft_core::{Context, DataType, InstructionId, ReferenceRead, ReferenceRoot, RegionId};
    use ryft_kernels::{
        Grid, KernelCallOperation, KernelDefinition, KernelError, KernelInitializationError, KernelParameter,
        KernelParameterAccess, WaitOperation,
    };

    use super::*;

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
            let pending = Accumulator::allocate(context, 128, 32)?.multiply(&left, &right)?;
            for &step in steps {
                let input = match step {
                    TmemOperation::Commit | TmemOperation::Wait => &pending.token,
                    TmemOperation::Release | TmemOperation::Load => &pending.accumulator.root,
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
    fn test_pending_product_complete() {
        let region = RegionId::new(0);
        let token = ReferenceRoot::Allocation { instruction: InstructionId::new(region, 3), output_index: 0 };
        let wait = TmemOperation::Wait;
        let commit = TmemOperation::Commit;
        let load = TmemOperation::Load;
        let release = TmemOperation::Release;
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
    fn test_pending_product_rejects_portable_wait() {
        let operation =
            call([ArrayType::new_static(DataType::F16, [128, 16]), ArrayType::new_static(DataType::F16, [16, 32])]);
        let definition = KernelDefinition::trace(operation, |(references, _)| {
            let context = references[0].context();
            let left = references[0].read()?;
            let right = references[1].read()?;
            let pending = Accumulator::allocate(context, 128, 32)?.multiply(&left, &right)?;
            context.bind(KernelOperation::Wait(WaitOperation), vec![], &[pending.token])?;
            Ok(())
        })
        .unwrap();
        let region = RegionId::new(0);
        assert_eq!(
            definition.verify().unwrap_err(),
            KernelInitializationError::IncompatibleCompletion {
                instruction: InstructionId::new(region, 4),
                token: ReferenceRoot::Allocation { instruction: InstructionId::new(region, 3), output_index: 0 },
            },
        );
    }
}
