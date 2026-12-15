//! Pure operations with explicit CUDA Tile IR semantics for `#[kernel(extension = TileIntrinsic)]`.
//!
//! The compiler owns tile layouts, synchronization and instruction selection. An extension describes values,
//! never physical registers. Use a [PTX implementation](super::PtxKernel) for a complete native entry point.

use std::fmt::{Display, Formatter};

use ryft_core::{
    ArrayIrType, ArrayReferenceTransform, ArrayType, DataType, DimensionVariable, Operation, ProgramError,
    ProjectedValue, ReferenceAccessDescriptor, ReferenceAccessOperation, RegionInterface, StagingContext, Tracer,
    TypeError, ValueProjection,
};
use ryft_kernels::{KernelExtension, KernelExtensionMemorySemantics, KernelOperation, NoKernelExtension};

/// Maps an extension family to typed, synchronous Tile IR operations. Include the chosen intrinsic in the
/// [semantic key](KernelExtension::semantic_key) of each operation. The compiler checks the signature, effects
/// and result independently of the extension's type inference.
pub trait CuTileExtension: KernelExtension {
    /// Returns the operation with the exact numerical semantics of this extension.
    fn intrinsic(&self) -> TileIntrinsic;
}

impl CuTileExtension for NoKernelExtension {
    fn intrinsic(&self) -> TileIntrinsic {
        match *self {}
    }
}

/// Arithmetic instructions available directly in a kernel or through a custom [extension](CuTileExtension).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum TileIntrinsic {
    /// Elementwise fused multiply-add on equally shaped F32 arrays, with a single rounding.
    Fma,

    /// Matrix multiplication of F16 or BF16 tiles into an F32 accumulator, with native MMA rounding.
    Mma,
}

impl CuTileExtension for TileIntrinsic {
    fn intrinsic(&self) -> TileIntrinsic {
        *self
    }
}

impl Display for TileIntrinsic {
    #[inline]
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(self.name())
    }
}

impl Operation for TileIntrinsic {
    type Type = ArrayIrType;

    #[inline]
    fn name(&self) -> &'static str {
        match self {
            Self::Fma => "cutile.fma",
            Self::Mma => "cutile.mmaf",
        }
    }

    fn infer_output_types(
        &self,
        input_types: &[ArrayIrType],
        region_interfaces: &[RegionInterface<ArrayIrType>],
    ) -> Result<Vec<ArrayIrType>, TypeError> {
        let [ArrayIrType::Array(left), ArrayIrType::Array(right), ArrayIrType::Array(accumulator)] = input_types else {
            return Err(TypeError::invalid(format!("`{self}` requires three arrays")));
        };

        if !region_interfaces.is_empty() || accumulator.data_type() != DataType::F32 {
            return Err(TypeError::invalid(format!("`{self}` requires an F32 accumulator and no regions")));
        }

        let [Some(lhs), Some(rhs), Some(output)] = [left, right, accumulator].map(ArrayType::static_dimensions) else {
            return Err(TypeError::invalid(format!("`{self}` requires static shapes")));
        };

        match self {
            Self::Fma => {
                if left != accumulator || right != accumulator {
                    return Err(TypeError::invalid("cuTile FMA requires three identical F32 array types"));
                }
            }
            Self::Mma => {
                if !matches!(left.data_type(), DataType::F16 | DataType::BF16)
                    || left.data_type() != right.data_type()
                    || lhs.len() != 2
                    || rhs.len() != 2
                    || lhs[1] != rhs[0]
                    || output != [lhs[0], rhs[1]]
                    || !lhs.iter().chain(&rhs).all(|extent| extent.is_power_of_two())
                {
                    return Err(TypeError::invalid(
                        "cuTile MMA requires conforming F16 or BF16 matrices with power-of-two dimensions",
                    ));
                }
            }
        }

        Ok(vec![input_types[2].clone()])
    }
}

impl ReferenceAccessOperation for TileIntrinsic {
    type Transform = ArrayReferenceTransform;

    #[inline]
    fn base_input_count(&self) -> usize {
        3
    }

    #[inline]
    fn reference_access_descriptor(&self, _: usize) -> Option<ReferenceAccessDescriptor<'_, Self::Transform>> {
        None
    }

    #[inline]
    fn with_reference_access_transforms(&self, _: usize, _: Vec<Self::Transform>) -> Result<Self, ProgramError> {
        Err(ProgramError::UnsupportedOperation { message: format!("`{self}` has no reference inputs") })
    }
}

impl KernelExtension for TileIntrinsic {
    #[inline]
    fn semantic_key(&self, _: &mut dyn FnMut(&DimensionVariable) -> usize) -> Result<Vec<u8>, TypeError> {
        Ok(match self {
            Self::Fma => b"ryft-cuda.cutile.v1\0fma".to_vec(),
            Self::Mma => b"ryft-cuda.cutile.v1\0mmaf".to_vec(),
        })
    }

    #[inline]
    fn memory_semantics(&self) -> Result<KernelExtensionMemorySemantics, TypeError> {
        Ok(KernelExtensionMemorySemantics::Synchronous)
    }
}

/// Stages [fused multiply-add](TileIntrinsic::Fma) on three identical `F32` arrays.
///
/// # Errors
///
/// Returns a [program error](ProgramError) for incompatible types, traces or a staging failure.
#[inline]
pub fn fma<C>(
    left: &ProjectedValue<ArrayType, Tracer<C>>,
    right: &ProjectedValue<ArrayType, Tracer<C>>,
    accumulator: &ProjectedValue<ArrayType, Tracer<C>>,
) -> Result<ProjectedValue<ArrayType, Tracer<C>>, ProgramError>
where
    C: StagingContext<Type = ArrayIrType, Operation = KernelOperation<TileIntrinsic>>,
{
    apply(TileIntrinsic::Fma, left, right, accumulator)
}

/// Stages [matrix multiply-accumulate](TileIntrinsic::Mma) with `F16` or `BF16` inputs `[M, K]` and `[K, N]` and an
/// `F32` accumulator `[M, N]`. All three extents must be powers of two.
///
/// # Errors
///
/// Returns a [program error](ProgramError) for incompatible types, traces or a staging failure.
#[inline]
pub fn mma<C>(
    left: &ProjectedValue<ArrayType, Tracer<C>>,
    right: &ProjectedValue<ArrayType, Tracer<C>>,
    accumulator: &ProjectedValue<ArrayType, Tracer<C>>,
) -> Result<ProjectedValue<ArrayType, Tracer<C>>, ProgramError>
where
    C: StagingContext<Type = ArrayIrType, Operation = KernelOperation<TileIntrinsic>>,
{
    apply(TileIntrinsic::Mma, left, right, accumulator)
}

/// Binds one pure three-input instruction in the current trace.
fn apply<C>(
    intrinsic: TileIntrinsic,
    left: &ProjectedValue<ArrayType, Tracer<C>>,
    right: &ProjectedValue<ArrayType, Tracer<C>>,
    accumulator: &ProjectedValue<ArrayType, Tracer<C>>,
) -> Result<ProjectedValue<ArrayType, Tracer<C>>, ProgramError>
where
    C: StagingContext<Type = ArrayIrType, Operation = KernelOperation<TileIntrinsic>>,
{
    let inputs = [left, right, accumulator].map(|input| input.value().clone());
    let operation = KernelOperation::Extension(intrinsic);
    let result = left.value().context().bind(operation, vec![], &inputs)?.remove(0);
    Ok(ValueProjection::<ArrayType>::into_projected(result)?)
}
