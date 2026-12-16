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
    /// Elementwise fused multiply-add on equally shaped `F32` arrays, with a single rounding.
    Fma,

    /// Matrix multiplication of `F16` or `BF16` tiles into an `F32` accumulator, with native MMA rounding.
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

#[cfg(test)]
mod tests {
    use indoc::indoc;
    use pretty_assertions::assert_eq;

    use ryft_core::{
        Array, ArrayIrValue, Dimension, DimensionBounds, EffectClasses, ReferenceType, Shape, TracingContext,
        check_operation_type_inference,
    };

    use super::TileIntrinsic::{Fma, Mma};
    use super::*;

    /// Tracing context for a single intrinsic without a kernel call or Tile IR lowering.
    type TestContext = TracingContext<ArrayIrValue<Array>, KernelOperation<TileIntrinsic>>;

    /// One projected input or result in a three-input trace.
    type Tile = ProjectedValue<ArrayType, Tracer<TestContext>>;

    /// Returns a static array type in the intrinsic's input universe.
    fn array(data_type: DataType, dimensions: impl Into<Vec<usize>>) -> ArrayIrType {
        ArrayIrType::Array(ArrayType::new_static(data_type, dimensions))
    }

    /// Returns the complete program staged by a public intrinsic helper on three distinct inputs.
    fn stage(
        function: fn(&Tile, &Tile, &Tile) -> Result<Tile, ProgramError>,
        inputs: [ArrayIrType; 3],
    ) -> Result<String, ProgramError> {
        let (_, program) = TestContext::trace(
            |[left, right, accumulator]| {
                let left = ValueProjection::<ArrayType>::into_projected(left)?;
                let right = ValueProjection::<ArrayType>::into_projected(right)?;
                let accumulator = ValueProjection::<ArrayType>::into_projected(accumulator)?;
                Ok(function(&left, &right, &accumulator)?.into_value())
            },
            inputs,
        )?;
        Ok(program.to_string())
    }

    #[test]
    fn test_tile_intrinsic() {
        for (intrinsic, name) in [(Fma, "cutile.fma"), (Mma, "cutile.mmaf")] {
            assert_eq!(intrinsic.intrinsic(), intrinsic);
            assert_eq!(intrinsic.name(), name);
            assert_eq!(intrinsic.to_string(), name);
            assert_eq!(intrinsic.effects().classes(), EffectClasses::NONE);
        }
    }

    #[test]
    fn test_tile_intrinsic_type_inference() {
        let scalar = array(DataType::F32, []);
        let reference = ArrayIrType::Reference(ReferenceType::new(ArrayType::scalar(DataType::F32)));
        let extent = DimensionVariable::new("n", DimensionBounds::unbounded());
        let dynamic = ArrayIrType::Array(ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Dynamic(extent)])));
        check_operation_type_inference!(
            operation = Fma,
            cases = [
                { input_types = [], error = "`cutile.fma` requires three arrays" },
                {
                    input_types = [reference, scalar.clone(), scalar.clone()],
                    error = "`cutile.fma` requires three arrays",
                },
                {
                    input_types = [scalar.clone(), scalar.clone(), array(DataType::BF16, [])],
                    error = "`cutile.fma` requires an F32 accumulator and no regions",
                },
                {
                    input_types = [dynamic.clone(), dynamic.clone(), dynamic],
                    error = "`cutile.fma` requires static shapes",
                },
            ],
        );

        let region = RegionInterface::new(vec![], vec![], EffectClasses::NONE);
        assert_eq!(
            Fma.infer_output_types(&[scalar.clone(), scalar.clone(), scalar], &[region]),
            Err(TypeError::invalid("`cutile.fma` requires an F32 accumulator and no regions")),
        );
    }

    #[test]
    fn test_tile_intrinsic_type_inference_fma() {
        let vector = array(DataType::F32, [3]);
        let error = "cuTile FMA requires three identical F32 array types";
        check_operation_type_inference!(
            operation = Fma,
            cases = [
                {
                    input_types = [vector.clone(), vector.clone(), vector.clone()],
                    output_types = [vector.clone()],
                },
                { input_types = [array(DataType::BF16, [3]), vector.clone(), vector.clone()], error = error },
                { input_types = [vector.clone(), array(DataType::F32, [1]), vector], error = error },
            ],
        );
    }

    #[test]
    fn test_tile_intrinsic_type_inference_mma() {
        let output = array(DataType::F32, [2, 8]);
        for data_type in [DataType::F16, DataType::BF16] {
            check_operation_type_inference!(
                operation = Mma,
                cases = [{
                    input_types = [array(data_type, [2, 4]), array(data_type, [4, 8]), output.clone()],
                    output_types = [output.clone()],
                }],
            );
        }

        let left = array(DataType::F16, [2, 4]);
        let right = array(DataType::F16, [4, 8]);
        let error = "cuTile MMA requires conforming F16 or BF16 matrices with power-of-two dimensions";
        check_operation_type_inference!(
            operation = Mma,
            cases = [
                {
                    input_types = [array(DataType::F32, [2, 4]), array(DataType::F32, [4, 8]), output.clone()],
                    error = error,
                },
                { input_types = [left.clone(), array(DataType::BF16, [4, 8]), output.clone()], error = error },
                { input_types = [array(DataType::F16, [4]), right.clone(), output.clone()], error = error },
                { input_types = [left.clone(), array(DataType::F16, [4]), output.clone()], error = error },
                { input_types = [left.clone(), array(DataType::F16, [2, 8]), output.clone()], error = error },
                { input_types = [left, right, array(DataType::F32, [8, 2])], error = error },
                { input_types = [array(DataType::F16, [2, 3]), array(DataType::F16, [3, 8]), output], error = error },
            ],
        );
    }

    #[test]
    fn test_tile_intrinsic_reference_access() {
        for intrinsic in [Fma, Mma] {
            assert_eq!(intrinsic.base_input_count(), 3);
            for index in 0..3 {
                assert_eq!(intrinsic.reference_access_descriptor(index), None);
                assert_eq!(
                    intrinsic.with_reference_access_transforms(index, vec![]),
                    Err(ProgramError::UnsupportedOperation {
                        message: format!("`{intrinsic}` has no reference inputs"),
                    }),
                );
            }
        }
    }

    #[test]
    fn test_tile_intrinsic_semantic_key() {
        assert_eq!(Fma.semantic_key(&mut |_| unreachable!()), Ok(b"ryft-cuda.cutile.v1\0fma".to_vec()));
        assert_eq!(Mma.semantic_key(&mut |_| unreachable!()), Ok(b"ryft-cuda.cutile.v1\0mmaf".to_vec()));
    }

    #[test]
    fn test_tile_intrinsic_memory_semantics() {
        for intrinsic in [Fma, Mma] {
            assert_eq!(intrinsic.memory_semantics(), Ok(KernelExtensionMemorySemantics::Synchronous));
        }
    }

    #[test]
    fn test_fma() {
        let vector = array(DataType::F32, [4]);
        assert_eq!(
            stage(fma, [vector.clone(), vector.clone(), vector.clone()]).unwrap(),
            indoc! {"
                lambda %0:f32[4], %1:f32[4], %2:f32[4] .
                let %3:f32[4] = cutile.fma %0 %1 %2
                in (%3)"},
        );

        let local = ValueProjection::<ArrayType>::into_projected(TestContext::new().input(vector.clone())).unwrap();
        let foreign = ValueProjection::<ArrayType>::into_projected(TestContext::new().input(vector)).unwrap();
        assert_eq!(fma(&local, &foreign, &local), Err(ProgramError::MismatchedProgramBuilders));
    }

    #[test]
    fn test_mma() {
        let left = array(DataType::F16, [2, 4]);
        let right = array(DataType::F16, [4, 8]);
        assert_eq!(
            stage(mma, [left.clone(), right.clone(), array(DataType::F32, [2, 8])]).unwrap(),
            indoc! {"
                lambda %0:f16[2, 4], %1:f16[4, 8], %2:f32[2, 8] .
                let %3:f32[2, 8] = cutile.mmaf %0 %1 %2
                in (%3)"},
        );
        assert_eq!(
            stage(mma, [left, right, array(DataType::F16, [2, 8])]),
            Err(ProgramError::Type(TypeError::invalid("`cutile.mmaf` requires an F32 accumulator and no regions"))),
        );
    }
}
