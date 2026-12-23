//! Block quantization of kernel tiles. Pass the results directly to a product, store them for reuse, or reconstruct a
//! tile for a product with a different contracting dimension. All helpers use contiguous blocks along the last axis.

use ryft_core::{
    ArrayIrType, ArrayType, DataType, ElementType, ProgramError, ProjectedValue, StagingContext, Tracer, TypeError,
    ValueProjection,
};
use ryft_kernels::KernelOperation;

use crate::kernels::gpu::operations::GpuOperation;

/// Encoding or reconstruction of a single matrix tile. Each variant acts on immutable arrays in the caller's region.
/// The encoder expects finite values and rounds to nearest with ties to even.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum QuantizationOperation {
    /// Encodes activations with an independent outer scale for each row. See [`nvfp4_quantize`].
    Nvfp4Quantize,

    /// Encodes one expert with an outer scale shared by all rows. See [`nvfp4_quantize_weights`].
    Nvfp4QuantizeWeights,

    /// Reconstructs a tile from packed elements, block scales and outer scales. See [`nvfp4_dequantize`].
    Nvfp4Dequantize,

    /// Encodes a tile with a power-of-two scale per block. See [`mxfp8_quantize`].
    Mxfp8Quantize,

    /// Reconstructs a tile from elements and power-of-two scales. See [`mxfp8_dequantize`].
    Mxfp8Dequantize,
}

impl QuantizationOperation {
    /// Returns the instruction name used for rendering and semantic identity.
    pub(super) fn name(self) -> &'static str {
        match self {
            Self::Nvfp4Quantize => "mosaic_gpu.nvfp4_quantize",
            Self::Nvfp4QuantizeWeights => "mosaic_gpu.nvfp4_quantize_weights",
            Self::Nvfp4Dequantize => "mosaic_gpu.nvfp4_dequantize",
            Self::Mxfp8Quantize => "mosaic_gpu.mxfp8_quantize",
            Self::Mxfp8Dequantize => "mosaic_gpu.mxfp8_dequantize",
        }
    }

    /// Returns the number of arrays consumed by this instruction.
    pub(super) fn base_input_count(self) -> usize {
        match self {
            Self::Nvfp4Quantize | Self::Nvfp4QuantizeWeights | Self::Mxfp8Quantize => 1,
            Self::Nvfp4Dequantize => 3,
            Self::Mxfp8Dequantize => 2,
        }
    }

    /// Checks complete blocks and the correspondence between element, block and outer scale coordinates.
    pub(super) fn infer_output_types(self, inputs: &[ArrayIrType]) -> Result<Vec<ArrayIrType>, TypeError> {
        if inputs.len() != self.base_input_count() {
            return Err(TypeError::invalid(format!(
                "`{}` expects {} inputs but got {}",
                self.name(),
                self.base_input_count(),
                inputs.len(),
            )));
        }

        let array = |index: usize| match &inputs[index] {
            ArrayIrType::Array(array) => Ok(array),
            _ => Err(TypeError::invalid(format!("`{}` requires array inputs", self.name()))),
        };

        let input = array(0)?;
        let dimensions = input.static_dimensions();
        let Some(&[rows, columns]) = dimensions.as_deref() else {
            return Err(TypeError::invalid(format!("`{}` requires a static rank-2 tile", self.name())));
        };

        let mxfp8 = matches!(self, Self::Mxfp8Quantize | Self::Mxfp8Dequantize);
        let width = if self == Self::Nvfp4Dequantize {
            columns
                .checked_mul(2)
                .ok_or_else(|| TypeError::invalid("the decoded row width overflows `usize`"))?
        } else {
            columns
        };

        let block = if mxfp8 { 32 } else { 16 };
        if rows == 0 || width == 0 || !width.is_multiple_of(block) {
            return Err(TypeError::invalid(format!(
                "`{}` requires a non-empty tile with complete blocks of {block} elements per row",
                self.name(),
            )));
        }

        let output = |data_type: DataType, shape: [usize; 2]| {
            ArrayIrType::Array(input.with_element_type(data_type).with_shape(shape))
        };

        let scale_type = if mxfp8 { DataType::F8E8M0FNU } else { DataType::F8E4M3FN };
        let blocks = width / block;
        if matches!(self, Self::Nvfp4Dequantize | Self::Mxfp8Dequantize) {
            let element_type = if mxfp8 { DataType::F8E4M3FN } else { DataType::U8 };
            let scales = array(1)?;
            if input.data_type() != element_type
                || scales.data_type() != scale_type
                || scales.static_dimensions().as_deref() != Some(&[rows, blocks])
            {
                return Err(TypeError::invalid(format!(
                    "`{}` requires `{element_type}` elements and `{scale_type}[{rows}, {blocks}]` block scales",
                    self.name(),
                )));
            }

            if mxfp8 {
                ArrayType::check_matching_manual_variation(self.name(), &[input, scales])?;
            } else {
                let outer = array(2)?;
                let dimensions = outer.static_dimensions();
                if outer.data_type() != DataType::F32
                    || !matches!(dimensions.as_deref(), Some(&[groups, 1]) if groups == 1 || groups == rows)
                {
                    return Err(TypeError::invalid(
                        "`mosaic_gpu.nvfp4_dequantize` requires `f32` outer scales of shape `[M, 1]` or `[1, 1]`",
                    ));
                }
                ArrayType::check_matching_manual_variation(self.name(), &[input, scales, outer])?;
            }

            return Ok(vec![output(DataType::BF16, [rows, width])]);
        }

        if !matches!(input.data_type(), DataType::F32 | DataType::BF16) {
            return Err(TypeError::invalid(format!("`{}` requires an `f32` or `bf16` tile", self.name())));
        }

        let scales = output(scale_type, [rows, blocks]);

        if mxfp8 {
            Ok(vec![output(DataType::F8E4M3FN, [rows, width]), scales])
        } else {
            let groups = if self == Self::Nvfp4QuantizeWeights { 1 } else { rows };
            Ok(vec![output(DataType::U8, [rows, width / 2]), scales, output(DataType::F32, [groups, 1])])
        }
    }
}

/// Encodes an `F32` or `BF16` activation tile of shape `[M, K]` into packed `U8` elements of shape `[M, K / 2]`,
/// `F8E4M3FN` block scales of shape `[M, K / 16]` and `F32` outer scales of shape `[M, 1]`. Place one token per row.
/// The earlier element in each pair occupies the low nibble.
///
/// Each row uses its largest magnitude times `1 / 1536` as the outer scale. Each block targets an `E2M1` maximum of six
/// unless targeting four gives a strictly smaller sum of absolute reconstruction errors.
///
/// # Errors
///
/// Returns a [`ProgramError`] if the tile is empty, has an incompatible type or incomplete blocks, or staging fails.
pub fn nvfp4_quantize<C>(
    input: &ArrayTracer<C>,
) -> Result<(ArrayTracer<C>, ArrayTracer<C>, ArrayTracer<C>), ProgramError>
where
    C: StagingContext<Type = ArrayIrType, Operation = KernelOperation<GpuOperation>>,
{
    let [elements, scales, outer] = bind(QuantizationOperation::Nvfp4Quantize, &[input])?;
    Ok((elements, scales, outer))
}

/// Encodes a complete expert's weights using the same packing and scale selection as [`nvfp4_quantize`]. The outer
/// scale has shape `[1, 1]` and equals the largest magnitude in the entire tile divided by `2688`.
///
/// # Errors
///
/// Returns a [`ProgramError`] if the tile is empty, has an incompatible type or incomplete blocks, or staging fails.
pub fn nvfp4_quantize_weights<C>(
    input: &ArrayTracer<C>,
) -> Result<(ArrayTracer<C>, ArrayTracer<C>, ArrayTracer<C>), ProgramError>
where
    C: StagingContext<Type = ArrayIrType, Operation = KernelOperation<GpuOperation>>,
{
    let [elements, scales, outer] = bind(QuantizationOperation::Nvfp4QuantizeWeights, &[input])?;
    Ok((elements, scales, outer))
}

/// Reconstructs a `BF16` tile from the three outputs of [`nvfp4_quantize`] or [`nvfp4_quantize_weights`]. Multiplies
/// each element by its block scale, then by its outer scale in `F32` before rounding once to `BF16`.
///
/// # Errors
///
/// Returns a [`ProgramError`] for incompatible shapes, element types or traces, or if staging fails.
pub fn nvfp4_dequantize<C>(
    elements: &ArrayTracer<C>,
    scales: &ArrayTracer<C>,
    outer: &ArrayTracer<C>,
) -> Result<ArrayTracer<C>, ProgramError>
where
    C: StagingContext<Type = ArrayIrType, Operation = KernelOperation<GpuOperation>>,
{
    let [tile] = bind(QuantizationOperation::Nvfp4Dequantize, &[elements, scales, outer])?;
    Ok(tile)
}

/// Encodes an `F32` or `BF16` tile of shape `[M, K]` into `F8E4M3FN` elements of the same shape and `F8E8M0FNU` scales
/// of shape `[M, K / 32]`. Each block uses the standard power-of-two scale from [`ryft_core::BlockQuantize`].
///
/// # Errors
///
/// Returns a [`ProgramError`] if the tile is empty, has an incompatible type or incomplete blocks, or staging fails.
pub fn mxfp8_quantize<C>(input: &ArrayTracer<C>) -> Result<(ArrayTracer<C>, ArrayTracer<C>), ProgramError>
where
    C: StagingContext<Type = ArrayIrType, Operation = KernelOperation<GpuOperation>>,
{
    let [elements, scales] = bind(QuantizationOperation::Mxfp8Quantize, &[input])?;
    Ok((elements, scales))
}

/// Reconstructs a `BF16` tile from the two outputs of [`mxfp8_quantize`] by applying each block's scale in `F32`.
///
/// # Errors
///
/// Returns a [`ProgramError`] for incompatible shapes, element types or traces, or if staging fails.
pub fn mxfp8_dequantize<C>(elements: &ArrayTracer<C>, scales: &ArrayTracer<C>) -> Result<ArrayTracer<C>, ProgramError>
where
    C: StagingContext<Type = ArrayIrType, Operation = KernelOperation<GpuOperation>>,
{
    let [tile] = bind(QuantizationOperation::Mxfp8Dequantize, &[elements, scales])?;
    Ok(tile)
}

/// An immutable tile in the caller's trace.
type ArrayTracer<C> = ProjectedValue<ArrayType, Tracer<C>>;

/// Stages the instruction and projects its fixed number of array results.
fn bind<C, const N: usize>(
    operation: QuantizationOperation,
    inputs: &[&ArrayTracer<C>],
) -> Result<[ArrayTracer<C>; N], ProgramError>
where
    C: StagingContext<Type = ArrayIrType, Operation = KernelOperation<GpuOperation>>,
{
    let operation = KernelOperation::Extension(GpuOperation::Quantization(operation));
    let inputs = inputs.iter().map(|input| input.value().clone()).collect::<Vec<_>>();
    let results = inputs[0].context().bind(operation, vec![], &inputs)?;
    let results = results
        .into_iter()
        .map(ValueProjection::<ArrayType>::into_projected)
        .collect::<Result<Vec<_>, _>>()?;
    Ok(results
        .try_into()
        .unwrap_or_else(|_| unreachable!("quantization result count was checked during staging")))
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use ryft_core::{
        Array, ArrayIrValue, Layout, LogicalMesh, MeshAxis, MeshAxisType, Sharding, StridedLayout, TiledLayout,
        TracingContext, Typed,
    };

    use super::*;

    /// A trace accepting the same extension operations as the public tile helpers.
    type TestContext = TracingContext<ArrayIrValue<Array>, KernelOperation<GpuOperation>>;

    /// Creates a matrix input in the given trace.
    fn matrix(context: &TestContext, data_type: DataType, shape: [usize; 2]) -> ArrayTracer<TestContext> {
        let input = context.input(ArrayType::new_static(data_type, shape).into());
        ValueProjection::<ArrayType>::into_projected(input).unwrap()
    }

    #[test]
    fn test_quantization_operation_infer_output_types() {
        let input = ArrayType::new_static(DataType::BF16, [2, 16]);
        assert_eq!(
            QuantizationOperation::Mxfp8Quantize.infer_output_types(&[input.into()]),
            Err(TypeError::invalid(
                "`mosaic_gpu.mxfp8_quantize` requires a non-empty tile with complete blocks of 32 elements per row",
            )),
        );

        let packed = ArrayType::new_static(DataType::U8, [3, 32]);
        let scales = ArrayType::new_static(DataType::F8E4M3FN, [3, 4]);
        let outer = ArrayType::new_static(DataType::F32, [1, 3]);
        assert_eq!(
            QuantizationOperation::Nvfp4Dequantize.infer_output_types(&[packed.into(), scales.into(), outer.into()]),
            Err(TypeError::invalid(
                "`mosaic_gpu.nvfp4_dequantize` requires `f32` outer scales of shape `[M, 1]` or `[1, 1]`",
            )),
        );
    }

    #[test]
    fn test_quantization_operation_infer_output_types_row_major() {
        let layout = Layout::Tiled(TiledLayout::new(vec![1, 0], vec![]));
        let input = ArrayType::new_static(DataType::BF16, [3, 64]).with_layout(layout.clone());
        let packed = QuantizationOperation::Nvfp4Quantize.infer_output_types(&[input.clone().into()]).unwrap();
        let elements = ArrayType::new_static(DataType::U8, [3, 32]).with_layout(layout.clone());
        let scales = ArrayType::new_static(DataType::F8E4M3FN, [3, 4]).with_layout(layout.clone());
        let outer = ArrayType::new_static(DataType::F32, [3, 1]).with_layout(layout);
        assert_eq!(packed, vec![elements.into(), scales.into(), outer.into()]);
        assert_eq!(QuantizationOperation::Nvfp4Dequantize.infer_output_types(&packed), Ok(vec![input.into()]));
    }

    #[test]
    fn test_quantization_operation_infer_output_types_byte_strides() {
        let packed =
            ArrayType::new_static(DataType::U8, [2, 8]).with_layout(Layout::Strided(StridedLayout::new(vec![8, 1])));
        let scales = ArrayType::new_static(DataType::F8E4M3FN, [2, 1]);
        let outer = ArrayType::new_static(DataType::F32, [2, 1]);
        assert_eq!(
            QuantizationOperation::Nvfp4Dequantize.infer_output_types(&[packed.into(), scales.into(), outer.into()]),
            Ok(vec![ArrayType::new_static(DataType::BF16, [2, 16]).into()]),
        );
    }

    #[test]
    fn test_quantization_operation_infer_output_types_manual_variation() {
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Manual).unwrap()]).unwrap();
        let sharding = Sharding::replicated(mesh, 2).with_varying_manual_axes(["x"]).unwrap();
        let input = ArrayType::new_static(DataType::BF16, [3, 64]).with_sharding(sharding).unwrap();
        let mut packed = QuantizationOperation::Mxfp8Quantize.infer_output_types(&[input.clone().into()]).unwrap();
        assert_eq!(QuantizationOperation::Mxfp8Dequantize.infer_output_types(&packed), Ok(vec![input.into()]));

        packed[1] = ArrayType::new_static(DataType::F8E8M0FNU, [3, 2]).into();
        assert_eq!(
            QuantizationOperation::Mxfp8Dequantize.infer_output_types(&packed),
            Err(TypeError::invalid(
                "`mosaic_gpu.mxfp8_dequantize` inputs must have matching varying manual axes; insert \
                 `parallel_vary` on the inputs that lack an axis, as `align_manual_variation` does",
            )),
        );
    }

    #[test]
    fn test_nvfp4_quantize() {
        let context = TestContext::new();
        let input = matrix(&context, DataType::F32, [3, 48]);
        let (elements, scales, outer) = nvfp4_quantize(&input).unwrap();
        assert_eq!(elements.r#type().as_ref(), &ArrayType::new_static(DataType::U8, [3, 24]));
        assert_eq!(scales.r#type().as_ref(), &ArrayType::new_static(DataType::F8E4M3FN, [3, 3]));
        assert_eq!(outer.r#type().as_ref(), &ArrayType::new_static(DataType::F32, [3, 1]));
    }

    #[test]
    fn test_nvfp4_quantize_weights() {
        let context = TestContext::new();
        let input = matrix(&context, DataType::BF16, [3, 64]);
        let (_, _, outer) = nvfp4_quantize_weights(&input).unwrap();
        assert_eq!(outer.r#type().as_ref(), &ArrayType::new_static(DataType::F32, [1, 1]));
    }

    #[test]
    fn test_nvfp4_dequantize() {
        let context = TestContext::new();
        let elements = matrix(&context, DataType::U8, [3, 32]);
        let scales = matrix(&context, DataType::F8E4M3FN, [3, 4]);
        let outer = matrix(&context, DataType::F32, [1, 1]);
        let output = nvfp4_dequantize(&elements, &scales, &outer).unwrap();
        assert_eq!(output.r#type().as_ref(), &ArrayType::new_static(DataType::BF16, [3, 64]));
    }

    #[test]
    fn test_mxfp8_quantize() {
        let context = TestContext::new();
        let input = matrix(&context, DataType::BF16, [3, 64]);
        let (elements, scales) = mxfp8_quantize(&input).unwrap();
        assert_eq!(elements.r#type().as_ref(), &ArrayType::new_static(DataType::F8E4M3FN, [3, 64]));
        assert_eq!(scales.r#type().as_ref(), &ArrayType::new_static(DataType::F8E8M0FNU, [3, 2]));
    }

    #[test]
    fn test_mxfp8_dequantize() {
        let context = TestContext::new();
        let elements = matrix(&context, DataType::F8E4M3FN, [3, 64]);
        let scales = matrix(&context, DataType::F8E8M0FNU, [3, 2]);
        let output = mxfp8_dequantize(&elements, &scales).unwrap();
        assert_eq!(output.r#type().as_ref(), &ArrayType::new_static(DataType::BF16, [3, 64]));
    }
}
