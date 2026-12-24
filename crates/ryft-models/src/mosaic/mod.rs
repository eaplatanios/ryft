//! A grouped `NVFP4` projection and its reverse mode rule for Mosaic GPU.

use ryft_core::{
    ArrayType, CompositeCallContext, ConvertElementType, DataType, DefaultJvp, Dot, DotDimensionNumbers, ExplicitVjp, ProgramError, ProjectedComposite,
    ProjectedValue, Reshape, Transpose, Typed, Value, ValueProjection, composite,
};
use ryft_kernels::KernelCallContext;
use ryft_macros::kernel;
use ryft_mosaic::kernels::gpu::{GpuOperation, nvfp4_dequantize};
use ryft_xla::{ArrayTracer, Constant, Operation, Tracer, Type};

use crate::experts::Nvfp4ExpertKernel;
use crate::mosaic::forward::{SIZE, pack, project};

mod forward;

type Inputs = (Tracer, Tracer);
type Backward = ExplicitVjp<Inputs, Tracer, [Tracer; 6]>;

/// Mosaic GPU implementation of [grouped `NVFP4` projections](crate::Nvfp4ExpertProjector::with_grouped_kernel)
/// for [projected XLA tracers](ryft_xla::ArrayTracer). Use the portable projector for eager arrays.
///
/// The kernels support 64 or 128 input channels, 128 output channels and 128 or 256 tokens. Both traced inputs
/// must have unsharded device types with no explicit layout or manual variation. Other valid traced shapes and
/// layouts use the portable rule. Once selected, kernel errors propagate to the caller.
///
/// The backward pass decodes the packed inputs into two `bf16` arrays, one per operand, before computing both
/// gradient products in `f32`. Use [`differentiate_in_parent_at`](ryft_core::differentiate_in_parent_at) so the
/// pullback can call the decoder in the enclosing XLA context.
///
/// For a B200, [bind](ryft_xla::CompilationOptions::with_kernel_compiler_binding) the Mosaic GPU compiler to
/// the XLA compilation with [`GpuOperation` extensions](ryft_xla::KernelCompilerBinding::new_with_extensions),
/// 192 threads per block, 227 KiB of available shared memory and [`Mma::Tmem`](ryft_mosaic::kernels::gpu::Mma::Tmem).
/// A verification budget of `128 * experts` grid points covers every launch, including the decoder.
///
/// The [grouped projection example][example] selects a schedule explicitly and traces the projection and its
/// gradients without a GPU. To [compare schedules on a device](ryft_xla::KernelTuner::prepare_contract), stage
/// each candidate in a separate [`KernelRegion`](ryft_xla::KernelRegion::new) with the compiler binding. Use
/// the portable projector as the reference.
///
/// [example]: https://docs.rs/crate/ryft/latest/source/examples/kernels/grouped.rs
pub struct MosaicNvfp4ExpertKernel<const COLUMNS: usize> {
    /// The primal and the gradient rule share the same forward computation and layout.
    function: ProjectedComposite<ArrayType, Constant, Operation, Inputs, Tracer, DefaultJvp, Backward>,
}

impl<const COLUMNS: usize> MosaicNvfp4ExpertKernel<COLUMNS> {
    /// Uses `COLUMNS` output channels per block (32 or 128). Other widths select the portable projection.
    /// With `parallel_weight_packing`, multiple blocks pack each expert's weights after a reduction computes its
    /// maximum. Otherwise one block packs the whole matrix.
    pub fn new(parallel_weight_packing: bool) -> Self {
        let forward = move |(input, weights): (ArrayTracer, ArrayTracer)| {
            let packed = pack(&input, &weights, parallel_weight_packing)?;
            Ok((project::<COLUMNS, _>(&packed)?, packed))
        };
        let function = composite(move |inputs| Ok(forward(inputs)?.0)).with_vjp(forward, backward);
        Self { function }
    }
}

impl<const COLUMNS: usize, V> Nvfp4ExpertKernel<ProjectedValue<ArrayType, V>> for MosaicNvfp4ExpertKernel<COLUMNS>
where
    V: Value<Type = Type, Domain: CompositeCallContext<Constant = Constant, Operation = Operation>>
        + ValueProjection<ArrayType, Projected = ProjectedValue<ArrayType, V>>,
{
    fn project(
        &self,
        input: &ProjectedValue<ArrayType, V>,
        weights: &ProjectedValue<ArrayType, V>,
    ) -> Result<Option<ProjectedValue<ArrayType, V>>, ProgramError> {
        let Some(shape) = input.r#type().static_shape() else { return Ok(None) };
        let &[tokens, experts, width] = shape.dimensions() else { return Ok(None) };
        if !matches!(COLUMNS, 32 | 128)
            || !matches!(tokens, 128 | 256)
            || !matches!(width, 64 | 128)
            || experts == 0
            || input.r#type().as_ref() != &ArrayType::new_static(DataType::F32, [tokens, experts, width])
            || weights.r#type().as_ref() != &ArrayType::new_static(DataType::F32, [experts, SIZE, width])
        {
            return Ok(None);
        }

        // The flattened activation stack is at least as large as the weight stack.
        shape.element_count()?;
        self.function.call((input.clone(), weights.clone())).map(Some)
    }
}

/// Decodes the saved inputs once and computes `dX = G · W` and `dW = Gᵀ · X` batched over experts.
fn backward(
    packed: [ArrayTracer; 6],
    cotangent: ArrayTracer,
) -> Result<(ArrayTracer, ArrayTracer), ProgramError> {
    let shape = cotangent.r#type().static_dimensions().unwrap();
    let (tokens, experts) = (shape[0], shape[1]);
    let [input, blocks, rows, weights, scales, factors] = &packed;
    let definition = decode::definition(
        &input.r#type(),
        &blocks.r#type(),
        &rows.r#type(),
        &weights.r#type(),
        &scales.r#type(),
        &factors.r#type(),
    )
    .map_err(ProgramError::custom)?;
    let decoded = cotangent.value().domain().call_projected_kernel(&definition, &packed)?;
    let [input, weights] = decoded.as_slice() else { unreachable!() };
    let width = input.r#type().static_dimensions().unwrap()[1];

    let cotangent = cotangent.convert_element_type(DataType::BF16)?.transpose([1, 0, 2])?;
    let input_gradient = cotangent.dot_with_accumulation_type(
        &weights.reshape([experts, SIZE, width])?,
        &DotDimensionNumbers::new(vec![2], vec![1], vec![0], vec![0]),
        DataType::F32,
    )?;
    let weight_gradient = cotangent.dot_with_accumulation_type(
        &input.reshape([experts, tokens, width])?,
        &DotDimensionNumbers::new(vec![1], vec![1], vec![0], vec![0]),
        DataType::F32,
    )?;
    Ok((input_gradient.transpose([1, 0, 2])?, weight_gradient))
}

/// Decode one weight row and its share of activation rows. Each set of `SIZE` blocks decodes one expert.
#[kernel(crate = "ryft_kernels", extension = GpuOperation, grid(row = right.shape()[0]))]
fn decode(
    #[input(data_type = U8, rank = 2, block = [left.shape()[0] / right.shape()[0], left.shape()[1]], index = [row, 0])]
    left: &Array,
    #[input(
        data_type = F8E4M3FN, rank = 2,
        block = [left.shape()[0] / right.shape()[0], left_scales.shape()[1]], index = [row, 0],
    )]
    left_scales: &Array,
    #[input(data_type = F32, rank = 2, block = [left.shape()[0] / right.shape()[0], 1], index = [row, 0])]
    left_outer: &Array,
    #[input(data_type = U8, rank = 2, block = [1, right.shape()[1]], index = [row, 0])] right: &Array,
    #[input(data_type = F8E4M3FN, rank = 2, block = [1, right_scales.shape()[1]], index = [row, 0])]
    right_scales: &Array,
    #[input(data_type = F32, rank = 2, block = [1, 1], index = [row / SIZE, 0])] right_outer: &Array,
    #[output(
        data_type = BF16, shape = [left.shape()[0], left.shape()[1] * 2],
        block = [left.shape()[0] / right.shape()[0], left.shape()[1] * 2], index = [row, 0],
    )]
    activations: &mut Array,
    #[output(
        data_type = BF16, shape = [right.shape()[0], right.shape()[1] * 2],
        block = [1, right.shape()[1] * 2], index = [row, 0],
    )]
    weights: &mut Array,
) {
    activations.store(nvfp4_dequantize(left.load(), left_scales.load(), left_outer.load()));
    weights.store(nvfp4_dequantize(right.load(), right_scales.load(), right_outer.load()));
}

#[cfg(test)]
mod tests {
    use std::error::Error;

    use ryft_core::{ProjectedContext, differentiate_in_parent_at};
    use ryft_xla::{Session, trace_with_context};

    use crate::experts::{ExpertProjector, Nvfp4ExpertProjector};

    use super::*;

    fn projection_residuals<const COLUMNS: usize>(
        tokens: usize,
        experts: usize,
        width: usize,
        parallel: bool,
    ) -> Result<Vec<Type>, Box<dyn Error>> {
        let projector = Nvfp4ExpertProjector::<ProjectedContext<Session, ArrayType>>::new(1, DataType::F32)?
            .with_grouped_kernel(MosaicNvfp4ExpertKernel::<COLUMNS>::new(parallel));
        let input_type = ArrayType::new_static(DataType::F32, [tokens, experts, width]);
        let weight_type = ArrayType::new_static(DataType::F32, [experts, 128, width]);
        let output_type = ArrayType::new_static(DataType::F32, [tokens, experts, 128]);

        let mut saved = Vec::new();
        trace_with_context(
            |_, (input, weights, seed)| {
                let (output, pullback) = differentiate_in_parent_at((input, weights))
                    .vjp(|(input, weights)| projector.project_grouped(0, &input, &weights))?;
                saved.extend(pullback.inner().residuals().iter().map(|value| value.r#type().into_owned()));

                let (input_gradient, weight_gradient) = pullback.apply_materialized(seed)?;
                assert_eq!(output.r#type().as_ref(), &output_type);
                assert_eq!(input_gradient.r#type().as_ref(), &input_type);
                assert_eq!(weight_gradient.r#type().as_ref(), &weight_type);
                Ok((output, input_gradient, weight_gradient))
            },
            (input_type.clone(), weight_type.clone(), output_type.clone()),
        )?;
        Ok(saved)
    }

    #[test]
    fn test_mosaic_nvfp4_expert_kernel_new() -> Result<(), Box<dyn Error>> {
        // The reduced Inkling 2 down projection has 64 inputs and 128 outputs.
        let full = projection_residuals::<128>(128, 16, 64, false)?;
        assert_eq!(full[0], Type::Array(ArrayType::new_static(DataType::U8, [16 * 128, 32])));

        // A partial tile retains the portable projection's logical elements.
        let partial = projection_residuals::<128>(127, 16, 64, false)?;
        assert_eq!(partial[0], Type::Array(ArrayType::new_static(DataType::F4E2M1FN, [16, 127, 64])));
        Ok(())
    }

    #[test]
    fn test_mosaic_nvfp4_expert_kernel_project() -> Result<(), Box<dyn Error>> {
        // Each activation row has its own outer scale. An expert's weight rows share one.
        let saved = projection_residuals::<32>(256, 16, 128, true)?;
        assert_eq!(
            saved,
            [
                ArrayType::new_static(DataType::U8, [16 * 256, 64]),
                ArrayType::new_static(DataType::F8E4M3FN, [16 * 256, 8]),
                ArrayType::new_static(DataType::F32, [16 * 256, 1]),
                ArrayType::new_static(DataType::U8, [16 * 128, 64]),
                ArrayType::new_static(DataType::F8E4M3FN, [16 * 128, 8]),
                ArrayType::new_static(DataType::F32, [16, 1]),
            ]
            .map(Type::from)
        );
        Ok(())
    }
}
