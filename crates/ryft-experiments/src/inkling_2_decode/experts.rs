//! Single-token `BF16` projections of selected experts. Routes remain device inputs and the full stack of weights stays
//! in its original row-major layout. Each program produces a disjoint tile of one expert's output. It never writes the
//! weights or allocates storage for a gathered matrix.

use ryft_core::{
    ArrayElement, ArrayType, ConvertElementType, DataType, Memory, ProgramError, Reshape, Transpose, TypeError, Typed,
    bf16,
};
use ryft_cuda::kernels::cutile::Target;
use ryft_kernels::{KernelCallContext, KernelDefinition, KernelError};
use ryft_macros::kernel;
use ryft_models::{ExpertProjection, ExpertProjector, FloatingExpertProjector, Inkling2Configuration};
use ryft_xla::ArrayCompilationTracer;

/// Four rows let Mini gate and up issue four consecutive loads per warp thread with a small register footprint.
const MINI_ROWS: usize = 4;

/// A single Mini down row keeps the three unrolled reductions cheap to compile at each call site.
const DOWN_ROWS: usize = 1;

/// The original number of output rows per block for the other profiles.
const DEFAULT_ROWS: usize = 8;

/// Output rows per block of the matrix products that contract Mini gate and up on `sm_100`.
const DOT_ROWS: usize = 32;

/// Columns contracted by each of those matrix products. The products are added in column order in `F32`, so this extent
/// is part of the reduction order that the kernel reproduces.
const DOT_DEPTH: usize = 256;

/// Number of partial sums combined by one warp reduction.
const PARTIAL_SUMS: usize = 32;

/// Other shapes retain the original tile width.
const DEFAULT_DEPTH: usize = 128;

/// cuTile accepts signed 32-bit element counts, extents and strides.
const MAX_ELEMENTS: usize = i32::MAX as usize;

/// Directly contracts the selected gate and up projections during one-token decoding. Optionally also contracts the
/// selected down projections, which receive a different activation vector for each slot. The caller supplies the
/// model's sorted `I32` routes and dense `BF16` operands. Both standalone projections accumulate in `F32` and return
/// `BF16`. The profiled down kernels round each product to `BF16` before summing and expose the `F32` sum to XLA so it
/// can simplify the final conversion as in the ordinary step.
///
/// The target selects the profiled reduction order. On `sm_100` and `sm_121` the projector also passes the reduced
/// model's `F32` gate and up sums directly to the activation in [`ExpertProjector::project_routed`], matching the
/// ordinary decoder. Other shapes, devices or library algorithms may combine partial sums differently.
///
/// Use this projector with the [cuTile compiler binding](super::binding) on one CUDA device. Dense projections and the
/// optional ordinary down projection use [`FloatingExpertProjector`] at `BF16`. Select that projector directly for
/// other precisions, transformations, layouts and unsupported configurations.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct DirectExpertProjector {
    /// Computes projections outside the selected cuTile region.
    ordinary: FloatingExpertProjector,

    /// Whether the selected down projection also reads the resident stack directly.
    grouped: bool,

    /// CUDA target whose measured reduction order and activation precision the kernels reproduce.
    target: Target,
}

impl DirectExpertProjector {
    /// Creates a projector that reads the gate and up matrices directly. Set `grouped` to also read the down matrices
    /// directly instead of gathering them for the ordinary grouped dot. Pass the [`target`](super::target) of the
    /// device that runs the step, which selects the profiled reduction order and activation precision. A target
    /// without a profile uses the DGX Spark reduction order and rounds the gate and up sums to `BF16` before the
    /// activation.
    pub fn new(grouped: bool, target: Target) -> Self {
        Self { ordinary: FloatingExpertProjector::new(DataType::BF16), grouped, target }
    }

    /// Whether the configured one-token step has the batch size, precision and dimensions of both direct
    /// projections. Actual operand layouts and adapter availability are checked separately during compilation.
    pub fn supports(configuration: &Inkling2Configuration, batch_size: usize) -> bool {
        let experts = configuration.expert_count();
        let selected = configuration.experts_per_token();
        let hidden = configuration.hidden_size();
        let width = configuration.expert_size();
        batch_size == 1
            && configuration.compute_type() == DataType::BF16
            && width.checked_mul(2).is_some_and(|outputs| fits(experts, selected, outputs, hidden))
            && fits(experts, selected, hidden, width)
    }
}

impl ExpertProjector<ArrayCompilationTracer> for DirectExpertProjector {
    fn project_shared(
        &self,
        layer: usize,
        input: &ArrayCompilationTracer,
        weights: &ArrayCompilationTracer,
    ) -> Result<ArrayCompilationTracer, ProgramError> {
        self.ordinary.project_shared(layer, input, weights)
    }

    fn project_grouped(
        &self,
        layer: usize,
        input: &ArrayCompilationTracer,
        weights: &ArrayCompilationTracer,
    ) -> Result<ArrayCompilationTracer, ProgramError> {
        self.ordinary.project_grouped(layer, input, weights)
    }

    fn project_selected_shared(
        &self,
        layer: usize,
        input: &ArrayCompilationTracer,
        weights: &ArrayCompilationTracer,
        indices: &ArrayCompilationTracer,
    ) -> Result<ArrayCompilationTracer, ProgramError> {
        let _ = layer;
        stage(input, weights, indices, false, self.target)?
            .convert_element_type(DataType::BF16)?
            .transpose([1, 0, 2])
    }

    fn project_selected_grouped(
        &self,
        layer: usize,
        input: &ArrayCompilationTracer,
        weights: &ArrayCompilationTracer,
        indices: &ArrayCompilationTracer,
    ) -> Result<ArrayCompilationTracer, ProgramError> {
        if self.grouped {
            // Keep the conversion before the singleton transpose. XLA can then simplify it together with the expert
            // sum as it does for the ordinary grouped dot.
            stage(input, weights, indices, true, self.target)?
                .convert_element_type(DataType::BF16)?
                .transpose([1, 0, 2])
        } else {
            self.ordinary.project_selected_grouped(layer, input, weights, indices)
        }
    }

    fn project_routed(
        &self,
        visit: (usize, usize),
        input: &ArrayCompilationTracer,
        indices: &ArrayCompilationTracer,
        routing: &ArrayCompilationTracer,
        active: Option<&ArrayCompilationTracer>,
        projections: [ExpertProjection<'_, ArrayCompilationTracer>; 2],
        activate: &dyn Fn(
            &ArrayCompilationTracer,
            &ArrayCompilationTracer,
        ) -> Result<ArrayCompilationTracer, ProgramError>,
    ) -> Result<ArrayCompilationTracer, ProgramError> {
        Routed(*self).project_routed(visit, input, indices, routing, active, projections, activate)
    }
}

/// A [`DirectExpertProjector`] inside [`ExpertProjector::project_routed`], whose default implementation supplies the
/// ordinary routing checks, activation and expert sum. Only the activation consumes the shared kernel's sum, so this
/// projector returns it unrounded. The reduced decoder slices its gate and up channels in `F32`, and rounding them as
/// in the standalone call would change the activation and later routing.
struct Routed(DirectExpertProjector);

impl ExpertProjector<ArrayCompilationTracer> for Routed {
    fn project_selected_shared(
        &self,
        layer: usize,
        input: &ArrayCompilationTracer,
        weights: &ArrayCompilationTracer,
        indices: &ArrayCompilationTracer,
    ) -> Result<ArrayCompilationTracer, ProgramError> {
        let _ = layer;
        stage(input, weights, indices, false, self.0.target)?.transpose([1, 0, 2])
    }

    fn project_selected_grouped(
        &self,
        layer: usize,
        input: &ArrayCompilationTracer,
        weights: &ArrayCompilationTracer,
        indices: &ArrayCompilationTracer,
    ) -> Result<ArrayCompilationTracer, ProgramError> {
        self.0.project_selected_grouped(layer, input, weights, indices)
    }
}

/// All other operands and the launch count are bounded by the size of the complete expert stack.
fn fits(experts: usize, selected: usize, outputs: usize, depth: usize) -> bool {
    selected > 0
        && selected <= experts
        && outputs > 0
        && depth > 0
        && experts
            .checked_mul(outputs)
            .and_then(|size| size.checked_mul(depth))
            .is_some_and(|size| size <= MAX_ELEMENTS)
}

/// Checks the model boundary before removing the single token axis of a grouped input.
fn validate(
    input: &ArrayType,
    weights: &ArrayType,
    indices: &ArrayType,
    grouped: bool,
) -> Result<[usize; 2], ProgramError> {
    let invalid = || TypeError::invalid("expected a static single-token BF16 projection with I32 expert indices");
    let dimensions = weights.static_dimensions().ok_or_else(invalid)?;
    let routes = indices.static_dimensions().ok_or_else(invalid)?;
    let (&[experts, outputs, depth], &[selected]) = (dimensions.as_slice(), routes.as_slice()) else {
        return Err(invalid().into());
    };
    let expected = if grouped { vec![1, selected, depth] } else { vec![1, depth] };
    if input.static_dimensions() != Some(expected)
        || input.data_type() != DataType::BF16
        || weights.data_type() != DataType::BF16
        || indices.data_type() != DataType::I32
    {
        return Err(invalid().into());
    }
    if !fits(experts, selected, outputs, depth) {
        return Err(TypeError::invalid("unsupported direct expert projection dimensions").into());
    }
    if [input, weights, indices]
        .iter()
        .any(|array| array.memory() != Memory::Device || !array.has_contiguous_row_major_layout())
    {
        return Err(TypeError::invalid("direct expert projection requires dense row-major device arrays").into());
    }
    Ok([selected, depth])
}

/// Returns the kernel result in `[expert, token, row]` order. The consumer determines where to round the sum.
fn stage(
    input: &ArrayCompilationTracer,
    weights: &ArrayCompilationTracer,
    indices: &ArrayCompilationTracer,
    grouped: bool,
    target: Target,
) -> Result<ArrayCompilationTracer, ProgramError> {
    let shape = validate(&input.r#type(), &weights.r#type(), &indices.r#type(), grouped)?;
    let input = if grouped { input.reshape(shape)? } else { input.clone() };
    let definition = definition(&input.r#type(), &weights.r#type(), &indices.r#type(), grouped, target)
        .map_err(ProgramError::custom)?;
    let inputs = [input, weights.clone(), indices.clone()];
    let outputs = inputs[0].value().context().call_projected_kernel(&definition, &inputs)?;
    let [output] = <[_; 1]>::try_from(outputs)
        .map_err(|_| ProgramError::MalformedProgram("expected one projection output".to_owned()))?;
    Ok(output)
}

/// Match XLA's contraction for each profiled shape. Both profiled devices retain the reduced gate and up sum in `F32`
/// for the activation. On `sm_100`, Mini gate and up uses a matrix product and each partial sum of reduced down adds
/// two products. On `sm_121` the corresponding kernels use interleaved partial sums and four products per partial sum.
/// Other targets use the `sm_121` kernels and round the reduced gate and up sum to `BF16`.
fn definition(
    input: &ArrayType,
    weights: &ArrayType,
    indices: &ArrayType,
    grouped: bool,
    target: Target,
) -> Result<KernelDefinition, KernelError> {
    let capability = target.compute_capability();
    let sm_100 = capability == (10, 0);
    let f32_activation = matches!(capability, (10, 0) | (12, 1));

    let define = match (grouped, indices.static_dimensions().as_deref(), weights.static_dimensions().as_deref()) {
        (false, Some([2]), Some([_, 64, 32])) => project::definition::<bf16, DEFAULT_ROWS, 64, 1, 1>,
        (false, Some([8]), Some([_, 128, 128])) if f32_activation => {
            project::definition::<f32, DEFAULT_ROWS, 128, 1, 1>
        }
        (false, Some([8]), Some([_, 128, 128])) => project::definition::<bf16, DEFAULT_ROWS, 128, 1, 1>,
        (false, Some([8]), Some([_, 2304, 2304])) if sm_100 => project_dot::definition::<DOT_ROWS, DOT_DEPTH>,
        (false, Some([8]), Some([_, 2304, 2304])) => project::definition::<bf16, MINI_ROWS, PARTIAL_SUMS, 4, 0>,
        (true, Some([2]), Some([_, 32, 32])) => project::definition::<f32, DEFAULT_ROWS, 32, 1, 1>,
        (true, Some([8]), Some([_, 128, 64])) if sm_100 => project::definition::<f32, DEFAULT_ROWS, 64, 1, 1>,
        (true, Some([8]), Some([_, 128, 64])) => project::definition::<f32, DEFAULT_ROWS, 128, 1, 1>,
        (true, Some([8]), Some([_, 2304, 1152])) => project::definition::<f32, DOWN_ROWS, 128, 3, 3>,
        _ => project::definition::<bf16, DEFAULT_ROWS, DEFAULT_DEPTH, 1, 0>,
    };
    define(input, weights, indices)
}

/// Contracts the shared activation with `ROWS` rows of the selected expert as matrix products over `DEPTH` columns at
/// a time, accumulated in `F32`. Pad the single activation to a full tensor core tile. The masked store keeps only the
/// first row, rounded once to `BF16` after the entire contraction.
#[kernel(
    crate = "ryft_kernels",
    grid(slot = indices.shape()[0], tile = weights.shape()[1].div_ceil(ROWS)),
    requires = indices.shape()[0] > 0 && weights.shape()[0] > 0 && weights.shape()[0] <= MAX_ELEMENTS
        && weights.shape()[1] > 0 && weights.shape()[2] > 0 && input.shape()[1] == weights.shape()[2]
        && input.shape()[0] == 1,
)]
fn project_dot<const ROWS: usize, const DEPTH: usize>(
    #[input(data_type = BF16, rank = 2)] input: &Array,
    #[input(data_type = BF16, rank = 3)] weights: &Array,
    #[input(data_type = I32, rank = 1, block = [1], index = [slot])] indices: &Array,
    #[output(
        data_type = BF16,
        shape = [indices.shape()[0], 1, weights.shape()[1]],
        block = [1, 16, ROWS],
        index = [slot, 0, tile],
        boundary = masked,
    )]
    output: &mut Array,
) {
    let route = indices.load().reshape([]);
    let expert = route.maximum(0i32).minimum(scalar::<i32>(weights.shape()[0] - 1)) as u32;
    let vectors = input.tiles([16, DEPTH]).pad(0.0);
    let matrices = weights.tiles([1, ROWS, DEPTH]).pad(0.0);
    let mut result = zeros::<f32>([16, ROWS]);
    for part in 0..weights.shape()[2].div_ceil(DEPTH) {
        let vector = vectors.load([0u32, part as u32]);
        let matrix = matrices.load([expert, tile as u32, part as u32]).reshape([ROWS, DEPTH]);
        result += vector.dot::<f32>(matrix.transpose([1, 0]));
    }
    output.store(result.reshape([1, 16, ROWS]) as bf16);
}

/// Each block covers `ROWS` rows and loads `UNROLL` tiles of `DEPTH` columns per iteration. A non-zero `WARPS`
/// reproduces the corresponding XLA reduction of `BF16` products. It describes the logical addition order only. cuTile
/// determines the physical thread mapping. With zero warps the contraction accumulates full-precision products in
/// interleaved partial sums. The route selects the matrix, while the slot selects the activation when the vectors are
/// grouped. Clip signed indices before converting to unsigned tile coordinates to match the ordinary gather.
#[kernel(
    crate = "ryft_kernels",
    inline_helpers(reduce_partial_sums),
    grid(slot = indices.shape()[0], tile = weights.shape()[1].div_ceil(ROWS)),
    requires = indices.shape()[0] > 0 && weights.shape()[0] > 0 && weights.shape()[0] <= MAX_ELEMENTS
        && weights.shape()[1] > 0 && weights.shape()[2] > 0 && input.shape()[1] == weights.shape()[2]
        && (input.shape()[0] == 1 || input.shape()[0] == indices.shape()[0])
        && (WARPS == 0 || ((WARPS == 1 || WARPS == 3) && DEPTH % PARTIAL_SUMS == 0
            && weights.shape()[2] <= DEPTH * WARPS * UNROLL)),
)]
fn project<T: ArrayElement, const ROWS: usize, const DEPTH: usize, const UNROLL: usize, const WARPS: usize>(
    #[input(data_type = BF16, rank = 2)] input: &Array,
    #[input(data_type = BF16, rank = 3)] weights: &Array,
    #[input(data_type = I32, rank = 1, block = [1], index = [slot])] indices: &Array,
    #[output(
        data_type = T,
        shape = [indices.shape()[0], 1, weights.shape()[1]],
        block = [1, 1, ROWS],
        index = [slot, 0, tile],
        boundary = masked,
    )]
    output: &mut Array,
) {
    let route = indices.load().reshape([]);
    let expert = route.maximum(0i32).minimum(scalar::<i32>(weights.shape()[0] - 1)) as u32;
    let mut row = 0u32;
    #[specialize]
    if input.shape()[0] > 1 {
        row = slot as u32;
    }
    let vectors = input.tiles([1, DEPTH]).pad(0.0);
    let matrices = weights.tiles([1, ROWS, DEPTH]).pad(0.0);
    #[specialize]
    let sum = if WARPS == 0 {
        let mut partials = zeros::<f32>([ROWS, DEPTH]);
        for group in 0..weights.shape()[2].div_ceil(DEPTH * UNROLL) {
            #[unroll]
            for offset in 0..UNROLL {
                let part = (group as u32) * scalar::<u32>(UNROLL) + scalar::<u32>(offset);
                let vector = vectors.load([row, part]) as f32;
                let matrix = matrices.load([expert, tile as u32, part]).reshape([ROWS, DEPTH]) as f32;
                partials += matrix * vector;
            }
        }
        #[specialize]
        let reduced = if DEPTH == PARTIAL_SUMS { reduce_partial_sums::<ROWS>(partials) } else { partials.sum([1]) };
        reduced
    } else {
        let mut result = zeros::<f32>([ROWS]);
        // XLA's final shuffle adds warp 2 into warp 0 before warp 1. A single warp needs no exchange.
        #[unroll]
        for group in 0..WARPS {
            let mut partials = zeros::<f32>([ROWS, PARTIAL_SUMS]);
            #[unroll]
            for step in 0..UNROLL {
                let part = scalar::<u32>(step * WARPS + (2 * group) % WARPS);
                let vector = vectors.load([row, part]) as f32;
                let matrix = matrices.load([expert, tile as u32, part]).reshape([ROWS, DEPTH]) as f32;
                // Round products before adding adjacent elements from left to right. Each selection
                // leaves one term per partial sum, preventing reassociation of the non-zero terms.
                let products = (((matrix * vector) as bf16) as f32).reshape([ROWS, PARTIAL_SUMS, DEPTH / PARTIAL_SUMS]);
                let offsets = iota_nd::<i32>([ROWS, PARTIAL_SUMS, DEPTH / PARTIAL_SUMS], 2);
                #[unroll]
                for element in 0..DEPTH / PARTIAL_SUMS {
                    partials += select(offsets == scalar::<i32>(element), products, 0.0).sum([2]);
                }
            }
            result += reduce_partial_sums::<ROWS>(partials);
        }
        result
    };
    output.store(sum.reshape([1, 1, ROWS]) as T);
}

/// Pair partial sums at distances 16, 8, 4, 2 and 1. Each two-element reduction fixes one `F32` addition.
#[kernel(inline, crate = "ryft_kernels")]
fn reduce_partial_sums<const ROWS: usize>(partials: &Array) -> Array {
    let a = partials.reshape([ROWS, 2, 16]).sum([1]);
    let b = a.reshape([ROWS, 2, 8]).sum([1]);
    let c = b.reshape([ROWS, 2, 4]).sum([1]);
    let d = c.reshape([ROWS, 2, 2]).sum([1]);
    d.sum([1])
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use pretty_assertions::assert_eq;
    use ryft_core::{
        Array, ArrayIrType, ArrayType, ConvertElementType, DataType, Device, DeviceMesh, EffectClass, EffectClasses,
        Layout, LogicalMesh, Memory, Reshape, Slice, TiledLayout, Transpose, TypeError, Typed, bf16,
    };
    use ryft_cuda::kernels::cutile::{Compiler, Options, Target};
    use ryft_kernels::{KernelCompilationError, KernelCompiler, KernelSchedule};
    use ryft_models::{ExpertProjection, ExpertProjector, FloatingExpertProjector, Inkling2Configuration};
    use ryft_xla::{ArrayCompilationTracer, CompilationOptions, StagedFunction, stage};

    use super::{
        DEFAULT_ROWS, DOWN_ROWS, DirectExpertProjector, MAX_ELEMENTS, MINI_ROWS, PARTIAL_SUMS, definition, fits,
        project, project_dot, validate,
    };

    fn staged(projector: &dyn ExpertProjector<ArrayCompilationTracer>, grouped: bool, selected: bool) -> String {
        let mesh = DeviceMesh::new(LogicalMesh::single_device(), vec![Device::new(0, 0)]).unwrap();
        let slots = if selected { 3 } else { 4 };
        let dimensions = if grouped { vec![1, slots, 131] } else { vec![1, 131] };
        let input = ArrayType::new_static(DataType::BF16, dimensions);
        let weights = ArrayType::new_static(DataType::BF16, [4, 9, 131]);
        let indices = ArrayType::new_static(DataType::I32, [3]);
        let staged: StagedFunction<(ArrayType, ArrayType, ArrayType), ArrayType> = stage(
            |(input, weights, indices)| {
                match (grouped, selected) {
                    (false, false) => projector.project_shared(0, &input, &weights),
                    (true, false) => projector.project_grouped(0, &input, &weights),
                    (false, true) => projector.project_selected_shared(0, &input, &weights, &indices),
                    (true, true) => projector.project_selected_grouped(0, &input, &weights, &indices),
                }
                .unwrap()
            },
            (input, weights, indices),
            CompilationOptions::new(mesh),
        )
        .unwrap();
        let program = staged.source_program().program();
        let expected = ArrayType::new_static(DataType::BF16, [1, slots, 9]);
        assert_eq!(program.entry_region_ref().output_types(), vec![ArrayIrType::Array(expected)]);
        program.to_string()
    }

    #[test]
    fn test_direct_expert_projector_new() {
        let target = Target::new(10, 0).unwrap();
        for grouped in [false, true] {
            let projector = DirectExpertProjector::new(grouped, target);
            assert_eq!(projector.ordinary.compute_type(), DataType::BF16);
            assert_eq!(projector.grouped, grouped);
            assert_eq!(projector.target, target);
        }
    }

    #[test]
    fn test_direct_expert_projector_supports() {
        for configuration in [Inkling2Configuration::mini(), Inkling2Configuration::reduced()] {
            assert!(DirectExpertProjector::supports(&configuration, 1));
            assert!(!DirectExpertProjector::supports(&configuration, 2));
            assert!(!DirectExpertProjector::supports(&configuration.with_compute_type(DataType::F32).unwrap(), 1));
        }
        assert!(fits(1, 1, 1, MAX_ELEMENTS));
        assert!(!fits(1, 1, 1, MAX_ELEMENTS + 1));
        assert!(!fits(128, 8, usize::MAX, 1));
        assert!(!fits(1, 2, 1, 1));
        assert!(!fits(1, 0, 1, 1));
    }

    #[test]
    fn test_direct_expert_projector_staging() {
        let ordinary = FloatingExpertProjector::new(DataType::BF16);
        let target = Target::new(12, 1).unwrap();
        let shared = DirectExpertProjector::new(false, target);
        let both = DirectExpertProjector::new(true, target);
        for grouped in [false, true] {
            assert_eq!(staged(&both, grouped, false), staged(&ordinary, grouped, false));
        }
        assert_eq!(staged(&shared, true, true), staged(&ordinary, true, true));
        assert_eq!(staged(&both, false, true), staged(&shared, false, true));
        assert_ne!(staged(&shared, false, true), staged(&ordinary, false, true));
        assert_ne!(staged(&both, true, true), staged(&ordinary, true, true));
    }

    #[test]
    fn test_direct_expert_projector_project_routed() {
        let mesh = DeviceMesh::new(LogicalMesh::single_device(), vec![Device::new(0, 0)]).unwrap();
        let input = ArrayType::new_static(DataType::BF16, [1, 128]);
        let indices = ArrayType::new_static(DataType::I32, [8]);
        let routing = ArrayType::new_static(DataType::F32, [1, 8]);
        let gate_up = ArrayType::new_static(DataType::BF16, [16, 128, 128]);
        let down = ArrayType::new_static(DataType::BF16, [16, 128, 64]);

        let projector = DirectExpertProjector::new(true, Target::new(10, 0).unwrap());
        let staged = stage::<_, ArrayType, _>(
            |(input, indices, routing, gate_up, down)| {
                let standalone = projector.project_selected_shared(0, &input, &gate_up, &indices).unwrap();
                assert_eq!(standalone.r#type().data_type(), DataType::BF16);

                let projections = [ExpertProjection::Floating(&gate_up), ExpertProjection::Floating(&down)];
                let activate = |output: &ArrayCompilationTracer, _: &ArrayCompilationTracer| {
                    assert_eq!(output.r#type().data_type(), DataType::F32);
                    output.slice_axis(1, 0, 128, 2)?.convert_element_type(DataType::BF16)
                };
                let indices = indices.reshape([1, 8]).unwrap();
                projector.project_routed((0, 0), &input, &indices, &routing, None, projections, &activate).unwrap()
            },
            (input.clone(), indices, routing, gate_up, down),
            CompilationOptions::new(mesh),
        )
        .unwrap();
        assert_eq!(
            staged.source_program().program().entry_region_ref().output_types(),
            vec![ArrayIrType::Array(input)]
        );
    }

    #[test]
    fn test_validate() {
        let weights = ArrayType::new_static(DataType::BF16, [4, 9, 131]);
        let indices = ArrayType::new_static(DataType::I32, [3]);
        let shared = ArrayType::new_static(DataType::BF16, [1, 131]);
        let grouped = ArrayType::new_static(DataType::BF16, [1, 3, 131]);
        assert_eq!(validate(&shared, &weights, &indices, false), Ok([3, 131]));
        assert_eq!(validate(&grouped, &weights, &indices, true), Ok([3, 131]));
        let invalid =
            Err(TypeError::invalid("expected a static single-token BF16 projection with I32 expert indices").into());
        assert_eq!(validate(&shared, &weights, &indices, true), invalid);
        assert_eq!(validate(&grouped, &weights, &indices, false), invalid);
        assert_eq!(validate(&shared, &weights, &indices.clone().with_data_type(DataType::U32), false), invalid);
        assert_eq!(validate(&shared, &weights.clone().with_data_type(DataType::F32), &indices, false), invalid);
        for shape in [[1, 2, 131], [1, 3, 130], [2, 3, 131]] {
            let input = ArrayType::new_static(DataType::BF16, shape);
            assert_eq!(validate(&input, &weights, &indices, true), invalid);
        }
        let empty = ArrayType::new_static(DataType::I32, [0]);
        assert_eq!(
            validate(&shared, &weights, &empty, false),
            Err(TypeError::invalid("unsupported direct expert projection dimensions").into())
        );
        let layout = Err(TypeError::invalid("direct expert projection requires dense row-major device arrays").into());
        let host = indices.clone().with_memory(Memory::Host { pinned: true });
        let transposed = weights.clone().with_layout(Layout::Tiled(TiledLayout::new(vec![1, 2, 0], vec![])));
        assert_eq!(validate(&shared, &weights, &host, false), layout);
        assert_eq!(validate(&shared, &transposed, &indices, false), layout);
    }

    #[test]
    fn test_definition_small_projections() {
        let spark = Target::new(12, 1).unwrap();
        let b200 = Target::new(10, 0).unwrap();
        let unprofiled = Target::new(9, 0).unwrap();
        for (grouped, selected, rows, depth, target, output) in [
            (false, 2, 64, 32, spark, DataType::BF16),
            (false, 8, 128, 128, unprofiled, DataType::BF16),
            (false, 8, 128, 128, spark, DataType::F32),
            (false, 8, 128, 128, b200, DataType::F32),
            (true, 2, 32, 32, spark, DataType::F32),
            (true, 8, 128, 64, spark, DataType::F32),
            (true, 8, 128, 64, b200, DataType::F32),
        ] {
            // The product in column 3 rounds to 130/128 in `BF16`. Accumulating the exact product instead would leave a
            // residual of 1/16384. The next two rows distinguish adjacent additions. The fourth sum must stay in
            // `F32` until the model decides whether to round it to `BF16`.
            let mut vector = vec![bf16::ONE; depth];
            vector[3] = bf16::from_f32(129.0 / 128.0);
            let count = if grouped { selected } else { 1 };
            let input = Array::matrix(count, depth, vector.repeat(count)).unwrap();
            let mut values = vec![bf16::ZERO; selected * rows * depth];
            values[0] = bf16::from_f32(-130.0 / 128.0);
            values[3] = bf16::from_f32(129.0 / 128.0);
            let large = bf16::from_f32(1_073_741_824.0);
            values[depth..depth + 3].copy_from_slice(&[large, -large, bf16::ONE]);
            values[2 * depth..2 * depth + 3].copy_from_slice(&[large, bf16::ONE, -large]);
            values[3 * depth..3 * depth + 2].copy_from_slice(&[bf16::ONE, bf16::from_f32(1.0 / 256.0)]);

            // In reduced down, columns 0 and 2 cancel within one partial sum of four products. With two products per
            // partial sum, column 4 joins column 0 first and loses the unit.
            values[4 * depth] = large;
            values[4 * depth + 2] = -large;
            values[4 * depth + 4] = bf16::ONE;

            let weights =
                Array::from_elements(ArrayType::new_static(DataType::BF16, [selected, rows, depth]), &values).unwrap();
            let indices = Array::vector(vec![0i32; selected]).unwrap();
            let kernel = definition(&input.r#type(), &weights.r#type(), &indices.r#type(), grouped, target).unwrap();
            let actual = kernel.interpret(vec![input, weights, indices], selected * rows / DEFAULT_ROWS).unwrap();

            // Tiny down adds columns 0 and 2 before 1. The other profiles add 0 and 1 first.
            let expected = if grouped && depth == 32 { [0.0, 0.0, 1.0] } else { [0.0, 1.0, 0.0] };
            let retained = output == DataType::F32;
            let values = if retained {
                actual[0].elements::<f32>().unwrap()
            } else {
                actual[0].elements::<bf16>().unwrap().into_iter().map(bf16::to_f32).collect()
            };
            for row in values.chunks_exact(rows) {
                assert_eq!(&row[..3], &expected);
                assert_eq!(row[3], if retained { 1.0 + 1.0 / 256.0 } else { 1.0 });
                if grouped && depth == 64 {
                    assert_eq!(row[4], if target == spark { 1.0 } else { 0.0 });
                }
            }
        }
    }

    #[test]
    fn test_project() {
        // Both contraction and output tiles have tails. Signed extremes and -1 distinguish clipping from
        // counting backwards. Repeated clipped routes must still use distinct grouped activation vectors.
        let indices = Array::vector(vec![i32::MIN, -1, 2, 4, i32::MAX]).unwrap();
        let weights = Array::from_elements(
            ArrayType::new_static(DataType::BF16, [5, 9, 131]),
            &(0..5 * 9 * 131).map(|i| bf16::from_f32((i % 23) as f32 - 11.0)).collect::<Vec<_>>(),
        )
        .unwrap();
        let ordinary = FloatingExpertProjector::new(DataType::BF16);
        let target = Target::new(12, 1).unwrap();
        for rows in [1, 5] {
            let elements = (0..rows * 131).map(|i| bf16::from_f32((i % 7) as f32 - 3.0)).collect::<Vec<_>>();
            let input = Array::from_elements(ArrayType::new_static(DataType::BF16, [rows, 131]), &elements).unwrap();
            let expected = if rows == 1 {
                ordinary.project_selected_shared(0, &input, &weights, &indices).unwrap()
            } else {
                let grouped =
                    Array::from_elements(ArrayType::new_static(DataType::BF16, [1, rows, 131]), &elements).unwrap();
                ordinary.project_selected_grouped(0, &grouped, &weights, &indices).unwrap()
            };
            let definition =
                definition(&input.r#type(), &weights.r#type(), &indices.r#type(), rows > 1, target).unwrap();
            let actual = definition.interpret(vec![input, weights.clone(), indices.clone()], 10).unwrap();
            assert_eq!(actual, vec![expected.transpose([1, 0, 2]).unwrap()]);
        }
    }

    #[test]
    fn test_project_shared_reduction_order() {
        // Adding one to either large term loses it in `F32`. It survives only if the two large terms meet before the
        // one. Exercise the accumulation within a partial sum and each pairing of partial sums.
        let depth = 2304;
        let input = Array::matrix(1, depth, vec![bf16::ONE; depth]).unwrap();
        let triples = [(0, 32, 2272), (0, 2272, 32), (0, 16, 8), (0, 8, 4), (0, 4, 2), (0, 2, 1), (0, 1, 16)];
        let mut values = vec![bf16::ZERO; triples.len() * depth];
        for (row, (positive, negative, one)) in triples.into_iter().enumerate() {
            values[row * depth + positive] = bf16::from_f32(1_073_741_824.0);
            values[row * depth + negative] = bf16::from_f32(-1_073_741_824.0);
            values[row * depth + one] = bf16::ONE;
        }
        let weights =
            Array::from_elements(ArrayType::new_static(DataType::BF16, [1, triples.len(), depth]), &values).unwrap();
        let indices = Array::vector(vec![0i32]).unwrap();
        let definition = project::definition::<bf16, MINI_ROWS, PARTIAL_SUMS, 4, 0>(
            &input.r#type(),
            &weights.r#type(),
            &indices.r#type(),
        )
        .unwrap();
        let actual = definition.interpret(vec![input, weights, indices], triples.len().div_ceil(MINI_ROWS)).unwrap();
        let values = actual[0].elements::<bf16>().unwrap().into_iter().map(bf16::to_f32).collect::<Vec<_>>();
        assert_eq!(values, [1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0]);
    }

    #[test]
    fn test_project_grouped_reduction_order() {
        // The unit survives when the large terms meet first. Exercise adjacent products, successive
        // visits to one partial sum, pairs of partial sums and the three warp totals, including the end of the row.
        let depth = 1152;
        let triples = [
            (1, 2, 3),
            (1, 3, 2),
            (0, 384, 768),
            (0, 768, 384),
            (0, 64, 32),
            (0, 4, 64),
            (0, 256, 128),
            (0, 128, 256),
            (127, 1151, 1023),
        ];
        let mut values = vec![bf16::ZERO; 2 * triples.len() * depth];
        for (row, (positive, negative, one)) in triples.into_iter().enumerate() {
            values[row * depth + positive] = bf16::from_f32(1_073_741_824.0);
            values[row * depth + negative] = bf16::from_f32(-1_073_741_824.0);
            values[row * depth + one] = bf16::ONE;
        }
        // Repeating the clipped route must still use the activation of the corresponding slot.
        let mut vectors = vec![bf16::ONE; 2 * depth];
        vectors[depth..].fill(bf16::from_f32(2.0));
        let input = Array::matrix(2, depth, vectors).unwrap();
        let weights =
            Array::from_elements(ArrayType::new_static(DataType::BF16, [2, triples.len(), depth]), &values).unwrap();
        let indices = Array::vector(vec![i32::MIN, -1]).unwrap();
        let kernel =
            project::definition::<f32, DOWN_ROWS, 128, 3, 3>(&input.r#type(), &weights.r#type(), &indices.r#type())
                .unwrap();
        let actual = kernel.interpret(vec![input, weights, indices], 2 * triples.len().div_ceil(DOWN_ROWS)).unwrap();
        let values = actual[0].elements::<f32>().unwrap();
        assert_eq!(&values[..triples.len()], &[1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0]);
        assert_eq!(&values[triples.len()..], &[2.0, 0.0, 2.0, 0.0, 2.0, 0.0, 2.0, 0.0, 2.0]);
    }

    #[test]
    fn test_project_rounds_once() {
        // Two half-ULPs in different depth tiles survive `F32` accumulation. The following two rows end at exact
        // midpoints and round to opposite neighbors with round-to-nearest, ties-to-even.
        let depth = PARTIAL_SUMS + 1;
        let input = Array::matrix(1, depth, vec![bf16::ONE; depth]).unwrap();
        let mut values = vec![bf16::ZERO; 3 * depth];
        for row in 0..3 {
            values[row * depth] = bf16::ONE;
            values[row * depth + PARTIAL_SUMS] = bf16::from_f32(1.0 / 256.0);
        }
        values[1] = bf16::from_f32(1.0 / 256.0);
        values[2 * depth + 1] = bf16::from_f32(1.0 / 128.0);
        let weights = Array::from_elements(ArrayType::new_static(DataType::BF16, [1, 3, depth]), &values).unwrap();
        let indices = Array::vector(vec![0i32]).unwrap();
        for define in [
            project::definition::<bf16, MINI_ROWS, PARTIAL_SUMS, 4, 0>,
            project_dot::definition::<MINI_ROWS, PARTIAL_SUMS>,
        ] {
            let definition = define(&input.r#type(), &weights.r#type(), &indices.r#type()).unwrap();
            let actual = definition.interpret(vec![input.clone(), weights.clone(), indices.clone()], 1).unwrap();
            assert_eq!(
                actual[0].elements::<bf16>().unwrap().into_iter().map(bf16::to_bits).collect::<Vec<_>>(),
                vec![0x3f81, 0x3f80, 0x3f82]
            );
        }
    }

    #[test]
    fn test_project_admission() {
        // The compiler verifies Tile IR before probing the assembler. No device or large allocation is required.
        let compiler = Compiler::new(PathBuf::from("/non-existent/ryft/tileiras"));
        let spark = Target::new(12, 1).unwrap();
        let b200 = Target::new(10, 0).unwrap();
        for (target, experts, outputs, depth, selected) in [
            (spark, 128, 2304, 2304, 8),
            (b200, 128, 2304, 2304, 8),
            (spark, 128, 2304, 1152, 8),
            (spark, 16, 128, 128, 8),
            (b200, 16, 128, 128, 8),
            (spark, 16, 128, 64, 8),
            (b200, 16, 128, 64, 8),
            (spark, 4, 64, 32, 2),
            (spark, 4, 32, 32, 2),
            (spark, 5, 9, 131, 3),
        ] {
            let weights = ArrayType::new_static(DataType::BF16, [experts, outputs, depth]);
            let indices = ArrayType::new_static(DataType::I32, [selected]);
            for rows in [1, selected] {
                let input = ArrayType::new_static(DataType::BF16, [rows, depth]);
                let definition = definition(&input, &weights, &indices, rows > 1, target).unwrap();
                let kernel = definition.verify().unwrap();
                // Only the local read and write effects of the body may remain after verification.
                assert_eq!(kernel.effects().classes(), EffectClasses::single(EffectClass::OrderedState));
                assert!(!kernel.effects().has_explicit_ordered_state());
                let result = compiler.admit(&kernel, &target, &Options::default(), &KernelSchedule::default());
                assert!(
                    matches!(&result, Err(KernelCompilationError::Unavailable { message })
                        if message.starts_with("`/non-existent/ryft/tileiras`:")),
                    "{rows} rows, {weights}, {result:?}",
                );
            }
        }
    }
}
