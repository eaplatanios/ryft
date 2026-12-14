//! Single-token BF16 projections of selected experts. Routes remain device inputs and the full stack of
//! weights stays in its original row-major layout. Each program produces a disjoint tile of one expert's
//! output. It never writes the weights or allocates storage for a gathered matrix.

use ryft_core::{
    ArrayElement, ArrayType, ConvertElementType, DataType, Memory, ProgramError, Reshape, TypeError, Typed,
    ValueProjection, bf16,
};
use ryft_kernels::{KernelDefinition, KernelError};
use ryft_macros::kernel;
use ryft_models::{ExpertProjector, FloatingExpertProjector, Inkling2Configuration};
use ryft_xla::{ArrayCompilationTracer, stage_kernel};

/// Four rows let Mini gate and up issue four consecutive loads per lane with a small register footprint.
const MINI_ROWS: usize = 4;

/// A single Mini down row keeps the three unrolled reductions cheap to compile at each call site.
const DOWN_ROWS: usize = 1;

/// The original number of output rows per block for the other profiles.
const DEFAULT_ROWS: usize = 8;

/// Number of partial sums combined by one warp reduction on the Spark.
const LANES: usize = 32;

/// Other shapes retain the original tile width.
const DEFAULT_DEPTH: usize = 128;

/// cuTile accepts signed 32-bit element counts, extents and strides.
const MAX_ELEMENTS: usize = i32::MAX as usize;

/// Directly contracts the selected gate and up projections during one-token decoding. Optionally also
/// contracts the selected down projections, which receive a different activation vector for each slot.
/// The caller supplies the model's sorted I32 routes and dense BF16 operands. Both projections accumulate
/// in F32 and return BF16 results. The profiled down kernels round each product to BF16 before summing
/// and expose the F32 sum to XLA so it can simplify the final conversion as in the ordinary step.
/// The reductions follow the one-token Spark profiles. Other shapes, devices or library algorithms may
/// round products or combine partial sums differently.
///
/// Use this projector with the [cuTile compiler binding](super::binding) on one CUDA device. Dense projections
/// and the optional ordinary down projection use [`FloatingExpertProjector`] at BF16. Select that projector
/// directly for other precisions, transformations, layouts and unsupported configurations.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct DirectExpertProjector {
    /// Computes projections outside the selected cuTile region.
    ordinary: FloatingExpertProjector,

    /// Whether the selected down projection also reads the resident stack directly.
    grouped: bool,
}

impl DirectExpertProjector {
    /// Creates a projector that reads the gate and up matrices directly. Set `grouped` to also read the
    /// down matrices directly instead of gathering them for the ordinary grouped dot.
    pub fn new(grouped: bool) -> Self {
        Self { ordinary: FloatingExpertProjector::new(DataType::BF16), grouped }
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
        _layer: usize,
        input: &ArrayCompilationTracer,
        weights: &ArrayCompilationTracer,
        indices: &ArrayCompilationTracer,
    ) -> Result<ArrayCompilationTracer, ProgramError> {
        stage(input, weights, indices, false)
    }

    fn project_selected_grouped(
        &self,
        layer: usize,
        input: &ArrayCompilationTracer,
        weights: &ArrayCompilationTracer,
        indices: &ArrayCompilationTracer,
    ) -> Result<ArrayCompilationTracer, ProgramError> {
        if self.grouped {
            stage(input, weights, indices, true)
        } else {
            self.ordinary.project_selected_grouped(layer, input, weights, indices)
        }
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

/// Preserves the route order and leaves the model's activation and final expert sum outside the kernel.
fn stage(
    input: &ArrayCompilationTracer,
    weights: &ArrayCompilationTracer,
    indices: &ArrayCompilationTracer,
    grouped: bool,
) -> Result<ArrayCompilationTracer, ProgramError> {
    let shape = validate(&input.r#type(), &weights.r#type(), &indices.r#type(), grouped)?;
    let input = if grouped { input.reshape(shape)? } else { input.clone() };
    let definition =
        definition(&input.r#type(), &weights.r#type(), &indices.r#type(), grouped).map_err(ProgramError::custom)?;
    let inputs = [input.value().clone(), weights.value().clone(), indices.value().clone()];
    let outputs = stage_kernel(input.value().context(), &definition, &inputs)?;
    let [output] = <[_; 1]>::try_from(outputs)
        .map_err(|_| ProgramError::MalformedProgram("expected one projection output".to_owned()))?;
    // The standalone down projection returns BF16. In the decoder the next operation widens it
    // to F32 for the sum over experts. Keep both conversions visible to XLA so it can remove the
    // round trip under the same precision policy as the ordinary dot.
    let output: ArrayCompilationTracer = output.into_projected()?;
    if output.r#type().data_type() == DataType::F32 { output.convert_element_type(DataType::BF16) } else { Ok(output) }
}

/// Match the XLA contraction for each measured Spark profile. Mini gate and up uses cuBLASLt.
/// The remaining profiled contractions fuse a BF16 multiply with an F32 reduction. The vector
/// width and the number of warps that contribute to each row determine the order of additions.
fn definition(
    input: &ArrayType,
    weights: &ArrayType,
    indices: &ArrayType,
    grouped: bool,
) -> Result<KernelDefinition, KernelError> {
    let define = match (grouped, indices.static_dimensions().as_deref(), weights.static_dimensions().as_deref()) {
        (false, Some([2]), Some([_, 64, 32])) => project::definition::<bf16, DEFAULT_ROWS, 64, 1, 1>,
        (false, Some([8]), Some([_, 128, 128])) => project::definition::<bf16, DEFAULT_ROWS, 128, 1, 1>,
        (false, Some([8]), Some([_, 2304, 2304])) => project::definition::<bf16, MINI_ROWS, LANES, 4, 0>,
        (true, Some([2]), Some([_, 32, 32])) => project::definition::<f32, DEFAULT_ROWS, 32, 1, 1>,
        (true, Some([8]), Some([_, 128, 64])) => project::definition::<f32, DEFAULT_ROWS, 128, 1, 1>,
        (true, Some([8]), Some([_, 2304, 1152])) => project::definition::<f32, DOWN_ROWS, 128, 3, 3>,
        _ => project::definition::<bf16, DEFAULT_ROWS, DEFAULT_DEPTH, 1, 0>,
    };
    define(input, weights, indices)
}

/// Each block covers `ROWS` rows and loads `UNROLL` tiles of `DEPTH` columns per iteration.
/// A nonzero `WARPS` reproduces the corresponding XLA reduction of BF16 products. It describes
/// the logical addition order only. cuTile determines the physical thread mapping. With zero
/// warps the contraction accumulates full-precision products in interleaved partial sums.
/// The route selects the matrix, while the slot selects the activation when the vectors are grouped.
/// Clip signed indices before converting to unsigned tile coordinates to match the ordinary gather.
#[kernel(
    crate = "ryft_kernels",
    inline_helpers(reduce_lanes),
    grid(slot = indices.shape()[0], tile = weights.shape()[1].div_ceil(ROWS)),
    requires = indices.shape()[0] > 0 && weights.shape()[0] > 0 && weights.shape()[0] <= MAX_ELEMENTS
        && weights.shape()[1] > 0 && weights.shape()[2] > 0 && input.shape()[1] == weights.shape()[2]
        && (input.shape()[0] == 1 || input.shape()[0] == indices.shape()[0])
        && (WARPS == 0 || ((WARPS == 1 || WARPS == 3) && DEPTH % LANES == 0
            && weights.shape()[2] <= DEPTH * WARPS * UNROLL)),
)]
fn project<T: ArrayElement, const ROWS: usize, const DEPTH: usize, const UNROLL: usize, const WARPS: usize>(
    #[input(data_type = BF16, rank = 2)] input: &Array,
    #[input(data_type = BF16, rank = 3)] weights: &Array,
    #[input(data_type = I32, rank = 1, block = [1], index = [slot])] indices: &Array,
    #[output(
        data_type = T,
        shape = [1, indices.shape()[0], weights.shape()[1]],
        block = [1, 1, ROWS],
        index = [0, slot, tile],
        boundary = masked,
    )]
    output: &mut Array,
) {
    let route = indices.load().reshape([]);
    let expert = route.max(0i32).min(scalar::<i32>(weights.shape()[0] - 1)) as u32;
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
        let reduced = if DEPTH == LANES { reduce_lanes::<ROWS>(partials) } else { partials.sum([1]) };
        reduced
    } else {
        let mut result = zeros::<f32>([ROWS]);
        // XLA's final shuffle adds warp 2 into warp 0 before warp 1. A single warp needs no exchange.
        #[unroll]
        for group in 0..WARPS {
            let mut partials = zeros::<f32>([ROWS, LANES]);
            #[unroll]
            for step in 0..UNROLL {
                let part = scalar::<u32>(step * WARPS + (2 * group) % WARPS);
                let vector = vectors.load([row, part]) as f32;
                let matrix = matrices.load([expert, tile as u32, part]).reshape([ROWS, DEPTH]) as f32;
                // Round products before adding adjacent elements from left to right. Each selection
                // leaves one term per lane, preventing reassociation of the nonzero terms.
                let products = (((matrix * vector) as bf16) as f32).reshape([ROWS, LANES, DEPTH / LANES]);
                let offsets = iota_nd::<i32>([ROWS, LANES, DEPTH / LANES], 2);
                #[unroll]
                for element in 0..DEPTH / LANES {
                    partials += select(offsets == scalar::<i32>(element), products, 0.0).sum([2]);
                }
            }
            result += reduce_lanes::<ROWS>(partials);
        }
        result
    };
    output.store(sum.reshape([1, 1, ROWS]) as T);
}

/// Pair lanes at distances 16, 8, 4, 2 and 1. Each two-element reduction fixes one F32 addition.
#[kernel(inline, crate = "ryft_kernels")]
fn reduce_lanes<const ROWS: usize>(partials: &Array) -> Array {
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
        Array, ArrayIrType, ArrayType, DataType, Device, DeviceMesh, EffectClass, EffectClasses, Layout, LogicalMesh,
        Memory, TiledLayout, TypeError, Typed, bf16,
    };
    use ryft_cuda::kernels::cutile::{Compiler, Options, Target};
    use ryft_kernels::{KernelCompilationError, KernelCompiler, KernelSchedule};
    use ryft_models::{ExpertProjector, FloatingExpertProjector, Inkling2Configuration};
    use ryft_xla::{ArrayCompilationTracer, CompilationOptions, StagedFunction, stage};

    use super::{
        DEFAULT_ROWS, DOWN_ROWS, DirectExpertProjector, LANES, MAX_ELEMENTS, MINI_ROWS, definition, fits, project,
        validate,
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
        for grouped in [false, true] {
            let projector = DirectExpertProjector::new(grouped);
            assert_eq!(projector.ordinary.compute_type(), DataType::BF16);
            assert_eq!(projector.grouped, grouped);
        }
    }

    #[test]
    fn test_direct_expert_projector_supports() {
        for configuration in [Inkling2Configuration::inkling_2_mini(), Inkling2Configuration::reduced()] {
            assert!(DirectExpertProjector::supports(&configuration, 1));
            assert!(!DirectExpertProjector::supports(&configuration, 2));
            assert!(!DirectExpertProjector::supports(&configuration.with_compute_type(DataType::F32), 1));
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
        let shared = DirectExpertProjector::new(false);
        let both = DirectExpertProjector::new(true);
        for grouped in [false, true] {
            assert_eq!(staged(&both, grouped, false), staged(&ordinary, grouped, false));
        }
        assert_eq!(staged(&shared, true, true), staged(&ordinary, true, true));
        assert_eq!(staged(&both, false, true), staged(&shared, false, true));
        assert_ne!(staged(&shared, false, true), staged(&ordinary, false, true));
        assert_ne!(staged(&both, true, true), staged(&ordinary, true, true));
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
        for (grouped, selected, rows, depth) in
            [(false, 2, 64, 32), (false, 8, 128, 128), (true, 2, 32, 32), (true, 8, 128, 64)]
        {
            // The product in column 3 rounds to 130/128 in BF16. Accumulating the exact product instead
            // would leave a residual of 1/16384. The next two rows distinguish adjacent additions.
            // The last sum must stay in F32 until the model decides whether to round it to BF16.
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
            let weights =
                Array::from_elements(ArrayType::new_static(DataType::BF16, [selected, rows, depth]), &values).unwrap();
            let indices = Array::vector(vec![0i32; selected]).unwrap();
            let kernel = definition(&input.r#type(), &weights.r#type(), &indices.r#type(), grouped).unwrap();
            let actual = kernel.interpret(vec![input, weights, indices], selected * rows / DEFAULT_ROWS).unwrap();
            // Tiny down adds columns 0 and 2 before 1. The other profiles add 0 and 1 first.
            let expected = if grouped && depth == 32 { [0.0, 0.0, 1.0] } else { [0.0, 1.0, 0.0] };
            let values = if grouped {
                actual[0].elements::<f32>().unwrap()
            } else {
                actual[0].elements::<bf16>().unwrap().into_iter().map(bf16::to_f32).collect()
            };
            for row in values.chunks_exact(rows) {
                assert_eq!(&row[..3], &expected);
                assert_eq!(row[3], if grouped { 1.0 + 1.0 / 256.0 } else { 1.0 });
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
            let definition = definition(&input.r#type(), &weights.r#type(), &indices.r#type(), rows > 1).unwrap();
            let actual = definition.interpret(vec![input, weights.clone(), indices.clone()], 10).unwrap();
            assert_eq!(actual, vec![expected]);
        }
    }

    #[test]
    fn test_project_shared_reduction_order() {
        // Adding one to either large term loses it in F32. It survives only if the two large terms
        // meet before the one. Exercise the accumulation along a lane and each cross-lane pairing.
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
        let definition =
            project::definition::<bf16, MINI_ROWS, LANES, 4, 0>(&input.r#type(), &weights.r#type(), &indices.r#type())
                .unwrap();
        let actual = definition.interpret(vec![input, weights, indices], triples.len().div_ceil(MINI_ROWS)).unwrap();
        let values = actual[0].elements::<bf16>().unwrap().into_iter().map(bf16::to_f32).collect::<Vec<_>>();
        assert_eq!(values, [1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0]);
    }

    #[test]
    fn test_project_grouped_reduction_order() {
        // The unit survives when the large terms meet first. Exercise adjacent products, successive
        // visits to one lane, lane pairs and the three warp totals, including the end of the row.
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
        // Two half-ULPs in different depth tiles survive F32 accumulation. The following two rows end at
        // exact midpoints and round to opposite neighbors with round-to-nearest, ties-to-even.
        let depth = LANES + 1;
        let input = Array::matrix(1, depth, vec![bf16::ONE; depth]).unwrap();
        let mut values = vec![bf16::ZERO; 3 * depth];
        for row in 0..3 {
            values[row * depth] = bf16::ONE;
            values[row * depth + LANES] = bf16::from_f32(1.0 / 256.0);
        }
        values[1] = bf16::from_f32(1.0 / 256.0);
        values[2 * depth + 1] = bf16::from_f32(1.0 / 128.0);
        let weights = Array::from_elements(ArrayType::new_static(DataType::BF16, [1, 3, depth]), &values).unwrap();
        let indices = Array::vector(vec![0i32]).unwrap();
        let definition =
            project::definition::<bf16, MINI_ROWS, LANES, 4, 0>(&input.r#type(), &weights.r#type(), &indices.r#type())
                .unwrap();
        let actual = definition.interpret(vec![input, weights, indices], 1).unwrap();
        assert_eq!(
            actual[0].elements::<bf16>().unwrap().into_iter().map(bf16::to_bits).collect::<Vec<_>>(),
            vec![0x3f81, 0x3f80, 0x3f82]
        );
    }

    #[test]
    fn test_project_admission() {
        // The compiler verifies Tile IR before probing the assembler. No device or large allocation is required.
        let compiler = Compiler::new(PathBuf::from("/nonexistent/ryft/tileiras"));
        let target = Target::new(12, 1).unwrap();
        for (experts, outputs, depth, selected) in [
            (128, 2304, 2304, 8),
            (128, 2304, 1152, 8),
            (16, 128, 128, 8),
            (16, 128, 64, 8),
            (4, 64, 32, 2),
            (4, 32, 32, 2),
            (5, 9, 131, 3),
        ] {
            let weights = ArrayType::new_static(DataType::BF16, [experts, outputs, depth]);
            let indices = ArrayType::new_static(DataType::I32, [selected]);
            for rows in [1, selected] {
                let input = ArrayType::new_static(DataType::BF16, [rows, depth]);
                let definition = definition(&input, &weights, &indices, rows > 1).unwrap();
                let kernel = definition.verify().unwrap();
                // Only the local read and write effects of the body may remain after verification.
                assert_eq!(kernel.effects().classes(), EffectClasses::single(EffectClass::OrderedState));
                assert!(!kernel.effects().has_explicit_ordered_state());
                let result = compiler.admit(&kernel, &target, &Options::default(), &KernelSchedule::default());
                assert!(
                    matches!(&result, Err(KernelCompilationError::Unavailable { message })
                        if message.starts_with("`/nonexistent/ryft/tileiras`:")),
                    "{rows} rows, {weights}, {result:?}",
                );
            }
        }
    }
}
