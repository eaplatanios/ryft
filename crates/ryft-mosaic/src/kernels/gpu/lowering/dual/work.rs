//! Identifies the products that update two sums and a global tile. The two schedules use the same dependencies,
//! including when the kernel writes the sums in the opposite order. Storage and issue order are chosen later.
//!
//! ```text
//! projection 0 ─┬─ row expressions ── first rows ─┬─ update 0 ─── sum 0
//! projection 1 ─┘                │                └─ transpose ── reduction
//!                                └── second rows ─── update 1 ─── sum 1
//! ```
//!
//! The first rows are identified by their two consumers. With block scales, each orientation must be encoded
//! independently. A transpose of the codes alone would change which elements share a scale.

use std::cell::OnceCell;

use ryft_core::{
    Array, ArrayIrOperation, ArrayIrValue, ArrayMemberType, ArrayOperation, AtomId, DataType, InstructionId, RegionRef,
    Typed,
};
use ryft_kernels::{KernelOperation, KernelProducers, VerifiedKernel};

use crate::kernels::gpu::lowering::memory::{Reduction, plan_reduction, plan_split_product_reduction};
use crate::kernels::gpu::lowering::mma::matrix_axes;
use crate::kernels::gpu::lowering::tiles::transpose_input;
use crate::kernels::gpu::lowering::validation::read_only;
use crate::kernels::gpu::operations::{GpuExtension, GpuOperation};
use crate::kernels::gpu::quantization::QuantizationOperation;

/// The two-block recognizer requires two projections, two updates and one reduction. Keep the instruction
/// identities as well as the row inputs. At 128 channels all five products can have the same shape.
pub(super) struct ProductLoop<'a> {
    /// Loop that contains the products. All other instructions in this type belong to the body of this loop.
    instruction: InstructionId,

    /// Index from each value of the loop body to the instruction that computes it.
    producers: &'a KernelProducers,

    /// Products from which the row expressions compute the transformed matrices. If the updates reuse the changing
    /// tiles of the projections, each projection has the position of its update in `sums`. Otherwise, they follow
    /// program order, except that the only block-scaled product comes first.
    projections: [InstructionId; 2],

    /// Running sums, starting with the one whose product shares its rows with the reduction.
    sums: [Sum; 2],

    /// Product that the only tile store adds to global memory. Its left-hand side input is the transpose of the rows of
    /// the first sum.
    reduction: InstructionId,

    /// Global parameter and transfer layout of the store that consumes `reduction`.
    destination: Reduction,

    /// A reshape and transpose turn the tensor fragments into aligned, contiguous output groups.
    contiguous: bool,

    /// Number of columns in each sum and in the reduction, which is 128, 256 or 512.
    channels: usize,

    /// Number of rows of the projections and sums. The reduction always has 128 rows.
    height: usize,

    /// Number of block-scaled products among the five, which is zero, one or five. A single one is always the first
    /// projection.
    scaled: usize,
}

/// The position of a loop carry, the rows before quantization and the product added to the carry.
#[derive(Copy, Clone)]
struct Sum {
    /// Index of the sum in the loop state, which applies to the inputs and the outputs of both the loop and its body.
    position: usize,

    /// Transformed matrix that the product reads on its left-hand side, before any block quantization.
    rows: AtomId,

    /// Product in the loop body that each iteration adds to the sum.
    product: InstructionId,
}

impl<'a> ProductLoop<'a> {
    /// Resolves every changed carry other than the counter and accounts for the only store.
    ///
    /// # Parameters
    ///
    ///   - `kernel`: Kernel that contains the loop.
    ///   - `id`: Loop to match, which must be an instruction of `kernel`.
    ///   - `counter`: Position of the iteration counter in the loop state.
    ///   - `split_products`: Whether both blocks issue each product together, which also permits block-scaled products.
    ///   - `producers`: Index of the body's producers. Only loops with five products need this index.
    ///
    /// # Errors
    ///
    /// Returns the first requirement that the loop does not meet, along with the instruction that needs it. The
    /// compiler reports an unsupported instruction at its source even when the work cannot use either schedule.
    pub(super) fn new<Extension: GpuExtension>(
        kernel: &VerifiedKernel<'_, Extension>,
        id: InstructionId,
        counter: usize,
        split_products: bool,
        producers: &'a OnceCell<KernelProducers>,
    ) -> Result<Self, (InstructionId, &'static str)> {
        let program = kernel.definition().body();
        let body = program.region_ref(program.instruction(id).unwrap().regions()[1]).unwrap();
        let instructions = body.instructions();
        let mut store = None;
        let mut products = Vec::with_capacity(5);
        let mut scaled = 0;
        for (index, op) in instructions.iter().enumerate() {
            let instruction = InstructionId::new(body.id(), index);
            let unsupported = (
                instruction,
                "cannot schedule a nested region, an unsupported extension or an additional effect in the product loop",
            );
            match op.operation() {
                KernelOperation::TileStore(_) if store.is_none() => store = Some(instruction),
                KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Dot(_))) => {
                    products.push(instruction)
                }
                KernelOperation::Extension(extension) if split_products => match extension.operation() {
                    GpuOperation::BlockScaledMatmul => {
                        scaled += 1;
                        products.push(instruction);
                    }
                    GpuOperation::Quantization(QuantizationOperation::Mxfp8Quantize) => {}
                    _ => return Err(unsupported),
                },
                operation if read_only(operation) && op.regions().is_empty() => {}
                _ => return Err(unsupported),
            }
        }

        if products.len() != 5 || !matches!(scaled, 0 | 1 | 5) {
            return Err((id, "requires five products with zero, one or five block-scaled products"));
        }

        let store = store.ok_or((id, "requires one tile reduction"))?;
        let destination =
            if split_products { plan_split_product_reduction(kernel, store) } else { plan_reduction(kernel, store) };
        let destination = destination.ok_or((store, "requires a complete, aligned `F32` tile reduction"))?;

        let producers = producers.get_or_init(|| kernel.producers(body.id()).unwrap());
        let product = |atom| {
            let producer = InstructionId::new(body.id(), producers.get(atom)?);
            products.contains(&producer).then_some(producer)
        };

        let array = |value: AtomId| body.atoms()[value.index()].r#type().as_array_type().ok().cloned();

        let is_matrix = |value: AtomId, shape: [usize; 2]| {
            array(value)
                .and_then(|r#type| r#type.static_dimensions())
                .is_some_and(|dimensions| dimensions == shape)
        };

        let rows = |product: InstructionId| {
            let inputs = instructions[product.index()].inputs();
            if scaled != 5 {
                return Ok(inputs[0]);
            }

            if let Some(encoder) = producers.get(inputs[0]).map(|index| &instructions[index])
                && encoder.outputs() == [inputs[0], inputs[2]]
                && let KernelOperation::Extension(operation) = encoder.operation()
                && matches!(operation.operation(), GpuOperation::Quantization(QuantizationOperation::Mxfp8Quantize))
            {
                return Ok(encoder.inputs()[0]);
            }

            Err((product, "requires codes and scales from the same `MXFP8` quantization"))
        };

        let unsupported = (store, "requires a product of transposed rows as the reduction input");
        let output = *instructions[store.index()].inputs().last().ok_or(unsupported)?;

        // A two-block reduction can expose the exact layout of its tensor fragments as a permutation. An arbitrary
        // transpose or reinterpretation would change the stored result.
        let fragment_input = || {
            let source = |atom| {
                let instruction = &instructions[producers.get(atom)?];
                let [input] = instruction.inputs() else { return None };
                let KernelOperation::Portable(ArrayIrOperation::Array(operation)) = instruction.operation() else {
                    return None;
                };
                Some((*input, operation))
            };

            let (permuted, ArrayOperation::Reshape(_)) = source(output)? else { return None };
            let (packed, ArrayOperation::Transpose(transpose)) = source(permuted)? else { return None };
            let (input, ArrayOperation::Reshape(_)) = source(packed)? else { return None };
            let parameter = &kernel.definition().operation().parameters()[destination.descriptor().0];
            let shape = parameter.r#type().static_dimensions()?;
            let axes = transpose.permutation().normalize(5).ok()?;

            (split_products
                && scaled == 0
                && shape.get(1) == Some(&128)
                && is_matrix(output, [128, 128])
                && is_matrix(input, [128, 128])
                && array(packed)?.static_dimensions()?.as_slice() == [2, 64, 2, 16, 4]
                && axes == [0, 3, 2, 1, 4])
            .then_some(input)
        };

        let contiguous = product(output).is_none();
        let reduction = product(output).or_else(|| product(fragment_input()?)).ok_or(unsupported)?;
        let first = match product_axes(instructions[reduction.index()].operation()) {
            Some([1, 0]) => transpose_input(body, rows(reduction)?).ok_or(unsupported)?,
            Some([0, 0]) => rows(reduction)?,
            _ => return Err(unsupported),
        };
        let shape = array(output).and_then(|r#type| r#type.static_dimensions());
        let channels = match (split_products, shape.as_deref()) {
            (_, Some([128, 128])) if scaled != 5 => 128,
            (_, Some([128, 256])) => 256,
            (true, Some([128, 512])) => 512,
            _ => return Err((store, "requires a reduction with 128 rows and a supported channel count")),
        };

        // The rows shared with the reduction span its contracted dimension. Only dense split products with 128 channels
        // have room for two complete 128-row panels.
        let shared = array(first).ok_or(unsupported)?;
        let height = match shared.static_dimensions().as_deref() {
            Some([128, 128]) => 128,
            Some([256, 128])
                if split_products && channels == 128 && scaled == 0 && shared.data_type() == DataType::BF16 =>
            {
                256
            }
            _ => return Err(unsupported),
        };

        if contiguous && height != 256 {
            return Err((store, "contiguous tensor fragments require two full-height dense blocks"));
        }

        // Place the sum that shares its rows with the reduction first, independent of instruction order.
        let unsupported = (id, "requires exactly two carried sums, one sharing its rows with the reduction");
        let mut sums = [None; 2];
        for (position, (&input, &output)) in body.input_ids().iter().zip(body.output_ids()).enumerate() {
            if input == output || position == counter {
                continue;
            }

            let (_, contribution) = producers.addition(position).ok_or(unsupported)?;
            let product = product(contribution).ok_or(unsupported)?;
            if product_axes(instructions[product.index()].operation()) != Some([1, 0])
                || !is_matrix(input, [height, channels])
            {
                return Err(unsupported);
            }

            let rows = rows(product)?;
            let slot = usize::from(rows != first);
            if sums[slot].replace(Sum { position, rows, product }).is_some() {
                return Err(unsupported);
            }
        }

        let [Some(a), Some(b)] = sums else { return Err(unsupported) };

        // Exclude the three consumers by identity. Dense projections must reuse the changing tiles of
        // their corresponding updates. Encoded projections instead issue before the ordinary ones.
        let unsupported = (id, "requires projections with compatible types and shared matrix inputs");
        products.retain(|product| ![a.product, b.product, reduction].contains(product));
        let &[x, y] = products.as_slice() else { return Err(unsupported) };
        let mut projections = [x, y];
        let narrow = split_products && shared.data_type() == DataType::F8E4M3FN;
        if scaled == 5 || narrow {
            if projections.iter().any(|id| !is_matrix(instructions[id.index()].outputs()[0], [128, 128])) {
                return Err(unsupported);
            }

            if scaled == 1 {
                let index = projections
                    .iter()
                    .position(|id| matches!(instructions[id.index()].operation(), KernelOperation::Extension(_)))
                    .ok_or(unsupported)?;
                projections.swap(0, index);
            }
        } else {
            if scaled != 0 {
                return Err(unsupported);
            }

            let tile = |id: InstructionId| instructions[id.index()].inputs()[1];
            if tile(a.product) == tile(b.product) {
                return Err((b.product, "requires distinct changing tiles for the two updates"));
            }

            let inputs = projections.map(|id| projection_input(body, id));
            if inputs == [Some(tile(b.product)), Some(tile(a.product))] {
                projections.swap(0, 1);
            } else if inputs != [Some(tile(a.product)), Some(tile(b.product))] {
                return Err(unsupported);
            }
        }

        Ok(Self {
            instruction: id,
            producers,
            projections,
            sums: [a, b],
            reduction,
            destination,
            contiguous,
            channels,
            height,
            scaled,
        })
    }

    /// Returns the loop binding these inputs and outputs.
    pub(super) fn instruction(&self) -> InstructionId {
        self.instruction
    }

    /// Returns the producer in this loop's body, including for operations with multiple outputs.
    pub(super) fn producer(&self, value: AtomId) -> Option<InstructionId> {
        Some(InstructionId::new(self.reduction.region(), self.producers.get(value)?))
    }

    /// Returns the projections in the order used by the row expressions.
    pub(super) fn projections(&self) -> [InstructionId; 2] {
        self.projections
    }

    /// Returns the input and output positions of the running sums.
    pub(super) fn positions(&self) -> [usize; 2] {
        self.sums.map(|sum| sum.position)
    }

    /// Returns each transformed left-hand side before encoding.
    pub(super) fn rows(&self) -> [AtomId; 2] {
        self.sums.map(|sum| sum.rows)
    }

    /// Returns the products that update the sums.
    pub(super) fn updates(&self) -> [InstructionId; 2] {
        self.sums.map(|sum| sum.product)
    }

    /// Returns the product sent to the reduction store.
    pub(super) fn reduction(&self) -> InstructionId {
        self.reduction
    }

    /// Returns the checked global tile and reduction layout.
    pub(super) fn destination(&self) -> Reduction {
        self.destination
    }

    /// Whether each reduction writes an aligned group of consecutive output elements.
    pub(super) fn contiguous(&self) -> bool {
        self.contiguous
    }

    /// Returns the number of columns in each sum and the reduction.
    pub(super) fn channels(&self) -> usize {
        self.channels
    }

    /// Returns the number of rows of the projections and sums.
    pub(super) fn height(&self) -> usize {
        self.height
    }

    /// Returns the number of products that require block scales.
    pub(super) fn scaled(&self) -> usize {
        self.scaled
    }
}

/// Returns the contracting axes of a product identified by the loop recognizer.
fn product_axes<Extension: GpuExtension>(operation: &KernelOperation<Extension>) -> Option<[usize; 2]> {
    match operation {
        KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Dot(dot))) => matrix_axes(dot),
        KernelOperation::Extension(extension) if matches!(extension.operation(), GpuOperation::BlockScaledMatmul) => {
            Some([1, 0])
        }
        _ => None,
    }
}

/// Returns the changing tile of a projection. A pullback can express the transpose directly through the contracting
/// axes of the product, in which case the tile already has the layout of the update input.
pub(super) fn projection_input<Extension: GpuExtension>(
    body: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
    projection: InstructionId,
) -> Option<AtomId> {
    let instruction = &body.instructions()[projection.index()];
    let input = instruction.inputs()[1];
    match product_axes(instruction.operation())? {
        [1, 0] => transpose_input(body, input),
        [1, 1] => Some(input),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;

    use ryft_kernels::{KernelCompilationError, KernelCompiler, KernelOperation, KernelSchedule};

    use crate::kernels::gpu::Compiler;
    use crate::kernels::gpu::lowering::dual::scaled::tests::scaled_definition;
    use crate::kernels::gpu::lowering::dual::tests::{cluster_options, target};
    use crate::kernels::gpu::operations::GpuOperation;
    use crate::kernels::gpu::scheduling::split_products::SPLIT_PRODUCT_THREADS;
    use crate::kernels::gpu::scheduling::{LoopSchedule, ProductSchedule};

    #[test]
    fn test_product_loop_new() {
        let target = target();
        let options = cluster_options(SPLIT_PRODUCT_THREADS)
            .with_loop_schedule(LoopSchedule::Products(ProductSchedule::SplitProducts));
        let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(2).unwrap());

        // The wrong scales are well typed. Only the reduction reads them with the transposed codes.
        let definition = scaled_definition::<1>();
        let kernel = definition.verify().unwrap();
        let (reduction, _) = definition
            .body()
            .entry_region_ref()
            .instructions_in_closure()
            .filter(|(_, op)| matches!(op.operation(), KernelOperation::Extension(GpuOperation::BlockScaledMatmul)))
            .last()
            .unwrap();
        let reason =
            "cannot apply `Products(SplitProducts)` (requires codes and scales from the same `MXFP8` quantization)";
        assert!(matches!(
            Compiler.admit(&kernel, &target, &options, &schedule),
            Err(KernelCompilationError::Unsupported { location: Some(location), requested, .. })
                if location.instruction() == reduction && requested == reason,
        ));

        // Matching codes and scales still need to encode the transpose. This time the store has the wrong input.
        let definition = scaled_definition::<3>();
        let kernel = definition.verify().unwrap();
        let (store, _) = definition
            .body()
            .entry_region_ref()
            .instructions_in_closure()
            .find(|(_, op)| matches!(op.operation(), KernelOperation::TileStore(_)))
            .unwrap();
        let reason =
            "cannot apply `Products(SplitProducts)` (requires a product of transposed rows as the reduction input)";
        assert!(matches!(
            Compiler.admit(&kernel, &target, &options, &schedule),
            Err(KernelCompilationError::Unsupported { location: Some(location), requested, .. })
                if location.instruction() == store && requested == reason,
        ));
    }
}
