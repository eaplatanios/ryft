//! Tensor memory placement for ordinary and block-scaled matrix products.
//!
//! For ordinary products, the compiler reserves an accumulator and optionally a packed left-hand side input before the
//! first source instruction. Products share the leading columns of each allocation and a completion barrier. A loop can
//! retain its sum or invariant input in disjoint columns across iterations. Paired products keep both and alternate two
//! intermediate slots in a single allocation. An additional projection reads its invariant input from shared memory.
//! Explicit allocations keep their identities.

use std::cmp::Reverse;
use std::collections::{BTreeSet, HashMap, HashSet};

use ryft_core::{
    Array, ArrayIrOperation, ArrayIrValue, ArrayMemberType, ArrayOperation, ArrayReferenceTransform, ArraySliceAxis,
    ArrayType, AtomId, DataType, DotOperation, Instruction, InstructionId, Operation, RegionId, RegionRef, Typed,
    ValueId,
};
use ryft_kernels::{KernelExtension, KernelOperation, KernelParameterAccess, VerifiedKernel};
use ryft_mlir::DetachedBlock;
use ryft_mlir::dialects::arith;

use crate::kernels::gpu::lowering::epilogue::{Epilogue, Initializer};
use crate::kernels::gpu::lowering::mma::MAX_DESCRIPTOR_STRIDE;
use crate::kernels::gpu::lowering::tmem::Tmem;
use crate::kernels::gpu::lowering::validation::{atom_use_counts, read_only};
use crate::kernels::gpu::lowering::{
    Buffer, IndependentArray, KernelValue, Lowered, Lowering, MatrixPlan, Plan, Reference, ScalarView, Storage, append,
    arrays, shape, tmem,
};
use crate::kernels::gpu::operations::GpuOperation;
use crate::kernels::gpu::quantization::QuantizationOperation;
use crate::kernels::gpu::synchronization::SynchronizationEvent;
use crate::kernels::gpu::{Error, Mma, Options, Target};

/// One logical matrix product. Each issue computes a contiguous interval of output channels.
struct Product {
    /// Common input type.
    data_type: DataType,

    /// Number of input entries along the contraction, counting a packed pair as one byte.
    contraction: usize,

    /// Layout of the two scale arrays, if the product uses native block scaling.
    scales: Option<Scales>,

    /// Full width of the logical result.
    channels: usize,

    /// Number of channels in one native product.
    width: usize,

    /// Whether the left matrix occupies the shared tensor memory input allocation.
    tensor_input: bool,

    /// Exclusive loop carry updated by the following addition, if any.
    accumulator: Option<Accumulator>,

    /// Position of the unscaled sum in the loop inputs and its first tensor memory column.
    resident_sum: Option<(usize, usize)>,

    /// Position of the invariant left-hand side input in the loop inputs and its first tensor memory column.
    resident_input: Option<(usize, usize)>,
}

/// An exclusive loop carry in a separate tensor memory allocation. A block-scaled product can accumulate
/// directly or apply row and column factors in order before adding to the resident `F32` sum.
pub(super) struct ScaledSum {
    /// Entry instruction that initializes all columns, including when the loop is empty.
    seed: InstructionId,

    /// Initial value and row layout of the resident sum.
    initial: Initializer,

    /// Product followed by optional multiplications and the addition into this carry.
    product: InstructionId,

    /// Position of the sum in the loop inputs and outputs.
    position: usize,

    /// Row and column factors in multiplication order, or `None` for direct accumulation.
    factors: Option<[AtomId; 2]>,

    /// Final conversion and write of the complete sum.
    outputs: Epilogue,
}

impl ScaledSum {
    /// The second allocation normally holds a packed input. When every product uses block scales, it can
    /// hold the carry instead. Leave enough columns for at least one issue and its two sets of scales.
    fn new<Extension: KernelExtension>(
        kernel: &VerifiedKernel<'_, Extension>,
        placement: &Placement,
        id: InstructionId,
    ) -> Option<Self> {
        let program = kernel.definition().body();
        let entry = program.entry_region_ref();
        if id.region() != entry.id()
            || placement.peak != 0
            || placement.columns[2] == 0
            || placement.products.values().any(|product| product.scales.is_none())
        {
            return None;
        }

        let instruction = program.instruction(id).ok()?;
        let body = program.region_ref(instruction.regions()[1]).ok()?;
        let predicate = program.region_ref(instruction.regions()[0]).ok()?;
        let uses = atom_use_counts(body);

        // At the minimum issue width the two scale allocations have the same native stride.
        let available = 512 - 2 * placement.columns[2];
        for (index, dot) in body.instructions().iter().enumerate() {
            let product = InstructionId::new(body.id(), index);
            let Some(matrix) = placement.products.get(&product) else { continue };
            let width = matrix.channels;
            if width + 32 > available {
                continue;
            }

            let (factors, add, value) = match &body.instructions()[index + 1..] {
                [rows, columns, add, ..]
                    if [rows, columns].iter().all(|op| {
                        matches!(
                            op.operation(),
                            KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Mul(_)))
                        )
                    }) && rows.inputs()[0] == dot.outputs()[0]
                        && columns.inputs()[0] == rows.outputs()[0]
                        && uses[rows.outputs()[0].index()] == 1
                        && uses[columns.outputs()[0].index()] == 1 =>
                {
                    (Some([rows.inputs()[1], columns.inputs()[1]]), add, columns.outputs()[0])
                }
                [add, ..]
                    if (width + 32).next_power_of_two() > available
                        && placement.products.keys().any(|&other| other.region() == body.id() && other != product) =>
                {
                    // Keep ordinary residency unless even the smallest temporary rounds the combined
                    // allocation up to a power of two that leaves no room for the scales.
                    (None, add, dot.outputs()[0])
                }
                _ => continue,
            };

            if !matches!(add.operation(), KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Add(_))))
                || add.inputs()[1] != value
                || uses[dot.outputs()[0].index()] != 1
                || uses[add.outputs()[0].index()] != 1
            {
                continue;
            }

            let Some(position) = body.output_ids().iter().position(|&atom| atom == add.outputs()[0]) else {
                continue;
            };
            let Some(outputs) = Epilogue::new(kernel, Some(instruction.outputs()[position]), &[]) else { continue };

            let carry = body.input_ids()[position];
            if add.inputs()[0] != carry
                || uses[carry.index()] != 1
                || (factors.is_none() && body.atoms()[carry.index()].r#type() != body.atoms()[value.index()].r#type())
                || atom_use_counts(predicate)[predicate.input_ids()[position].index()] != 0
            {
                return None;
            }

            // Both factors must be materialized here. A borrowed or deferred expression could read a
            // different view of the storage when the product is split across several issues.
            for (factor, shape) in factors.into_iter().flatten().zip([[128, 1], [1, width]]) {
                let ty = body.atoms()[factor.index()].r#type();
                if ty.as_array_type().ok()? != &ArrayType::new_static(DataType::F32, shape)
                    || !body.instructions()[..index].iter().any(|op| op.outputs().contains(&factor))
                {
                    return None;
                }
            }

            let input = instruction.inputs()[position];
            let initial = Initializer::new(kernel, input)?;
            let seed = initial.instructions().next()?;
            if !matches!(
                entry.instructions()[seed].operation(),
                KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Zero(_)))
            ) || atom_use_counts(entry)[input.index()] != 1
            {
                return None;
            }

            let seed = InstructionId::new(entry.id(), seed);
            return Some(Self { seed, initial, product, position, factors, outputs });
        }

        None
    }

    /// Omits the ordinary arrays replaced by tensor memory and keeps the narrow factors available at issue.
    pub(super) fn plan_storage<Extension: KernelExtension>(
        &self,
        region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
        skip: &mut [bool],
        depths: &mut [u8],
    ) {
        let mut omit = |index: usize| {
            for output in region.instructions()[index].outputs() {
                skip[output.index()] = true;
            }
        };

        if region.id() == self.seed.region() {
            omit(self.seed.index());
            self.outputs.instructions().for_each(omit);
        } else if region.id() == self.product.region() {
            for factor in self.factors.into_iter().flatten() {
                depths[factor.index()] = 0;
            }

            (self.product.index()..=self.addition()).for_each(omit);
        }
    }

    /// Returns the instruction whose output becomes the next loop carry.
    fn addition(&self) -> usize {
        self.product.index() + if self.factors.is_some() { 3 } else { 1 }
    }

    /// Resolves the factors in multiplication order when this product updates the resident sum.
    pub(super) fn destination<'a, 'c, 't>(
        &self,
        id: InstructionId,
        values: &'a [Option<Lowered<'c, 't>>],
    ) -> Option<ProductOutput<'a, 'c, 't>> {
        (self.product == id).then(|| {
            let factors =
                self.factors.map(|factors| factors.map(|atom| values[atom.index()].as_ref().unwrap().array()));
            ProductOutput::Sum(factors)
        })
    }

    /// Returns whether a carry already contains the result of the last issue.
    pub(super) fn updates(&self, body: RegionId, position: usize) -> bool {
        self.product.region() == body && self.position == position
    }
}

/// Both scale inputs have one row per corresponding output row or column.
#[derive(Copy, Clone)]
struct Scales {
    /// Number of rows of the left-hand side input across the cluster.
    rows: usize,

    /// Number of scale blocks per row.
    blocks: usize,

    /// Positions of invariant scale arrays in the loop inputs. These copies precede the loop.
    invariant: [Option<usize>; 2],

    /// First column of the left scales. Changing scales share the leading columns.
    first_column: usize,

    /// A left input that can be packed before the loop.
    packed: Option<PackedInput>,
}

/// The packed bytes must remain unchanged while the loop uses their shared transport.
#[derive(Copy, Clone)]
struct PackedInput {
    /// Position of the packed elements in the loop inputs.
    values: usize,

    /// Only `NVFP4` folds the signs of its block scales into the packed elements.
    signs: Option<usize>,

    /// Index of the packed bytes within the transport's buffers.
    slot: usize,
}

/// An exclusive loop carry updated by adding one product to its previous value or a row-wise multiple of it.
#[derive(Copy, Clone)]
struct Accumulator {
    /// Array that receives the product, after any rescaling.
    input: AtomId,

    /// Position of the carry in the loop inputs and outputs.
    position: usize,

    /// Factor applied to each row before adding the product.
    scale: Option<AtomId>,
}

/// Up to two projections and a dependent update sharing one tensor memory allocation. The sum starts at column zero,
/// followed by two alternating slots and either a packed invariant input or block scales. Without a projection, the
/// rows come from staged inputs. Without an update, the loop stores tiles or carries row values.
#[derive(Copy, Clone)]
pub(super) struct Pair {
    /// Instruction that writes the first tile in a slot.
    first: Option<InstructionId>,

    /// Optional second projection and the loop input that supplies its invariant matrix from shared memory.
    additional: Option<(InstructionId, usize)>,

    /// Instruction that consumes the converted tile and adds its product to the sum.
    update: Option<InstructionId>,

    /// Position of the first product's invariant left-hand side input in the loop state.
    input: Option<usize>,

    /// Exclusive carry updated by the final product, including any row scale.
    sum: Option<Accumulator>,

    /// Element type of the first product's inputs. Block-scaled products can use different formats.
    data_type: DataType,

    /// Contraction extent of the first projection in stored elements, or zero without one.
    contraction: usize,

    /// Number of columns in each intermediate tile before packing, also the update's contraction extent.
    width: usize,

    /// Number of output columns held by the running sum, or zero without one.
    channels: usize,
}

impl Pair {
    /// Returns the first projection.
    pub(super) fn first(&self) -> Option<InstructionId> {
        self.first
    }

    /// Returns the other projection if the row operations combine two tiles.
    pub(super) fn additional(&self) -> Option<InstructionId> {
        self.additional.map(|(id, _)| id)
    }

    /// Returns the product that updates the running sum.
    pub(super) fn update(&self) -> Option<InstructionId> {
        self.update
    }

    /// Returns the earliest product in the loop body, which identifies the loop in reports.
    pub(super) fn leader(&self) -> InstructionId {
        self.first.or(self.update).unwrap()
    }

    /// Returns the loop input position of the first projection's invariant matrix.
    pub(super) fn input(&self) -> Option<usize> {
        self.input
    }

    /// Returns the loop input position of the invariant matrix held in shared memory.
    pub(super) fn additional_input(&self) -> Option<usize> {
        self.additional.map(|(_, position)| position)
    }

    /// Returns the position of the running sum in the loop.
    pub(super) fn sum(&self) -> Option<usize> {
        self.sum.map(|sum| sum.position)
    }

    /// Returns the row factors in the loop body, if the update rescales the sum.
    pub(super) fn scale(&self) -> Option<AtomId> {
        self.sum?.scale
    }

    /// Returns whether the products use native block scales.
    pub(super) fn scaled(&self) -> bool {
        matches!(self.data_type, DataType::F8E4M3FN | DataType::U8)
    }

    /// Returns the element type of the first product's inputs.
    pub(super) fn data_type(&self) -> DataType {
        self.data_type
    }

    /// Returns the number of stored elements in each row of the first invariant input.
    pub(super) fn contraction(&self) -> usize {
        self.contraction
    }

    /// Returns the width of each projection and the contraction dimension of the update.
    pub(super) fn width(&self) -> usize {
        self.width
    }

    /// Returns the width of the running sum.
    pub(super) fn channels(&self) -> usize {
        self.channels
    }

    /// Returns the number of columns in each intermediate slot. Without a projection the slot only holds the
    /// packed input to the update, with two elements per column.
    pub(super) fn stride(&self) -> usize {
        if self.first.is_none() {
            self.width / 2
        } else if self.additional.is_some() {
            2 * self.width
        } else {
            self.width
        }
    }

    /// Returns the first column of the selected intermediate slot.
    pub(super) fn intermediate(&self, slot: usize) -> usize {
        debug_assert!(slot < 2);
        self.channels + slot * self.stride()
    }

    /// Returns the first column after the alternating slots, reserved for the invariant input or block scales.
    pub(super) fn invariant(&self) -> usize {
        self.channels + 2 * self.stride()
    }

    /// Block-scaled products reserve 128 columns for scales. Ordinary products pack two input elements per column.
    pub(super) fn invariant_columns(&self) -> usize {
        if self.scaled() { 128 } else { self.contraction / 2 }
    }

    /// Returns the width of the enclosing tensor memory allocation.
    pub(super) fn columns(&self) -> usize {
        (self.invariant() + self.invariant_columns()).next_power_of_two()
    }
}

/// Layout shared by all compiler-managed products in a block.
#[derive(Default)]
pub(super) struct Placement {
    /// Products selected by the compiler option.
    products: HashMap<InstructionId, Product>,

    /// Sum held in a separate allocation across the loop.
    scaled_sum: Option<ScaledSum>,

    /// Largest simultaneous use by explicit allocations, in columns.
    peak: usize,

    /// Largest explicit allocation. Its width bounds earlier allocations from below.
    minimum: usize,

    /// Column counts for the accumulator, packed input and both scale allocations. Zero means absent.
    columns: [usize; 4],

    /// Additional left scale intervals that replay must track independently of the leading columns.
    scale_offsets: BTreeSet<usize>,

    /// Alternative widths that keep the largest possible left-hand side input out of shared memory.
    fallback: Option<[usize; 2]>,
}

impl Placement {
    /// Returns whether this instruction owns a compiler-managed tensor memory product.
    pub(super) fn contains(&self, id: InstructionId) -> bool {
        self.products.contains_key(&id)
    }

    /// Returns the tensor memory reserved across the launch for products and their inputs.
    pub(super) fn reserved_columns(&self) -> usize {
        self.columns.iter().sum()
    }

    /// Returns the loop carry that receives this product directly.
    pub(super) fn accumulator(&self, id: InstructionId) -> Option<AtomId> {
        Some(self.products.get(&id)?.accumulator?.input)
    }

    /// Returns the resident sum in the second allocation, if any.
    pub(super) fn scaled_sum(&self) -> Option<&ScaledSum> {
        self.scaled_sum.as_ref()
    }

    /// Returns the product that writes the second allocation directly, leaving the first for other products.
    fn direct_sum(&self) -> Option<InstructionId> {
        self.scaled_sum().filter(|sum| sum.factors.is_none()).map(|sum| sum.product)
    }

    /// A private array output can wait for the following product if neither the product nor an intervening transpose
    /// reads it. Keep in-place sums in source order since the calculation could read their carry.
    pub(super) fn can_overlap<Extension: KernelExtension>(
        &self,
        region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
        index: usize,
    ) -> bool {
        let instructions = region.instructions();
        let output = instructions[index].outputs()[0];
        let mut next = index + 1;
        if let Some(instruction) = instructions.get(next)
            && matches!(
                instruction.operation(),
                KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Transpose(_))),
            )
            && !instruction.inputs().contains(&output)
        {
            next += 1;
        }

        let id = InstructionId::new(region.id(), next);
        self.contains(id) && self.accumulator(id).is_none() && !instructions[next].inputs().contains(&output)
    }

    /// Returns the operand transports that cannot be read directly by this product.
    pub(super) fn transports(&self, id: InstructionId, direct: bool) -> Vec<ArrayType> {
        let mut buffers = Vec::new();

        let product = &self.products[&id];
        if !product.tensor_input {
            buffers.push(ArrayType::new_static(product.data_type, [128 * product.contraction]));
        }

        if let Some(scales) = product.scales {
            // Both copies use the same transport. Each waits before the next one starts. The signs stay live through
            // packing, so the two signed inputs need separate slots.
            let scale_type = if product.data_type == DataType::U8 { DataType::F8E4M3FN } else { DataType::F8E8M0FNU };
            let source = ArrayType::new_static(scale_type, [product.width.max(128), scales.blocks]);
            buffers.push(tmem::scale_requirements(&source, false).unwrap());
            if product.data_type == DataType::U8 {
                buffers.push(ArrayType::new_static(DataType::U8, [scales.rows, scales.blocks]));
                buffers.push(ArrayType::new_static(DataType::U8, [product.width, scales.blocks]));
            }
        }

        if !direct {
            let blocks = product.scales.map_or(1, |scales| scales.rows / 128);
            buffers.push(ArrayType::new_static(product.data_type, [product.contraction * product.width / blocks]));
        }

        buffers
    }

    /// Records an ordinary matrix multiplication that can use a single block's tensor memory.
    pub(super) fn add(
        &mut self,
        id: InstructionId,
        target: &Target,
        operation: &DotOperation,
        inputs: &[ArrayType; 2],
    ) -> Result<(), Error> {
        tmem::admit(target)?;
        let data_type = inputs[0].data_type();
        if target.blocks_per_cluster() != 1
            || operation.dimensions() != DotOperation::matmul().dimensions()
            || !operation.precision().is_default()
            || operation.accumulation_type() != Some(DataType::F32)
            || !matches!(data_type, DataType::F16 | DataType::BF16)
            || inputs[1].data_type() != data_type
        {
            return Err(Error::Unsupported {
                operation: operation.name(),
                reason:
                    "`tcgen05` requires one block and ordinary `F16` or `BF16` matmul with explicit `F32` accumulation"
                        .to_owned(),
            });
        }

        let left = shape(&inputs[0])?;
        let right = shape(&inputs[1])?;
        if !matches!(left.as_slice(), [128, _])
            || right.len() != 2
            || left[1] == 0
            || left[1] > MAX_DESCRIPTOR_STRIDE
            || !left[1].is_multiple_of(16)
            || !(32..=512).contains(&right[1])
            || !right[1].is_power_of_two()
        {
            return Err(Error::Unsupported {
                operation: operation.name(),
                reason:
                    "`tcgen05` requires `M = 128`, positive `K` divisible by 16 below 16384, and `N` a power of two in \
                         [32, 512]"
                        .to_owned(),
            });
        }

        self.products.insert(
            id,
            Product {
                data_type,
                contraction: left[1],
                scales: None,
                channels: right[1],
                width: right[1].min(256),
                tensor_input: false,
                accumulator: None,
                resident_sum: None,
                resident_input: None,
            },
        );
        Ok(())
    }

    /// Records a native product after type inference has checked the element and scale layouts.
    pub(super) fn add_scaled(
        &mut self,
        id: InstructionId,
        target: &Target,
        options: &Options,
        inputs: &[ArrayType; 4],
    ) -> Result<(), Error> {
        tmem::admit(target)?;
        let left = shape(&inputs[0])?;
        let rows = left[0];
        let channels = shape(&inputs[3])?[0];
        let blocks = shape(&inputs[2])?[1];
        if options.mma() != Some(Mma::Tmem) || rows != 128 * target.blocks_per_cluster() as usize {
            return Err(Error::Unsupported {
                operation: GpuOperation::BlockScaledMatmul.name(),
                reason: "native block scaling requires `Mma::Tmem` and one block per 128 output rows".to_owned(),
            });
        }

        // Splitting the output can narrow only the right-hand side scales. Check the block limit at this instruction.
        self.columns[2] = self.columns[2].max(tmem::scale_columns(rows, blocks)?);
        self.products.insert(
            id,
            Product {
                data_type: inputs[0].data_type(),
                contraction: left[1],
                scales: Some(Scales { rows, blocks, invariant: [None; 2], first_column: 0, packed: None }),
                channels,
                width: channels.min(256),
                tensor_input: false,
                accumulator: None,
                resident_sum: None,
                resident_input: None,
            },
        );

        Ok(())
    }

    /// Records a live allocation at its point of use in the source program.
    pub(super) fn observe(&mut self, allocated: usize, columns: usize) {
        self.peak = self.peak.max(allocated);
        self.minimum = self.minimum.max(columns);
    }

    /// Selects a scaled sum for the loop before reserving tensor memory for its products.
    pub(super) fn plan_scaled_sum<Extension: KernelExtension>(
        &mut self,
        kernel: &VerifiedKernel<'_, Extension>,
        id: InstructionId,
    ) {
        self.scaled_sum = ScaledSum::new(kernel, self, id);
    }

    /// Prefers a full result before reserving columns for a packed input. The native allocator requires decreasing
    /// powers of two even across releases, so each reservation must be at least as wide as every explicit allocation.
    pub(super) fn reserve(&mut self, storage: &mut Vec<(ValueId, ArrayType)>) -> Result<(), Error> {
        let direct = self.direct_sum();
        let width = self.products.iter().filter_map(|(&id, product)| (Some(id) != direct).then_some(product.width));
        let Some(width) = width.max() else { return Ok(()) };
        let sum = self.scaled_sum().map_or(0, |sum| self.products[&sum.product].channels);
        let mut available = 512 - self.peak - sum;
        let minimum = self.minimum.max(32);
        let scaled = self.columns[2] != 0;
        if !scaled && available < minimum {
            return Err(Error::Unsupported {
                operation: "dot",
                reason: format!(
                    "a tensor memory reservation requires {minimum} columns but only {available} are available"
                ),
            });
        }

        let mut result = width.max(minimum);
        while result > available && result > minimum {
            result /= 2;
        }

        // A narrower result also narrows its right-hand side scales. Reserve the widest view of each input across
        // products, including the minimum width imposed by later explicit allocations.
        if scaled {
            loop {
                let mut columns = [self.columns[2].max(minimum), minimum];
                for (&id, product) in &self.products {
                    let Some(scales) = product.scales else { continue };
                    let width = if Some(id) == direct { product.width } else { product.width.min(result) };
                    columns[1] = columns[1].max(tmem::scale_columns(width, scales.blocks)?);
                }

                let required = result + columns[0] + columns[1];
                if required <= available {
                    self.columns[2..].copy_from_slice(&columns);
                    available -= columns[0] + columns[1];
                    break;
                }

                if result == minimum {
                    return Err(Error::Unsupported {
                        operation: GpuOperation::BlockScaledMatmul.name(),
                        reason: format!(
                            "the accumulator and both scales require {required} columns but only {available} are \
                             available"
                        ),
                    });
                }

                result /= 2;
            }
        }

        let input_width = |remaining| {
            self.products
                .values()
                .filter(|product| product.scales.is_none() && product.contraction.is_multiple_of(32))
                .map(|product| (product.contraction / 2).next_power_of_two().max(minimum))
                .filter(|&width| width <= remaining)
                .max()
                .unwrap_or(0)
        };

        let input = sum.max(input_width(available - result));
        let largest = sum.max(input_width(available - minimum));
        self.assign([result, input]);
        if largest > input {
            while result + largest > available {
                result /= 2;
            }
            self.fallback = Some([result, largest]);
        }

        // Each allocation needs an address. The fallback may introduce an input allocation after this pass.
        for (index, width) in [result, largest, self.columns[2], self.columns[3]].into_iter().enumerate() {
            if width != 0 {
                storage.push((slot(index), ArrayType::scalar(DataType::U32)));
            }
        }
        storage.push((slot(4), ArrayType::scalar(DataType::U64)));

        Ok(())
    }

    /// Replaces the shared address slots with the shapes that synchronization checks observe.
    pub(super) fn describe_storage(&self, storage: &mut HashMap<ValueId, ArrayType>) {
        let [result, input, ..] = self.columns;
        if result != 0 {
            let rows = self.products.values().find_map(|product| product.scales).map_or(128, |scales| scales.rows);
            storage.insert(slot(0), ArrayType::new_static(DataType::F32, [rows, result]));
        }

        if self.scaled_sum.is_some() {
            storage.insert(slot(1), ArrayType::new_static(DataType::F32, [128, input]));
        } else if input != 0 {
            storage.insert(slot(1), ArrayType::new_static(DataType::U16, [128, input * 2]));
        }

        for &column in &self.scale_offsets {
            storage.insert(scale_slot(column), ArrayType::scalar(DataType::U32));
        }
    }

    /// Finds invariant block-scaled inputs in an exclusive counted loop. Its predicate only compares scalars. A nested
    /// region could reuse the same transport, so keep packing inside the loop in that case.
    pub(super) fn plan_packed_inputs<Extension: KernelExtension>(
        &mut self,
        body: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
    ) {
        if self.products.is_empty() || body.instructions().iter().any(|instruction| !instruction.regions().is_empty()) {
            return;
        }

        for (index, instruction) in body.instructions().iter().enumerate() {
            let id = InstructionId::new(body.id(), index);
            let Some(product) = self.products.get_mut(&id) else { continue };
            let Some(scales) = &mut product.scales else { continue };

            let inputs = instruction.inputs();
            let invariant = |atom| {
                body.input_ids()
                    .iter()
                    .position(|&input| input == atom)
                    .filter(|&position| body.output_ids()[position] == atom)
            };

            let Some(values) = invariant(inputs[0]) else { continue };
            let signs = if product.data_type == DataType::U8 {
                let Some(position) = invariant(inputs[2]) else { continue };
                Some(position)
            } else {
                None
            };

            scales.packed = Some(PackedInput { values, signs, slot: 0 });
        }
    }

    /// Adds a single-use product directly into an exclusive loop carry. A row-wise rescaling can update the carry in
    /// place first, since each thread reads only the elements it owns.
    pub(super) fn plan_sums<Extension: KernelExtension>(
        &mut self,
        region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
        uses: &[usize],
        accumulators: &mut HashMap<ValueId, AtomId>,
        skip_storage: &mut [bool],
    ) {
        if self.products.is_empty() {
            return;
        }

        let direct = self.direct_sum();
        for (index, pair) in region.instructions().windows(2).enumerate() {
            let id = InstructionId::new(region.id(), index);
            if direct == Some(id) {
                continue;
            }
            let Some(product) = self.products.get_mut(&id) else { continue };
            let output = pair[0].outputs()[0];
            let [sum] = pair[1].outputs() else { continue };
            if uses[output.index()] != 1 || !pair[1].inputs().contains(&output) {
                continue;
            }

            let id = ValueId::new(region.id(), *sum);
            let Some(position) = region.output_ids().iter().position(|end| end == sum) else { continue };
            let accumulator = if let Some(&input) = accumulators.get(&id) {
                Accumulator { input, position, scale: None }
            } else {
                let KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Add(_))) = pair[1].operation()
                else {
                    continue;
                };

                let carry = region.input_ids()[position];
                let scaled = pair[1].inputs()[0];
                if uses[carry.index()] != 1 || uses[scaled.index()] != 1 || uses[sum.index()] != 1 || scaled == output {
                    continue;
                }

                let Some(scale) = region.instructions()[..index].iter().rev().find(|op| op.outputs() == [scaled])
                else {
                    continue;
                };
                if !matches!(
                    scale.operation(),
                    KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Mul(_)))
                ) || scale.inputs()[0] != carry
                    || !row_factors(region, scale.inputs()[1])
                    || region.atoms()[carry.index()].r#type() != region.atoms()[output.index()].r#type()
                {
                    continue;
                }

                accumulators.insert(ValueId::new(region.id(), scaled), carry);
                accumulators.insert(id, carry);

                Accumulator { input: scaled, position, scale: Some(scale.inputs()[1]) }
            };

            product.accumulator = Some(accumulator);
            skip_storage[output.index()] = true;
        }
    }

    /// Finds the one product updating an exclusive carry. A predicate reading the carry would need an up-to-date array
    /// even when the product keeps the sum in tensor memory or computes only some of its columns.
    fn loop_sum<Extension: KernelExtension>(
        &self,
        condition: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
        body: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
    ) -> Option<(InstructionId, Accumulator)> {
        let mut sums = (0..body.instructions().len()).filter_map(|index| {
            let id = InstructionId::new(body.id(), index);
            Some((id, self.products.get(&id)?.accumulator?))
        });
        let (id, sum) = sums.next()?;
        let carry = condition.input_ids()[sum.position];
        if sums.next().is_some()
            || condition.instructions().iter().any(|instruction| instruction.inputs().contains(&carry))
        {
            return None;
        }

        Some((id, sum))
    }

    /// Once the channel split is known, reserve disjoint columns for one sum and one invariant input per loop. All
    /// other products use the leading columns in turn. A rescaled sum still needs its ordinary array between
    /// iterations, and a predicate must always see the latest value of a carry it reads.
    pub(super) fn plan_residency<Extension: KernelExtension>(
        &mut self,
        kernel: &VerifiedKernel<'_, Extension>,
        channel_groups: Option<(usize, usize)>,
    ) -> Result<(), Error> {
        if self.products.is_empty() {
            return Ok(());
        }

        let entry = kernel.definition().body().entry_region_ref();
        for (_, instruction) in entry.instructions_in_closure() {
            if !matches!(instruction.operation(), KernelOperation::Portable(ArrayIrOperation::While(_))) {
                continue;
            }
            let condition = entry.with_id(instruction.regions()[0])?;
            let body = entry.with_id(instruction.regions()[1])?;
            // A product in the predicate can replace a retained input or either set of scales before the body runs.
            if condition.instructions_in_closure().any(|(id, _)| self.contains(id))
                || body.instructions().iter().any(|instruction| !instruction.regions().is_empty())
            {
                continue;
            }

            let products = body
                .instructions()
                .iter()
                .enumerate()
                .filter_map(|(index, instruction)| {
                    let id = InstructionId::new(body.id(), index);
                    self.products.contains_key(&id).then(|| (id, instruction.inputs()[0]))
                })
                .collect::<Vec<_>>();

            self.plan_scales(body, &products);

            let available = 512 - self.peak - self.columns[2] - self.columns[3];
            for &(id, _) in &products {
                let product = &self.products[&id];
                let Some(Accumulator { position, scale: None, .. }) = product.accumulator else { continue };
                if condition
                    .instructions()
                    .iter()
                    .any(|instruction| instruction.inputs().contains(&condition.input_ids()[position]))
                {
                    continue;
                }

                let width = channel_groups.map_or(product.channels, |(_, width)| width);
                let start = products
                    .iter()
                    .filter(|&&(other, _)| other != id)
                    .map(|(other, _)| self.products[other].width)
                    .max()
                    .unwrap_or(0);
                let columns = (start + width).next_power_of_two().max(self.columns[0]);
                if columns + self.columns[1] <= available {
                    self.products.get_mut(&id).unwrap().resident_sum = Some((position, start));
                    self.columns[0] = columns;
                    break;
                }
            }

            for &(id, left) in &products {
                let product = &self.products[&id];
                let Some(position) = body.input_ids().iter().position(|&input| input == left) else { continue };
                if !product.tensor_input || body.output_ids()[position] != left {
                    continue;
                }

                let start = products
                    .iter()
                    .filter(|&&(_, input)| input != left)
                    .map(|(other, _)| &self.products[other])
                    .filter(|product| product.tensor_input)
                    .map(|product| product.contraction / 2)
                    .max()
                    .unwrap_or(0);
                let columns = (start + product.contraction / 2).next_power_of_two().max(self.columns[1]);
                if self.columns[0] + columns <= available {
                    for &(other, input) in &products {
                        if input == left {
                            self.products.get_mut(&other).unwrap().resident_input = Some((position, start));
                        }
                    }
                    self.columns[1] = columns;
                    break;
                }
            }
        }

        Ok(())
    }

    /// Keep the left scales of invariant inputs in disjoint intervals. All varying inputs reuse the same leading
    /// columns. Never grow the allocation or narrow a product to retain its scales.
    fn plan_scales<Extension: KernelExtension>(
        &mut self,
        body: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
        products: &[(InstructionId, AtomId)],
    ) {
        let invariant = |input| {
            body.input_ids()
                .iter()
                .position(|&atom| atom == input)
                .filter(|&position| body.output_ids()[position] == input)
        };
        let count = products.iter().filter(|(id, _)| self.products[id].scales.is_some()).count();
        let mut retained = Vec::new();
        let mut column = 0;
        for &(id, _) in products {
            let product = self.products.get_mut(&id).unwrap();
            let Some(scales) = &mut product.scales else { continue };
            let inputs = body.instructions()[id.index()].inputs();

            // Each issue of a split product needs a different interval of right-hand side scales.
            if count == 1 && product.width == product.channels {
                scales.invariant[1] = invariant(inputs[3]);
            }

            // Another product can reuse the sign buffer. Only retain signed scales if the signs have
            // already been folded into the packed input or no other scaled product can overwrite them.
            let width = tmem::scale_width(scales.rows, scales.blocks);
            if let Some(position) = invariant(inputs[2])
                && (count == 1 || product.data_type != DataType::U8 || scales.packed.is_some())
            {
                retained.push((id, position, width));
            } else {
                column = column.max(width);
            }
        }

        if column + retained.iter().map(|&(_, _, width)| width).sum::<usize>() > self.columns[2] {
            return;
        }

        for (id, position, width) in retained {
            let scales = self.products.get_mut(&id).unwrap().scales.as_mut().unwrap();
            scales.invariant[0] = Some(position);
            scales.first_column = column;
            if column != 0 {
                self.scale_offsets.insert(column);
            }
            column += width;
        }
    }

    /// Each 32-bit input column stores two elements. A lane transfers a full vector of 32 elements at a time.
    fn assign(&mut self, [result, input]: [usize; 2]) {
        let direct = self.direct_sum();
        self.columns[0] = result;
        self.columns[1] = input;
        for (&id, product) in &mut self.products {
            if Some(id) != direct {
                product.width = product.width.min(result);
            }
            product.tensor_input =
                product.scales.is_none() && product.contraction.is_multiple_of(32) && product.contraction / 2 <= input;
        }
    }
}

impl MatrixPlan {
    /// Tries a single allocation for the loop's projections and optional update before narrowing any channels.
    /// The pipeline checks the staged tiles and the row planner checks the intervening operations.
    pub(super) fn pair<Extension: KernelExtension + Into<GpuOperation>>(
        &self,
        kernel: &VerifiedKernel<'_, Extension>,
        id: InstructionId,
    ) -> Option<Pair> {
        let program = kernel.definition().body();
        let instruction = program.instruction(id).ok()?;
        if self.placement.peak != 0
            || !matches!(instruction.operation(), KernelOperation::Portable(ArrayIrOperation::While(_)))
        {
            return None;
        }

        let condition = program.region_ref(instruction.regions()[0]).ok()?;
        let body = program.region_ref(instruction.regions()[1]).ok()?;
        if !condition.instructions().iter().all(|instruction| read_only(instruction.operation())) {
            return None;
        }

        let mut products = (0..body.instructions().len())
            .map(|index| InstructionId::new(body.id(), index))
            .filter(|&id| self.placement.contains(id))
            .collect::<Vec<_>>();
        let first = *products.first()?;
        let projection = &self.placement.products[&first];
        let scaled = projection.scales.is_some();

        // The pipeline replaces the entire loop. Only the ordinary row code emits tile stores.
        let mut encoding = None;
        for instruction in body.instructions() {
            match instruction.operation() {
                KernelOperation::Extension(extension) if scaled => match extension.clone().into() {
                    GpuOperation::BlockScaledMatmul => {}
                    GpuOperation::Quantization(QuantizationOperation::Mxfp8Quantize) if encoding.is_none() => {
                        encoding = Some(instruction);
                    }
                    _ => return None,
                },
                operation if read_only(operation) || !scaled && stores_tile(operation) => {}
                _ => return None,
            }
        }

        let update = if !scaled {
            if products.len() == 1 {
                return self.single(condition, body, first);
            }
            Some(self.placement.loop_sum(condition, body)?)
        } else if let Some(encoding) = encoding {
            // The row code sends both encoded outputs directly to the update. Neither has ordinary array storage.
            let update = self.placement.direct_sum()?;
            let position = self.placement.scaled_sum()?.position;
            let inputs = program.instruction(update).ok()?.inputs();
            let coefficients = body.atoms()[encoding.inputs()[0].index()].r#type();
            let uses = atom_use_counts(body);
            if update.region() != body.id()
                || encoding.outputs() != [inputs[0], inputs[2]]
                || encoding.outputs().iter().any(|output| uses[output.index()] != 1)
                || coefficients.as_array_type().ok()?.data_type() != DataType::F32
            {
                return None;
            }

            Some((update, Accumulator { input: body.input_ids()[position], position, scale: None }))
        } else if self.placement.scaled_sum().is_none() {
            None
        } else {
            return None;
        };

        let (update, sum) = update.unzip();
        let channels = if let Some(update) = update {
            let product = &self.placement.products[&update];
            if products.pop()? != update
                || product.contraction != projection.channels
                || product.channels > 256
                || !scaled && (self.product_tile(update).is_none() || product.data_type != projection.data_type)
            {
                return None;
            }
            product.channels
        } else {
            0
        };

        // Each projection combines an invariant matrix with an independently staged tile. Their outputs occupy
        // adjacent ranges of equal width until the computation warps combine them into one converted tile.
        let invariant = |id: InstructionId| {
            let matrix = &self.placement.products[&id];
            let inputs = body.instructions()[id.index()].inputs();
            if matrix.scales.is_some() != scaled
                || !matrix.contraction.is_multiple_of(32)
                || matrix.channels != projection.channels
            {
                return None;
            }

            if let Some(scales) = matrix.scales {
                if tmem::scale_width(scales.rows, scales.blocks) > 16
                    || matrix.contraction > 256
                    || !matches!(matrix.channels, 32 | 64)
                    || matrix.accumulator.is_some()
                {
                    return None;
                }
                invariant_input(condition, body, inputs[2])?;
            } else if self.product_tile(id).is_none()
                || matrix.data_type != projection.data_type
                || matrix.contraction != projection.contraction
                || !matches!(matrix.channels, 32 | 64 | 128)
            {
                return None;
            }

            invariant_input(condition, body, inputs[0])
        };

        let input = invariant(first)?;
        let additional = match products.as_slice() {
            [_] => None,
            &[_, id] => Some((id, invariant(id)?)),
            _ => return None,
        };

        let pair = Pair {
            first: Some(first),
            additional,
            update,
            input: Some(input),
            sum,
            data_type: projection.data_type,
            contraction: projection.contraction,
            width: projection.channels,
            channels,
        };

        if pair.columns() > 512 {
            return None;
        }

        let Some(update) = update else { return Some(pair) };

        // Track one bit per projection. Every projection must contribute to the update through the row operations,
        // including views and selections after conversion to the update's input type.
        let mut dependencies = vec![0u8; body.atoms().len()];
        dependencies[body.instructions()[first.index()].outputs()[0].index()] = 1;

        let required = if let Some((id, _)) = additional {
            dependencies[body.instructions()[id.index()].outputs()[0].index()] = 2;
            3
        } else {
            1
        };

        for operation in &body.instructions()[first.index() + 1..update.index()] {
            let inputs = match operation.operation() {
                KernelOperation::Portable(ArrayIrOperation::Array(
                    ArrayOperation::ZeroLike(_)
                    | ArrayOperation::OneLike(_)
                    | ArrayOperation::FillLike(_)
                    | ArrayOperation::IotaLike(_),
                )) => continue,
                KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::BroadcastLike(_))) => {
                    &operation.inputs()[..1]
                }
                _ => operation.inputs(),
            };
            let mask = inputs.iter().fold(0, |mask, input| mask | dependencies[input.index()]);
            for output in operation.outputs() {
                dependencies[output.index()] |= mask;
            }
        }

        (dependencies[body.instructions()[update.index()].inputs()[0].index()] == required).then_some(pair)
    }

    /// Lays out a loop with one product. It either adds rows computed from staged inputs to the sum or projects an
    /// invariant input to tiles that the loop stores. The row planner rejects a loop whose rows have another source.
    fn single<Extension: KernelExtension>(
        &self,
        condition: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
        body: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
        id: InstructionId,
    ) -> Option<Pair> {
        let product = &self.placement.products[&id];
        if product.scales.is_some() || self.product_tile(id).is_none() {
            return None;
        }

        let pair = if product.accumulator.is_some() {
            let (_, sum) = self.placement.loop_sum(condition, body)?;
            if !matches!(product.contraction, 32 | 64 | 128) || product.channels > 256 {
                return None;
            }

            Pair {
                first: None,
                additional: None,
                update: Some(id),
                input: None,
                sum: Some(sum),
                data_type: product.data_type,
                contraction: 0,
                width: product.contraction,
                channels: product.channels,
            }
        } else {
            if !product.contraction.is_multiple_of(32)
                || !matches!(product.channels, 32 | 64 | 128)
                || !body.instructions().iter().any(|instruction| stores_tile(instruction.operation()))
            {
                return None;
            }

            Pair {
                first: Some(id),
                additional: None,
                update: None,
                input: Some(invariant_input(condition, body, body.instructions()[id.index()].inputs()[0])?),
                sum: None,
                data_type: product.data_type,
                contraction: product.contraction,
                width: product.channels,
                channels: 0,
            }
        };

        (pair.columns() <= 512).then_some(pair)
    }

    /// A pointwise use can replace the product in its own slot once all other readers have finished. Reductions
    /// complete before the next instruction. A deferred expression may read later, so transfer ownership through it
    /// only along a single-use chain that preserves the element index.
    pub(super) fn reuse_results<Extension: KernelExtension>(
        &mut self,
        region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
        uses: &mut [usize],
        depths: &[u8],
        accumulators: &HashMap<ValueId, AtomId>,
    ) {
        if self.placement.products.is_empty() {
            return;
        }

        let mut slots = vec![None; uses.len()];
        for (index, instruction) in region.instructions().iter().enumerate() {
            let &[output] = instruction.outputs() else { continue };
            let id = ValueId::new(region.id(), output);
            if let Some(product) = self.placement.products.get(&InstructionId::new(region.id(), index)) {
                if product.accumulator.is_none() {
                    slots[output.index()] = Some(id);
                }
                continue;
            }

            let KernelOperation::Portable(ArrayIrOperation::Array(operation)) = instruction.operation() else {
                continue;
            };

            if matches!(operation, ArrayOperation::Reduce(_)) {
                uses[instruction.inputs()[0].index()] -= 1;
            } else if arrays::is_pointwise(operation) && !accumulators.contains_key(&id) {
                for &input in instruction.inputs() {
                    if uses[input.index()] == 1
                        && let Some(slot) = slots[input.index()]
                        && region.atoms()[input.index()].r#type() == region.atoms()[output.index()].r#type()
                    {
                        slots[output.index()] = Some(slot);
                        if depths[output.index()] == 0 {
                            self.slots.insert(id, slot);
                        }
                        break;
                    }
                }
            }
        }
    }
}

impl Plan {
    /// Describes the physical operands and the output width of each native multiplication.
    pub(crate) fn product_description(&self, id: InstructionId) -> String {
        let product = &self.matrix.placement.products[&id];
        let instruction = match (product.scales, product.data_type) {
            (None, _) => "tcgen05",
            (Some(_), DataType::U8) => "tcgen05.mma.kind::mxf4nvf4",
            (Some(_), _) => "tcgen05.mma.kind::mxf8f6f4",
        };

        if let Some(pair) = self.paired.as_ref().and_then(|pipeline| pipeline.pair(id)) {
            return if pair.first().is_none() {
                format!(
                    "tcgen05, staged rows, {} contracted elements alternating between tensor memory columns {}..{} and \
                     {}..{}, resident sum in columns 0..{}",
                    pair.width(),
                    pair.intermediate(0),
                    pair.intermediate(1),
                    pair.intermediate(1),
                    pair.invariant(),
                    pair.channels(),
                )
            } else if pair.update() == Some(id) {
                format!("{instruction}, paired products, resident sum in tensor memory columns 0..{}", pair.channels())
            } else {
                let rows = if pair.update().is_some() {
                    "paired products"
                } else if pair.scaled() {
                    "row carries"
                } else {
                    "stored rows"
                };
                let offset = if pair.first() == Some(id) { 0 } else { pair.width() };
                let first = pair.intermediate(0) + offset;
                let second = pair.intermediate(1) + offset;
                format!(
                    "{}, {}, {} channels alternating between tensor memory columns {}..{} and {}..{}",
                    instruction,
                    rows,
                    pair.width(),
                    first,
                    first + pair.width(),
                    second,
                    second + pair.width(),
                )
            };
        }

        let left = if product.tensor_input { "tensor" } else { "shared" };
        let channels = product.width;
        let count = product.channels / channels;
        let mut description = format!("{instruction}, left in {left} memory, {count} × {channels} output channels");

        if let Some(sum) = self.matrix.placement.scaled_sum().filter(|sum| sum.product == id) {
            description.push_str(", resident sum");
            if sum.factors.is_some() {
                description.push_str(" with row and column factors");
            }
        }

        if let Some((groups, _)) = self.channel_groups
            && product.accumulator.is_some()
        {
            description.push_str(&format!(" across {groups} blocks"));
        }

        if let Some((product, reason)) = self.product_fallback
            && product == id
        {
            description.push_str(&format!(", unpaired ({reason})"));
        }

        description
    }

    /// Each portable product waits before returning. Equally shaped operand transports can therefore share storage even
    /// across loops. Keep the first instruction as their physical owner.
    pub(super) fn share_transports(&mut self) {
        let products = &mut self.matrix.placement.products;
        let mut owners = HashMap::new();
        let mut users = HashMap::<_, Vec<InstructionId>>::new();
        for (index, (id, buffers)) in self.instruction_scratch.iter().enumerate() {
            let Some(product) = products.get(id) else { continue };
            let width = if self.matrix.tiles.contains_key(id) { 0 } else { product.width };
            let layout = (product.data_type, product.contraction, product.tensor_input, width);
            let owner = *owners.entry(layout).or_insert(index);
            if index != owner {
                self.matrix.transports.insert(*id, self.instruction_scratch[owner].0);
            }
            if product.scales.is_some() {
                users.entry((owner, buffers.len() - 1, id.region())).or_default().push(*id);
            }
        }

        // A varying input would overwrite the packed bytes. Otherwise only distinct pairs of elements and signs
        // need separate slots. Sibling loops still share every transport, including the extra packed inputs.
        for ((owner, right, _), ids) in users {
            let invariant = ids.iter().all(|id| products[id].scales.unwrap().packed.is_some());
            let mut slots = HashMap::new();
            for id in ids {
                let packed = &mut products.get_mut(&id).unwrap().scales.as_mut().unwrap().packed;
                if !invariant {
                    *packed = None;
                    continue;
                }

                // Insert extra left inputs just before the right input, leaving the scales and any signs in place.
                let input = packed.as_mut().unwrap();
                let next = if slots.is_empty() { 0 } else { right + slots.len() - 1 };
                input.slot = *slots.entry((input.values, input.signs)).or_insert(next);
            }

            let buffers = &mut self.instruction_scratch[owner].1;
            while buffers.len() < right + slots.len() {
                buffers.insert(right, buffers[0].clone());
            }
        }
    }

    /// Drops optional packed copies before narrowing a matrix product. All users of the shared transport must
    /// resume packing their left inputs, including the one that had the original slot.
    pub(super) fn release_packed_inputs(&mut self) -> bool {
        let placement = &mut self.matrix.placement;
        let mut packed = placement.products.values().filter_map(|product| product.scales?.packed);
        if !packed.any(|input| input.slot != 0) {
            return false;
        }

        for (id, buffers) in &mut self.instruction_scratch {
            if placement.products.get(id).is_some_and(|product| product.scales.is_some()) {
                *buffers = placement.transports(*id, false);
            }
        }

        for scales in placement.products.values_mut().filter_map(|product| product.scales.as_mut()) {
            scales.packed = None;
        }

        true
    }

    /// If the shared transports do not fit, try moving the left-hand side input into tensor memory by narrowing the
    /// result. Then halve the largest remaining right transport, breaking ties in instruction order.
    pub(super) fn split_product(&mut self) -> bool {
        let placement = &mut self.matrix.placement;
        if let Some(widths) = placement.fallback.take() {
            placement.assign(widths);
            for (id, buffers) in &mut self.instruction_scratch {
                if placement.contains(*id) {
                    *buffers = placement.transports(*id, self.matrix.tiles.contains_key(id));
                }
            }
            return true;
        }

        let products = &mut placement.products;
        let largest = self
            .instruction_scratch
            .iter_mut()
            .filter_map(|(id, buffers)| {
                let product = products.get(id)?;
                (product.width > 32 && !self.matrix.tiles.contains_key(id)).then_some((
                    *id,
                    buffers,
                    product.width * product.contraction,
                ))
            })
            .max_by_key(|(_, _, count)| *count);

        let Some((id, buffers, _)) = largest else { return false };

        let product = products.get_mut(&id).unwrap();
        product.width /= 2;

        for (&other, &owner) in &self.matrix.transports {
            if owner == id {
                products.get_mut(&other).unwrap().width /= 2;
            }
        }

        *buffers = placement.transports(id, false);
        true
    }

    /// A full sum can exceed the block's budget even after narrowing its operand transports. In that case, trace the
    /// first output back through exclusive product sums to a zero initializer. Independent blocks can recompute the
    /// read-only work and accumulate disjoint output columns, preserving the order of each sum.
    pub(super) fn partition_sum<Extension: KernelExtension>(
        &mut self,
        kernel: &VerifiedKernel<'_, Extension>,
    ) -> Option<()> {
        let placement = &self.matrix.placement;
        if self.channel_groups.is_some_and(|(_, width)| width == 32)
            || !placement.products.values().any(|product| product.accumulator.is_some())
        {
            return None;
        }

        let entry = kernel.definition().body().entry_region_ref();
        let call = kernel.definition().operation();
        let first = entry.instructions().iter().position(|instruction| {
            matches!(instruction.operation(), KernelOperation::Portable(ArrayIrOperation::ReferenceWrite(_)))
        })?;
        let (instructions, stores) = entry.instructions().split_at(first);
        let store = &stores[0];

        // Only the first group writes independent statistics. Restrict the suffix to reshapes and stores to other
        // write-only parameters. Overlapping sequential windows must never give the same column to different blocks.
        for (position, instruction) in stores.iter().enumerate() {
            match instruction.operation() {
                KernelOperation::Portable(ArrayIrOperation::ReferenceWrite(write)) => {
                    let reference = instruction.inputs()[0];
                    let index = entry.input_ids().iter().position(|&input| input == reference)?;
                    let output = &call.parameters()[index];
                    if !write.transforms().is_empty()
                        || output.access() != KernelParameterAccess::WriteOnly
                        || position == 0 && output.mapping().tiling_counts(call.grid()).is_none()
                        || position != 0 && reference == store.inputs()[0]
                    {
                        return None;
                    }
                }
                KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Reshape(_))) => {}
                _ => return None,
            }
        }

        let uses = atom_use_counts(entry);

        // The output may normalize each row and convert its element type. No other operation can observe a partial sum.
        let mut value = store.inputs()[1];
        let mut narrowed = Vec::new();
        let mut channels = None;
        let mut tiles = Vec::new();
        let mut products = Vec::new();
        for instruction in instructions.iter().rev() {
            let position = instruction.outputs().iter().position(|&output| output == value);
            if position.is_some() && uses[value.index()] != 1 {
                return None;
            }

            match (instruction.operation(), position) {
                (
                    KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::ConvertElementType(_))),
                    Some(_),
                ) if channels.is_none() && narrowed.is_empty() => {
                    narrowed.push(value);
                    value = instruction.inputs()[0];
                }
                (KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Div(_))), Some(_))
                    if channels.is_none() && row_factors(entry, instruction.inputs()[1]) =>
                {
                    narrowed.push(value);
                    value = instruction.inputs()[0];
                }
                (KernelOperation::Portable(ArrayIrOperation::While(_)), Some(position)) => {
                    let condition = entry.with_id(instruction.regions()[0]).ok()?;
                    let body = entry.with_id(instruction.regions()[1]).ok()?;
                    if !condition
                        .instructions()
                        .iter()
                        .chain(body.instructions())
                        .all(|instruction| read_only(instruction.operation()))
                    {
                        return None;
                    }

                    let (id, sum) = placement.loop_sum(condition, body)?;
                    if sum.position != position {
                        return None;
                    }

                    let product = &placement.products[&id];
                    channels = Some(product.channels);
                    products.push(id);

                    if let Some(layout) = self.matrix.tiles.get(&id) {
                        if !layout.contiguous_columns() {
                            return None;
                        }
                        tiles.push((layout.source(), product.contraction));
                    } else {
                        let right = body.instructions()[id.index()].inputs()[1];
                        let uses = body.instructions().iter().flat_map(Instruction::inputs).chain(body.output_ids());
                        if uses.filter(|&&input| input == right).count() == 1
                            && body.instructions().iter().any(|op| {
                                matches!(op.operation(), KernelOperation::TileLoad(_)) && op.outputs() == [right]
                            })
                        {
                            tiles.push((ValueId::new(body.id(), right), 1));
                        }
                    }

                    value = instruction.inputs()[position];
                }
                (KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Zero(_))), Some(_)) => {
                    narrowed.push(value);
                }
                (operation, None) if read_only(operation) => {}
                _ => return None,
            }
        }

        if narrowed.last() != Some(&value) {
            return None;
        }

        // Try the largest groups first. All products in the chain already fit the smallest native width.
        let channels = channels?;
        let width = self.channel_groups.map_or(channels, |(_, width)| width) / 2;
        if width < 32 || self.parallel_count > i32::MAX as usize / 2 {
            return None;
        }

        // Scalar views at the store inherit the narrowed shape from the sum.
        for atom in narrowed {
            let owner = ValueId::new(entry.id(), atom);
            if let Ok(index) = self.storage.binary_search_by_key(&owner, |(id, _)| *id) {
                let (_, array) = &mut self.storage[index];
                *array = ArrayType::new_static(array.data_type(), [128, width]);
            }
        }

        // A single-use right-hand side tile needs only the columns consumed by this block. In a packed tile all cells
        // for those columns form one contiguous interval of a single physical row.
        for id in products {
            let product = self.matrix.placement.products.get_mut(&id).unwrap();
            product.width = product.width.min(width);
        }

        for (tile, stride) in tiles {
            let index = self.storage.binary_search_by_key(&tile, |(id, _)| *id).unwrap();
            let array = &mut self.storage[index].1;
            if let Some(pipeline) = self.pipelines.get_mut(&tile.region())
                && let Some(bytes) = pipeline.partition(tile, width, stride)
            {
                *array = ArrayType::new_static(DataType::U8, [bytes]);
            } else {
                let rows = array.static_shape().unwrap().dimensions()[0];
                *array = ArrayType::new_static(array.data_type(), [rows, width * stride]);
            }
        }

        self.parallel_count *= 2;
        self.channel_groups = Some((channels / width, width));

        Some(())
    }
}

/// Destination of one logical matrix product, shared across its channel intervals.
pub(super) enum ProductOutput<'a, 'c, 't> {
    /// A materialized result with optional row factors applied at the store.
    Array(Reference<'c, 't>, Vec<&'a Reference<'c, 't>>),

    /// A resident sum updated directly or after applying one `F32` factor per row and one per column.
    Sum(Option<[&'a Buffer<'c, 't>; 2]>),
}

/// Native allocations held across grid iterations and a distinct completion identity per issued product.
#[derive(Default)]
pub(super) struct Products<'c, 't> {
    /// Physical result, optional packed left-hand side input and both sets of scales.
    slots: [Option<Tmem<'c, 't>>; 4],

    /// Left scale views at nonzero offsets in the shared scale allocation.
    scales: HashMap<usize, Tmem<'c, 't>>,

    /// Number of completion tokens emitted so far.
    issued: usize,
}

impl<'c, 't> Lowering<'c, 't> {
    /// Advances a tile's second axis to the interval owned by this channel group.
    pub(super) fn shift_channels(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        starts: &mut [KernelValue<'c, 't>],
        stride: usize,
    ) -> Result<(), Error> {
        let mut first = self.first_channel.unwrap();
        if stride != 1 {
            let stride = self.index(block, stride)?;
            first = append(block, arith::muli(first, stride, self.location)?)?;
        }
        starts[1] = append(block, arith::addi(starts[1], first, self.location)?)?;
        Ok(())
    }

    /// Reserves the widest allocation first to preserve the native allocation order.
    pub(super) fn allocate_products(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        placement: &Placement,
    ) -> Result<(), Error> {
        self.current_instruction = placement.products.keys().min().copied();
        // Each disjoint interval needs its own initialization and pending-reader checks in replay.
        for &column in &placement.scale_offsets {
            let event = SynchronizationEvent::AllocateTensorMemory { value: scale_slot(column) };
            for thread in 0..32 {
                self.record_synchronization(None, thread, event.clone())?;
            }
        }

        let mut order = [0, 1, 2, 3];
        order.sort_by_key(|&index| Reverse(placement.columns[index]));
        for index in order {
            let width = placement.columns[index];
            if width > 0 {
                let owner = slot(index);
                let address = self.storage[&owner].memref();
                self.products.slots[index] = Some(self.tmem_allocate(block, owner, width, address, None)?);
            }
        }

        self.current_instruction = None;

        Ok(())
    }

    /// Retains the caller's window for invariant matrices and swaps the axes of an unmaterialized transpose.
    pub(super) fn matrix_reference(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        input: &Lowered<'c, 't>,
    ) -> Result<Reference<'c, 't>, Error> {
        if let Lowered::Reference(window) = input {
            return Ok(window.clone());
        }

        let array = input.array();
        if let Storage::View(view) = &array.storage
            && let ScalarView::Array { operation: ArrayOperation::Transpose(_), inputs } = view.as_ref()
        {
            let mut window = self.reference(block, inputs[0].clone())?;
            window.shape.swap(0, 1);
            window.strides.swap(0, 1);
            window.valid_extents.swap(0, 1);
            return Ok(window);
        }
        self.reference(block, array.clone())
    }

    /// Seeds the sum even for a zero-trip loop. The invariant input and the sum can belong to different products.
    pub(super) fn begin_product_loop<Extension: KernelExtension>(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        matrix: &MatrixPlan,
        body: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
        carries: &[Lowered<'c, 't>],
    ) -> Result<Option<(Tmem<'c, 't>, Reference<'c, 't>)>, Error> {
        let placement = &matrix.placement;
        if placement.products.is_empty() {
            return Ok(None);
        }

        let mut result = None;
        let mut stored_input = false;
        let mut packed = HashSet::new();
        for index in 0..body.instructions().len() {
            let id = InstructionId::new(body.id(), index);
            let Some(product) = placement.products.get(&id) else { continue };
            if let Some(scales) = product.scales {
                let transport = matrix.transports.get(&id).copied().unwrap_or(id);
                for (side, position) in scales.invariant.into_iter().enumerate() {
                    if let Some(position) = position {
                        let source = self.matrix_reference(block, &carries[position])?;
                        let column = if side == 0 { scales.first_column } else { 0 };
                        self.copy_product_scales(block, &source, side, column, transport)?;
                    }
                }

                if let Some(input) = scales.packed
                    && packed.insert((transport, input.slot))
                {
                    // A second product can replace the tensor memory scales. Fold any signs into the bytes
                    // now and finish reading them before another copy reuses their shared slot.
                    let signs = if let Some(position) = input.signs {
                        if scales.invariant[0].is_none() {
                            let source = self.matrix_reference(block, &carries[position])?;
                            self.copy_product_scales(block, &source, 0, 0, transport)?;
                        }
                        self.left_scales(scales.first_column).scale_signs().cloned()
                    } else {
                        None
                    };
                    let left = self.matrix_reference(block, &carries[input.values])?;
                    let buffer = self.instruction_scratch[&transport][input.slot];
                    self.tmem_pack(block, &left, buffer, 0, 1, signs.as_ref())?;
                    self.barrier(block)?;
                }
            }

            if let Some((position, start)) = product.resident_sum {
                let output = self.reference(block, carries[position].array().clone())?;
                let allocation = self.products.slots[0].as_ref().unwrap();
                let sum = self.tmem_slice(block, allocation, start, output.shape[1])?;
                self.tmem_store(block, &output, &sum)?;
                result = Some((sum, output));
            }

            if !stored_input && let Some((position, start)) = product.resident_input {
                let left = self.matrix_reference(block, &carries[position])?;
                let allocation = self.products.slots[1].as_ref().unwrap();
                let input = self.tmem_slice(block, allocation, start, product.contraction / 2)?;
                self.tmem_store(block, &left, &input)?;
                stored_input = true;
            }
        }

        if result.is_some() || stored_input {
            self.barrier(block)?;
        }

        Ok(result)
    }

    /// The matrix issue performs the entire update. Only the seed and final store need separate code.
    pub(super) fn scaled_sum_instruction<Extension: KernelExtension>(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        plan: &ScaledSum,
        instruction: &Instruction<KernelOperation<Extension>>,
        values: &mut [Option<Lowered<'c, 't>>],
    ) -> Result<bool, Error> {
        let id = self.current_instruction.unwrap();
        if id == plan.seed {
            let sum = self.products.slots[1].clone().unwrap();
            self.tmem_initialize_sum(block, &sum, &plan.initial, values)?;
            values[instruction.outputs()[0].index()] = Some(Lowered::Tmem(sum));
        } else if id.region() == plan.product.region()
            && (plan.product.index() + 1..=plan.addition()).contains(&id.index())
        {
            if id.index() == plan.addition() {
                values[instruction.outputs()[0].index()] = values[instruction.inputs()[0].index()].clone();
            }
        } else if id.region() == plan.seed.region() && plan.outputs.instructions().any(|index| index == id.index()) {
            if instruction.outputs().is_empty() {
                let sum = self.products.slots[1].clone().unwrap();
                self.tmem_store_sum(block, &sum, &plan.outputs, values)?;
            }
        } else {
            return Ok(false);
        }
        Ok(true)
    }

    /// Issues one product at a time and writes each channel interval using the original full row strides.
    pub(super) fn product(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        matrix: &MatrixPlan,
        [left, right]: [Reference<'c, 't>; 2],
        scales: Option<[Reference<'c, 't>; 2]>,
        output: ProductOutput<'_, 'c, 't>,
        mut independent: Option<IndependentArray<'_, 'c, 't>>,
    ) -> Result<Lowered<'c, 't>, Error> {
        let id = self.current_instruction.unwrap();
        let product = &matrix.placement.products[&id];
        let tile = matrix.tiles.get(&id).copied();
        let transport = matrix.transports.get(&id).copied().unwrap_or(id);
        if let Some([left, _]) = &scales
            && product.scales.unwrap().invariant[0].is_none()
        {
            self.copy_product_scales(block, left, 0, 0, transport)?;
        }

        // The issue barrier publishes both tensor memory stores and the packed right-hand side input together.
        let left = if product.tensor_input {
            let allocation = self.products.slots[1].as_ref().unwrap();
            let start = product.resident_input.map_or(0, |(_, start)| start);
            let input = self.tmem_slice(block, allocation, start, product.contraction / 2)?;
            if product.resident_input.is_none() {
                self.tmem_store(block, &left, &input)?;
            }
            Lowered::Tmem(input)
        } else {
            Lowered::Reference(left)
        };

        let (channels, direct) = match &output {
            ProductOutput::Array(array, _) => (array.shape[1], false),
            ProductOutput::Sum(factors) => (product.channels, factors.is_none()),
        };

        let mut right = right;
        if let Some(first) = self.first_channel
            && product.accumulator.is_some()
            && tile.is_none()
            && right.shape[1] != channels
        {
            let stride = self.index(block, right.strides[1])?;
            let shift = append(block, arith::muli(first, stride, self.location)?)?;
            right.offset = append(block, arith::addi(right.offset, shift, self.location)?)?;
        }

        let mut packed_left = product.scales.and_then(|scales| scales.packed.map(|input| input.slot));
        for start in (0..channels).step_by(product.width) {
            let mut right = right.clone();
            let offset = self.index(block, start)?;
            if tile.is_none() {
                let axis = usize::from(product.data_type != DataType::U8);
                let shift =
                    if right.strides[axis] == 1 { offset } else { self.index(block, start * right.strides[axis])? };
                right.offset = append(block, arith::addi(right.offset, shift, self.location)?)?;
                right.shape[axis] = product.width;
            }
            let interval = if let ProductOutput::Array(array, factors) = &output {
                let mut array = array.clone();
                array.offset = append(block, arith::addi(array.offset, offset, self.location)?)?;
                array.shape[1] = product.width;
                Some((array, factors))
            } else {
                None
            };

            let allocation = self.products.slots[usize::from(direct)].as_ref().unwrap();
            let column = if direct { start } else { product.resident_sum.map_or(0, |(_, first)| first + start) };
            let destination = self.tmem_slice(block, allocation, column, product.width)?;
            if product.accumulator.is_some() && product.resident_sum.is_none() {
                self.tmem_store(block, &interval.as_ref().unwrap().0, &destination)?;
            }

            let scale_inputs = if let Some([_, source]) = &scales {
                if product.scales.unwrap().invariant[1].is_none() {
                    let mut source = source.clone();
                    if product.width != product.channels {
                        let shift = self.index(block, start * source.strides[0])?;
                        source.offset = append(block, arith::addi(source.offset, shift, self.location)?)?;
                        source.shape[0] = product.width;
                        if let Some(ArrayReferenceTransform::Slice { axes }) = &mut source.static_transform {
                            let row = &mut axes[0];
                            *row = ArraySliceAxis::new(row.start() + start * row.stride(), product.width, row.stride());
                        }
                    }
                    self.copy_product_scales(block, &source, 1, 0, transport)?;
                }
                let left = self.left_scales(product.scales.unwrap().first_column);
                Some([left.clone(), self.products.slots[3].clone().unwrap()])
            } else {
                None
            };

            let token = self.tmem_mma(
                block,
                &left,
                &right,
                &destination,
                slot(5 + self.products.issued),
                self.storage[&slot(4)].memref(),
                transport,
                packed_left,
                tile.map(|layout| layout.with_column_offset(start)),
                direct || product.accumulator.is_some(),
                scale_inputs.as_ref(),
            )?;

            // Every channel interval reads the same left input. The first issue packed it into slot zero unless the
            // loop already provided a private copy.
            if !product.tensor_input {
                packed_left.get_or_insert(0);
            }

            self.products.issued += 1;
            self.tmem_commit(block, &token)?;

            // The first wait also publishes the independent result, including when channels require several issues.
            if let Some(array) = independent.take() {
                self.array(block, array.operation, &array.inputs, &array.output)?;
            }

            self.tmem_wait(block, &token)?;
            if let ProductOutput::Sum(Some([row, column])) = output {
                let sum = self.products.slots[1].clone().unwrap();
                self.tmem_update_sum(block, &destination, &sum, start, row, column)?;
            } else if product.resident_sum.is_none()
                && let Some((array, factors)) = interval
            {
                self.tmem_load(block, &destination, &array, factors)?;
            }
        }

        match output {
            ProductOutput::Array(array, _) => {
                if product.resident_sum.is_none() {
                    self.cluster_gather_rows(block, &array.buffer)?;
                }
                Ok(Lowered::Array(array.buffer))
            }
            ProductOutput::Sum(_) => Ok(Lowered::Tmem(self.products.slots[1].clone().unwrap())),
        }
    }

    /// Returns the scale interval selected for this product's left input.
    fn left_scales(&self, column: usize) -> &Tmem<'c, 't> {
        if column == 0 { self.products.slots[2].as_ref().unwrap() } else { &self.products.scales[&column] }
    }

    /// Publishes a scale tile before reusing its shared transport or reading it in the product.
    fn copy_product_scales(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        source: &Reference<'c, 't>,
        side: usize,
        column: usize,
        transport: InstructionId,
    ) -> Result<(), Error> {
        let owner = if column == 0 { slot(2 + side) } else { scale_slot(column) };
        let allocation = self.products.slots[2 + side].as_ref().unwrap();
        let destination = if column == 0 {
            allocation.clone()
        } else {
            let width = tmem::scale_width(source.shape[0], source.shape[1]);
            self.tmem_slice(block, allocation, column, width)?
        };

        let data_type = source.buffer.r#type.data_type();
        let array = ArrayType::new_static(data_type, source.shape.clone());
        for plan in &mut self.synchronization {
            plan.describe_scale(owner, array.clone());
        }
        let scratch = &self.instruction_scratch[&transport];
        let signs = (data_type == DataType::F8E4M3FN).then(|| Buffer {
            owner,
            storage: Storage::Shared(scratch[2 + side]),
            r#type: array.with_data_type(DataType::U8),
        });
        let destination = destination.with_scale_signs(owner, signs);

        let token = self.tmem_scale_copy(
            block,
            source,
            &destination,
            slot(5 + self.products.issued),
            self.storage[&slot(4)].memref(),
            scratch[1],
            side == 0 && self.cluster_rank.is_some(),
        )?;

        self.products.issued += 1;

        self.tmem_commit(block, &token)?;
        self.tmem_wait(block, &token)?;

        if column == 0 {
            self.products.slots[2 + side] = Some(destination);
        } else {
            self.products.scales.insert(column, destination);
        }

        Ok(())
    }

    /// Retires the reserved columns after every output has been copied out.
    pub(super) fn release_products(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        placement: &Placement,
    ) -> Result<(), Error> {
        self.current_instruction = placement.products.keys().max().copied();

        for index in (0..self.products.slots.len()).rev() {
            if let Some(value) = self.products.slots[index].take() {
                self.tmem_release(block, &value)?;
            }
        }

        for &column in &placement.scale_offsets {
            let event = SynchronizationEvent::ReleaseTensorMemory { value: scale_slot(column) };
            for thread in 0..32 {
                self.record_synchronization(None, thread, event.clone())?;
            }
        }

        self.current_instruction = None;

        Ok(())
    }
}

/// Uses the launch's reserved region for physical slots without a source-level result.
pub(super) fn slot(index: usize) -> ValueId {
    ValueId::new(RegionId::new(usize::MAX), AtomId::new(index))
}

/// Scale intervals use the high end of the launch region, opposite the completion tokens.
fn scale_slot(column: usize) -> ValueId {
    slot(usize::MAX - column)
}

/// Returns the position of an input that the loop never changes and that its condition does not read.
fn invariant_input<Extension: KernelExtension>(
    condition: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
    body: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
    left: AtomId,
) -> Option<usize> {
    let input = body.input_ids().iter().position(|&atom| atom == left)?;
    let read = condition
        .instructions()
        .iter()
        .any(|instruction| instruction.inputs().contains(&condition.input_ids()[input]));
    (body.output_ids()[input] == left && !read).then_some(input)
}

/// Only a product pipeline admits a store in the loop, since its rows always cover the complete tile.
fn stores_tile<Extension: KernelExtension>(operation: &KernelOperation<Extension>) -> bool {
    matches!(operation, KernelOperation::TileStore(_))
}

/// A column vector broadcasts over any nonempty subset of the output channels.
fn row_factors<Extension: KernelExtension>(
    region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
    atom: AtomId,
) -> bool {
    region.atoms()[atom.index()]
        .r#type()
        .as_array_type()
        .unwrap()
        .static_shape()
        .is_some_and(|shape| shape.dimensions() == [128, 1])
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;

    use pretty_assertions::assert_eq;

    use ryft_core::{Context as CoreContext, Nvfp4GlobalScaling, Nvfp4ScaleSelection, ReferenceRead, ReferenceWrite};
    use ryft_kernels::KernelOperation::Extension;
    use ryft_kernels::{
        Grid, KernelCallOperation, KernelCompiler, KernelCompilerConfiguration, KernelDefinition, KernelParameter,
        KernelSchedule, KernelSetting,
    };
    use ryft_macros::kernel;
    use ryft_mlir::{Context, Operation as MlirOperation};

    use crate::kernels::gpu::Compiler;
    use crate::kernels::gpu::authoring::tmem_scaled_matmul;
    use crate::kernels::gpu::lowering::tests::{
        assert_serializes, double_projection_definition, integer_constant, loop_id, producer,
    };
    use crate::kernels::gpu::quantization::{mxfp8_quantize, nvfp4_quantize};
    use crate::kernels::gpu::tests::{named_operations, operations, projection_definition};
    use crate::kernels::gpu::tmem::TmemOperation;

    use super::*;

    /// Multiplies two ordinary matrices in the presence of explicit allocations.
    fn product(contraction: usize, channels: usize, fixed: &[u16]) -> KernelDefinition<GpuOperation> {
        let operation = DotOperation::matmul().with_accumulation_type(DataType::F32);
        let dot = ArrayIrOperation::Array(ArrayOperation::Dot(operation));
        placed_product(
            KernelOperation::Portable(dot),
            [
                ArrayType::new_static(DataType::BF16, [128, contraction]),
                ArrayType::new_static(DataType::BF16, [contraction, channels]),
            ],
            channels,
            fixed,
        )
    }

    /// Keeps the requested allocations live until the product has written its complete output.
    fn placed_product(
        operation: KernelOperation<GpuOperation>,
        inputs: impl IntoIterator<Item = ArrayType>,
        channels: usize,
        fixed: &[u16],
    ) -> KernelDefinition<GpuOperation> {
        let mut parameters = inputs
            .into_iter()
            .map(|array| KernelParameter::whole_array(array, KernelParameterAccess::ReadOnly).unwrap())
            .collect::<Vec<_>>();
        let output = ArrayType::new_static(DataType::F32, [128, channels]);
        parameters.push(KernelParameter::whole_array(output, KernelParameterAccess::WriteOnly).unwrap());
        let call = KernelCallOperation::new(Grid::empty(), parameters).unwrap();
        KernelDefinition::trace(call, |(references, _)| {
            let context = references[0].context();
            let mut allocations = Vec::new();
            for &columns in fixed {
                let allocate = TmemOperation::Allocate { rows: 128, columns };
                allocations.push(context.bind(Extension(GpuOperation::Tmem(allocate)), vec![], &[])?.remove(0));
            }

            let (output, inputs) = references.split_last().unwrap();
            let inputs = inputs.iter().map(|input| input.read()).collect::<Result<Vec<_>, _>>()?;
            let result = context.bind(operation, vec![], &inputs)?;
            output.write(&result[0])?;

            for allocation in allocations {
                context.bind(Extension(GpuOperation::Tmem(TmemOperation::Release)), vec![], &[allocation])?;
            }
            Ok(())
        })
        .unwrap()
    }

    #[test]
    fn test_placement_reserve() {
        let target = Target::new(10, 0)
            .unwrap()
            .with_threads_per_block(128)
            .unwrap()
            .with_maximum_shared_memory_bytes(227 * 1024)
            .unwrap();
        let options = Options::default().with_mma(Mma::Tmem);
        let schedule = KernelSchedule::new();

        // A 256-channel result leaves space for one persistent 128-column input and an independent 128-column
        // allocation. With another 128 columns live, the full product still fits by packing the left-hand side input in
        // shared memory. A 512-channel result needs at least two issues even without competing allocations.
        for (fixed, channels, left, splits) in [
            (&[128][..], 256, "tensor", 1),
            (&[128, 128], 256, "shared", 1),
            (&[128, 128, 128], 256, "shared", 2),
            (&[], 512, "tensor", 2),
        ] {
            let definition = product(256, channels, fixed);
            let kernel = definition.verify().unwrap();
            let report = Compiler.report(&kernel, &target, &options, &schedule);
            assert_eq!(report.settings()["mma"], KernelSetting::Applied("tcgen05".into()));
            let width = channels / splits;
            let expected = format!("tcgen05, left in {left} memory, {splits} × {width} output channels");
            let index = fixed.len() + 2;
            assert_eq!(report.settings()[&format!("instruction[{index}]")], KernelSetting::Applied(expected));

            let context = Context::new();
            let module = Compiler.module(&context, &kernel, &target, &options, &schedule).unwrap();
            let mut commits = 0;
            let mut widths = Vec::new();
            for operation in operations(&module) {
                match operation.name().as_str().unwrap() {
                    "nvvm.tcgen05.alloc" => widths.push(integer_constant(operation.operand_value(1).unwrap())),
                    "nvvm.tcgen05.commit" => commits += 1,
                    "llvm.call_intrinsic" => {
                        assert_eq!(
                            operation.string_attribute("intrin").unwrap().string().as_str().unwrap(),
                            format!("llvm.nvvm.tcgen05.mma.{left}"),
                        );
                    }
                    _ => {}
                }
            }
            assert_eq!(commits, splits);
            assert!(widths.windows(2).all(|pair| pair[0] >= pair[1]));
            assert!(widths.iter().sum::<i64>() <= 512);
            assert_serializes(&module);
        }

        let full = product(256, 256, &[256, 256]);
        let full = full.verify().unwrap();
        assert!(matches!(
            Plan::new(&full, &target, &options, &schedule).map_err(Error::into_cause),
            Err(Error::Unsupported { operation: "dot", reason })
                if reason == "a tensor memory reservation requires 256 columns but only 0 are available",
        ));
        let report = Compiler.report(&full, &target, &options, &schedule);
        for key in ["mma", "instruction[4]"] {
            assert!(matches!(&report.settings()[key], KernelSetting::Rejected { reason, .. }
                if reason.contains("requires 256 columns but only 0 are available")));
        }
    }

    #[test]
    fn test_placement_reserve_block_scaled() {
        let target = Target::new(10, 0).unwrap().with_threads_per_block(128).unwrap();
        let options = Options::default().with_mma(Mma::Tmem);
        let schedule = KernelSchedule::new();
        let context = Context::new();
        let definition = |fixed: &[u16]| {
            placed_product(
                Extension(GpuOperation::BlockScaledMatmul),
                [
                    ArrayType::new_static(DataType::U8, [128, 32]),
                    ArrayType::new_static(DataType::U8, [256, 32]),
                    ArrayType::new_static(DataType::F8E4M3FN, [128, 4]),
                    ArrayType::new_static(DataType::F8E4M3FN, [256, 4]),
                ],
                256,
                fixed,
            )
        };

        // Each reservation must be at least as wide as the 128-column allocation that follows it. This leaves exactly
        // 128 columns for the accumulator. Only the right-hand side scales change at the split.
        let split = definition(&[128]);
        let kernel = split.verify().unwrap();
        let report = Compiler.report(&kernel, &target, &options, &schedule);
        assert_eq!(
            report.settings()["instruction[5]"],
            KernelSetting::Applied("tcgen05.mma.kind::mxf4nvf4, left in shared memory, 2 × 128 output channels".into()),
        );
        let module = Compiler.module(&context, &kernel, &target, &options, &schedule).unwrap();
        let widths = named_operations::<4>(&module, "nvvm.tcgen05.alloc");
        assert_eq!(widths.map(|op| integer_constant(op.operand_value(1).unwrap())), [128; 4]);
        let [_, _, _] = named_operations(&module, "nvvm.tcgen05.cp");
        let [_, _, _, _, _] = named_operations(&module, "nvvm.mbarrier.try_wait.parity");
        let [_, _, _, _] = named_operations(&module, "nvvm.tcgen05.dealloc");
        assert_serializes(&module);

        let full = definition(&[128, 32]);
        let kernel = full.verify().unwrap();
        let report = Compiler.report(&kernel, &target, &options, &schedule);
        assert!(matches!(&report.settings()["instruction[6]"], KernelSetting::Rejected { reason, .. }
            if reason.contains("the accumulator and both scales require 384 columns but only 352 are available")));
    }

    #[test]
    fn test_placement_plan_scaled_sum() {
        #[kernel(crate = "ryft_kernels", extension = GpuOperation)]
        fn sum(
            #[input(data_type = F8E4M3FN, rank = 2)] left: &Array,
            #[input(data_type = F8E4M3FN, rank = 2)] right: &Array,
            #[input(data_type = F8E8M0FNU, rank = 2)] left_scales: &Array,
            #[input(data_type = F8E8M0FNU, rank = 2)] right_scales: &Array,
            #[input(data_type = F8E4M3FN, rank = 2)] values: &Array,
            #[input(data_type = F8E8M0FNU, rank = 2)] value_scales: &Array,
            #[output(data_type = F32, shape = [128, values.shape()[1]])] output: &mut Array,
        ) {
            let mut total = zeros::<f32>([128, values.shape()[1]]);
            for index in 0..3 {
                let product = tmem_scaled_matmul(left.load(), right.load(), left_scales.load(), right_scales.load());
                let (elements, scales) = mxfp8_quantize(product);
                total += tmem_scaled_matmul(elements, values.load(), scales, value_scales.load());
            }
            output.store(total);
        }

        let context = Context::new();
        let target = Target::new(10, 0)
            .unwrap()
            .with_threads_per_block(128)
            .unwrap()
            .with_maximum_shared_memory_bytes(227 * 1024)
            .unwrap();
        let options = Options::default().with_mma(Mma::Tmem);
        let schedule = KernelSchedule::new();

        // The 128-column sum fits beside the first product. A 256-column sum needs its own allocation.
        for (channels, columns) in [(128, [256, 0, 32, 32]), (256, [32, 256, 32, 32])] {
            let definition = sum::definition(
                &ArrayType::new_static(DataType::F8E4M3FN, [128, 32]),
                &ArrayType::new_static(DataType::F8E4M3FN, [32, 32]),
                &ArrayType::new_static(DataType::F8E8M0FNU, [128, 1]),
                &ArrayType::new_static(DataType::F8E8M0FNU, [32, 1]),
                &ArrayType::new_static(DataType::F8E4M3FN, [32, channels]),
                &ArrayType::new_static(DataType::F8E8M0FNU, [channels, 1]),
            )
            .unwrap();
            let kernel = definition.verify().unwrap();
            let plan = Plan::new(&kernel, &target, &options, &schedule).unwrap();
            assert_eq!(plan.matrix.placement.columns, columns);

            let module = Compiler.module(&context, &kernel, &target, &options, &schedule).unwrap();
            let [first, update] = named_operations(&module, "llvm.call_intrinsic");
            assert_eq!(integer_constant(first.operand_value(4).unwrap()), 0);
            assert_ne!(integer_constant(update.operand_value(4).unwrap()), 0);
            assert_serializes(&module);

            // A smaller transport splits the update without spilling the sum between its two halves.
            if channels == 256 {
                let limited = schedule.with_maximum_scratch_bytes(plan.shared_memory.bytes - 1);
                let module = Compiler.module(&context, &kernel, &target, &options, &limited).unwrap();
                let [_, first, second] = named_operations(&module, "llvm.call_intrinsic");
                assert_ne!(integer_constant(first.operand_value(4).unwrap()), 0);
                assert_ne!(integer_constant(second.operand_value(4).unwrap()), 0);
                let pointer = producer(second.operand_value(0).unwrap());
                let address = producer(pointer.operand_value(0).unwrap());
                assert_eq!(integer_constant(address.operand_value(1).unwrap()), 128);
                assert_serializes(&module);
            }
        }
    }

    #[test]
    fn test_placement_plan_packed_inputs() {
        #[kernel(crate = "ryft_kernels", extension = GpuOperation)]
        fn projections(
            #[input(data_type = F8E4M3FN, rank = 2)] left: &Array,
            #[input(data_type = F8E4M3FN, rank = 2)] other: &Array,
            #[input(data_type = F8E4M3FN, rank = 2)] right: &Array,
            #[input(data_type = F8E8M0FNU, rank = 2)] left_scales: &Array,
            #[input(data_type = F8E8M0FNU, rank = 2)] right_scales: &Array,
            #[output(data_type = F32, shape = [128, 32])] output: &mut Array,
        ) {
            let first = left.load();
            let second = other.load();
            let mut total = zeros::<f32>([128, 32]);
            for index in 0..3 {
                let matrix = right.load();
                let rows = left_scales.load();
                let columns = right_scales.load();
                let product = tmem_scaled_matmul(first, matrix, rows, columns);
                total += product + tmem_scaled_matmul(second, matrix, rows, columns);
            }
            for index in 0..3 {
                let matrix = right.load();
                let rows = left_scales.load();
                let columns = right_scales.load();
                let product = tmem_scaled_matmul(first, matrix, rows, columns);
                total += product + tmem_scaled_matmul(other.load(), matrix, rows, columns);
            }
            output.store(total);
        }

        let left = ArrayType::new_static(DataType::F8E4M3FN, [128, 32]);
        let definition = projections::definition(
            &left,
            &left,
            &ArrayType::new_static(DataType::F8E4M3FN, [32, 32]),
            &ArrayType::new_static(DataType::F8E8M0FNU, [128, 1]),
            &ArrayType::new_static(DataType::F8E8M0FNU, [32, 1]),
        )
        .unwrap();
        let kernel = definition.verify().unwrap();
        let target = Target::new(10, 0)
            .unwrap()
            .with_threads_per_block(128)
            .unwrap()
            .with_maximum_shared_memory_bytes(227 * 1024)
            .unwrap();
        let options = Options::default().with_mma(Mma::Tmem);
        let schedule = KernelSchedule::new();
        let plan = Plan::new(&kernel, &target, &options, &schedule).unwrap();

        // Both loops share a transport. Only the first can retain two packed inputs as the scales change.
        // The second needs the first slot for a matrix loaded inside the loop.
        let slots = |plan: &Plan| {
            let products = plan.matrix.placement.products.values();
            let mut slots = products.filter_map(|product| Some(product.scales?.packed?.slot)).collect::<Vec<_>>();
            slots.sort_unstable();
            slots
        };
        assert_eq!(slots(&plan), [0, 2]);
        let [(_, buffers)] = plan.instruction_scratch.as_slice() else { unreachable!() };
        assert_eq!(buffers.len(), 4);

        let context = Context::new();
        let module = Compiler.module(&context, &kernel, &target, &options, &schedule).unwrap();
        let [_, _, _, _, _, _, _, _] = named_operations(&module, "nvvm.tcgen05.cp");
        assert_serializes(&module);

        let limited = schedule.with_maximum_scratch_bytes(plan.shared_memory.bytes - 1);
        let plan = Plan::new(&kernel, &target, &options, &limited).unwrap();
        assert!(slots(&plan).is_empty());
    }

    #[test]
    fn test_placement_plan_residency() {
        /// The first product uses the same input throughout the loop. Only the second updates a sum.
        #[kernel(crate = "ryft_kernels")]
        fn sum(
            #[input(data_type = BF16, rank = 2)] left: &Array,
            #[input(data_type = BF16, rank = 2)] right: &Array,
            #[input(data_type = BF16, rank = 2)] values: &Array,
            #[output(data_type = F32, shape = [128, values.shape()[1]])] output: &mut Array,
        ) {
            let matrix = left.load();
            let keys = right.load();
            let tiles = values.tiles([32, values.shape()[1]]).pad(0.0);
            let mut total = zeros::<f32>([128, values.shape()[1]]);
            for index in 0..3 {
                let weights = matrix.dot::<f32>(keys) as bf16;
                total += weights.dot::<f32>(tiles.load([index, 0]));
            }
            output.store(total);
        }

        let target = Target::new(10, 0)
            .unwrap()
            .with_threads_per_block(128)
            .unwrap()
            .with_maximum_shared_memory_bytes(227 * 1024)
            .unwrap();
        let options = Options::default().with_mma(Mma::Tmem);
        let schedule = KernelSchedule::new();
        let context = Context::new();

        // Reserve the first 32 result columns for scores and 16 input columns for packed weights. Extending either live
        // range past 256 columns would require all 512 columns for that allocation alone.
        for (contraction, channels, input, result) in
            [(256, 128, Some(16), Some(32)), (512, 128, None, Some(32)), (256, 256, Some(16), None)]
        {
            let left = ArrayType::new_static(DataType::BF16, [128, contraction]);
            let right = ArrayType::new_static(DataType::BF16, [contraction, 32]);
            let values = ArrayType::new_static(DataType::BF16, [96, channels]);
            let definition = sum::definition(&left, &right, &values).unwrap();
            let kernel = definition.verify().unwrap();
            let plan = Plan::new(&kernel, &target, &options, &schedule).unwrap();
            let placement = &plan.matrix.placement;
            assert_eq!(plan.channel_groups, None);
            assert_eq!(placement.columns, [256, 256, 0, 0]);
            assert_eq!(placement.products.len(), 2);
            for product in placement.products.values() {
                if product.accumulator.is_some() {
                    assert_eq!(product.resident_sum.map(|(_, start)| start), result);
                    assert_eq!(product.resident_input, None);
                } else {
                    assert_eq!(product.resident_sum, None);
                    assert_eq!(product.resident_input.map(|(_, start)| start), input);
                }
            }

            let module = Compiler.module(&context, &kernel, &target, &options, &schedule).unwrap();
            assert_serializes(&module);
        }
    }

    #[test]
    fn test_placement_plan_residency_scales() {
        #[kernel(crate = "ryft_kernels", extension = GpuOperation)]
        fn sum(
            #[input(data_type = F8E4M3FN, rank = 2)] left: &Array,
            #[input(data_type = F8E4M3FN, rank = 2)] right: &Array,
            #[input(data_type = F8E8M0FNU, rank = 2)] left_scales: &Array,
            #[input(data_type = F8E8M0FNU, rank = 2)] right_scales: &Array,
            #[output(data_type = F32, shape = [128, 32])] output: &mut Array,
        ) {
            let factors = left_scales.load();
            let mut total = zeros::<f32>([128, 32]);
            for index in 0..3 {
                total += tmem_scaled_matmul(left.load(), right.load(), factors, right_scales.load());
            }
            output.store(total);
        }

        let definition = sum::definition(
            &ArrayType::new_static(DataType::F8E4M3FN, [128, 32]),
            &ArrayType::new_static(DataType::F8E4M3FN, [32, 32]),
            &ArrayType::new_static(DataType::F8E8M0FNU, [128, 1]),
            &ArrayType::new_static(DataType::F8E8M0FNU, [32, 1]),
        )
        .unwrap();
        let kernel = definition.verify().unwrap();
        let target = Target::new(10, 0).unwrap().with_threads_per_block(128).unwrap();
        let options = Options::default().with_mma(Mma::Tmem);
        let schedule = KernelSchedule::new();
        let plan = Plan::new(&kernel, &target, &options, &schedule).unwrap();
        let product = plan.matrix.placement.products.values().next().unwrap();
        let [left, right] = product.scales.unwrap().invariant;
        assert!(left.is_some());
        assert_eq!(right, None);

        let context = Context::new();
        let module = Compiler.module(&context, &kernel, &target, &options, &schedule).unwrap();
        let [_, _] = named_operations(&module, "nvvm.tcgen05.cp");
        assert_serializes(&module);
    }

    #[test]
    fn test_placement_plan_scales() {
        #[kernel(crate = "ryft_kernels", extension = GpuOperation)]
        fn sum(
            #[input(data_type = U8, rank = 2)] left: &Array,
            #[input(data_type = U8, rank = 2)] right: &Array,
            #[input(data_type = F8E4M3FN, rank = 2)] left_scales: &Array,
            #[input(data_type = F8E4M3FN, rank = 2)] right_scales: &Array,
            #[input(data_type = F8E4M3FN, rank = 2)] values: &Array,
            #[input(data_type = F8E8M0FNU, rank = 2)] value_scales: &Array,
            #[output(data_type = F32, shape = [128, 32])] output: &mut Array,
        ) {
            let matrix = left.load();
            let factors = left_scales.load();
            let mut total = zeros::<f32>([128, 32]);
            for index in 0..3 {
                let product = tmem_scaled_matmul(matrix, right.load(), factors, right_scales.load());
                let (elements, scales) = mxfp8_quantize(product);
                total += tmem_scaled_matmul(elements, values.load(), scales, value_scales.load());
            }
            output.store(total);
        }

        let context = Context::new();
        let target = Target::new(10, 0)
            .unwrap()
            .with_threads_per_block(128)
            .unwrap()
            .with_maximum_shared_memory_bytes(227 * 1024)
            .unwrap();
        let options = Options::default().with_mma(Mma::Tmem);
        let schedule = KernelSchedule::new();

        // The changing `MXFP8` scales need four columns. Keep the `NVFP4` magnitudes beside them only
        // when both fit in the same allocation. The signed input remains packed in either case.
        for (blocks, column) in [(4, 4), (32, 0)] {
            let definition = sum::definition(
                &ArrayType::new_static(DataType::U8, [128, blocks * 8]),
                &ArrayType::new_static(DataType::U8, [32, blocks * 8]),
                &ArrayType::new_static(DataType::F8E4M3FN, [128, blocks]),
                &ArrayType::new_static(DataType::F8E4M3FN, [32, blocks]),
                &ArrayType::new_static(DataType::F8E4M3FN, [32, 32]),
                &ArrayType::new_static(DataType::F8E8M0FNU, [32, 1]),
            )
            .unwrap();
            let kernel = definition.verify().unwrap();
            let plan = Plan::new(&kernel, &target, &options, &schedule).unwrap();
            let placement = &plan.matrix.placement;
            assert_eq!(placement.columns[2], 32);
            let first = placement.products.values().find(|product| product.data_type == DataType::U8).unwrap();
            let scales = first.scales.unwrap();
            assert!(scales.packed.is_some());
            assert_eq!(scales.first_column, column);
            assert_eq!(scales.invariant[0].is_some(), column != 0);

            let module = Compiler.module(&context, &kernel, &target, &options, &schedule).unwrap();
            assert_serializes(&module);
        }
    }

    #[test]
    fn test_matrix_plan_pair() {
        let target = Target::new(10, 0)
            .unwrap()
            .with_threads_per_block(128)
            .unwrap()
            .with_maximum_shared_memory_bytes(227 * 1024)
            .unwrap();
        let options = Options::default().with_mma(Mma::Tmem);
        let schedule = KernelSchedule::new();
        let pair = |contraction| {
            let definition = projection_definition::<1, 32, 1>(contraction, 256);
            let kernel = definition.verify().unwrap();
            let plan = Plan::new(&kernel, &target, &options, &schedule).unwrap();
            plan.matrix.pair(&kernel, loop_id(&definition))
        };

        // The sum and both intermediates leave exactly 192 columns for the packed invariant input.
        let placement = pair(384).unwrap();
        assert_eq!(placement.intermediate(0), 256);
        assert_eq!(placement.intermediate(1), 288);
        assert_eq!(placement.invariant(), 320);
        assert_eq!(placement.columns(), 512);
        assert!(pair(416).is_none());
    }

    #[test]
    fn test_matrix_plan_pair_two_projections() {
        let target = Target::new(10, 0)
            .unwrap()
            .with_threads_per_block(192)
            .unwrap()
            .with_maximum_shared_memory_bytes(227 * 1024)
            .unwrap();
        let options = Options::default().with_mma(Mma::Tmem);
        let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(2).unwrap());
        let pair = |contraction, additional| {
            let definition = double_projection_definition(contraction, additional);
            let kernel = definition.verify().unwrap();
            let plan = Plan::new(&kernel, &target, &options, &schedule).unwrap();
            plan.matrix.pair(&kernel, loop_id(&definition))
        };

        // The sum, four intermediate tiles and the first invariant matrix use all 512 tensor memory columns.
        let placement = pair(256, 256).unwrap();
        assert_eq!(placement.intermediate(0), 256);
        assert_eq!(placement.intermediate(1), 320);
        assert_eq!(placement.invariant(), 384);
        assert_eq!(placement.columns(), 512);
        assert!(pair(32, 64).is_none());
    }

    #[test]
    fn test_matrix_plan_pair_block_scaled() {
        #[kernel(crate = "ryft_kernels", extension = GpuOperation)]
        fn project(
            #[input(data_type = F8E4M3FN, rank = 2)] left: &Array,
            #[input(data_type = F8E8M0FNU, rank = 2)] left_scales: &Array,
            #[input(data_type = F8E4M3FN, rank = 2)] right: &Array,
            #[input(data_type = F8E8M0FNU, rank = 2)] right_scales: &Array,
            #[input(data_type = F8E4M3FN, rank = 2)] values: &Array,
            #[input(data_type = F8E8M0FNU, rank = 2)] value_scales: &Array,
            #[output(data_type = F32, shape = [128, 256])] output: &mut Array,
        ) {
            let matrix = left.load();
            let scales = left_scales.load();
            let rows = right.tiles([32, 32]).pad(0);
            let blocks = right_scales.tiles([32, 1]).pad(1);
            let weights = values.tiles([256, 32]).pad(0);
            let factors = value_scales.tiles([256, 1]).pad(1);

            let mut total = zeros::<f32>([128, 256]);
            for index in 0..3 {
                let tile = rows.load([index, 0]).transpose([1, 0]);
                let projection = tmem_scaled_matmul(matrix, tile, scales, blocks.load([index, 0]));
                let (elements, encoded) = mxfp8_quantize(projection);
                let cells = weights.load([index, 0]).reshape([32, 2, 8, 16]);
                let weight = cells.transpose([0, 2, 1, 3]).reshape([256, 32]).transpose([1, 0]);
                total += tmem_scaled_matmul(elements, weight, encoded, factors.load([index, 0]));
            }
            output.store(total);
        }

        let definition = project::definition(
            &ArrayType::new_static(DataType::F8E4M3FN, [128, 32]),
            &ArrayType::new_static(DataType::F8E8M0FNU, [128, 1]),
            &ArrayType::new_static(DataType::F8E4M3FN, [96, 32]),
            &ArrayType::new_static(DataType::F8E8M0FNU, [96, 1]),
            &ArrayType::new_static(DataType::F8E4M3FN, [768, 32]),
            &ArrayType::new_static(DataType::F8E8M0FNU, [768, 1]),
        )
        .unwrap();
        let kernel = definition.verify().unwrap();
        let target = Target::new(10, 0)
            .unwrap()
            .with_threads_per_block(192)
            .unwrap()
            .with_maximum_shared_memory_bytes(227 * 1024)
            .unwrap();
        let options = Options::default().with_mma(Mma::Tmem);
        let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(2).unwrap());
        let plan = Plan::new(&kernel, &target, &options, &schedule).unwrap();
        assert!(plan.pairs_products());

        // The first product packs ordinary rows. Only the second can address the cells in its copy slot.
        assert_eq!(plan.matrix.shared_tiles.len(), 1);
        let layout = plan.matrix.shared_tiles.values().next().unwrap();
        assert_eq!(layout.descriptor(), (1 << 46) | (16 << 32) | (8 << 16));

        // The complete pipeline fits in 40 KiB only if it avoids repacking the 8 KiB matrix in each slot.
        assert!(plan.shared_memory.bytes <= 40 * 1024);

        // Each lane encodes one row in pairs before the update reads it.
        let context = Context::new();
        let module = Compiler.module(&context, &kernel, &target, &options, &schedule).unwrap();
        let conversions = operations(&module)
            .into_iter()
            .filter(|operation| {
                operation.name().as_str() == Ok("llvm.call_intrinsic")
                    && operation.string_attribute("intrin").unwrap().string().as_str()
                        == Ok("llvm.nvvm.ff.to.e4m3x2.rn")
            })
            .map(|operation| integer_constant(operation.operand_value(2).unwrap()))
            .collect::<Vec<_>>();
        assert_eq!(conversions, [0; 16]);
        assert_serializes(&module);

        // If the second slot cannot fit, the ordinary plan must remain available.
        let mut fallback = Plan::new(&kernel, &target, &options, &KernelSchedule::new()).unwrap();
        assert!(!fallback.plan_product_pipeline(&kernel, 2, plan.shared_memory.bytes - 1).unwrap());
        assert!(!fallback.pairs_products());
        assert_eq!(
            fallback.product_fallback.map(|(_, reason)| reason),
            Some("the complete copy ring exceeds the shared memory budget"),
        );
    }

    #[test]
    fn test_matrix_plan_reuse_results() {
        #[kernel(crate = "ryft_kernels", extension = GpuOperation)]
        fn iterate(
            #[input(data_type = U8, rank = 2)] input: &Array,
            #[input(data_type = F8E4M3FN, rank = 2)] scales: &Array,
            #[output(data_type = U8, shape = [128, 64])] output: &mut Array,
        ) {
            let mut values = input.load();
            let mut factors = scales.load();
            for index in 0..2 {
                let product = tmem_scaled_matmul(values, values, factors, factors);
                let (elements, blocks, _) =
                    nvfp4_quantize(product * 0.5 - 1.0, Nvfp4GlobalScaling::PerSlice, Nvfp4ScaleSelection::FourOverSix);
                values = elements;
                factors = blocks;
            }

            output.store(values);
        }

        let definition = iterate::definition(
            &ArrayType::new_static(DataType::U8, [128, 64]),
            &ArrayType::new_static(DataType::F8E4M3FN, [128, 8]),
        )
        .unwrap();
        let kernel = definition.verify().unwrap();
        let target = Target::new(10, 0)
            .unwrap()
            .with_threads_per_block(128)
            .unwrap()
            .with_maximum_shared_memory_bytes(128 * 1024)
            .unwrap();
        let options = Options::default().with_mma(Mma::Tmem);
        let schedule = KernelSchedule::new();

        // The multiply stays deferred. The subtraction writes its result into the product slot before quantization.
        let plan = Plan::new(&kernel, &target, &options, &schedule).unwrap();
        assert_eq!(plan.matrix.slots.len(), 1);
        let context = Context::new();
        let module = Compiler.module(&context, &kernel, &target, &options, &schedule).unwrap();
        assert_serializes(&module);
    }

    #[test]
    fn test_plan_split_product() {
        let definition = product(512, 512, &[]);
        let kernel = definition.verify().unwrap();
        let target = Target::new(10, 0)
            .unwrap()
            .with_threads_per_block(128)
            .unwrap()
            .with_maximum_shared_memory_bytes(227 * 1024)
            .unwrap();
        let options = Options::default().with_mma(Mma::Tmem);
        let schedule = KernelSchedule::new();
        let report = Compiler.report(&kernel, &target, &options, &schedule);
        assert_eq!(
            report.settings()["instruction[2]"],
            KernelSetting::Applied("tcgen05, left in tensor memory, 4 × 128 output channels".into())
        );

        // The smaller scratch budget changes the code and must not share the original tuning key.
        let smaller = schedule.with_maximum_scratch_bytes(96 * 1024);
        let reduced = Compiler.report(&kernel, &target, &options, &smaller);
        assert_eq!(
            reduced.settings()["instruction[2]"],
            KernelSetting::Applied("tcgen05, left in tensor memory, 8 × 64 output channels".into())
        );
        assert_ne!(
            Compiler.code_generation_key(&target, &options, &report).unwrap(),
            Compiler.code_generation_key(&target, &options, &reduced).unwrap(),
        );

        // A full-width result leaves too few columns for the left-hand side input, which alone exceeds the scratch
        // limit. Shrinking the reservation frees the 256 columns needed to pack it in tensor memory.
        let fixed = product(512, 256, &[128]);
        let fixed = fixed.verify().unwrap();
        let reduced = Compiler.report(&fixed, &target, &options, &smaller);
        assert_eq!(
            reduced.settings()["instruction[3]"],
            KernelSetting::Applied("tcgen05, left in tensor memory, 4 × 64 output channels".into())
        );

        let minimum = schedule.with_maximum_scratch_bytes(32 * 1024);
        assert!(matches!(
            Plan::new(&kernel, &target, &options, &minimum),
            Err(Error::SharedMemory { required: 32_808, maximum: 32_768 }),
        ));
    }

    #[test]
    fn test_plan_partition_sum() {
        /// Accumulates into a 256 KiB array and converts the result before storing it to a mapped output.
        #[kernel(crate = "ryft_kernels", grid(row = 2))]
        fn sum<const USES: usize>(
            #[input(data_type = F16, rank = 2, block = [128, 32], index = [row, 0])] left: &Array,
            #[input(data_type = F16, rank = 2)] right: &Array,
            #[output(data_type = F16, shape = [256, 512], block = [128, 512], index = [row, 0])] output: &mut Array,
        ) {
            let matrix = left.load();
            let tiles = right.tiles([32, 512]).pad(0.0);
            let mut total = zeros::<f32>([128, 512]);
            #[unroll]
            for _window in 0..2 {
                for index in 0..3 {
                    total += matrix.dot::<f32>(tiles.load([index, 0]));
                }
            }
            #[specialize]
            let result = if USES == 2 { total + total } else { total };
            output.store(result as f16);
        }

        let left = ArrayType::new_static(DataType::F16, [256, 32]);
        let right = ArrayType::new_static(DataType::F16, [96, 512]);
        let definition = sum::definition::<1>(&left, &right).unwrap();
        let kernel = definition.verify().unwrap();
        let target = Target::new(10, 0)
            .unwrap()
            .with_threads_per_block(192)
            .unwrap()
            .with_maximum_shared_memory_bytes(227 * 1024)
            .unwrap();
        let options = Options::default().with_mma(Mma::Tmem);
        let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(2).unwrap());
        let context = Context::new();

        // Two channel groups per row tile. A smaller budget doubles the number of blocks without changing the grid.
        for (budget, groups) in [(227, 2), (128, 4)] {
            let schedule = schedule.with_maximum_scratch_bytes(budget * 1024);
            let plan = Plan::new(&kernel, &target, &options, &schedule).unwrap();
            assert_eq!(plan.parallel_count(), 2 * groups);
            assert_eq!(plan.channel_groups, Some((groups, 512 / groups)));
            assert_eq!(plan.pipelines.len(), 2);
            assert_eq!(plan.pipeline_barriers, None);

            for pipeline in plan.pipelines.values() {
                let [tile] = pipeline.loads() else { panic!("expected one tile per loop") };
                assert_eq!(tile.tile(), &ArrayType::new_static(DataType::F16, [32, 512 / groups]));
            }

            let module = Compiler.module(&context, &kernel, &target, &options, &schedule).unwrap();
            assert_serializes(&module);
        }

        // Observing the full sum in another operation prevents the projection.
        let definition = sum::definition::<2>(&left, &right).unwrap();
        let kernel = definition.verify().unwrap();
        assert!(matches!(Plan::new(&kernel, &target, &options, &schedule), Err(Error::SharedMemory { .. })));
    }

    #[test]
    fn test_plan_partition_scaled_sum() {
        /// Rescales rows between products and returns a statistic independent of the partitioned channels.
        #[kernel(crate = "ryft_kernels")]
        fn weighted_sum(
            #[input(data_type = BF16, rank = 2)] left: &Array,
            #[input(data_type = BF16, rank = 2)] right: &Array,
            #[input(data_type = BF16, rank = 2)] packed: &Array,
            #[input(data_type = U32, rank = 0)] limit: &Array,
            #[output(data_type = BF16, shape = [128, 256])] output: &mut Array,
            #[output(data_type = F32, shape = [1, 128])] factors: &mut Array,
        ) {
            let matrix = left.load();
            let keys = right.load();
            let tiles = packed.tiles([1, 8192]).pad(0.0);
            let count = limit.load();
            let mut total = zeros::<f32>([128, 256]);
            let mut scale = full::<f32>([128, 1], 1.0);
            #[unroll]
            for window in 0..2 {
                let first = scalar::<u32>(window) * 3u32;
                let mut index = 0u32;
                #[bound(3)]
                while index < count {
                    let cells = tiles.load([first + index, 0u32]).reshape([32, 4, 8, 8]);
                    let values = cells.transpose([1, 2, 0, 3]).reshape([32, 256]);
                    let mask = iota::<u32>(32).broadcast([128, 32], [1]) < index;
                    let scores = select(mask, matrix.dot::<f32>(keys), 0.0);
                    let maximum = scores.max_keep_dims([1]);
                    let weights = select(mask, (scores - maximum).exp(), 0.0);
                    total = total * scale + (weights as bf16).dot::<f32>(values);
                    scale = weights.sum_keep_dims([1]);
                    index += 1u32;
                }
            }

            output.store((total / scale) as bf16);
            factors.store(scale.reshape([1, 128]));
        }

        let definition = weighted_sum::definition(
            &ArrayType::new_static(DataType::BF16, [128, 32]),
            &ArrayType::new_static(DataType::BF16, [32, 32]),
            &ArrayType::new_static(DataType::BF16, [5, 8192]),
            &ArrayType::scalar(DataType::U32),
        )
        .unwrap();
        let kernel = definition.verify().unwrap();
        let target = Target::new(10, 0)
            .unwrap()
            .with_threads_per_block(192)
            .unwrap()
            .with_maximum_shared_memory_bytes(227 * 1024)
            .unwrap();
        let options = Options::default().with_mma(Mma::Tmem);
        let context = Context::new();
        let schedule = KernelSchedule::default().with_pipeline_stages(NonZeroUsize::new(3).unwrap());

        // Folding the division and conversion into the store lets the whole sum fit in one block.
        let plan = Plan::new(&kernel, &target, &options, &schedule).unwrap();
        assert_eq!(plan.channel_groups, None);

        let schedule = schedule.with_maximum_scratch_bytes(160 * 1024);
        let plan = Plan::new(&kernel, &target, &options, &schedule).unwrap();
        assert_eq!(plan.channel_groups, Some((2, 128)));

        // The second window has only two complete tiles. It must pad the last load, but can reuse the first window's
        // ring after the final wait.
        assert_eq!(plan.pipelines.len(), 1);
        assert_eq!(plan.matrix.tiles.len(), 2);
        let mut slots = Vec::new();
        for layout in plan.matrix.tiles.values() {
            let index = plan.storage.iter().position(|(id, _)| *id == layout.source()).unwrap();
            slots.push(index);

            // The masked scores and weights reuse one product slot after the reduction reads the scores.
            let owners =
                plan.matrix.slots.values().filter(|id| id.region() == layout.source().region()).collect::<Vec<_>>();
            assert_eq!(owners.len(), 2);
            assert_eq!(owners[0], owners[1]);
        }

        // The two loops have different local scalars before the tile. The entire padded tile still fits in
        // the preceding loop's ring.
        let ring = slots
            .iter()
            .copied()
            .find(|&index| plan.shared_memory.buffers[index].0.data_type() == DataType::U8)
            .unwrap();
        let tile = slots.into_iter().find(|&index| index != ring).unwrap();
        let layout = &plan.shared_memory;
        assert_eq!(layout.buffers[ring].0, ArrayType::new_static(DataType::U8, [3 * 8192]));
        assert!(layout.offsets[ring] <= layout.offsets[tile]);
        assert!(layout.offsets[tile] + 8192 <= layout.offsets[ring] + 3 * 8192);

        // The division runs inside the guarded store, once per element in this block's half of the result.
        let module = Compiler.module(&context, &kernel, &target, &options, &schedule).unwrap();
        let [division] = named_operations(&module, "arith.divf");
        let guard = division.parent_operation().unwrap().unwrap();
        assert_eq!(guard.name().as_str(), Ok("scf.if"));
        let elements = guard.parent_operation().unwrap().unwrap();
        assert_eq!(integer_constant(elements.operand_value(1).unwrap()), 128 * 128);
        assert_serializes(&module);
    }

    #[test]
    fn test_lowering_product_loop() {
        /// Accumulates a sequence of 32-row tiles into the same sum.
        #[kernel(crate = "ryft_kernels")]
        fn sum(
            #[input(data_type = F16, rank = 2)] left: &Array,
            #[input(data_type = F16, rank = 2)] right: &Array,
            #[input(data_type = U32, rank = 0)] limit: &Array,
            #[output(data_type = F32, shape = [128, 64])] output: &mut Array,
        ) {
            let matrix = left.load();
            let tiles = right.tiles([32, 64]).pad(0.0);
            let end = limit.load();
            let mut total = zeros::<f32>([128, 64]);
            let mut index = 0u32;
            #[bound(3)]
            while index < end {
                total += matrix.dot::<f32>(tiles.load([index, 0u32]));
                index += 1u32;
            }
            output.store(total);
        }

        let definition = sum::definition(
            &ArrayType::new_static(DataType::F16, [128, 32]),
            &ArrayType::new_static(DataType::F16, [96, 64]),
            &ArrayType::scalar(DataType::U32),
        )
        .unwrap();
        let kernel = definition.verify().unwrap();
        let target = Target::new(10, 0)
            .unwrap()
            .with_threads_per_block(128)
            .unwrap()
            .with_maximum_shared_memory_bytes(52 * 1024)
            .unwrap();
        let options = Options::default().with_mma(Mma::Tmem);
        let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(3).unwrap());
        let context = Context::new();
        let module = Compiler.module(&context, &kernel, &target, &options, &schedule).unwrap();
        let mut accumulation = Vec::new();
        let mut transfers = Vec::new();
        for operation in operations(&module) {
            match operation.name().as_str().unwrap() {
                "llvm.call_intrinsic" => accumulation.push(integer_constant(operation.operand_value(4).unwrap()) != 0),
                name @ ("nvvm.tcgen05.st" | "nvvm.tcgen05.ld") => {
                    assert_eq!(operation.parent_operation().unwrap().unwrap().name().as_str(), Ok("gpu.launch"));
                    transfers.push(name == "nvvm.tcgen05.st");
                }
                "arith.addf" => panic!("the product must update the entering sum directly"),
                _ => {}
            }
        }
        assert_eq!(accumulation, [true, true]);

        // Store the sum and invariant input before the first iteration. Read the final sum once after the loop.
        assert_eq!(transfers, [true, true, true, true, true, false, false]);
        assert_serializes(&module);
    }

    #[test]
    fn test_lowering_product_overlap() {
        /// The first product needs the conversion. The second can run while the first result is exponentiated.
        #[kernel(crate = "ryft_kernels")]
        fn weighted_product(
            #[input(data_type = F32, rank = 2)] input: &Array,
            #[input(data_type = BF16, rank = 2)] weights: &Array,
            #[output(data_type = F32, shape = [128, 32])] output: &mut Array,
        ) {
            let matrix = weights.load();
            let left = input.load() as bf16;
            let first = left.dot::<f32>(matrix);
            let scale = first.exp();
            let second = left.dot::<f32>(matrix.transpose([1, 0]));
            output.store(second * scale);
        }

        let definition = weighted_product::definition(
            &ArrayType::new_static(DataType::F32, [128, 32]),
            &ArrayType::new_static(DataType::BF16, [32, 32]),
        )
        .unwrap();
        let kernel = definition.verify().unwrap();
        let context = Context::new();
        let options = Options::default().with_mma(Mma::Tmem);
        let schedule = KernelSchedule::default();
        for threads in [128, 192] {
            let target = Target::new(10, 0)
                .unwrap()
                .with_threads_per_block(threads)
                .unwrap()
                .with_maximum_shared_memory_bytes(227 * 1024)
                .unwrap();
            let module = Compiler.module(&context, &kernel, &target, &options, &schedule).unwrap();
            let mut sequence = Vec::new();
            for operation in operations(&module) {
                match operation.name().as_str().unwrap() {
                    "arith.truncf" => sequence.push("convert"),
                    "nvvm.tcgen05.commit" => sequence.push("commit"),
                    "math.exp" => sequence.push("exp"),
                    "gpu.barrier" if matches!(sequence.last(), Some(&"commit" | &"exp")) => sequence.push("barrier"),
                    "nvvm.mbarrier.try_wait.parity" => sequence.push("wait"),
                    _ => {}
                }
            }
            assert_eq!(sequence, ["convert", "commit", "wait", "commit", "exp", "wait"]);
            assert_serializes(&module);
        }
    }

    #[test]
    fn test_lowering_product_transports() {
        /// Alternates tensor and shared left-hand side operands before reusing the first transport.
        #[kernel(crate = "ryft_kernels")]
        fn sums(
            #[input(data_type = BF16, rank = 2)] a: &Array,
            #[input(data_type = BF16, rank = 2)] b: &Array,
            #[input(data_type = BF16, rank = 2)] c: &Array,
            #[input(data_type = BF16, rank = 2)] d: &Array,
            #[output(data_type = F32, shape = [128, 64])] output: &mut Array,
        ) {
            let left = a.load();
            let right = b.load();
            let other_left = c.load();
            let other_right = d.load();
            let mut first = zeros::<f32>([128, 64]);
            let mut second = zeros::<f32>([128, 64]);
            let mut third = zeros::<f32>([128, 64]);
            for _index in 0..3 {
                first += left.dot::<f32>(right);
                second += other_left.dot::<f32>(other_right);
                third += left.dot::<f32>(right);
            }
            output.store(first + second + third);
        }

        let definition = sums::definition(
            &ArrayType::new_static(DataType::BF16, [128, 32]),
            &ArrayType::new_static(DataType::BF16, [32, 64]),
            &ArrayType::new_static(DataType::BF16, [128, 16]),
            &ArrayType::new_static(DataType::BF16, [16, 64]),
        )
        .unwrap();
        let kernel = definition.verify().unwrap();
        let target = Target::new(10, 0)
            .unwrap()
            .with_threads_per_block(128)
            .unwrap()
            .with_maximum_shared_memory_bytes(227 * 1024)
            .unwrap();
        let options = Options::default().with_mma(Mma::Tmem);
        let schedule = KernelSchedule::new();
        let plan = Plan::new(&kernel, &target, &options, &schedule).unwrap();
        let counts = plan.instruction_scratch.iter().map(|(_, buffers)| buffers.len()).collect::<Vec<_>>();
        assert_eq!(counts, [1, 2]);
        assert_eq!(plan.matrix.transports.len(), 1);

        // Splitting the largest transfer of a right-hand side input affects both users. They can share the invariant
        // left-hand side input, but only the first sum can stay in tensor memory alongside the column range used by the
        // other two.
        let schedule = schedule.with_maximum_scratch_bytes(plan.shared_memory.bytes - 1);
        let context = Context::new();
        let module = Compiler.module(&context, &kernel, &target, &options, &schedule).unwrap();
        let mut products = Vec::new();
        let mut transfers = Vec::new();
        for operation in operations(&module) {
            match operation.name().as_str().unwrap() {
                "llvm.call_intrinsic" => products.push(
                    operation.string_attribute("intrin").unwrap().string().as_str().unwrap().ends_with(".tensor"),
                ),
                name @ ("nvvm.tcgen05.st" | "nvvm.tcgen05.ld")
                    if operation.parent_operation().unwrap().unwrap().name().as_str() == Ok("gpu.launch") =>
                {
                    transfers.push(name == "nvvm.tcgen05.st");
                }
                _ => {}
            }
        }
        assert_eq!(products, [true, true, true, true, false, true, true, true, true]);
        assert_eq!(transfers, [true, true, true, true, true, false, false]);
        assert_serializes(&module);
    }
}
