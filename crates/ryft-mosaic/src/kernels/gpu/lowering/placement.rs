//! Tensor memory placement for portable matrix products.
//!
//! The compiler reserves an accumulator and optionally a packed left-hand side input before the first source
//! instruction. Each product completes its load before the next product starts. Their allocations and completion
//! barrier can therefore be shared across products and loop iterations. Explicit tensor memory allocations keep their
//! identities.

use std::collections::HashMap;

use ryft_core::{
    Array, ArrayIrOperation, ArrayIrValue, ArrayMemberType, ArrayOperation, ArrayType, AtomId, DataType, DotOperation,
    Instruction, InstructionId, Operation, RegionId, RegionRef, Typed, ValueId,
};
use ryft_kernels::{KernelExtension, KernelOperation, KernelParameterAccess, VerifiedKernel};
use ryft_mlir::DetachedBlock;
use ryft_mlir::dialects::arith;

use crate::kernels::gpu::lowering::mma::MAX_DESCRIPTOR_STRIDE;
use crate::kernels::gpu::lowering::tmem::Tmem;
use crate::kernels::gpu::lowering::validation::{atom_use_counts, read_only};
use crate::kernels::gpu::lowering::{
    KernelValue, Lowered, Lowering, MatrixPlan, Plan, Reference, ScalarView, Storage, append, shape, tmem,
};
use crate::kernels::gpu::{Error, Target};

/// One logical matrix product. Each issue computes a contiguous interval of output channels.
struct Product {
    /// Common input type.
    data_type: DataType,

    /// Number of elements contracted in each output.
    contraction: usize,

    /// Full width of the logical result.
    channels: usize,

    /// Number of channels in one native product.
    width: usize,

    /// Whether the left matrix occupies the shared tensor memory input allocation.
    tensor_input: bool,

    /// Exclusive loop carry updated by the following addition, if any.
    accumulator: Option<AtomId>,
}

/// Layout shared by all portable products in a block.
#[derive(Default)]
pub(super) struct Placement {
    /// Portable dots selected by the compiler option.
    products: HashMap<InstructionId, Product>,

    /// Largest simultaneous use by explicit allocations, in columns.
    peak: usize,

    /// Largest explicit allocation. Its width bounds earlier allocations from below.
    minimum: usize,

    /// Physical widths of the result and input allocations, respectively. Zero means absent.
    columns: [usize; 2],

    /// Alternative widths that keep the largest possible left-hand side input out of shared memory.
    fallback: Option<[usize; 2]>,
}

impl Placement {
    /// Returns whether this instruction owns a portable tensor memory product.
    pub(super) fn contains(&self, id: InstructionId) -> bool {
        self.products.contains_key(&id)
    }

    /// Returns the loop carry that receives this product directly.
    pub(super) fn accumulator(&self, id: InstructionId) -> Option<AtomId> {
        self.products.get(&id)?.accumulator
    }

    /// Returns the operand transports that cannot be read directly by this product.
    pub(super) fn transports(&self, id: InstructionId, direct: bool) -> Vec<ArrayType> {
        let product = &self.products[&id];
        let mut buffers = Vec::new();
        if !product.tensor_input {
            buffers.push(ArrayType::new_static(product.data_type, [128 * product.contraction]));
        }
        if !direct {
            buffers.push(ArrayType::new_static(product.data_type, [product.contraction * product.width]));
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
                channels: right[1],
                width: right[1].min(256),
                tensor_input: false,
                accumulator: None,
            },
        );
        Ok(())
    }

    /// Records a live allocation at its point of use in the source program.
    pub(super) fn observe(&mut self, allocated: usize, columns: usize) {
        self.peak = self.peak.max(allocated);
        self.minimum = self.minimum.max(columns);
    }

    /// Prefers a full result before reserving columns for a packed input. The native allocator requires decreasing
    /// powers of two even across releases, so both reservations must be at least as wide as every explicit allocation.
    pub(super) fn reserve(&mut self, storage: &mut Vec<(ValueId, ArrayType)>) -> Result<(), Error> {
        let Some(width) = self.products.values().map(|product| product.width).max() else { return Ok(()) };
        let available = 512 - self.peak;
        let minimum = self.minimum.max(32);
        if available < minimum {
            return Err(Error::Unsupported {
                operation: "dot",
                reason: format!(
                    "a tensor memory reservation requires {minimum} columns but only {available} are available"
                ),
            });
        }

        let mut result = width.max(minimum);
        while result > available {
            result /= 2;
        }

        let input_width = |remaining| {
            self.products
                .values()
                .filter(|product| product.contraction.is_multiple_of(32))
                .map(|product| (product.contraction / 2).next_power_of_two().max(minimum))
                .filter(|&width| width <= remaining)
                .max()
                .unwrap_or(0)
        };

        let input = input_width(available - result);

        let largest = input_width(available - minimum);
        self.assign([result, input]);
        if largest > input {
            while result + largest > available {
                result /= 2;
            }
            self.fallback = Some([result, largest]);
        }

        storage.push((slot(0), ArrayType::scalar(DataType::U32)));

        if largest > 0 {
            storage.push((slot(1), ArrayType::scalar(DataType::U32)));
        }

        storage.push((slot(2), ArrayType::scalar(DataType::U64)));

        Ok(())
    }

    /// Replaces the shared address slots with the shapes that synchronization checks observe.
    pub(super) fn describe_storage(&self, storage: &mut HashMap<ValueId, ArrayType>) {
        let [result, input] = self.columns;
        if result != 0 {
            storage.insert(slot(0), ArrayType::new_static(DataType::F32, [128, result]));
        }
        if input != 0 {
            storage.insert(slot(1), ArrayType::new_static(DataType::U16, [128, input * 2]));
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

        for (index, pair) in region.instructions().windows(2).enumerate() {
            let Some(product) = self.products.get_mut(&InstructionId::new(region.id(), index)) else { continue };
            let output = pair[0].outputs()[0];
            let [sum] = pair[1].outputs() else { continue };
            if uses[output.index()] != 1 || !pair[1].inputs().contains(&output) {
                continue;
            }

            let id = ValueId::new(region.id(), *sum);
            let input = if let Some(&input) = accumulators.get(&id) {
                input
            } else {
                let KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Add(_))) = pair[1].operation()
                else {
                    continue;
                };

                let Some(position) = region.output_ids().iter().position(|end| end == sum) else { continue };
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

                scaled
            };

            product.accumulator = Some(input);
            skip_storage[output.index()] = true;
        }
    }

    /// Each 32-bit input column stores two elements. A lane transfers a full vector of 32 elements at a time.
    fn assign(&mut self, [result, input]: [usize; 2]) {
        self.columns = [result, input];
        for product in self.products.values_mut() {
            product.width = product.width.min(result);
            product.tensor_input = product.contraction.is_multiple_of(32) && product.contraction / 2 <= input;
        }
    }
}

impl MatrixPlan {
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
            let KernelOperation::Portable(ArrayIrOperation::Array(operation)) = instruction.operation() else {
                continue;
            };

            let output = instruction.outputs()[0];
            let id = ValueId::new(region.id(), output);
            if let Some(product) = self.placement.products.get(&InstructionId::new(region.id(), index)) {
                if product.accumulator.is_none() {
                    slots[output.index()] = Some(id);
                }
            } else if matches!(operation, ArrayOperation::Reduce(_)) {
                uses[instruction.inputs()[0].index()] -= 1;
            } else if matches!(operation, ArrayOperation::Select(_) | ArrayOperation::Sub(_) | ArrayOperation::Exp(_))
                && !accumulators.contains_key(&id)
            {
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
        let left = if product.tensor_input { "tensor" } else { "shared" };
        let channels = product.width;
        let count = product.channels / channels;
        let description = format!("tcgen05, left in {left} memory, {count} × {channels} output channels");
        if let Some((groups, _)) = self.channel_groups
            && product.accumulator.is_some()
        {
            format!("{description} across {groups} blocks")
        } else {
            description
        }
    }

    /// Each portable product waits before returning. Equally shaped operand transports can therefore share storage even
    /// across loops. Keep the first instruction as their physical owner.
    pub(super) fn share_transports(&mut self) {
        let mut owners = HashMap::new();
        for (id, _) in &self.instruction_scratch {
            let Some(product) = self.matrix.placement.products.get(id) else { continue };
            let width = if self.matrix.tiles.contains_key(id) { 0 } else { product.width };
            let layout = (product.data_type, product.contraction, product.tensor_input, width);
            let owner = *owners.entry(layout).or_insert(*id);
            if *id != owner {
                self.matrix.transports.insert(*id, owner);
            }
        }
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

        *buffers.last_mut().unwrap() = ArrayType::new_static(product.data_type, [product.contraction * product.width]);

        for (&other, &owner) in &self.matrix.transports {
            if owner == id {
                products.get_mut(&other).unwrap().width /= 2;
            }
        }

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
                    if condition
                        .instructions()
                        .iter()
                        .any(|instruction| instruction.inputs().contains(&condition.input_ids()[position]))
                    {
                        return None;
                    }

                    if !condition
                        .instructions()
                        .iter()
                        .chain(body.instructions())
                        .all(|instruction| read_only(instruction.operation()))
                    {
                        return None;
                    }

                    // The accumulator proof excludes any other use in the body. No second sum may share this block's
                    // column offset, even when it happens to have the same shape.
                    let mut sums = body.instructions().iter().enumerate().filter_map(|(index, instruction)| {
                        let id = InstructionId::new(body.id(), index);
                        let input = placement.accumulator(id)?;
                        Some((id, input, instruction.inputs()[1]))
                    });

                    let (id, input, right) = sums.next()?;
                    let carry = self.accumulator(ValueId::new(body.id(), input)).unwrap_or(input);
                    if sums.next().is_some() || carry != body.input_ids()[position] {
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

        for atom in narrowed {
            let owner = ValueId::new(entry.id(), atom);
            let index = self.storage.binary_search_by_key(&owner, |(id, _)| *id).unwrap();
            let (_, array) = &mut self.storage[index];
            *array = ArrayType::new_static(array.data_type(), [128, width]);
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

/// Native allocations held across grid iterations and a distinct completion identity per issued product.
#[derive(Default)]
pub(super) struct Products<'c, 't> {
    /// Physical result and optional packed left-hand side input.
    slots: [Option<Tmem<'c, 't>>; 2],

    /// Whether the current loop keeps its sum and its invariant left-hand side input in the corresponding slots.
    resident: [bool; 2],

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
        let [result, input] = placement.columns;
        for index in if result >= input { [0, 1] } else { [1, 0] } {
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

    /// Keeps a loop's exclusive sum in tensor memory when neither another product nor the predicate can observe or
    /// replace it. Seeding the allocation before entering the loop also preserves the zero-iteration result.
    pub(super) fn begin_product_loop<Extension: KernelExtension>(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        placement: &Placement,
        condition: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
        body: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
        carries: &[Lowered<'c, 't>],
    ) -> Result<Option<Reference<'c, 't>>, Error> {
        if placement.products.is_empty()
            || body.instructions().iter().any(|instruction| !instruction.regions().is_empty())
        {
            return Ok(None);
        }

        let mut products = body.instructions().iter().enumerate().filter_map(|(index, instruction)| {
            let product = placement.products.get(&InstructionId::new(body.id(), index))?;
            Some((product, instruction))
        });

        let Some((product, instruction)) = products.next() else { return Ok(None) };
        let Some(sum) = product.accumulator else { return Ok(None) };

        // A rescaled sum must publish its current value before the next iteration can multiply it.
        let Some(position) = body.input_ids().iter().position(|&id| id == sum) else { return Ok(None) };
        if products.next().is_some()
            || carries[position].array().r#type.shape().dimensions()[1].value() != Some(product.width)
            || condition
                .instructions()
                .iter()
                .any(|instruction| instruction.inputs().contains(&condition.input_ids()[position]))
        {
            return Ok(None);
        }

        let output = self.reference(block, carries[position].array().clone())?;
        let result = self.products.slots[0].as_ref().unwrap().prefix(product.width);
        self.tmem_store(block, &output, &result)?;
        self.products.resident[0] = true;

        if product.tensor_input
            && let Some(index) = body.input_ids().iter().position(|&input| input == instruction.inputs()[0])
            && body.output_ids()[index] == instruction.inputs()[0]
        {
            let left = self.matrix_reference(block, &carries[index])?;
            let input = self.products.slots[1].clone().unwrap();
            self.tmem_store(block, &left, &input)?;
            self.products.resident[1] = true;
        }

        Ok(Some(output))
    }

    /// Publishes a resident loop sum to its ordinary array slot for subsequent users.
    pub(super) fn end_product_loop(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        output: &Reference<'c, 't>,
    ) -> Result<(), Error> {
        let result = self.products.slots[0].as_ref().unwrap().prefix(output.shape[1]);
        self.products.resident = [false; 2];
        self.tmem_load(block, &result, output)
    }

    /// Issues one product at a time and writes each channel interval using the original full row strides.
    pub(super) fn product(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        matrix: &MatrixPlan,
        left: Reference<'c, 't>,
        right: Reference<'c, 't>,
        output: Reference<'c, 't>,
    ) -> Result<(), Error> {
        let id = self.current_instruction.unwrap();
        let product = &matrix.placement.products[&id];
        let tile = matrix.tiles.get(&id).copied();
        let destination = self.products.slots[0].as_ref().unwrap().prefix(product.width);
        let left = if product.tensor_input {
            let input = self.products.slots[1].clone().unwrap();
            if !self.products.resident[1] {
                self.tmem_store(block, &left, &input)?;
            }
            Lowered::Tmem(input)
        } else {
            Lowered::Reference(left)
        };

        let mut right = right;
        if let Some(first) = self.first_channel
            && product.accumulator.is_some()
            && tile.is_none()
            && right.shape[1] != output.shape[1]
        {
            let stride = self.index(block, right.strides[1])?;
            let shift = append(block, arith::muli(first, stride, self.location)?)?;
            right.offset = append(block, arith::addi(right.offset, shift, self.location)?)?;
        }

        for start in (0..output.shape[1]).step_by(product.width) {
            let mut right = right.clone();
            let mut output = output.clone();
            let offset = self.index(block, start)?;
            if tile.is_none() {
                let shift = if right.strides[1] == 1 { offset } else { self.index(block, start * right.strides[1])? };
                right.offset = append(block, arith::addi(right.offset, shift, self.location)?)?;
                right.shape[1] = product.width;
            }
            output.offset = append(block, arith::addi(output.offset, offset, self.location)?)?;
            output.shape[1] = product.width;

            if product.accumulator.is_some() && !self.products.resident[0] {
                self.tmem_store(block, &output, &destination)?;
            }

            let token = self.tmem_mma(
                block,
                &left,
                &right,
                &destination,
                slot(3 + self.products.issued),
                self.storage[&slot(2)].memref(),
                matrix.transports.get(&id).copied().unwrap_or(id),
                tile.map(|layout| layout.with_column_offset(start)),
                product.accumulator.is_some(),
                None,
            )?;

            self.products.issued += 1;

            self.tmem_commit(block, &token)?;
            self.tmem_wait(block, &token)?;
            if !self.products.resident[0] {
                self.tmem_load(block, &destination, &output)?;
            }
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

        for index in [1, 0] {
            if let Some(value) = self.products.slots[index].take() {
                self.tmem_release(block, &value)?;
            }
        }

        self.current_instruction = None;

        Ok(())
    }
}

/// Uses the launch's reserved region for physical slots without a source-level result.
fn slot(index: usize) -> ValueId {
    ValueId::new(RegionId::new(usize::MAX), AtomId::new(index))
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

    use ryft_core::{Context as CoreContext, ReferenceRead, ReferenceWrite};
    use ryft_kernels::KernelOperation::Extension;
    use ryft_kernels::{
        Grid, KernelCallOperation, KernelCompiler, KernelCompilerConfiguration, KernelDefinition, KernelParameter,
        KernelSchedule, KernelSetting,
    };
    use ryft_macros::kernel;
    use ryft_mlir::{Context, Operation as MlirOperation};

    use crate::kernels::gpu::lowering::tests::{assert_serializes, integer_constant};
    use crate::kernels::gpu::operations::GpuOperation;
    use crate::kernels::gpu::tests::operations;
    use crate::kernels::gpu::{Compiler, Mma, Options, TmemOperation};

    use super::*;

    /// Keeps the requested explicit allocations live throughout a portable product.
    fn product(contraction: usize, channels: usize, fixed: &[u16]) -> KernelDefinition<GpuOperation> {
        let parameters = [
            (ArrayType::new_static(DataType::BF16, [128, contraction]), KernelParameterAccess::ReadOnly),
            (ArrayType::new_static(DataType::BF16, [contraction, channels]), KernelParameterAccess::ReadOnly),
            (ArrayType::new_static(DataType::F32, [128, channels]), KernelParameterAccess::WriteOnly),
        ]
        .into_iter()
        .map(|(array, access)| KernelParameter::whole_array(array, access).unwrap())
        .collect();
        let call = KernelCallOperation::new(Grid::empty(), parameters).unwrap();
        KernelDefinition::trace(call, |(references, _)| {
            let context = references[0].context();
            let mut allocations = Vec::new();
            for &columns in fixed {
                let allocate = TmemOperation::Allocate { rows: 128, columns };
                allocations.push(context.bind(Extension(GpuOperation::Tmem(allocate)), vec![], &[])?.remove(0));
            }

            let inputs = [references[0].read()?, references[1].read()?];
            let operation = DotOperation::matmul().with_accumulation_type(DataType::F32);
            let dot = ArrayIrOperation::Array(ArrayOperation::Dot(operation));
            let result = context.bind(KernelOperation::Portable(dot), vec![], &inputs)?;
            references[2].write(&result[0])?;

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
            Err(Error::SharedMemory { required: 33_056, maximum: 32_768 }),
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
        let plan = Plan::new(&kernel, &target, &options, &schedule).unwrap();
        assert_eq!(plan.channel_groups, Some((2, 128)));

        // The second window has only two complete tiles. It must pad the last load, but can reuse the first window's
        // ring after the final wait.
        assert_eq!(plan.pipelines.len(), 1);
        assert_eq!(plan.matrix.tiles.len(), 2);
        let mut slots = Vec::new();
        for layout in plan.matrix.tiles.values() {
            let index = plan.storage.iter().position(|(id, _)| *id == layout.source()).unwrap();
            slots.push(plan.storage_slots[index]);

            // The masked scores and weights reuse one product slot after the reduction reads the scores.
            let owners =
                plan.matrix.slots.values().filter(|id| id.region() == layout.source().region()).collect::<Vec<_>>();
            assert_eq!(owners.len(), 2);
            assert_eq!(owners[0], owners[1]);
        }
        assert_eq!(slots[0], slots[1]);
        assert_eq!(plan.shared_memory.buffers[slots[0]].0, ArrayType::new_static(DataType::U8, [3 * 8192]));

        let module = Compiler.module(&context, &kernel, &target, &options, &schedule).unwrap();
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
        assert_eq!(transfers, [true, true, true, true, true, false, false, false, false]);
        assert_serializes(&module);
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

        // Splitting the largest right transport must change both its users. Neither may retain a sum or a left operand
        // across iterations because the intervening product overwrites the same physical allocations.
        let schedule = schedule.with_maximum_scratch_bytes(plan.shared_memory.bytes - 1);
        let context = Context::new();
        let module = Compiler.module(&context, &kernel, &target, &options, &schedule).unwrap();
        let mut products = Vec::new();
        for operation in operations(&module) {
            match operation.name().as_str().unwrap() {
                "llvm.call_intrinsic" => products.push(
                    operation.string_attribute("intrin").unwrap().string().as_str().unwrap().ends_with(".tensor"),
                ),
                "nvvm.tcgen05.st" | "nvvm.tcgen05.ld" => {
                    assert_eq!(operation.parent_operation().unwrap().unwrap().name().as_str(), Ok("scf.for"));
                }
                _ => {}
            }
        }
        assert_eq!(products, [true, true, true, true, false, true, true, true, true]);
        assert_serializes(&module);
    }
}
