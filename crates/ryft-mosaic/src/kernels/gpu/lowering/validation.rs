//! Resource planning and admission for Mosaic GPU kernels.
//!
//! [`Plan::new`] checks the launch dimensions, native buffer layout and source compilation limits of a
//! [`VerifiedKernel`]. Each materialized array has one [`ValueId`] that owns its storage. A region borrows its inputs,
//! except when a loop needs to preserve a forwarded value across simultaneous updates. Uniform indices, deferred
//! expressions and exclusive updates of an accumulator avoid extra allocations.
//!
//! Matrix products can read complete parameter windows directly or prefetch them into shared slots. A completed
//! operation can also lend its barrier and packed inputs to a later product. [`Plan::shared_layout`] lists only the
//! physical allocations, in launch order. Its alignments determine both the conservative byte budget and the shared
//! memory declarations emitted in the module.

use std::collections::{HashMap, HashSet};
use std::ops::Range;

use ryft_core::{
    Array, ArrayAddressing, ArrayIrOperation, ArrayIrType, ArrayIrValue, ArrayOperation, ArrayType, AtomId, DataType,
    DimensionOperation, DotOperation, Instruction, InstructionId, Memory, Operation, RegionId, RegionRef, Typed,
    ValueId,
};
use ryft_kernels::{
    GridExecution, KernelExtension, KernelOperation, KernelParameterAccess, KernelSchedule, KernelSwapLowering,
    VerifiedKernel,
};

use crate::kernels::gpu::lowering::memory::{plan_tma_copies, validate_copy_source, validate_source_window};
use crate::kernels::gpu::lowering::{MatrixPlan, Plan, arrays, copy_depth, mma, tmem};
use crate::kernels::gpu::operations::GpuOperation;
use crate::kernels::gpu::tmem::TmemOperation;
use crate::kernels::gpu::{Error, MAXIMUM_COPY_GROUPS, Mma, Options, Target};

// TODO(eaplatanios): Review this module.

impl Plan {
    /// Plans the storage layout and checks source work, native integer limits, ABI layout and resource budgets.
    pub(super) fn new<Extension: KernelExtension + Into<GpuOperation>>(
        kernel: &VerifiedKernel<'_, Extension>,
        target: &Target,
        options: &Options,
        schedule: &KernelSchedule,
    ) -> Result<Self, Error> {
        if options.mma().is_some() {
            target.validate_wgmma(schedule, None)?;
        }

        // Only kernels with specialized scalar prefetches and static grid extents can pass verification.
        let logical = kernel.definition().operation();
        let parallel_count = logical.grid().parallel_count().unwrap();
        if parallel_count > i32::MAX as usize / target.blocks_per_cluster() as usize {
            return Err(Error::Invalid {
                message: "flattened grid exceeds the native launch dimension range".to_owned(),
            });
        }

        let mut buffer_types = logical.parameter_input_types().cloned().collect::<Vec<_>>();
        let input_count = buffer_types.len();
        buffer_types.extend(logical.parameter_output_types().cloned());
        if buffer_types.len() > i32::MAX as usize {
            return Err(Error::Invalid { message: "native buffer count exceeds the signed index range".to_owned() });
        }
        for r#type in &buffer_types {
            validate_array(r#type)?;
        }

        let buffer_indices = logical
            .parameter_slots()
            .map(|(input, output)| match output {
                Some(index) => input_count + index,
                None => input.unwrap(),
            })
            .collect();

        let mut plan = Self {
            storage: Vec::new(),
            counted_loops: HashMap::new(),
            accumulators: HashMap::new(),
            buffer_types,
            buffer_indices,
            shared_memory_bytes: 0,
            grid_extents: logical.grid().static_extents().unwrap(),
            parallel_count,
            tma_copies: Vec::new(),
            instruction_scratch: Vec::new(),
            uses_tmem: false,
            matrix: MatrixPlan::default(),
            producers: target.threads_per_block(),
        };
        plan.plan_body(kernel, target, options, schedule)?;

        if options.tma() {
            plan.tma_copies = plan_tma_copies(kernel, plan.buffer_types.len())?;
            plan.storage
                .extend(plan.tma_copies.iter().map(|copy| (copy.token(), ArrayType::scalar(DataType::U64))));
        }

        // Reused barriers and packed operands have a single physical owner.
        plan.storage.sort_by_key(|(value, _)| *value);
        plan.storage
            .retain(|(id, _)| !plan.matrix.direct.contains_key(id) && !plan.matrix.slots.contains_key(id));
        plan.instruction_scratch.retain(|(id, _)| !plan.matrix.transports.contains_key(id));

        let maximum = schedule.maximum_scratch_bytes().unwrap_or(usize::MAX).min(target.maximum_shared_memory_bytes());
        plan.shared_memory_bytes = plan.validate_shared_memory(maximum)?;

        if (!options.tma() || !plan.matrix.prefetches.is_empty()) && copy_depth(schedule) > MAXIMUM_COPY_GROUPS {
            return Err(Error::CopyDepth);
        }
        if !plan.matrix.prefetches.is_empty()
            && let Some(warps) = schedule.producer_warps()
        {
            plan.producers = match warps.get() {
                count @ 1..=3 => 32 * count as u32,
                requested => return Err(Error::ProducerWarps { requested }),
            };
        }

        Ok(plan)
    }

    /// Returns shared array types and byte alignments in launch argument order.
    pub(super) fn shared_layout(&self) -> impl Iterator<Item = (&ArrayType, usize)> {
        let storage = self.storage.iter().map(|(owner, r#type)| {
            let alignment = if self.tma_copies.iter().any(|copy| copy.destination() == *owner) { 128 } else { 16 };
            (r#type, alignment)
        });
        let scratch = self.instruction_scratch.iter().flat_map(|(_, types)| types).map(|r#type| (r#type, 256));
        storage.chain(scratch)
    }

    /// Returns the snapshots that use copy groups even when TMA handles explicit copies.
    pub(in crate::kernels::gpu) fn prefetches(&self) -> &HashSet<ValueId> {
        &self.matrix.prefetches
    }

    /// Returns whether this instruction drains pending copy groups. Native instructions and nested regions start with
    /// no pending groups. In a cluster, a barrier protecting a shared read or write drains earlier groups before the
    /// blocks rendezvous. A store forwarded from a tensor memory load and an operation overlapping a matrix product can
    /// skip their barriers only immediately after a native instruction, when the groups are already empty.
    pub(in crate::kernels::gpu) fn drains_copy_groups<Extension: KernelExtension>(
        &self,
        target: &Target,
        id: InstructionId,
        instruction: &Instruction<KernelOperation<Extension>>,
    ) -> bool {
        if !instruction.regions().is_empty() || matches!(instruction.operation(), KernelOperation::Extension(_)) {
            return true;
        }
        if target.blocks_per_cluster() == 1 || matches!(instruction.operation(), KernelOperation::AsyncCopy(_)) {
            return false;
        }
        requires_barrier(instruction, |atom| {
            let value = ValueId::new(id.region(), atom);
            !self.accumulators.contains_key(&value) && self.storage.binary_search_by_key(&value, |(id, _)| *id).is_err()
        })
    }

    /// Returns the induction position and range if lowering may omit the loop predicate.
    pub(super) fn counted_loop(&self, instruction: InstructionId) -> Option<(usize, Range<usize>)> {
        self.counted_loops.get(&instruction).cloned()
    }

    /// Returns the incoming carry whose storage this sum can update directly.
    pub(super) fn accumulator(&self, sum: ValueId) -> Option<AtomId> {
        self.accumulators.get(&sum).copied()
    }

    /// Returns the checked number of parallel programs before cluster expansion.
    pub(super) fn parallel_count(&self) -> usize {
        self.parallel_count
    }

    /// Collects loop and matrix placement constraints before assigning storage and validating each region.
    fn plan_body<Extension: KernelExtension + Into<GpuOperation>>(
        &mut self,
        kernel: &VerifiedKernel<'_, Extension>,
        target: &Target,
        options: &Options,
        schedule: &KernelSchedule,
    ) -> Result<(), Error> {
        let body = kernel.definition().body();
        let mut loop_bodies = vec![false; body.regions().len()];
        let mut uses = vec![0usize; body.regions().len()];
        let mut counted = vec![None; body.regions().len()];
        for (id, instruction) in body.entry_region_ref().instructions_in_closure() {
            if let Some(operation) = tmem_operation(instruction) {
                if id.region() != body.entry_region_ref().id() {
                    return Err(Error::Unsupported {
                        operation: operation.name(),
                        reason: "tensor memory operations must remain in the kernel entry region".to_owned(),
                    }
                    .at_instruction(id, instruction.provenance()));
                }
                if !self.uses_tmem {
                    tmem::admit(target).map_err(|error| error.at_instruction(id, instruction.provenance()))?;
                    self.uses_tmem = true;
                }

                if target.blocks_per_cluster() == 2
                    && matches!(operation, TmemOperation::MmaBlockScaled { .. } | TmemOperation::MmaNvfp4 { .. })
                {
                    self.matrix.partitioned.insert(ValueId::new(id.region(), instruction.inputs()[2]));
                }
            }

            for nested in instruction.regions() {
                uses[nested.index()] += 1;
            }
            if matches!(instruction.operation(), KernelOperation::Portable(ArrayIrOperation::While(_))) {
                loop_bodies[instruction.regions()[1].index()] = true;
                if let Some((position, range)) = kernel.counted_loop(id) {
                    self.counted_loops.insert(id, (position, range));
                    for nested in instruction.regions() {
                        counted[nested.index()] = Some(position);
                    }
                }
            }
        }

        if self.uses_tmem {
            plan_matrix_parameters(kernel, target, &mut self.matrix);
        }

        let mut work = 0;
        for (region_index, region) in body.regions().iter().enumerate() {
            work = checked_work(work, region.instructions().len(), options.maximum_instructions())?;
            let region = body.region_ref(RegionId::new(region_index))?;

            // The same region can receive different inputs at different call sites.
            let exclusive = counted[region_index].filter(|_| uses[region_index] == 1);
            let induction = exclusive.filter(|_| loop_bodies[region_index]);
            let predicate = exclusive.is_some() && !loop_bodies[region_index];
            if let Some(position) = induction {
                plan_accumulators(region, position, &mut self.accumulators);
            }

            let depths = deferred_depths(region, options);
            let indices = uniform_indices(region, induction, &self.counted_loops);
            if self.uses_tmem && region.id() == body.entry_region_ref().id() {
                plan_tensor_memory(
                    kernel,
                    target,
                    &self.matrix,
                    &indices,
                    &depths,
                    &mut self.storage,
                    &mut self.instruction_scratch,
                )?;
            }

            let skip_storage = omitted_storage(kernel, region, loop_bodies[region_index]);
            for (atom_index, atom) in region.atoms().iter().enumerate() {
                let atom_type = atom.r#type();
                if let ArrayIrType::Array(r#type) = atom_type.as_ref() {
                    let count = validate_array(r#type)?;
                    if atom.as_constant().is_some() {
                        work = checked_work(work, count, options.maximum_instructions())?;
                    }

                    let id = ValueId::new(region.id(), AtomId::new(atom_index));
                    if !predicate
                        && !skip_storage[atom_index]
                        && depths[atom_index] == 0
                        && !indices[atom_index]
                        && !self.accumulators.contains_key(&id)
                    {
                        self.storage.push((id, r#type.clone()));
                    }
                } else if matches!(atom.as_constant(), Some(ArrayIrValue::Dimension(_))) {
                    work = checked_work(work, 1, options.maximum_instructions())?;
                }
            }

            for (index, instruction) in region.instructions().iter().enumerate() {
                let id = InstructionId::new(region.id(), index);
                self.plan_instruction(region, id, target, options, schedule, &mut work)
                    .map_err(|error| error.at_instruction(id, instruction.provenance()))?;
            }
        }
        Ok(())
    }

    /// Validates the instruction's native requirements and charges its literals, scratch arrays and packed inputs.
    fn plan_instruction<Extension: KernelExtension + Into<GpuOperation>>(
        &mut self,
        region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
        id: InstructionId,
        target: &Target,
        options: &Options,
        schedule: &KernelSchedule,
        work: &mut usize,
    ) -> Result<(), Error> {
        let instruction = &region.instructions()[id.index()];
        let literal_elements = match instruction.operation() {
            KernelOperation::Portable(
                ArrayIrOperation::Dimension(DimensionOperation::Constant(_))
                | ArrayIrOperation::Array(ArrayOperation::FillLike(_)),
            ) => 1,
            KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Constant(operation))) => {
                ArrayAddressing::new(operation.value().r#type().into_owned())?.element_count()
            }
            _ => 0,
        };
        if literal_elements != 0 {
            *work = checked_work(*work, literal_elements, options.maximum_instructions())?;
        }

        match instruction.operation() {
            KernelOperation::Portable(ArrayIrOperation::Array(operation)) => {
                let [output] = instruction.outputs() else {
                    return Err(Error::Unsupported {
                        operation: operation.name(),
                        reason: "array operation requires exactly one output".to_owned(),
                    });
                };
                let inputs = instruction.inputs().iter().map(|&input| array_type(region, input)).collect::<Vec<_>>();
                let output = array_type(region, *output);
                let transport = match (options.mma(), operation) {
                    (Some(Mma::Wgmma), ArrayOperation::Dot(operation)) => {
                        mma::requirements(operation, &inputs, &output)?
                    }
                    (Some(Mma::Wgmma), ArrayOperation::ScaledDot(operation)) => {
                        mma::scaled_requirements(operation, &inputs, &output)?
                    }
                    _ => return arrays::validate(operation, &inputs, &output),
                };
                self.instruction_scratch.push((id, transport.into()));
            }
            KernelOperation::Scratch(scratch) => {
                if scratch.alignment() > 16 {
                    return Err(Error::Unsupported {
                        operation: scratch.name(),
                        reason: "scratch alignment above 16 bytes is not supported".to_owned(),
                    });
                }
                validate_array(scratch.referent())?;
                self.storage.push((ValueId::new(id.region(), instruction.outputs()[0]), scratch.referent().clone()));
            }
            KernelOperation::Extension(extension) => match extension.clone().into() {
                GpuOperation::Tmem(_) => {}
                GpuOperation::Wgmma => {
                    target.validate_wgmma(schedule, Some(GpuOperation::Wgmma.name()))?;
                    let operation = DotOperation::matmul().with_accumulation_type(DataType::F32);
                    let inputs = [0, 1].map(|index| array_type(region, instruction.inputs()[index]));
                    let output = array_type(region, instruction.outputs()[0]);
                    let transport = mma::requirements(&operation, &inputs, &output)?;
                    self.instruction_scratch.push((id, transport.into()));
                }
                native @ (GpuOperation::Nvfp4 { .. } | GpuOperation::Nvfp4Sparse { .. }) => {
                    let left = array_type(region, instruction.inputs()[0]);
                    let output = array_type(region, instruction.outputs()[0]);
                    validate_nvfp4(target, native, &left, &output)?;
                }
            },
            _ => {}
        }

        Ok(())
    }

    /// Counts the complete layout so a rejected kernel reports the budget needed to admit it.
    fn validate_shared_memory(&self, maximum: usize) -> Result<usize, Error> {
        let mut required = 0usize;
        for (r#type, alignment) in self.shared_layout() {
            let bytes = ArrayAddressing::new(r#type.clone())?.storage_byte_len();

            // Outlining can reorder globals. After rounding each allocation up to its own alignment, the preceding end
            // is always a multiple of 16, so the worst remaining gap is the new alignment minus 16 bytes.
            required = bytes
                .checked_next_multiple_of(alignment)
                .and_then(|rounded| rounded.checked_add(alignment - 16))
                .and_then(|charge| required.checked_add(charge))
                .ok_or(Error::SharedMemory { required: usize::MAX, maximum })?;
        }
        if required > maximum {
            return Err(Error::SharedMemory { required, maximum });
        }
        Ok(required)
    }
}

/// Returns whether an ordinary array operation can overlap an outstanding tensor memory issue. The operation reads
/// immutable inputs and writes its own result. Between a commit and its wait, no consumer can observe the result before
/// the wait's block barrier publishes it.
pub(super) fn overlaps_tensor_memory<Extension: KernelExtension + Into<GpuOperation>>(
    instructions: &[Instruction<KernelOperation<Extension>>],
    index: usize,
) -> bool {
    let (Some(commit), Some(wait)) = (instructions[..index].last(), instructions.get(index + 1)) else {
        return false;
    };
    matches!(instructions[index].operation(), KernelOperation::Portable(ArrayIrOperation::Array(_)))
        && tmem_operation(commit) == Some(TmemOperation::Commit)
        && tmem_operation(wait) == Some(TmemOperation::Wait)
        && commit.inputs() == wait.inputs()
}

/// Returns whether a literal has the scalar `I64` type used for uniform indices.
pub(super) fn index_literal(value: &Array) -> bool {
    value.r#type().data_type() == DataType::I64 && value.r#type().rank() == 0
}

/// Returns the flat element count after checking the native layout and index limits without constructing MLIR.
///
/// Returns [`Error::Unsupported`] for well-formed arrays with a dynamic shape, host memory, a sharding, an unsupported
/// element type, or a layout other than untiled dense row-major. The caller can then try another compiler. An array
/// beyond the native index limits is [`Error::Invalid`].
pub(super) fn validate_array(r#type: &ArrayType) -> Result<usize, Error> {
    let Some(shape) = r#type.static_shape() else {
        return Err(Error::Unsupported { operation: "array", reason: "requires static array shapes".to_owned() });
    };
    if r#type.memory() != Memory::Device {
        return Err(Error::Unsupported { operation: "array", reason: "requires device-resident arrays".to_owned() });
    }
    if r#type.sharding().is_some() {
        return Err(Error::Unsupported {
            operation: "array",
            reason: "requires unsharded kernel-local array types".to_owned(),
        });
    }

    if !matches!(
        r#type.data_type(),
        DataType::Boolean
            | DataType::U8
            | DataType::F8E4M3FN
            | DataType::F8E8M0FNU
            | DataType::I32
            | DataType::U32
            | DataType::I64
            | DataType::U64
            | DataType::F16
            | DataType::BF16
            | DataType::F32
            | DataType::F64,
    ) {
        return Err(Error::Unsupported {
            operation: "array",
            reason: format!("unsupported array element type `{}`", r#type.data_type()),
        });
    }

    if shape.dimensions().iter().any(|extent| *extent > i32::MAX as usize) {
        return Err(Error::Invalid { message: "array extent exceeds the native signed index range".to_owned() });
    }
    if !r#type.has_contiguous_row_major_layout() {
        return Err(Error::Unsupported {
            operation: "array",
            reason: "requires untiled dense row-major arrays".to_owned(),
        });
    }

    let addressing = ArrayAddressing::new(r#type.clone())?;
    if addressing.element_count() > i32::MAX as usize || addressing.storage_byte_len() > i64::MAX as usize {
        return Err(Error::Invalid { message: "array storage exceeds native index limits".to_owned() });
    }
    Ok(addressing.element_count())
}

/// Marks the arrays that borrow storage from the caller and the unused swap results that lower to stores.
fn omitted_storage<Extension: KernelExtension>(
    kernel: &VerifiedKernel<'_, Extension>,
    region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
    loop_body: bool,
) -> Vec<bool> {
    // Region inputs borrow the caller's storage. A loop body needs a snapshot only when it forwards an old input into
    // another position. Multiple consumers of that input share the same snapshot.
    let mut skip_storage = vec![false; region.atoms().len()];
    for input in region.input_ids() {
        skip_storage[input.index()] = true;
    }
    if loop_body {
        for (input, output) in region.input_ids().iter().zip(region.output_ids()) {
            if input != output {
                skip_storage[output.index()] = false;
            }
        }
    }

    // A swap whose old value is unused is a store, including the first write to an uninitialized output.
    for (index, instruction) in region.instructions().iter().enumerate() {
        if matches!(
            instruction.operation(),
            KernelOperation::Portable(ArrayIrOperation::ReferenceSwap(_)) | KernelOperation::MaskedSwap(_),
        ) && kernel.definition().references().swap_lowering(InstructionId::new(region.id(), index))
            == Some(KernelSwapLowering::Store)
        {
            skip_storage[instruction.outputs()[0].index()] = true;
        }
    }
    skip_storage
}

/// Returns the type of a verified array input or output.
fn array_type<Extension: KernelExtension>(
    region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
    atom: AtomId,
) -> ArrayType {
    let ArrayIrType::Array(r#type) = region.atoms()[atom.index()].r#type().into_owned() else { unreachable!() };
    r#type
}

/// Checks the native warp size and tile constraints of a dense or sparse NVFP4 instruction.
fn validate_nvfp4(target: &Target, native: GpuOperation, left: &ArrayType, output: &ArrayType) -> Result<(), Error> {
    if !matches!(target.compute_capability(), (12, 0) | (12, 1)) || target.threads_per_block() != 32 {
        return Err(Error::Unsupported {
            operation: native.name(),
            reason: "native block scaled warp MMA requires compute capability 12.0 or 12.1 and exactly 32 threads \
                     per block"
                .to_owned(),
        });
    }

    // Each native tile consumes 32 packed bytes from the left input, representing 64 dense or 128 sparse values.
    let left = left.static_shape().unwrap();
    let output = output.static_shape().unwrap();
    if output.dimensions()[0] == 0
        || !output.dimensions()[0].is_multiple_of(16)
        || output.dimensions()[1] == 0
        || !output.dimensions()[1].is_multiple_of(8)
        || !left.dimensions()[1].is_multiple_of(32)
    {
        return Err(Error::Unsupported {
            operation: native.name(),
            reason: if matches!(native, GpuOperation::Nvfp4Sparse { .. }) {
                "native sparse NVFP4 requires positive `M`, `N`, and `K` divisible by 16, 8, and 128 respectively"
            } else {
                "native NVFP4 requires positive `M`, `N`, and `K` divisible by 16, 8, and 64 respectively"
            }
            .to_owned(),
        });
    }
    Ok(())
}

/// Returns whether the instruction needs a block barrier. Materialized outputs are published after the write, and
/// scalar conversions finish reading shared storage before its reuse. Copy groups and native extensions manage their
/// own synchronization.
fn requires_barrier<Extension: KernelExtension>(
    instruction: &Instruction<KernelOperation<Extension>>,
    deferred: impl FnOnce(AtomId) -> bool,
) -> bool {
    match instruction.operation() {
        KernelOperation::Scratch(_)
        | KernelOperation::Portable(
            ArrayIrOperation::Dimension(_)
            | ArrayIrOperation::DimensionSize(_)
            | ArrayIrOperation::DimensionToScalar(_),
        ) => false,
        KernelOperation::Portable(ArrayIrOperation::DimensionFromScalar(_)) => !deferred(instruction.inputs()[0]),
        KernelOperation::Portable(ArrayIrOperation::Array(_) | ArrayIrOperation::ReferenceRead(_))
        | KernelOperation::TileLoad(_) => !instruction.outputs().first().is_some_and(|output| deferred(*output)),
        _ => true,
    }
}

/// Returns the native tensor memory operation, if any, at an instruction.
fn tmem_operation<Extension: KernelExtension + Into<GpuOperation>>(
    instruction: &Instruction<KernelOperation<Extension>>,
) -> Option<TmemOperation> {
    if let KernelOperation::Extension(extension) = instruction.operation()
        && let GpuOperation::Tmem(operation) = extension.clone().into()
    {
        Some(operation)
    } else {
        None
    }
}

/// Plans allocations and completion barriers in entry region order. The portable verifier checks token pairing. Native
/// placement also requires direct inputs and ordered physical allocations.
fn plan_tensor_memory<Extension: KernelExtension + Into<GpuOperation>>(
    kernel: &VerifiedKernel<'_, Extension>,
    target: &Target,
    matrix: &MatrixPlan,
    indices: &[bool],
    depths: &[u8],
    storage: &mut Vec<(ValueId, ArrayType)>,
    scratch: &mut Vec<(InstructionId, Vec<ArrayType>)>,
) -> Result<(), Error> {
    let region = kernel.definition().body().entry_region_ref();
    let grid = kernel.definition().operation().grid();
    let repeated = grid
        .axes()
        .iter()
        .zip(grid.static_extents().unwrap())
        .any(|(axis, extent)| axis.execution() == GridExecution::Sequential && extent > 1);

    let mut allocations = HashMap::<ValueId, (usize, InstructionId)>::new();
    let mut pending = None;
    let mut previous_columns = None;

    let mut validate = |index: usize| {
        let instruction = &region.instructions()[index];
        let id = InstructionId::new(region.id(), index);
        let operation = tmem_operation(instruction);

        // Any intervening barrier would synchronize the block before the pending wait. One adjacent array operation may
        // defer publication until the wait itself.
        if pending.is_some()
            && !matches!(operation, Some(TmemOperation::Commit | TmemOperation::Wait))
            && !overlaps_tensor_memory(region.instructions(), index)
            && requires_barrier(instruction, |atom| {
                let value = ValueId::new(region.id(), atom);
                indices[atom.index()]
                    || depths[atom.index()] != 0
                    || matrix.prefetches.contains(&value)
                    || matrix.direct.contains_key(&value)
            })
        {
            return Err(Error::Unsupported {
                operation: instruction.operation().name(),
                reason: "wait for the pending tensor memory operation before synchronizing the block".to_owned(),
            });
        }

        let Some(operation) = operation else {
            if instruction.inputs().iter().any(|input| {
                let owner = ValueId::new(region.id(), *input);
                allocations.contains_key(&owner) || pending == Some(owner)
            }) {
                return Err(Error::Unsupported {
                    operation: instruction.operation().name(),
                    reason: "only tensor memory operations may use their allocations and completion tokens".to_owned(),
                });
            }
            return Ok(());
        };

        match operation {
            TmemOperation::Allocate { .. } | TmemOperation::AllocateScales { .. } => {
                let columns = match operation {
                    TmemOperation::Allocate { rows, columns } => {
                        if u32::from(rows) != 128 * target.blocks_per_cluster() {
                            return Err(Error::Unsupported {
                                operation: operation.name(),
                                reason: "tensor memory accumulator rows must equal 128 times the blocks per cluster"
                                    .to_owned(),
                            });
                        }
                        usize::from(columns)
                    }
                    TmemOperation::AllocateScales { rows, blocks, data_type } => {
                        if data_type == DataType::F8E4M3FN {
                            scratch.push((
                                id,
                                vec![ArrayType::new_static(DataType::U8, [usize::from(rows), usize::from(blocks)])],
                            ));
                        }
                        tmem::scale_columns(usize::from(rows), usize::from(blocks))?
                    }
                    _ => unreachable!(),
                };
                let result = ValueId::new(region.id(), instruction.outputs()[0]);

                // Widths cannot increase even across releases. A repeated sequence must also satisfy this on the
                // backedge, which makes every allocation in it the same width.
                if let Some(previous) = previous_columns
                    && (columns > previous || repeated && columns != previous)
                {
                    return Err(Error::Unsupported {
                        operation: operation.name(),
                        reason: "tensor memory allocation widths must not increase, including across sequential grid \
                                 iterations"
                            .to_owned(),
                    });
                }
                previous_columns = Some(columns);
                if allocations.values().map(|(columns, _)| *columns).sum::<usize>() + columns > 512 {
                    return Err(Error::Unsupported {
                        operation: operation.name(),
                        reason: "live tensor memory allocations exceed 512 columns per CTA".to_owned(),
                    });
                }
                allocations.insert(result, (columns, id));
                storage.push((result, ArrayType::scalar(DataType::U32)));
            }
            TmemOperation::CopyScales => {
                let destination = ValueId::new(region.id(), instruction.inputs()[1]);
                if !allocations.contains_key(&destination) {
                    return Err(Error::Unsupported {
                        operation: operation.name(),
                        reason: "scale destination must be a live direct tensor memory allocation".to_owned(),
                    });
                }

                let input_type = array_type(region, instruction.inputs()[0]);
                let transport = tmem::scale_requirements(&input_type, matrix.partitioned.contains(&destination))?;
                scratch.push((id, vec![transport]));
                let result = ValueId::new(region.id(), instruction.outputs()[0]);
                storage.push((result, ArrayType::scalar(DataType::U64)));
                pending = Some(result);
            }
            TmemOperation::Mma { .. } | TmemOperation::MmaBlockScaled { .. } | TmemOperation::MmaNvfp4 { .. } => {
                let scaled = !matches!(operation, TmemOperation::Mma { .. });
                let destination = ValueId::new(region.id(), instruction.inputs()[if scaled { 4 } else { 2 }]);
                if !allocations.contains_key(&destination) {
                    return Err(Error::Unsupported {
                        operation: operation.name(),
                        reason: "matrix destination must be a live direct tensor memory allocation".to_owned(),
                    });
                }

                if scaled {
                    let [left_scale, right_scale] =
                        [2, 3].map(|index| ValueId::new(region.id(), instruction.inputs()[index]));
                    if !allocations.contains_key(&left_scale) || !allocations.contains_key(&right_scale) {
                        return Err(Error::Unsupported {
                            operation: operation.name(),
                            reason: "matrix scales must be live direct tensor memory allocations".to_owned(),
                        });
                    }
                    if matrix.partitioned.contains(&right_scale) {
                        return Err(Error::Unsupported {
                            operation: operation.name(),
                            reason: "left and right scales in a two-block product require separate tensor memory \
                                     allocations"
                                .to_owned(),
                        });
                    }
                }

                let result = ValueId::new(region.id(), instruction.outputs()[0]);
                let inputs = [0, 1].map(|index| array_type(region, instruction.inputs()[index]));
                scratch.push((id, tmem::requirements(inputs)?.into()));
                storage.push((result, ArrayType::scalar(DataType::U64)));
                pending = Some(result);
            }
            TmemOperation::Commit => {}
            TmemOperation::Wait => {
                pending = None;
            }
            TmemOperation::Load | TmemOperation::Release => {
                let allocation = ValueId::new(region.id(), instruction.inputs()[0]);
                if !allocations.contains_key(&allocation) {
                    return Err(Error::Unsupported {
                        operation: operation.name(),
                        reason: "tensor memory access requires a live direct allocation".to_owned(),
                    });
                }
                if operation == TmemOperation::Release {
                    allocations.remove(&allocation);
                }
            }
        }

        Ok(())
    };
    for (index, instruction) in region.instructions().iter().enumerate() {
        let id = InstructionId::new(region.id(), index);
        validate(index).map_err(|error| error.at_instruction(id, instruction.provenance()))?;
    }

    // Identify the first outstanding allocation in program order, independent of hash iteration order.
    if let Some(id) = allocations.values().map(|(_, id)| *id).min() {
        let instruction = &region.instructions()[id.index()];
        return Err(Error::Unsupported {
            operation: instruction.operation().name(),
            reason: "every tensor memory allocation must be explicitly released before kernel exit".to_owned(),
        }
        .at_instruction(id, instruction.provenance()));
    }
    Ok(())
}

/// Forwards a complete, immutable tile directly to operand packing and a final load directly to its sole store. A
/// deferred read cannot change the observed value. The only instruction that can move past the write is the private
/// release of the same accumulator. Keep separate snapshots for copies, views and all other consumers.
fn plan_matrix_parameters<Extension: KernelExtension + Into<GpuOperation>>(
    kernel: &VerifiedKernel<'_, Extension>,
    target: &Target,
    plan: &mut MatrixPlan,
) {
    let entry = kernel.definition().body().entry_region_ref();
    let call = kernel.definition().operation();
    let mut matrix_inputs = HashSet::new();
    let mut uses = vec![0usize; entry.atoms().len()];
    for instruction in entry.instructions() {
        for input in instruction.inputs() {
            uses[input.index()] += 1;
        }
        if let Some(TmemOperation::Mma { .. } | TmemOperation::MmaBlockScaled { .. } | TmemOperation::MmaNvfp4 { .. }) =
            tmem_operation(instruction)
        {
            matrix_inputs.extend(instruction.inputs()[..2].iter().copied());
        }
    }

    if target.blocks_per_cluster() == 1 {
        plan_matrix_prefetches(kernel, &uses, plan);
    }

    let complete = |input, access| {
        let Some(index) = entry.input_ids().iter().position(|id| *id == input) else { return false };
        let parameter = &call.parameters()[index];

        // All admitted vectors divide a tile row. A physical row containing a whole number of tiles keeps every vector
        // aligned, including at nonzero column offsets.
        let columns = parameter.mapping().block_shape()[1];
        parameter.access() == access
            && parameter.r#type().static_shape().unwrap().dimensions()[1].is_multiple_of(columns)
            && validate_source_window(parameter, &[], call.grid()).is_ok()
    };

    for instruction in entry.instructions() {
        let KernelOperation::Portable(ArrayIrOperation::ReferenceRead(read)) = instruction.operation() else {
            continue;
        };
        let output = instruction.outputs()[0];
        let id = ValueId::new(entry.id(), output);
        if uses[output.index()] == 1
            && matrix_inputs.contains(&output)
            && !plan.prefetches.contains(&id)
            && read.transforms().is_empty()
            && complete(instruction.inputs()[0], KernelParameterAccess::ReadOnly)
        {
            plan.direct.insert(id, instruction.inputs()[0]);
        }
    }

    for (index, load) in entry.instructions().iter().enumerate() {
        if tmem_operation(load) != Some(TmemOperation::Load) {
            continue;
        }

        let mut remaining = &entry.instructions()[index + 1..];
        if let [release, rest @ ..] = remaining
            && tmem_operation(release) == Some(TmemOperation::Release)
            && load.inputs() == release.inputs()
        {
            remaining = rest;
        }
        if let Some(store) = remaining.first()
            && let KernelOperation::Portable(ArrayIrOperation::ReferenceWrite(write)) = store.operation()
            && load.outputs() == &store.inputs()[1..]
            && uses[load.outputs()[0].index()] == 1
            && write.transforms().is_empty()
            && complete(store.inputs()[0], KernelParameterAccess::WriteOnly)
        {
            plan.direct.insert(ValueId::new(entry.id(), load.outputs()[0]), store.inputs()[0]);
        }
    }
}

/// Finds pairs of direct reads that can share the publication barrier of the preceding product. Both reads must target
/// complete, aligned windows of immutable parameters. No other instruction can observe an unfinished snapshot because
/// the wait immediately follows both reads and precedes the first use of either result.
fn plan_matrix_prefetches<Extension: KernelExtension + Into<GpuOperation>>(
    kernel: &VerifiedKernel<'_, Extension>,
    uses: &[usize],
    plan: &mut MatrixPlan,
) {
    let entry = kernel.definition().body().entry_region_ref();
    let call = kernel.definition().operation();
    let mut preceding = None;
    for (index, window) in entry.instructions().windows(6).enumerate() {
        let [issue, commit, left, right, wait, accumulate] = window else { unreachable!() };
        if !matches!(tmem_operation(issue), Some(TmemOperation::Mma { .. }))
            || tmem_operation(commit) != Some(TmemOperation::Commit)
            || tmem_operation(wait) != Some(TmemOperation::Wait)
            || tmem_operation(accumulate) != Some(TmemOperation::Mma { accumulate: true })
            || issue.outputs() != commit.inputs()
            || commit.inputs() != wait.inputs()
            || issue.inputs()[2] != accumulate.inputs()[2]
        {
            continue;
        }

        let eligible = [left, right].into_iter().zip(accumulate.inputs()).all(|(read, input)| {
            let KernelOperation::Portable(ArrayIrOperation::ReferenceRead(operation)) = read.operation() else {
                return false;
            };
            let Some(index) = entry.input_ids().iter().position(|id| id == &read.inputs()[0]) else {
                return false;
            };
            let source = &call.parameters()[index];
            read.outputs() == [*input]
                && operation.transforms().is_empty()
                && source.access() == KernelParameterAccess::ReadOnly
                && matches!(source.r#type().data_type(), DataType::F16 | DataType::BF16)
                && validate_copy_source(source, &[], call.grid()).is_ok()
        });
        if !eligible {
            continue;
        }

        let inputs = [0, 1].map(|index| ValueId::new(entry.id(), accumulate.inputs()[index]));
        plan.prefetches.extend(inputs);
        if !issue.inputs()[..2]
            .iter()
            .zip(&inputs)
            .all(|(old, new)| entry.atoms()[old.index()].r#type() == entry.atoms()[new.atom().index()].r#type())
        {
            continue;
        }

        // The wait completes the previous asynchronous reads and invalidates the barrier before the next pack. Each
        // subsequent issue can reinitialize the same barrier at phase zero.
        let current = InstructionId::new(entry.id(), index);
        let next = InstructionId::new(entry.id(), index + window.len() - 1);
        let transport = plan.transports.get(&current).copied().unwrap_or(current);
        plan.transports.insert(next, transport);
        let token = ValueId::new(entry.id(), issue.outputs()[0]);
        let barrier = plan.slots.get(&token).copied().unwrap_or(token);
        plan.slots.insert(ValueId::new(entry.id(), accumulate.outputs()[0]), barrier);

        // During a prefetch the current product still owns its operands. Only reuse snapshots from two products back in
        // the same chain if their sole consumer has completed its wait.
        if let Some((expected, previous)) = preceding
            && expected == current
        {
            for (input, old) in inputs.into_iter().zip(previous) {
                if plan.prefetches.contains(&old) && uses[old.atom().index()] == 1 {
                    let slot = plan.slots.get(&old).copied().unwrap_or(old);
                    plan.slots.insert(input, slot);
                }
            }
        }
        let previous_inputs = [0, 1].map(|index| ValueId::new(entry.id(), issue.inputs()[index]));
        preceding = Some((next, previous_inputs));
    }
}

/// Identifies scalar `I64` expressions that can remain in SSA. Literals, induction variables and dimension values agree
/// across the block, so indexing with them needs no shared stores or barriers.
fn uniform_indices<Extension: KernelExtension>(
    region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
    induction: Option<usize>,
    counted_loops: &HashMap<InstructionId, (usize, Range<usize>)>,
) -> Vec<bool> {
    let mut indices = region
        .atoms()
        .iter()
        .map(|atom| matches!(atom.as_constant(), Some(ArrayIrValue::Array(value)) if index_literal(value)))
        .collect::<Vec<_>>();
    if let Some(position) = induction {
        indices[region.input_ids()[position].index()] = true;
    }

    for (index, instruction) in region.instructions().iter().enumerate() {
        let uniform = match instruction.operation() {
            KernelOperation::Portable(ArrayIrOperation::DimensionToScalar(_)) => true,
            KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Constant(constant))) => {
                index_literal(constant.value())
            }
            KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Add(_) | ArrayOperation::Mul(_))) => {
                instruction.inputs().iter().all(|input| indices[input.index()])
            }
            KernelOperation::Portable(ArrayIrOperation::While(_)) => {
                if let Some(&(position, _)) = counted_loops.get(&InstructionId::new(region.id(), index)) {
                    indices[instruction.outputs()[position].index()] = true;
                }
                continue;
            }
            _ => false,
        };
        if uniform {
            indices[instruction.outputs()[0].index()] = true;
        }
    }

    // The input itself can still require a physical snapshot when forwarded into a different carry.
    if let Some(position) = induction {
        indices[region.input_ids()[position].index()] = false;
    }
    indices
}

/// Records loop carries that can hold their updated sums. Each thread can write back the element it just read when that
/// read is the only use of the incoming carry and the sum returns to the same position. Forwarding also counts as a
/// use.
fn plan_accumulators<Extension: KernelExtension>(
    region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
    induction: usize,
    accumulators: &mut HashMap<ValueId, AtomId>,
) {
    let mut uses = vec![0usize; region.atoms().len()];
    let mut sums = vec![None; region.atoms().len()];
    for instruction in region.instructions() {
        for input in instruction.inputs() {
            uses[input.index()] += 1;
        }
        if matches!(instruction.operation(), KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Add(_))))
        {
            sums[instruction.outputs()[0].index()] = Some(instruction.inputs());
        }
    }
    for output in region.output_ids() {
        uses[output.index()] += 1;
    }

    for (position, (&input, &output)) in region.input_ids().iter().zip(region.output_ids()).enumerate() {
        if position != induction
            && let Some(sum_inputs) = sums[output.index()]
            && uses[input.index()] == 1
            && uses[output.index()] == 1
            && sum_inputs.contains(&input)
            && sum_inputs
                .iter()
                .all(|id| region.atoms()[id.index()].r#type() == region.atoms()[output.index()].r#type())
        {
            accumulators.insert(ValueId::new(region.id(), output), input);
        }
    }
}

/// Computes the number of deferred operations along each value's longest input path. Zero requires storage. Only a
/// region with read-only accesses can defer tile snapshots. An ordinary dot can also feed an adjacent addition in a
/// region with writes, since the reduction uses immutable arrays and crosses no other operation. Single use prevents
/// the expression from escaping the region or growing through repeated uses. Bound the recursion depth even for long
/// sequences of shape changes.
fn deferred_depths<Extension: KernelExtension>(
    region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
    options: &Options,
) -> Vec<u8> {
    let mut depth = vec![0; region.atoms().len()];
    if options.mma().is_some()
        && region.instructions().iter().any(|instruction| {
            matches!(
                instruction.operation(),
                KernelOperation::Portable(ArrayIrOperation::Array(
                    ArrayOperation::Dot(_) | ArrayOperation::ScaledDot(_)
                )),
            )
        })
    {
        return depth;
    }

    let mut defer_tiles = region
        .instructions()
        .iter()
        .any(|instruction| matches!(instruction.operation(), KernelOperation::TileLoad(_)));
    if !defer_tiles
        && !region.instructions().iter().any(|instruction| {
            matches!(
                instruction.operation(),
                KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Dot(_))),
            )
        })
    {
        return depth;
    }

    let mut uses = vec![0u8; depth.len()];
    for instruction in region.instructions() {
        let scalar = match instruction.operation() {
            KernelOperation::Portable(ArrayIrOperation::Array(_)) => true,
            KernelOperation::TileLoad(_)
            | KernelOperation::Portable(
                ArrayIrOperation::Dimension(_)
                | ArrayIrOperation::DimensionFromScalar(_)
                | ArrayIrOperation::DimensionToScalar(_)
                | ArrayIrOperation::Compare(_)
                | ArrayIrOperation::ReferenceRead(_),
            ) => false,
            _ => {
                defer_tiles = false;
                false
            }
        };
        for input in instruction.inputs() {
            uses[input.index()] = if scalar { uses[input.index()].saturating_add(1) } else { 2 };
        }
    }
    for output in region.output_ids() {
        uses[output.index()] = 2;
    }

    for (index, instruction) in region.instructions().iter().enumerate() {
        let [output] = instruction.outputs() else { continue };
        if uses[output.index()] != 1 {
            continue;
        }
        match instruction.operation() {
            KernelOperation::TileLoad(_)
            | KernelOperation::Portable(ArrayIrOperation::Array(
                ArrayOperation::Reshape(_)
                | ArrayOperation::Transpose(_)
                | ArrayOperation::Broadcast(_)
                | ArrayOperation::BroadcastLike(_)
                | ArrayOperation::Select(_),
            )) if defer_tiles => {}
            KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Dot(_))) => {
                // Each thread must evaluate exactly one contraction per result element. Broadcasting the dot to a
                // larger shape could repeat the reduction many times.
                let Some(next) = region.instructions().get(index + 1) else { continue };
                if !matches!(
                    next.operation(),
                    KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Add(_)))
                ) || !next.inputs().contains(output)
                    || !next
                        .inputs()
                        .iter()
                        .all(|input| region.atoms()[input.index()].r#type() == region.atoms()[output.index()].r#type())
                {
                    continue;
                }
            }
            _ => continue,
        }
        let inputs = instruction.inputs().iter().map(|input| depth[input.index()]).max().unwrap_or(0);
        if inputs < 8 {
            depth[output.index()] = inputs + 1;
        }
    }
    depth
}

/// Adds a source work charge, rejecting totals above the instruction and literal limit.
fn checked_work(work: usize, additional: usize, maximum: usize) -> Result<usize, Error> {
    work.checked_add(additional).filter(|count| *count <= maximum).ok_or_else(|| Error::Invalid {
        message: "kernel instruction and literal count exceeds the source compilation limit".to_owned(),
    })
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;

    use pretty_assertions::assert_eq;
    use ryft_core::{
        AddOperation, ConstantOperation, Context, Dimension, DimensionBounds, DimensionFromScalarOperation,
        DimensionToScalarOperation, DimensionType, DimensionValue, DimensionVariable, ExpOperation, FillLikeOperation,
        Layout, LogicalMesh, MeshAxis, MeshAxisType, Placeholder, ProgramBuilder, ProgramError, ProvenanceScope,
        ReferenceRead, ReferenceWrite, Shape, Sharding, TiledLayout,
    };
    use ryft_kernels::KernelOperation::Extension;
    use ryft_kernels::{
        BoundaryPolicy, Grid, GridAxis, KernelCallOperation, KernelDefinition, KernelParameter, ParameterWindow,
        TileStoreOperation,
    };

    use crate::kernels::gpu::lowering::tests::tma_definition;
    use crate::kernels::gpu::operations::GpuOperation::Tmem;
    use crate::kernels::gpu::tests::copy_definition;

    use super::*;

    /// Builds explicit allocations so compiler ownership and live column limits are tested independently of MMA.
    fn tmem_definition(grid: Grid, columns: &[u16]) -> KernelDefinition<GpuOperation> {
        let operation = KernelCallOperation::from_windows(
            grid,
            vec![(ArrayType::scalar(DataType::F32), KernelParameterAccess::ReadOnly, ParameterWindow::WholeArray)],
            vec![],
        )
        .unwrap();
        KernelDefinition::trace(operation, |(references, _)| {
            let context = references[0].context();
            let mut allocations = Vec::new();
            for &columns in columns {
                allocations.push(
                    context
                        .bind(Extension(Tmem(TmemOperation::Allocate { rows: 128, columns })), vec![], &[])?
                        .remove(0),
                );
            }

            for allocation in allocations {
                context.bind(Extension(Tmem(TmemOperation::Release)), vec![], &[allocation])?;
            }
            Ok(())
        })
        .unwrap()
    }

    /// Copies the scales and optionally decodes a dimension while the copy is pending. Omit the release to test how the
    /// compiler locates an allocation still live on exit.
    fn scale_definition(
        data_type: DataType,
        release: bool,
        pending_input: Option<Array>,
    ) -> KernelDefinition<GpuOperation> {
        let scales = ArrayType::new_static(data_type, [128, 1]);
        let parameter = KernelParameter::whole_array(scales, KernelParameterAccess::ReadOnly).unwrap();
        let operation = KernelCallOperation::new(Grid::empty(), vec![parameter]).unwrap();
        KernelDefinition::trace(operation, |(references, _)| {
            let context = references[0].context();
            let source = references[0].read()?;
            let allocate = TmemOperation::AllocateScales { rows: 128, blocks: 1, data_type };
            let destination = context
                .invoke_with_provenance_scope(ProvenanceScope::new("scales"), || {
                    context.bind(Extension(Tmem(allocate)), vec![], &[])
                })?
                .remove(0);

            let token =
                context.bind(Extension(Tmem(TmemOperation::CopyScales)), vec![], &[source, destination.clone()])?;
            context.bind(Extension(Tmem(TmemOperation::Commit)), vec![], &token)?;

            if let Some(input) = pending_input {
                let bounds = DimensionBounds::non_negative(Some(2)).unwrap();
                let operation = DimensionFromScalarOperation::new(DimensionType::new("extent", bounds));
                let scalar = context.lift(ArrayIrValue::Array(input))?;
                context.bind(ArrayIrOperation::DimensionFromScalar(operation), vec![], &[scalar])?;
            }

            context.bind(Extension(Tmem(TmemOperation::Wait)), vec![], &token)?;
            if release {
                context.bind(Extension(Tmem(TmemOperation::Release)), vec![], &[destination])?;
            }
            Ok(())
        })
        .unwrap()
    }

    #[test]
    fn test_plan_new() {
        let scalar = ArrayType::scalar(DataType::I32);
        let definition = copy_definition(scalar.clone());
        let kernel = definition.verify().unwrap();
        let target = Target::new(9, 0).unwrap();
        let schedule = KernelSchedule::default();
        let options = Options::default();
        let plan = Plan::new(&kernel, &target, &options, &schedule).unwrap();

        let entry = definition.body().entry_region_ref();
        let snapshot = ValueId::new(entry.id(), entry.instructions()[0].outputs()[0]);
        assert_eq!(plan.buffer_types, [scalar.clone(), scalar.clone()]);
        assert_eq!(plan.buffer_indices, [1]);
        assert!(plan.grid_extents.is_empty());
        assert_eq!(plan.storage, [(snapshot, scalar)]);
        assert_eq!(plan.shared_memory_bytes, 16);

        assert!(matches!(
            Plan::new(&kernel, &target, &options, &schedule.with_maximum_scratch_bytes(15)),
            Err(Error::SharedMemory { required: 16, maximum: 15 }),
        ));
        assert!(matches!(
            Plan::new(&kernel, &target, &options.with_maximum_instructions(1), &schedule),
            Err(Error::Invalid { message })
                if message == "kernel instruction and literal count exceeds the source compilation limit",
        ));
    }

    #[test]
    fn test_plan_new_copy_depth() {
        let definition = tma_definition(1);
        let kernel = definition.verify().unwrap();
        let target = Target::new(9, 0).unwrap();
        let options = Options::default();
        let schedule = KernelSchedule::new().with_buffering_depth(NonZeroUsize::new(8).unwrap());
        Plan::new(&kernel, &target, &options, &schedule).unwrap();

        // TMA uses transaction barriers instead of copy groups.
        let deeper = schedule.with_buffering_depth(NonZeroUsize::new(9).unwrap());
        assert!(matches!(Plan::new(&kernel, &target, &options, &deeper), Err(Error::CopyDepth)));
        Plan::new(&kernel, &target, &options.with_tma(true), &deeper).unwrap();
    }

    #[test]
    fn test_plan_new_tma_resources() {
        let definition = tma_definition(1);
        let kernel = definition.verify().unwrap();
        let options = Options::default().with_tma(true);
        let plan = Plan::new(&kernel, &Target::new(12, 1).unwrap(), &options, &KernelSchedule::default()).unwrap();
        assert_eq!(plan.tma_copies.len(), 1);
        assert_eq!(plan.shared_memory_bytes, 384);
        assert_eq!(
            plan.storage,
            [
                (plan.tma_copies[0].destination(), ArrayType::new_static(DataType::F32, [64])),
                (plan.tma_copies[0].token(), ArrayType::scalar(DataType::U64)),
            ],
        );
        assert_eq!(plan.shared_layout().map(|(_, alignment)| alignment).collect::<Vec<_>>(), [128, 16]);

        assert!(matches!(
            Plan::new(
                &kernel,
                &Target::new(12, 1).unwrap(),
                &options,
                &KernelSchedule::default().with_maximum_scratch_bytes(383),
            ),
            Err(Error::SharedMemory { required: 384, maximum: 383 }),
        ));
    }

    #[test]
    fn test_plan_new_tmem_resources() {
        let definition = tmem_definition(Grid::empty(), &[256, 256]);
        let kernel = definition.verify().unwrap();
        let target = Target::new(10, 0).unwrap().with_threads_per_block(128).unwrap();
        let plan = Plan::new(&kernel, &target, &Options::default(), &KernelSchedule::default()).unwrap();
        assert!(plan.uses_tmem);
        assert_eq!(plan.shared_memory_bytes, 32);
        assert_eq!(
            plan.storage.iter().map(|(_, value)| value.clone()).collect::<Vec<_>>(),
            vec![ArrayType::scalar(DataType::U32), ArrayType::scalar(DataType::U32)],
        );

        let definition = tmem_definition(Grid::empty(), &[512, 32]);
        let kernel = definition.verify().unwrap();
        let result = Plan::new(&kernel, &target, &Options::default(), &KernelSchedule::default());
        let Err(Error::Instruction { location, source }) = result else {
            panic!("expected a diagnostic on the second tensor memory allocation");
        };
        assert_eq!(location.instruction(), InstructionId::new(definition.body().entry_region_ref().id(), 1));
        assert!(matches!(
            *source,
            Error::Unsupported { operation: "mosaic_gpu.tmem.allocate", reason }
                if reason == "live tensor memory allocations exceed 512 columns per CTA",
        ));
    }

    #[test]
    fn test_plan_new_tmem_allocation_order() {
        let target = Target::new(10, 0).unwrap().with_threads_per_block(128).unwrap();
        let repeated = Grid::new(vec![GridAxis::sequential(2usize)]).unwrap();
        let plan = |grid, columns| {
            let definition = tmem_definition(grid, columns);
            let kernel = definition.verify().unwrap();
            Plan::new(&kernel, &target, &Options::default(), &KernelSchedule::default()).map_err(Error::into_cause)
        };
        let reason = "tensor memory allocation widths must not increase, including across sequential grid iterations";

        plan(Grid::empty(), &[64, 32]).unwrap();
        assert!(matches!(
            plan(Grid::empty(), &[32, 64]),
            Err(Error::Unsupported { operation: "mosaic_gpu.tmem.allocate", reason: actual }) if actual == reason,
        ));

        // Even a decreasing pair is invalid across a backedge, where the first allocation follows the second.
        plan(repeated.clone(), &[32, 32]).unwrap();
        assert!(matches!(
            plan(repeated, &[64, 32]),
            Err(Error::Unsupported { operation: "mosaic_gpu.tmem.allocate", reason: actual }) if actual == reason,
        ));
    }

    #[test]
    fn test_plan_new_tmem_target() {
        let definition = tmem_definition(Grid::empty(), &[32]);
        let kernel = definition.verify().unwrap();
        let options = Options::default();
        let schedule = KernelSchedule::default();

        let target = Target::new(12, 1).unwrap().with_threads_per_block(128).unwrap();
        assert!(matches!(
            Plan::new(&kernel, &target, &options, &schedule).map_err(Error::into_cause),
            Err(Error::Unsupported { operation: "mosaic_gpu.tmem", reason })
                if reason == "`tcgen05` requires compute capability 10.0, 10.1, or 11.0 in the pinned compiler",
        ));

        let target = Target::new(10, 0).unwrap();
        assert!(matches!(
            Plan::new(&kernel, &target, &options, &schedule).map_err(Error::into_cause),
            Err(Error::Unsupported { operation: "mosaic_gpu.tmem", reason })
                if reason == "`tcgen05` requires exactly 128 threads per block",
        ));
    }

    #[test]
    fn test_plan_new_tmem_cluster_membership() {
        let definition = tmem_definition(Grid::empty(), &[32]);
        let kernel = definition.verify().unwrap();
        let target =
            Target::new(10, 0).unwrap().with_threads_per_block(128).unwrap().with_blocks_per_cluster(2).unwrap();
        assert!(matches!(
            Plan::new(&kernel, &target, &Options::default(), &KernelSchedule::default()).map_err(Error::into_cause),
            Err(Error::Unsupported { operation: "mosaic_gpu.tmem.allocate", reason })
                if reason == "tensor memory accumulator rows must equal 128 times the blocks per cluster",
        ));
    }

    #[test]
    fn test_plan_new_tmem_reference_access() {
        let array = ArrayType::new_static(DataType::F32, [128, 32]);
        let parameter = KernelParameter::whole_array(array, KernelParameterAccess::ReadWrite).unwrap();
        let call = KernelCallOperation::new(Grid::empty(), vec![parameter]).unwrap();
        let target = Target::new(10, 0).unwrap().with_threads_per_block(128).unwrap();
        let options = Options::default();
        let schedule = KernelSchedule::default();

        // Matching shape and element type do not authorize tensor memory access to a parameter.
        let definition = KernelDefinition::<GpuOperation>::trace(call.clone(), |(references, _)| {
            let result = references[0].context().bind(Extension(Tmem(TmemOperation::Load)), vec![], &references)?;
            references[0].write(&result[0])
        })
        .unwrap();
        let kernel = definition.verify().unwrap();
        assert!(matches!(
            Plan::new(&kernel, &target, &options, &schedule).map_err(Error::into_cause),
            Err(Error::Unsupported { operation: "mosaic_gpu.tmem.load", reason })
                if reason == "tensor memory access requires a live direct allocation",
        ));

        // Conversely, an ordinary reference write cannot target a tensor memory accumulator.
        let definition = KernelDefinition::<GpuOperation>::trace(call, |(references, _)| {
            let context = references[0].context();
            let allocate = TmemOperation::Allocate { rows: 128, columns: 32 };
            let destination = context.bind(Extension(Tmem(allocate)), vec![], &[])?;
            destination[0].write(&references[0].read()?)?;
            context.bind(Extension(Tmem(TmemOperation::Release)), vec![], &destination)?;
            Ok(())
        })
        .unwrap();
        let kernel = definition.verify().unwrap();
        assert!(matches!(
            Plan::new(&kernel, &target, &options, &schedule).map_err(Error::into_cause),
            Err(Error::Unsupported { operation: "reference_write", reason })
                if reason == "only tensor memory operations may use their allocations and completion tokens",
        ));
    }

    #[test]
    fn test_plan_new_tmem_scaled_placement() {
        /// A verified product with an invalid physical placement or lifetime.
        enum Placement {
            GlobalDestination,
            GlobalScales,
            CopyToGlobal,
            AliasedScales,
            Unreleased,
        }

        let plan = |placement| {
            let data_type = DataType::F8E8M0FNU;
            let parameters = [
                (ArrayType::new_static(DataType::F8E4M3FN, [256, 32]), KernelParameterAccess::ReadOnly),
                (ArrayType::new_static(DataType::F8E4M3FN, [32, 256]), KernelParameterAccess::ReadOnly),
                (ArrayType::new_static(data_type, [256, 1]), KernelParameterAccess::ReadWrite),
                (ArrayType::new_static(DataType::F32, [256, 256]), KernelParameterAccess::ReadWrite),
            ];
            let call = KernelCallOperation::new(
                Grid::empty(),
                parameters
                    .into_iter()
                    .map(|(r#type, access)| KernelParameter::whole_array(r#type, access).unwrap())
                    .collect(),
            )
            .unwrap();
            let definition = KernelDefinition::<GpuOperation>::trace(call, |(references, _)| {
                let context = references[0].context();
                let allocate = TmemOperation::Allocate { rows: 256, columns: 256 };
                let destination = if matches!(placement, Placement::GlobalDestination) {
                    references[3].clone()
                } else {
                    context.bind(Extension(Tmem(allocate)), vec![], &[])?.remove(0)
                };

                // The right scale may alias the left in the logical program. In a two-block product only the left
                // scales are partitioned, so physical placement requires separate allocations.
                let copy_scales = |to_global| -> Result<_, ProgramError> {
                    let allocate = TmemOperation::AllocateScales { rows: 256, blocks: 1, data_type };
                    let scales = if to_global {
                        references[2].clone()
                    } else {
                        context.bind(Extension(Tmem(allocate)), vec![], &[])?.remove(0)
                    };
                    let inputs = [references[2].read()?, scales.clone()];
                    let token = context.bind(Extension(Tmem(TmemOperation::CopyScales)), vec![], &inputs)?;
                    context.bind(Extension(Tmem(TmemOperation::Commit)), vec![], &token)?;
                    context.bind(Extension(Tmem(TmemOperation::Wait)), vec![], &token)?;
                    Ok(scales)
                };
                let left = copy_scales(false)?;
                let right = match placement {
                    Placement::GlobalDestination | Placement::Unreleased => copy_scales(false)?,
                    Placement::GlobalScales => references[2].clone(),
                    Placement::CopyToGlobal => copy_scales(true)?,
                    Placement::AliasedScales => left.clone(),
                };

                let inputs = [references[0].read()?, references[1].read()?, left, right, destination];
                let operation = TmemOperation::MmaBlockScaled { accumulate: false };
                let token = context.bind(Extension(Tmem(operation)), vec![], &inputs)?;
                context.bind(Extension(Tmem(TmemOperation::Commit)), vec![], &token)?;
                context.bind(Extension(Tmem(TmemOperation::Wait)), vec![], &token)?;
                Ok(())
            })
            .unwrap();
            let kernel = definition.verify().unwrap();
            let target =
                Target::new(10, 0).unwrap().with_threads_per_block(128).unwrap().with_blocks_per_cluster(2).unwrap();
            Plan::new(&kernel, &target, &Options::default(), &KernelSchedule::default()).map_err(Error::into_cause)
        };

        assert!(matches!(
            plan(Placement::GlobalDestination),
            Err(Error::Unsupported { operation: "mosaic_gpu.tmem.mma_block_scaled", reason })
                if reason == "matrix destination must be a live direct tensor memory allocation",
        ));
        assert!(matches!(
            plan(Placement::GlobalScales),
            Err(Error::Unsupported { operation: "mosaic_gpu.tmem.mma_block_scaled", reason })
                if reason == "matrix scales must be live direct tensor memory allocations",
        ));
        assert!(matches!(
            plan(Placement::CopyToGlobal),
            Err(Error::Unsupported { operation: "mosaic_gpu.tmem.copy_scales", reason })
                if reason == "scale destination must be a live direct tensor memory allocation",
        ));
        assert!(matches!(
            plan(Placement::AliasedScales),
            Err(Error::Unsupported { operation: "mosaic_gpu.tmem.mma_block_scaled", reason })
                if reason == "left and right scales in a two-block product require separate tensor memory allocations",
        ));

        // Three allocations remain live. Always report the accumulator, which precedes both scale allocations.
        assert!(matches!(
            plan(Placement::Unreleased),
            Err(Error::Unsupported { operation: "mosaic_gpu.tmem.allocate", reason })
                if reason == "every tensor memory allocation must be explicitly released before kernel exit",
        ));
    }

    #[test]
    fn test_plan_new_tmem_scale_copy() {
        let definition = scale_definition(DataType::F8E8M0FNU, true, None);
        let kernel = definition.verify().unwrap();
        let target = Target::new(10, 0).unwrap().with_threads_per_block(128).unwrap();
        let plan = Plan::new(&kernel, &target, &Options::default(), &KernelSchedule::default()).unwrap();
        assert!(plan.uses_tmem);
        assert_eq!(plan.shared_memory_bytes, 912);
        assert_eq!(
            plan.instruction_scratch.iter().map(|(_, types)| types.clone()).collect::<Vec<_>>(),
            vec![vec![ArrayType::new_static(DataType::U8, [512])]],
        );
    }

    #[test]
    fn test_plan_new_tmem_signed_scale_storage() {
        let definition = scale_definition(DataType::F8E4M3FN, true, None);
        let kernel = definition.verify().unwrap();
        let target = Target::new(10, 0).unwrap().with_threads_per_block(128).unwrap();
        let plan = Plan::new(&kernel, &target, &Options::default(), &KernelSchedule::default()).unwrap();

        let signs = ArrayType::new_static(DataType::U8, [128, 1]);
        let transport = ArrayType::new_static(DataType::U8, [512]);
        assert_eq!(plan.shared_memory_bytes, 1408);
        assert_eq!(plan.shared_layout().map(|(_, alignment)| alignment).collect::<Vec<_>>(), [16, 16, 16, 256, 256],);
        assert_eq!(
            plan.instruction_scratch.iter().map(|(_, types)| types.clone()).collect::<Vec<_>>(),
            vec![vec![signs], vec![transport]],
        );

        assert!(matches!(
            Plan::new(
                &kernel,
                &target,
                &Options::default(),
                &KernelSchedule::default().with_maximum_scratch_bytes(1407),
            ),
            Err(Error::SharedMemory { required: 1408, maximum: 1407 }),
        ));
    }

    #[test]
    fn test_plan_new_tmem_pending_scalar_read() {
        let target = Target::new(10, 0).unwrap().with_threads_per_block(128).unwrap();
        let options = Options::default();
        let schedule = KernelSchedule::default();

        // An `I64` literal stays in a register. The same `I32` literal uses shared storage, so its conversion would
        // need a block barrier between the commit and wait.
        let uniform = scale_definition(DataType::F8E8M0FNU, true, Some(Array::scalar(1i64).unwrap()));
        Plan::new(&uniform.verify().unwrap(), &target, &options, &schedule).unwrap();

        let shared = scale_definition(DataType::F8E8M0FNU, true, Some(Array::scalar(1i32).unwrap()));
        let result = Plan::new(&shared.verify().unwrap(), &target, &options, &schedule);
        let Err(Error::Instruction { location, source }) = result else {
            panic!("expected a rejection at the shared scalar conversion");
        };
        assert_eq!(location.instruction(), InstructionId::new(shared.body().entry_region_ref().id(), 4));
        assert!(matches!(
            *source,
            Error::Unsupported { operation: "dimension_from_scalar", reason }
                if reason == "wait for the pending tensor memory operation before synchronizing the block",
        ));
    }

    #[test]
    fn test_plan_new_tmem_requires_release() {
        let definition = scale_definition(DataType::F8E8M0FNU, false, None);
        let kernel = definition.verify().unwrap();
        let target = Target::new(10, 0).unwrap().with_threads_per_block(128).unwrap();
        let result = Plan::new(&kernel, &target, &Options::default(), &KernelSchedule::default());
        let Err(Error::Instruction { location, source }) = result else {
            panic!("expected an error at the unreleased scale allocation");
        };
        let entry = definition.body().entry_region_ref();
        assert_eq!(location.instruction(), InstructionId::new(entry.id(), 1));
        assert_eq!(location.provenance(), entry.instructions()[1].provenance());
        assert_eq!(location.provenance().as_scope().unwrap().0.name(), "scales");
        assert!(matches!(
            *source,
            Error::Unsupported { operation: "mosaic_gpu.tmem.allocate_scales", reason }
                if reason == "every tensor memory allocation must be explicitly released before kernel exit",
        ));
    }

    #[test]
    fn test_plan_new_sequential_and_empty_grids() {
        let grid = Grid::new(vec![
            GridAxis::new(Dimension::Static(2), GridExecution::Sequential),
            GridAxis::new(Dimension::Static(0), GridExecution::Parallel),
        ])
        .unwrap();
        let definition: KernelDefinition =
            KernelDefinition::trace(KernelCallOperation::new(grid, vec![]).unwrap(), |_| Ok(())).unwrap();
        let kernel = definition.verify().unwrap();
        let plan =
            Plan::new(&kernel, &Target::new(9, 0).unwrap(), &Options::default(), &KernelSchedule::default()).unwrap();
        assert_eq!(plan.grid_extents, [2, 0]);
        assert_eq!(plan.parallel_count(), 0);
        assert_eq!(plan.shared_memory_bytes, 0);
    }

    #[test]
    fn test_plan_new_cluster_grid_limit() {
        let count = (i32::MAX as usize).div_ceil(2);
        let grid = Grid::new(vec![GridAxis::parallel(count)]).unwrap();
        let call = KernelCallOperation::new(grid, vec![]).unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(call, |_| Ok(())).unwrap();
        let kernel = definition.verify().unwrap();
        let target = Target::new(9, 0).unwrap();
        let options = Options::default();
        let schedule = KernelSchedule::default();
        assert_eq!(Plan::new(&kernel, &target, &options, &schedule).unwrap().parallel_count(), count);

        let clustered = target.with_blocks_per_cluster(2).unwrap();
        assert!(matches!(
            Plan::new(&kernel, &clustered, &options, &schedule),
            Err(Error::Invalid { message }) if message == "flattened grid exceeds the native launch dimension range",
        ));
    }

    #[test]
    fn test_plan_new_counts_each_literal_element() {
        let parameter =
            KernelParameter::whole_array(ArrayType::new_static(DataType::I32, [4]), KernelParameterAccess::ReadWrite)
                .unwrap();
        let call = KernelCallOperation::new(Grid::empty(), vec![parameter]).unwrap();
        let target = Target::new(9, 0).unwrap();
        let schedule = KernelSchedule::default();
        let reason = "kernel instruction and literal count exceeds the source compilation limit";
        let constant = Array::vector(vec![1i32, 2, 3, 4]).unwrap();

        // A captured literal with four elements plus a single write uses five units.
        let captured: KernelDefinition = KernelDefinition::trace(call.clone(), |(references, _)| {
            let value = references[0].context().lift(ArrayIrValue::Array(constant.clone()))?;
            references[0].write(&value)
        })
        .unwrap();
        let kernel = captured.verify().unwrap();
        Plan::new(&kernel, &target, &Options::default().with_maximum_instructions(5), &schedule).unwrap();
        assert!(matches!(
            Plan::new(&kernel, &target, &Options::default().with_maximum_instructions(4), &schedule),
            Err(Error::Invalid { message }) if message == reason,
        ));

        // Three operations embed six literal elements. The final store costs one more unit.
        let explicit: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
            let context = references[0].context();
            let dimension = DimensionOperation::Constant(ConstantOperation::new(DimensionValue::constant(0)?));
            let start = context.bind(ArrayIrOperation::Dimension(dimension), vec![], &[])?.remove(0);
            let constant = ArrayOperation::Constant(ConstantOperation::new(constant));
            let input = context.bind(ArrayIrOperation::Array(constant), vec![], &[])?.remove(0);
            let fill = ArrayOperation::FillLike(FillLikeOperation::new(Array::scalar(7i32)?)?);
            let value = context.bind(ArrayIrOperation::Array(fill), vec![], &[input])?.remove(0);
            let store = TileStoreOperation::new(vec![4], BoundaryPolicy::InBounds).unwrap();
            context.bind(store, vec![], &[references[0].clone(), start, value])?;
            Ok(())
        })
        .unwrap();
        let kernel = explicit.verify().unwrap();
        Plan::new(&kernel, &target, &Options::default().with_maximum_instructions(10), &schedule).unwrap();
        let options = Options::default().with_maximum_instructions(9);
        let Err(Error::Instruction { location, source }) = Plan::new(&kernel, &target, &options, &schedule) else {
            panic!("expected the fill literal to exceed the source compilation limit");
        };
        assert_eq!(location.instruction(), InstructionId::new(explicit.body().entry_region_ref().id(), 2));
        assert!(matches!(*source, Error::Invalid { message } if message == reason));
    }

    #[test]
    fn test_plan_drains_copy_groups() {
        let grid = Grid::new(vec![GridAxis::sequential(2)]).unwrap();
        let call = KernelCallOperation::from_windows(
            grid,
            vec![(
                ArrayType::scalar(DataType::I32),
                KernelParameterAccess::ReadOnly,
                ParameterWindow::BlockIndices {
                    block_shape: vec![],
                    boundary: BoundaryPolicy::InBounds,
                    indices: vec![],
                },
            )],
            vec![],
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(call, |(references, coordinates)| {
            let context = references[0].context();
            let bounds = DimensionBounds::non_negative(Some(2)).unwrap();
            let scalar = references[0].read()?;
            context.bind(
                ArrayIrOperation::DimensionFromScalar(DimensionFromScalarOperation::new(DimensionType::new(
                    "shared", bounds,
                ))),
                vec![],
                &[scalar],
            )?;

            let uniform =
                context.bind(ArrayIrOperation::DimensionToScalar(DimensionToScalarOperation), vec![], &coordinates)?;
            context.bind(
                ArrayIrOperation::DimensionFromScalar(DimensionFromScalarOperation::new(DimensionType::new(
                    "uniform", bounds,
                ))),
                vec![],
                &uniform,
            )?;
            Ok(())
        })
        .unwrap();

        let target = Target::new(9, 0).unwrap().with_blocks_per_cluster(2).unwrap();
        let verified = definition.verify().unwrap();
        let plan = Plan::new(&verified, &target, &Options::default(), &KernelSchedule::default()).unwrap();
        let drains = definition
            .body()
            .entry_region_ref()
            .instructions_in_closure()
            .map(|(id, instruction)| plan.drains_copy_groups(&target, id, instruction))
            .collect::<Vec<_>>();

        // The reference read publishes its result and the checked conversion consumes that shared slot. The coordinate
        // and its scalar representation stay in registers.
        assert_eq!(drains, [true, true, false, false]);
        assert_eq!(plan.shared_memory_bytes, 16);
    }

    #[test]
    fn test_validate_array() {
        let matrix = ArrayType::new_static(DataType::F32, [2, 3]);
        assert_eq!(validate_array(&matrix).unwrap(), 6);

        let variable = DimensionVariable::new("n", DimensionBounds::non_negative(None).unwrap());
        let dynamic = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Dynamic(variable)]));
        assert!(matches!(
            validate_array(&dynamic),
            Err(Error::Unsupported { operation: "array", reason }) if reason == "requires static array shapes",
        ));

        let host = matrix.clone().with_memory(Memory::Host { pinned: false });
        assert!(matches!(
            validate_array(&host),
            Err(Error::Unsupported { operation: "array", reason }) if reason == "requires device-resident arrays",
        ));
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let replicated = matrix.clone().with_sharding(Sharding::replicated(mesh, 2)).unwrap();
        assert!(matches!(
            validate_array(&replicated),
            Err(Error::Unsupported { operation: "array", reason })
                if reason == "requires unsharded kernel-local array types",
        ));
        let column_major = matrix.with_layout(Layout::Tiled(TiledLayout::new(vec![0, 1], vec![])));
        assert!(matches!(
            validate_array(&column_major),
            Err(Error::Unsupported { operation: "array", reason })
                if reason == "requires untiled dense row-major arrays",
        ));
        assert!(matches!(
            validate_array(&ArrayType::scalar(DataType::I16)),
            Err(Error::Unsupported { operation: "array", reason }) if reason == "unsupported array element type `i16`",
        ));

        assert!(matches!(
            validate_array(&ArrayType::new_static(DataType::F32, [i32::MAX as usize + 1, 0])),
            Err(Error::Invalid { message }) if message == "array extent exceeds the native signed index range",
        ));
        assert!(matches!(
            validate_array(&ArrayType::new_static(DataType::F32, [i32::MAX as usize, 2])),
            Err(Error::Invalid { message }) if message == "array storage exceeds native index limits",
        ));
    }

    #[test]
    fn test_validate_nvfp4() {
        let target = Target::new(12, 1).unwrap();
        for (operation, expected) in [
            (
                GpuOperation::Nvfp4 { tensor_scale: false },
                "native NVFP4 requires positive `M`, `N`, and `K` divisible by 16, 8, and 64 respectively",
            ),
            (
                GpuOperation::Nvfp4Sparse { tensor_scale: false },
                "native sparse NVFP4 requires positive `M`, `N`, and `K` divisible by 16, 8, and 128 respectively",
            ),
        ] {
            let left = ArrayType::new_static(DataType::U8, [16, 32]);
            let output = ArrayType::new_static(DataType::F32, [16, 8]);
            validate_nvfp4(&target, operation, &left, &output).unwrap();

            // One packed row must contain a multiple of 32 bytes for both dense and sparse products.
            for [rows, columns, bytes] in [[0, 8, 32], [15, 8, 32], [16, 0, 32], [16, 7, 32], [16, 8, 16]] {
                let left = ArrayType::new_static(DataType::U8, [rows, bytes]);
                let output = ArrayType::new_static(DataType::F32, [rows, columns]);
                assert!(matches!(
                    validate_nvfp4(&target, operation, &left, &output),
                    Err(Error::Unsupported { operation: name, reason })
                        if name == operation.name() && reason == expected,
                ));
            }
        }
    }

    #[test]
    fn test_plan_accumulators() {
        /// How a loop body uses the incoming accumulator and returns its updated value.
        enum Update {
            /// The addition consumes the accumulator once and returns the sum in the same position.
            Exclusive,

            /// Both inputs to the addition are the incoming accumulator.
            RepeatedInput,

            /// Two output positions receive the same sum.
            RepeatedOutput,

            /// The body returns the original accumulator alongside the sum.
            Forwarded,

            /// The sum and the other input trade output positions.
            Swapped,
        }

        let planned = |update| {
            let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
            let index = builder.add_input(ArrayType::scalar(DataType::I64).into());
            let left = builder.add_input(ArrayType::new_static(DataType::F32, [4]).into());
            let right = builder.add_input(ArrayType::new_static(DataType::F32, [4]).into());
            let other = if matches!(update, Update::RepeatedInput) { left } else { right };
            let add = ArrayIrOperation::Array(ArrayOperation::Add(AddOperation::new()));
            let sum = builder.add_instruction(add, vec![], vec![left, other], None).unwrap()[0];
            let outputs = match update {
                Update::Exclusive | Update::RepeatedInput => vec![index, sum, right],
                Update::RepeatedOutput => vec![index, sum, sum],
                Update::Forwarded => vec![index, sum, left],
                Update::Swapped => vec![index, right, sum],
            };
            let program = builder
                .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                    outputs,
                    vec![Placeholder; 3],
                    vec![Placeholder; 3],
                )
                .unwrap();
            let mut accumulators = HashMap::new();
            plan_accumulators(program.entry_region_ref(), 0, &mut accumulators);
            accumulators.into_values().collect::<Vec<_>>()
        };

        assert_eq!(planned(Update::Exclusive), [AtomId::new(1)]);
        assert!(planned(Update::RepeatedInput).is_empty());
        assert!(planned(Update::RepeatedOutput).is_empty());
        assert!(planned(Update::Forwarded).is_empty());
        assert!(planned(Update::Swapped).is_empty());
    }

    #[test]
    fn test_deferred_depths() {
        /// How the addition and the region outputs use the dot product.
        enum Consumer {
            /// The product is the left-hand side input to the next addition.
            Left,

            /// The product is the right-hand side input to the next addition.
            Right,

            /// The addition uses the product for both inputs.
            Repeated,

            /// The region returns the product alongside the sum.
            Escaping,

            /// The addition broadcasts the single column of the product across three columns.
            Broadcast,

            /// An exponential on the other input separates the dot product from the addition.
            Nonadjacent,
        }

        let depth = |consumer: Consumer| {
            let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
            let left = builder.add_input(ArrayType::new_static(DataType::F32, [2, 4]).into());
            let right = builder.add_input(ArrayType::new_static(DataType::F32, [4, 1]).into());
            let columns = if matches!(consumer, Consumer::Broadcast) { 3 } else { 1 };
            let mut total = builder.add_input(ArrayType::new_static(DataType::F32, [2, columns]).into());
            let dot = ArrayIrOperation::Array(ArrayOperation::Dot(DotOperation::matmul()));
            let product = builder.add_instruction(dot, vec![], vec![left, right], None).unwrap()[0];
            if matches!(consumer, Consumer::Nonadjacent) {
                let exp = ArrayIrOperation::Array(ArrayOperation::Exp(ExpOperation::new()));
                total = builder.add_instruction(exp, vec![], vec![total], None).unwrap()[0];
            }
            let inputs = match consumer {
                Consumer::Left => vec![product, total],
                Consumer::Repeated => vec![product, product],
                _ => vec![total, product],
            };
            let add = ArrayIrOperation::Array(ArrayOperation::Add(AddOperation::new()));
            let sum = builder.add_instruction(add, vec![], inputs, None).unwrap()[0];
            let mut outputs = vec![sum];
            if matches!(consumer, Consumer::Escaping) {
                outputs.push(product);
            }
            let structure = vec![Placeholder; outputs.len()];
            let program = builder
                .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(outputs, vec![Placeholder; 3], structure)
                .unwrap();
            let region = program.entry_region_ref();
            let options = Options::default().with_mma(Mma::Wgmma);
            assert_eq!(deferred_depths(region, &options), vec![0; region.atoms().len()]);
            deferred_depths(region, &Options::default())
        };
        assert_eq!(depth(Consumer::Left), [0, 0, 0, 1, 0]);
        assert_eq!(depth(Consumer::Right), [0, 0, 0, 1, 0]);
        assert_eq!(depth(Consumer::Repeated), [0; 5]);
        assert_eq!(depth(Consumer::Escaping), [0; 5]);
        assert_eq!(depth(Consumer::Broadcast), [0; 5]);
        assert_eq!(depth(Consumer::Nonadjacent), [0; 6]);
    }
}
