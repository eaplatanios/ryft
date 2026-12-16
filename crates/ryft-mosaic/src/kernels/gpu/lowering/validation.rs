//! Checked native ABI and conservative CTA-local storage accounting before MLIR construction.

use std::collections::{HashMap, HashSet};
use std::ops::Range;

use ryft_core::{
    Array, ArrayAddressing, ArrayIrOperation, ArrayIrType, ArrayIrValue, ArrayOperation, ArrayType, AtomId, DataType,
    DimensionOperation, Instruction, InstructionId, Memory, Operation, RegionId, RegionRef, Typed, ValueId,
};
use ryft_kernels::{
    GridExecution, KernelExtension, KernelOperation, KernelParameterAccess, KernelSchedule, KernelSwapLowering,
    VerifiedKernel,
};

use crate::kernels::gpu::lowering::memory::plan as plan_tma_copies;
use crate::kernels::gpu::lowering::{MatrixPlan, Plan};
use crate::kernels::gpu::operations::GpuOperation;
use crate::kernels::gpu::tmem::TmemOperation;
use crate::kernels::gpu::{Error, Mma, Options, Target};

// TODO(eaplatanios): Review this module.

impl Plan {
    /// Checks source work, native integer limits, ABI layout, and the complete private storage footprint.
    pub(super) fn new<Extension: KernelExtension + Into<GpuOperation>>(
        kernel: &VerifiedKernel<'_, Extension>,
        target: &Target,
        options: &Options,
        schedule: &KernelSchedule,
    ) -> Result<Self, Error> {
        let wgmma_target = target.compute_capability() == (9, 0) && target.threads_per_block() == 128;
        let stages = schedule.pipeline_stages().map_or(1, |stages| stages.get());
        if options.mma().is_some() {
            if !wgmma_target {
                return Err(Error::Invalid {
                    message: "wgmma requires compute capability 9.0 and exactly 128 threads per block".to_owned(),
                });
            }
            if stages > 8 {
                return Err(Error::Invalid { message: "wgmma stages must be in [1, 8]".to_owned() });
            }
        }

        let logical = kernel.definition().operation();
        if !logical.prefetch_types().is_empty() {
            return Err(Error::Unsupported {
                operation: "kernel_call",
                reason: "scalar prefetch must be specialized".to_owned(),
            });
        }
        let parallel_count = logical.grid().parallel_count().ok_or_else(|| Error::Unsupported {
            operation: "kernel_call",
            reason: "grid extents must be static".to_owned(),
        })?;
        if parallel_count > i32::MAX as usize / target.blocks_per_cluster() as usize {
            return Err(Error::Invalid {
                message: "flattened grid exceeds the native launch dimension range".to_owned(),
            });
        }
        let grid_extents = logical.grid().static_extents().unwrap();
        let mut argument_types = logical.parameter_input_types().cloned().collect::<Vec<_>>();
        let input_count = argument_types.len();
        argument_types.extend(logical.parameter_output_types().cloned());
        if argument_types.len() > i32::MAX as usize {
            return Err(Error::Invalid {
                message: "native buffer argument count exceeds the signed index range".to_owned(),
            });
        }
        for r#type in &argument_types {
            validate_array(r#type)?;
        }
        let parameter_slots = logical
            .parameter_slots()
            .map(|(input, output)| match output {
                Some(index) => input_count + index,
                None => input.unwrap(),
            })
            .collect();

        let body = kernel.definition().body();
        let mut work = 0usize;
        let mut storage = Vec::new();
        let mut instruction_scratch = Vec::new();
        let mut matrix = MatrixPlan::default();
        let mut uses_tmem = false;
        let mut ranges = HashMap::new();
        let mut accumulators = HashMap::new();
        let mut loop_bodies = vec![false; body.regions().len()];
        let mut uses = vec![0; body.regions().len()];
        let mut counted = vec![None; body.regions().len()];
        for (id, instruction) in body.entry_region_ref().instructions_in_closure() {
            if let Some(operation) = tmem_operation(instruction) {
                if id.region() != body.entry_region_ref().id() {
                    return Err(Error::Unsupported {
                        operation: operation.name(),
                        reason: "tensor-memory operations must remain in the kernel entry region".to_owned(),
                    }
                    .at_instruction(id, instruction.provenance()));
                }
                uses_tmem = true;
                if target.blocks_per_cluster() == 2
                    && matches!(operation, TmemOperation::MmaBlockScaled { .. } | TmemOperation::MmaNvfp4 { .. })
                {
                    matrix.partitioned.insert(ValueId::new(id.region(), instruction.inputs()[2]));
                }
            }
            for nested in instruction.regions() {
                uses[nested.index()] += 1;
            }
            if matches!(instruction.operation(), KernelOperation::Portable(ArrayIrOperation::While(_))) {
                loop_bodies[instruction.regions()[1].index()] = true;
                if let Some((position, range)) = kernel.counted_loop(id) {
                    ranges.insert(id, (position, range));
                    for nested in instruction.regions() {
                        counted[nested.index()] = Some(position);
                    }
                }
            }
        }

        if uses_tmem {
            plan_matrix_parameters(kernel, target, &mut matrix);
        }

        for (region_index, region) in body.regions().iter().enumerate() {
            work = checked_work(work, region.instructions().len(), options.maximum_instructions())?;
            let region = body.region_ref(RegionId::new(region_index))?;
            let views = scalar_views(region, options);

            // A shared body can have different physical arguments at different call sites.
            let exclusive = counted[region_index].filter(|_| uses[region_index] == 1);
            let induction = exclusive.filter(|_| loop_bodies[region_index]);
            let predicate = exclusive.is_some() && !loop_bodies[region_index];
            if let Some(position) = induction {
                plan_accumulators(region, position, &mut accumulators);
            }
            let indices = uniform_indices(region, induction, &ranges);
            if uses_tmem && region.id() == body.entry_region_ref().id() {
                plan_tensor_memory(kernel, target, &matrix, &indices, &views, &mut storage, &mut instruction_scratch)?;
            }

            // Region inputs borrow the caller's storage. A loop body needs a snapshot only when it forwards an
            // old input into another position. Multiple consumers of that input share the same snapshot.
            let mut skip_storage = vec![false; region.atoms().len()];
            for input in region.input_ids() {
                skip_storage[input.index()] = true;
            }
            if loop_bodies[region_index] {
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
                    KernelOperation::Portable(ArrayIrOperation::ReferenceSwap(_)) | KernelOperation::MaskedSwap(_)
                ) && kernel.definition().references().swap_lowering(InstructionId::new(region.id(), index))
                    == Some(KernelSwapLowering::Store)
                {
                    skip_storage[instruction.outputs()[0].index()] = true;
                }
            }
            for (atom_index, atom) in region.atoms().iter().enumerate() {
                let atom_type = atom.r#type();
                if let Some(constant) = atom.as_constant() {
                    let count = match constant {
                        ArrayIrValue::Array(value) => {
                            ArrayAddressing::new(value.r#type().into_owned())?.element_count()
                        }
                        ArrayIrValue::Dimension(_) => 1,
                        ArrayIrValue::Reference(_) => 0,
                    };
                    work = checked_work(work, count, options.maximum_instructions())?;
                }
                if let ArrayIrType::Array(r#type) = atom_type.as_ref() {
                    validate_array(r#type)?;
                    let id = ValueId::new(region.id(), AtomId::new(atom_index));
                    if !predicate
                        && !skip_storage[atom_index]
                        && views[atom_index] == 0
                        && !indices[atom_index]
                        && !accumulators.contains_key(&id)
                    {
                        storage.push((id, r#type.clone()));
                    }
                }
            }
            let mut validate = |instruction_index: usize| {
                let instruction = &region.instructions()[instruction_index];
                if matches!(
                    instruction.operation(),
                    KernelOperation::Portable(
                        ArrayIrOperation::Dimension(DimensionOperation::Constant(_))
                            | ArrayIrOperation::Array(ArrayOperation::FillLike(_))
                    )
                ) {
                    work = checked_work(work, 1, options.maximum_instructions())?;
                }

                if let KernelOperation::Portable(ArrayIrOperation::Array(operation)) = instruction.operation() {
                    if let ArrayOperation::Constant(operation) = operation {
                        work = checked_work(
                            work,
                            ArrayAddressing::new(operation.value().r#type().into_owned())?.element_count(),
                            options.maximum_instructions(),
                        )?;
                    }
                    if instruction.outputs().len() != 1 {
                        return Err(Error::Unsupported {
                            operation: operation.name(),
                            reason: "array operation requires exactly one result".to_owned(),
                        });
                    }
                    let inputs = instruction
                        .inputs()
                        .iter()
                        .map(|input| {
                            let r#type = region.atoms()[input.index()].r#type();
                            let ArrayIrType::Array(r#type) = r#type.as_ref() else { unreachable!() };
                            r#type.clone()
                        })
                        .collect::<Vec<_>>();
                    let output = region.atoms()[instruction.outputs()[0].index()].r#type();
                    let ArrayIrType::Array(output) = output.as_ref() else { unreachable!() };
                    let transport = match (options.mma(), operation) {
                        (Some(Mma::Wgmma), ArrayOperation::Dot(operation)) => {
                            Some(super::mma::requirements(operation, &inputs, output)?)
                        }
                        (Some(Mma::Wgmma), ArrayOperation::ScaledDot(operation)) => {
                            Some(super::mma::scaled_requirements(operation, &inputs, output)?)
                        }
                        _ => None,
                    };
                    if let Some(types) = transport {
                        instruction_scratch
                            .push((InstructionId::new(RegionId::new(region_index), instruction_index), types.to_vec()));
                    } else {
                        super::arrays::validate(operation, &inputs, output)?;
                    }
                }
                if let KernelOperation::Extension(extension) = instruction.operation() {
                    match extension.clone().into() {
                        GpuOperation::Tmem(_) => {}
                        GpuOperation::Wgmma => {
                            if !wgmma_target {
                                return Err(Error::Unsupported {
                                    operation: GpuOperation::Wgmma.name(),
                                    reason: "wgmma requires compute capability 9.0 and exactly 128 threads per block"
                                        .to_owned(),
                                });
                            }
                            if stages > 8 {
                                return Err(Error::Invalid { message: "wgmma stages must be in [1, 8]".to_owned() });
                            }
                            let inputs = instruction
                                .inputs()
                                .iter()
                                .map(|input| {
                                    let r#type = region.atoms()[input.index()].r#type();
                                    let ArrayIrType::Array(r#type) = r#type.as_ref() else { unreachable!() };
                                    r#type.clone()
                                })
                                .collect::<Vec<_>>();
                            let output = region.atoms()[instruction.outputs()[0].index()].r#type();
                            let ArrayIrType::Array(output) = output.as_ref() else { unreachable!() };
                            let types = super::mma::requirements(
                                &ryft_core::DotOperation::matmul().with_accumulation_type(DataType::F32),
                                &inputs,
                                output,
                            )?;
                            instruction_scratch.push((
                                InstructionId::new(RegionId::new(region_index), instruction_index),
                                types.to_vec(),
                            ));
                        }
                        native @ (GpuOperation::Nvfp4 { .. } | GpuOperation::Nvfp4Sparse { .. }) => {
                            if !matches!(target.compute_capability(), (12, 0) | (12, 1))
                                || target.threads_per_block() != 32
                            {
                                return Err(Error::Unsupported {
                                    operation: native.name(),
                                    reason: "native block-scaled warp MMA requires compute capability 12.0 or 12.1 \
                                             and exactly 32 threads per block"
                                        .to_owned(),
                                });
                            }
                            let left = region.atoms()[instruction.inputs()[0].index()].r#type();
                            let output = region.atoms()[instruction.outputs()[0].index()].r#type();
                            let (ArrayIrType::Array(left), ArrayIrType::Array(output)) =
                                (left.as_ref(), output.as_ref())
                            else {
                                unreachable!()
                            };
                            let left = left.static_shape().unwrap();
                            let output = output.static_shape().unwrap();
                            if output.dimensions()[0] == 0
                                || output.dimensions()[0] % 16 != 0
                                || output.dimensions()[1] == 0
                                || output.dimensions()[1] % 8 != 0
                                || left.dimensions()[1] % 32 != 0
                            {
                                return Err(Error::Unsupported {
                                    operation: native.name(),
                                    reason: if matches!(native, GpuOperation::Nvfp4Sparse { .. }) {
                                        "native sparse NVFP4 requires positive M, N, and K divisible by 16, 8, and \
                                         128 respectively"
                                    } else {
                                        "native NVFP4 requires positive M, N, and K divisible by 16, 8, and 64 \
                                         respectively"
                                    }
                                    .to_owned(),
                                });
                            }
                        }
                    }
                }
                if let KernelOperation::Scratch(scratch) = instruction.operation() {
                    if scratch.alignment() > 16 {
                        return Err(Error::Unsupported {
                            operation: scratch.name(),
                            reason: "scratch alignment above 16 bytes is not supported".to_owned(),
                        });
                    }
                    validate_array(scratch.referent())?;
                    storage.push((
                        ValueId::new(RegionId::new(region_index), instruction.outputs()[0]),
                        scratch.referent().clone(),
                    ));
                }
                Ok(())
            };
            for (index, instruction) in region.instructions().iter().enumerate() {
                let id = InstructionId::new(RegionId::new(region_index), index);
                validate(index).map_err(|error| error.at_instruction(id, instruction.provenance()))?;
            }
        }

        let tma_copies =
            if options.tma() { plan_tma_copies(kernel, target, argument_types.len())? } else { Vec::new() };
        storage.extend(tma_copies.iter().map(|copy| (copy.token(), ArrayType::scalar(DataType::U64))));
        storage.sort_by_key(|(value, _)| *value);

        // Reused barriers and packed operands have a single physical owner.
        storage.retain(|(id, _)| !matrix.direct.contains_key(id) && !matrix.slots.contains_key(id));
        instruction_scratch.retain(|(id, _)| !matrix.transports.contains_key(id));

        let maximum = schedule.maximum_scratch_bytes().unwrap_or(usize::MAX).min(target.maximum_shared_memory_bytes());
        let mut shared_memory_bytes = 0usize;
        for (owner, r#type) in &storage {
            let alignment = if tma_copies.iter().any(|copy| copy.destination() == *owner) { 128 } else { 16 };
            let bytes = ArrayAddressing::new(r#type.clone())?.storage_byte_len();
            let aligned = bytes
                .checked_add(alignment - 1)
                .map(|bytes| bytes & !(alignment - 1))
                .ok_or(Error::SharedMemory { required: usize::MAX, maximum })?;
            shared_memory_bytes = shared_memory_bytes
                .checked_add(alignment - 16)
                .and_then(|bytes| bytes.checked_add(aligned))
                .ok_or(Error::SharedMemory { required: usize::MAX, maximum })?;
            if shared_memory_bytes > maximum {
                return Err(Error::SharedMemory { required: shared_memory_bytes, maximum });
            }
        }

        for (_, types) in &instruction_scratch {
            for r#type in types {
                let bytes = ArrayAddressing::new(r#type.clone())?.storage_byte_len();

                // Outlining may reorder shared globals. Reserve the worst gap from a 16-byte-aligned predecessor.
                let aligned = bytes
                    .checked_add(255)
                    .map(|bytes| bytes & !255)
                    .ok_or(Error::SharedMemory { required: usize::MAX, maximum })?;
                shared_memory_bytes = shared_memory_bytes
                    .checked_add(256 - 16)
                    .and_then(|bytes| bytes.checked_add(aligned))
                    .ok_or(Error::SharedMemory { required: usize::MAX, maximum })?;
                if shared_memory_bytes > maximum {
                    return Err(Error::SharedMemory { required: shared_memory_bytes, maximum });
                }
            }
        }
        if (!options.tma() || !matrix.prefetches.is_empty()) && super::copy_depth(schedule) > 8 {
            return Err(Error::CopyDepth);
        }
        let producers = match schedule.producer_warps().map(|count| count.get()) {
            None => target.threads_per_block(),
            Some(_) if matrix.prefetches.is_empty() => target.threads_per_block(),
            Some(warps @ 1..=3) => 32 * warps as u32,
            Some(requested) => return Err(Error::ProducerWarps { requested }),
        };

        Ok(Self {
            storage,
            ranges,
            accumulators,
            argument_types,
            parameter_slots,
            shared_memory_bytes,
            grid_extents,
            parallel_count,
            tma_copies,
            instruction_scratch,
            uses_tmem,
            matrix,
            producers,
        })
    }

    /// Returns the snapshots that use copy groups even when TMA handles explicit copies.
    pub(in crate::kernels::gpu) fn prefetches(&self) -> &HashSet<ValueId> {
        &self.matrix.prefetches
    }

    /// Native instructions and nested regions start with no pending groups. In a cluster, publishing
    /// any shared result also drains earlier groups before the blocks rendezvous.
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
            let result = ValueId::new(id.region(), atom);
            !self.accumulators.contains_key(&result)
                && self.storage.binary_search_by_key(&result, |(id, _)| *id).is_err()
        })
    }

    /// Returns the induction position and range if lowering may omit the loop predicate.
    pub(super) fn counted_loop(&self, instruction: InstructionId) -> Option<(usize, Range<usize>)> {
        self.ranges.get(&instruction).cloned()
    }

    /// Returns the incoming carry whose storage this sum can update directly.
    pub(super) fn accumulator(&self, sum: ValueId) -> Option<AtomId> {
        self.accumulators.get(&sum).copied()
    }

    /// Returns the checked number of parallel programs before cluster expansion.
    pub(super) fn parallel_count(&self) -> usize {
        self.parallel_count
    }
}

/// Returns whether ordinary lowering needs a block barrier. Scalar indices and deferred array expressions
/// do not publish a result. Copy groups and native extensions handle their own synchronization protocols.
fn requires_barrier<Extension: KernelExtension>(
    instruction: &Instruction<KernelOperation<Extension>>,
    deferred: impl FnOnce(AtomId) -> bool,
) -> bool {
    match instruction.operation() {
        KernelOperation::Scratch(_)
        | KernelOperation::Portable(
            ArrayIrOperation::Dimension(_)
            | ArrayIrOperation::DimensionSize(_)
            | ArrayIrOperation::DimensionFromScalar(_),
        ) => false,
        KernelOperation::Portable(ArrayIrOperation::Array(_) | ArrayIrOperation::ReferenceRead(_))
        | KernelOperation::TileLoad(_) => !instruction.outputs().first().is_some_and(|output| deferred(*output)),
        _ => true,
    }
}

/// Returns the native tensor-memory operation, if any, at an instruction.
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

/// An ordinary array operation reads immutable inputs and writes its own result. Between a commit and its wait
/// no consumer can observe that result before the wait's block barrier publishes it.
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

/// Plans native allocations and completion barriers in entry-region execution order. The portable verifier
/// checks token pairing. Native placement also requires direct operands and ordered physical allocations.
fn plan_tensor_memory<Extension: KernelExtension + Into<GpuOperation>>(
    kernel: &VerifiedKernel<'_, Extension>,
    target: &Target,
    matrix: &MatrixPlan,
    indices: &[bool],
    views: &[u8],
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
    let mut allocations = HashMap::<ValueId, usize>::new();
    let mut pending = None;
    let mut previous_columns = None;

    let mut validate = |index: usize| {
        let instruction = &region.instructions()[index];
        let id = InstructionId::new(region.id(), index);
        let operation = tmem_operation(instruction);

        // A second issue or publication of shared results would reach a barrier before the wait.
        if pending.is_some()
            && !matches!(operation, Some(TmemOperation::Commit | TmemOperation::Wait))
            && !overlaps_tensor_memory(region.instructions(), index)
            && requires_barrier(instruction, |atom| {
                let result = ValueId::new(region.id(), atom);
                indices[atom.index()]
                    || views[atom.index()] != 0
                    || matrix.prefetches.contains(&result)
                    || matrix.direct.contains_key(&result)
            })
        {
            return Err(Error::Unsupported {
                operation: instruction.operation().name(),
                reason: "wait for the pending tensor-memory operation before publishing shared results".to_owned(),
            });
        }

        let Some(operation) = operation else {
            if instruction.inputs().iter().any(|input| {
                let owner = ValueId::new(region.id(), *input);
                allocations.contains_key(&owner) || pending == Some(owner)
            }) {
                return Err(Error::Unsupported {
                    operation: instruction.operation().name(),
                    reason: "tensor-memory allocations and completion tokens require explicit TMEM operations"
                        .to_owned(),
                });
            }
            return Ok(());
        };
        super::tmem::admit(target)?;
        let owner = |index: usize| ValueId::new(region.id(), instruction.inputs()[index]);
        match operation {
            TmemOperation::Allocate { .. } | TmemOperation::AllocateScales { .. } => {
                let columns = match operation {
                    TmemOperation::Allocate { rows, columns } => {
                        if u32::from(rows) != 128 * target.blocks_per_cluster() {
                            return Err(Error::Unsupported {
                                operation: operation.name(),
                                reason: "tensor-memory accumulator rows must equal 128 times the blocks per cluster"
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
                        super::tmem::scale_columns(usize::from(rows), usize::from(blocks))?
                    }
                    _ => unreachable!(),
                };
                let result = ValueId::new(region.id(), instruction.outputs()[0]);

                // Widths cannot increase even across releases. A repeated sequence must also satisfy this
                // on the backedge, which makes every allocation in it the same width.
                if let Some(previous) = previous_columns
                    && (columns > previous || repeated && columns != previous)
                {
                    return Err(Error::Unsupported {
                        operation: operation.name(),
                        reason: "tensor-memory allocation widths must not increase, including across sequential grid \
                                 iterations"
                            .to_owned(),
                    });
                }
                previous_columns = Some(columns);
                if allocations.values().sum::<usize>() + columns > 512 {
                    return Err(Error::Unsupported {
                        operation: operation.name(),
                        reason: "live tensor-memory allocations exceed 512 columns per CTA".to_owned(),
                    });
                }
                allocations.insert(result, columns);
                storage.push((result, ArrayType::scalar(DataType::U32)));
            }
            TmemOperation::Mma { .. } | TmemOperation::MmaBlockScaled { .. } | TmemOperation::MmaNvfp4 { .. } => {
                let scaled = !matches!(operation, TmemOperation::Mma { .. });
                if !allocations.contains_key(&owner(if scaled { 4 } else { 2 })) {
                    return Err(Error::Unsupported {
                        operation: operation.name(),
                        reason: "matrix destination must be a live direct tensor-memory allocation".to_owned(),
                    });
                }
                if scaled && [2, 3].iter().any(|index| !allocations.contains_key(&owner(*index))) {
                    return Err(Error::Unsupported {
                        operation: operation.name(),
                        reason: "matrix scales must be live direct tensor-memory allocations".to_owned(),
                    });
                }
                let result = ValueId::new(region.id(), instruction.outputs()[0]);
                if scaled && matrix.partitioned.contains(&owner(3)) {
                    return Err(Error::Unsupported {
                        operation: operation.name(),
                        reason:
                            "left and right scales in a two-block product require separate tensor-memory allocations"
                                .to_owned(),
                    });
                }

                let inputs = instruction.inputs()[..2]
                    .iter()
                    .map(|input| {
                        let r#type = region.atoms()[input.index()].r#type();
                        let ArrayIrType::Array(r#type) = r#type.as_ref() else { unreachable!() };
                        r#type.clone()
                    })
                    .collect::<Vec<_>>();
                let types = super::tmem::requirements(&inputs)?;
                scratch.push((id, types.to_vec()));
                storage.push((result, ArrayType::scalar(DataType::U64)));
                pending = Some(result);
            }
            TmemOperation::CopyScales => {
                if !allocations.contains_key(&owner(1)) {
                    return Err(Error::Unsupported {
                        operation: operation.name(),
                        reason: "scale destination must be a live direct tensor-memory allocation".to_owned(),
                    });
                }
                let input_type = region.atoms()[instruction.inputs()[0].index()].r#type();
                let ArrayIrType::Array(input_type) = input_type.as_ref() else { unreachable!() };
                let transport = super::tmem::scale_requirements(input_type, matrix.partitioned.contains(&owner(1)))?;
                scratch.push((id, vec![transport]));
                let result = ValueId::new(region.id(), instruction.outputs()[0]);
                storage.push((result, ArrayType::scalar(DataType::U64)));
                pending = Some(result);
            }
            TmemOperation::Commit => {}
            TmemOperation::Wait => {
                pending = None;
            }
            TmemOperation::Load | TmemOperation::Release => {
                if !allocations.contains_key(&owner(0)) {
                    return Err(Error::Unsupported {
                        operation: operation.name(),
                        reason: "tensor-memory access requires a live direct allocation".to_owned(),
                    });
                }
                if operation == TmemOperation::Release {
                    allocations.remove(&owner(0));
                }
            }
        }

        Ok(())
    };
    for (index, instruction) in region.instructions().iter().enumerate() {
        let id = InstructionId::new(region.id(), index);
        validate(index).map_err(|error| error.at_instruction(id, instruction.provenance()))?;
    }
    if !allocations.is_empty() {
        return Err(Error::Unsupported {
            operation: "mosaic_gpu.tmem.release",
            reason: "every tensor-memory allocation must be explicitly released before kernel exit".to_owned(),
        });
    }
    Ok(())
}

/// Forwards a complete, immutable tile directly to operand packing and a final load directly to its sole store.
/// A deferred read cannot change the observed value. The only instruction that can move past the write is the
/// private release of the same accumulator. Keep separate snapshots for copies, views and all other consumers.
fn plan_matrix_parameters<Extension: KernelExtension + Into<GpuOperation>>(
    kernel: &VerifiedKernel<'_, Extension>,
    target: &Target,
    plan: &mut MatrixPlan,
) {
    let entry = kernel.definition().body().entry_region_ref();
    let call = kernel.definition().operation();
    let mut operands = HashSet::new();
    let mut uses = vec![0; entry.atoms().len()];
    for instruction in entry.instructions() {
        for input in instruction.inputs() {
            uses[input.index()] += 1;
        }
        if let Some(TmemOperation::Mma { .. } | TmemOperation::MmaBlockScaled { .. } | TmemOperation::MmaNvfp4 { .. }) =
            tmem_operation(instruction)
        {
            operands.extend(instruction.inputs()[..2].iter().copied());
        }
    }

    if target.blocks_per_cluster() == 1 {
        plan_matrix_prefetches(kernel, &uses, plan);
    }

    let complete = |input, access| {
        let Some(index) = entry.input_ids().iter().position(|id| *id == input) else { return false };
        let parameter = &call.parameters()[index];

        // All admitted vectors divide a tile row. A physical row containing a whole number
        // of tiles keeps every vector aligned, including at nonzero column offsets.
        let columns = parameter.mapping().block_shape()[1];
        parameter.access() == access
            && parameter.r#type().static_shape().unwrap().dimensions()[1].is_multiple_of(columns)
            && super::memory::validate_source_window(parameter, &[], call.grid()).is_ok()
    };

    for instruction in entry.instructions() {
        let KernelOperation::Portable(ArrayIrOperation::ReferenceRead(read)) = instruction.operation() else {
            continue;
        };
        let output = instruction.outputs()[0];
        let id = ValueId::new(entry.id(), output);
        if uses[output.index()] == 1
            && operands.contains(&output)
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

/// Finds pairs of direct reads that can share the publication barrier of the preceding product. Both reads must
/// target complete, aligned windows of immutable parameters. No other instruction can observe an unfinished snapshot
/// because the wait immediately follows both reads and precedes the first use of either result.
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

        let eligible = [left, right].into_iter().zip(accumulate.inputs()).all(|(read, operand)| {
            let KernelOperation::Portable(ArrayIrOperation::ReferenceRead(operation)) = read.operation() else {
                return false;
            };
            let Some(index) = entry.input_ids().iter().position(|id| id == &read.inputs()[0]) else {
                return false;
            };
            let source = &call.parameters()[index];
            read.outputs() == [*operand]
                && operation.transforms().is_empty()
                && source.access() == KernelParameterAccess::ReadOnly
                && matches!(source.r#type().data_type(), DataType::F16 | DataType::BF16)
                && super::memory::validate_group(source, &[], call.grid()).is_ok()
        });
        if !eligible {
            continue;
        }

        let value = |id| ValueId::new(entry.id(), id);
        let inputs = [value(accumulate.inputs()[0]), value(accumulate.inputs()[1])];
        plan.prefetches.extend(inputs);
        if !issue.inputs()[..2]
            .iter()
            .zip(&inputs)
            .all(|(old, new)| entry.atoms()[old.index()].r#type() == entry.atoms()[new.atom().index()].r#type())
        {
            continue;
        }

        // The wait completes the previous asynchronous reads and invalidates the barrier before the
        // next pack. Each subsequent issue can reinitialize the same barrier at phase zero.
        let current = InstructionId::new(entry.id(), index);
        let next = InstructionId::new(entry.id(), index + window.len() - 1);
        let transport = plan.transports.get(&current).copied().unwrap_or(current);
        plan.transports.insert(next, transport);
        let token = value(issue.outputs()[0]);
        let barrier = plan.slots.get(&token).copied().unwrap_or(token);
        plan.slots.insert(value(accumulate.outputs()[0]), barrier);

        // During a prefetch the current product still owns its operands. Only reuse snapshots from
        // two products back in the same chain if their sole consumer has completed its wait.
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
        preceding = Some((next, [value(issue.inputs()[0]), value(issue.inputs()[1])]));
    }
}

/// An `I64` expression formed solely from literals and induction variables has the same value on every lane. Keep its
/// arithmetic in SSA so that indexing needs no shared stores or barriers.
fn uniform_indices<Extension: KernelExtension>(
    region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
    induction: Option<usize>,
    ranges: &HashMap<InstructionId, (usize, Range<usize>)>,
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
            KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Constant(constant))) => {
                index_literal(constant.value())
            }
            KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Add(_) | ArrayOperation::Mul(_))) => {
                instruction.inputs().iter().all(|input| indices[input.index()])
            }
            KernelOperation::Portable(ArrayIrOperation::While(_)) => {
                if let Some(&(position, _)) = ranges.get(&InstructionId::new(region.id(), index)) {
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

/// Only the exact scalar induction type can participate in the uniform index calculation.
pub(super) fn index_literal(value: &Array) -> bool {
    value.r#type().data_type() == DataType::I64 && value.r#type().rank() == 0
}

/// A lane can write back to the element it just read if that read is the only use of the incoming
/// carry and the sum returns to the same position. Forwarding the old value also counts as a use.
fn plan_accumulators<Extension: KernelExtension>(
    region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
    induction: usize,
    accumulators: &mut HashMap<ValueId, AtomId>,
) {
    let mut uses = vec![0; region.atoms().len()];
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
            && let Some(operands) = sums[output.index()]
            && uses[input.index()] == 1
            && uses[output.index()] == 1
            && operands.contains(&input)
            && operands
                .iter()
                .all(|id| region.atoms()[id.index()].r#type() == region.atoms()[output.index()].r#type())
        {
            accumulators.insert(ValueId::new(region.id(), output), input);
        }
    }
}

/// Computes the number of deferred operations along each value's longest input path. Zero requires storage.
/// Only a region with read-only accesses can defer tile snapshots. An ordinary dot can also feed an adjacent
/// addition in a region with writes, since the reduction uses immutable arrays and crosses no other operation.
/// Single use prevents the expression from escaping the region or growing through repeated uses. Bound the
/// recursion depth even for long sequences of shape changes.
fn scalar_views<Extension: KernelExtension>(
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
                ))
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
                KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Dot(_)))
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
                // Each lane must evaluate exactly one contraction per result element. Broadcasting the
                // dot to a larger shape could repeat the reduction many times.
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

/// Accounts literal elements as source-construction work, including explicit constant operation payloads.
fn checked_work(work: usize, additional: usize, maximum: usize) -> Result<usize, Error> {
    work.checked_add(additional).filter(|count| *count <= maximum).ok_or_else(|| Error::Invalid {
        message: "kernel instruction and literal count exceeds the source compilation limit".to_owned(),
    })
}

/// Returns the flat element count after checking the native layout and index limits without constructing MLIR.
///
/// Returns [`Error::Unsupported`] for well-formed arrays with a dynamic shape, host memory, a sharding, an
/// unsupported element type, or a layout other than untiled dense row-major. The caller can then try another
/// compiler. An array beyond the native index limits is [`Error::Invalid`].
pub(super) fn validate_array(r#type: &ArrayType) -> Result<usize, Error> {
    let unsupported = |reason: &str| Error::Unsupported { operation: "array", reason: reason.to_owned() };
    let Some(shape) = r#type.static_shape() else {
        return Err(unsupported("requires static array shapes"));
    };
    if r#type.memory() != Memory::Device {
        return Err(unsupported("requires device-resident arrays"));
    }
    if r#type.sharding().is_some() {
        return Err(unsupported("requires unsharded kernel-local array types"));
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
            | DataType::F64
    ) {
        return Err(unsupported(
            "supports only boolean, u8, f8e4m3fn, f8e8m0fnu, i32, u32, i64, u64, f16, bf16, f32, and f64 array \
             elements",
        ));
    }
    if shape.dimensions().iter().any(|extent| *extent > i32::MAX as usize) {
        return Err(Error::Invalid { message: "array extent exceeds the native signed index range".to_owned() });
    }
    if !r#type.has_contiguous_row_major_layout() {
        return Err(unsupported("requires untiled dense row-major arrays"));
    }
    let addressing = ArrayAddressing::new(r#type.clone())?;
    if addressing.element_count() > i32::MAX as usize || addressing.storage_byte_len() > i64::MAX as usize {
        return Err(Error::Invalid { message: "array storage exceeds native index limits".to_owned() });
    }
    Ok(addressing.element_count())
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;
    use ryft_core::{
        AddOperation, Array, ArrayIrOperation, ArrayIrValue, ConstantOperation, Context, Dimension, DimensionValue,
        DotOperation, ExpOperation, FillLikeOperation, Layout, Placeholder, ProgramBuilder, ReferenceRead,
        ReferenceWrite, TiledLayout,
    };
    use ryft_kernels::{
        AsyncCopyOperation, BlockMapping, BoundaryPolicy, Grid, GridAxis, GridExecution, KernelCallOperation,
        KernelCompiler, KernelDefinition, KernelParameter, KernelParameterAccess, KernelSetting, ParameterWindow,
        ScratchOperation, TileStoreOperation, WaitOperation,
    };

    use super::*;
    use crate::kernels::gpu::Compiler;

    /// Scalar read/write source with one private array result and an aliased functional boundary.
    fn definition() -> KernelDefinition {
        let mapping = BlockMapping::new(
            ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new()
                .build(vec![], vec![], vec![])
                .unwrap(),
            vec![],
            BoundaryPolicy::InBounds,
        )
        .unwrap();
        let operation = KernelCallOperation::new(
            Grid::empty(),
            vec![
                KernelParameter::new(ArrayType::scalar(DataType::I32), KernelParameterAccess::ReadWrite, mapping)
                    .unwrap(),
            ],
        )
        .unwrap();
        KernelDefinition::trace(operation, |(references, _)| {
            references[0].write(&references[0].read()?)?;
            Ok(())
        })
        .unwrap()
    }

    /// Builds independent whole-root copies so descriptor limits can be tested without earlier alias failures.
    fn tma_definition(copies: usize) -> KernelDefinition {
        let r#type = ArrayType::new_static(DataType::F32, [64]);
        let operation = KernelCallOperation::new(
            Grid::empty(),
            vec![KernelParameter::whole_array(r#type.clone(), KernelParameterAccess::ReadOnly).unwrap()],
        )
        .unwrap();
        let scratch = ScratchOperation::new(r#type, 16).unwrap();
        KernelDefinition::trace(operation, |(references, _)| {
            let context = references[0].context();
            for _ in 0..copies {
                let destination = context.bind(scratch.clone(), vec![], &[])?.remove(0);
                let token =
                    context.bind(AsyncCopyOperation::new(), vec![], &[references[0].clone(), destination])?.remove(0);
                context.bind(WaitOperation, vec![], &[token])?;
            }
            Ok(())
        })
        .unwrap()
    }

    /// Builds explicit allocations so compiler ownership and live column limits are tested independently of MMA.
    fn tmem_definition(grid: Grid, columns: &[u16]) -> KernelDefinition<GpuOperation> {
        let operation = KernelCallOperation::from_windows(
            grid,
            vec![(
                ArrayType::scalar(DataType::F32),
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
        KernelDefinition::trace(operation, |(references, _)| {
            let context = references[0].context();
            let mut allocations = Vec::new();
            for &columns in columns {
                allocations.push(
                    context
                        .bind(
                            KernelOperation::Extension(GpuOperation::Tmem(TmemOperation::Allocate {
                                rows: 128,
                                columns,
                            })),
                            vec![],
                            &[],
                        )?
                        .remove(0),
                );
            }
            for allocation in allocations {
                context.bind(
                    KernelOperation::Extension(GpuOperation::Tmem(TmemOperation::Release)),
                    vec![],
                    &[allocation],
                )?;
            }
            Ok(())
        })
        .unwrap()
    }

    /// Builds one asynchronous scale transfer to exercise physical packing and the native completion contract. The
    /// scales are released at the end only with `release`.
    fn scale_definition(data_type: DataType, release: bool) -> KernelDefinition<GpuOperation> {
        let operation = KernelCallOperation::new(
            Grid::empty(),
            vec![
                KernelParameter::whole_array(
                    ArrayType::new_static(data_type, [128, 1]),
                    KernelParameterAccess::ReadOnly,
                )
                .unwrap(),
            ],
        )
        .unwrap();
        KernelDefinition::trace(operation, |(references, _)| {
            let context = references[0].context();
            let source = references[0].read()?;
            let destination = context
                .bind(
                    KernelOperation::Extension(GpuOperation::Tmem(TmemOperation::AllocateScales {
                        rows: 128,
                        blocks: 1,
                        data_type,
                    })),
                    vec![],
                    &[],
                )?
                .remove(0);
            let token = context
                .bind(
                    KernelOperation::Extension(GpuOperation::Tmem(TmemOperation::CopyScales)),
                    vec![],
                    &[source, destination.clone()],
                )?
                .remove(0);
            context.bind(
                KernelOperation::Extension(GpuOperation::Tmem(TmemOperation::Commit)),
                vec![],
                std::slice::from_ref(&token),
            )?;
            context.bind(KernelOperation::Extension(GpuOperation::Tmem(TmemOperation::Wait)), vec![], &[token])?;
            if release {
                context.bind(
                    KernelOperation::Extension(GpuOperation::Tmem(TmemOperation::Release)),
                    vec![],
                    &[destination],
                )?;
            }
            Ok(())
        })
        .unwrap()
    }

    #[test]
    fn test_plan_new() {
        let definition = definition();
        let kernel = definition.verify().unwrap();
        let plan =
            Plan::new(&kernel, &Target::new(9, 0).unwrap(), &Options::default(), &KernelSchedule::default()).unwrap();
        assert_eq!(plan.argument_types, vec![ArrayType::scalar(DataType::I32), ArrayType::scalar(DataType::I32)]);
        assert_eq!(plan.parameter_slots, vec![1]);
        assert_eq!(plan.grid_extents, Vec::<usize>::new());
        assert_eq!(plan.storage.len(), 1);
        assert_eq!(plan.shared_memory_bytes, 16);
        assert!(matches!(
            Plan::new(
                &kernel,
                &Target::new(9, 0).unwrap(),
                &Options::default(),
                &KernelSchedule::default().with_maximum_scratch_bytes(15)
            ),
            Err(Error::SharedMemory { required: 16, maximum: 15 })
        ));
        let options = Options::default().with_maximum_instructions(1);
        assert!(matches!(
            Plan::new(&kernel, &Target::new(9, 0).unwrap(), &options, &KernelSchedule::default()),
            Err(Error::Invalid { message })
                if message == "kernel instruction and literal count exceeds the source compilation limit",
        ));
    }

    #[test]
    fn test_plan_new_tma_resources() {
        let definition = tma_definition(1);
        let kernel = definition.verify().unwrap();
        let options = Options::default().with_tma(true);
        let plan = Plan::new(&kernel, &Target::new(12, 1).unwrap(), &options, &KernelSchedule::default()).unwrap();
        assert_eq!(plan.tma_copies.len(), 1);
        assert_eq!(plan.shared_memory_bytes, 384);
        assert_eq!(plan.storage.len(), 2);
        assert_eq!(
            plan.storage.iter().find(|(owner, _)| *owner == plan.tma_copies[0].token()).unwrap().1,
            ArrayType::scalar(DataType::U64),
        );
        assert!(matches!(
            Plan::new(
                &kernel,
                &Target::new(12, 1).unwrap(),
                &options,
                &KernelSchedule::default().with_maximum_scratch_bytes(383)
            ),
            Err(Error::SharedMemory { required: 384, maximum: 383 }),
        ));
    }

    #[test]
    fn test_plan_new_tma_parameter_limit() {
        let definition = tma_definition(32);
        let kernel = definition.verify().unwrap();
        let target = Target::new(12, 1).unwrap();
        let options = Options::default().with_tma(true);
        let schedule = KernelSchedule::default();

        // One flat memref leaves room for 31 descriptors. The last copy exceeds the parameter budget.
        let Err(Error::Instruction { location, source }) = Plan::new(&kernel, &target, &options, &schedule) else {
            panic!("expected a rejection at the last copy");
        };
        let entry = definition.body().entry_region_ref();
        let last_copy = entry
            .instructions()
            .iter()
            .rposition(|instruction| matches!(instruction.operation(), KernelOperation::AsyncCopy(_)))
            .unwrap();
        assert_eq!(location.instruction(), InstructionId::new(entry.id(), last_copy));
        let reason = "tma kernel arguments exceed the conservative 4096-byte parameter limit";
        assert!(matches!(*source, Error::Invalid { message } if message == reason));

        let report = Compiler.report(&kernel, &target, &options, &schedule);
        assert!(matches!(report.settings()["tma"], KernelSetting::Rejected { .. }));
        assert_eq!(report.tuning_key(vec![1]), None);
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
            vec![ArrayType::scalar(DataType::U32), ArrayType::scalar(DataType::U32)]
        );
        assert!(matches!(
            Plan::new(&kernel, &target, &Options::default(), &KernelSchedule::default().with_maximum_scratch_bytes(31)),
            Err(Error::SharedMemory { required: 32, maximum: 31 }),
        ));
        let definition = tmem_definition(Grid::empty(), &[512, 32]);
        let kernel = definition.verify().unwrap();
        let result = Plan::new(&kernel, &target, &Options::default(), &KernelSchedule::default());
        let Err(Error::Instruction { location, source }) = result else {
            panic!("expected a diagnostic on the second tensor-memory allocation");
        };
        assert_eq!(location.instruction(), InstructionId::new(definition.body().entry_region_ref().id(), 1));
        assert!(matches!(
            *source,
            Error::Unsupported { operation: "mosaic_gpu.tmem.allocate", reason }
                if reason == "live tensor-memory allocations exceed 512 columns per CTA",
        ));
    }

    #[test]
    fn test_plan_new_tmem_allocation_order() {
        let target = Target::new(10, 0).unwrap().with_threads_per_block(128).unwrap();
        let repeated = Grid::new(vec![GridAxis::sequential(2usize)]).unwrap();
        for (grid, columns, supported) in [
            (Grid::empty(), [32, 64], false),
            (Grid::empty(), [64, 32], true),
            (repeated.clone(), [64, 32], false),
            (repeated, [32, 32], true),
        ] {
            let definition = tmem_definition(grid, &columns);
            let kernel = definition.verify().unwrap();
            let result = Plan::new(&kernel, &target, &Options::default(), &KernelSchedule::default());
            if supported {
                result.unwrap();
            } else {
                assert!(matches!(
                    result.map_err(Error::into_cause),
                    Err(Error::Unsupported { operation: "mosaic_gpu.tmem.allocate", reason })
                        if reason == "tensor-memory allocation widths must not increase, including across sequential \
                                      grid iterations",
                ));
            }
        }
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
                if reason == "tensor-memory accumulator rows must equal 128 times the blocks per cluster",
        ));
    }

    #[test]
    fn test_plan_new_tmem_scale_copy() {
        let definition = scale_definition(DataType::F8E8M0FNU, true);
        let kernel = definition.verify().unwrap();
        let target = Target::new(10, 0).unwrap().with_threads_per_block(128).unwrap();
        let plan = Plan::new(&kernel, &target, &Options::default(), &KernelSchedule::default()).unwrap();
        assert!(plan.uses_tmem);
        assert_eq!(plan.shared_memory_bytes, 912);
        assert_eq!(
            plan.instruction_scratch.iter().map(|(_, types)| types.clone()).collect::<Vec<_>>(),
            vec![vec![ArrayType::new_static(DataType::U8, [512])]]
        );
    }

    #[test]
    fn test_plan_new_tmem_signed_scale_storage() {
        let definition = scale_definition(DataType::F8E4M3FN, true);
        let kernel = definition.verify().unwrap();
        let target = Target::new(10, 0).unwrap().with_threads_per_block(128).unwrap();
        let plan = Plan::new(&kernel, &target, &Options::default(), &KernelSchedule::default()).unwrap();

        let signs = ArrayType::new_static(DataType::U8, [128, 1]);
        let transport = ArrayType::new_static(DataType::U8, [512]);
        assert_eq!(plan.shared_memory_bytes, 1408);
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
    fn test_plan_new_tmem_requires_release() {
        // The scales are written and never released. An allocation that nothing accesses is dead work, which a
        // definition does not hold.
        let definition = scale_definition(DataType::F8E8M0FNU, false);
        let kernel = definition.verify().unwrap();
        let target = Target::new(10, 0).unwrap().with_threads_per_block(128).unwrap();
        assert!(matches!(
            Plan::new(&kernel, &target, &Options::default(), &KernelSchedule::default()),
            Err(Error::Unsupported { operation: "mosaic_gpu.tmem.release", reason })
                if reason == "every tensor-memory allocation must be explicitly released before kernel exit",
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
        assert_eq!(plan.grid_extents, vec![2, 0]);
        assert_eq!(plan.shared_memory_bytes, 0);
    }

    #[test]
    fn test_plan_new_counts_each_literal_element() {
        for (operation_constant, required) in [(false, 5), (true, 10)] {
            let parameter = KernelParameter::whole_array(
                ArrayType::new_static(DataType::I32, [4]),
                KernelParameterAccess::ReadWrite,
            )
            .unwrap();
            let definition: KernelDefinition = KernelDefinition::trace(
                KernelCallOperation::new(Grid::empty(), vec![parameter]).unwrap(),
                |(references, _)| {
                    let context = references[0].context();
                    let constant = Array::vector(vec![1i32, 2, 3, 4])?;
                    if operation_constant {
                        // Three operations embed six literal elements. The final store costs one more unit.
                        let dimension =
                            DimensionOperation::Constant(ConstantOperation::new(DimensionValue::constant(0)?));
                        let start = context.bind(ArrayIrOperation::Dimension(dimension), vec![], &[])?.remove(0);
                        let constant = ArrayOperation::Constant(ConstantOperation::new(constant));
                        let input = context.bind(ArrayIrOperation::Array(constant), vec![], &[])?.remove(0);
                        let fill = ArrayOperation::FillLike(FillLikeOperation::new(Array::scalar(7i32)?)?);
                        let value = context.bind(ArrayIrOperation::Array(fill), vec![], &[input])?.remove(0);
                        let store = TileStoreOperation::new(vec![4], BoundaryPolicy::InBounds).unwrap();
                        context.bind(store, vec![], &[references[0].clone(), start, value])?;
                    } else {
                        references[0].write(&context.lift(ArrayIrValue::Array(constant))?)?;
                    }
                    Ok(())
                },
            )
            .unwrap();
            let kernel = definition.verify().unwrap();
            let target = Target::new(9, 0).unwrap();
            let schedule = KernelSchedule::default();
            Plan::new(&kernel, &target, &Options::default().with_maximum_instructions(required), &schedule).unwrap();
            let options = Options::default().with_maximum_instructions(required - 1);
            let error = Plan::new(&kernel, &target, &options, &schedule).err().unwrap();
            assert_eq!(matches!(error, Error::Instruction { .. }), operation_constant);
            assert!(matches!(
                error.into_cause(),
                Error::Invalid { message }
                    if message == "kernel instruction and literal count exceeds the source compilation limit",
            ));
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
    fn test_scalar_views_dot() {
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
            assert_eq!(scalar_views(region, &options), vec![0; region.atoms().len()]);
            scalar_views(region, &Options::default())
        };
        assert_eq!(depth(Consumer::Left), [0, 0, 0, 1, 0]);
        assert_eq!(depth(Consumer::Right), [0, 0, 0, 1, 0]);
        assert_eq!(depth(Consumer::Repeated), [0; 5]);
        assert_eq!(depth(Consumer::Escaping), [0; 5]);
        assert_eq!(depth(Consumer::Broadcast), [0; 5]);
        assert_eq!(depth(Consumer::Nonadjacent), [0; 6]);
    }

    #[test]
    fn test_validate_array() {
        let matrix = ArrayType::new_static(DataType::F32, [2, 3]);
        assert_eq!(validate_array(&matrix).unwrap(), 6);

        let column_major = matrix.clone().with_layout(Layout::Tiled(TiledLayout::new(vec![0, 1], vec![])));
        assert!(matches!(validate_array(&column_major), Err(Error::Unsupported { operation: "array", reason })
            if reason == "requires untiled dense row-major arrays"));
        assert!(matches!(validate_array(&matrix.with_memory(Memory::Host { pinned: false })),
            Err(Error::Unsupported { operation: "array", reason }) if reason == "requires device-resident arrays"));
        assert!(matches!(validate_array(&ArrayType::scalar(DataType::I16)),
            Err(Error::Unsupported { operation: "array", reason })
                if reason == "supports only boolean, u8, f8e4m3fn, f8e8m0fnu, i32, u32, i64, u64, f16, bf16, f32, \
                              and f64 array elements"));
        assert!(matches!(validate_array(&ArrayType::new_static(DataType::F32, [i32::MAX as usize, 2])),
            Err(Error::Invalid { message }) if message == "array storage exceeds native index limits"));
    }
}
