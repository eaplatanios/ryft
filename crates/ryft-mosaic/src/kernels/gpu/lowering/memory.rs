//! Native copies from global to shared memory.
//!
//! Ordinary transfers form per-thread groups. Waiting publishes a completed prefix of those groups to the block.
//! Each TMA copy uses its own transaction barrier and can complete independently. Both paths record the destination's
//! storage owner so that reads through aliases participate in synchronization checks.

use ryft_core::{
    ArrayAddressing, ArrayIrOperation, ArrayIrType, ArrayReferenceTransform, ArrayReferenceTransformIndex,
    ArrayReferenceTransformPath, ArraySliceAxis, ArrayType, DataType, Instruction, InstructionId, Operation,
    ReferenceAccessMode, ReferenceSource, ReferenceTransform, Typed, ValueId,
};
use ryft_kernels::{
    ASYNC_COPY_OPERATION_NAME, AsyncCopyOperation, Grid, KernelExtension, KernelOperation, KernelParameter,
    KernelParameterAccess, VerifiedKernel,
};
use ryft_mlir::dialects::{arith, llvm, memref, nvgpu, nvvm};
use ryft_mlir::{Attribute, Block, DetachedBlock};

use crate::kernels::gpu::lowering::{
    KernelValue, Lowered, Lowering, Reference, Storage, append, element_count, is_whole_slice, shape,
};
use crate::kernels::gpu::synchronization::SynchronizationEvent;
use crate::kernels::gpu::{Error, Options, Target};

// TODO(eaplatanios): Review this module.

/// One canonical completion token and the full global parameter from which its TMA descriptor is built.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct TmaCopyPlan {
    /// Canonical asynchronous-copy result, also identifying its auxiliary shared barrier storage.
    token: ValueId,

    /// Index in the kernel call's reference parameter list.
    source_parameter: usize,

    /// Canonical scratch root receiving the tensor transfer.
    destination: ValueId,
}

impl TmaCopyPlan {
    /// Returns the token that owns the transaction barrier.
    pub(super) fn token(&self) -> ValueId {
        self.token
    }

    /// Returns the parameter whose global address initializes the descriptor.
    pub(super) fn source_parameter(&self) -> usize {
        self.source_parameter
    }

    /// Returns the scratch allocation that requires 128-byte alignment.
    pub(super) fn destination(&self) -> ValueId {
        self.destination
    }
}

/// Native completion state kept local to lowering.
#[derive(Copy, Clone)]
pub(super) enum CopyToken<'c, 't> {
    /// Ordinary copy owner. A completed or entirely scalar copy needs only the publication barrier.
    Group(ValueId),

    /// Shared transaction barrier owned by the canonical completion token.
    Tma { barrier: KernelValue<'c, 't>, owner: ValueId },
}

/// Plans whole-root TMA transfers before MLIR construction or host descriptor initialization.
pub(super) fn plan<Extension: KernelExtension>(
    kernel: &VerifiedKernel<'_, Extension>,
    target: &Target,
) -> Result<Vec<TmaCopyPlan>, Error> {
    if target.compute_capability().0 < 9 {
        return Err(copy_error("TMA requires compute capability 9.0 or newer"));
    }

    let body = kernel.definition().body();
    let entry = body.entry_region_ref();
    let plan = |id: InstructionId, instruction: &Instruction<KernelOperation<Extension>>| {
        if id.region() != entry.id() {
            return Err(copy_error("TMA copies require the entry region"));
        }
        let source_parameter = entry
            .input_ids()
            .iter()
            .position(|value| value == &instruction.inputs()[0])
            .ok_or_else(|| copy_error("TMA source must be a full global reference parameter"))?;
        let parameter = &kernel.definition().operation().parameters()[source_parameter];
        let parameter_type = parameter.r#type();
        let shape = parameter_type.static_shape().ok_or_else(|| copy_error("TMA shapes must be static"))?;
        if parameter.access() != KernelParameterAccess::ReadOnly
            || parameter.mapping().block_shape() != shape.dimensions()
            || !parameter.mapping().tiling_axes().is_some_and(|axes| axes.iter().all(Option::is_none))
        {
            return Err(copy_error("TMA source must be a full read-only global reference parameter"));
        }
        validate_tma_type(&parameter_type)?;

        let destination =
            entry.instructions().iter().find(|candidate| candidate.outputs().contains(&instruction.inputs()[1]));
        if !destination.is_some_and(|instruction| matches!(instruction.operation(), KernelOperation::Scratch(_))) {
            return Err(copy_error("TMA destination must be a full scratch allocation"));
        }
        Ok(TmaCopyPlan {
            token: ValueId::new(entry.id(), instruction.outputs()[0]),
            source_parameter,
            destination: ValueId::new(entry.id(), instruction.inputs()[1]),
        })
    };
    let mut copies = Vec::new();
    for (id, instruction) in entry.instructions_in_closure() {
        if matches!(instruction.operation(), KernelOperation::AsyncCopy(_)) {
            copies.push(plan(id, instruction).map_err(|error| error.at_instruction(id, instruction.provenance()))?);
        }
    }
    Ok(copies)
}

/// Validates the exact whole-window, unswizzled native descriptor contract. Host initialization must not abort.
pub(super) fn validate_tma_type(r#type: &ArrayType) -> Result<(), Error> {
    super::validation::checked_array(r#type)?;
    let shape = r#type.static_shape().unwrap();
    if !(1..=5).contains(&shape.dimensions().len())
        || shape.dimensions().iter().any(|extent| !(1..=256).contains(extent))
    {
        return Err(copy_error("TMA whole-window shapes require rank 1 through 5 and extents 1 through 256"));
    }
    let bytes = match r#type.data_type() {
        DataType::F16 | DataType::BF16 => 2usize,
        DataType::I32 | DataType::U32 | DataType::F32 => 4usize,
        DataType::I64 | DataType::U64 | DataType::F64 => 8usize,
        _ => return Err(copy_error("TMA requires 2-, 4-, or 8-byte scalar elements")),
    };
    let mut stride = bytes;
    for extent in shape.dimensions().iter().rev() {
        stride = stride.checked_mul(*extent).ok_or_else(|| copy_error("TMA byte strides overflow"))?;
        if stride % 16 != 0 || stride >= (1usize << 40) {
            return Err(copy_error(
                "TMA dense byte strides and innermost window bytes must be multiples of 16 below 2^40",
            ));
        }
    }
    if stride > (1 << 20) - 1 {
        return Err(copy_error("TMA transfer exceeds the transaction barrier byte-count limit"));
    }
    Ok(())
}

/// Constructs a precise asynchronous-copy admission diagnostic.
fn copy_error(reason: &str) -> Error {
    Error::Unsupported { operation: ASYNC_COPY_OPERATION_NAME, reason: reason.to_owned() }
}

/// Proves the selected box fits every mapped window and returns the block counts for alignment checks.
/// Both separable and mixed-radix tilings advance by the declared block extent, including padding.
/// A masked final block may therefore copy a complete prefix.
pub(super) fn validate_source_window(
    parameter: &KernelParameter,
    transforms: &[ArrayReferenceTransform],
    grid: &Grid,
) -> Result<(Vec<ArraySliceAxis>, Vec<usize>), Error> {
    let mapping = parameter.mapping();
    let source = parameter.r#type();
    let axes = source_axes(source.data_type(), mapping.block_shape(), transforms)?;
    let incomplete = || copy_error("native async copies require complete statically bounded source windows");
    let counts = mapping.tiling_counts(grid).ok_or_else(incomplete)?;
    let shape = source.static_shape().ok_or_else(incomplete)?;
    for (i, selection) in axes.iter().enumerate() {
        if counts[i] > 0
            && (counts[i] - 1)
                .checked_mul(mapping.block_shape()[i])
                .and_then(|offset| offset.checked_add(selection.start()))
                .and_then(|offset| offset.checked_add(selection.size()))
                .is_none_or(|limit| limit > shape.dimensions()[i])
        {
            return Err(incomplete());
        }
    }
    Ok((axes, counts))
}

/// Folds a static source selection against the mapped window, preserving the original rank even for
/// indexed-away dimensions. Native addresses and the synchronization checker use this same box.
fn source_axes(
    data_type: DataType,
    shape: &[usize],
    transforms: &[ArrayReferenceTransform],
) -> Result<Vec<ArraySliceAxis>, Error> {
    let mut path = ArrayReferenceTransformPath::root();
    for transform in transforms {
        if transform.binding_count() != 0 {
            return Err(copy_error("native async copies require static source selections"));
        }
        path.push_transform(transform.clone());
    }
    path.root_slice_axes(&ArrayType::new_static(data_type, shape.to_vec()))
        .ok_or_else(|| copy_error("native async copies require static source selections"))
}

/// Proves that a selected F16 or BF16 pair is adjacent and aligned in both arrays, including after translating the
/// source to any program in the grid. Checking stride parity avoids forming a potentially overflowing offset.
pub(super) fn validate_group(
    source: &KernelParameter,
    transforms: &[ArrayReferenceTransform],
    grid: &Grid,
) -> Result<(), Error> {
    let r#type = source.r#type();
    let mapping = source.mapping();
    let (axes, counts) = validate_source_window(source, transforms, grid)?;
    match r#type.data_type() {
        DataType::I32 | DataType::U32 | DataType::F32 | DataType::I64 | DataType::U64 | DataType::F64 => return Ok(()),
        DataType::F16 | DataType::BF16 => {}
        _ => return Err(copy_error("native async copies require 4- or 8-byte elements or aligned F16 or BF16 pairs")),
    }
    if axes.iter().any(|axis| axis.size() == 0) || axes.iter().all(|axis| axis.size() == 1) {
        return Ok(());
    }

    // No packed transfer crosses a row boundary. A final scalar is possible on a single row.
    let shape = r#type.static_shape().unwrap();
    let mut odd_stride = true;
    let mut odd_origin = false;
    let mut aligned_rows = true;
    for (dimension, axis) in axes.iter().enumerate().rev() {
        if odd_stride {
            odd_origin ^= !axis.start().is_multiple_of(2);
            if counts[dimension] > 1 && !mapping.block_shape()[dimension].is_multiple_of(2) {
                aligned_rows = false;
            }
        }
        if dimension + 1 != axes.len() && axis.size() > 1 {
            aligned_rows &= !odd_stride && axes.last().unwrap().size().is_multiple_of(2);
        }
        odd_stride &= !shape.dimensions()[dimension].is_multiple_of(2);
    }
    if odd_origin || !aligned_rows {
        return Err(copy_error("16-bit copy rows must start at four-byte boundaries in every program"));
    }
    Ok(())
}

/// A complete mapped input and an unchanged reference carry make each clamped tile valid on every
/// iteration. Local scratch has one physical allocation per site. Every issue and wait, including
/// publication of the final group, runs uniformly before the backedge.
pub(super) fn validate_loop_copy<Extension: KernelExtension>(
    kernel: &VerifiedKernel<'_, Extension>,
    id: InstructionId,
    operation: &AsyncCopyOperation,
    target: &Target,
    options: &Options,
) -> Result<(), Error> {
    let definition = kernel.definition();
    let body = definition.body();
    let region = body.region(id.region())?;
    if options.tma()
        || options.mma().is_some()
        || target.blocks_per_cluster() != 1
        || region.instructions().iter().any(|instruction| {
            !instruction.regions().is_empty() || matches!(instruction.operation(), KernelOperation::Extension(_))
        })
    {
        return Err(copy_error("loop copies require one CTA per cluster and a flat body without TMA or native MMA"));
    }

    // Region-local atom numbers can coincide with those of unrelated entry parameters. Resolve the
    // actual binding, rejecting shared bodies and any source other than a read-only entry parameter.
    let inputs = region.instructions()[id.index()].inputs();
    let source = ValueId::new(id.region(), inputs[0]);
    let analysis = definition.references().analysis().analysis();
    let mut bindings = analysis.region_input_bindings().iter().filter(|binding| binding.input() == source);
    let entry = body.entry_region_ref();
    let parameter = if let Some(binding) = bindings.next()
        && bindings.next().is_none()
        && binding.instruction().region() == entry.id()
        && binding.region_index() == 1
        && matches!(
            entry.instructions()[binding.instruction().index()].operation(),
            KernelOperation::Portable(ArrayIrOperation::While(_))
        )
        && let Some(ReferenceSource::Input { index }) = analysis.external_source(binding.root())
        && let Some(parameter) = definition.operation().parameters().get(index)
        && parameter.access() == KernelParameterAccess::ReadOnly
    {
        parameter
    } else {
        return Err(copy_error("loop copies require one direct loop body with a read-only global source"));
    };

    let destination = region.instructions().iter().find(|candidate| candidate.outputs().contains(&inputs[1]));
    if !operation.destination_transforms().is_empty()
        || !matches!(destination.map(Instruction::operation), Some(KernelOperation::Scratch(s)) if s.alignment() == 16)
    {
        return Err(copy_error("loop copies require a whole 16-byte aligned scratch allocation in the body"));
    }

    let transforms = operation.source_transforms();
    let leading = matches!(transforms.split_last(), Some((
        ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Dynamic }, prefix
    )) if prefix.iter().all(|transform| matches!(transform,
        ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Static(_) }
    )));
    let shape = parameter.mapping().block_shape();
    let r#type = parameter.r#type();
    if !leading
        || inputs.len() != 3
        || transforms.len() > shape.len()
        || shape.contains(&0)
        || !matches!(r#type.data_type(), DataType::F32 | DataType::F16 | DataType::BF16)
        || !r#type
            .static_shape()
            .is_some_and(|root| root.dimensions()[transforms.len()..] == shape[transforms.len()..])
        || !matches!(region.atoms()[inputs[2].index()].r#type().as_ref(),
            ArrayIrType::Array(index) if index.data_type() == DataType::I64 && index.rank() == 0)
    {
        return Err(copy_error("loop copies require a leading dynamic I64 index and complete F32, F16 or BF16 tiles"));
    }

    // Prove alignment and bounds for every row the loop can select.
    validate_group(parameter, &[], definition.operation().grid())
}

/// Selects one aligned transfer within the mapped source or scratch box. Program zero represents every
/// CTA because the grid changes only the origin of an immutable source with a proven aligned translation.
fn copy_element(mut index: usize, axes: &[ArraySliceAxis], width: usize) -> ArrayReferenceTransform {
    // An identity projection may have dropped trailing singleton axes of the scratch allocation.
    let mut selection = axes.to_vec();
    let contiguous = axes.iter().rposition(|axis| axis.size() > 1);
    for (dimension, axis) in selection.iter_mut().enumerate().rev() {
        let start = axis.start() + index % axis.size();
        index /= axis.size();
        let count = if Some(dimension) == contiguous { width } else { 1 };
        *axis = ArraySliceAxis::new(start, count, 1);
    }
    ArrayReferenceTransform::Slice { axes: selection }
}

/// Checks the number of outstanding copies in one region. The portable verifier reserves pending destinations,
/// including aliases, so independent work can proceed until the matching wait.
pub(super) fn validate_async_copies<'o, Extension: 'o + KernelExtension>(
    operations: impl IntoIterator<Item = &'o KernelOperation<Extension>>,
    tma: bool,
) -> Result<(), (usize, Error)> {
    // Verification matches each wait to exactly one issue. Count every outstanding token here, even when
    // a particular transport happens to drain several hardware groups at the first wait.
    let mut pending = 0usize;
    let mut last_issue = 0;
    for (index, operation) in operations.into_iter().enumerate() {
        match operation {
            KernelOperation::AsyncCopy(_) => {
                if tma && pending == 2 {
                    return Err((index, copy_error("at most two TMA copies may be pending")));
                }
                pending += 1;
                last_issue = index;
            }
            KernelOperation::Wait(_) => {
                let Some(remaining) = pending.checked_sub(1) else {
                    let error = Error::Unsupported {
                        operation: operation.name(),
                        reason: "native waits require a pending copy in the same region".to_owned(),
                    };
                    return Err((index, error));
                };
                pending = remaining;
            }
            _ => {}
        }
    }
    if pending != 0 {
        let error = Error::Unsupported {
            operation: ASYNC_COPY_OPERATION_NAME,
            reason: "native async copies must be waited before region exit".to_owned(),
        };
        return Err((last_issue, error));
    }
    Ok(())
}

impl<'c, 't> Lowering<'c, 't> {
    /// Checks the actual readers of copied scratch, including any aliases through a projected or masked
    /// view. A copy always reserves an entire destination, so checking its root is conservative even for
    /// a dynamically selected element. The following CTA barrier orders these reads before slot reuse.
    pub(super) fn record_copy_read(&mut self, reference: &Reference<'c, 't>) -> Result<(), Error> {
        let value = reference.buffer.owner;
        if !self.copy_destinations.contains(&value) {
            return Ok(());
        }
        let shape = shape(&reference.buffer.r#type)?;
        let axes = shape.into_iter().map(|size| ArraySliceAxis::new(0, size, 1)).collect();
        let event = SynchronizationEvent::Access {
            value,
            transform: ArrayReferenceTransform::Slice { axes },
            mode: ReferenceAccessMode::Read,
        };
        let participants = self.synchronization.as_ref().unwrap()[0].participants().get();
        let count = element_count(&reference.shape).min(participants as usize);
        for thread in 0..count as u32 {
            self.record_synchronization(None, thread, event.clone())?;
        }
        Ok(())
    }

    /// Resolves the source window relative to the actual program origin. A loop uses the same signed
    /// index normalization and clamping as ordinary reference reads, including on later iterations.
    pub(super) fn copy_source(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        source: &Reference<'c, 't>,
        transforms: &[ArrayReferenceTransform],
        bindings: &[Lowered<'c, 't>],
    ) -> Result<Reference<'c, 't>, Error> {
        if !bindings.is_empty() {
            let mut view = self.apply_transforms(block, source, transforms, bindings)?;

            // Every tile has the same layout and an immutable source, so tile zero represents the transfer for
            // synchronization checks. The actual address uses the offset and strides computed above.
            let mut representative = transforms.to_vec();
            *representative.last_mut().unwrap() =
                ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Static(0) };
            let axes = source_axes(source.buffer.r#type.data_type(), &source.shape, &representative)?;
            view.static_transform = Some(ArrayReferenceTransform::Slice { axes });
            return Ok(view);
        }
        let axes = source_axes(source.buffer.r#type.data_type(), &source.shape, transforms)?;
        let mut view = if is_whole_slice(&axes, &source.shape) {
            source.clone()
        } else {
            let starts = axes.iter().map(|axis| self.index(block, axis.start())).collect::<Result<Vec<_>, _>>()?;
            let shape = axes.iter().map(|axis| axis.size()).collect::<Vec<_>>();
            self.window(block, source, &starts, &shape)?
        };
        view.static_transform = Some(ArrayReferenceTransform::Slice { axes });
        Ok(view)
    }

    /// Issues aligned transfers from a verified source to a full scratch allocation. Each thread
    /// owns its strided set of transfers, including when one instruction packs two adjacent 16-bit elements.
    pub(super) fn async_copy(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        source: &Reference<'c, 't>,
        destination: &Reference<'c, 't>,
        token: ValueId,
    ) -> Result<CopyToken<'c, 't>, Error> {
        self.issue_copy(block, source, destination, token, None)
    }

    /// Distributes copies over the selected trailing threads of the CTA. Every thread commits and waits for the same
    /// groups, including threads that issue matrix instructions instead of copying.
    pub(super) fn issue_copy(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        source: &Reference<'c, 't>,
        destination: &Reference<'c, 't>,
        token: ValueId,
        matrix_producers: Option<u32>,
    ) -> Result<CopyToken<'c, 't>, Error> {
        if !matches!(source.buffer.storage, Storage::Global(_))
            || !matches!(destination.buffer.storage, Storage::Shared(_))
        {
            return Err(copy_error("native async copies require a global source and a shared destination"));
        }
        let count = element_count(&source.shape);
        let data_type = source.buffer.r#type.data_type();
        if data_type != destination.buffer.r#type.data_type() || count != element_count(&destination.shape) {
            return Err(copy_error("native async copies require matching element counts and types"));
        }

        self.copy_destinations.insert(destination.buffer.owner);
        if let Some(descriptor) = self.tma_descriptors.get(&token).copied() {
            return self.tma_copy(block, source, destination, token, descriptor);
        }
        let Some(ArrayReferenceTransform::Slice { axes: from }) = source.static_transform.as_ref() else {
            return Err(copy_error("native async copies require a verified source selection"));
        };
        let Some(ArrayReferenceTransform::Slice { axes: to }) = destination.static_transform.as_ref() else {
            return Err(copy_error("native async copies require a static scratch destination"));
        };

        // Complete F16 and BF16 matrix reads start on tile boundaries. The tile dimensions are multiples of eight,
        // so a physical row stride divisible by eight also aligns every program's origin to a 16-byte sector.
        let width = if !matches!(data_type, DataType::F16 | DataType::BF16) {
            1
        } else if matrix_producers.is_some() && shape(&source.buffer.r#type)?[1].is_multiple_of(8) {
            8
        } else {
            2
        };
        let transfers = count / width;
        if transfers != 0 && self.copy_groups.len() == self.copy_depth {
            self.wait_groups(block, self.copy_depth - 1)?;
        }

        let participants = self.synchronization.as_ref().unwrap()[0].participants().get();
        let producers = matrix_producers.unwrap_or(participants);
        let start = participants - producers;
        for thread in start..participants {
            for index in ((thread - start) as usize..transfers).step_by(producers as usize) {
                self.record_synchronization(
                    None,
                    thread,
                    SynchronizationEvent::AsyncCopy {
                        source: (source.buffer.owner, copy_element(index * width, from, width)),
                        destination: (destination.buffer.owner, copy_element(index * width, to, width)),
                    },
                )?;
            }
        }
        if transfers != 0 {
            let (first, stride) = if start == 0 {
                (self.thread, self.threads)
            } else {
                let start = self.index(block, start as usize)?;
                let active = append(
                    block,
                    arith::cmpi(
                        self.thread,
                        start,
                        arith::IntegerComparisonPredicate::UnsignedGreaterThanOrEqual,
                        self.location,
                    )?,
                )?;
                let local = append(block, arith::subi(self.thread, start, self.location)?)?;
                let upper = self.index(block, transfers)?;
                let first = append(block, arith::select(active, local, upper, self.location)?)?;
                (first, self.index(block, producers as usize)?)
            };
            self.strided(block, first, transfers, stride, |lowering, body, index| {
                let index = if width == 1 {
                    index
                } else {
                    let width = lowering.index(body, width)?;
                    append(body, arith::muli(index, width, lowering.location)?)?
                };
                let (source_offset, _) = lowering.address(body, source, index)?;
                let (destination_offset, _) = lowering.address(body, destination, index)?;
                body.append_operation(nvgpu::device_async_copy(
                    destination.buffer.memref(),
                    &[destination_offset],
                    source.buffer.memref(),
                    &[source_offset],
                    width as i64,
                    None,
                    false,
                    lowering.location,
                )?)?;
                Ok(())
            })?;
        }

        if !count.is_multiple_of(width) {
            // Do not round the physical read up to another pair. The same publication barrier that
            // follows the wait makes this disjoint scalar write visible to all consumers.
            for (owner, transform, mode) in [
                (source.buffer.owner, copy_element(count - 1, from, 1), ReferenceAccessMode::Read),
                (destination.buffer.owner, copy_element(count - 1, to, 1), ReferenceAccessMode::Write),
            ] {
                self.record_synchronization(None, 0, SynchronizationEvent::Access { value: owner, transform, mode })?;
            }
            self.with_participants(block, false, false, |lowering, body| {
                let index = lowering.index(body, count - 1)?;
                let (source_offset, _) = lowering.address(body, source, index)?;
                let (destination_offset, _) = lowering.address(body, destination, index)?;
                let value = lowering.load(body, &source.buffer, source_offset)?;
                lowering.store(body, &destination.buffer, destination_offset, value)
            })?;
        }
        if transfers == 0 {
            // A purely scalar selection needs publication at its lexical wait, but no hardware group.
            return Ok(CopyToken::Group(token));
        }

        // Commit outside the strided loop, including on lanes with no copies. PTX `commit_group` captures every
        // preceding uncommitted transfer in the issuing thread.
        for thread in 0..participants {
            self.record_synchronization(None, thread, SynchronizationEvent::CommitGroup)?;
        }
        let group = append(block, nvgpu::device_async_create_group(&[], self.location)?)?;
        self.copy_groups.push((token, group));
        Ok(CopyToken::Group(token))
    }

    /// Orders each thread's shared-memory accesses before the asynchronous proxy reads or reuses the tile.
    pub(super) fn fence_async_shared(&self, block: &mut DetachedBlock<'c, 't>) -> Result<(), Error> {
        block.append_operation(nvvm::fence_proxy(
            &[],
            &[],
            &[
                ("kind", self.context.nvvm_proxy_kind_attribute(nvvm::ProxyKind::AsyncShared)?.as_ref()),
                ("space", self.context.nvvm_shared_space_attribute(nvvm::SharedSpace::Cta)?.as_ref()),
            ],
            false,
            self.location,
        )?)?;
        Ok(())
    }

    /// Initializes the barrier once, then orders every thread's previous accesses before issuing the transfer.
    pub(super) fn initialize_barrier(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        barrier: KernelValue<'c, 't>,
    ) -> Result<(), Error> {
        self.with_participants(block, false, false, |lowering, body| {
            let one = lowering.tma_i32(body, 1)?;
            body.append_operation(nvvm::mbarrier_init(&[barrier, one], &[], &[], false, lowering.location)?)?;
            body.append_operation(nvvm::fence_mbarrier_init(&[], &[], &[], false, lowering.location)?)?;
            Ok(())
        })?;
        self.fence_async_shared(block)?;
        self.barrier(block)
    }

    /// Issues one whole-window tensor transfer with a leader-owned transaction barrier.
    fn tma_copy(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        source: &Reference<'c, 't>,
        destination: &Reference<'c, 't>,
        owner: ValueId,
        descriptor: KernelValue<'c, 't>,
    ) -> Result<CopyToken<'c, 't>, Error> {
        validate_tma_type(&source.buffer.r#type)?;
        let bytes = ArrayAddressing::new(source.buffer.r#type.clone())?.storage_byte_len();
        let barrier = self.shared_pointer(block, self.storage[&owner].memref())?;
        let destination_pointer = self.shared_pointer(block, destination.buffer.memref())?;
        let destination_pointer = append(
            block,
            llvm::addrspacecast(destination_pointer, self.context.llvm_pointer_type(7)?, self.location)?,
        )?;

        self.record_synchronization(
            None,
            0,
            SynchronizationEvent::InitializeBarrier { barrier: owner, arrival_count: 1 },
        )?;
        self.initialize_barrier(block, barrier)?;

        self.record_synchronization(None, 0, SynchronizationEvent::ArriveExpectTransaction { barrier: owner, bytes })?;
        self.record_synchronization(
            None,
            0,
            SynchronizationEvent::TmaCopy {
                barrier: owner,
                source: (source.buffer.owner, source.static_transform.clone().unwrap()),
                destination: (destination.buffer.owner, destination.static_transform.clone().unwrap()),
            },
        )?;
        self.with_participants(block, false, false, |lowering, body| {
            // The barrier address and transaction count are present. This arrival has no multicast mask or predicate.
            let bytes = lowering.tma_i32(body, bytes as i32)?;
            let segments = lowering.context.dense_i32_array_attribute(&[1, 1, 0, 0])?;
            body.append_operation(nvvm::mbarrier_arrive_expect_tx(
                &[barrier, bytes],
                &[],
                &[("operandSegmentSizes", segments.as_ref())],
                false,
                lowering.location,
            )?)?;

            let zero = lowering.tma_i32(body, 0)?;
            let mut operands = vec![destination_pointer, descriptor];
            operands.extend(std::iter::repeat_n(zero, source.shape.len()));
            operands.push(barrier);
            let segments =
                lowering.context.dense_i32_array_attribute(&[1, 1, source.shape.len() as i32, 1, 0, 0, 0, 0])?;
            body.append_operation(nvvm::cp_async_bulk_tensor_shared_cluster_global(
                &operands,
                &[],
                &[("operandSegmentSizes", segments.as_ref())],
                false,
                lowering.location,
            )?)?;
            Ok(())
        })?;
        Ok(CopyToken::Tma { barrier, owner })
    }

    /// Acquires only the selected TMA completion, publishes its writes, and retires its auxiliary barrier.
    fn wait_tma(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        barrier: KernelValue<'c, 't>,
        owner: ValueId,
    ) -> Result<(), Error> {
        self.record_synchronization(None, 0, SynchronizationEvent::WaitBarrier { barrier: owner, generation: 0 })?;
        self.with_participants(block, false, false, |lowering, body| {
            let phase = lowering.tma_i32(body, 0)?;
            let ticks = lowering.tma_i32(body, 10_000_000)?;
            body.append_operation(nvvm::mbarrier_try_wait_parity(
                &[barrier, phase, ticks],
                &[],
                &[],
                false,
                lowering.location,
            )?)?;
            Ok(())
        })?;
        self.barrier(block)?;

        self.record_synchronization(None, 0, SynchronizationEvent::InvalidateBarrier { barrier: owner })?;
        self.with_participants(block, false, false, |lowering, body| {
            body.append_operation(nvvm::mbarrier_inval(&[barrier], &[], &[], false, lowering.location)?)?;
            Ok(())
        })?;
        self.barrier(block)
    }

    /// Converts a dense shared allocation's aligned base to an explicit address-space-three pointer.
    fn shared_pointer(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        value: KernelValue<'c, 't>,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let address = append(block, memref::extract_aligned_pointer_as_index(value, self.location)?)?;
        let address =
            append(block, arith::index_cast(address, self.context.signless_integer_type(64), self.location)?)?;
        append(block, llvm::inttoptr(address, self.context.llvm_pointer_type(3)?, self.location)?)
    }

    /// Creates an integer operand for the native tensor/barrier ABI.
    fn tma_i32(&self, block: &mut DetachedBlock<'c, 't>, value: i32) -> Result<KernelValue<'c, 't>, Error> {
        append(
            block,
            arith::constant(
                self.context.integer_attribute(self.context.signless_integer_type(32), value as i64),
                self.location,
            )?,
        )
    }

    /// Completes one TMA transaction or the smallest FIFO prefix containing an ordinary copy. A CTA barrier
    /// publishes the result even if a wait for a later group or a capacity drain already completed the copy.
    pub(super) fn wait(&mut self, block: &mut DetachedBlock<'c, 't>, token: CopyToken<'c, 't>) -> Result<(), Error> {
        let token = match token {
            CopyToken::Group(token) => token,
            CopyToken::Tma { barrier, owner } => return self.wait_tma(block, barrier, owner),
        };
        if let Some(position) = self.copy_groups.iter().position(|(owner, _)| *owner == token) {
            self.wait_groups(block, self.copy_groups.len() - position - 1)?;
        }
        self.barrier(block)
    }

    /// Emits a uniform partial wait, leaving only the newest `remaining` groups reserved.
    pub(super) fn wait_groups(&mut self, block: &mut DetachedBlock<'c, 't>, remaining: usize) -> Result<(), Error> {
        let completed = self.copy_groups.len() - remaining;
        let token = self.copy_groups[completed - 1].1;
        for thread in 0..self.synchronization.as_ref().unwrap()[0].participants().get() {
            self.record_synchronization(None, thread, SynchronizationEvent::WaitGroup { remaining })?;
        }
        block.append_operation(nvgpu::device_async_wait(token, Some(remaining as i32), self.location)?)?;
        self.copy_groups.drain(..completed);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::num::NonZeroU32;

    use pretty_assertions::assert_eq;
    use ryft_core::{
        Array, ArrayOperation, ArrayReferenceTransformIndex, ArrayType, AtomId, ConstantOperation, InstructionId,
        ReferenceView, RegionId, ValueId,
    };
    use ryft_kernels::{
        AsyncCopyOperation, BoundaryPolicy, GridAxis, KernelCallOperation, KernelContextExtension, KernelDefinition,
        KernelSchedule, MappingExpression, ParameterWindow, WaitOperation,
    };
    use ryft_macros::kernel;
    use ryft_mlir::{Block, Context, Module, Operation, Type, Value, WalkOrder, WalkResult};

    use crate::kernels::gpu::lowering::tests::lowering;
    use crate::kernels::gpu::lowering::{Buffer, module};
    use crate::kernels::gpu::synchronization::{CtaSynchronization, SynchronizationError};

    use super::*;

    /// Builds actual launch storage around an isolated copy/wait construction test.
    fn copy_module<'c, 't>(
        context: &'c Context<'t>,
        tma: bool,
        body: impl FnOnce(
            &mut Lowering<'c, 't>,
            &mut DetachedBlock<'c, 't>,
            &Reference<'c, 't>,
            &Reference<'c, 't>,
        ) -> Result<(), Error>,
    ) -> Result<Module<'c, 't>, Error> {
        let r#type = ArrayType::new_static(DataType::F32, [if tma { 128 } else { 3 }]);
        let mut shared_types = vec![r#type.clone()];
        if tma {
            shared_types.push(ArrayType::scalar(DataType::U64));
        }
        module::build(
            context,
            &Target::new(9, 0)?,
            "copy",
            &[(0, r#type.clone())],
            &shared_types,
            if tma { &[128, 16] } else { &[] },
            if tma { &[0] } else { &[] },
            [1, 1, 1],
            |block, globals, shared, descriptors| {
                let source_id = ValueId::new(RegionId::new(0), AtomId::new(0));
                let destination_id = ValueId::new(RegionId::new(0), AtomId::new(1));
                let token = ValueId::new(RegionId::new(0), AtomId::new(2));
                let synchronization = CtaSynchronization::new(
                    NonZeroU32::new(32).unwrap(),
                    HashMap::from([(source_id, r#type.clone()), (destination_id, r#type.clone())]),
                )
                .unwrap();

                let mut lowering = lowering(context, block.argument(3)?.as_ref(), block.argument(9)?.as_ref());
                lowering.synchronization = Some(vec![synchronization]);
                lowering.current_instruction = Some(InstructionId::new(RegionId::new(0), 0));
                if tma {
                    lowering.storage.insert(
                        token,
                        Buffer {
                            owner: token,
                            storage: Storage::Shared(shared[1]),
                            r#type: ArrayType::scalar(DataType::U64),
                        },
                    );
                    lowering.tma_descriptors.insert(token, descriptors[0]);
                }

                let source = lowering.reference(
                    block,
                    Buffer { owner: source_id, storage: Storage::Global(globals[0]), r#type: r#type.clone() },
                )?;
                let destination = lowering.reference(
                    block,
                    Buffer { owner: destination_id, storage: Storage::Shared(shared[0]), r#type: r#type.clone() },
                )?;
                body(&mut lowering, block, &source, &destination)
            },
        )
    }

    #[test]
    fn test_validate_tma_type() {
        assert!(validate_tma_type(&ArrayType::new_static(DataType::F32, [128])).is_ok());
        assert!(validate_tma_type(&ArrayType::new_static(DataType::F32, [8, 16])).is_ok());
        assert!(validate_tma_type(&ArrayType::new_static(DataType::U64, [64])).is_ok());
        assert!(validate_tma_type(&ArrayType::new_static(DataType::F16, [128])).is_ok());
        assert!(validate_tma_type(&ArrayType::new_static(DataType::BF16, [8, 16])).is_ok());
    }

    #[test]
    fn test_validate_tma_type_rejects_partial_transaction() {
        assert!(matches!(validate_tma_type(&ArrayType::new_static(DataType::F32, [67])),
            Err(Error::Unsupported { operation: "async_copy", reason })
                if reason == "TMA dense byte strides and innermost window bytes must be multiples of 16 below 2^40"));
    }

    #[test]
    fn test_validate_tma_type_rejects_invalid_shape() {
        for shape in [vec![], vec![0], vec![260], vec![1, 1, 1, 1, 1, 4]] {
            assert!(matches!(validate_tma_type(&ArrayType::new_static(DataType::F32, shape)),
                Err(Error::Unsupported { operation: "async_copy", reason })
                    if reason == "TMA whole-window shapes require rank 1 through 5 and extents 1 through 256"));
        }
    }

    #[test]
    fn test_validate_group() {
        let grid = Grid::new(vec![GridAxis::parallel(2usize)]).unwrap();
        let source = |rows, width| {
            KernelCallOperation::from_windows(
                grid.clone(),
                vec![(
                    ArrayType::new_static(DataType::BF16, [2, rows, width]),
                    KernelParameterAccess::ReadOnly,
                    ParameterWindow::BlockIndices {
                        block_shape: vec![1, rows, width],
                        boundary: BoundaryPolicy::InBounds,
                        indices: vec![
                            MappingExpression::GridCoordinate(0),
                            MappingExpression::Constant(0),
                            MappingExpression::Constant(0),
                        ],
                    },
                )],
                vec![],
            )
            .unwrap()
        };
        let index = |index| ArrayReferenceTransform::Index { axis: 0, index };
        let row = |i| [index(ArrayReferenceTransformIndex::Static(0)), index(ArrayReferenceTransformIndex::Static(i))];
        let complete = source(3, 128);
        let parameter = &complete.parameters()[0];
        assert!(validate_source_window(parameter, &[], &grid).is_ok());
        assert!(validate_group(parameter, &row(2), &grid).is_ok());
        assert!(validate_group(parameter, &[], &grid).is_ok());
        assert!(matches!(
            validate_group(parameter, &[index(ArrayReferenceTransformIndex::Dynamic)], &grid),
            Err(Error::Unsupported { reason, .. }) if reason == "native async copies require static source selections"
        ));

        // Program zero starts on a pair boundary. The next program advances by an odd number of BF16s.
        let unaligned = source(3, 127);
        assert!(matches!(
            validate_group(&unaligned.parameters()[0], &row(0), &grid),
            Err(Error::Unsupported { reason, .. })
                if reason == "16-bit copy rows must start at four-byte boundaries in every program"
        ));

        // An even stride between programs permits a selected odd row length and scalar cleanup.
        let padded = source(2, 127);
        assert!(validate_group(&padded.parameters()[0], &row(0), &grid).is_ok());
        assert!(validate_group(&padded.parameters()[0], &row(1), &grid).is_err());
        assert!(validate_group(&padded.parameters()[0], &[], &grid).is_err());
    }

    #[test]
    fn test_validate_group_cyclic() {
        let grid = Grid::new(vec![GridAxis::parallel(2), GridAxis::sequential(3)]).unwrap();
        let source = |rows, width| {
            let task = MappingExpression::GridCoordinate(1) * MappingExpression::Constant(2)
                + MappingExpression::GridCoordinate(0);
            KernelCallOperation::from_windows(
                grid.clone(),
                vec![(
                    ArrayType::new_static(DataType::BF16, [rows, width]),
                    KernelParameterAccess::ReadOnly,
                    ParameterWindow::BlockIndices {
                        block_shape: vec![1, width],
                        boundary: BoundaryPolicy::Masked,
                        indices: vec![task, MappingExpression::Constant(0)],
                    },
                )],
                vec![],
            )
            .unwrap()
        };
        assert!(validate_group(&source(6, 128).parameters()[0], &[], &grid).is_ok());
        assert!(matches!(
            validate_group(&source(5, 128).parameters()[0], &[], &grid),
            Err(Error::Unsupported { reason, .. })
                if reason == "native async copies require complete statically bounded source windows"
        ));
        assert!(matches!(
            validate_group(&source(6, 127).parameters()[0], &[], &grid),
            Err(Error::Unsupported { reason, .. })
                if reason == "16-bit copy rows must start at four-byte boundaries in every program"
        ));
    }

    #[test]
    fn test_validate_loop_copy() {
        let definition = |axis, access, alignment| {
            let parameter = KernelParameter::whole_array(ArrayType::new_static(DataType::F32, [4, 4]), access).unwrap();
            let call = KernelCallOperation::new(Grid::new(vec![]).unwrap(), vec![parameter]).unwrap();
            KernelDefinition::trace(call, |(references, _)| {
                let context = references[0].context();
                context.for_loop(0..4, references.clone(), |index, state| {
                    let source = ReferenceView::new(state[0].clone())?.dynamic_index(axis, &index)?;
                    let scratch = index.context().scratch::<f32>([4], alignment)?;
                    let token = index.context().async_copy(&source, &scratch)?;
                    index.context().wait(&token)?;
                    Ok(state)
                })?;
                Ok(())
            })
            .unwrap()
        };
        let validate = |definition: &KernelDefinition, target: &Target, options: &Options| {
            let kernel = definition.verify().unwrap();
            let (id, copy) = definition
                .body()
                .entry_region_ref()
                .instructions_in_closure()
                .find_map(|(id, instruction)| match instruction.operation() {
                    KernelOperation::AsyncCopy(copy) => Some((id, copy)),
                    _ => None,
                })
                .unwrap();
            validate_loop_copy(&kernel, id, copy, target, options)
        };

        let target = Target::new(12, 1).unwrap();
        let options = Options::default();
        let source = KernelParameterAccess::ReadOnly;
        let complete = definition(0, source, 16);
        assert!(validate(&complete, &target, &options).is_ok());
        assert!(matches!(
            validate(&definition(1, source, 16), &target, &options),
            Err(Error::Unsupported { operation: "async_copy", reason })
                if reason == "loop copies require a leading dynamic I64 index and complete F32, F16 or BF16 tiles"
        ));
        assert!(matches!(
            validate(&definition(0, KernelParameterAccess::ReadWrite, 16), &target, &options),
            Err(Error::Unsupported { operation: "async_copy", reason })
                if reason == "loop copies require one direct loop body with a read-only global source"
        ));
        assert!(matches!(
            validate(&definition(0, source, 8), &target, &options),
            Err(Error::Unsupported { operation: "async_copy", reason })
                if reason == "loop copies require a whole 16-byte aligned scratch allocation in the body"
        ));
        for result in [
            validate(&complete, &target, &options.clone().with_tma(true)),
            validate(&complete, &target.with_blocks_per_cluster(2).unwrap(), &options),
        ] {
            assert!(matches!(
                result,
                Err(Error::Unsupported { operation: "async_copy", reason })
                    if reason == "loop copies require one CTA per cluster and a flat body without TMA or native MMA"
            ));
        }
    }

    #[test]
    fn test_copy_element() {
        let axes = [ArraySliceAxis::new(2, 1, 1), ArraySliceAxis::new(4, 6, 1), ArraySliceAxis::new(0, 1, 1)];
        assert_eq!(
            copy_element(2, &axes, 2),
            ArrayReferenceTransform::Slice {
                axes: vec![ArraySliceAxis::new(2, 1, 1), ArraySliceAxis::new(6, 2, 1), ArraySliceAxis::new(0, 1, 1)]
            }
        );
    }

    #[test]
    fn test_validate_async_copies() {
        let copy: KernelOperation = KernelOperation::AsyncCopy(AsyncCopyOperation::new());
        let wait = KernelOperation::Wait(WaitOperation);
        let compute = KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Constant(
            ConstantOperation::new(Array::vector(vec![1i32]).unwrap()),
        )));

        let overlap = [&copy, &copy, &wait, &compute, &copy, &wait, &wait];
        assert!(validate_async_copies(overlap, true).is_ok());
        let three = [&copy, &copy, &copy, &wait, &wait, &wait];
        assert!(validate_async_copies(three, false).is_ok());
        assert!(matches!(
            validate_async_copies(three, true),
            Err((2, Error::Unsupported { operation: ASYNC_COPY_OPERATION_NAME, reason }))
                if reason == "at most two TMA copies may be pending",
        ));

        assert!(matches!(validate_async_copies([&copy], false),
            Err((0, Error::Unsupported { operation: ASYNC_COPY_OPERATION_NAME, reason }))
                if reason == "native async copies must be waited before region exit"));
        assert!(matches!(validate_async_copies([&copy, &wait, &wait], false),
            Err((2, Error::Unsupported { operation: "wait", reason }))
                if reason == "native waits require a pending copy in the same region"));
    }

    #[test]
    fn test_lowering_record_copy_read() {
        let context = Context::new();
        for tma in [false, true] {
            copy_module(&context, tma, |lowering, block, source, destination| {
                let owner = ValueId::new(RegionId::new(0), AtomId::new(2));
                lowering.async_copy(block, source, destination, owner)?;

                // Projecting away a dimension cannot make an uncompleted copy visible.
                let transform =
                    ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Static(0) };
                let alias = lowering.apply_transform(block, destination, &transform, &[])?;
                let instruction = InstructionId::new(RegionId::new(0), 1);
                lowering.current_instruction = Some(instruction);
                lowering.record_copy_read(&alias)?;
                assert_eq!(
                    lowering.synchronization.as_ref().unwrap()[0].simulate(),
                    Err(SynchronizationError::PendingAccess {
                        thread: 0,
                        instruction,
                        value: destination.buffer.owner
                    }),
                );
                Ok(())
            })
            .unwrap();
        }
    }

    #[test]
    fn test_lowering_async_copy() {
        let context = Context::new();
        let module = copy_module(&context, false, |lowering, block, source, destination| {
            lowering.async_copy(block, source, destination, ValueId::new(RegionId::new(0), AtomId::new(2)))?;
            assert_eq!(
                lowering.synchronization.as_ref().unwrap()[0].simulate(),
                Err(SynchronizationError::PendingExit { thread: 0, copies: 1 })
            );
            Ok(())
        })
        .unwrap();
        assert_eq!(module.verify(), Ok(true));

        let mut names = Vec::new();
        module.as_operation().unwrap().walk(WalkOrder::PreOrder, |operation| {
            if operation.name().as_str().unwrap().starts_with("nvgpu.") {
                names.push(operation.name().as_str().unwrap().to_owned());
            }
            WalkResult::Advance
        });
        assert_eq!(names, ["nvgpu.device_async_copy", "nvgpu.device_async_create_group"]);
    }

    #[test]
    fn test_lowering_async_copy_rejects_shared_source() {
        let context = Context::new();
        let result = copy_module(&context, false, |lowering, block, _, destination| {
            lowering
                .async_copy(block, destination, destination, ValueId::new(RegionId::new(0), AtomId::new(2)))
                .map(|_| ())
        });
        assert!(matches!(result, Err(Error::Unsupported { operation: ASYNC_COPY_OPERATION_NAME, reason })
            if reason == "native async copies require a global source and a shared destination"));
    }

    #[test]
    fn test_lowering_wait() {
        let context = Context::new();
        let module = copy_module(&context, false, |lowering, block, source, destination| {
            let token =
                lowering.async_copy(block, source, destination, ValueId::new(RegionId::new(0), AtomId::new(2)))?;
            lowering.current_instruction = Some(InstructionId::new(RegionId::new(0), 1));
            lowering.wait(block, token)?;
            assert_eq!(lowering.synchronization.as_ref().unwrap()[0].simulate().unwrap().len(), 99);
            Ok(())
        })
        .unwrap();
        assert_eq!(module.verify(), Ok(true));

        let mut names = Vec::new();
        module.as_operation().unwrap().walk(WalkOrder::PreOrder, |operation| {
            if operation.name().as_str().unwrap().starts_with("nvgpu.")
                || operation.name().as_str() == Ok("gpu.barrier")
            {
                names.push(operation.name().as_str().unwrap().to_owned());
            }
            WalkResult::Advance
        });
        assert_eq!(
            names,
            ["nvgpu.device_async_copy", "nvgpu.device_async_create_group", "nvgpu.device_async_wait", "gpu.barrier"],
        );
    }

    #[test]
    fn test_lowering_wait_tma() {
        let context = Context::new();
        let module = copy_module(&context, true, |lowering, block, source, destination| {
            let token =
                lowering.async_copy(block, source, destination, ValueId::new(RegionId::new(0), AtomId::new(2)))?;
            lowering.current_instruction = Some(InstructionId::new(RegionId::new(0), 1));
            lowering.wait(block, token)?;
            assert!(lowering.synchronization.as_ref().unwrap()[0].simulate().is_ok());
            Ok(())
        })
        .unwrap();
        assert_eq!(module.verify(), Ok(true));

        let mut names = Vec::new();
        module.as_operation().unwrap().walk(WalkOrder::PreOrder, |operation| {
            let name = operation.name().as_str().unwrap().to_owned();
            if name.starts_with("nvvm.") || name == "gpu.barrier" {
                names.push(name);
            }
            WalkResult::Advance
        });
        assert_eq!(
            names,
            [
                "nvvm.mbarrier.init",
                "nvvm.fence.mbarrier.init",
                "nvvm.fence.proxy",
                "gpu.barrier",
                "nvvm.mbarrier.arrive.expect_tx",
                "nvvm.cp.async.bulk.tensor.shared.cluster.global",
                "nvvm.mbarrier.try_wait.parity",
                "gpu.barrier",
                "nvvm.mbarrier.inval",
                "gpu.barrier",
            ],
        );

        module::tests::assert_deserializes(&module::serialize(&module).unwrap());
    }

    #[test]
    fn test_lowering_wait_tma_out_of_order() {
        /// Consume the second tile while the first copy still owns its destination.
        #[kernel(crate = "ryft_kernels")]
        fn overlap(
            #[input(data_type = F32, rank = 1)] x: &Array,
            #[input(data_type = F32, rank = 1)] y: &Array,
            #[output(data_type = F32, shape = [4])] output: &mut Array,
        ) {
            let left = scratch_aligned::<f32>([4], 16);
            let right = scratch_aligned::<f32>([4], 16);
            let first = x.copy_to(left);
            let second = y.copy_to(right);
            second.wait();
            let snapshot = right.load();
            first.wait();
            output.store(snapshot + left.load());
        }

        let vector = ArrayType::new_static(DataType::F32, [4]);
        let definition = overlap::definition(&vector, &vector).unwrap();
        let kernel = definition.verify().unwrap();
        let context = Context::new();
        let options = Options::default().with_tma(true);
        let (module, _, _, bytes) =
            module(&context, &kernel, &Target::new(9, 0).unwrap(), &options, &KernelSchedule::default()).unwrap();

        // Each tile rounds up to 128 bytes, plus up to 112 bytes of padding and a 16-byte barrier slot.
        // The two snapshots and their sum use one 16-byte slot each.
        assert_eq!(bytes, 2 * (128 + 112 + 16) + 3 * 16);
        let maps = context.llvm_array_type(context.signless_integer_type(8), 256).unwrap();
        let mut captures = 0;
        let mut barriers = Vec::new();
        let mut waits = Vec::new();
        module.as_operation().unwrap().walk(WalkOrder::PreOrder, |operation| {
            match operation.name().as_str().unwrap() {
                "llvm.load" if operation.result(0).unwrap().r#type().unwrap() == maps.as_ref() => captures += 1,
                "nvvm.cp.async.bulk.tensor.shared.cluster.global" => {
                    assert!(waits.is_empty());
                    barriers.push(operation.operand_value(3).unwrap());
                }
                "nvvm.mbarrier.try_wait.parity" => waits.push(operation.operand_value(0).unwrap()),
                _ => {}
            }
            WalkResult::Advance
        });
        assert_eq!(captures, 1);
        assert_eq!(barriers.len(), 2);
        assert_ne!(barriers[0], barriers[1]);
        assert_eq!(waits, [barriers[1], barriers[0]]);
        module::tests::assert_deserializes(&module::serialize(&module).unwrap());
    }
}
