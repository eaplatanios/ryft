//! Native copies between global and shared memory.
//!
//! For global loads the compiler checks that each source remains immutable until the copy completes and that each
//! destination owns an entire scratch allocation. Each thread commits ordinary transfers in issue order. Waiting
//! publishes a completed prefix of those groups to the block. Each explicit TMA transfer has its own descriptor
//! and transaction barrier.
//!
//! Contiguous loop tiles can share one transaction barrier per stage without a descriptor. A product pipeline can also
//! use this barrier for strided matrices, reusing a descriptor for each source across iterations. A bulk store drains
//! its group before the block can reuse the source or observe the destination.
//!
//! The compiler tracks the destination's storage owner to check reads through aliases. The portable verifier separately
//! enforces reservations through each token's lexical wait.

use std::collections::HashMap;

use ryft_core::{
    ArrayAddressing, ArrayIrOperation, ArrayIrType, ArrayReferenceTransform, ArrayReferenceTransformIndex,
    ArrayReferenceTransformPath, ArraySliceAxis, ArrayType, AtomId, DataType, InstructionId, Operation,
    ReferenceAccessMode, ReferenceRoot, ReferenceSource, ReferenceTransform, Typed, ValueId,
};
use ryft_kernels::{
    ASYNC_COPY_OPERATION_NAME, AsyncCopyOperation, Grid, KernelExtension, KernelOperation, KernelParameter,
    KernelParameterAccess, VerifiedKernel,
};
use ryft_mlir::dialects::arith::IntegerComparisonPredicate;
use ryft_mlir::dialects::{arith, llvm, memref, nvgpu, nvvm, scf};
use ryft_mlir::{Attribute, Block, DetachedBlock, TypeRef, UnknownLocationRef};

use crate::kernels::gpu::lowering::module::{TMA_DESCRIPTOR_BYTES, memref_type};
use crate::kernels::gpu::lowering::pipeline::{MATRIX_COLUMNS, MatrixCopy, Pipeline, PipelineLoad};
use crate::kernels::gpu::lowering::validation::{atom_use_counts, validate_array};
use crate::kernels::gpu::lowering::{
    Buffer, KernelValue, Lowered, Lowering, MatrixPlan, Participants, Reference, Storage, append, element_count,
    is_whole_reference_transforms, is_whole_slice, shape,
};
use crate::kernels::gpu::synchronization::SynchronizationEvent;
use crate::kernels::gpu::{Error, Options, Target};

/// One canonical completion token and the full global parameter from which its TMA descriptor is built.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct TmaCopyPlan {
    /// Canonical copy result that also owns the shared barrier storage.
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

impl<'c, 't> Lowering<'c, 't> {
    /// Records each participating thread's reference read or matrix packing read of copied scratch. The complete
    /// destination remains reserved even for aliases and dynamic selections. Deferred tile views and additive updates
    /// rely on the portable verifier's reservation checks.
    pub(super) fn record_copy_read(&mut self, reference: &Reference<'c, 't>) -> Result<(), Error> {
        if !self.copy_destinations.contains(&reference.buffer.owner) {
            return Ok(());
        }

        self.record_tile_read(&reference.buffer, element_count(&reference.shape))
    }

    /// Reserves the whole copied tile for the threads participating in a read of `count` elements.
    fn record_tile_read(&mut self, tile: &Buffer<'c, 't>, count: usize) -> Result<(), Error> {
        let axes = shape(&tile.r#type)?.into_iter().map(|size| ArraySliceAxis::new(0, size, 1)).collect();
        let event = SynchronizationEvent::Access {
            value: tile.owner,
            transform: ArrayReferenceTransform::Slice { axes },
            mode: ReferenceAccessMode::Read,
        };

        let readers = if self.specialized { 128 } else { self.synchronization[0].participants().get() };
        if count >= readers as usize {
            return self.record_uniform_synchronization(event);
        }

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

        let Some(ArrayReferenceTransform::Slice { axes: from }) = source.static_transform.as_ref() else {
            return Err(copy_error("native async copies require a verified source selection"));
        };

        let Some(ArrayReferenceTransform::Slice { axes: to }) = destination.static_transform.as_ref() else {
            return Err(copy_error("native async copies require a static scratch destination"));
        };

        self.copy_destinations.insert(destination.buffer.owner);

        if let Some(descriptor) = self.tma_descriptors.get(&token).copied() {
            return self.tma_copy(block, source, destination, token, descriptor);
        }

        // XLA buffers start on 16-byte boundaries. Tensor memory type inference requires `K` divisible by 16 and
        // `N` a power of two of at least 32. With eight elements per sector, a row stride divisible by eight thus
        // keeps every complete matrix tile aligned across programs.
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

        self.copy_vectors(block, source, destination, width, matrix_producers)?;

        if !count.is_multiple_of(width) {
            // Do not round the physical read up to another pair. The same publication barrier that follows the wait
            // makes this disjoint scalar write visible to all consumers.
            for (owner, transform, mode) in [
                (source.buffer.owner, copy_element(count - 1, from, 1), ReferenceAccessMode::Read),
                (destination.buffer.owner, copy_element(count - 1, to, 1), ReferenceAccessMode::Write),
            ] {
                self.record_synchronization(None, 0, SynchronizationEvent::Access { value: owner, transform, mode })?;
            }

            self.with_participants(block, Participants::FirstThread, |lowering, body| {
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

        // Commit outside the strided loop, including on threads with no copies. PTX `commit_group` captures every
        // preceding uncommitted transfer in the issuing thread.
        self.record_uniform_synchronization(SynchronizationEvent::CommitGroup)?;
        let group = append(block, nvgpu::device_async_create_group(&[], self.location)?)?;
        self.copy_groups.push((token, group));

        Ok(CopyToken::Group(token))
    }

    /// Issues the aligned part of a transfer. The caller chooses which transfers to commit as a group.
    fn copy_vectors(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        source: &Reference<'c, 't>,
        destination: &Reference<'c, 't>,
        width: usize,
        producers: Option<u32>,
    ) -> Result<(), Error> {
        let Some(ArrayReferenceTransform::Slice { axes: from }) = source.static_transform.as_ref() else {
            unreachable!()
        };
        let Some(ArrayReferenceTransform::Slice { axes: to }) = destination.static_transform.as_ref() else {
            unreachable!()
        };

        let transfers = element_count(&source.shape) / width;
        let participants = self.synchronization[0].participants().get();
        let producers = if self.specialized { 32 } else { producers.unwrap_or(participants) };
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
                        IntegerComparisonPredicate::UnsignedGreaterThanOrEqual,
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

        Ok(())
    }

    /// The first lane of the producer warp owns all transaction barriers for this loop.
    pub(super) fn copy_issuer(&self) -> u32 {
        if self.specialized { self.synchronization[0].participants().get() - 32 } else { 0 }
    }

    /// Selects the same transfer mechanism throughout a loop, including its warmup and final drain.
    fn bulk_transfer(&self, pipeline: &Pipeline) -> Option<(KernelValue<'c, 't>, usize)> {
        Some((self.pipeline_barriers?, pipeline.bulk_bytes(self.synchronization[0].participants().get())?))
    }

    /// Returns the address of one element in a contiguous global parameter or shared barrier array.
    pub(super) fn element_pointer(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        buffer: KernelValue<'c, 't>,
        index: KernelValue<'c, 't>,
        bytes: usize,
        space: u32,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let base = append(block, memref::extract_aligned_pointer_as_index(buffer, self.location)?)?;
        let width = self.index(block, bytes)?;
        let offset = append(block, arith::muli(index, width, self.location)?)?;
        let address = append(block, arith::addi(base, offset, self.location)?)?;
        let address =
            append(block, arith::index_castui(address, self.mlir_context.signless_integer_type(64), self.location)?)?;
        append(block, llvm::inttoptr(address, self.mlir_context.llvm_pointer_type(space)?, self.location)?)
    }

    /// Initializes all transaction barriers for the ring before the first bulk copy.
    pub(super) fn begin_pipeline(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        pipeline: &Pipeline,
    ) -> Result<(), Error> {
        let Some((barriers, _)) = self.bulk_transfer(pipeline) else { return Ok(()) };
        self.with_participants(block, Participants::CopyIssuer, |lowering, body| {
            let one = lowering.integer(body, 32, 1)?;
            for stage in 0..pipeline.stages() {
                let barrier = pipeline.barrier(stage);
                lowering.record_synchronization(
                    None,
                    lowering.copy_issuer(),
                    SynchronizationEvent::InitializeBarrier { barrier, arrival_count: 1 },
                )?;
                let index = lowering.index(body, pipeline.barrier_offset() + stage)?;
                let pointer = lowering.element_pointer(body, barriers, index, 8, 3)?;
                body.append_operation(nvvm::mbarrier_init(&[pointer, one], &[], &[], false, lowering.location)?)?;
            }
            body.append_operation(nvvm::fence_mbarrier_init(&[], &[], &[], false, lowering.location)?)?;
            Ok(())
        })?;
        self.fence_async_shared(block)?;
        self.barrier(block)
    }

    /// Guards each future iteration's address computation and transfers together. Empty ordinary groups keep the wait
    /// depth constant. A bulk transaction only starts for an iteration that will actually consume its tile.
    pub(super) fn issue_pipeline(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        pipeline: &Pipeline,
        carries: &[Lowered<'c, 't>],
        index: KernelValue<'c, 't>,
        upper: KernelValue<'c, 't>,
        distance: usize,
    ) -> Result<(), Error> {
        let distance_value = self.index(block, distance)?;
        let future = append(block, arith::addi(index, distance_value, self.location)?)?;
        let mut active =
            append(block, arith::cmpi(future, upper, IntegerComparisonPredicate::UnsignedLessThan, self.location)?)?;

        let mut issue = self.mlir_context.block::<TypeRef<'c, 't>, UnknownLocationRef<'c, 't>>(&[]);
        let barrier = if let Some((barriers, bytes)) = self.bulk_transfer(pipeline) {
            let issuer = self.index(block, self.copy_issuer() as usize)?;
            let elected =
                append(block, arith::cmpi(self.thread, issuer, IntegerComparisonPredicate::Equal, self.location)?)?;
            active = append(block, arith::andi(active, elected, self.location)?)?;

            // Only the steady-state issue can reuse a slot. The preceding block barrier retires the readers.
            // Order their shared loads before the asynchronous overwrite on the issuing thread.
            if distance + 1 == pipeline.stages() && pipeline.range().len() > pipeline.stages() {
                self.fence_async_shared(&mut issue)?;
            }

            let barrier = pipeline.barrier(distance);
            self.record_synchronization(
                None,
                self.copy_issuer(),
                SynchronizationEvent::ArriveExpectTransaction { barrier, bytes },
            )?;
            let stages = self.index(&mut issue, pipeline.stages())?;
            let pointer = self.pipeline_barrier(&mut issue, pipeline, barriers, future, stages)?;
            Some(pointer)
        } else {
            None
        };

        let rows = self.pipeline_rows(&mut issue, pipeline, |position| &carries[position], future)?;
        let mut addresses = Vec::new();
        for load in pipeline.loads() {
            let parent = self.current_instruction.replace(load.instruction());
            let source = carries[load.source()].reference();
            let dimensions = shape(load.tile())?;
            let tile = self.pipeline_slot(&mut issue, load, pipeline.stages(), future)?;
            let mut destination = self.reference(&mut issue, tile)?;

            // The source is immutable, so tile zero represents every verified address. Simulate one full ring with the
            // current tile at slot zero. Subsequent iterations rotate the same disjoint ranges.
            let transform = destination.static_transform.clone();
            let Some(ArrayReferenceTransform::Slice { axes }) = &mut destination.static_transform else {
                unreachable!()
            };
            axes[0] = ArraySliceAxis::new(distance * dimensions[0], dimensions[0], 1);

            let address = append(
                &mut issue,
                memref::extract_aligned_pointer_as_index(destination.buffer.memref(), self.location)?,
            )?;
            let word = self.mlir_context.signless_integer_type(32);
            let address = append(&mut issue, arith::index_castui(address, word, self.location)?)?;
            if barrier.is_some() {
                self.record_synchronization(
                    None,
                    self.copy_issuer(),
                    SynchronizationEvent::TmaCopy {
                        barrier: pipeline.barrier(distance),
                        source: (source.buffer.owner, transform.unwrap()),
                        destination: (destination.buffer.owner, destination.static_transform.unwrap()),
                    },
                )?;

                addresses.push(address);
            } else {
                let starts = self.pipeline_starts(&mut issue, load, |position| &carries[position], future, &rows)?;
                let valid = self.prepare_pipeline_load(&mut issue, load, source, &starts, address, false)?;
                let mut guarded =
                    valid.map(|_| self.mlir_context.block::<TypeRef<'c, 't>, UnknownLocationRef<'c, 't>>(&[]));
                let body = guarded.as_mut().unwrap_or(&mut issue);
                let mut source = self.window(body, source, &starts, &dimensions)?;
                source.static_transform = transform;
                self.copy_vectors(body, &source, &destination, load.width(), None)?;
                if let (Some(valid), Some(mut body)) = (valid, guarded) {
                    body.append_operation(scf::r#yield(&[], self.location)?)?;
                    issue.append_operation(scf::r#if(valid, &[], body.try_into()?, None, self.location)?)?;
                }
            }

            self.current_instruction = parent;
        }

        if let Some(barrier) = barrier {
            let carry = |position: usize| &carries[position];
            self.issue_bulk_copies(&mut issue, pipeline, carry, future, &rows, &addresses, barrier)?;
        }

        issue.append_operation(scf::r#yield(&[], self.location)?)?;
        block.append_operation(scf::r#if(active, &[], issue.try_into()?, None, self.location)?)?;

        if barrier.is_none() {
            self.record_uniform_synchronization(SynchronizationEvent::CommitGroup)?;
            block.append_operation(nvvm::cp_async_commit_group(&[], &[], &[], false, self.location)?)?;
        }

        Ok(())
    }

    /// Waits for the current tile and publishes it to all readers. A final wait drains the loop's remaining groups.
    pub(super) fn wait_pipeline(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        pipeline: &Pipeline,
        current: Option<KernelValue<'c, 't>>,
    ) -> Result<(), Error> {
        if let Some((barriers, _)) = self.bulk_transfer(pipeline) {
            return self.wait_bulk(block, pipeline, barriers, current);
        }

        let remaining = if current.is_some() { pipeline.stages() - 1 } else { 0 };
        self.wait_pipeline_groups(block, remaining)
    }

    /// Publishes completed tiles while retaining at most `remaining` groups in the per-thread copy queue.
    pub(super) fn wait_pipeline_groups(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        remaining: usize,
    ) -> Result<(), Error> {
        let depth = self.mlir_context.integer_attribute(self.mlir_context.signless_integer_type(32), remaining as i64);
        self.record_uniform_synchronization(SynchronizationEvent::WaitGroup { remaining })?;
        block.append_operation(nvvm::cp_async_wait_group(&[], &[], &[("n", depth.as_ref())], false, self.location)?)?;
        self.pipeline_groups = remaining;
        self.barrier(block)
    }

    /// One phase covers a full rotation, including when the loop starts at a non-zero index.
    fn wait_bulk(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        pipeline: &Pipeline,
        barriers: KernelValue<'c, 't>,
        current: Option<KernelValue<'c, 't>>,
    ) -> Result<(), Error> {
        // Replay includes one full ring but only the first consumer. Retire the other simulated slots at loop exit. On
        // the device each iteration waits for its own transfers.
        for stage in if current.is_some() { 0..1 } else { 1..pipeline.stages() } {
            let barrier = pipeline.barrier(stage);
            self.record_synchronization(
                None,
                self.copy_issuer(),
                SynchronizationEvent::WaitBarrier { barrier, generation: 0 },
            )?;
        }

        if let Some(index) = current {
            self.with_participants(block, Participants::CopyIssuer, |lowering, body| {
                let stages = lowering.index(body, pipeline.stages())?;
                let barrier = lowering.pipeline_barrier(body, pipeline, barriers, index, stages)?;
                let start = lowering.index(body, pipeline.range().start)?;
                let relative = append(body, arith::subi(index, start, lowering.location)?)?;
                let rotation = append(body, arith::divui(relative, stages, lowering.location)?)?;
                let one = lowering.index(body, 1)?;
                let phase = append(body, arith::andi(rotation, one, lowering.location)?)?;
                let phase = append(
                    body,
                    arith::index_castui(phase, lowering.mlir_context.signless_integer_type(32), lowering.location)?,
                )?;
                lowering.await_transfer(body, barrier, phase)
            })?;
        } else {
            self.barrier(block)?;
            self.with_participants(block, Participants::CopyIssuer, |lowering, body| {
                for stage in 0..pipeline.stages() {
                    let barrier = pipeline.barrier(stage);
                    lowering.record_synchronization(
                        None,
                        lowering.copy_issuer(),
                        SynchronizationEvent::InvalidateBarrier { barrier },
                    )?;
                    let index = lowering.index(body, pipeline.barrier_offset() + stage)?;
                    let pointer = lowering.element_pointer(body, barriers, index, 8, 3)?;
                    body.append_operation(nvvm::mbarrier_inval(&[pointer], &[], &[], false, lowering.location)?)?;
                }
                Ok(())
            })?;
        }

        self.barrier(block)
    }

    /// Rotates within this loop's ring before skipping the slots still owned by enclosing loops.
    fn pipeline_barrier(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        pipeline: &Pipeline,
        barriers: KernelValue<'c, 't>,
        index: KernelValue<'c, 't>,
        stages: KernelValue<'c, 't>,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let mut slot = append(block, arith::remui(index, stages, self.location)?)?;
        if pipeline.barrier_offset() != 0 {
            let offset = self.index(block, pipeline.barrier_offset())?;
            slot = append(block, arith::addi(slot, offset, self.location)?)?;
        }
        self.element_pointer(block, barriers, slot, 8, 3)
    }

    /// Returns a typed view of a single tile in the shared byte buffer reserved for this load.
    fn pipeline_slot(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        load: &PipelineLoad,
        stages: usize,
        index: KernelValue<'c, 't>,
    ) -> Result<Buffer<'c, 't>, Error> {
        let owner = load.output();
        let ring = self.storage[&owner].memref();
        let count = self.index(block, stages)?;
        let slot = append(block, arith::remui(index, count, self.location)?)?;
        let bytes = self.index(block, load.bytes())?;
        let offset = append(block, arith::muli(slot, bytes, self.location)?)?;
        let (tile, _) = memref_type(self.mlir_context, load.tile(), true)?;
        let view = append(block, memref::view(ring, offset, &[], tile, self.location)?)?;
        Ok(Buffer { owner, storage: Storage::Shared(view), r#type: load.tile().clone() })
    }

    /// Binds the current tiles after all future copies have taken their addresses from the full rings. Each planned
    /// body has a single caller, so no other region needs those bindings.
    pub(super) fn pipeline_inputs(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        pipeline: &Pipeline,
        matrix: &MatrixPlan,
        index: KernelValue<'c, 't>,
    ) -> Result<(), Error> {
        for load in pipeline.loads() {
            let tile = self.pipeline_slot(block, load, pipeline.stages(), index)?;
            // A product reading packed cells records its own access on the issuing lane.
            if !matrix.tiles.values().any(|layout| layout.source() == tile.owner) {
                self.record_tile_read(&tile, tile.r#type.element_count()?.unwrap())?;
            }
            self.storage.insert(tile.owner, tile);
        }
        Ok(())
    }

    /// Orders each thread's shared memory accesses before the asynchronous proxy reads or reuses the tile.
    pub(super) fn fence_async_shared(&self, block: &mut DetachedBlock<'c, 't>) -> Result<(), Error> {
        block.append_operation(nvvm::fence_proxy(
            &[],
            &[],
            &[
                ("kind", self.mlir_context.nvvm_proxy_kind_attribute(nvvm::ProxyKind::AsyncShared)?.as_ref()),
                ("space", self.mlir_context.nvvm_shared_space_attribute(nvvm::SharedSpace::Cta)?.as_ref()),
            ],
            false,
            self.location,
        )?)?;
        Ok(())
    }

    /// Initializes a transaction barrier for the next issue. The first thread publishes the initialization. Every
    /// thread fences its own shared memory accesses before the rendezvous, including threads that will not issue
    /// the TMA or tensor memory instruction. This proxy ordering is an emission obligation outside the simulator.
    pub(super) fn initialize_barrier(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        barrier: KernelValue<'c, 't>,
    ) -> Result<(), Error> {
        self.with_participants(block, Participants::FirstThread, |lowering, body| {
            let one = lowering.integer(body, 32, 1)?;
            body.append_operation(nvvm::mbarrier_init(&[barrier, one], &[], &[], false, lowering.location)?)?;
            body.append_operation(nvvm::fence_mbarrier_init(&[], &[], &[], false, lowering.location)?)?;
            Ok(())
        })?;
        self.fence_async_shared(block)?;
        self.barrier(block)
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
        self.record_uniform_synchronization(SynchronizationEvent::WaitGroup { remaining })?;
        block.append_operation(nvgpu::device_async_wait(token, Some(remaining as i32), self.location)?)?;
        self.copy_groups.drain(..completed);
        Ok(())
    }

    /// Starts a transaction for the combined byte count of all transfers bound to this barrier.
    pub(super) fn expect_transfer(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        barrier: KernelValue<'c, 't>,
        bytes: KernelValue<'c, 't>,
    ) -> Result<(), Error> {
        let segments = self.mlir_context.dense_i32_array_attribute(&[1, 1, 0, 0])?;
        block.append_operation(nvvm::mbarrier_arrive_expect_tx(
            &[barrier, bytes],
            &[],
            &[("operandSegmentSizes", segments.as_ref())],
            false,
            self.location,
        )?)?;
        Ok(())
    }

    /// Copies one complete, contiguous input into the current slot. The caller guards the source address and includes
    /// the exact transfer size in the slot's transaction count.
    pub(super) fn bulk_copy(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        source: &Reference<'c, 't>,
        destination: KernelValue<'c, 't>,
        barrier: KernelValue<'c, 't>,
        bytes: usize,
    ) -> Result<(), Error> {
        let bytes = self.integer(block, 32, bytes as u64)?;
        let element_bytes = source.buffer.r#type.data_type().bit_width() / 8;
        let source = self.element_pointer(block, source.buffer.memref(), source.offset, element_bytes, 1)?;
        let segments = self.mlir_context.dense_i32_array_attribute(&[1, 1, 1, 1, 0, 0])?;
        block.append_operation(nvvm::cp_async_bulk_shared_cluster_global(
            &[destination, source, barrier, bytes],
            &[],
            &[("operandSegmentSizes", segments.as_ref())],
            false,
            self.location,
        )?)?;
        Ok(())
    }

    /// Publishes a materialized tile to the asynchronous proxy. The issuer waits for the global write before the
    /// block can reuse the source or start another iteration.
    pub(super) fn bulk_store(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        source: &Buffer<'c, 't>,
        destination: &Reference<'c, 't>,
        bytes: usize,
    ) -> Result<(), Error> {
        self.fence_async_shared(block)?;
        self.barrier(block)?;
        if self.copy_destinations.contains(&source.owner) {
            self.record_tile_read(source, 1)?;
        }

        self.with_participants(block, Participants::FirstThread, |lowering, body| {
            let element_bytes = ArrayAddressing::element_byte_width_for_data_type(source.r#type.data_type());
            let output =
                lowering.element_pointer(body, destination.buffer.memref(), destination.offset, element_bytes, 1)?;
            let input = lowering.shared_pointer(body, source.memref())?;
            let size = lowering.integer(body, 32, bytes as u64)?;
            let segments = lowering.mlir_context.dense_i32_array_attribute(&[1, 1, 1, 0, 0])?;
            body.append_operation(nvvm::cp_async_bulk_global_shared_cta(
                &[output, input, size],
                &[],
                &[("operandSegmentSizes", segments.as_ref())],
                false,
                lowering.location,
            )?)?;
            body.append_operation(nvvm::cp_async_bulk_commit_group(&[], &[], &[], false, lowering.location)?)?;
            let zero = lowering.mlir_context.integer_attribute(lowering.mlir_context.signless_integer_type(32), 0);
            body.append_operation(nvvm::cp_async_bulk_wait_group(
                &[],
                &[],
                &[("group", zero.as_ref())],
                false,
                lowering.location,
            )?)?;
            Ok(())
        })?;
        self.barrier(block)
    }

    /// Waits for the given phase of the transaction barrier. The suspend hint bounds one try and the loop retries
    /// until completion.
    pub(super) fn await_transfer(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        barrier: KernelValue<'c, 't>,
        phase: KernelValue<'c, 't>,
    ) -> Result<(), Error> {
        let ticks = self.integer(block, 32, 10_000_000)?;
        block.append_operation(nvvm::mbarrier_try_wait_parity(
            &[barrier, phase, ticks],
            &[],
            &[],
            false,
            self.location,
        )?)?;
        Ok(())
    }

    /// Issues a TMA transfer of the full window. The first thread owns the transaction barrier.
    fn tma_copy(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        source: &Reference<'c, 't>,
        destination: &Reference<'c, 't>,
        owner: ValueId,
        descriptor: KernelValue<'c, 't>,
    ) -> Result<CopyToken<'c, 't>, Error> {
        let bytes = ArrayAddressing::new(source.buffer.r#type.clone())?.storage_byte_len();
        let barrier = self.shared_pointer(block, self.storage[&owner].memref())?;
        let destination_pointer = self.shared_pointer(block, destination.buffer.memref())?;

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

        self.with_participants(block, Participants::FirstThread, |lowering, body| {
            let bytes = lowering.integer(body, 32, bytes as u64)?;
            lowering.expect_transfer(body, barrier, bytes)?;
            let zero = lowering.integer(body, 32, 0)?;
            let coordinates = vec![zero; source.shape.len()];
            lowering.issue_tma(body, descriptor, &coordinates, destination_pointer, barrier)
        })?;

        Ok(CopyToken::Tma { barrier, owner })
    }

    /// Issues a matrix window against the product pipeline's existing barrier. TMA coordinates start with the
    /// innermost dimension. Every window begins on the first element of a 64-column group.
    pub(super) fn copy_matrix(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        matrix: MatrixCopy,
        starts: &[KernelValue<'c, 't>],
        destination: KernelValue<'c, 't>,
        barrier: KernelValue<'c, 't>,
    ) -> Result<(), Error> {
        let width = self.index(block, MATRIX_COLUMNS)?;
        let group = append(block, arith::divui(starts[1], width, self.location)?)?;
        let word = self.mlir_context.signless_integer_type(32);
        let coordinates = [
            self.integer(block, 32, 0)?,
            append(block, arith::index_castui(starts[0], word, self.location)?)?,
            append(block, arith::index_castui(group, word, self.location)?)?,
        ];
        self.issue_tma(block, self.tma_descriptors[&matrix.input()], &coordinates, destination, barrier)
    }

    /// Transfers one tensor map window after its issuer has charged the expected bytes to the barrier.
    fn issue_tma(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        descriptor: KernelValue<'c, 't>,
        coordinates: &[KernelValue<'c, 't>],
        destination: KernelValue<'c, 't>,
        barrier: KernelValue<'c, 't>,
    ) -> Result<(), Error> {
        let destination =
            append(block, llvm::addrspacecast(destination, self.mlir_context.llvm_pointer_type(7)?, self.location)?)?;
        let mut operands = vec![destination, descriptor];
        operands.extend_from_slice(coordinates);
        operands.push(barrier);
        let segments = self.mlir_context.dense_i32_array_attribute(&[1, 1, coordinates.len() as i32, 1, 0, 0, 0, 0])?;
        block.append_operation(nvvm::cp_async_bulk_tensor_shared_cluster_global(
            &operands,
            &[],
            &[("operandSegmentSizes", segments.as_ref())],
            false,
            self.location,
        )?)?;
        Ok(())
    }

    /// Acquires only the selected TMA completion, publishes its writes, and retires its auxiliary barrier.
    fn wait_tma(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        barrier: KernelValue<'c, 't>,
        owner: ValueId,
    ) -> Result<(), Error> {
        self.record_synchronization(None, 0, SynchronizationEvent::WaitBarrier { barrier: owner, generation: 0 })?;
        self.with_participants(block, Participants::FirstThread, |lowering, body| {
            let phase = lowering.integer(body, 32, 0)?;
            lowering.await_transfer(body, barrier, phase)
        })?;
        self.barrier(block)?;
        self.record_synchronization(None, 0, SynchronizationEvent::InvalidateBarrier { barrier: owner })?;
        self.with_participants(block, Participants::FirstThread, |lowering, body| {
            body.append_operation(nvvm::mbarrier_inval(&[barrier], &[], &[], false, lowering.location)?)?;
            Ok(())
        })?;
        self.barrier(block)
    }
}

/// Validates a copy from a read-only parameter to a private scratch allocation. Only loop bodies may select a source
/// tile dynamically.
pub(super) fn validate_copy<Extension: KernelExtension>(
    kernel: &VerifiedKernel<'_, Extension>,
    id: InstructionId,
    operation: &AsyncCopyOperation,
    target: &Target,
    options: &Options,
) -> Result<(), Error> {
    let definition = kernel.definition();
    let body = definition.body();
    let region = body.region(id.region())?;
    let inputs = region.instructions()[id.index()].inputs();
    let analysis = definition.references().analysis().analysis();

    // Aliases and forwarded outputs can have the same root. Only the original allocation in this region owns
    // the complete buffer and has an independent lifetime for the pending transfer.
    let scratch = matches!(
        analysis.root_of(ValueId::new(id.region(), inputs[1])),
        Some(ReferenceRoot::Allocation { instruction, output_index })
            if instruction.region() == id.region()
                && region.instructions()[instruction.index()].outputs()[output_index] == inputs[1]
                && matches!(region.instructions()[instruction.index()].operation(), KernelOperation::Scratch(_)),
    );

    if id.region() != body.entry_region_ref().id() {
        if !scratch || !operation.destination_transforms().is_empty() {
            return Err(copy_error("loop copies require a whole scratch allocation in the body"));
        }
        return validate_loop_copy(kernel, id, operation, target, options);
    }

    // Static indexing can remove singleton axes without changing the physical transfer. A TMA descriptor
    // retains the full rank of its source parameter.
    let whole = |input: AtomId, transforms: &[ArrayReferenceTransform]| {
        matches!(region.atoms()[input.index()].r#type().as_ref(), ArrayIrType::Reference(reference)
            if reference.referent().static_shape().is_some_and(|shape|
                is_whole_reference_transforms(transforms, shape.dimensions())))
    };
    if !whole(inputs[1], operation.destination_transforms())
        || options.tma() && !whole(inputs[0], operation.source_transforms())
    {
        return Err(copy_error("native async copies require whole scratch destinations and whole TMA sources"));
    }

    let call = definition.operation();
    let source = analysis.root_of(ValueId::new(id.region(), inputs[0]));
    let parameter = if scratch
        && let Some(ReferenceRoot::RegionInput { region: owner, input_index }) = source
        && owner == id.region()
        && region.input_ids()[input_index] == inputs[0]
        && let Some(parameter) = call.parameters().get(input_index)
        && parameter.access() == KernelParameterAccess::ReadOnly
    {
        parameter
    } else {
        return Err(copy_error("entry copies require a read-only global source and private scratch"));
    };

    if options.tma() {
        validate_source_window(parameter, operation.source_transforms(), call.grid())?;
        Ok(())
    } else {
        validate_copy_source(parameter, operation.source_transforms(), call.grid())
    }
}

/// Returns the byte length of an aligned, contiguous interval for a complete window. After the first varying axis
/// the tile must cover every physical dimension. Whole tiles along that axis keep all leading strides aligned.
pub(super) fn contiguous_tile_bytes(parameter: &KernelParameter) -> Option<usize> {
    let block = parameter.mapping().block_shape();
    let array = parameter.r#type();
    let shape = array.static_shape()?;
    let first = block.iter().position(|&extent| extent > 1)?;
    if array.data_type() == DataType::Boolean
        || block[first + 1..] != shape.dimensions()[first + 1..]
        || !shape.dimensions()[first].is_multiple_of(block[first])
    {
        return None;
    }

    let size = ArrayAddressing::element_byte_width_for_data_type(array.data_type());
    let bytes = element_count(block) * size;
    bytes.is_multiple_of(16).then_some(bytes)
}

/// A single issuer can publish a complete output tile. Clustered writes keep their leader predicate.
pub(super) fn plan_bulk_stores<Extension: KernelExtension>(
    kernel: &VerifiedKernel<'_, Extension>,
    target: &Target,
) -> HashMap<InstructionId, usize> {
    // Below 32 KiB the proxy fence and group wait offset the savings from replacing the per-thread stores.
    const MINIMUM_BYTES: usize = 32 * 1024;

    let mut stores = HashMap::new();
    if target.blocks_per_cluster() != 1 || target.maximum_shared_memory_bytes() < MINIMUM_BYTES {
        return stores;
    }

    // A write-only parameter can still be read after initialization. The shared proxy fence does not order
    // ordinary accesses to the global destination, so the store must be its only use.
    let entry = kernel.definition().body().entry_region_ref();
    let call = kernel.definition().operation();
    let uses = atom_use_counts(entry);
    for (index, instruction) in entry.instructions().iter().enumerate() {
        if let KernelOperation::Portable(ArrayIrOperation::ReferenceWrite(write)) = instruction.operation()
            && uses[instruction.inputs()[0].index()] == 1
            && let Some(position) = entry.input_ids().iter().position(|&input| input == instruction.inputs()[0])
            && let Some(output) = call.parameters().get(position)
            && output.access() == KernelParameterAccess::WriteOnly
            && output
                .mapping()
                .has_complete_tiles(call.grid(), output.r#type().static_shape().unwrap().dimensions())
            && let Some(bytes) = contiguous_tile_bytes(output)
            && bytes >= MINIMUM_BYTES
            && is_whole_reference_transforms(write.transforms(), output.mapping().block_shape())
        {
            stores.insert(InstructionId::new(entry.id(), index), bytes);
        }
    }
    stores
}

/// Each flat memref contains two pointers, an offset, a size and a stride. Subtracting whole descriptors from
/// the argument budget leaves a multiple of 64 bytes, so it also covers padding up to the descriptor alignment.
pub(super) fn descriptor_capacity(buffer_count: usize) -> usize {
    4096usize.saturating_sub(buffer_count.saturating_mul(40)) / TMA_DESCRIPTOR_BYTES
}

/// Plans one descriptor per admitted TMA transfer, in issue order. [`validate_copy`] has already established that
/// each copy directly names a read-only entry parameter and an entire scratch allocation.
pub(super) fn plan_tma_copies<Extension: KernelExtension>(
    kernel: &VerifiedKernel<'_, Extension>,
    buffer_count: usize,
) -> Result<Vec<TmaCopyPlan>, Error> {
    let definition = kernel.definition();
    let entry = definition.body().entry_region_ref();
    let analysis = definition.references().analysis().analysis();

    let capacity = descriptor_capacity(buffer_count);
    let mut copies = Vec::new();
    for (index, instruction) in entry.instructions().iter().enumerate() {
        if !matches!(instruction.operation(), KernelOperation::AsyncCopy(_)) {
            continue;
        }

        let id = InstructionId::new(entry.id(), index);
        if copies.len() == capacity {
            let error =
                copy_error("kernel arguments with TMA descriptors exceed the conservative 4096-byte parameter limit");
            return Err(error.at_instruction(id, instruction.provenance()));
        }

        let source = analysis.root_of(ValueId::new(entry.id(), instruction.inputs()[0]));
        let Some(ReferenceRoot::RegionInput { input_index, .. }) = source else { unreachable!() };
        let parameter = &definition.operation().parameters()[input_index];
        let parameter_type = parameter.r#type();
        let shape = parameter_type.static_shape().unwrap();
        if parameter.mapping().block_shape() != shape.dimensions()
            || !parameter.mapping().tiling_axes().is_some_and(|axes| axes.iter().all(Option::is_none))
        {
            let error = copy_error("the TMA source must be a full read-only global reference parameter");
            return Err(error.at_instruction(id, instruction.provenance()));
        }

        validate_tma_type(&parameter_type).map_err(|error| error.at_instruction(id, instruction.provenance()))?;

        copies.push(TmaCopyPlan {
            token: ValueId::new(entry.id(), instruction.outputs()[0]),
            source_parameter: input_index,
            destination: ValueId::new(entry.id(), instruction.inputs()[1]),
        });
    }

    Ok(copies)
}

/// Validates an unswizzled TMA descriptor for the full source array before host initialization.
pub(super) fn validate_tma_type(r#type: &ArrayType) -> Result<(), Error> {
    let count = validate_array(r#type)?;
    let shape = r#type.static_shape().unwrap();
    if !(1..=5).contains(&shape.dimensions().len())
        || shape.dimensions().iter().any(|extent| !(1..=256).contains(extent))
    {
        return Err(copy_error("full TMA windows require rank 1 through 5 and extents 1 through 256"));
    }

    let bytes = match r#type.data_type() {
        DataType::F16 | DataType::BF16 => 2,
        DataType::I32 | DataType::U32 | DataType::F32 => 4,
        DataType::I64 | DataType::U64 | DataType::F64 => 8,
        _ => return Err(copy_error("a TMA copy requires 2-, 4-, or 8-byte scalar elements")),
    };

    // All outer byte strides are multiples of the dense row size. The transaction limit also bounds each
    // stride below the descriptor's 40-bit limit.
    if !(shape.dimensions().last().unwrap() * bytes).is_multiple_of(16) {
        return Err(copy_error("the innermost TMA window must span a multiple of 16 bytes"));
    }

    if count > ((1 << 20) - 1) / bytes {
        return Err(copy_error("the TMA transfer exceeds the transaction barrier byte count limit"));
    }

    Ok(())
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
    let reason = "native async copies require complete statically bounded source windows";
    let counts = mapping.tiling_counts(grid).ok_or_else(|| copy_error(reason))?;
    let shape = source.static_shape().ok_or_else(|| copy_error(reason))?;
    for (axis, selection) in axes.iter().enumerate() {
        if counts[axis] > 0
            && (counts[axis] - 1)
                .checked_mul(mapping.block_shape()[axis])
                .and_then(|offset| offset.checked_add(selection.start()))
                .and_then(|offset| offset.checked_add(selection.size()))
                .is_none_or(|limit| limit > shape.dimensions()[axis])
        {
            return Err(copy_error(reason));
        }
    }
    Ok((axes, counts))
}

/// Proves that a selected `F16` or `BF16` pair is adjacent and aligned in both arrays, including after translating the
/// source to any program in the grid. Checking stride parity avoids forming a potentially overflowing offset.
pub(super) fn validate_copy_source(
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
        _ => {
            return Err(copy_error(
                "native async copies require 4- or 8-byte elements or aligned `F16` or `BF16` pairs",
            ));
        }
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
        return Err(copy_error("each 16-bit copy row must start at a four-byte boundary in every program"));
    }

    Ok(())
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

/// Constructs an admission error for a native copy.
fn copy_error(reason: &str) -> Error {
    Error::Unsupported { operation: ASYNC_COPY_OPERATION_NAME, reason: reason.to_owned() }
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

/// Validates a loop copy from a dynamically selected tile. A complete mapped input and an unchanged reference
/// carry keep the clamped selection valid. Every issue and wait runs uniformly before the next iteration reuses
/// the local scratch allocation.
fn validate_loop_copy<Extension: KernelExtension>(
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

    // Atom numbers in this region can coincide with unrelated entry parameters. Resolve the actual binding,
    // rejecting shared bodies and any source other than a read-only entry parameter.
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
            KernelOperation::Portable(ArrayIrOperation::While(_)),
        )
        && let Some(ReferenceSource::Input { index }) = analysis.external_source(binding.root())
        && let Some(parameter) = definition.operation().parameters().get(index)
        && parameter.access() == KernelParameterAccess::ReadOnly
    {
        parameter
    } else {
        return Err(copy_error("loop copies require one direct loop body with a read-only global source"));
    };

    let transforms = operation.source_transforms();
    let leading = matches!(
        transforms.split_last(),
        Some((ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Dynamic }, prefix))
            if prefix.iter().all(|transform| matches!(
                transform,
                ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Static(_) },
            )),
    );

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
        || !matches!(
            region.atoms()[inputs[2].index()].r#type().as_ref(),
            ArrayIrType::Array(index) if index.data_type() == DataType::I64 && index.rank() == 0,
        )
    {
        return Err(copy_error(
            "loop copies need a leading dynamic `I64` index and full `F32`, `F16`, or `BF16` tiles",
        ));
    }

    // Prove alignment and bounds for every row the loop can select.
    validate_copy_source(parameter, &[], definition.operation().grid())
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

#[cfg(test)]
mod tests {
    use std::num::{NonZeroU32, NonZeroUsize};

    use pretty_assertions::assert_eq;

    use ryft_core::{Array, ArrayOperation, ConstantOperation, Context as CoreContext, ReferenceView, RegionId};
    use ryft_kernels::{
        BoundaryPolicy, GridAxis, KernelCallOperation, KernelCompiler, KernelCompilerConfiguration,
        KernelContextExtension, KernelDefinition, KernelInitializationError, KernelMemoryError, KernelSchedule,
        KernelSetting, MappingExpression, ParameterWindow, SCRATCH_OPERATION_NAME, ScratchOperation,
        WAIT_OPERATION_NAME, WaitOperation,
    };
    use ryft_macros::kernel;
    use ryft_mlir::{Context, Module, Operation, Type, Value};

    use crate::kernels::gpu::lowering::tests::{
        assert_serializes, integer_constant, lower_module, lowering, producer, rejection, render_module, tma_definition,
    };
    use crate::kernels::gpu::lowering::{Buffer, Plan, SharedMemory, module};
    use crate::kernels::gpu::synchronization::{CtaSynchronization, SynchronizationError};
    use crate::kernels::gpu::tests::{named_operations, operations};
    use crate::kernels::gpu::{Compiler, DEFAULT_SHARED_MEMORY_BYTES};

    use super::*;

    /// Creates a launch with a global source, shared destination and optional TMA descriptor.
    fn copy_module<'c, 't>(
        mlir_context: &'c Context<'t>,
        tma: bool,
        body: impl FnOnce(
            &mut Lowering<'c, 't>,
            &mut DetachedBlock<'c, 't>,
            &Reference<'c, 't>,
            &Reference<'c, 't>,
        ) -> Result<(), Error>,
    ) -> Result<Module<'c, 't>, Error> {
        let r#type = ArrayType::new_static(DataType::F32, [if tma { 128 } else { 3 }]);
        let mut buffers = vec![(r#type.clone(), if tma { 128 } else { 16 })];
        if tma {
            buffers.push((ArrayType::scalar(DataType::U64), 16));
        }

        module::build(
            mlir_context,
            &Target::new(9, 0)?,
            "copy",
            &[(0, r#type.clone())],
            &SharedMemory::new(buffers, DEFAULT_SHARED_MEMORY_BYTES)?,
            if tma { &[(0, None)] } else { &[] },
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

                let mut lowering = lowering(mlir_context, block.argument(3)?.as_ref(), block.argument(9)?.as_ref());
                lowering.synchronization = vec![synchronization];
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

    /// Copies a selected parameter into a local scratch array and waits for completion.
    fn copy_definition(source: KernelParameter, destination: ArrayType, copy: AsyncCopyOperation) -> KernelDefinition {
        let call = KernelCallOperation::new(Grid::empty(), vec![source]).unwrap();
        let scratch = ScratchOperation::new(destination, 16).unwrap();
        KernelDefinition::trace(call, |(references, _)| {
            let context = references[0].context();
            let destination = context.bind(scratch, vec![], &[])?.remove(0);
            let token = context.bind(copy, vec![], &[references[0].clone(), destination])?;
            context.bind(WaitOperation, vec![], &token)?;
            Ok(())
        })
        .unwrap()
    }

    /// Maps two programs to disjoint windows, allowing a partially masked final window.
    fn window_definition(extent: usize, access: KernelParameterAccess) -> KernelDefinition {
        let call = KernelCallOperation::from_windows(
            Grid::new(vec![GridAxis::parallel(2usize)]).unwrap(),
            vec![(
                ArrayType::new_static(DataType::F32, [extent]),
                access,
                ParameterWindow::BlockIndices {
                    block_shape: vec![4],
                    boundary: BoundaryPolicy::Masked,
                    indices: vec![MappingExpression::GridCoordinate(0)],
                },
            )],
            vec![],
        )
        .unwrap();
        KernelDefinition::trace(call, |(references, _)| {
            let context = references[0].context();
            let destination = context.scratch::<f32>([4], 16)?;
            let token = context.async_copy(&references[0], &destination)?;
            context.wait(&token)
        })
        .unwrap()
    }

    #[test]
    fn test_lowering_record_copy_read() {
        let mlir_context = Context::new();
        for tma in [false, true] {
            copy_module(&mlir_context, tma, |lowering, block, source, destination| {
                let owner = ValueId::new(RegionId::new(0), AtomId::new(2));
                lowering.issue_copy(block, source, destination, owner, None)?;

                // Projecting away a dimension cannot make an uncompleted copy visible.
                let transform =
                    ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Static(0) };
                let alias = lowering.apply_transform(block, destination, &transform, &[])?;
                let instruction = InstructionId::new(RegionId::new(0), 1);
                lowering.current_instruction = Some(instruction);
                lowering.record_copy_read(&alias)?;
                assert_eq!(
                    lowering.synchronization[0].simulate(),
                    Err(SynchronizationError::PendingAccess {
                        thread: 0,
                        instruction,
                        value: destination.buffer.owner,
                    }),
                );
                Ok(())
            })
            .unwrap();
        }
    }

    #[test]
    fn test_lowering_issue_copy() {
        let mlir_context = Context::new();
        let module = copy_module(&mlir_context, false, |lowering, block, source, destination| {
            lowering.issue_copy(block, source, destination, ValueId::new(RegionId::new(0), AtomId::new(2)), None)?;
            assert_eq!(
                lowering.synchronization[0].simulate(),
                Err(SynchronizationError::PendingExit {
                    instruction: InstructionId::new(RegionId::new(0), 0),
                    thread: 0,
                    copies: 1,
                }),
            );
            Ok(())
        })
        .unwrap();
        assert_eq!(module.verify(), Ok(true));

        let names = operations(&module)
            .into_iter()
            .map(|operation| operation.name().as_str().unwrap().to_owned())
            .filter(|name| name.starts_with("nvgpu."))
            .collect::<Vec<_>>();
        assert_eq!(names, ["nvgpu.device_async_copy", "nvgpu.device_async_create_group"]);
    }

    #[test]
    fn test_lowering_issue_copy_rejects_shared_source() {
        let mlir_context = Context::new();
        let result = copy_module(&mlir_context, false, |lowering, block, _, destination| {
            lowering
                .issue_copy(block, destination, destination, ValueId::new(RegionId::new(0), AtomId::new(2)), None)
                .map(|_| ())
        });
        assert!(matches!(
            result,
            Err(Error::Unsupported { operation: ASYNC_COPY_OPERATION_NAME, reason })
                if reason == "native async copies require a global source and a shared destination",
        ));
    }

    #[test]
    fn test_lowering_issue_copy_rejects_incompatible_destination() {
        let mlir_context = Context::new();
        let result = copy_module(&mlir_context, false, |lowering, block, source, destination| {
            let mut destination = destination.clone();
            destination.shape[0] -= 1;
            let token = ValueId::new(RegionId::new(0), AtomId::new(2));
            lowering.issue_copy(block, source, &destination, token, None)?;
            Ok(())
        });
        assert!(matches!(
            result,
            Err(Error::Unsupported { operation: ASYNC_COPY_OPERATION_NAME, reason })
                if reason == "native async copies require matching element counts and types",
        ));
    }

    #[test]
    fn test_lowering_issue_pipeline() {
        /// Each iteration consumes two contiguous tiles from a ring that wraps at a non-zero counter.
        #[kernel(crate = "ryft_kernels")]
        fn sum(
            #[input(data_type = F32, rank = 1)] source: &Array,
            #[output(data_type = F32, shape = [256])] output: &mut Array,
        ) {
            let tiles = source.tiles([256]).pad(0.0);
            let mut total = zeros::<f32>([256]);
            for index in 1..6 {
                total += tiles.load([index]) + tiles.load([index + 1]);
            }
            output.store(total);
        }

        let definition = sum::definition(&ArrayType::new_static(DataType::F32, [7 * 256])).unwrap();
        let kernel = definition.verify().unwrap();
        let mlir_context = Context::new();
        let target = Target::new(9, 0).unwrap();
        let options = Options::default();
        let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(3).unwrap());
        let (lowered, _, _, bytes) = module(&mlir_context, &kernel, &target, &options, &schedule).unwrap();
        let report = Compiler.report(&kernel, &target, &options, &schedule);
        let bulk = KernelSetting::Applied("cp.async.bulk".into());
        assert_eq!(report.settings().values().filter(|setting| **setting == bulk).count(), 2);

        // Each pair of transfers completes exactly one transaction. The wait advances phase on a full rotation.
        let mut barriers = Vec::new();
        let mut copies = Vec::new();
        let mut fences = Vec::new();
        for operation in operations(&lowered) {
            match operation.name().as_str().unwrap() {
                "nvvm.fence.proxy" => fences.push(copies.len()),
                "nvvm.mbarrier.arrive.expect_tx" => {
                    assert_eq!(integer_constant(operation.operand_value(1).unwrap()), 2048);
                    barriers.push(operation.operand_value(0).unwrap());
                }
                "nvvm.cp.async.bulk.shared.cluster.global" => {
                    assert_eq!(integer_constant(operation.operand_value(3).unwrap()), 1024);
                    copies.push(operation.operand_value(2).unwrap());
                }
                _ => {}
            }
        }
        let [first, second, third] = barriers.as_slice() else { panic!("expected three transactions") };
        assert_eq!(copies, [*first, *first, *second, *second, *third, *third]);

        // Fence once before warmup and again inside the loop before refilling a slot.
        assert_eq!(fences, [0, 4]);

        let [wait] = named_operations(&lowered, "nvvm.mbarrier.try_wait.parity");
        let phase = producer(producer(wait.operand_value(1).unwrap()).operand_value(0).unwrap());
        assert_eq!(phase.name().as_str(), Ok("arith.andi"));
        let rotation = producer(phase.operand_value(0).unwrap());
        assert_eq!(rotation.name().as_str(), Ok("arith.divui"));
        assert_eq!(integer_constant(rotation.operand_value(1).unwrap()), 3);
        let relative = producer(rotation.operand_value(0).unwrap());
        assert_eq!(relative.name().as_str(), Ok("arith.subi"));
        assert_eq!(integer_constant(relative.operand_value(1).unwrap()), 1);
        assert_serializes(&lowered);

        // The same ring still fits without barriers when the budget is one byte short.
        let smaller = schedule.with_maximum_scratch_bytes(bytes - 1);
        let ordinary = Compiler.report(&kernel, &target, &options, &smaller);
        assert_eq!(ordinary.effective_schedule().pipeline_stages(), report.effective_schedule().pipeline_stages());
        assert_ne!(
            Compiler.code_generation_key(&target, &options, &ordinary).unwrap(),
            Compiler.code_generation_key(&target, &options, &report).unwrap(),
        );

        let (fallback, _, _, _) = module(&mlir_context, &kernel, &target, &options, &smaller).unwrap();
        let [_, _, _] = named_operations(&fallback, "nvvm.cp.async.commit.group");
        let [] = named_operations(&fallback, "nvvm.mbarrier.init");
        assert_serializes(&fallback);
    }

    #[test]
    fn test_lowering_issue_pipeline_scaled_tiles() {
        let context = Context::new();
        let target = Target::new(10, 0).unwrap().with_maximum_shared_memory_bytes(96 * 1024).unwrap();
        let options = Options::default();
        let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(3).unwrap());
        for (elements, left, right, scales, blocks) in [
            (DataType::F8E4M3FN, [128, 32], [32, 256], DataType::F8E8M0FNU, 1),
            (DataType::F8E4M3FN, [128, 128], [128, 32], DataType::F8E8M0FNU, 4),
            (DataType::U8, [128, 64], [32, 64], DataType::F8E4M3FN, 8),
        ] {
            let channels = if elements == DataType::U8 { right[0] } else { right[1] };
            let tiles = [(elements, left), (elements, right), (scales, [128, blocks]), (scales, [channels, blocks])];
            let parameters = tiles
                .iter()
                .map(|&(data_type, [rows, columns])| {
                    let source = ArrayType::new_static(data_type, [3 * rows, columns]);
                    KernelParameter::whole_array(source, KernelParameterAccess::ReadOnly).unwrap()
                })
                .collect();
            let call = KernelCallOperation::new(Grid::empty(), parameters).unwrap();
            let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
                let context = references[0].context();
                context.for_loop(0..3, None, references.clone(), |index, state| {
                    let body = index.context();
                    let indices = [index.clone(), body.scalar::<i64>(0)?];
                    for (source, (_, shape)) in state.iter().zip(tiles) {
                        body.tile_load(source, shape, &indices, None::<u8>)?;
                    }
                    Ok(state)
                })?;
                Ok(())
            })
            .unwrap();
            let kernel = definition.verify().unwrap();

            // Each scale tile is a single aligned interval even though its rows are narrower than 16 bytes.
            let (bulk, _, _, bytes) = module(&context, &kernel, &target, &options, &schedule).unwrap();
            let copies = named_operations::<12>(&bulk, "nvvm.cp.async.bulk.shared.cluster.global");
            let sizes = copies.map(|copy| integer_constant(copy.operand_value(3).unwrap()));
            assert_eq!(sizes.as_slice(), tiles.map(|(_, [rows, columns])| (rows * columns) as i64).repeat(3));
            assert_serializes(&bulk);

            let schedule = schedule.with_maximum_scratch_bytes(bytes - 1);
            let (ordinary, _, _, _) = module(&context, &kernel, &target, &options, &schedule).unwrap();

            // A one-byte row has no ordinary transfer. Dropping the scale rings leaves room for the remaining
            // bulk transfers and their barriers.
            if blocks == 1 {
                let copies = named_operations::<6>(&ordinary, "nvvm.cp.async.bulk.shared.cluster.global");
                let sizes = copies.map(|copy| integer_constant(copy.operand_value(3).unwrap()));
                assert_eq!(sizes.as_slice(), [128 * 32, 32 * 256].repeat(3));
                assert_serializes(&ordinary);
                continue;
            }

            // Otherwise the element tiles still use full vectors, while each scale row occupies its own transfer.
            let copies = named_operations::<12>(&ordinary, "nvgpu.device_async_copy");
            let widths =
                copies.map(|copy| copy.integer_attribute(nvgpu::DST_ELEMENTS_ATTRIBUTE).unwrap().signless_value());
            assert_eq!(widths.as_slice(), [16, 16, blocks as i64, blocks as i64].repeat(3));
            let [_, _, _] = named_operations(&ordinary, "nvvm.cp.async.commit.group");
            assert_serializes(&ordinary);
        }
    }

    #[test]
    fn test_lowering_bulk_store() {
        /// Batching can place the same result in a contiguous row or an interleaved column.
        #[kernel(crate = "ryft_kernels")]
        fn copy<const PREFIX: usize>(
            #[input(data_type = F32, rank = 1)] input: &Array,
            #[output(data_type = F32, shape = [input.shape()[0]])] output: &mut Array,
        ) {
            #[specialize]
            if PREFIX > 0 {
                output.slice([0..PREFIX]).store(input.slice([0..PREFIX]).load());
            }
            output.store(input.load());
        }

        let context = Context::new();
        let input = ArrayType::new_static(DataType::F32, [8192]);
        let copy = copy::definition::<0>(&input).unwrap();
        let rows = copy.batched(2, &[Some(0), Some(0)], 10).unwrap();
        let columns = copy.batched(2, &[Some(0), Some(1)], 10).unwrap();
        let full = lower_module(&context, &rows);
        let mut sequence = Vec::new();
        for operation in operations(&full) {
            match operation.name().as_str().unwrap() {
                "gpu.barrier" => sequence.push("barrier"),
                "nvvm.fence.proxy" => sequence.push("fence"),
                "nvvm.cp.async.bulk.global.shared.cta" => {
                    assert_eq!(integer_constant(operation.operand_value(2).unwrap()), 32 * 1024);
                    sequence.push("store");
                }
                "nvvm.cp.async.bulk.commit.group" => sequence.push("commit"),
                "nvvm.cp.async.bulk.wait_group" => {
                    assert_eq!(operation.integer_attribute("group").unwrap().signless_value(), 0);
                    assert!(!operation.has_attribute("read"));
                    sequence.push("wait");
                }
                _ => {}
            }
        }
        assert_eq!(sequence, ["barrier", "fence", "barrier", "store", "commit", "wait", "barrier"]);
        assert_serializes(&full);

        let strided = lower_module(&context, &columns);
        let [] = named_operations(&strided, "nvvm.cp.async.bulk.global.shared.cta");
        let small = copy::definition::<0>(&ArrayType::new_static(DataType::F32, [4096])).unwrap();
        let [] = named_operations(&lower_module(&context, &small), "nvvm.cp.async.bulk.global.shared.cta");

        // An ordinary store through a subview must stay ordered with the following whole-window store.
        let mixed = copy::definition::<1>(&input).unwrap();
        let [] = named_operations(&lower_module(&context, &mixed), "nvvm.cp.async.bulk.global.shared.cta");
    }

    #[test]
    fn test_lowering_wait() {
        let mlir_context = Context::new();
        let module = copy_module(&mlir_context, false, |lowering, block, source, destination| {
            let token = lowering.issue_copy(
                block,
                source,
                destination,
                ValueId::new(RegionId::new(0), AtomId::new(2)),
                None,
            )?;
            lowering.current_instruction = Some(InstructionId::new(RegionId::new(0), 1));
            lowering.wait(block, token)?;

            // Three threads own a transfer each. All threads commit, wait and publish in the same order.
            let trace = lowering.synchronization[0].simulate().unwrap();
            for thread in 0..32 {
                let instructions = trace
                    .iter()
                    .filter(|(owner, _)| *owner == thread)
                    .map(|(_, instruction)| instruction.index())
                    .collect::<Vec<_>>();
                assert_eq!(instructions, if thread < 3 { &[0, 0, 1, 1][..] } else { &[0, 1, 1][..] });
            }
            Ok(())
        })
        .unwrap();
        assert_eq!(module.verify(), Ok(true));

        let names = operations(&module)
            .into_iter()
            .map(|operation| operation.name().as_str().unwrap().to_owned())
            .filter(|name| name.starts_with("nvgpu.") || name == "gpu.barrier")
            .collect::<Vec<_>>();
        assert_eq!(
            names,
            ["nvgpu.device_async_copy", "nvgpu.device_async_create_group", "nvgpu.device_async_wait", "gpu.barrier"],
        );
    }

    #[test]
    fn test_lowering_wait_out_of_order() {
        /// Waiting for the middle token also drains its predecessor. The last token remains outstanding.
        #[kernel(crate = "ryft_kernels")]
        fn copy_three(
            #[input(data_type = F32, rank = 1)] input: &Array,
            #[output(data_type = F32, shape = [4])] output: &mut Array,
        ) {
            let a = scratch_aligned::<f32>([4], 16);
            let b = scratch_aligned::<f32>([4], 16);
            let c = scratch_aligned::<f32>([4], 16);
            let first = input.copy_to(a);
            let second = input.copy_to(b);
            let third = input.copy_to(c);
            second.wait();
            first.wait();
            let sum = a.load() + b.load();
            third.wait();
            output.store(sum + c.load());
        }

        let definition = copy_three::definition(&ArrayType::new_static(DataType::F32, [4])).unwrap();
        let verified = definition.verify().unwrap();
        let mlir_context = Context::new();
        let schedule = KernelSchedule::default().with_buffering_depth(NonZeroUsize::new(3).unwrap());
        let (module, _, _, _) =
            module(&mlir_context, &verified, &Target::new(9, 0).unwrap(), &Options::default(), &schedule).unwrap();

        let mut waits = Vec::new();
        for operation in operations(&module) {
            if operation.name().as_str() == Ok("nvgpu.device_async_wait") {
                waits.push(operation.integer_attribute(nvgpu::NUM_GROUPS_ATTRIBUTE).unwrap().signless_value());
            }
        }
        assert_eq!(waits, [1, 0]);
        assert_serializes(&module);
    }

    #[test]
    fn test_lowering_wait_tma() {
        let mlir_context = Context::new();
        let module = copy_module(&mlir_context, true, |lowering, block, source, destination| {
            let token = lowering.issue_copy(
                block,
                source,
                destination,
                ValueId::new(RegionId::new(0), AtomId::new(2)),
                None,
            )?;
            lowering.current_instruction = Some(InstructionId::new(RegionId::new(0), 1));
            lowering.wait(block, token)?;
            lowering.synchronization[0].simulate().unwrap();
            Ok(())
        })
        .unwrap();

        let mut names = Vec::new();
        for operation in operations(&module) {
            let name = operation.name().as_str().unwrap().to_owned();
            if name == "nvvm.fence.proxy" {
                let kind = mlir_context.nvvm_proxy_kind_attribute(nvvm::ProxyKind::AsyncShared).unwrap();
                let space = mlir_context.nvvm_shared_space_attribute(nvvm::SharedSpace::Cta).unwrap();
                assert_eq!(operation.attribute("kind").unwrap(), Some(kind.as_ref()));
                assert_eq!(operation.attribute("space").unwrap(), Some(space.as_ref()));
                assert_eq!(operation.parent_operation().unwrap().unwrap().name().as_str(), Ok("gpu.launch"));
            }
            if name.starts_with("nvvm.") || name == "gpu.barrier" {
                names.push(name);
            }
        }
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

        assert_serializes(&module);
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
        let mlir_context = Context::new();
        let options = Options::default().with_tma(true);
        let (module, _, _, bytes) =
            module(&mlir_context, &kernel, &Target::new(9, 0).unwrap(), &options, &KernelSchedule::default()).unwrap();

        // The tiles start 128 bytes apart. The two barriers, two snapshots and sum
        // each start on a 16-byte boundary after the second tile.
        assert_eq!(bytes, 128 + 16 + 5 * 16);

        let maps = mlir_context.llvm_array_type(mlir_context.signless_integer_type(8), 256).unwrap();
        let mut captures = 0;
        let mut barriers = Vec::new();
        let mut waits = Vec::new();
        for operation in operations(&module) {
            match operation.name().as_str().unwrap() {
                "llvm.load" if operation.result(0).unwrap().r#type().unwrap() == maps.as_ref() => captures += 1,
                "nvvm.cp.async.bulk.tensor.shared.cluster.global" => {
                    assert!(waits.is_empty());
                    barriers.push(operation.operand_value(3).unwrap());
                }
                "nvvm.mbarrier.try_wait.parity" => waits.push(operation.operand_value(0).unwrap()),
                _ => {}
            }
        }
        assert_eq!(captures, 1);
        assert_eq!(barriers.len(), 2);
        assert_ne!(barriers[0], barriers[1]);
        assert_eq!(waits, [barriers[1], barriers[0]]);
        assert_serializes(&module);
    }

    #[test]
    fn test_validate_copy() {
        let complete = window_definition(8, KernelParameterAccess::ReadOnly);
        render_module(&complete);

        assert_eq!(
            rejection(&window_definition(8, KernelParameterAccess::ReadWrite)),
            (
                ASYNC_COPY_OPERATION_NAME,
                "entry copies require a read-only global source and private scratch".to_owned(),
            ),
        );

        // The last tile may be partially masked, but issuing an unmasked copy from it is invalid.
        let partial = window_definition(7, KernelParameterAccess::ReadOnly);
        assert!(matches!(
            partial.verify(),
            Err(KernelInitializationError::Memory(KernelMemoryError::UnmaskedWindowAccess {
                operation: ASYNC_COPY_OPERATION_NAME,
            })),
        ));

        // A mapped window is sufficient for ordinary copies. TMA still requires the entire source.
        let kernel = complete.verify().unwrap();
        let target = Target::new(12, 1).unwrap();
        let result = Plan::new(&kernel, &target, &Options::default().with_tma(true), &KernelSchedule::default());
        assert!(matches!(
            result.map_err(Error::into_cause),
            Err(Error::Unsupported { operation: ASYNC_COPY_OPERATION_NAME, reason })
                if reason == "the TMA source must be a full read-only global reference parameter",
        ));
    }

    #[test]
    fn test_validate_copy_rejects_global_destination() {
        let vector = ArrayType::new_static(DataType::F32, [4]);
        let source = KernelParameter::whole_array(vector.clone(), KernelParameterAccess::ReadOnly).unwrap();
        let destination = KernelParameter::whole_array(vector, KernelParameterAccess::WriteOnly).unwrap();
        let call = KernelCallOperation::new(Grid::empty(), vec![source, destination]).unwrap();
        let definition = KernelDefinition::trace(call, |(references, _)| {
            let context = references[0].context();
            let token = context.async_copy(&references[0], &references[1])?;
            context.wait(&token)
        })
        .unwrap();

        assert_eq!(
            rejection(&definition),
            (
                ASYNC_COPY_OPERATION_NAME,
                "entry copies require a read-only global source and private scratch".to_owned()
            ),
        );
    }

    #[test]
    fn test_validate_copy_selections() {
        let vector = ArrayType::new_static(DataType::F32, [2]);
        let longer = ArrayType::new_static(DataType::F32, [3]);
        let source = KernelParameter::whole_array(vector.clone(), KernelParameterAccess::ReadOnly).unwrap();
        let transforms = vec![ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(0, 2, 1)] }];
        let copy = AsyncCopyOperation::new()
            .with_source_transforms(transforms.clone())
            .with_destination_transforms(transforms);

        // Full identity projections leave both buffers and the generated transfer unchanged.
        let full = copy_definition(source.clone(), vector.clone(), copy.clone());
        let plain = copy_definition(source.clone(), vector.clone(), AsyncCopyOperation::new());
        assert_eq!(render_module(&full), render_module(&plain));

        // Selecting a prefix of the source is valid. The destination must cover the whole allocation.
        let prefix = copy_definition(
            KernelParameter::whole_array(longer.clone(), KernelParameterAccess::ReadOnly).unwrap(),
            vector,
            copy.clone(),
        );
        render_module(&prefix);
        let partial = copy_definition(source, longer, copy);
        assert_eq!(
            rejection(&partial),
            (
                ASYNC_COPY_OPERATION_NAME,
                "native async copies require whole scratch destinations and whole TMA sources".into(),
            ),
        );
    }

    #[test]
    fn test_validate_copy_indexed_sources() {
        let definition = |rows| {
            let source = KernelParameter::whole_array(
                ArrayType::new_static(DataType::F32, [rows, 4]),
                KernelParameterAccess::ReadOnly,
            )
            .unwrap();
            let copy = AsyncCopyOperation::new().with_source_transforms(vec![
                ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Static(0) },
                ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(0, 4, 1)] },
            ]);
            copy_definition(source, ArrayType::new_static(DataType::F32, [4]), copy)
        };

        // Dropping a singleton axis keeps all source elements and the rank of the TMA descriptor.
        let singleton = definition(1);
        render_module(&singleton);
        let kernel = singleton.verify().unwrap();
        let mlir_context = Context::new();
        let target = Target::new(9, 0).unwrap();
        let options = Options::default().with_tma(true);
        let schedule = KernelSchedule::default();
        let (lowered, _, _, _) = module(&mlir_context, &kernel, &target, &options, &schedule).unwrap();
        let [copy] = named_operations(&lowered, "nvvm.cp.async.bulk.tensor.shared.cluster.global");
        assert_eq!(copy.operand_count(), 5);
        assert_serializes(&lowered);

        // Selecting one of several rows still supports the ordinary copy, but excludes TMA.
        let partial = definition(2);
        render_module(&partial);
        let kernel = partial.verify().unwrap();
        assert!(matches!(
            Plan::new(&kernel, &target, &options, &schedule).map_err(Error::into_cause),
            Err(Error::Unsupported { operation: ASYNC_COPY_OPERATION_NAME, reason })
                if reason == "native async copies require whole scratch destinations and whole TMA sources",
        ));
    }

    #[test]
    fn test_validate_copy_rejects_byte_elements() {
        let bytes = ArrayType::new_static(DataType::U8, [4]);
        let source = KernelParameter::whole_array(bytes.clone(), KernelParameterAccess::ReadOnly).unwrap();
        let definition = copy_definition(source, bytes, AsyncCopyOperation::new());
        assert_eq!(
            rejection(&definition),
            (
                ASYNC_COPY_OPERATION_NAME,
                "native async copies require 4- or 8-byte elements or aligned `F16` or `BF16` pairs".into(),
            ),
        );
    }

    #[test]
    fn test_validate_copy_branch() {
        /// Copies a dynamically selected row in the second branch. This branch occupies the same region position as
        /// a loop body, but only a bounded loop can issue and drain copies uniformly.
        #[kernel(crate = "ryft_kernels")]
        fn branch(
            #[input(data_type = Boolean, rank = 0)] skip: &Array,
            #[input(data_type = I64, rank = 0)] row: &Array,
            #[input(data_type = F32, rank = 2)] source: &Array,
            #[inout(data_type = F32, rank = 1)] output: &mut Array,
        ) {
            if skip.load() {
                output.store(zeros::<f32>([4]));
            } else {
                let tile = scratch_aligned::<f32>([4], 16);
                let token = source.dynamic_index(0, row.load()).copy_to(tile);
                token.wait();
                output.store(tile.load());
            }
        }

        let definition = branch::definition(
            &ArrayType::scalar(DataType::Boolean),
            &ArrayType::scalar(DataType::I64),
            &ArrayType::new_static(DataType::F32, [4, 4]),
            &ArrayType::new_static(DataType::F32, [4]),
        )
        .unwrap();
        assert_eq!(
            rejection(&definition),
            (
                ASYNC_COPY_OPERATION_NAME,
                "loop copies require one direct loop body with a read-only global source".to_owned(),
            ),
        );
    }

    #[test]
    fn test_plan_tma_copies() {
        // One flat memref leaves space for 31 aligned descriptors. One additional descriptor would exceed 4 KiB.
        let fits = tma_definition(31);
        let kernel = fits.verify().unwrap();
        let copies = plan_tma_copies(&kernel, 1).unwrap();
        assert_eq!(copies.len(), 31);
        let entry = fits.body().entry_region_ref();
        for (index, copy) in copies.iter().enumerate() {
            let issue = &entry.instructions()[3 * index + 1];
            assert_eq!(copy.source_parameter(), 0);
            assert_eq!(copy.destination(), ValueId::new(entry.id(), issue.inputs()[1]));
            assert_eq!(copy.token(), ValueId::new(entry.id(), issue.outputs()[0]));
        }

        let exceeds = tma_definition(32);
        let kernel = exceeds.verify().unwrap();
        let error = plan_tma_copies(&kernel, 1).unwrap_err();
        let message = error.to_string();
        let Error::Instruction { location, source } = error else { panic!("expected a located rejection") };
        assert_eq!(location.instruction(), InstructionId::new(exceeds.body().entry_region_ref().id(), 3 * 31 + 1));
        assert!(matches!(
            *source,
            Error::Unsupported { operation: ASYNC_COPY_OPERATION_NAME, reason }
                if reason == "kernel arguments with TMA descriptors exceed the conservative 4096-byte parameter limit",
        ));

        let target = Target::new(12, 1).unwrap();
        let options = Options::default().with_tma(true);
        let report = Compiler.report(&kernel, &target, &options, &KernelSchedule::default());
        assert_eq!(report.settings()["tma"], KernelSetting::Rejected { requested: "TMA".into(), reason: message });
        assert_eq!(report.tuning_key(vec![1]), None);
    }

    #[test]
    fn test_validate_tma_type() {
        for data_type in [DataType::F16, DataType::BF16, DataType::F32, DataType::U64] {
            validate_tma_type(&ArrayType::new_static(data_type, [8, 16])).unwrap();
        }
        assert!(matches!(
            validate_tma_type(&ArrayType::new_static(DataType::U8, [16])),
            Err(Error::Unsupported { operation: ASYNC_COPY_OPERATION_NAME, reason })
                if reason == "a TMA copy requires 2-, 4-, or 8-byte scalar elements",
        ));
    }

    #[test]
    fn test_validate_tma_type_rejects_invalid_shape() {
        for shape in [vec![], vec![0], vec![260], vec![1, 1, 1, 1, 1, 4]] {
            assert!(matches!(
                validate_tma_type(&ArrayType::new_static(DataType::F32, shape)),
                Err(Error::Unsupported { operation: ASYNC_COPY_OPERATION_NAME, reason })
                    if reason == "full TMA windows require rank 1 through 5 and extents 1 through 256",
            ));
        }
    }

    #[test]
    fn test_validate_tma_type_rejects_misaligned_rows() {
        // The entire allocation is aligned, but the stride between rows is only eight bytes.
        assert!(matches!(
            validate_tma_type(&ArrayType::new_static(DataType::F32, [2, 2])),
            Err(Error::Unsupported { operation: ASYNC_COPY_OPERATION_NAME, reason })
                if reason == "the innermost TMA window must span a multiple of 16 bytes",
        ));
    }

    #[test]
    fn test_validate_tma_type_transaction_limit() {
        validate_tma_type(&ArrayType::new_static(DataType::F32, [4, 255, 256])).unwrap();
        assert!(matches!(
            validate_tma_type(&ArrayType::new_static(DataType::F32, [4, 256, 256])),
            Err(Error::Unsupported { operation: ASYNC_COPY_OPERATION_NAME, reason })
                if reason == "the TMA transfer exceeds the transaction barrier byte count limit",
        ));
    }

    #[test]
    fn test_validate_source_window() {
        let partial = window_definition(7, KernelParameterAccess::ReadOnly);
        let call = partial.operation();
        let parameter = &call.parameters()[0];

        // The final program has three valid elements. All programs may therefore select this prefix.
        let axes = vec![ArraySliceAxis::new(0, 3, 1)];
        let transforms = [ArrayReferenceTransform::Slice { axes: axes.clone() }];
        assert_eq!(validate_source_window(parameter, &transforms, call.grid()).unwrap(), (axes, vec![2]));
        assert!(matches!(
            validate_source_window(parameter, &[], call.grid()),
            Err(Error::Unsupported { operation: ASYNC_COPY_OPERATION_NAME, reason })
                if reason == "native async copies require complete statically bounded source windows",
        ));
    }

    #[test]
    fn test_validate_copy_source() {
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

        let rows = [0, 1, 2].map(|row| {
            [
                ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Static(0) },
                ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Static(row) },
            ]
        });
        let complete = source(3, 128);
        let parameter = &complete.parameters()[0];
        validate_copy_source(parameter, &rows[2], &grid).unwrap();
        validate_copy_source(parameter, &[], &grid).unwrap();

        let dynamic = ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Dynamic };
        assert!(matches!(
            validate_copy_source(parameter, &[dynamic], &grid),
            Err(Error::Unsupported { operation: ASYNC_COPY_OPERATION_NAME, reason })
                if reason == "native async copies require static source selections",
        ));

        // An even stride between programs permits a selected odd row length and scalar cleanup.
        let padded = source(2, 127);
        validate_copy_source(&padded.parameters()[0], &rows[0], &grid).unwrap();

        // Both the selected rows and the stride between programs must preserve pair alignment.
        let unaligned = source(3, 127);
        for result in [
            validate_copy_source(&unaligned.parameters()[0], &rows[0], &grid),
            validate_copy_source(&padded.parameters()[0], &rows[1], &grid),
            validate_copy_source(&padded.parameters()[0], &[], &grid),
        ] {
            assert!(matches!(
                result,
                Err(Error::Unsupported { operation: ASYNC_COPY_OPERATION_NAME, reason })
                    if reason == "each 16-bit copy row must start at a four-byte boundary in every program",
            ));
        }
    }

    #[test]
    fn test_validate_copy_source_cyclic() {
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
        validate_copy_source(&source(6, 128).parameters()[0], &[], &grid).unwrap();
        assert!(matches!(
            validate_copy_source(&source(5, 128).parameters()[0], &[], &grid),
            Err(Error::Unsupported { operation: ASYNC_COPY_OPERATION_NAME, reason })
                if reason == "native async copies require complete statically bounded source windows",
        ));
        assert!(matches!(
            validate_copy_source(&source(6, 127).parameters()[0], &[], &grid),
            Err(Error::Unsupported { operation: ASYNC_COPY_OPERATION_NAME, reason })
                if reason == "each 16-bit copy row must start at a four-byte boundary in every program",
        ));
    }

    #[test]
    fn test_validate_async_copies() {
        let copy: KernelOperation = KernelOperation::AsyncCopy(AsyncCopyOperation::new());
        let wait = KernelOperation::Wait(WaitOperation);
        let compute = KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Constant(
            ConstantOperation::new(Array::vector(vec![1i32]).unwrap()),
        )));

        let overlap = [&copy, &copy, &wait, &compute, &copy, &wait, &wait];
        validate_async_copies(overlap, true).unwrap();

        let three = [&copy, &copy, &copy, &wait, &wait, &wait];
        validate_async_copies(three, false).unwrap();
        assert!(matches!(
            validate_async_copies(three, true),
            Err((2, Error::Unsupported { operation: ASYNC_COPY_OPERATION_NAME, reason }))
                if reason == "at most two TMA copies may be pending",
        ));

        assert!(matches!(
            validate_async_copies([&copy], false),
            Err((0, Error::Unsupported { operation: ASYNC_COPY_OPERATION_NAME, reason }))
                if reason == "native async copies must be waited before region exit",
        ));
        assert!(matches!(
            validate_async_copies([&copy, &wait, &wait], false),
            Err((2, Error::Unsupported { operation: WAIT_OPERATION_NAME, reason }))
                if reason == "native waits require a pending copy in the same region",
        ));
    }

    #[test]
    fn test_validate_loop_copy() {
        let definition = |axis, access, alignment| {
            let parameter = KernelParameter::whole_array(ArrayType::new_static(DataType::F32, [4, 4]), access).unwrap();
            let call = KernelCallOperation::new(Grid::empty(), vec![parameter]).unwrap();
            KernelDefinition::trace(call, |(references, _)| {
                let context = references[0].context();
                context.for_loop(0..4, None, references.clone(), |index, state| {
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
            validate_copy(&kernel, id, copy, target, options)
        };

        let target = Target::new(12, 1).unwrap();
        let options = Options::default();
        let source = KernelParameterAccess::ReadOnly;
        let complete = definition(0, source, 16);
        validate(&complete, &target, &options).unwrap();
        assert!(matches!(
            validate(&definition(1, source, 16), &target, &options),
            Err(Error::Unsupported { operation: ASYNC_COPY_OPERATION_NAME, reason })
                if reason == "loop copies need a leading dynamic `I64` index and full `F32`, `F16`, or `BF16` tiles",
        ));
        assert!(matches!(
            validate(&definition(0, KernelParameterAccess::ReadWrite, 16), &target, &options),
            Err(Error::Unsupported { operation: ASYNC_COPY_OPERATION_NAME, reason })
                if reason == "loop copies require one direct loop body with a read-only global source",
        ));

        // The physical 16-byte alignment satisfies a weaker scratch request.
        let aligned = definition(0, source, 8);
        let kernel = aligned.verify().unwrap();
        let mlir_context = Context::new();
        let (lowered, _, _, _) = module(&mlir_context, &kernel, &target, &options, &KernelSchedule::default()).unwrap();
        assert_serializes(&lowered);

        let excessive = definition(0, source, 32);
        let kernel = excessive.verify().unwrap();
        let Err(Error::Instruction { location, source }) =
            module(&mlir_context, &kernel, &target, &options, &KernelSchedule::default())
        else {
            panic!("expected an unsupported scratch alignment")
        };
        let scratch = excessive
            .body()
            .entry_region_ref()
            .instructions_in_closure()
            .find(|(_, instruction)| matches!(instruction.operation(), KernelOperation::Scratch(_)))
            .unwrap()
            .0;
        assert_eq!(location.instruction(), scratch);
        assert!(matches!(
            *source,
            Error::Unsupported { operation: SCRATCH_OPERATION_NAME, reason }
                if reason == "scratch alignment above 16 bytes is not supported",
        ));

        for result in [
            validate(&complete, &target, &options.clone().with_tma(true)),
            validate(&complete, &target.with_blocks_per_cluster(2).unwrap(), &options),
        ] {
            assert!(matches!(
                result,
                Err(Error::Unsupported { operation: ASYNC_COPY_OPERATION_NAME, reason })
                    if reason == "loop copies require one CTA per cluster and a flat body without TMA or native MMA",
            ));
        }
    }

    #[test]
    fn test_copy_element() {
        let axes = [ArraySliceAxis::new(2, 1, 1), ArraySliceAxis::new(4, 6, 1), ArraySliceAxis::new(0, 1, 1)];
        assert_eq!(
            copy_element(2, &axes, 2),
            ArrayReferenceTransform::Slice {
                axes: vec![ArraySliceAxis::new(2, 1, 1), ArraySliceAxis::new(6, 2, 1), ArraySliceAxis::new(0, 1, 1)],
            },
        );
    }
}
