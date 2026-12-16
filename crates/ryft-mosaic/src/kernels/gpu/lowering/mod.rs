//! Cooperative lowering of canonical array values and reference effects into a CUDA thread block.
//!
//! A reference view records how many of its elements are valid along each axis, together with a predicate for its
//! indexed away axes, so every element access checks the validity of the window that it reads or writes. Reference
//! reads, writes, swaps, and add updates, [`TileLoadOperation`](ryft_kernels::TileLoadOperation),
//! [`MaskedLoadOperation`](ryft_kernels::MaskedLoadOperation),
//! [`MaskedStoreOperation`](ryft_kernels::MaskedStoreOperation), and
//! [`MaskedSwapOperation`](ryft_kernels::MaskedSwapOperation) access only the valid elements that their explicit
//! mask, if any, selects, and a load or swap takes the corresponding element of its `other` input, or zero for an
//! unmasked read, for every other element. A swap snapshots a live result before writing. If verification
//! shows that the previous value is unused, the compiler issues only the store. A
//! [`WindowMaskOperation`](ryft_kernels::WindowMaskOperation) stores that same validity predicate for every element of
//! an ordinary memory view without accessing the view.
//!
//! An atomic addition requires a whole, naturally aligned global `F32` scalar with exclusive atomic access. Thread zero
//! in the first block of each program issues the update once, even when two blocks execute the same program. The other
//! threads participate in the barrier before the update's shared storage can be reused.
//!
//! A [`TileStoreOperation`](ryft_kernels::TileStoreOperation) clips each store to the valid part of its selected
//! destination view. Admission requires both tile loads and stores to prove that their limits fit the canonical
//! dimension width and that in-bounds windows fit their views. Checked scalar conversions retain their own traps.

use std::collections::{HashMap, HashSet};
use std::num::NonZeroU32;
use std::ops::Range;
use std::rc::Rc;

use ryft_core::{
    Array, ArrayIrOperation, ArrayIrType, ArrayIrValue, ArrayOperation, ArrayReferenceTransform,
    ArrayReferenceTransformIndex, ArraySliceAxis, ArrayType, Atom, AtomId, ComparisonDirection, ConstantOperation,
    DataType, EffectClass, Instruction, InstructionId, Operation as CoreOperation, ReferenceAccessOperation,
    ReferenceTransform, RegionId, RegionRef, Typed, ValueId, validated_reference_access_descriptors,
};
use ryft_kernels::{
    BoundaryPolicy, GridExecution, KernelExtension, KernelOperation, KernelParameterAccess, KernelSchedule,
    TileLoadWindowError, VerifiedKernel,
};
use ryft_mlir::dialects::{arith, gpu, llvm, memref, nvvm, scf};
use ryft_mlir::{
    Block, Context, DetachedBlock, DetachedOp, Module, Operation, Type, TypeRef, UnknownLocationRef, Value, ValueRef,
};

use crate::kernels::gpu::lowering::memory::{CopyToken, TmaCopyPlan};
use crate::kernels::gpu::lowering::module::element_type;
use crate::kernels::gpu::lowering::tmem::{Tmem, TmemToken};
use crate::kernels::gpu::operations::GpuOperation;
use crate::kernels::gpu::synchronization::{CtaSynchronization, SynchronizationEvent};
use crate::kernels::gpu::tmem::TmemOperation;
use crate::kernels::gpu::{Error, Options, Target};

mod arrays;
mod dimensions;
mod memory;
mod mma;
mod module;
mod nvfp4;
mod tmem;
mod validation;

pub(super) use module::serialize;

// TODO(eaplatanios): Review this module.

/// A value whose owning MLIR context outlives every region built by this lowering.
type KernelValue<'c, 't> = ValueRef<'c, 'c, 't>;

/// Complete immutable resource plan. A single-use expression or the update of an exclusively owned
/// accumulator can avoid allocating a second copy of the same elements.
pub(super) struct Plan {
    /// All private array values and scratch roots in canonical region/atom order.
    storage: Vec<(ValueId, ArrayType)>,

    /// Proven trip ranges. Other loops must execute the original condition and check the semantic bound.
    ranges: HashMap<InstructionId, (usize, Range<usize>)>,

    /// The entering array that can hold an elementwise sum in its own loop body.
    accumulators: HashMap<ValueId, AtomId>,

    /// Native arguments in logical-input then logical-output order, retaining alias duplicates.
    argument_types: Vec<ArrayType>,

    /// Native argument slot of each body reference parameter.
    parameter_slots: Vec<usize>,

    /// Conservative aligned byte count for all private storage.
    shared_memory_bytes: usize,

    /// Static extents of the logical grid axes in source order.
    grid_extents: Vec<usize>,

    /// Number of parallel programs in the flattened launch, before expanding each program to its cluster.
    parallel_count: usize,

    /// TMA descriptor and transaction-barrier owners in canonical instruction order.
    tma_copies: Vec<TmaCopyPlan>,

    /// Aligned operand transport allocations for each native matrix or scale-transfer instruction.
    instruction_scratch: Vec<(InstructionId, Vec<ArrayType>)>,

    /// Whether the final CTA epilogue must relinquish its tensor-memory allocation permit.
    uses_tmem: bool,

    /// Physical storage and scale placement for tensor memory products.
    matrix: MatrixPlan,

    /// Number of threads assigned to each prefetched operand. Warp zero issues the matrix work.
    producers: u32,
}

/// Matrix transfers and physical operand placement. Other values retain separate storage.
#[derive(Default)]
struct MatrixPlan {
    /// Left scale allocations whose rows are split between both blocks of a collective product.
    partitioned: HashSet<ValueId>,

    /// Matrix operands and results that use a complete global window directly.
    direct: HashMap<ValueId, AtomId>,

    /// Shared snapshots of the next two matrix inputs taken between an earlier commit and its matching wait.
    prefetches: HashSet<ValueId>,

    /// Physical owner of an operand snapshot or completion barrier reused after its previous lifetime.
    slots: HashMap<ValueId, ValueId>,

    /// Instruction owning the two swizzled shared operands used by another product after a full wait.
    transports: HashMap<InstructionId, InstructionId>,
}

/// A typed logical array backed by a flat allocation or a scalar view.
#[derive(Clone)]
struct Buffer<'c, 't> {
    /// Canonical owner shared by every alias of an allocation.
    owner: ValueId,

    /// Physical storage or the operands needed to calculate an element on demand.
    storage: Storage<'c, 't>,

    /// Logical shape, element type, and placement constraints.
    r#type: ArrayType,
}

impl<'c, 't> Buffer<'c, 't> {
    /// Returns the physical memref for destinations, references and native transport buffers. Only scalar
    /// consumers can receive deferred views, which [`Lowering::load`] handles before reaching this accessor.
    fn memref(&self) -> KernelValue<'c, 't> {
        match self.storage {
            Storage::Global(value) | Storage::Shared(value) => value,
            Storage::View(_) => unreachable!("a scalar view cannot serve as physical storage"),
        }
    }
}

/// Representation chosen by the checked resource plan.
#[derive(Clone)]
enum Storage<'c, 't> {
    /// One native argument buffer, including an aliased input and result.
    Global(KernelValue<'c, 't>),

    /// A workgroup allocation for a materialized array or a scratch reference.
    Shared(KernelValue<'c, 't>),

    /// A scalar expression with no corresponding allocation.
    View(Rc<ScalarView<'c, 't>>),
}

/// A uniform value or a deferred expression evaluated at the logical index requested by its consumer.
/// Deferred expressions have one use in the same region, a bounded depth and no intervening writes.
enum ScalarView<'c, 't> {
    /// A uniform scalar `I64` literal, counted induction variable or arithmetic on such values.
    Index(KernelValue<'c, 't>),

    /// Read the selected element or its padding without touching an invalid address.
    Tile { window: Reference<'c, 't>, padding: Buffer<'c, 't> },

    /// Apply an immutable array operation to its scalar inputs.
    Array { operation: ArrayOperation<Array>, inputs: Vec<Buffer<'c, 't>> },
}

/// A logical view of an allocation. Each physical reference access checks the validity of the selected elements.
#[derive(Clone)]
struct Reference<'c, 't> {
    /// Root-relative selection for synchronization. Read-only dynamic copies use a representative
    /// aligned tile. Address generation always uses the actual offset, shape and strides.
    static_transform: Option<ArrayReferenceTransform>,

    /// Validity carried by indexed-away axes, including scalar views of masked windows.
    predicate: Option<KernelValue<'c, 't>>,

    /// Underlying allocation and canonical root type.
    buffer: Buffer<'c, 't>,

    /// Logical view shape.
    shape: Vec<usize>,

    /// Flat physical offset of the view origin.
    offset: KernelValue<'c, 't>,

    /// Physical strides, in elements.
    strides: Vec<usize>,

    /// Number of valid elements on each view axis.
    valid: Vec<KernelValue<'c, 't>>,
}

/// Canonical value members retain their distinct physical representations during construction.
#[derive(Clone)]
enum Lowered<'c, 't> {
    /// An immutable array backed by a buffer or a scalar expression evaluated on demand.
    Array(Buffer<'c, 't>),

    /// An extent or grid coordinate represented by an MLIR `index` value.
    Dimension(KernelValue<'c, 't>),

    /// A view into global or shared memory with the strides and bounds needed to access its elements.
    Reference(Reference<'c, 't>),

    /// The copy group or transaction barrier that a wait uses to make copied data visible.
    Token(CopyToken<'c, 't>),

    /// A tensor memory allocation for matrix accumulators or block scales.
    Tmem(Tmem<'c, 't>),

    /// The completion barrier and commit state for a matrix multiplication or scale copy in tensor memory.
    TmemToken(TmemToken<'c, 't>),
}

impl<'c, 't> Lowered<'c, 't> {
    /// Extracts a verifier-established ordinary array input.
    fn array(&self) -> &Buffer<'c, 't> {
        let Self::Array(value) = self else { unreachable!() };
        value
    }

    /// A uniform index needs no communication between lanes. Never promote a read of shared state.
    fn uniform_index(&self) -> Option<KernelValue<'c, 't>> {
        if let Self::Array(Buffer { storage: Storage::View(view), .. }) = self
            && let ScalarView::Index(value) = view.as_ref()
        {
            Some(*value)
        } else {
            None
        }
    }

    /// Extracts a verifier-established dimension input.
    fn dimension(&self) -> KernelValue<'c, 't> {
        let Self::Dimension(value) = self else { unreachable!() };
        *value
    }

    /// Extracts a verifier-established reference input.
    fn reference(&self) -> &Reference<'c, 't> {
        let Self::Reference(value) = self else { unreachable!() };
        value
    }
}

/// Mutable construction state for one logical program's cooperative CUDA block.
struct Lowering<'c, 't> {
    /// Owner of every generated operation and type.
    context: &'c Context<'t>,

    /// Source location used for generated operations.
    location: UnknownLocationRef<'c, 't>,

    /// Current lane's flattened CUDA thread index.
    thread: KernelValue<'c, 't>,

    /// Declared participant count, represented as an index value.
    threads: KernelValue<'c, 't>,

    /// Local CTA rank in a two-block cluster, or `None` for a single block.
    cluster_rank: Option<KernelValue<'c, 't>>,

    /// Preallocated transport storage, keyed by the canonical source value identity.
    storage: HashMap<ValueId, Buffer<'c, 't>>,

    /// Native by-value TMA descriptor pointers, keyed by the canonical completion token.
    tma_descriptors: HashMap<ValueId, KernelValue<'c, 't>>,

    /// Maximum number of uncompleted per-thread copy groups.
    copy_depth: usize,

    /// Committed groups in FIFO order. Every lane participates in a group, even if it moves no data.
    copy_groups: Vec<(ValueId, KernelValue<'c, 't>)>,

    /// Canonical scratch roots whose consumers must participate in the copy-publication proof.
    copy_destinations: HashSet<ValueId>,

    /// Native operand transports owned by their canonical matrix instruction.
    instruction_scratch: HashMap<InstructionId, Vec<KernelValue<'c, 't>>>,

    /// Maximum outstanding committed warpgroup groups.
    mma_stages: usize,

    /// Actual emitted copy groups and CTA rendezvous, absent only in isolated arithmetic construction tests.
    synchronization: Option<Vec<CtaSynchronization>>,

    /// Canonical source operation currently being lowered.
    current_instruction: Option<InstructionId>,

    /// Unique emitted barrier site within this CUDA block.
    next_barrier: usize,
}

impl<'c, 't> Lowering<'c, 't> {
    /// Emits an index constant after admission has checked native integer representability.
    fn index(&self, block: &mut DetachedBlock<'c, 't>, value: usize) -> Result<KernelValue<'c, 't>, Error> {
        append(
            block,
            arith::constant(self.context.integer_attribute(self.context.index_type(), value as i64), self.location)?,
        )
    }

    /// Emits an integer constant with the exact bit pattern required by the native instruction.
    fn integer(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        width: usize,
        bits: u64,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let value = self.context.integer_attribute(self.context.signless_integer_type(width), bits as i64);
        append(block, arith::constant(value, self.location)?)
    }

    /// Converts a shared allocation's aligned base to the address space used by native copies and barriers.
    fn shared_pointer(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        value: KernelValue<'c, 't>,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let address = append(block, memref::extract_aligned_pointer_as_index(value, self.location)?)?;
        let address =
            append(block, arith::index_castui(address, self.context.signless_integer_type(64), self.location)?)?;
        append(block, llvm::inttoptr(address, self.context.llvm_pointer_type(3)?, self.location)?)
    }

    /// Loads one logical element. Callers must establish bounds on the logical index. A tile view separately
    /// guards its physical access, so a padded lane never reads beyond its source.
    fn load(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        buffer: &Buffer<'c, 't>,
        index: KernelValue<'c, 't>,
    ) -> Result<KernelValue<'c, 't>, Error> {
        if let Storage::View(view) = &buffer.storage {
            return match view.as_ref() {
                ScalarView::Index(value) => Ok(*value),
                ScalarView::Tile { window, padding } => self.read_element(block, window, index, Some(padding), None),
                ScalarView::Array { operation, inputs } => {
                    self.view_element(block, operation, inputs, &buffer.r#type, index)
                }
            };
        }
        append(
            block,
            memref::load(
                buffer.memref(),
                &[index],
                element_type(self.context, buffer.r#type.data_type())?,
                false,
                None,
                self.location,
            )?,
        )
    }

    /// Stores one physical element. Callers must establish unique lane ownership and bounds.
    fn store(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        buffer: &Buffer<'c, 't>,
        index: KernelValue<'c, 't>,
        value: KernelValue<'c, 't>,
    ) -> Result<(), Error> {
        block.append_operation(memref::store(value, buffer.memref(), &[index], false, None, self.location)?)?;
        Ok(())
    }

    /// Runs a collective operation on the first warp or a scalar operation on its first thread. When `leader`
    /// is set, a two-block cluster elects only its first block. Both launch dimensions other than X are one.
    fn with_participants<F>(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        warp: bool,
        leader: bool,
        function: F,
    ) -> Result<(), Error>
    where
        F: FnOnce(&mut Self, &mut DetachedBlock<'c, 't>) -> Result<(), Error>,
    {
        let limit = self.index(block, if warp { 32 } else { 1 })?;
        let predicate = append(
            block,
            arith::cmpi(self.thread, limit, arith::IntegerComparisonPredicate::UnsignedLessThan, self.location)?,
        )?;
        let predicate = if let Some(rank) = self.cluster_rank.filter(|_| leader) {
            let zero = self.index(block, 0)?;
            let elected =
                append(block, arith::cmpi(rank, zero, arith::IntegerComparisonPredicate::Equal, self.location)?)?;
            append(block, arith::andi(predicate, elected, self.location)?)?
        } else {
            predicate
        };
        let mut body = self.context.block::<TypeRef<'c, 't>, UnknownLocationRef<'c, 't>>(&[]);
        function(self, &mut body)?;
        body.append_operation(scf::r#yield(&[], self.location)?)?;
        block.append_operation(scf::r#if(predicate, &[], body.try_into()?, None, self.location)?)?;
        Ok(())
    }

    /// Distributes independent flat elements across the declared participant set without changing result order.
    fn distributed<F>(&mut self, block: &mut DetachedBlock<'c, 't>, count: usize, function: F) -> Result<(), Error>
    where
        F: FnOnce(&mut Self, &mut DetachedBlock<'c, 't>, KernelValue<'c, 't>) -> Result<(), Error>,
    {
        self.strided(block, self.thread, count, self.threads, function)
    }

    /// Assigns indices starting at `first` with the given stride. A thread whose first index is out of bounds
    /// skips the loop and still participates in any following collective.
    fn strided<F>(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        first: KernelValue<'c, 't>,
        count: usize,
        stride: KernelValue<'c, 't>,
        function: F,
    ) -> Result<(), Error>
    where
        F: FnOnce(&mut Self, &mut DetachedBlock<'c, 't>, KernelValue<'c, 't>) -> Result<(), Error>,
    {
        let upper = self.index(block, count)?;
        let mut body = self.context.block(&[(self.context.index_type().as_ref(), self.location)]);
        let index = body.argument(0)?.as_ref();
        function(self, &mut body, index)?;
        body.append_operation(scf::r#yield(&[], self.location)?)?;
        block.append_operation(scf::r#for(first, upper, stride, &[], false, body.try_into()?, self.location)?)?;
        Ok(())
    }

    /// Publishes completed shared-memory writes before subsequent cross-thread reads.
    fn barrier(&mut self, block: &mut DetachedBlock<'c, 't>) -> Result<(), Error> {
        if self.cluster_rank.is_some() && !self.copy_groups.is_empty() {
            // The peer observes shared storage only after a full local drain.
            self.wait_groups(block, 0)?;
        }

        // The simulator only needs a local barrier if it orders new communication.
        // Always emit the native barrier and retain both sides of a cluster rendezvous.
        if let Some(plans) = &self.synchronization
            && (self.cluster_rank.is_some() || plans[0].needs_barrier())
        {
            let participants = plans[0].participants().get();
            let site = self.next_barrier;
            let remaining = self.copy_groups.len();
            for thread in 0..participants {
                let event = if remaining == 0 {
                    SynchronizationEvent::Barrier { site }
                } else {
                    SynchronizationEvent::PipelineBarrier { site, remaining }
                };
                self.record_synchronization(None, thread, event)?;
            }
            self.next_barrier += 1;
        }
        block.append_operation(gpu::barrier(None, self.location)?)?;
        self.cluster_barrier(block)
    }

    /// Publishes completed CTA-local writes to the peer and keeps replicated program execution in lockstep.
    fn cluster_barrier(&mut self, block: &mut DetachedBlock<'c, 't>) -> Result<(), Error> {
        if self.cluster_rank.is_none() {
            return Ok(());
        }
        if let Some(plans) = &self.synchronization {
            let participants = plans[0].participants().get();
            for thread in 0..participants {
                self.record_synchronization(
                    None,
                    thread,
                    SynchronizationEvent::ClusterBarrier { site: self.next_barrier },
                )?;
            }
            self.next_barrier += 1;
        }
        block.append_operation(nvvm::cluster_arrive(&[], &[], &[], false, self.location)?)?;
        block.append_operation(nvvm::cluster_wait(&[], &[], &[], false, self.location)?)?;
        Ok(())
    }

    /// Copies the peer's completed rows into this CTA's replicated result, with cluster rendezvous around all reads.
    /// The native collective load has already written exactly this CTA's `rows_per_cta` contiguous rows.
    fn cluster_gather_rows(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        buffer: &Buffer<'c, 't>,
        rows_per_cta: usize,
    ) -> Result<(), Error> {
        let dimensions = shape(&buffer.r#type)?;
        let participants = self.synchronization.as_ref().unwrap()[0].participants().get();
        if !matches!(buffer.storage, Storage::Shared(_))
            || dimensions.len() != 2
            || dimensions[0] != 2 * rows_per_cta
            || rows_per_cta != participants as usize
            || self.cluster_rank.is_none()
        {
            return Err(Error::Invalid {
                message: "cluster row replication requires one shared row per declared thread in each cta".to_owned(),
            });
        }
        self.barrier(block)?;
        let columns = dimensions[1];
        for cta in 0..2 {
            for thread in 0..participants {
                let row = (1 - cta) * rows_per_cta + thread as usize;
                let transform = ArrayReferenceTransform::Slice {
                    axes: vec![ArraySliceAxis::new(row, 1, 1), ArraySliceAxis::new(0, columns, 1)],
                };
                self.record_synchronization(
                    Some(cta),
                    thread,
                    SynchronizationEvent::DistributedCopy {
                        source_block: (1 - cta) as u32,
                        source: (buffer.owner, transform.clone()),
                        destination: (buffer.owner, transform),
                    },
                )?;
            }
        }
        let rank = self.cluster_rank.unwrap();
        let one = self.index(block, 1)?;
        let peer = append(block, arith::subi(one, rank, self.location)?)?;
        let peer_i32 =
            append(block, arith::index_castui(peer, self.context.signless_integer_type(32), self.location)?)?;
        let row_count = self.index(block, rows_per_cta)?;
        let row_start = append(block, arith::muli(peer, row_count, self.location)?)?;
        let row_width = self.index(block, columns)?;
        let bytes = ryft_core::ArrayAddressing::new(buffer.r#type.clone())?.element_byte_width();
        let element_bytes = self.index(block, bytes)?;
        let base = append(block, memref::extract_aligned_pointer_as_index(buffer.memref(), self.location)?)?;
        self.distributed(block, rows_per_cta, |lowering, body, row| {
            let row = append(body, arith::addi(row_start, row, lowering.location)?)?;
            let row_offset = append(body, arith::muli(row, row_width, lowering.location)?)?;
            let zero = lowering.index(body, 0)?;
            let one = lowering.index(body, 1)?;
            let mut copy = lowering.context.block(&[(lowering.context.index_type().as_ref(), lowering.location)]);
            let column = copy.argument(0)?.as_ref();
            let index = append(&mut copy, arith::addi(row_offset, column, lowering.location)?)?;
            let offset = append(&mut copy, arith::muli(index, element_bytes, lowering.location)?)?;
            let address = append(&mut copy, arith::addi(base, offset, lowering.location)?)?;
            let address = append(
                &mut copy,
                arith::index_castui(address, lowering.context.signless_integer_type(64), lowering.location)?,
            )?;
            let address =
                append(&mut copy, llvm::inttoptr(address, lowering.context.llvm_pointer_type(3)?, lowering.location)?)?;
            let address = append(
                &mut copy,
                nvvm::mapa(
                    &[address, peer_i32],
                    &[lowering.context.llvm_pointer_type(7)?.as_ref()],
                    &[],
                    false,
                    lowering.location,
                )?,
            )?;
            let value = append(
                &mut copy,
                llvm::load(
                    address,
                    element_type(lowering.context, buffer.r#type.data_type())?,
                    Some(bytes as i64),
                    false,
                    lowering.location,
                )?,
            )?;
            lowering.store(&mut copy, buffer, index, value)?;
            copy.append_operation(scf::r#yield(&[], lowering.location)?)?;
            body.append_operation(scf::r#for(zero, row_width, one, &[], false, copy.try_into()?, lowering.location)?)?;
            Ok(())
        })?;
        self.barrier(block)
    }

    /// Records the actual emitted instruction in each participating CTA, or only in one explicitly elected CTA.
    fn record_synchronization(
        &mut self,
        block: Option<usize>,
        thread: u32,
        event: SynchronizationEvent,
    ) -> Result<(), Error> {
        if let (Some(plans), Some(instruction)) = (&mut self.synchronization, self.current_instruction) {
            for (index, plan) in plans.iter_mut().enumerate() {
                if block.is_none_or(|block| block == index) {
                    plan.record(thread, instruction, event.clone())
                        .map_err(|error| Error::Synchronization { message: error.to_string() })?;
                }
            }
        }
        Ok(())
    }
}

/// Appends a single-result operation while preserving context-owned value lifetimes.
fn append<'c, 't, O: DetachedOp<'c, 'c, 't>>(
    block: &mut DetachedBlock<'c, 't>,
    operation: O,
) -> Result<KernelValue<'c, 't>, Error> {
    Ok(block.append_operation(operation)?.result(0)?.as_ref())
}

/// Returns a fully specialized logical shape without inventing dynamic extents.
fn shape(r#type: &ArrayType) -> Result<Vec<usize>, Error> {
    r#type.static_dimensions().ok_or_else(|| Error::Unsupported {
        operation: "array type",
        reason: "dynamic shapes must be specialized before GPU compilation".to_owned(),
    })
}

/// Counts elements of a validated shape without multiplying an oversized prefix of an empty array.
fn element_count(shape: &[usize]) -> usize {
    if shape.contains(&0) { 0 } else { shape.iter().product() }
}

/// Returns whether `axes` select all of a reference with the logical `shape`.
fn is_whole_slice(axes: &[ArraySliceAxis], shape: &[usize]) -> bool {
    axes.len() == shape.len()
        && axes
            .iter()
            .zip(shape)
            .all(|(axis, extent)| axis.start() == 0 && axis.size() == *extent && axis.stride() == 1)
}

/// Returns whether `transforms` select the entire physical storage of a reference with the logical `shape`. Full
/// identity slices keep every axis unchanged, and static zero indices on unit-extent axes (e.g., those prepended by
/// [`KernelDefinition::batched`](ryft_kernels::KernelDefinition::batched)) drop only degenerate axes without skipping
/// any physical element.
fn is_whole_reference_transforms(transforms: &[ArrayReferenceTransform], shape: &[usize]) -> bool {
    let mut current_shape = shape.to_vec();
    for transform in transforms {
        match transform {
            ArrayReferenceTransform::Slice { axes } if is_whole_slice(axes, &current_shape) => {}
            ArrayReferenceTransform::Index { axis, index: ArrayReferenceTransformIndex::Static(0) }
                if *axis < current_shape.len() && current_shape[*axis] == 1 =>
            {
                current_shape.remove(*axis);
            }
            _ => return false,
        }
    }
    true
}

/// Maximum number of committed copy groups a single issuing thread can leave outstanding.
pub(super) fn copy_depth(schedule: &KernelSchedule) -> usize {
    schedule.buffering_depth().map(|depth| depth.get()).unwrap_or(1)
}

/// Checks source support before any native module is constructed or an artifact cache is consulted.
pub(super) fn validate<Extension: KernelExtension + Into<GpuOperation>>(
    kernel: &VerifiedKernel<'_, Extension>,
    target: &Target,
    options: &Options,
    schedule: &KernelSchedule,
) -> Result<Plan, Error> {
    let entry = kernel.definition().body().entry_region_ref();

    // Each body owns its tokens. A loop must drain its groups before the next iteration reuses its storage.
    for (index, region) in kernel.definition().body().regions().iter().enumerate() {
        memory::validate_async_copies(region.instructions().iter().map(Instruction::operation), options.tma())
            .map_err(|(position, error)| {
                let id = InstructionId::new(RegionId::new(index), position);
                error.at_instruction(id, region.instructions()[position].provenance())
            })?;
    }

    // Block mappings lower through the same dimension arithmetic as kernel bodies, so they are admitted by its rule.
    for parameter in kernel.definition().operation().parameters() {
        for instruction in parameter.mapping().program().instructions() {
            let ArrayIrOperation::Dimension(operation) = instruction.operation() else {
                unreachable!("BlockMapping construction admits only dimension operations");
            };
            dimensions::validate_dimension(operation)?;
        }
    }
    if kernel.call_effect_classes().contains(EffectClass::OrderedAssertion) {
        return Err(Error::Unsupported {
            operation: "kernel_call",
            reason: "runtime checks in grid or block mappings require native failure propagation".to_owned(),
        });
    }

    let validate = |instruction_id: InstructionId, instruction: &Instruction<KernelOperation<Extension>>| {
        let atoms = kernel.definition().body().region(instruction_id.region())?.atoms();
        let operation = instruction.operation();

        // A dynamic index clamps to an element of the logical view, even in a padded window. An empty axis has
        // no such element. Window masks resolve the same view without declaring a memory access.
        let transforms = match operation {
            KernelOperation::WindowMask(mask) => mask.transforms(),
            _ => operation.reference_access_descriptor(0).map(|access| access.transforms()).unwrap_or_default(),
        };
        if transforms.iter().any(|transform| transform.binding_count() != 0) {
            let input = atoms[instruction.inputs()[0].index()].r#type();
            let ArrayIrType::Reference(reference) = input.as_ref() else { unreachable!() };
            let mut shape = shape(reference.referent())?;
            for transform in transforms {
                match transform {
                    ArrayReferenceTransform::Slice { axes } => shape = axes.iter().map(|axis| axis.size()).collect(),
                    ArrayReferenceTransform::Index { axis, .. } => {
                        if shape.remove(*axis) == 0 {
                            return Err(Error::Unsupported {
                                operation: operation.name(),
                                reason: "cannot dynamically index an empty reference axis".to_owned(),
                            });
                        }
                    }
                }
            }
        }

        let supported = match operation {
            KernelOperation::Portable(ArrayIrOperation::Guard(_))
            | KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Guard(_))) => {
                return Err(Error::Unsupported {
                    operation: "guard",
                    reason: "runtime type checks require native failure propagation".to_owned(),
                });
            }

            // This rejects every cast, including the unchecked identity and layout casts that transforms stage through
            // `CastOperation::bind_unchecked` (e.g., when a tangent is rebound at its primal's type), so transformed
            // kernel bodies that acquire one are unsupported until the native lowering handles casts.
            KernelOperation::Portable(ArrayIrOperation::Cast(_))
            | KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Cast(_))) => {
                return Err(Error::Unsupported {
                    operation: "cast",
                    reason: "casts are not supported by the baseline scalar lowering".to_owned(),
                });
            }
            KernelOperation::Portable(ArrayIrOperation::Assert(_))
            | KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Assert(_))) => {
                return Err(Error::Unsupported {
                    operation: "assert",
                    reason: "runtime assertions require native failure propagation".to_owned(),
                });
            }
            KernelOperation::Portable(ArrayIrOperation::Array(_)) => true,
            KernelOperation::Portable(ArrayIrOperation::Dimension(operation)) => {
                dimensions::validate_dimension(operation)?;
                true
            }
            KernelOperation::Portable(ArrayIrOperation::ReferenceAddUpdate(operation)) => {
                // The update is added in its own element type, which must be the referent element type because
                // reference views keep that type. Its shape may broadcast to the view, and admission otherwise follows
                // the baseline addition.
                let reference = atoms[instruction.inputs()[0].index()].r#type();
                let update = atoms[instruction.inputs()[1].index()].r#type();
                let (ArrayIrType::Reference(reference), ArrayIrType::Array(update)) =
                    (reference.as_ref(), update.as_ref())
                else {
                    unreachable!()
                };
                let unsupported = |reason: String| Error::Unsupported { operation: operation.name(), reason };
                if update.data_type() != reference.referent().data_type() {
                    return Err(unsupported("updates require the element type of their reference".to_owned()));
                }
                let addition = ArrayOperation::Add(ryft_core::AddOperation::new());
                arrays::validate(&addition, &[update.clone(), update.clone()], update).map_err(
                    |error| match error {
                        Error::Unsupported { reason, .. } => unsupported(reason),
                        error => error,
                    },
                )?;
                true
            }
            KernelOperation::Portable(ArrayIrOperation::ReferenceAtomicAddUpdate(operation)) => {
                let definition = kernel.definition();
                let entry = definition.body().entry_region_ref();
                let unsupported =
                    |reason: &str| Error::Unsupported { operation: operation.name(), reason: reason.to_owned() };
                if instruction_id.region() != entry.id() || !operation.transforms().is_empty() {
                    return Err(unsupported(
                        "atomic addition requires an untransformed kernel parameter in the entry region",
                    ));
                }
                let index = entry
                    .input_ids()
                    .iter()
                    .position(|input| *input == instruction.inputs()[0])
                    .ok_or_else(|| unsupported("atomic addition requires a global kernel parameter"))?;
                let parameter = &definition.operation().parameters()[index];
                if parameter.access() != KernelParameterAccess::ReadWrite
                    || !definition.references().parameter(index).unwrap().is_atomic_only()
                {
                    return Err(unsupported(
                        "atomic addition requires a read-write parameter with only atomic accesses",
                    ));
                }

                // The dense ABI checked by Plan::new supplies an aligned base pointer. A whole scalar starts
                // at element zero, so no slice, padding or offset can change that alignment.
                let update = entry.atoms()[instruction.inputs()[1].index()].r#type();
                let ArrayIrType::Array(update) = update.as_ref() else { unreachable!() };
                if parameter.r#type().rank() != 0
                    || parameter.r#type().data_type() != DataType::F32
                    || parameter.mapping().boundary_policy() != BoundaryPolicy::InBounds
                    || update.rank() != 0
                    || update.data_type() != DataType::F32
                {
                    return Err(unsupported(
                        "atomic addition requires an in-bounds F32 scalar and an F32 scalar update",
                    ));
                }
                true
            }
            KernelOperation::Portable(ArrayIrOperation::DimensionFromScalar(operation)) => {
                let input = atoms[instruction.inputs()[0].index()].r#type();
                let ArrayIrType::Array(input) = input.as_ref() else { unreachable!() };
                if operation.input_extent_range(input.data_type()).is_none() {
                    return Err(Error::Unsupported {
                        operation: operation.name(),
                        reason: "no input scalar satisfies the declared dimension bounds".to_owned(),
                    });
                }
                true
            }
            KernelOperation::Portable(
                ArrayIrOperation::Compare(_)
                | ArrayIrOperation::DimensionToScalar(_)
                | ArrayIrOperation::ReferenceRead(_)
                | ArrayIrOperation::ReferenceFreeze(_)
                | ArrayIrOperation::ReferenceWrite(_)
                | ArrayIrOperation::ReferenceSwap(_),
            ) => true,
            KernelOperation::Portable(ArrayIrOperation::Condition(_)) => instruction
                .outputs()
                .iter()
                .all(|id| matches!(atoms[id.index()].r#type().as_ref(), ArrayIrType::Array(_))),
            KernelOperation::Portable(ArrayIrOperation::DimensionSize(operation)) => {
                operation.input_dimension().value().is_some()
            }
            KernelOperation::Portable(ArrayIrOperation::While(operation)) => {
                let body = kernel.definition().body().region(instruction.regions()[1])?;
                let condition = kernel.definition().body().region(instruction.regions()[0])?;
                let scalar_predicate = matches!(condition.output_types().as_slice(),
                    [ryft_core::ArrayIrType::Array(r#type)] if r#type.rank() == 0);
                let preserved_carries =
                    body.input_ids().iter().zip(body.output_ids()).all(|(input, output)| {
                        match body.atoms()[input.index()].r#type().as_ref() {
                            ryft_core::ArrayIrType::Array(_) => true,
                            ryft_core::ArrayIrType::Reference(_) | ryft_core::ArrayIrType::Dimension(_) => {
                                input == output
                            }
                        }
                    });
                operation.iteration_bound().is_some_and(|bound| bound <= i64::MAX as usize)
                    && scalar_predicate
                    && preserved_carries
            }
            operation @ (KernelOperation::TileLoad(_) | KernelOperation::TileStore(_)) => {
                let input_types = instruction
                    .inputs()
                    .iter()
                    .map(|input| atoms[input.index()].r#type().into_owned())
                    .collect::<Vec<_>>();
                let proof = match operation {
                    KernelOperation::TileLoad(load) => load.validate_total_windows(&input_types),
                    KernelOperation::TileStore(store) => store.validate_total_windows(&input_types),
                    _ => unreachable!(),
                };
                proof.map_err(|error| match error {
                    TileLoadWindowError::Type(error) => Error::Type(error),
                    TileLoadWindowError::Unproven { reason } => {
                        Error::Unsupported { operation: operation.name(), reason: reason.to_owned() }
                    }
                })?;
                true
            }
            KernelOperation::Scratch(_)
            | KernelOperation::MaskedLoad(_)
            | KernelOperation::MaskedStore(_)
            | KernelOperation::MaskedSwap(_)
            | KernelOperation::WindowMask(_) => true,
            KernelOperation::AsyncCopy(operation) => {
                if instruction_id.region() != entry.id() {
                    return memory::validate_loop_copy(kernel, instruction_id, operation, target, options);
                }

                // Copy directly into an entire scratch allocation. Preserve singleton axes when a
                // batched view drops them so a TMA descriptor and the physical buffer retain the same rank.
                let whole = |input: AtomId, transforms: &[ArrayReferenceTransform]| {
                    matches!(atoms[input.index()].r#type().as_ref(), ArrayIrType::Reference(reference)
                        if reference.referent().static_shape().is_some_and(|shape|
                            is_whole_reference_transforms(transforms, shape.dimensions())))
                };
                if !whole(instruction.inputs()[1], operation.destination_transforms())
                    || options.tma() && !whole(instruction.inputs()[0], operation.source_transforms())
                {
                    return Err(Error::Unsupported {
                        operation: operation.name(),
                        reason: "native async copies require whole scratch destinations and whole TMA sources"
                            .to_owned(),
                    });
                }

                let source = entry.input_ids().iter().position(|id| id == &instruction.inputs()[0]);
                let scratch = entry.instructions().iter().any(|candidate| {
                    candidate.outputs().contains(&instruction.inputs()[1])
                        && matches!(candidate.operation(), KernelOperation::Scratch(_))
                });
                let call = kernel.definition().operation();
                let source = source
                    .and_then(|index| call.parameters().get(index))
                    .filter(|parameter| parameter.access() == KernelParameterAccess::ReadOnly);
                let (Some(source), true) = (source, scratch) else {
                    return Err(Error::Unsupported {
                        operation: operation.name(),
                        reason: "entry-region copies require a read-only global source and private scratch".to_owned(),
                    });
                };
                if options.tma() {
                    memory::validate_source_window(source, operation.source_transforms(), call.grid())?;
                } else {
                    memory::validate_group(source, operation.source_transforms(), call.grid())?;
                }
                true
            }
            KernelOperation::Wait(_) => true,
            KernelOperation::Extension(extension) => {
                matches!(
                    extension.clone().into(),
                    GpuOperation::Wgmma
                        | GpuOperation::Nvfp4 { .. }
                        | GpuOperation::Nvfp4Sparse { .. }
                        | GpuOperation::Tmem(_)
                )
            }
            _ => false,
        };
        if !supported {
            return Err(Error::Unsupported {
                operation: instruction.operation().name(),
                reason: "operation has no baseline GPU lowering".to_owned(),
            });
        }
        Ok(())
    };
    for (id, instruction) in entry.instructions_in_closure() {
        validate(id, instruction).map_err(|error| error.at_instruction(id, instruction.provenance()))?;
    }

    Plan::new(kernel, target, options, schedule)
}

/// Constructs the checked source module and its physical argument mapping.
pub(super) fn module<'c, 't, Extension: KernelExtension + Into<GpuOperation>>(
    context: &'c Context<'t>,
    kernel: &VerifiedKernel<'_, Extension>,
    target: &Target,
    options: &Options,
    schedule: &KernelSchedule,
) -> Result<(Module<'c, 't>, Vec<ArrayType>, Vec<usize>, usize), Error> {
    let plan = validate(kernel, target, options, schedule)?;
    let call = kernel.definition().operation();
    let parallel_count = plan.parallel_count();
    let shared_types = plan
        .storage
        .iter()
        .map(|(_, r#type)| r#type.clone())
        .chain(plan.instruction_scratch.iter().flat_map(|(_, types)| types.iter().cloned()))
        .collect::<Vec<_>>();
    let shared_alignments = plan
        .storage
        .iter()
        .map(|(owner, _)| if plan.tma_copies.iter().any(|copy| copy.destination() == *owner) { 128 } else { 16 })
        .chain(std::iter::repeat_n(256, plan.instruction_scratch.iter().map(|(_, types)| types.len()).sum()))
        .collect::<Vec<_>>();

    let has_assertions =
        kernel.definition().body().effects().classes().contains(ryft_core::EffectClass::OrderedAssertion);
    let input_count = call.parameter_input_types().count();
    let arguments = plan
        .argument_types
        .iter()
        .enumerate()
        .map(|(index, r#type)| (index + usize::from(has_assertions && index >= input_count), r#type.clone()))
        .collect::<Vec<_>>();

    let module = module::build(
        context,
        target,
        "ryft_kernel",
        &arguments,
        &shared_types,
        &shared_alignments,
        &plan.tma_copies.iter().map(|copy| plan.parameter_slots[copy.source_parameter()]).collect::<Vec<_>>(),
        [parallel_count.max(1) * target.blocks_per_cluster() as usize, 1, 1],
        |block, globals, shared, descriptors| {
            if parallel_count == 0 {
                return Ok(());
            }

            let location = context.unknown_location();
            let mut synchronization_storage = plan.storage.iter().cloned().collect::<HashMap<_, _>>();
            let region = kernel.definition().body().entry_region_ref();
            for (index, parameter) in call.parameters().iter().enumerate() {
                synchronization_storage
                    .insert(ValueId::new(region.id(), region.input_ids()[index]), parameter.r#type().into_owned());
            }
            for instruction in region.instructions() {
                if let KernelOperation::Extension(extension) = instruction.operation()
                    && let GpuOperation::Tmem(TmemOperation::Allocate { .. } | TmemOperation::AllocateScales { .. }) =
                        extension.clone().into()
                {
                    let owner = instruction.outputs()[0];
                    let r#type = region.atoms()[owner.index()].r#type();
                    let ArrayIrType::Reference(reference) = r#type.as_ref() else { unreachable!() };

                    // The address slot and the logical tensor memory share a source owner.
                    synchronization_storage.insert(ValueId::new(region.id(), owner), reference.referent().clone());
                }
            }

            let synchronization =
                CtaSynchronization::new(NonZeroU32::new(target.threads_per_block()).unwrap(), synchronization_storage)
                    .map_err(|error| Error::Synchronization { message: error.to_string() })?;
            let mut lowering = Lowering {
                context,
                location,
                thread: block.argument(3)?.as_ref(),
                threads: block.argument(9)?.as_ref(),
                cluster_rank: if target.blocks_per_cluster() == 2 {
                    let size = append(
                        block,
                        arith::constant(
                            context.integer_attribute(context.index_type(), i64::from(target.blocks_per_cluster())),
                            location,
                        )?,
                    )?;
                    Some(append(block, arith::remui(block.argument(0)?.as_ref(), size, location)?)?)
                } else {
                    None
                },
                tma_descriptors: plan
                    .tma_copies
                    .iter()
                    .zip(descriptors)
                    .map(|(copy, descriptor)| (copy.token(), *descriptor))
                    .collect(),
                instruction_scratch: {
                    let mut offset = plan.storage.len();
                    plan.instruction_scratch
                        .iter()
                        .map(|(instruction, types)| {
                            let values = shared[offset..offset + types.len()].to_vec();
                            offset += types.len();
                            (*instruction, values)
                        })
                        .collect()
                },
                copy_depth: copy_depth(schedule),
                copy_groups: Vec::new(),
                copy_destinations: HashSet::new(),
                mma_stages: schedule.pipeline_stages().map(|stages| stages.get()).unwrap_or(1),
                synchronization: Some(vec![synchronization; target.blocks_per_cluster() as usize]),
                current_instruction: None,
                next_barrier: 0,
                storage: plan
                    .storage
                    .iter()
                    .zip(shared)
                    .map(|((id, r#type), value)| {
                        (*id, Buffer { owner: *id, storage: Storage::Shared(*value), r#type: r#type.clone() })
                    })
                    .collect(),
            };

            let mut remaining = block.argument(if target.blocks_per_cluster() == 2 { 12 } else { 0 })?.as_ref();
            let mut coordinates = vec![lowering.index(block, 0)?; plan.grid_extents.len()];
            for axis in (0..coordinates.len()).rev() {
                if call.grid().axes()[axis].execution() == GridExecution::Parallel {
                    let extent = lowering.index(block, plan.grid_extents[axis])?;
                    coordinates[axis] = append(block, arith::remui(remaining, extent, location)?)?;
                    remaining = append(block, arith::divui(remaining, extent, location)?)?;
                }
            }
            lowering.grid(block, kernel, &plan, globals, &mut coordinates, 0)?;
            if plan.uses_tmem {
                lowering.tmem_relinquish(block)?;
            }

            let synchronization = lowering.synchronization.as_ref().unwrap();
            if target.blocks_per_cluster() == 2 {
                synchronization[0]
                    .simulate_cluster(&synchronization[1])
                    .map_err(|error| Error::Synchronization { message: error.to_string() })?;
            } else {
                synchronization[0]
                    .simulate()
                    .map_err(|error| Error::Synchronization { message: error.to_string() })?;
            }
            Ok(())
        },
    )?;
    let parameter_slots = plan.parameter_slots.iter().map(|slot| arguments[*slot].0).collect();
    Ok((module, plan.argument_types, parameter_slots, plan.shared_memory_bytes))
}

impl<'c, 't> Lowering<'c, 't> {
    /// Nests sequential grid axes inside each parallel CTA while preserving the declared traversal order.
    fn grid<Extension: KernelExtension + Into<GpuOperation>>(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        kernel: &VerifiedKernel<'_, Extension>,
        plan: &Plan,
        globals: &[KernelValue<'c, 't>],
        coordinates: &mut [KernelValue<'c, 't>],
        axis: usize,
    ) -> Result<(), Error> {
        let call = kernel.definition().operation();
        if axis < coordinates.len() {
            if call.grid().axes()[axis].execution() == GridExecution::Parallel {
                return self.grid(block, kernel, plan, globals, coordinates, axis + 1);
            }
            let lower = self.index(block, 0)?;
            let upper = self.index(block, plan.grid_extents[axis])?;
            let step = self.index(block, 1)?;
            let mut body = self.context.block(&[(self.context.index_type().as_ref(), self.location)]);
            coordinates[axis] = body.argument(0)?.as_ref();
            self.grid(&mut body, kernel, plan, globals, coordinates, axis + 1)?;
            body.append_operation(scf::r#yield(&[], self.location)?)?;
            block.append_operation(scf::r#for(lower, upper, step, &[], false, body.try_into()?, self.location)?)?;
            return Ok(());
        }

        let mut inputs = Vec::new();
        for (parameter_index, (parameter, slot)) in call.parameters().iter().zip(&plan.parameter_slots).enumerate() {
            let starts = self.mapping(block, parameter.mapping(), coordinates)?;
            let root = self.reference(
                block,
                Buffer {
                    owner: ValueId::new(
                        kernel.definition().body().entry_region_ref().id(),
                        kernel.definition().body().input_ids()[parameter_index],
                    ),
                    storage: Storage::Global(globals[*slot]),
                    r#type: parameter.r#type().into_owned(),
                },
            )?;
            let mut window = self.window(block, &root, &starts, parameter.mapping().block_shape())?;
            if parameter.mapping().block_shape() == root.shape.as_slice()
                && parameter.mapping().tiling_axes().is_some_and(|axes| {
                    axes.iter().all(|axis| axis.is_none_or(|grid_axis| plan.grid_extents[grid_axis] == 1))
                })
            {
                window.static_transform = root.static_transform.clone();
            }
            inputs.push(Lowered::Reference(window));
        }
        inputs.extend(coordinates.iter().copied().map(Lowered::Dimension));
        self.region(block, plan, kernel.definition().body().entry_region_ref(), &inputs)?;
        if self.cluster_rank.is_some() {
            self.barrier(block)?;
        }
        Ok(())
    }

    /// Creates a whole-allocation view with canonical row-major strides.
    fn reference(&self, block: &mut DetachedBlock<'c, 't>, buffer: Buffer<'c, 't>) -> Result<Reference<'c, 't>, Error> {
        let shape = shape(&buffer.r#type)?;

        // Empty arrays have no addressable elements. A suffix of their shape can exceed the native index range.
        let mut strides = vec![0; shape.len()];
        if !shape.contains(&0) {
            let mut stride = 1usize;
            for (slot, extent) in strides.iter_mut().zip(&shape).rev() {
                *slot = stride;
                stride = stride.checked_mul(*extent).ok_or_else(|| Error::Invalid {
                    message: "reference strides exceed the native index range".to_owned(),
                })?;
            }
        }
        let valid = shape.iter().map(|extent| self.index(block, *extent)).collect::<Result<Vec<_>, _>>()?;
        Ok(Reference {
            static_transform: Some(ArrayReferenceTransform::Slice {
                axes: shape.iter().map(|extent| ArraySliceAxis::new(0, *extent, 1)).collect(),
            }),
            buffer,
            shape,
            offset: self.index(block, 0)?,
            strides,
            valid,
            predicate: None,
        })
    }

    /// Composes a rank-preserving window and clips validity without ever forming a speculative memory access.
    fn window(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        source: &Reference<'c, 't>,
        starts: &[KernelValue<'c, 't>],
        shape: &[usize],
    ) -> Result<Reference<'c, 't>, Error> {
        let mut result = source.clone();
        result.static_transform = None;
        result.shape = shape.to_vec();
        for axis in 0..shape.len() {
            let stride = self.index(block, source.strides[axis])?;
            let offset = append(block, arith::muli(starts[axis], stride, self.location)?)?;
            result.offset = append(block, arith::addi(result.offset, offset, self.location)?)?;
            let clipped = append(block, arith::minui(starts[axis], source.valid[axis], self.location)?)?;
            let remaining = append(block, arith::subi(source.valid[axis], clipped, self.location)?)?;
            let extent = self.index(block, shape[axis])?;
            result.valid[axis] = append(block, arith::minui(remaining, extent, self.location)?)?;
        }
        Ok(result)
    }

    /// Computes a flat physical address and its validity predicate for one logical view element.
    fn address(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        reference: &Reference<'c, 't>,
        index: KernelValue<'c, 't>,
    ) -> Result<(KernelValue<'c, 't>, KernelValue<'c, 't>), Error> {
        let mut remaining = index;
        let mut offset = reference.offset;
        let mut valid = append(
            block,
            arith::constant(self.context.integer_attribute(self.context.signless_integer_type(1), 1), self.location)?,
        )?;
        if let Some(predicate) = reference.predicate {
            valid = append(block, arith::andi(valid, predicate, self.location)?)?;
        }
        for axis in (0..reference.shape.len()).rev() {
            let extent = self.index(block, reference.shape[axis].max(1))?;
            let coordinate = append(block, arith::remui(remaining, extent, self.location)?)?;
            remaining = append(block, arith::divui(remaining, extent, self.location)?)?;
            let in_bounds = append(
                block,
                arith::cmpi(
                    coordinate,
                    reference.valid[axis],
                    arith::IntegerComparisonPredicate::UnsignedLessThan,
                    self.location,
                )?,
            )?;
            valid = append(block, arith::andi(valid, in_bounds, self.location)?)?;
            let stride = self.index(block, reference.strides[axis])?;
            let contribution = append(block, arith::muli(coordinate, stride, self.location)?)?;
            offset = append(block, arith::addi(offset, contribution, self.location)?)?;
        }
        Ok((offset, valid))
    }

    /// Evaluates a single lane of a reference read. Branch before loading so masked lanes and clipped tiles
    /// cannot issue speculative out-of-bounds accesses, including when fused into another operation.
    fn read_element(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        reference: &Reference<'c, 't>,
        index: KernelValue<'c, 't>,
        other: Option<&Buffer<'c, 't>>,
        mask: Option<&Buffer<'c, 't>>,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let (offset, mut valid) = self.address(block, reference, index)?;
        if let Some(mask) = mask {
            let selected = self.load(block, mask, index)?;
            valid = append(block, arith::andi(valid, selected, self.location)?)?;
        }
        let mut selected = self.context.block::<TypeRef<'c, 't>, UnknownLocationRef<'c, 't>>(&[]);
        let value = self.load(&mut selected, &reference.buffer, offset)?;
        selected.append_operation(scf::r#yield(&[value], self.location)?)?;
        let mut unselected = self.context.block::<TypeRef<'c, 't>, UnknownLocationRef<'c, 't>>(&[]);
        let data_type = reference.buffer.r#type.data_type();
        let fallback = if let Some(other) = other {
            let other_index = if other.r#type.rank() == 0 { self.index(&mut unselected, 0)? } else { index };
            self.load(&mut unselected, other, other_index)?
        } else {
            self.literal(&mut unselected, data_type, 0)?
        };
        unselected.append_operation(scf::r#yield(&[fallback], self.location)?)?;
        append(
            block,
            scf::r#if(
                valid,
                &[element_type(self.context, data_type)?],
                selected.try_into()?,
                Some(unselected.try_into()?),
                self.location,
            )?,
        )
    }

    /// Issue independent global loads for a dynamically indexed `BF16` matrix before consuming the results. Bound the
    /// number of live values per lane. Only expand complete groups so each element has the same owner as in the
    /// distributed loop. Keep the expansion out of statically unrolled loads, where duplicating it for every tile would
    /// increase compilation cost.
    fn read_matrix(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        reference: &Reference<'c, 't>,
        output: &Buffer<'c, 't>,
    ) -> Result<(), Error> {
        let count = output.r#type.element_count()?.unwrap();
        let lanes = self.synchronization.as_ref().unwrap()[0].participants().get() as usize;
        if !matches!(reference.buffer.storage, Storage::Global(_))
            || reference.shape.len() != 2
            || output.r#type.data_type() != DataType::BF16
            || !count.is_multiple_of(lanes)
            || !(2..=8).contains(&(count / lanes))
        {
            return self.read(block, reference, output, None, None);
        }
        self.record_copy_read(reference)?;
        let mut values = Vec::with_capacity(count / lanes);
        for offset in (0..count).step_by(lanes) {
            let offset = self.index(block, offset)?;
            let index = append(block, arith::addi(self.thread, offset, self.location)?)?;
            values.push((index, self.read_element(block, reference, index, None, None)?));
        }
        for (index, value) in values {
            self.store(block, output, index, value)?;
        }
        self.barrier(block)
    }

    /// Reads valid lanes and selects explicit padding in a control-flow branch for all invalid lanes.
    fn read(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        reference: &Reference<'c, 't>,
        output: &Buffer<'c, 't>,
        other: Option<&Buffer<'c, 't>>,
        mask: Option<&Buffer<'c, 't>>,
    ) -> Result<(), Error> {
        self.record_copy_read(reference)?;
        self.distributed(block, output.r#type.element_count()?.unwrap(), |lowering, body, index| {
            let value = lowering.read_element(body, reference, index, other, mask)?;
            lowering.store(body, output, index, value)
        })?;
        self.barrier(block)
    }

    /// Restricts a global write or read-modify-write to the first block. Each block owns its local storage.
    fn write_address(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        reference: &Reference<'c, 't>,
        index: KernelValue<'c, 't>,
    ) -> Result<(KernelValue<'c, 't>, KernelValue<'c, 't>), Error> {
        let (offset, mut valid) = self.address(block, reference, index)?;
        if let Some(rank) = self.cluster_rank.filter(|_| matches!(reference.buffer.storage, Storage::Global(_))) {
            let zero = self.index(block, 0)?;
            let leader =
                append(block, arith::cmpi(rank, zero, arith::IntegerComparisonPredicate::Equal, self.location)?)?;
            valid = append(block, arith::andi(valid, leader, self.location)?)?;
        }
        Ok((offset, valid))
    }

    /// Publishes disjoint valid lanes of a reference write and makes shared destinations visible to the CTA.
    fn write(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        reference: &Reference<'c, 't>,
        input: &Buffer<'c, 't>,
        mask: Option<&Buffer<'c, 't>>,
    ) -> Result<(), Error> {
        self.distributed(block, input.r#type.element_count()?.unwrap(), |lowering, body, index| {
            let (offset, mut valid) = lowering.write_address(body, reference, index)?;
            if let Some(mask) = mask {
                let selected = lowering.load(body, mask, index)?;
                valid = append(body, arith::andi(valid, selected, lowering.location)?)?;
            }
            let mut selected = lowering.context.block::<TypeRef<'c, 't>, UnknownLocationRef<'c, 't>>(&[]);
            let value = lowering.load(&mut selected, input, index)?;
            lowering.store(&mut selected, &reference.buffer, offset, value)?;
            selected.append_operation(scf::r#yield(&[], lowering.location)?)?;
            body.append_operation(scf::r#if(valid, &[], selected.try_into()?, None, lowering.location)?)?;
            Ok(())
        })?;
        self.barrier(block)
    }

    /// Broadcasts `update` into the valid elements of the view. Each lane owns its elements for the entire
    /// read, addition and write. Concurrent updates from other programs require an atomic operation.
    fn add_update(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        reference: &Reference<'c, 't>,
        update: &Buffer<'c, 't>,
    ) -> Result<(), Error> {
        let update_shape = shape(&update.r#type)?;
        let data_type = reference.buffer.r#type.data_type();
        self.distributed(block, element_count(&reference.shape), |lowering, body, index| {
            let (offset, valid) = lowering.write_address(body, reference, index)?;
            let mut selected = lowering.context.block::<TypeRef<'c, 't>, UnknownLocationRef<'c, 't>>(&[]);

            // Unit and missing leading update axes broadcast, as they do for the elementwise array operations.
            let source = if update_shape == reference.shape {
                index
            } else {
                let coordinates = lowering.coordinates(&mut selected, index, &reference.shape)?;
                let leading = reference.shape.len() - update_shape.len();
                let mut source_coordinates = Vec::with_capacity(update_shape.len());
                for (axis, extent) in update_shape.iter().enumerate() {
                    source_coordinates.push(if *extent == 1 {
                        lowering.index(&mut selected, 0)?
                    } else {
                        coordinates[leading + axis]
                    });
                }
                lowering.flat_index(&mut selected, &source_coordinates, &update_shape)?
            };
            let current = lowering.load(&mut selected, &reference.buffer, offset)?;
            let addend = lowering.load(&mut selected, update, source)?;
            let sum = lowering.add(&mut selected, data_type, current, addend)?;
            lowering.store(&mut selected, &reference.buffer, offset, sum)?;
            selected.append_operation(scf::r#yield(&[], lowering.location)?)?;
            body.append_operation(scf::r#if(valid, &[], selected.try_into()?, None, lowering.location)?)?;
            Ok(())
        })?;
        self.barrier(block)
    }

    /// Stores the validity of every element of a reference view, which is the predicate that [`Self::read`] and
    /// [`Self::write`] check before accessing that element, into a Boolean output, without accessing the view.
    fn window_mask(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        reference: &Reference<'c, 't>,
        output: &Buffer<'c, 't>,
    ) -> Result<(), Error> {
        self.distributed(block, output.r#type.element_count()?.unwrap(), |lowering, body, index| {
            let (_, valid) = lowering.address(body, reference, index)?;
            lowering.store(body, output, index, valid)
        })?;
        self.barrier(block)
    }

    /// Copies a complete immutable value into an independently allocated destination before publishing it.
    fn copy(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        source: &Buffer<'c, 't>,
        destination: &Buffer<'c, 't>,
    ) -> Result<(), Error> {
        if matches!(source.storage, Storage::Shared(_)) && source.memref() == destination.memref() {
            return Ok(());
        }
        self.distributed(block, destination.r#type.element_count()?.unwrap(), |lowering, body, index| {
            let value = lowering.load(body, source, index)?;
            lowering.store(body, destination, index, value)
        })?;
        self.barrier(block)
    }

    /// Replays one canonical region, preserving its local identities and ordered reference effects.
    fn region<Extension: KernelExtension + Into<GpuOperation>>(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        plan: &Plan,
        region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
        inputs: &[Lowered<'c, 't>],
    ) -> Result<Vec<Lowered<'c, 't>>, Error> {
        let mut values = vec![None; region.atoms().len()];
        for (id, input) in region.input_ids().iter().zip(inputs) {
            values[id.index()] = Some(input.clone());
        }
        for (index, atom) in region.atoms().iter().enumerate() {
            if let Atom::Constant(value) = atom {
                values[index] = Some(match value {
                    ArrayIrValue::Dimension(value) => Lowered::Dimension(self.index(block, value.extent())?),
                    ArrayIrValue::Array(value) if validation::index_literal(value) => {
                        let scalar = self.literal(block, DataType::I64, value.elements::<i64>()?[0] as u64)?;
                        Lowered::Array(Buffer {
                            owner: ValueId::new(region.id(), AtomId::new(index)),
                            storage: Storage::View(Rc::new(ScalarView::Index(scalar))),
                            r#type: value.r#type().into_owned(),
                        })
                    }
                    ArrayIrValue::Array(value) => {
                        let buffer = self.storage[&ValueId::new(region.id(), AtomId::new(index))].clone();
                        self.array(
                            block,
                            &ArrayOperation::Constant(ConstantOperation::new(value.clone())),
                            &[],
                            &buffer,
                        )?;
                        self.barrier(block)?;
                        Lowered::Array(buffer)
                    }
                    ArrayIrValue::Reference(_) => {
                        return Err(Error::Unsupported {
                            operation: "constant",
                            reason: "captured references are not kernel arguments".to_owned(),
                        });
                    }
                });
            }
        }
        let mut lower = |instruction_index: usize| {
            let instruction = &region.instructions()[instruction_index];
            self.current_instruction = Some(InstructionId::new(region.id(), instruction_index));
            let mut inputs =
                instruction.inputs().iter().map(|id| values[id.index()].clone().unwrap()).collect::<Vec<_>>();
            let operation = instruction.operation();

            // A partial wait cannot be moved into a nested path. Drain before any nonuniform region
            // or native operation with an independent synchronization protocol.
            if !self.copy_groups.is_empty()
                && (!instruction.regions().is_empty() || matches!(operation, KernelOperation::Extension(_)))
            {
                // An admitted pair of operand reads ends at its matrix wait. Drain the producers here, then use
                // that wait's CTA barrier to publish the snapshots and the completed matrix work together.
                let prefetch = self.copy_groups.iter().all(|(owner, _)| plan.matrix.prefetches.contains(owner));
                self.wait_groups(block, 0)?;
                if !prefetch {
                    self.barrier(block)?;
                }
            }

            // Resolve each access path before lowering the memory operation. Dynamic bindings are trailing inputs.
            // Replace the base reference with its view and remove those bindings before dispatch.
            let mut has_reference_access = false;
            for (input_index, descriptor) in
                validated_reference_access_descriptors(operation, instruction.inputs().len())?.iter().enumerate()
            {
                if let Some(descriptor) = descriptor {
                    has_reference_access = true;

                    // Empty paths also describe references with specialized storage, such as tensor memory.
                    // Async copies resolve their source selection separately to preserve the physical rank.
                    if descriptor.transforms().is_empty() || matches!(operation, KernelOperation::AsyncCopy(_)) {
                        continue;
                    }
                    inputs[input_index] = Lowered::Reference(self.apply_transforms(
                        block,
                        inputs[input_index].reference(),
                        descriptor.transforms(),
                        &inputs[descriptor.bindings()],
                    )?);
                }
            }
            if has_reference_access && !matches!(operation, KernelOperation::AsyncCopy(_)) {
                inputs.truncate(operation.base_input_count());
            }

            let output_ids =
                instruction.outputs().iter().map(|atom| ValueId::new(region.id(), *atom)).collect::<Vec<_>>();
            let direct =
                |id| plan.matrix.direct.get(&id).map(|input| values[input.index()].as_ref().unwrap().reference());
            let output_buffers = output_ids
                .iter()
                .map(|id| {
                    if let Some(window) = direct(*id) {
                        Some(window.buffer.clone())
                    } else if let Some(input) = plan.accumulator(*id) {
                        Some(values[input.index()].as_ref().unwrap().array().clone())
                    } else {
                        self.storage.get(plan.matrix.slots.get(id).unwrap_or(id)).cloned()
                    }
                })
                .collect::<Vec<_>>();
            let output = || output_buffers[0].as_ref().unwrap();
            let view = |position: usize, expression| {
                let r#type = region.atoms()[instruction.outputs()[position].index()].r#type();
                let ArrayIrType::Array(r#type) = r#type.as_ref() else { unreachable!() };
                Lowered::Array(Buffer {
                    owner: output_ids[position],
                    storage: Storage::View(Rc::new(expression)),
                    r#type: r#type.clone(),
                })
            };

            let results = match instruction.operation() {
                KernelOperation::Portable(ArrayIrOperation::Assert(_))
                | KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Assert(_))) => {
                    return Err(Error::Unsupported {
                        operation: "assert",
                        reason: "runtime assertions require native failure propagation".to_owned(),
                    });
                }
                KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Constant(constant)))
                    if validation::index_literal(constant.value()) =>
                {
                    let bits = constant.value().elements::<i64>()?[0] as u64;
                    vec![view(0, ScalarView::Index(self.literal(block, DataType::I64, bits)?))]
                }
                KernelOperation::Portable(ArrayIrOperation::Array(
                    operation @ (ArrayOperation::Add(_) | ArrayOperation::Mul(_)),
                )) if output_buffers[0].is_none()
                    && let Some(left) = inputs[0].uniform_index()
                    && let Some(right) = inputs[1].uniform_index() =>
                {
                    let result = match operation {
                        ArrayOperation::Add(_) => append(block, arith::addi(left, right, self.location)?)?,
                        _ => append(block, arith::muli(left, right, self.location)?)?,
                    };
                    vec![view(0, ScalarView::Index(result))]
                }
                KernelOperation::Portable(ArrayIrOperation::Array(operation)) if output_buffers[0].is_none() => {
                    let inputs = inputs.iter().map(|input| input.array().clone()).collect();
                    vec![view(0, ScalarView::Array { operation: operation.clone(), inputs })]
                }
                KernelOperation::Portable(ArrayIrOperation::Array(operation)) => {
                    let arrays = inputs.iter().map(|input| input.array().clone()).collect::<Vec<_>>();
                    if let Some(scratch) = self.instruction_scratch.get(&self.current_instruction.unwrap()).cloned() {
                        let scales = if let ArrayOperation::ScaledDot(operation) = operation {
                            [
                                operation.has_lhs_scale().then(|| &arrays[2]),
                                operation.has_rhs_scale().then(|| &arrays[2 + usize::from(operation.has_lhs_scale())]),
                            ]
                        } else {
                            [None, None]
                        };
                        self.wgmma(block, &arrays[..2], output(), &[scratch[0], scratch[1]], self.mma_stages, scales)?;
                    } else {
                        self.array(block, operation, &arrays, output())?;
                        if !validation::overlaps_tensor_memory(region.instructions(), instruction_index) {
                            self.barrier(block)?;
                        }
                    }
                    vec![Lowered::Array(output().clone())]
                }
                KernelOperation::Extension(extension) => match extension.clone().into() {
                    GpuOperation::Tmem(operation) => match operation {
                        TmemOperation::Allocate { columns, .. } => vec![Lowered::Tmem(self.tmem_allocate(
                            block,
                            output_ids[0],
                            usize::from(columns),
                            output().memref(),
                            None,
                        )?)],
                        TmemOperation::AllocateScales { rows, blocks, data_type } => {
                            let scale_signs = if data_type == DataType::F8E4M3FN {
                                Some(Buffer {
                                    owner: output_ids[0],
                                    storage: Storage::Shared(
                                        self.instruction_scratch[&self.current_instruction.unwrap()][0],
                                    ),
                                    r#type: ArrayType::new_static(
                                        DataType::U8,
                                        [usize::from(rows), usize::from(blocks)],
                                    ),
                                })
                            } else {
                                None
                            };
                            vec![Lowered::Tmem(self.tmem_allocate(
                                block,
                                output_ids[0],
                                tmem::scale_columns(usize::from(rows), usize::from(blocks))?,
                                output().memref(),
                                scale_signs,
                            )?)]
                        }
                        TmemOperation::CopyScales => {
                            let Lowered::Tmem(destination) = &inputs[1] else { unreachable!() };
                            vec![Lowered::TmemToken(self.tmem_scale_copy(
                                block,
                                inputs[0].array(),
                                destination,
                                output_ids[0],
                                output().memref(),
                                plan.matrix.partitioned.contains(&ValueId::new(region.id(), instruction.inputs()[1])),
                            )?)]
                        }
                        TmemOperation::Mma { accumulate }
                        | TmemOperation::MmaBlockScaled { accumulate }
                        | TmemOperation::MmaNvfp4 { accumulate } => {
                            let scaled = !matches!(operation, TmemOperation::Mma { .. });
                            let Lowered::Tmem(destination) = &inputs[if scaled { 4 } else { 2 }] else {
                                unreachable!()
                            };
                            let scales = if scaled {
                                let (Lowered::Tmem(left), Lowered::Tmem(right)) = (&inputs[2], &inputs[3]) else {
                                    unreachable!()
                                };
                                Some([left.clone(), right.clone()])
                            } else {
                                None
                            };
                            let id = self.current_instruction.unwrap();
                            let transport = plan.matrix.transports.get(&id).unwrap_or(&id);
                            let scratch = self.instruction_scratch[transport].clone();
                            let mut operand = |index: usize| {
                                let id = ValueId::new(region.id(), instruction.inputs()[index]);
                                match direct(id) {
                                    Some(window) => Ok(window.clone()),
                                    None => self.reference(block, inputs[index].array().clone()),
                                }
                            };
                            let operands = [operand(0)?, operand(1)?];
                            vec![Lowered::TmemToken(self.tmem_mma(
                                block,
                                &operands,
                                destination,
                                output_ids[0],
                                output().memref(),
                                &[scratch[0], scratch[1]],
                                accumulate,
                                scales.as_ref(),
                            )?)]
                        }
                        TmemOperation::Commit => {
                            // Update the canonical token so the matching wait observes this commit.
                            let Some(Lowered::TmemToken(token)) = &mut values[instruction.inputs()[0].index()] else {
                                unreachable!()
                            };
                            self.tmem_commit(block, token)?;
                            Vec::new()
                        }
                        TmemOperation::Wait => {
                            let Lowered::TmemToken(token) = &inputs[0] else { unreachable!() };
                            self.tmem_wait(block, token.clone())?;
                            Vec::new()
                        }
                        TmemOperation::Load => {
                            let Lowered::Tmem(source) = &inputs[0] else { unreachable!() };
                            let destination = match direct(output_ids[0]) {
                                Some(window) => window.clone(),
                                None => self.reference(block, output().clone())?,
                            };
                            self.tmem_load(block, source, &destination)?;
                            vec![Lowered::Array(output().clone())]
                        }
                        TmemOperation::Release => {
                            let Lowered::Tmem(source) = &inputs[0] else { unreachable!() };
                            self.tmem_release(block, source.clone())?;
                            Vec::new()
                        }
                    },
                    GpuOperation::Wgmma => {
                        let arrays = inputs.iter().map(|input| input.array().clone()).collect::<Vec<_>>();
                        let scratch = self.instruction_scratch[&self.current_instruction.unwrap()].clone();
                        self.wgmma(block, &arrays, output(), &[scratch[0], scratch[1]], self.mma_stages, [None, None])?;
                        vec![Lowered::Array(output().clone())]
                    }
                    GpuOperation::Nvfp4 { tensor_scale } => {
                        let arrays = inputs.iter().map(|input| input.array().clone()).collect::<Vec<_>>();
                        self.nvfp4(block, &arrays, output(), tensor_scale)?;
                        vec![Lowered::Array(output().clone())]
                    }
                    GpuOperation::Nvfp4Sparse { tensor_scale } => {
                        let arrays = inputs.iter().map(|input| input.array().clone()).collect::<Vec<_>>();
                        self.nvfp4_sparse(block, &arrays, output(), tensor_scale)?;
                        vec![Lowered::Array(output().clone())]
                    }
                },
                KernelOperation::Portable(ArrayIrOperation::Dimension(operation)) => self
                    .dimension(block, operation, &inputs.iter().map(Lowered::dimension).collect::<Vec<_>>())?
                    .into_iter()
                    .map(Lowered::Dimension)
                    .collect(),
                KernelOperation::Portable(ArrayIrOperation::DimensionSize(operation)) => {
                    vec![Lowered::Dimension(self.index(block, operation.input_dimension().value().unwrap())?)]
                }
                KernelOperation::Portable(ArrayIrOperation::DimensionFromScalar(operation)) => {
                    let value = self.load_index_scalar(block, inputs[0].array())?;
                    let data_type = inputs[0].array().r#type.data_type();
                    let signed = matches!(data_type, DataType::I32 | DataType::I64);
                    let range = operation.input_extent_range(data_type).ok_or_else(|| Error::Unsupported {
                        operation: operation.name(),
                        reason: "no input scalar satisfies the declared dimension bounds".into(),
                    })?;
                    if !operation.is_infallible_for(data_type) {
                        let lower = self.literal(block, DataType::I64, *range.start() as u64)?;
                        let upper = self.literal(block, DataType::I64, *range.end() as u64)?;
                        let below = append(
                            block,
                            arith::cmpi(
                                value,
                                lower,
                                if signed {
                                    arith::IntegerComparisonPredicate::SignedLessThan
                                } else {
                                    arith::IntegerComparisonPredicate::UnsignedLessThan
                                },
                                self.location,
                            )?,
                        )?;
                        let above = append(
                            block,
                            arith::cmpi(
                                value,
                                upper,
                                if signed {
                                    arith::IntegerComparisonPredicate::SignedGreaterThan
                                } else {
                                    arith::IntegerComparisonPredicate::UnsignedGreaterThan
                                },
                                self.location,
                            )?,
                        )?;
                        let invalid = append(block, arith::ori(below, above, self.location)?)?;
                        let mut failure = self.context.block::<TypeRef<'c, 't>, UnknownLocationRef<'c, 't>>(&[]);
                        failure.append_operation(llvm::intr_trap(self.location)?)?;
                        failure.append_operation(scf::r#yield(&[], self.location)?)?;
                        block.append_operation(scf::r#if(invalid, &[], failure.try_into()?, None, self.location)?)?;
                    }
                    vec![Lowered::Dimension(append(
                        block,
                        arith::index_cast(value, self.context.index_type(), self.location)?,
                    )?)]
                }
                KernelOperation::Portable(ArrayIrOperation::DimensionToScalar(_)) => {
                    let value = append(
                        block,
                        arith::index_cast(
                            inputs[0].dimension(),
                            self.context.signless_integer_type(64),
                            self.location,
                        )?,
                    )?;
                    self.distributed(block, 1, |lowering, body, index| lowering.store(body, output(), index, value))?;
                    self.barrier(block)?;
                    vec![Lowered::Array(output().clone())]
                }
                KernelOperation::Portable(ArrayIrOperation::Compare(operation)) => {
                    // Dimensions are nonnegative index values, so they compare as unsigned integers.
                    let predicate = match operation.direction() {
                        ComparisonDirection::Equal => arith::IntegerComparisonPredicate::Equal,
                        ComparisonDirection::NotEqual => arith::IntegerComparisonPredicate::NotEqual,
                        ComparisonDirection::LessThan => arith::IntegerComparisonPredicate::UnsignedLessThan,
                        ComparisonDirection::LessThanOrEqual => {
                            arith::IntegerComparisonPredicate::UnsignedLessThanOrEqual
                        }
                        ComparisonDirection::GreaterThan => arith::IntegerComparisonPredicate::UnsignedGreaterThan,
                        ComparisonDirection::GreaterThanOrEqual => {
                            arith::IntegerComparisonPredicate::UnsignedGreaterThanOrEqual
                        }
                    };
                    let value = append(
                        block,
                        arith::cmpi(inputs[0].dimension(), inputs[1].dimension(), predicate, self.location)?,
                    )?;
                    self.distributed(block, 1, |lowering, body, index| lowering.store(body, output(), index, value))?;
                    self.barrier(block)?;
                    vec![Lowered::Array(output().clone())]
                }
                KernelOperation::Portable(
                    ArrayIrOperation::ReferenceRead(_) | ArrayIrOperation::ReferenceFreeze(_),
                ) => {
                    // A dynamic view supplied trailing index bindings before resolving the access path.
                    if plan.matrix.prefetches.contains(&output_ids[0]) {
                        let source = self.copy_source(block, inputs[0].reference(), &[], &[])?;
                        let destination = self.reference(block, output().clone())?;
                        self.issue_copy(block, &source, &destination, output_ids[0], Some(plan.producers))?;
                    } else if instruction.inputs().len() > inputs.len() {
                        self.read_matrix(block, inputs[0].reference(), output())?;
                    } else if !plan.matrix.direct.contains_key(&output_ids[0]) {
                        self.read(block, inputs[0].reference(), output(), None, None)?;
                    }
                    vec![Lowered::Array(output().clone())]
                }
                KernelOperation::Portable(ArrayIrOperation::ReferenceWrite(_)) => {
                    if !plan.matrix.direct.contains_key(&ValueId::new(region.id(), instruction.inputs()[1])) {
                        self.write(block, inputs[0].reference(), inputs[1].array(), None)?;
                    }
                    vec![]
                }
                KernelOperation::Portable(ArrayIrOperation::ReferenceSwap(_)) | KernelOperation::MaskedSwap(_) => {
                    let mask = inputs.get(2).map(Lowered::array);
                    let old = output_buffers[0].as_ref();
                    if let Some(old) = old {
                        self.read(block, inputs[0].reference(), old, inputs.get(3).map(Lowered::array), mask)?;
                    }
                    self.write(block, inputs[0].reference(), inputs[1].array(), mask)?;
                    old.cloned().map(Lowered::Array).into_iter().collect()
                }
                KernelOperation::Portable(ArrayIrOperation::ReferenceAddUpdate(_)) => {
                    self.add_update(block, inputs[0].reference(), inputs[1].array())?;
                    vec![]
                }
                KernelOperation::Portable(ArrayIrOperation::ReferenceAtomicAddUpdate(_)) => {
                    let destination = inputs[0].reference();
                    self.with_participants(block, false, true, |lowering, body| {
                        let zero = lowering.index(body, 0)?;
                        let update = lowering.load(body, inputs[1].array(), zero)?;
                        body.append_operation(memref::atomic_rmw(
                            arith::AtomicRmwKind::AddFloat,
                            update,
                            destination.buffer.memref(),
                            &[destination.offset],
                            lowering.location,
                        )?)?;
                        Ok(())
                    })?;
                    self.barrier(block)?;
                    vec![]
                }
                KernelOperation::Scratch(_) => vec![Lowered::Reference(self.reference(block, output().clone())?)],
                KernelOperation::AsyncCopy(operation) => {
                    let source =
                        self.copy_source(block, inputs[0].reference(), operation.source_transforms(), &inputs[2..])?;
                    vec![Lowered::Token(self.async_copy(block, &source, inputs[1].reference(), output_ids[0])?)]
                }
                KernelOperation::Wait(_) => {
                    for input in &inputs {
                        let Lowered::Token(token) = input else { unreachable!() };
                        self.wait(block, *token)?;
                    }
                    vec![]
                }
                KernelOperation::TileLoad(operation) => {
                    let rank = operation.block_shape().len();
                    let starts = inputs[1..rank + 1].iter().map(Lowered::dimension).collect::<Vec<_>>();
                    let window = self.window(block, inputs[0].reference(), &starts, operation.block_shape())?;
                    let padding = inputs[rank + 1].array();
                    if let Some(output) = &output_buffers[0] {
                        self.read(block, &window, output, Some(padding), None)?;
                        vec![Lowered::Array(output.clone())]
                    } else {
                        vec![view(0, ScalarView::Tile { window, padding: padding.clone() })]
                    }
                }
                KernelOperation::TileStore(operation) => {
                    let rank = operation.block_shape().len();
                    let starts = inputs[1..rank + 1].iter().map(Lowered::dimension).collect::<Vec<_>>();
                    let window = self.window(block, inputs[0].reference(), &starts, operation.block_shape())?;
                    self.write(block, &window, inputs[rank + 1].array(), None)?;
                    vec![]
                }
                KernelOperation::MaskedLoad(_) => {
                    self.read(
                        block,
                        inputs[0].reference(),
                        output(),
                        Some(inputs[2].array()),
                        Some(inputs[1].array()),
                    )?;
                    vec![Lowered::Array(output().clone())]
                }
                KernelOperation::MaskedStore(_) => {
                    self.write(block, inputs[0].reference(), inputs[1].array(), Some(inputs[2].array()))?;
                    vec![]
                }
                KernelOperation::WindowMask(mask) => {
                    // Computing validity has no memory effect, so the access descriptors leave the view intact.
                    let Lowered::Reference(reference) = &inputs[0] else {
                        return Err(Error::Unsupported {
                            operation: instruction.operation().name(),
                            reason: "window masks require an ordinary memory reference".to_owned(),
                        });
                    };
                    let view = self.apply_transforms(block, reference, mask.transforms(), &inputs[1..])?;
                    self.window_mask(block, &view, output())?;
                    vec![Lowered::Array(output().clone())]
                }
                KernelOperation::Portable(ArrayIrOperation::Condition(_)) => {
                    self.condition(block, plan, region, instruction, &inputs, output_buffers)?
                }
                KernelOperation::Portable(ArrayIrOperation::While(_)) => {
                    self.while_loop(block, plan, region, instruction_index, inputs, &output_buffers)?
                }
                operation => {
                    return Err(Error::Unsupported {
                        operation: operation.name(),
                        reason: "operation has no baseline GPU lowering".to_owned(),
                    });
                }
            };
            for (id, result) in instruction.outputs().iter().zip(results) {
                values[id.index()] = Some(result);
            }
            Ok(())
        };
        for (index, instruction) in region.instructions().iter().enumerate() {
            let id = InstructionId::new(region.id(), index);
            lower(index).map_err(|error| error.at_instruction(id, instruction.provenance()))?;
        }
        Ok(region.output_ids().iter().map(|id| values[id.index()].clone().unwrap()).collect())
    }

    /// Reads the shared predicate in every lane before an empty branch or a loop backedge can reuse it.
    fn predicate(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        input: &Buffer<'c, 't>,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let zero = self.index(block, 0)?;
        let predicate = self.load(block, input, zero)?;
        if matches!(input.storage, Storage::Shared(_)) {
            self.barrier(block)?;
        }
        Ok(predicate)
    }

    /// Emits both branches and publishes the selected results in their common destinations.
    fn condition<Extension: KernelExtension + Into<GpuOperation>>(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        plan: &Plan,
        region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
        instruction: &Instruction<KernelOperation<Extension>>,
        inputs: &[Lowered<'c, 't>],
        output_buffers: Vec<Option<Buffer<'c, 't>>>,
    ) -> Result<Vec<Lowered<'c, 't>>, Error> {
        let predicate = self.predicate(block, inputs[0].array())?;
        let mut branches = Vec::new();
        for id in instruction.regions() {
            let mut branch = self.context.block::<TypeRef<'c, 't>, UnknownLocationRef<'c, 't>>(&[]);
            let results = self.region(&mut branch, plan, region.with_id(*id)?, &inputs[1..])?;
            for (result, destination) in results.iter().zip(&output_buffers) {
                self.copy(&mut branch, result.array(), destination.as_ref().unwrap())?;
            }
            branch.append_operation(scf::r#yield(&[], self.location)?)?;
            branches.push(branch.try_into()?);
        }
        let otherwise = branches.pop().unwrap();
        let selected = branches.pop().unwrap();
        block.append_operation(scf::r#if(predicate, &[], selected, Some(otherwise), self.location)?)?;
        Ok(output_buffers.into_iter().map(|buffer| Lowered::Array(buffer.unwrap())).collect())
    }

    /// Lowers a proven induction range directly, otherwise evaluating the predicate up to its semantic bound.
    fn while_loop<Extension: KernelExtension + Into<GpuOperation>>(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        plan: &Plan,
        region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
        instruction_index: usize,
        mut carries: Vec<Lowered<'c, 't>>,
        output_buffers: &[Option<Buffer<'c, 't>>],
    ) -> Result<Vec<Lowered<'c, 't>>, Error> {
        let instruction = &region.instructions()[instruction_index];
        let counted = plan.counted_loop(InstructionId::new(region.id(), instruction_index));
        let source_body = region.with_id(instruction.regions()[1])?;
        let induction = counted.as_ref().map(|&(position, _)| position);

        for (position, (carry, destination)) in carries.iter_mut().zip(output_buffers).enumerate() {
            if Some(position) != induction
                && let Lowered::Array(source) = carry
            {
                let destination = destination.as_ref().unwrap();
                self.copy(block, source, destination)?;
                *source = destination.clone();
            }
        }

        if let Some((position, range)) = counted {
            // An empty or truncated range still returns its final induction value. Every lane sees the same `I64`
            // argument. Neither the source predicate nor the unit increment needs a CTA barrier.
            let lower = self.literal(block, DataType::I64, range.start as u64)?;
            let upper = self.literal(block, DataType::I64, range.end as u64)?;
            let step = self.literal(block, DataType::I64, 1)?;
            let mut body = self.context.block(&[(self.context.signless_integer_type(64).as_ref(), self.location)]);
            let atom = instruction.outputs()[position];
            let r#type = region.atoms()[atom.index()].r#type();
            let ArrayIrType::Array(r#type) = r#type.as_ref() else { unreachable!() };
            let index = |value| {
                Lowered::Array(Buffer {
                    owner: ValueId::new(region.id(), atom),
                    storage: Storage::View(Rc::new(ScalarView::Index(value))),
                    r#type: r#type.clone(),
                })
            };
            carries[position] = index(body.argument(0)?.as_ref());
            self.loop_body(&mut body, plan, source_body, &carries, induction)?;
            body.append_operation(scf::r#yield(&[], self.location)?)?;
            block.append_operation(scf::r#for(lower, upper, step, &[], false, body.try_into()?, self.location)?)?;
            carries[position] = index(upper);
        } else {
            let KernelOperation::Portable(ArrayIrOperation::While(operation)) = instruction.operation() else {
                unreachable!()
            };
            let initial = self.index(block, 0)?;
            let bound = self.index(block, operation.iteration_bound().unwrap())?;
            let index_type = self.context.index_type().as_ref();
            let mut condition = self.context.block(&[(index_type, self.location)]);
            let counter = condition.argument(0)?.as_ref();
            let within_bound = append(
                &mut condition,
                arith::cmpi(counter, bound, arith::IntegerComparisonPredicate::UnsignedLessThan, self.location)?,
            )?;

            // Reaching the bound skips the source condition and all its reference effects.
            let mut evaluate = self.context.block::<TypeRef<'c, 't>, UnknownLocationRef<'c, 't>>(&[]);
            let predicate = self.region(&mut evaluate, plan, region.with_id(instruction.regions()[0])?, &carries)?;
            let predicate = self.predicate(&mut evaluate, predicate[0].array())?;
            evaluate.append_operation(scf::r#yield(&[predicate], self.location)?)?;
            let mut finished = self.context.block::<TypeRef<'c, 't>, UnknownLocationRef<'c, 't>>(&[]);
            let boolean_type = self.context.signless_integer_type(1);
            let no = append(
                &mut finished,
                arith::constant(self.context.integer_attribute(boolean_type, 0), self.location)?,
            )?;
            finished.append_operation(scf::r#yield(&[no], self.location)?)?;
            let predicate = append(
                &mut condition,
                scf::r#if(
                    within_bound,
                    &[boolean_type.as_ref()],
                    evaluate.try_into()?,
                    Some(finished.try_into()?),
                    self.location,
                )?,
            )?;
            condition.append_operation(scf::condition(predicate, &[counter], self.location)?)?;

            let mut body = self.context.block(&[(index_type, self.location)]);
            let counter = body.argument(0)?.as_ref();
            self.loop_body(&mut body, plan, source_body, &carries, None)?;
            let one = self.index(&mut body, 1)?;
            let next_counter = append(&mut body, arith::addi(counter, one, self.location)?)?;
            body.append_operation(scf::r#yield(&[next_counter], self.location)?)?;
            block.append_operation(scf::r#while(
                &[initial],
                &[index_type],
                condition.try_into()?,
                body.try_into()?,
                self.location,
            )?)?;
        }
        Ok(carries)
    }

    /// Applies simultaneous updates. A forwarded input can be overwritten by another carry, so preserve it
    /// in the snapshot reserved by the storage plan. Only an exclusive update can reuse the entering storage.
    fn loop_body<Extension: KernelExtension + Into<GpuOperation>>(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        plan: &Plan,
        body: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
        carries: &[Lowered<'c, 't>],
        induction: Option<usize>,
    ) -> Result<(), Error> {
        let results = self.region(block, plan, body, carries)?;
        for (&input, carry) in body.input_ids().iter().zip(carries) {
            if let Some(snapshot) = self.storage.get(&ValueId::new(body.id(), input)).cloned() {
                self.copy(block, carry.array(), &snapshot)?;
            }
        }
        let updates = body.input_ids().iter().zip(body.output_ids());
        for (position, (((input, output), carry), result)) in updates.zip(carries).zip(&results).enumerate() {
            if Some(position) != induction && input != output {
                let source = if body.input_ids().contains(output) {
                    self.storage[&ValueId::new(body.id(), *output)].clone()
                } else {
                    result.array().clone()
                };
                self.copy(block, &source, carry.array())?;
            }
        }
        Ok(())
    }

    /// Widens a scalar before checking its dimension bounds or normalizing it as a dynamic reference index.
    /// Both operations preserve the input's signedness until their result fits the native index range.
    fn load_index_scalar(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        input: &Buffer<'c, 't>,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let zero = self.index(block, 0)?;
        let value = self.load(block, input, zero)?;
        let wide = self.context.signless_integer_type(64);
        match input.r#type.data_type() {
            DataType::I32 => append(block, arith::extsi(value, wide, self.location)?),
            DataType::U8 | DataType::U32 => append(block, arith::extui(value, wide, self.location)?),
            _ => Ok(value),
        }
    }

    /// Applies each transform to the preceding view, consuming its dynamic indices in source order.
    fn apply_transforms(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        source: &Reference<'c, 't>,
        transforms: &[ArrayReferenceTransform],
        mut bindings: &[Lowered<'c, 't>],
    ) -> Result<Reference<'c, 't>, Error> {
        let mut view = source.clone();
        for transform in transforms {
            let (indices, rest) = bindings.split_at(transform.binding_count());
            view = self.apply_transform(block, &view, transform, indices)?;
            bindings = rest;
        }
        Ok(view)
    }

    /// Composes canonical static slices and clamped indices without changing allocation ownership.
    fn apply_transform(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        source: &Reference<'c, 't>,
        transform: &ArrayReferenceTransform,
        inputs: &[Lowered<'c, 't>],
    ) -> Result<Reference<'c, 't>, Error> {
        match transform {
            ArrayReferenceTransform::Slice { axes } => {
                // A full slice leaves the address and validity unchanged.
                if is_whole_slice(axes, &source.shape) {
                    return Ok(source.clone());
                }
                let starts = axes.iter().map(|axis| self.index(block, axis.start())).collect::<Result<Vec<_>, _>>()?;
                let shape = axes.iter().map(|axis| axis.size()).collect::<Vec<_>>();
                self.window(block, source, &starts, &shape)
            }
            ArrayReferenceTransform::Index { axis, index } => {
                let index = match index {
                    ArrayReferenceTransformIndex::Static(index) => self.index(block, *index)?,
                    ArrayReferenceTransformIndex::Dynamic => {
                        let input = inputs[0].array();
                        let value = self.load_index_scalar(block, input)?;
                        let extent = source.shape[*axis] as u64;
                        let nonnegative = if matches!(input.r#type.data_type(), DataType::I32 | DataType::I64) {
                            // Negative indices count from the end of the axis once before clamping, exactly as the
                            // dynamic slices that reference discharge stages for this transform do.
                            let zero = self.literal(block, DataType::I64, 0)?;
                            let extent = self.literal(block, DataType::I64, extent)?;
                            let negative = append(
                                block,
                                arith::cmpi(
                                    value,
                                    zero,
                                    arith::IntegerComparisonPredicate::SignedLessThan,
                                    self.location,
                                )?,
                            )?;
                            let offset = append(block, arith::select(negative, extent, zero, self.location)?)?;
                            let value = append(block, arith::addi(value, offset, self.location)?)?;
                            append(block, arith::maxsi(value, zero, self.location)?)?
                        } else {
                            value
                        };
                        let maximum = self.literal(block, DataType::I64, extent - 1)?;
                        let clamped = append(block, arith::minui(nonnegative, maximum, self.location)?)?;
                        append(block, arith::index_castui(clamped, self.context.index_type(), self.location)?)?
                    }
                };
                let mut starts = vec![self.index(block, 0)?; source.shape.len()];
                starts[*axis] = index;
                let mut shape = source.shape.clone();
                shape[*axis] = 1;
                let mut result = self.window(block, source, &starts, &shape)?;
                result.shape.remove(*axis);
                result.strides.remove(*axis);
                let selected_valid = result.valid.remove(*axis);
                let zero = self.index(block, 0)?;
                let selected = append(
                    block,
                    arith::cmpi(selected_valid, zero, arith::IntegerComparisonPredicate::NotEqual, self.location)?,
                )?;
                result.predicate = Some(if let Some(predicate) = result.predicate {
                    append(block, arith::andi(predicate, selected, self.location)?)?
                } else {
                    selected
                });
                Ok(result)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;

    use pretty_assertions::assert_eq;
    use ryft_core::{
        AddOperation, ArrayElement, ArrayIrType, CastOperation, Condition, ConditionOperation, Context as CoreContext,
        Dimension, DimensionBounds, DimensionFromScalarOperation, DimensionToScalarOperation, DimensionType,
        DimensionValue, DimensionVariable, EffectClasses, GuardOperation, Layout, MAX_DIMENSION_EXTENT,
        NestedTracingContext, Placeholder, ProgramBuilder, ProgramError, ReferenceAtomicAddUpdate, ReferenceRead,
        ReferenceSwap, ReferenceWrite, ReferenceWriteOperation, RegionId, Reshape, StridedLayout, WhileOperation, bf16,
        f16,
    };
    use ryft_kernels::{
        AsyncCopyOperation, BlockMappingError, BoundaryPolicy, Grid, GridAxis, KernelCallOperation,
        KernelContextExtension, KernelDefinition, KernelInitializationError, KernelMemoryError, KernelParameter,
        KernelParameterAccess, MappingExpression, MaskedLoadOperation, ParameterWindow, ScratchOperation,
        TILE_LOAD_OPERATION_NAME, TILE_STORE_OPERATION_NAME, TileLoadOperation, TileStoreOperation, WaitOperation,
    };
    use ryft_macros::kernel;
    use ryft_mlir::dialects::nvgpu;
    use ryft_mlir::{
        Attribute, BlockArgumentRef, IntegerAttributeRef, OperationRef, OperationResultRef, Region, WalkOrder,
        WalkResult,
    };

    use super::*;

    /// Copies one complete mapped window into program-local scratch before publishing the result.
    #[kernel(crate = "ryft_kernels")]
    fn async_copy(
        #[input(data_type = F32, rank = 1)] input: &Array,
        #[output(data_type = F32, shape = [input.shape()[0]])] output: &mut Array,
    ) {
        let staging = scratch_aligned::<f32>([input.shape()[0]], 16);
        let token = input.copy_to(staging);
        token.wait();
        output.store(staging.load());
    }

    /// The compiler must publish each tile before this reduction reads it, including the final drain.
    #[kernel(crate = "ryft_kernels")]
    fn tile_sum<T: ArrayElement>(
        #[input(data_type = T, rank = 2)] input: &Array,
        #[output(data_type = F32, shape = [input.shape()[1]])] output: &mut Array,
    ) {
        let mut total = zeros::<f32>([input.shape()[1]]);
        #[pipeline(8)]
        for (_, tile) in input {
            total += tile as f32;
        }
        output.store(total);
    }

    /// Each iteration uses two body-local scratch allocations, consuming both before the next iteration.
    #[kernel(crate = "ryft_kernels", grid(batch = input.shape()[0]))]
    fn loop_copies<T: ArrayElement>(
        #[input(data_type = T, rank = 4, block = [1, input.shape()[1], 2, 4], index = [batch, 0, 0, 0])] input: &Array,
        #[output(data_type = F32, shape = [input.shape()[0], 2, 4], block = [1, 2, 4], index = [batch, 0, 0])]
        output: &mut Array,
    ) {
        let mut total = zeros::<f32>([2, 4]);
        #[pipeline(128, window = 2, stages = 2)]
        for (_, tile) in input.index(0, 0) {
            total += tile as f32;
        }
        output.index(0, 0).store(total);
    }

    /// Writes a row in width-four tiles, clipping the final store to the destination.
    #[kernel(crate = "ryft_kernels")]
    fn update_cache(
        #[input(data_type = I32, rank = 0)] row: &Array,
        #[input(data_type = I32, rank = 1)] values: &Array,
        #[inout(data_type = I32, rank = 2)] cache: &mut Array,
    ) {
        let destination = cache.dynamic_index(0, row.load()).tiles([4]);
        let source = values.tiles([4]).pad(0);
        destination.store([0i32], source.load([0i32]));
        destination.store([1i32], source.load([1i32]));
    }

    /// Contributes one block reduction to a shared global scalar per logical grid point.
    #[kernel(crate = "ryft_kernels", grid(i = input.shape()[0].div_ceil(128)))]
    fn parallel_sum(
        #[input(data_type = F32, rank = 1, block = [128], index = [i])] input: &Array,
        #[inout(data_type = F32, rank = 0)] total: &mut Array,
    ) {
        total.atomic_accumulate(input.load().reduce_sum([0]));
    }

    /// Creates a lowering for isolated operation tests without native transport or synchronization.
    pub(super) fn lowering<'c, 't>(
        context: &'c Context<'t>,
        thread: KernelValue<'c, 't>,
        threads: KernelValue<'c, 't>,
    ) -> Lowering<'c, 't> {
        Lowering {
            context,
            location: context.unknown_location(),
            thread,
            threads,
            storage: HashMap::new(),
            tma_descriptors: HashMap::new(),
            instruction_scratch: HashMap::new(),
            copy_depth: 1,
            copy_groups: Vec::new(),
            copy_destinations: HashSet::new(),
            mma_stages: 1,
            cluster_rank: None,
            synchronization: None,
            current_instruction: None,
            next_barrier: 0,
        }
    }

    /// Returns the operation that produced the given SSA result.
    pub(super) fn producer<'o, 'c, 't>(value: ValueRef<'o, 'c, 't>) -> OperationRef<'o, 'c, 't> {
        value.cast::<OperationResultRef>().unwrap().operation().unwrap()
    }

    /// Checks that the block rank comparison guards the access and returns the other condition.
    fn assert_cluster_leader<'o, 'c, 't>(predicate: OperationRef<'o, 'c, 't>) -> OperationRef<'o, 'c, 't> {
        assert_eq!(predicate.name().as_str(), Ok("arith.andi"));
        let leader = producer(predicate.operand_value(1).unwrap());
        assert_eq!(leader.name().as_str(), Ok("arith.cmpi"));
        assert_eq!(
            leader
                .attribute("predicate")
                .unwrap()
                .unwrap()
                .cast::<IntegerAttributeRef>()
                .unwrap()
                .signless_value(),
            arith::IntegerComparisonPredicate::Equal as i64,
        );
        let rank = producer(leader.operand_value(0).unwrap());
        assert_eq!(rank.name().as_str(), Ok("arith.remui"));
        assert_eq!(rank.operand_value(0).unwrap().cast::<BlockArgumentRef>().unwrap().argument_index(), 0);
        assert_eq!(
            producer(rank.operand_value(1).unwrap()).attribute("value").unwrap().unwrap().to_string(),
            "2 : index"
        );
        assert_eq!(
            producer(leader.operand_value(1).unwrap()).attribute("value").unwrap().unwrap().to_string(),
            "0 : index"
        );
        producer(predicate.operand_value(0).unwrap())
    }

    /// Checks the thread and block election for an atomic addition.
    fn assert_atomic_leader(operation: OperationRef<'_, '_, '_>, blocks: u32) {
        let guard = operation.parent_operation().unwrap().unwrap();
        assert_eq!(guard.name().as_str(), Ok("scf.if"));
        let predicate = producer(guard.operand_value(0).unwrap());
        let thread = if blocks == 2 { assert_cluster_leader(predicate) } else { predicate };
        assert_eq!(thread.name().as_str(), Ok("arith.cmpi"));
        assert_eq!(
            thread
                .attribute("predicate")
                .unwrap()
                .unwrap()
                .cast::<IntegerAttributeRef>()
                .unwrap()
                .signless_value(),
            arith::IntegerComparisonPredicate::UnsignedLessThan as i64,
        );
        assert_eq!(thread.operand_value(0).unwrap().cast::<BlockArgumentRef>().unwrap().argument_index(), 3);
        assert_eq!(
            producer(thread.operand_value(1).unwrap()).attribute("value").unwrap().unwrap().to_string(),
            "1 : index"
        );
    }

    /// Extracts a small structural snapshot of native control flow, independent of SSA printer numbering.
    fn control_snapshot(module: &Module<'_, '_>) -> Vec<String> {
        let mut names = Vec::new();
        module.as_operation().unwrap().walk(WalkOrder::PreOrder, |operation| {
            let name = operation.name().as_str().unwrap().to_owned();
            if matches!(
                name.as_str(),
                "gpu.launch" | "gpu.barrier" | "gpu.terminator" | "scf.for" | "scf.while" | "scf.if"
            ) {
                names.push(name);
            }
            WalkResult::Advance
        });
        names
    }

    /// Serializes the source in place and verifies it in a fresh context with the runtime's dialect loading order.
    pub(super) fn assert_serializes(module: &Module<'_, '_>) {
        module::tests::assert_deserializes(&serialize(module).unwrap());
    }

    /// Reason for which admission rejects an in-bounds tile load whose window it cannot prove valid.
    const IN_BOUNDS_REASON: &str =
        "in-bounds tile loads require start bounds that prove the window lies inside the source view";

    /// Lowers `definition`, checks that its module serializes, and returns the rendering of that module.
    fn lowered_module(definition: &KernelDefinition) -> String {
        let verified = definition.verify().unwrap();
        let context = Context::new();
        let (module, _, _, _) =
            module(&context, &verified, &Target::new(9, 0).unwrap(), &Options::default(), &KernelSchedule::default())
                .unwrap();
        assert_serializes(&module);
        module.to_string()
    }

    /// Returns the operation and reason of the admission failure of `definition`.
    fn rejection(definition: &KernelDefinition) -> (&'static str, String) {
        let verified = definition.verify().unwrap();
        let result = validate(&verified, &Target::new(9, 0).unwrap(), &Options::default(), &KernelSchedule::default());
        match result.map_err(Error::into_cause) {
            Err(Error::Unsupported { operation, reason }) => (operation, reason),
            Err(error) => panic!("expected an admission failure, got {error:?}"),
            Ok(_) => panic!("expected an admission failure"),
        }
    }

    /// Builds the common tile load fixture, which loads two elements with the padding value −1 at the constant element
    /// start `start` of the view that `transforms` select from the four element input, and stores them in the two
    /// element output.
    fn tile_load_definition(
        boundary: BoundaryPolicy,
        start: usize,
        transforms: Vec<ArrayReferenceTransform>,
    ) -> KernelDefinition {
        let call = KernelCallOperation::new(
            Grid::empty(),
            vec![
                KernelParameter::whole_array(
                    ArrayType::new_static(DataType::F32, [4]),
                    KernelParameterAccess::ReadOnly,
                )
                .unwrap(),
                KernelParameter::whole_array(
                    ArrayType::new_static(DataType::F32, [2]),
                    KernelParameterAccess::WriteOnly,
                )
                .unwrap(),
            ],
        )
        .unwrap();
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let inputs = call.body_input_types().into_iter().map(|r#type| builder.add_input(r#type)).collect::<Vec<_>>();
        let start = builder.add_constant(ArrayIrValue::Dimension(DimensionValue::constant(start).unwrap()));
        let other = builder.add_constant(ArrayIrValue::Array(Array::scalar(-1f32).unwrap()));
        let operation = TileLoadOperation::new(vec![2], boundary).unwrap().with_transforms(transforms);
        let tile = builder.add_instruction(operation, vec![], vec![inputs[0], start, other], None).unwrap()[0];
        builder
            .add_instruction(ReferenceWriteOperation::new(), vec![], vec![inputs[1], tile], None)
            .unwrap();
        KernelDefinition::new(call, builder.build(vec![], vec![Placeholder; 2], vec![]).unwrap()).unwrap()
    }

    /// Builds two definitions that contain the in-bounds tile load of [`tile_load_definition`] at the start 3, which
    /// the host never executes. The first runs it over an empty grid, which leaves its read-write output unchanged, and
    /// the second runs it in the untaken branch of a condition whose other branch returns the padding value.
    fn unreachable_tile_load_definitions() -> Vec<KernelDefinition> {
        let source = ArrayType::new_static(DataType::F32, [4]);
        let empty_grid = KernelCallOperation::from_windows(
            Grid::new(vec![GridAxis::parallel(0usize)]).unwrap(),
            vec![
                (source.clone(), KernelParameterAccess::ReadOnly, ParameterWindow::WholeArray),
                (
                    ArrayType::new_static(DataType::F32, [2]),
                    KernelParameterAccess::ReadWrite,
                    ParameterWindow::BlockIndices {
                        block_shape: vec![2],
                        boundary: BoundaryPolicy::Masked,
                        indices: vec![MappingExpression::GridCoordinate(0)],
                    },
                ),
            ],
            vec![],
        )
        .unwrap();
        let untaken_branch = KernelCallOperation::new(
            Grid::empty(),
            vec![
                KernelParameter::whole_array(source.clone(), KernelParameterAccess::ReadOnly).unwrap(),
                KernelParameter::whole_array(
                    ArrayType::new_static(DataType::F32, [2]),
                    KernelParameterAccess::WriteOnly,
                )
                .unwrap(),
            ],
        )
        .unwrap();
        let load = |builder: &mut ProgramBuilder<ArrayIrValue<Array>, KernelOperation>, source| {
            let start = builder.add_constant(ArrayIrValue::Dimension(DimensionValue::constant(3).unwrap()));
            let other = builder.add_constant(ArrayIrValue::Array(Array::scalar(-1f32).unwrap()));
            let operation = TileLoadOperation::new(vec![2], BoundaryPolicy::InBounds).unwrap();
            builder.add_instruction(operation, vec![], vec![source, start, other], None).unwrap()[0]
        };

        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let inputs = empty_grid
            .body_input_types()
            .into_iter()
            .map(|r#type| builder.add_input(r#type))
            .collect::<Vec<_>>();
        let tile = load(&mut builder, inputs[0]);
        builder
            .add_instruction(ReferenceWriteOperation::new(), vec![], vec![inputs[1], tile], None)
            .unwrap();
        let empty_grid =
            KernelDefinition::new(empty_grid, builder.build(vec![], vec![Placeholder; 3], vec![]).unwrap()).unwrap();

        let mut taken = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let reference = taken.add_input(untaken_branch.parameters()[0].body_type());
        let tile = load(&mut taken, reference);
        let taken = taken
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                vec![tile],
                vec![Placeholder],
                vec![Placeholder],
            )
            .unwrap();
        let mut padding = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        padding.add_input(untaken_branch.parameters()[0].body_type());
        let fill = padding.add_constant(ArrayIrValue::Array(Array::vector(vec![-1f32, -1.0]).unwrap()));
        let padding = padding
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                vec![fill],
                vec![Placeholder],
                vec![Placeholder],
            )
            .unwrap();
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let inputs = untaken_branch
            .body_input_types()
            .into_iter()
            .map(|r#type| builder.add_input(r#type))
            .collect::<Vec<_>>();
        let predicate = builder.add_constant(ArrayIrValue::Array(Array::scalar(false).unwrap()));
        let taken = builder.import_region(taken.entry_region_ref());
        let padding = builder.import_region(padding.entry_region_ref());
        let tile = builder
            .add_instruction(
                ArrayIrOperation::Condition(ConditionOperation::new()),
                vec![taken, padding],
                vec![predicate, inputs[0]],
                None,
            )
            .unwrap()[0];
        builder
            .add_instruction(ReferenceWriteOperation::new(), vec![], vec![inputs[1], tile], None)
            .unwrap();
        let untaken_branch =
            KernelDefinition::new(untaken_branch, builder.build(vec![], vec![Placeholder; 2], vec![]).unwrap())
                .unwrap();
        vec![empty_grid, untaken_branch]
    }

    #[test]
    fn test_module_barriers_after_copy() {
        // Recording all 65 arithmetic barriers on all 1024 threads would exceed the simulator's event limit.
        let array = ArrayType::new_static(DataType::F32, [4]);
        let operation = async_copy::definition(&array).unwrap();
        let scratch = ScratchOperation::new(array, 16).unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(operation.operation().clone(), |(references, _)| {
            let context = references[0].context();
            let scratch = context.bind(scratch.clone(), vec![], &[])?.remove(0);
            let token = context
                .bind(AsyncCopyOperation::new(), vec![], &[references[0].clone(), scratch.clone()])?
                .remove(0);
            context.bind(WaitOperation, vec![], &[token])?;
            let mut value = scratch.read()?;
            for _ in 0..65 {
                let add = ArrayIrOperation::Array(ArrayOperation::Add(AddOperation::new()));
                value = context.bind(add, vec![], &[value.clone(), value])?.remove(0);
            }
            references[1].write(&value)
        })
        .unwrap();
        let verified = definition.verify().unwrap();
        let context = Context::new();
        let target = Target::new(9, 0).unwrap().with_threads_per_block(1024).unwrap();
        let (module, _, _, _) =
            module(&context, &verified, &target, &Options::default(), &KernelSchedule::default()).unwrap();
        assert_eq!(control_snapshot(&module).iter().filter(|name| *name == "gpu.barrier").count(), 68);
    }

    #[test]
    fn test_module_scalar_reference_copy() {
        let operation = KernelCallOperation::new(
            Grid::empty(),
            vec![
                KernelParameter::whole_array(ArrayType::scalar(DataType::I32), KernelParameterAccess::ReadWrite)
                    .unwrap(),
            ],
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _)| {
            references[0].write(&references[0].read()?)?;
            Ok(())
        })
        .unwrap();
        assert_eq!(definition.interpret(vec![Array::scalar(7i32).unwrap()], 1), Ok(vec![Array::scalar(7i32).unwrap()]));
        let verified = definition.verify().unwrap();
        let context = Context::new();
        let (module, arguments, slots, shared) =
            module(&context, &verified, &Target::new(9, 0).unwrap(), &Options::default(), &KernelSchedule::default())
                .unwrap();
        assert_eq!(arguments, vec![ArrayType::scalar(DataType::I32), ArrayType::scalar(DataType::I32)]);
        assert_eq!(slots, vec![1]);
        assert_eq!(shared, 16);
        assert_eq!(
            control_snapshot(&module),
            vec![
                "gpu.launch",
                "scf.for",
                "scf.if",
                "gpu.barrier",
                "scf.for",
                "scf.if",
                "gpu.barrier",
                "gpu.terminator"
            ]
        );
        assert_serializes(&module);
    }

    #[test]
    fn test_module_tile_pipeline() {
        let context = Context::new();
        let target = Target::new(12, 1).unwrap();
        let options = Options::default();
        for tiles in [0, 1, 2, 3, 8] {
            for (definition, width) in [
                (tile_sum::definition::<f32>(&ArrayType::new_static(DataType::F32, [tiles, 4])).unwrap(), 1),
                (tile_sum::definition::<bf16>(&ArrayType::new_static(DataType::BF16, [tiles, 4])).unwrap(), 2),
            ] {
                let kernel = definition.verify().unwrap();
                for depth in [1, 2] {
                    let schedule = KernelSchedule::default().with_buffering_depth(NonZeroUsize::new(depth).unwrap());
                    let (module, _, _, shared) = module(&context, &kernel, &target, &options, &schedule).unwrap();
                    let mut copies = Vec::new();
                    let mut waits = Vec::new();
                    let mut groups = 0;
                    module.as_operation().unwrap().walk(WalkOrder::PreOrder, |operation| {
                        match operation.name().as_str().unwrap() {
                            "nvgpu.device_async_copy" => {
                                copies.push(
                                    operation
                                        .integer_attribute(nvgpu::DST_ELEMENTS_ATTRIBUTE)
                                        .unwrap()
                                        .signless_value(),
                                );
                            }
                            "nvgpu.device_async_create_group" => groups += 1,
                            "nvgpu.device_async_wait" => {
                                waits.push(
                                    operation.integer_attribute(nvgpu::NUM_GROUPS_ATTRIBUTE).unwrap().signless_value(),
                                );
                            }
                            _ => {}
                        }
                        WalkResult::Advance
                    });
                    assert_eq!(copies, vec![width; tiles]);
                    assert_eq!(groups, tiles);
                    let expected = (0..tiles).map(|i| i64::from(depth == 2 && i + 1 < tiles)).collect::<Vec<_>>();
                    assert_eq!(waits, expected);
                    assert_serializes(&module);
                    if tiles == 8 {
                        let schedule = schedule.with_maximum_scratch_bytes(shared - 1);
                        assert!(matches!(
                            validate(&kernel, &target, &options, &schedule),
                            Err(Error::SharedMemory { required, maximum })
                                if required == shared && maximum == shared - 1
                        ));
                    }
                }
            }
        }
        let definition = tile_sum::definition::<f32>(&ArrayType::new_static(DataType::F32, [2, 4])).unwrap();
        let schedule = KernelSchedule::default().with_buffering_depth(NonZeroUsize::new(9).unwrap());
        assert!(matches!(validate(&definition.verify().unwrap(), &target, &options, &schedule), Err(Error::CopyDepth)));
    }

    #[test]
    fn test_module_loop_copies() {
        /// Traces the source offset through additions and multiplications to the clamped runtime index. A static
        /// selection used for synchronization must never replace that index in the source address.
        fn dynamic_offset(value: ValueRef<'_, '_, '_>) -> bool {
            let Some(result) = value.cast::<OperationResultRef>() else { return false };
            let operation = result.operation().unwrap();
            match operation.name().as_str().unwrap() {
                "arith.addi" | "arith.muli" => {
                    (0..2).any(|index| dynamic_offset(operation.operand_value(index).unwrap()))
                }
                "arith.index_castui" => {
                    producer(operation.operand_value(0).unwrap()).name().as_str() == Ok("arith.minui")
                }
                _ => false,
            }
        }

        let context = Context::new();
        let target = Target::new(12, 1).unwrap();
        let options = Options::default();
        let schedule = KernelSchedule::default().with_buffering_depth(NonZeroUsize::new(2).unwrap());
        for (data_type, width) in [(DataType::F32, 1), (DataType::F16, 2), (DataType::BF16, 2)] {
            let mut storage = Vec::new();
            for tiles in [4, 64, 65] {
                let input = ArrayType::new_static(data_type, [3, tiles, 2, 4]);
                let definition = if data_type == DataType::F32 {
                    loop_copies::definition::<f32>(&input).unwrap()
                } else if data_type == DataType::F16 {
                    loop_copies::definition::<f16>(&input).unwrap()
                } else {
                    loop_copies::definition::<bf16>(&input).unwrap()
                };
                let kernel = definition.verify().unwrap();
                let (module, _, _, shared) = module(&context, &kernel, &target, &options, &schedule).unwrap();
                storage.push(shared);
                let mut loops = 0;
                let mut copies = Vec::new();
                let mut waits = Vec::new();
                module.as_operation().unwrap().walk(WalkOrder::PreOrder, |operation| {
                    match operation.name().as_str().unwrap() {
                        "scf.while" => panic!("expected a counted tile loop"),
                        "scf.for"
                            if operation.operand_value(0).unwrap().r#type().unwrap()
                                == context.signless_integer_type(64).as_ref() =>
                        {
                            loops += 1;
                        }
                        "nvgpu.device_async_copy" => {
                            assert!(dynamic_offset(operation.operand_value(3).unwrap()));
                            copies.push(
                                operation.integer_attribute(nvgpu::DST_ELEMENTS_ATTRIBUTE).unwrap().signless_value(),
                            );
                        }
                        "nvgpu.device_async_wait" => {
                            waits.push(
                                operation.integer_attribute(nvgpu::NUM_GROUPS_ATTRIBUTE).unwrap().signless_value(),
                            );
                        }
                        _ => {}
                    }
                    WalkResult::Advance
                });
                let tail = tiles % 2;
                assert_eq!(loops, 1 + tail);
                assert_eq!(copies, vec![width; 2 + tail]);
                assert_eq!(waits, &[1, 0, 0][..2 + tail]);
                assert_serializes(&module);
                let limited = schedule.with_maximum_scratch_bytes(shared - 1);
                assert!(matches!(validate(&kernel, &target, &options, &limited),
                    Err(Error::SharedMemory { required, maximum }) if required == shared && maximum == shared - 1));
            }
            assert_eq!(storage[0], storage[1]);
        }
    }

    #[test]
    fn test_module_tile_pipeline_bf16_tail() {
        let input = |tiles, width| {
            tile_sum::definition::<bf16>(&ArrayType::new_static(DataType::BF16, [tiles, width])).unwrap()
        };

        // A single row has a naturally aligned origin. Its final element belongs to thread zero alone.
        let context = Context::new();
        for width in [1, 3, 127] {
            let definition = input(1, width);
            let verified = definition.verify().unwrap();
            let (module, _, _, _) = module(
                &context,
                &verified,
                &Target::new(9, 0).unwrap(),
                &Options::default(),
                &KernelSchedule::default(),
            )
            .unwrap();
            let mut copies = Vec::new();
            let mut stores = 0;
            module.as_operation().unwrap().walk(WalkOrder::PreOrder, |operation| {
                match operation.name().as_str().unwrap() {
                    "nvgpu.device_async_copy" => {
                        copies
                            .push(operation.integer_attribute(nvgpu::DST_ELEMENTS_ATTRIBUTE).unwrap().signless_value());
                    }
                    "memref.store"
                        if operation.parent_operation().unwrap().unwrap().name().as_str() == Ok("scf.if") =>
                    {
                        stores += 1;
                    }
                    _ => {}
                }
                WalkResult::Advance
            });
            assert_eq!(copies, vec![2; usize::from(width > 1)]);

            // A conditional store publishes the result, and the other writes the scalar tail.
            assert_eq!(stores, 2);
            assert_serializes(&module);
        }
        assert_eq!(
            rejection(&input(2, 127)),
            ("async_copy", "16-bit copy rows must start at four-byte boundaries in every program".to_owned())
        );
    }

    #[test]
    fn test_module_async_copy_masked_prefix() {
        /// The first six lanes are guaranteed to exist. Only the ordinary load may touch the masked tail.
        #[kernel(crate = "ryft_kernels")]
        fn copy_prefix(
            #[input(data_type = BF16, rank = 1, block = [8], index = [0], boundary = masked)] input: &Array,
            #[output(data_type = BF16, shape = [8])] output: &mut Array,
        ) {
            let prefix = scratch_aligned::<bf16>([6], 16);
            let token = input.slice([0..6]).copy_to(prefix);
            let tail = input.slice([6..8]).load_or(0.0);
            token.wait();
            output.slice([0..6]).store(prefix.load());
            output.slice([6..8]).store(tail);
        }

        let definition = |width| copy_prefix::definition(&ArrayType::new_static(DataType::BF16, [width])).unwrap();
        let valid = definition(7);
        let _ = lowered_module(&valid);
        let partial = definition(5);
        assert!(matches!(
            partial.verify(),
            Err(KernelInitializationError::Memory(KernelMemoryError::UnmaskedWindowAccess { operation: "async_copy" }))
        ));
    }

    #[test]
    fn test_module_async_copy_wait_prefix() {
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
        let context = Context::new();
        let schedule = KernelSchedule::default().with_buffering_depth(NonZeroUsize::new(3).unwrap());
        let (module, _, _, _) =
            module(&context, &verified, &Target::new(9, 0).unwrap(), &Options::default(), &schedule).unwrap();
        let mut waits = Vec::new();
        module.as_operation().unwrap().walk(WalkOrder::PreOrder, |operation| {
            if operation.name().as_str() == Ok("nvgpu.device_async_wait") {
                waits.push(operation.integer_attribute(nvgpu::NUM_GROUPS_ATTRIBUTE).unwrap().signless_value());
            }
            WalkResult::Advance
        });
        assert_eq!(waits, [1, 0]);
        assert_serializes(&module);
    }

    #[test]
    fn test_module_async_copy_reference_transforms() {
        // Full identity slices keep the whole-root proof, so they are admitted and lower to the same native copy as a
        // copy without transforms.
        let r#type = ArrayType::new_static(DataType::F32, [3]);
        let operation = KernelCallOperation::new(
            Grid::empty(),
            vec![KernelParameter::whole_array(r#type.clone(), KernelParameterAccess::ReadOnly).unwrap()],
        )
        .unwrap();
        let transforms = vec![ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(0, 3, 1)] }];
        let copy = AsyncCopyOperation::new()
            .with_source_transforms(transforms.clone())
            .with_destination_transforms(transforms);
        let scratch = ScratchOperation::new(r#type, 16).unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _)| {
            let context = references[0].context();
            let destination = context.bind(scratch.clone(), vec![], &[])?.remove(0);
            let token = context.bind(copy.clone(), vec![], &[references[0].clone(), destination])?.remove(0);
            context.bind(WaitOperation, vec![], &[token])?;
            Ok(())
        })
        .unwrap();
        let verified = definition.verify().unwrap();
        let context = Context::new();
        let (module, _, _, _) =
            module(&context, &verified, &Target::new(9, 0).unwrap(), &Options::default(), &KernelSchedule::default())
                .unwrap();
        let mut copies = 0;
        module.as_operation().unwrap().walk(WalkOrder::PreOrder, |operation| {
            if operation.name().as_str() == Ok("nvgpu.device_async_copy") {
                copies += 1;
            }
            WalkResult::Advance
        });
        assert_eq!(copies, 1);
        assert_serializes(&module);

        // Static zero indices on unit-extent axes, including those prepended by `KernelDefinition::batched` followed by
        // full slices on the remaining axes, preserve the whole physical storage for both cp.async and TMA lowering.
        let indexed_source_type = ArrayType::new_static(DataType::F32, [1, 4]);
        let flat_scratch_type = ArrayType::new_static(DataType::F32, [4]);
        let indexed_operation = KernelCallOperation::new(
            Grid::empty(),
            vec![KernelParameter::whole_array(indexed_source_type, KernelParameterAccess::ReadOnly).unwrap()],
        )
        .unwrap();
        let indexed_copy = AsyncCopyOperation::new().with_source_transforms(vec![
            ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Static(0) },
            ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(0, 4, 1)] },
        ]);
        let flat_scratch = ScratchOperation::new(flat_scratch_type.clone(), 16).unwrap();
        let indexed_definition: KernelDefinition = KernelDefinition::trace(indexed_operation, |(references, _)| {
            let context = references[0].context();
            let destination = context.bind(flat_scratch.clone(), vec![], &[])?.remove(0);
            let token =
                context.bind(indexed_copy.clone(), vec![], &[references[0].clone(), destination.clone()])?.remove(0);
            context.bind(WaitOperation, vec![], &[token])?;
            let _ = destination.read()?;
            Ok(())
        })
        .unwrap();
        let indexed_verified = indexed_definition.verify().unwrap();
        let (lowered, _, _, _) = super::module(
            &context,
            &indexed_verified,
            &Target::new(9, 0).unwrap(),
            &Options::default(),
            &KernelSchedule::default(),
        )
        .unwrap();
        assert_serializes(&lowered);
        assert!(
            super::module(
                &context,
                &indexed_verified,
                &Target::new(9, 0).unwrap(),
                &Options::default().with_tma(true),
                &KernelSchedule::default(),
            )
            .is_ok()
        );

        // Batching an async-copy kernel over a single-element batch prepends `Index { axis: 0, index: Static(0) }` onto
        // the `[1, 4]` parameter window while keeping the `[4]` scratch allocation unbatched.
        let unbatched_call = KernelCallOperation::new(
            Grid::empty(),
            vec![
                KernelParameter::whole_array(flat_scratch_type.clone(), KernelParameterAccess::ReadOnly).unwrap(),
                KernelParameter::whole_array(flat_scratch_type.clone(), KernelParameterAccess::WriteOnly).unwrap(),
            ],
        )
        .unwrap();
        let unbatched: KernelDefinition = KernelDefinition::trace(unbatched_call, |(references, _)| {
            let context = references[0].context();
            let destination = context.bind(flat_scratch.clone(), vec![], &[])?.remove(0);
            let token = context
                .bind(AsyncCopyOperation::new(), vec![], &[references[0].clone(), destination.clone()])?
                .remove(0);
            context.bind(WaitOperation, vec![], &[token])?;
            references[1].write(&destination.read()?)
        })
        .unwrap();
        let batched = unbatched.batched(1, &[Some(0), Some(0)], 1).unwrap();
        let batched_verified = batched.verify().unwrap();
        let (batched_module, _, _, _) = super::module(
            &context,
            &batched_verified,
            &Target::new(9, 0).unwrap(),
            &Options::default(),
            &KernelSchedule::default(),
        )
        .unwrap();
        assert_serializes(&batched_module);
    }

    #[test]
    fn test_module_async_copy_batched() {
        let definition = async_copy::definition(&ArrayType::new_static(DataType::F32, [67])).unwrap();
        let batched = definition.batched(2, &[Some(0), Some(0)], 10).unwrap();
        let elements = (0..134).map(|index| index as f32).collect::<Vec<_>>();
        let input = Array::matrix(2, 67, elements.clone()).unwrap();
        let mut expected = Vec::new();
        for row in elements.as_chunks::<67>().0 {
            let item = Array::vector(row.to_vec()).unwrap();
            let copy = definition.interpret(vec![item], 1).unwrap();
            expected.extend(copy[0].elements::<f32>().unwrap());
        }
        let expected = Array::matrix(2, 67, expected).unwrap();
        assert_eq!(batched.interpret(vec![input], 2), Ok(vec![expected.clone()]));
        let interleaved = definition.batched(2, &[Some(1), Some(0)], 10).unwrap();
        let columns = (0..67).flat_map(|index| [elements[index], elements[index + 67]]).collect();
        assert_eq!(interleaved.interpret(vec![Array::matrix(67, 2, columns).unwrap()], 2), Ok(vec![expected]));
        let nested = batched.batched(3, &[Some(1), Some(0)], 10).unwrap();
        let shared = definition.batched(2, &[None, Some(0)], 10).unwrap();
        let empty = definition.batched(0, &[Some(0), Some(0)], 10).unwrap();
        for (definition, source_stride) in
            [(&batched, Some(67)), (&interleaved, Some(2)), (&nested, Some(3 * 67)), (&shared, Some(1)), (&empty, None)]
        {
            let kernel = definition.verify().unwrap();
            let context = Context::new();
            let (module, _, _, bytes) = module(
                &context,
                &kernel,
                &Target::new(12, 1).unwrap(),
                &Options::default(),
                &KernelSchedule::default(),
            )
            .unwrap();
            assert_eq!(module.verify(), Ok(true));

            // Only one copy's worth of local storage per CTA, independent of batch dimensions.
            assert_eq!(bytes, 544);
            let mut groups = Vec::new();
            module.as_operation().unwrap().walk(WalkOrder::PreOrder, |operation| {
                let name = operation.name().as_str().unwrap().to_owned();
                if name == "nvgpu.device_async_copy" {
                    // The outermost source axis retains its physical stride after projection. Every program's
                    // scratch buffer is flat, even when the global source is interleaved across programs.
                    for (operand, stride) in [(1, 1), (3, source_stride.unwrap())] {
                        let offset = producer(operation.operand_value(operand).unwrap());
                        let contribution = producer(offset.operand_value(1).unwrap());
                        let scale = producer(contribution.operand_value(1).unwrap());
                        assert_eq!(scale.attribute("value").unwrap().unwrap().to_string(), format!("{stride} : index"));
                    }
                }
                if name.starts_with("nvgpu.") {
                    groups.push(name);
                }
                WalkResult::Advance
            });
            if source_stride.is_none() {
                assert!(groups.is_empty());
            } else {
                assert_eq!(
                    groups,
                    ["nvgpu.device_async_copy", "nvgpu.device_async_create_group", "nvgpu.device_async_wait"]
                );
            }
            assert_serializes(&module);
        }
    }

    #[test]
    fn test_module_cluster_coordinates() {
        let grid = Grid::new(vec![GridAxis::new(Dimension::Static(4), GridExecution::Parallel)]).unwrap();
        let definition: KernelDefinition =
            KernelDefinition::trace(KernelCallOperation::new(grid, vec![]).unwrap(), |_| Ok(())).unwrap();
        let verified = definition.verify().unwrap();
        let context = Context::new();
        let (module, _, _, _) = module(
            &context,
            &verified,
            &Target::new(9, 0).unwrap().with_blocks_per_cluster(2).unwrap(),
            &Options::default(),
            &KernelSchedule::default(),
        )
        .unwrap();
        let mut divisions = Vec::new();
        module.as_operation().unwrap().walk(WalkOrder::PreOrder, |operation| {
            if operation.name().as_str().unwrap() == "arith.remui" {
                let numerator =
                    operation.operand_value(0).unwrap().cast::<BlockArgumentRef>().unwrap().argument_index();
                let denominator = operation
                    .operand_value(1)
                    .unwrap()
                    .cast::<OperationResultRef>()
                    .unwrap()
                    .operation()
                    .unwrap()
                    .attribute("value")
                    .unwrap()
                    .unwrap()
                    .to_string();
                divisions.push((numerator, denominator));
            }
            WalkResult::Advance
        });
        assert_eq!(divisions, vec![(0, "2 : index".to_owned()), (12, "4 : index".to_owned())]);
        assert_serializes(&module);
    }

    #[test]
    fn test_module_matrix_read() {
        /// Select one matrix with a staged index and copy it to the output.
        #[kernel(crate = "ryft_kernels")]
        fn select_matrix(
            #[input(data_type = BF16, rank = 3)] matrices: &Array,
            #[output(data_type = BF16, shape = [matrices.shape()[1], matrices.shape()[2]])] output: &mut Array,
        ) {
            output.store(matrices.dynamic_index(0, 1i64).load());
        }

        let context = Context::new();
        let target = Target::new(12, 1).unwrap();
        let options = Options::default();
        let schedule = KernelSchedule::default();

        // A partial lane group and a ninth value per lane must both keep the strided loop.
        for (rows, loads) in [(2, 1), (4, 2), (8, 4), (15, 1), (16, 8), (18, 1)] {
            let matrices = ArrayType::new_static(DataType::BF16, [2, rows, 16]);
            let definition = select_matrix::definition(&matrices).unwrap();
            let kernel = definition.verify().unwrap();
            let (module, ..) = module(&context, &kernel, &target, &options, &schedule).unwrap();
            let mut memory = Vec::new();
            module.as_operation().unwrap().walk(WalkOrder::PreOrder, |operation| {
                match operation.name().as_str().unwrap() {
                    "memref.load" => memory.push("load"),
                    "memref.store" => memory.push("store"),
                    "gpu.barrier" => return WalkResult::Interrupt,
                    _ => {}
                }
                WalkResult::Advance
            });
            assert_eq!(memory, [vec!["load"; loads], vec!["store"; loads]].concat());
            assert_serializes(&module);
        }
    }

    #[test]
    fn test_module_tile_load() {
        // A masked window at element 3 of `[3, 5, 7, 9]` reads its valid element and takes the padding value for the
        // element beyond the source view.
        let source = Array::vector(vec![3f32, 5.0, 7.0, 9.0]).unwrap();
        let definition = tile_load_definition(BoundaryPolicy::Masked, 3, vec![]);
        assert_eq!(definition.interpret(vec![source.clone()], 1), Ok(vec![Array::vector(vec![9f32, -1.0]).unwrap()]));
        lowered_module(&definition);

        // The same window under the in-bounds policy fails on the host. Mosaic GPU cannot report that failure at run
        // time, so admission rejects every in-bounds load whose start bounds do not prove the window valid.
        let definition = tile_load_definition(BoundaryPolicy::InBounds, 3, vec![]);
        assert_eq!(
            definition.interpret(vec![source], 1),
            Err(ProgramError::custom(BlockMappingError::OutOfBounds { axis: 0, start: 3, limit: 5, extent: 4 })),
        );
        assert_eq!(rejection(&definition), (TILE_LOAD_OPERATION_NAME, IN_BOUNDS_REASON.to_owned()));
    }

    #[test]
    fn test_module_tile_load_boundaries() {
        let source = Array::vector(vec![3f32, 5.0, 7.0, 9.0]).unwrap();

        // An in-bounds load whose start bounds prove a wholly valid window lowers like the masked load of that window.
        let definition = tile_load_definition(BoundaryPolicy::InBounds, 2, vec![]);
        assert_eq!(definition.interpret(vec![source.clone()], 1), Ok(vec![Array::vector(vec![7f32, 9.0]).unwrap()]));
        assert_eq!(
            lowered_module(&definition),
            lowered_module(&tile_load_definition(BoundaryPolicy::Masked, 2, vec![])),
        );

        // Bounds apply to the selected view `[5, 7, 9]` rather than to the whole source, so the window at element 2 of
        // that view fails even though it lies inside the source.
        let slice = || vec![ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(1, 3, 1)] }];
        let definition = tile_load_definition(BoundaryPolicy::InBounds, 1, slice());
        assert_eq!(definition.interpret(vec![source.clone()], 1), Ok(vec![Array::vector(vec![7f32, 9.0]).unwrap()]));
        assert_eq!(
            lowered_module(&definition),
            lowered_module(&tile_load_definition(BoundaryPolicy::Masked, 1, slice())),
        );
        let definition = tile_load_definition(BoundaryPolicy::InBounds, 2, slice());
        assert_eq!(
            definition.interpret(vec![source.clone()], 1),
            Err(ProgramError::custom(BlockMappingError::OutOfBounds { axis: 0, start: 2, limit: 4, extent: 3 })),
        );
        assert_eq!(rejection(&definition), (TILE_LOAD_OPERATION_NAME, IN_BOUNDS_REASON.to_owned()));

        // A masked window that starts beyond the view consists entirely of padding.
        let definition = tile_load_definition(BoundaryPolicy::Masked, 4, vec![]);
        assert_eq!(definition.interpret(vec![source.clone()], 1), Ok(vec![Array::vector(vec![-1f32, -1.0]).unwrap()]));
        lowered_module(&definition);

        // A window limit beyond the canonical dimension width fails on the host under either policy, while the clipped
        // window of Mosaic GPU would be empty, so admission rejects it even for a masked load.
        let definition = tile_load_definition(BoundaryPolicy::Masked, MAX_DIMENSION_EXTENT - 1, vec![]);
        assert_eq!(
            definition.interpret(vec![source], 1),
            Err(ProgramError::custom(BlockMappingError::WindowLimitOverflow {
                axis: 0,
                start: MAX_DIMENSION_EXTENT - 1,
                block_extent: 2,
            })),
        );
        assert_eq!(
            rejection(&definition),
            (
                TILE_LOAD_OPERATION_NAME,
                "tile load start bounds must prove that the window limit fits the canonical dimension width".to_owned(),
            ),
        );
    }

    #[test]
    fn test_module_tile_load_unreachable() {
        // Admission cannot tell whether an in-bounds load runs, so it rejects the load even where the host never
        // executes it.
        let source = Array::vector(vec![3f32, 5.0, 7.0, 9.0]).unwrap();
        let [empty_grid, untaken_branch] = unreachable_tile_load_definitions().try_into().ok().unwrap();
        let output = Array::vector(vec![1f32, 2.0]).unwrap();
        assert_eq!(empty_grid.interpret(vec![source.clone(), output.clone()], 1), Ok(vec![output]));
        assert_eq!(rejection(&empty_grid), (TILE_LOAD_OPERATION_NAME, IN_BOUNDS_REASON.to_owned()));
        assert_eq!(untaken_branch.interpret(vec![source], 1), Ok(vec![Array::vector(vec![-1f32, -1.0]).unwrap()]));
        assert_eq!(rejection(&untaken_branch), (TILE_LOAD_OPERATION_NAME, IN_BOUNDS_REASON.to_owned()));
    }

    #[test]
    fn test_module_fused_tile_product() {
        /// Multiplies four queries by a dynamically selected, masked `BF16` page.
        #[kernel(crate = "ryft_kernels")]
        fn product(
            #[input(data_type = BF16, rank = 2)] queries: &Array,
            #[input(data_type = BF16, rank = 3)] pages: &Array,
            #[input(data_type = U32, rank = 0)] page: &Array,
            #[input(data_type = Boolean, rank = 1)] live: &Array,
            #[input(data_type = Boolean, rank = 0)] enabled: &Array,
            #[output(data_type = F32, shape = [4, pages.shape()[1]])] output: &mut Array,
        ) {
            let result = if enabled.load() {
                let source = pages.tiles([1, pages.shape()[1], 128]).pad(0.0);
                let tile = source.load([page.load(), 0u32, 0u32]).reshape([pages.shape()[1], 128]);
                let masked = select(live.load().broadcast([pages.shape()[1], 128], [0]), tile, 0.0);
                queries.load().dot::<f32>(masked.transpose([1, 0]))
            } else {
                zeros::<f32>([4, pages.shape()[1]])
            };
            output.store(result);
        }

        let context = Context::new();

        // A single `BF16` page of 64 rows would consume the entire budget if materialized.
        let target = Target::new(12, 1).unwrap().with_maximum_shared_memory_bytes(16_384).unwrap();
        for rows in [16, 32, 64] {
            let definition = product::definition(
                &ArrayType::new_static(DataType::BF16, [4, 128]),
                &ArrayType::new_static(DataType::BF16, [3, rows, 128]),
                &ArrayType::scalar(DataType::U32),
                &ArrayType::new_static(DataType::Boolean, [rows]),
                &ArrayType::scalar(DataType::Boolean),
            )
            .unwrap();
            let kernel = definition.verify().unwrap();
            let (module, _, _, bytes) =
                module(&context, &kernel, &target, &Options::default(), &KernelSchedule::default()).unwrap();
            assert!(bytes < 16_384);

            // One operand comes from the CTA's query storage. The other is a guarded page access with the per-row mask
            // applied inside the contraction, before either `BF16` operand is widened to `F32`.
            let mut operands = Vec::new();
            module.as_operation().unwrap().walk(WalkOrder::PreOrder, |operation| {
                if operation.name().as_str() == Ok("arith.extf") {
                    let source = producer(operation.operand_value(0).unwrap());
                    operands.push(source.name().as_str().unwrap().to_owned());
                    if source.name().as_str() == Ok("arith.select") {
                        let tile = producer(source.operand_value(1).unwrap());
                        assert_eq!(tile.name().as_str(), Ok("scf.if"));
                    }
                }
                WalkResult::Advance
            });
            assert_eq!(operands, ["memref.load", "arith.select"]);
            assert_serializes(&module);
        }
    }

    #[test]
    fn test_module_tile_snapshot() {
        /// A store between a load and its only use must preserve the original elements.
        #[kernel(crate = "ryft_kernels")]
        fn increment(#[inout(data_type = I32, rank = 1)] values: &mut Array) {
            let source = values.tiles([4]).pad(0);
            let original = source.load([0u32]);
            values.store(zeros::<i32>([4]));
            values.store(original + 1);
        }

        let array = Array::vector(vec![7i32, 1, -4, 0]).unwrap();
        let definition = increment::definition(&array.r#type()).unwrap();
        assert_eq!(definition.interpret(vec![array], 1), Ok(vec![Array::vector(vec![8i32, 2, -3, 1]).unwrap()]));
        let kernel = definition.verify().unwrap();
        let target = Target::new(12, 1).unwrap();
        let plan = validate(&kernel, &target, &Options::default(), &KernelSchedule::default()).unwrap();
        let entry = definition.body().entry_region_ref();
        let load = entry
            .instructions()
            .iter()
            .find(|op| matches!(op.operation(), KernelOperation::TileLoad(_)))
            .unwrap();
        let snapshot = ValueId::new(entry.id(), load.outputs()[0]);
        assert!(plan.storage.iter().any(|(id, _)| *id == snapshot));
        let _ = lowered_module(&definition);
    }

    #[test]
    fn test_module_tile_store() {
        let definition = update_cache::definition(
            &ArrayType::scalar(DataType::I32),
            &ArrayType::new_static(DataType::I32, [6]),
            &ArrayType::new_static(DataType::I32, [3, 6]),
        )
        .unwrap();
        let values = Array::vector(vec![21i32, 22, 23, 24, 25, 26]).unwrap();
        let cache = Array::matrix(3, 6, (0i32..18).collect()).unwrap();
        for (index, offset) in [(1, 6), (-1, 12), (-3, 0), (-100, 0), (100, 12), (i32::MIN, 0), (i32::MAX, 12)] {
            let mut expected = (0i32..18).collect::<Vec<_>>();
            expected[offset..offset + 6].copy_from_slice(&[21, 22, 23, 24, 25, 26]);
            assert_eq!(
                definition.interpret(vec![Array::scalar(index).unwrap(), values.clone(), cache.clone()], 1),
                Ok(vec![Array::matrix(3, 6, expected).unwrap()]),
            );
        }
        let batched = definition.batched(2, &[Some(0), Some(0), Some(0)], 2).unwrap();
        for definition in [&definition, &batched] {
            let verified = definition.verify().unwrap();
            let context = Context::new();
            let (module, _, slots, _) = module(
                &context,
                &verified,
                &Target::new(12, 1).unwrap(),
                &Options::default(),
                &KernelSchedule::default(),
            )
            .unwrap();
            assert_eq!(module.verify(), Ok(true));

            // The assertion token precedes the result. The cache argument aliases its initialized result buffer.
            assert_eq!(slots, vec![0, 1, 4]);
            let mut stores = 0;
            module.as_operation().unwrap().walk(WalkOrder::PreOrder, |operation| {
                if operation.name().as_str() == Ok("memref.store")
                    && !operation.operand_value(1).unwrap().is::<BlockArgumentRef>()
                {
                    assert_eq!(operation.parent_operation().unwrap().unwrap().name().as_str(), Ok("scf.if"));
                    stores += 1;
                }
                WalkResult::Advance
            });
            assert_eq!(stores, 2);
            assert_serializes(&module);
        }
    }

    #[test]
    fn test_validate_rejects_unproven_tile_store() {
        for (boundary, start, reason) in [
            (
                BoundaryPolicy::InBounds,
                3,
                "in-bounds tile stores require start bounds that prove the window lies inside the destination view",
            ),
            (
                BoundaryPolicy::Masked,
                MAX_DIMENSION_EXTENT,
                "tile store start bounds must prove that the window limit fits the canonical dimension width",
            ),
        ] {
            let destination = KernelParameter::whole_array(
                ArrayType::new_static(DataType::I32, [4]),
                KernelParameterAccess::ReadWrite,
            )
            .unwrap();
            let call = KernelCallOperation::new(Grid::empty(), vec![destination]).unwrap();
            let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
                let context = references[0].context();
                let start = context.lift(ArrayIrValue::Dimension(DimensionValue::constant(start).unwrap()))?;
                let tile = context.lift(ArrayIrValue::Array(Array::vector(vec![1i32, 2]).unwrap()))?;
                let store = TileStoreOperation::new(vec![2], boundary).unwrap();
                context.bind(store, vec![], &[references[0].clone(), start, tile])?;
                Ok(())
            })
            .unwrap();
            assert_eq!(rejection(&definition), (TILE_STORE_OPERATION_NAME, reason.to_owned()));
        }
    }

    #[test]
    fn test_module_masked_vector_load() {
        let r#type = ArrayType::new_static(DataType::I32, [4]);
        let operation = KernelCallOperation::new(
            Grid::empty(),
            vec![
                KernelParameter::whole_array(r#type.clone(), KernelParameterAccess::ReadOnly).unwrap(),
                KernelParameter::whole_array(r#type, KernelParameterAccess::WriteOnly).unwrap(),
            ],
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _)| {
            let context = references[0].context();
            let mask = context.lift(ArrayIrValue::Array(Array::vector(vec![true, false, true, false])?))?;
            let other = context.lift(ArrayIrValue::Array(Array::vector(vec![-1i32; 4])?))?;
            let value =
                context.bind(MaskedLoadOperation::new(), vec![], &[references[0].clone(), mask, other])?.remove(0);
            references[1].write(&value)?;
            Ok(())
        })
        .unwrap();
        assert_eq!(
            definition.interpret(vec![Array::vector(vec![3i32, 4, 5, 6]).unwrap()], 1),
            Ok(vec![Array::vector(vec![3i32, -1, 5, -1]).unwrap()])
        );
        let verified = definition.verify().unwrap();
        let context = Context::new();
        let (module, _, slots, _) =
            module(&context, &verified, &Target::new(9, 0).unwrap(), &Options::default(), &KernelSchedule::default())
                .unwrap();
        assert_eq!(slots, vec![0, 1]);
        assert_serializes(&module);
    }

    #[test]
    fn test_module_window_mask() {
        // The second window has one valid element, and a store under the window mask initializes the masked output.
        let operation = KernelCallOperation::from_windows(
            Grid::new(vec![GridAxis::new(Dimension::Static(2), GridExecution::Parallel)]).unwrap(),
            vec![(
                ArrayType::new_static(DataType::I32, [3]),
                KernelParameterAccess::WriteOnly,
                ParameterWindow::BlockIndices {
                    block_shape: vec![2],
                    boundary: BoundaryPolicy::Masked,
                    indices: vec![MappingExpression::GridCoordinate(0)],
                },
            )],
            vec![],
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _)| {
            let context = references[0].context();
            let value = context.lift(ArrayIrValue::Array(Array::vector(vec![5i32, 7])?))?;
            let mask = context.window_mask(&references[0])?;
            context.masked_store(&references[0], &value, &mask)
        })
        .unwrap();
        assert_eq!(definition.interpret(vec![], 2), Ok(vec![Array::vector(vec![5i32, 7, 5]).unwrap()]));
        let verified = definition.verify().unwrap();
        let context = Context::new();
        let (module, _, _, _) =
            module(&context, &verified, &Target::new(9, 0).unwrap(), &Options::default(), &KernelSchedule::default())
                .unwrap();

        // One thread initializes the nonuniform literal before the distributed mask and store.
        assert_eq!(
            control_snapshot(&module),
            vec![
                "gpu.launch",
                "scf.if",
                "gpu.barrier",
                "scf.for",
                "gpu.barrier",
                "scf.for",
                "scf.if",
                "gpu.barrier",
                "gpu.terminator",
            ],
        );
        assert_serializes(&module);

        let batched = definition.batched(2, &[Some(0)], 10).unwrap();
        let expected = Array::matrix(2, 3, vec![5i32, 7, 5, 5, 7, 5]).unwrap();
        assert_eq!(batched.interpret(vec![], 4), Ok(vec![expected]));
        let verified = batched.verify().unwrap();
        let target = Target::new(9, 0).unwrap();
        let (module, _, _, _) =
            super::module(&context, &verified, &target, &Options::default(), &KernelSchedule::default()).unwrap();
        assert_serializes(&module);
    }

    #[test]
    fn test_validate_dynamic_index_empty_axis() {
        /// Attempts to read element zero of an empty input through a dynamic index.
        #[kernel(crate = "ryft_kernels")]
        fn read(
            #[input(data_type = I32, rank = 1)] input: &Array,
            #[output(data_type = I32, shape = [])] output: &mut Array,
        ) {
            output.store(input.dynamic_index(0, 0i32).load());
        }

        /// Queries the mask without reading storage after slicing the second axis down to zero elements.
        #[kernel(crate = "ryft_kernels")]
        fn mask(
            #[input(data_type = I32, rank = 2)] input: &Array,
            #[output(data_type = Boolean, shape = [])] output: &mut Array,
        ) {
            output.store(input.slice([.., 1..1]).index(0, 0).dynamic_index(0, 0i32).window_mask());
        }

        let empty = read::definition(&ArrayType::new_static(DataType::I32, [0])).unwrap();
        let sliced = mask::definition(&ArrayType::new_static(DataType::I32, [2, 3])).unwrap();
        let reason = "cannot dynamically index an empty reference axis";
        assert_eq!(rejection(&empty), ("reference_read", reason.to_owned()));
        assert_eq!(rejection(&sliced), ("window_mask", reason.to_owned()));
    }

    #[test]
    fn test_module_dimension_comparison() {
        // The first step of the sequential axis zeroes the output block, and every step then adds its input block, so
        // the comparison of the step coordinate with zero becomes the predicate of the native condition.
        let grid = Grid::new(vec![GridAxis::new(Dimension::Static(2), GridExecution::Sequential)]).unwrap();
        let window = |index| ParameterWindow::BlockIndices {
            block_shape: vec![2],
            boundary: BoundaryPolicy::InBounds,
            indices: vec![index],
        };
        let operation = KernelCallOperation::from_windows(
            grid,
            vec![
                (
                    ArrayType::new_static(DataType::I32, [4]),
                    KernelParameterAccess::ReadOnly,
                    window(MappingExpression::GridCoordinate(0)),
                ),
                (
                    ArrayType::new_static(DataType::I32, [2]),
                    KernelParameterAccess::WriteOnly,
                    window(MappingExpression::Constant(0)),
                ),
            ],
            vec![],
        )
        .unwrap();
        let branches = [true, false].map(|write| {
            let mut branch = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
            let reference = branch.add_input(operation.parameters()[1].body_type());
            if write {
                let zeros = branch.add_constant(ArrayIrValue::Array(Array::vector(vec![0i32; 2]).unwrap()));
                branch
                    .add_instruction(ReferenceWriteOperation::new(), vec![], vec![reference, zeros], None)
                    .unwrap();
            }
            branch
                .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![Placeholder], vec![])
                .unwrap()
        });
        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, coordinates)| {
            let context = references[0].context();
            let first = context.compare_dimension(&coordinates[0], ComparisonDirection::Equal, 0)?;
            context.bind(
                ArrayIrOperation::Condition(ConditionOperation::new()),
                branches.to_vec(),
                &[first, references[1].clone()],
            )?;
            context.accumulate(&references[1], &references[0].read()?, BoundaryPolicy::InBounds)
        })
        .unwrap();
        assert_eq!(
            definition.interpret(vec![Array::vector(vec![1i32, 2, 3, 4]).unwrap()], 2),
            Ok(vec![Array::vector(vec![4i32, 6]).unwrap()]),
        );
        let verified = definition.verify().unwrap();
        let context = Context::new();
        let (module, _, _, _) =
            module(&context, &verified, &Target::new(9, 0).unwrap(), &Options::default(), &KernelSchedule::default())
                .unwrap();
        let mut comparisons = Vec::new();
        let mut predicate = Vec::new();
        module.as_operation().unwrap().walk(WalkOrder::PreOrder, |operation| {
            let name = operation.name();
            let name = name.as_str().unwrap();
            if predicate.len() < 4 && matches!(name, "memref.load" | "gpu.barrier" | "scf.if") {
                predicate.push(name.to_owned());
            }
            if name == "arith.cmpi"
                && operation.operand_value(0).unwrap().r#type().unwrap() == context.index_type().as_ref()
                && operation.operand_value(1).unwrap().r#type().unwrap() == context.index_type().as_ref()
            {
                comparisons.push(operation.integer_attribute("predicate").unwrap().signless_value());
            }
            WalkResult::Advance
        });

        // The step equality is followed by the three window bounds checks. Every lane must load the
        // predicate between the producer barrier and the barrier preceding the possibly empty branch.
        let equal = arith::IntegerComparisonPredicate::Equal as i64;
        let less = arith::IntegerComparisonPredicate::UnsignedLessThan as i64;
        assert_eq!(comparisons, vec![equal, less, less, less]);
        assert_eq!(predicate, ["gpu.barrier", "memref.load", "gpu.barrier", "scf.if"]);
        assert_serializes(&module);
    }

    #[test]
    fn test_module_reference_atomic_add_update() {
        for (programs, blocks) in [(3, 1), (29, 1), (3, 2)] {
            let vector_type = ArrayType::new_static(DataType::F32, [programs * 128]);
            let scalar_type = ArrayType::scalar(DataType::F32);
            let definition = parallel_sum::definition(&vector_type, &scalar_type).unwrap();

            // These small integers and every partial sum are exactly representable in `F32` in any order.
            let elements = (0..programs * 128).map(|index| (index % 13) as f32 - 6.0).collect::<Vec<_>>();
            let expected = Array::scalar(10.0f32 + elements.iter().sum::<f32>()).unwrap();
            let inputs = vec![Array::vector(elements).unwrap(), Array::scalar(10.0f32).unwrap()];
            for _ in 0..3 {
                assert_eq!(definition.interpret(inputs.clone(), programs), Ok(vec![expected.clone()]));
            }
            let verified = definition.verify().unwrap();
            let context = Context::new();
            let target = Target::new(9, 0).unwrap().with_blocks_per_cluster(blocks).unwrap();
            let (module, arguments, slots, _) =
                module(&context, &verified, &target, &Options::default(), &KernelSchedule::default()).unwrap();
            assert_eq!(module.verify(), Ok(true));
            assert_eq!(arguments, vec![vector_type, scalar_type.clone(), scalar_type]);
            assert_eq!(slots, vec![0, 2]);
            let mut atomics = 0;
            module.as_operation().unwrap().walk(WalkOrder::PreOrder, |operation| {
                if operation.name().as_str() == Ok("memref.atomic_rmw") {
                    atomics += 1;
                    let kind = operation.attribute("kind").unwrap().unwrap();
                    assert_eq!(
                        kind.cast::<arith::AtomicRmwKindAttributeRef>().unwrap().value(),
                        Ok(arith::AtomicRmwKind::AddFloat),
                    );
                    assert_eq!(operation.operand_value(1).unwrap().r#type().unwrap().to_string(), "memref<1xf32>");
                    assert_atomic_leader(operation, blocks);
                }
                WalkResult::Advance
            });
            assert_eq!(atomics, 1);
            assert_serializes(&module);
        }
    }

    #[test]
    fn test_validate_reference_atomic_add_update() {
        let definition = |update: Array, mixed: bool| {
            let parameter =
                KernelParameter::whole_array(update.r#type().into_owned(), KernelParameterAccess::ReadWrite).unwrap();
            let operation = KernelCallOperation::new(Grid::empty(), vec![parameter]).unwrap();
            KernelDefinition::trace(operation, |(references, _)| {
                let input = if mixed {
                    references[0].read()?
                } else {
                    references[0].context().lift(ArrayIrValue::Array(update))?
                };
                references[0].atomic_add_update(&input)
            })
            .unwrap()
        };
        for update in [Array::scalar(1f64).unwrap(), Array::scalar(1i32).unwrap(), Array::vector(vec![1f32]).unwrap()] {
            assert_eq!(
                rejection(&definition(update, false)),
                (
                    "reference_atomic_add_update",
                    "atomic addition requires an in-bounds F32 scalar and an F32 scalar update".to_owned(),
                )
            );
        }

        // One grid point makes the mixed accesses legal to the verifier. The compiler still rejects them.
        assert_eq!(
            rejection(&definition(Array::scalar(1f32).unwrap(), true)),
            (
                "reference_atomic_add_update",
                "atomic addition requires a read-write parameter with only atomic accesses".to_owned(),
            )
        );

        /// Uses an indexed element of a global parameter as the destination of an atomic addition.
        #[kernel(crate = "ryft_kernels")]
        fn indexed(#[inout(data_type = F32, rank = 1)] total: &mut Array) {
            total.index(0, 0).atomic_accumulate(1.0f32);
        }

        /// Issues the atomic addition inside a conditional region.
        #[kernel(crate = "ryft_kernels")]
        fn nested(
            #[input(data_type = Boolean, rank = 0)] active: &Array,
            #[inout(data_type = F32, rank = 0)] total: &mut Array,
        ) {
            if active.load() {
                total.atomic_accumulate(1.0f32);
            }
        }
        let invalid_destination = (
            "reference_atomic_add_update",
            "atomic addition requires an untransformed kernel parameter in the entry region".to_owned(),
        );
        assert_eq!(
            rejection(&indexed::definition(&ArrayType::new_static(DataType::F32, [1])).unwrap()),
            invalid_destination
        );
        let definition =
            nested::definition(&ArrayType::scalar(DataType::Boolean), &ArrayType::scalar(DataType::F32)).unwrap();
        assert_eq!(rejection(&definition), invalid_destination);

        /// Uses a scratch allocation as the destination of an atomic addition.
        #[kernel(crate = "ryft_kernels")]
        fn local(#[output(data_type = F32, shape = [])] output: &mut Array) {
            let total = scratch::<f32>([]);
            total.store(0.0f32);
            total.atomic_accumulate(1.0f32);
            output.store(total.load());
        }
        assert_eq!(
            rejection(&local::definition().unwrap()),
            ("reference_atomic_add_update", "atomic addition requires a global kernel parameter".to_owned()),
        );

        let input =
            ArrayType::new_static(DataType::F32, [384]).with_layout(Layout::Strided(StridedLayout::new(vec![8])));
        let definition = parallel_sum::definition(&input, &ArrayType::scalar(DataType::F32)).unwrap();
        assert_eq!(rejection(&definition), ("array", "requires untiled dense row-major arrays".to_owned()));

        /// Masks the atomic addition directly with a scalar predicate.
        #[kernel(crate = "ryft_kernels")]
        fn masked(
            #[input(data_type = Boolean, rank = 0)] active: &Array,
            #[inout(data_type = F32, rank = 0)] total: &mut Array,
        ) {
            total.atomic_accumulate_where(1.0f32, active.load());
        }
        let definition =
            masked::definition(&ArrayType::scalar(DataType::Boolean), &ArrayType::scalar(DataType::F32)).unwrap();
        assert_eq!(
            rejection(&definition),
            ("masked_atomic_add_update", "operation has no baseline GPU lowering".to_owned()),
        );
    }

    #[test]
    fn test_module_reference_swap() {
        let array = ArrayType::new_static(DataType::F32, [4]);
        for (masked, live) in [(false, false), (true, false), (false, true), (true, true)] {
            let access = if live { KernelParameterAccess::ReadWrite } else { KernelParameterAccess::WriteOnly };
            let operation = KernelCallOperation::new(
                Grid::empty(),
                vec![
                    KernelParameter::whole_array(array.clone(), KernelParameterAccess::ReadOnly).unwrap(),
                    KernelParameter::whole_array(array.clone(), access).unwrap(),
                ],
            )
            .unwrap();
            let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _)| {
                let context = references[0].context();
                let value = references[0].read()?;
                let previous = if masked {
                    // A write-only destination must be initialized in every lane.
                    let lanes = if live { vec![true, false, true, false] } else { vec![true; 4] };
                    let mask = context.lift(ArrayIrValue::Array(Array::vector(lanes)?))?;
                    context.masked_swap(&references[1], &value, &mask, -1f32)?
                } else {
                    references[1].swap(&value)?
                };
                if live {
                    references[1].write(&previous)?;
                }
                Ok(())
            })
            .unwrap();

            // Only a live exchange reads the destination before the first global store.
            let module = lowered_module(&definition);
            let accesses = module
                .lines()
                .filter(|line| line.contains("memref<4xf32>"))
                .filter_map(|line| {
                    if line.contains("memref.load") {
                        Some("load")
                    } else if line.contains("memref.store") {
                        Some("store")
                    } else {
                        None
                    }
                })
                .collect::<Vec<_>>();
            let expected = if live { &["load", "load", "store", "store"][..] } else { &["load", "store"] };
            assert_eq!(accesses, expected);
        }
    }

    #[test]
    fn test_module_reference_add_update() {
        // A rank-0 update broadcasts to every element of the view.
        let operation = KernelCallOperation::new(
            Grid::empty(),
            vec![
                KernelParameter::whole_array(
                    ArrayType::new_static(DataType::I32, [3]),
                    KernelParameterAccess::ReadWrite,
                )
                .unwrap(),
            ],
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _)| {
            let context = references[0].context();
            let update = context.lift(ArrayIrValue::Array(Array::scalar(2i32)?))?;
            context.accumulate(&references[0], &update, BoundaryPolicy::InBounds)
        })
        .unwrap();
        assert_eq!(
            definition.interpret(vec![Array::vector(vec![1i32, 2, 3]).unwrap()], 1),
            Ok(vec![Array::vector(vec![3i32, 4, 5]).unwrap()]),
        );
        let verified = definition.verify().unwrap();
        let context = Context::new();
        let target = Target::new(9, 0).unwrap().with_blocks_per_cluster(2).unwrap();
        let (module, _, _, _) =
            module(&context, &verified, &target, &Options::default(), &KernelSchedule::default()).unwrap();

        // The peer must skip both the destination load and the store.
        let mut accesses = Vec::new();
        module.as_operation().unwrap().walk(WalkOrder::PreOrder, |operation| {
            let name = operation.name();
            let name = name.as_str().unwrap();
            let buffer = match name {
                "memref.load" => operation.operand_value(0).unwrap(),
                "memref.store" => operation.operand_value(1).unwrap(),
                _ => return WalkResult::Advance,
            };
            if buffer.r#type().unwrap().to_string() == "memref<3xi32>" {
                let guard = operation.parent_operation().unwrap().unwrap();
                assert_eq!(guard.name().as_str(), Ok("scf.if"));
                assert_cluster_leader(producer(guard.operand_value(0).unwrap()));
                accesses.push(name.to_owned());
            }
            WalkResult::Advance
        });
        assert_eq!(accesses, ["memref.load", "memref.store"]);
        assert_serializes(&module);
    }

    #[test]
    fn test_module_while_semantic_bound() {
        let operation = KernelCallOperation::new(
            Grid::empty(),
            vec![
                KernelParameter::whole_array(ArrayType::scalar(DataType::I64), KernelParameterAccess::ReadWrite)
                    .unwrap(),
            ],
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _)| {
            let context = references[0].context().clone();
            let input = references[0].read()?;
            let types = vec![ArrayIrType::Array(ArrayType::scalar(DataType::I64))];
            let (_, condition) = NestedTracingContext::trace(
                context.clone(),
                |inputs: Vec<_>| Ok(vec![inputs[0].context().lift(ArrayIrValue::Array(Array::scalar(true)?))?]),
                types.clone(),
            )?;
            let (_, body) = NestedTracingContext::trace(
                context.clone(),
                |inputs: Vec<_>| {
                    let context = inputs[0].context();
                    let one = context.lift(ArrayIrValue::Array(Array::scalar(1i64)?))?;
                    context.bind(
                        ArrayIrOperation::from(ArrayOperation::Add(AddOperation::new())),
                        vec![],
                        &[inputs[0].clone(), one],
                    )
                },
                types,
            )?;
            let output = context
                .bind(
                    ArrayIrOperation::While(WhileOperation::new().with_iteration_bound(3)?),
                    vec![condition, body],
                    &[input],
                )?
                .remove(0);
            references[0].write(&output)?;
            Ok(())
        })
        .unwrap();

        // The condition is always true, so only the iteration bound terminates the loop.
        assert_eq!(
            definition.interpret(vec![Array::scalar(7i64).unwrap()], 1),
            Ok(vec![Array::scalar(10i64).unwrap()])
        );
        let verified = definition.verify().unwrap();
        let context = Context::new();
        let (module, _, _, bytes) =
            module(&context, &verified, &Target::new(9, 0).unwrap(), &Options::default(), &KernelSchedule::default())
                .unwrap();

        // The load, loop result, predicate and sum each occupy one aligned slot. The unit increment is a uniform `I64`
        // literal and needs no shared slot.
        assert_eq!(bytes, 4 * 16);
        let mut loop_signature = Vec::new();
        module.as_operation().unwrap().walk(WalkOrder::PreOrder, |operation| {
            let name = operation.name().as_str().unwrap().to_owned();
            if matches!(name.as_str(), "scf.while" | "scf.condition") {
                loop_signature.push((name, operation.operand_count(), operation.result_count()));
            }
            WalkResult::Advance
        });
        assert_eq!(loop_signature, vec![("scf.while".to_owned(), 1, 1), ("scf.condition".to_owned(), 2, 0)]);
        assert_serializes(&module);
    }

    #[test]
    fn test_module_while_parallel_carries() {
        let operation = KernelCallOperation::new(
            Grid::empty(),
            vec![
                KernelParameter::whole_array(ArrayType::scalar(DataType::I64), KernelParameterAccess::ReadWrite)
                    .unwrap(),
            ],
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _)| {
            let context = references[0].context();
            let first = references[0].read()?;
            let second = context.lift(ArrayIrValue::Array(Array::scalar(11i64)?))?;
            let enabled = context.lift(ArrayIrValue::Array(Array::scalar(true)?))?;
            let outputs = context.while_loop(
                3,
                vec![first, second, enabled],
                |_, inputs| Ok(inputs[2].clone()),
                |_, mut inputs| {
                    inputs.swap(0, 1);
                    Ok(inputs)
                },
            )?;
            references[0].write(&outputs[0])?;
            Ok(())
        })
        .unwrap();
        assert_eq!(
            definition.interpret(vec![Array::scalar(7i64).unwrap()], 1),
            Ok(vec![Array::scalar(11i64).unwrap()])
        );
        let verified = definition.verify().unwrap();
        let context = Context::new();
        let (module, _, _, bytes) =
            module(&context, &verified, &Target::new(9, 0).unwrap(), &Options::default(), &KernelSchedule::default())
                .unwrap();

        // The initial load and predicate, three carries and two snapshots occupy seven slots. The initial `I64` literal
        // can initialize its carry directly.
        assert_eq!(bytes, 7 * 16);
        let mut copies = Vec::new();
        module.as_operation().unwrap().walk(WalkOrder::PreOrder, |operation| {
            if operation.name().as_str() == Ok("scf.while") {
                operation.walk(WalkOrder::PreOrder, |nested| {
                    if nested.name().as_str() == Ok("memref.store") {
                        let source = producer(nested.operand_value(0).unwrap());
                        assert_eq!(source.name().as_str(), Ok("memref.load"));
                        let source = source.operand_value(0).unwrap().cast::<BlockArgumentRef>().unwrap();
                        let destination = nested.operand_value(1).unwrap().cast::<BlockArgumentRef>().unwrap();
                        copies.push((source.argument_index(), destination.argument_index()));
                    }
                    WalkResult::Advance
                });
            }
            WalkResult::Advance
        });
        let [(first, left), (second, right), ..] = copies[..] else { panic!("missing swap snapshots") };
        assert_ne!(first, second);
        assert_ne!(left, right);
        assert!(![first, second].contains(&left) && ![first, second].contains(&right));
        assert_eq!(copies, [(first, left), (second, right), (right, first), (left, second)]);
        assert_serializes(&module);
    }

    #[test]
    fn test_module_while_repeated_results() {
        let parameter =
            KernelParameter::whole_array(ArrayType::scalar(DataType::I64), KernelParameterAccess::ReadWrite).unwrap();
        let operation = KernelCallOperation::new(Grid::empty(), vec![parameter; 5]).unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _)| {
            let inputs = references.iter().map(|reference| reference.read()).collect::<Result<Vec<_>, _>>()?;
            let outputs = references[0].context().while_loop(
                1,
                inputs,
                |context, _| context.lift(ArrayIrValue::Array(Array::scalar(true)?)),
                |context, inputs| {
                    let old = inputs[0].clone();
                    let new = context.lift(ArrayIrValue::Array(Array::scalar(11i64)?))?;
                    Ok(vec![new.clone(), old.clone(), old, new.clone(), new])
                },
            )?;
            for (reference, output) in references.iter().zip(outputs) {
                reference.write(&output)?;
            }
            Ok(())
        })
        .unwrap();
        let inputs = [7i64, 8, 9, 10, 11].map(|value| Array::scalar(value).unwrap()).to_vec();
        let expected = [11i64, 7, 7, 11, 11].map(|value| Array::scalar(value).unwrap()).to_vec();
        assert_eq!(definition.interpret(inputs, 1), Ok(expected));
        let verified = definition.verify().unwrap();
        let context = Context::new();
        let (module, _, _, bytes) =
            module(&context, &verified, &Target::new(9, 0).unwrap(), &Options::default(), &KernelSchedule::default())
                .unwrap();

        // Five reads, five carries, a predicate and one snapshot of the overwritten input. The three uses of the `I64`
        // literal need no shared slot.
        assert_eq!(bytes, 12 * 16);
        assert_serializes(&module);
    }

    #[test]
    fn test_validate_rejects_unsupported_array_operation() {
        let operation = KernelCallOperation::new(
            Grid::empty(),
            vec![
                KernelParameter::whole_array(ArrayType::scalar(DataType::F32), KernelParameterAccess::ReadWrite)
                    .unwrap(),
            ],
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _)| {
            let value = references[0].read()?;
            let outputs = value.context().bind(
                ArrayIrOperation::from(ArrayOperation::Sqrt(ryft_core::SqrtOperation::new())),
                vec![],
                std::slice::from_ref(&value),
            )?;
            references[0].write(&outputs[0])?;
            Ok(())
        })
        .unwrap();
        let verified = definition.verify().unwrap();
        assert!(matches!(
                validate(&verified, &Target::new(9, 0).unwrap(), &Options::default(), &KernelSchedule::default())
                .map_err(Error::into_cause),
            Err(Error::Unsupported { operation: "sqrt", reason })
                if reason == "operation or its metadata has no baseline scalar implementation"));
    }

    #[test]
    fn test_validate_rejects_assertions() {
        let operation = KernelCallOperation::new(
            Grid::empty(),
            vec![
                KernelParameter::whole_array(ArrayType::scalar(DataType::Boolean), KernelParameterAccess::ReadOnly)
                    .unwrap(),
            ],
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _)| {
            let predicate = references[0].read()?;
            predicate.context().bind(
                ArrayIrOperation::Assert(ryft_core::AssertOperation::new("check")),
                vec![],
                std::slice::from_ref(&predicate),
            )?;
            Ok(())
        })
        .unwrap();
        let verified = definition.verify().unwrap();
        assert!(matches!(
            validate(&verified, &Target::new(9, 0).unwrap(), &Options::default(), &KernelSchedule::default())
                .map_err(Error::into_cause),
            Err(Error::Unsupported { operation: "assert", reason })
                if reason == "runtime assertions require native failure propagation"
        ));
    }

    #[test]
    fn test_validate_rejects_casts_and_guard_checks() {
        for (checked, native) in
            [(Some(true), false), (Some(false), false), (Some(true), true), (Some(false), true), (None, false)]
        {
            let operation = KernelCallOperation::new(
                Grid::empty(),
                vec![
                    KernelParameter::whole_array(ArrayType::scalar(DataType::F32), KernelParameterAccess::ReadWrite)
                        .unwrap(),
                ],
            )
            .unwrap();
            let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _)| {
                let value = references[0].read()?;
                let r#type = value.r#type().into_owned();
                let operation = if let Some(checked) = checked {
                    if native {
                        let ryft_core::ArrayIrType::Array(r#type) = r#type else { unreachable!() };
                        let operation = if checked {
                            CastOperation::checked(r#type.clone(), vec![r#type; 2]).unwrap()
                        } else {
                            CastOperation::unchecked(r#type.clone(), vec![r#type; 2]).unwrap()
                        };
                        ArrayIrOperation::Array(ArrayOperation::Cast(operation))
                    } else {
                        let operation = if checked {
                            CastOperation::checked(r#type.clone(), vec![r#type; 2]).unwrap()
                        } else {
                            CastOperation::unchecked(r#type.clone(), vec![r#type; 2]).unwrap()
                        };
                        ArrayIrOperation::Cast(operation)
                    }
                } else {
                    ArrayIrOperation::from(GuardOperation::new("kernel", vec![r#type.clone(); 2]))
                };
                let outputs = value.context().bind(operation, vec![], &[value.clone(), value.clone()])?;
                references[0].write(&outputs[0])?;
                Ok(())
            })
            .unwrap();
            let verified = definition.verify().unwrap();
            let error =
                validate(&verified, &Target::new(9, 0).unwrap(), &Options::default(), &KernelSchedule::default())
                    .err()
                    .unwrap()
                    .into_cause();
            assert!(
                matches!(&error, Error::Unsupported { operation, reason }
                if *operation == if checked.is_some() { "cast" } else { "guard" }
                    && reason == if checked.is_some() { "casts are not supported by the baseline scalar lowering" }
                        else { "runtime type checks require native failure propagation" }),
                "checked={checked:?}, native={native}: {error:?}",
            );
        }
    }

    #[test]
    fn test_validate_async_copy_windows() {
        let definition = |extent, access| {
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
            let scratch = ScratchOperation::new(ArrayType::new_static(DataType::F32, [4]), 16).unwrap();
            KernelDefinition::trace(call, |(references, _)| {
                let context = references[0].context();
                let destination = context.bind(scratch.clone(), vec![], &[])?.remove(0);
                let token = context.bind(AsyncCopyOperation::new(), vec![], &[references[0].clone(), destination])?;
                context.bind(WaitOperation, vec![], &token)?;
                Ok(())
            })
            .unwrap()
        };
        let complete = definition(8, KernelParameterAccess::ReadOnly);
        let _ = lowered_module(&complete);

        // The portable verifier already rejects this tail. The native proof also rejects it without relying
        // on a particular qualification strategy in the verifier.
        let partial = definition(7, KernelParameterAccess::ReadOnly);
        assert!(matches!(
            partial.verify(),
            Err(KernelInitializationError::Memory(KernelMemoryError::UnmaskedWindowAccess { operation: "async_copy" }))
        ));
        let call = partial.operation();
        assert!(matches!(
            memory::validate_source_window(&call.parameters()[0], &[], call.grid()),
            Err(Error::Unsupported { operation: "async_copy", reason })
                if reason == "native async copies require complete statically bounded source windows"
        ));
        assert_eq!(
            rejection(&definition(8, KernelParameterAccess::ReadWrite)),
            ("async_copy", "entry-region copies require a read-only global source and private scratch".to_owned()),
        );

        // A complete mapped window is sufficient for scalar transfers. TMA still requires the whole root.
        let kernel = complete.verify().unwrap();
        let target = Target::new(12, 1).unwrap();
        let result = validate(&kernel, &target, &Options::default().with_tma(true), &KernelSchedule::default());
        assert!(matches!(
            result.map_err(Error::into_cause),
            Err(Error::Unsupported { operation: "async_copy", reason })
                if reason == "TMA source must be a full read-only global reference parameter"
        ));
    }

    #[test]
    fn test_validate_async_copy_branch() {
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
            ("async_copy", "loop copies require one direct loop body with a read-only global source".to_owned()),
        );
    }

    #[test]
    fn test_validate_async_copy_selections() {
        // Static source selections are allowed. Each destination must still cover a full scratch allocation.
        for (source_extent, destination_extent) in [(3, 2), (2, 3)] {
            let operation = KernelCallOperation::new(
                Grid::empty(),
                vec![
                    KernelParameter::whole_array(
                        ArrayType::new_static(DataType::F32, [source_extent]),
                        KernelParameterAccess::ReadOnly,
                    )
                    .unwrap(),
                ],
            )
            .unwrap();
            let transforms = vec![ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(0, 2, 1)] }];
            let copy = AsyncCopyOperation::new()
                .with_source_transforms(transforms.clone())
                .with_destination_transforms(transforms);
            let scratch =
                ScratchOperation::new(ArrayType::new_static(DataType::F32, [destination_extent]), 16).unwrap();
            let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _)| {
                let context = references[0].context();
                let destination = context.bind(scratch.clone(), vec![], &[])?.remove(0);
                let token = context.bind(copy.clone(), vec![], &[references[0].clone(), destination])?.remove(0);
                context.bind(WaitOperation, vec![], &[token])?;
                Ok(())
            })
            .unwrap();
            if destination_extent == 2 {
                lowered_module(&definition);
            } else {
                assert_eq!(
                    rejection(&definition),
                    (
                        "async_copy",
                        "native async copies require whole scratch destinations and whole TMA sources".into()
                    )
                );
            }
        }

        // Selecting one row preserves native element alignment. TMA still requires a whole descriptor.
        let multi_row_operation = KernelCallOperation::new(
            Grid::empty(),
            vec![
                KernelParameter::whole_array(
                    ArrayType::new_static(DataType::F32, [2, 3]),
                    KernelParameterAccess::ReadOnly,
                )
                .unwrap(),
            ],
        )
        .unwrap();
        let partial_index_copy =
            AsyncCopyOperation::new().with_source_transforms(vec![ArrayReferenceTransform::Index {
                axis: 0,
                index: ArrayReferenceTransformIndex::Static(0),
            }]);
        let row_scratch = ScratchOperation::new(ArrayType::new_static(DataType::F32, [3]), 16).unwrap();
        let partial_index_definition: KernelDefinition =
            KernelDefinition::trace(multi_row_operation, |(references, _)| {
                let context = references[0].context();
                let destination = context.bind(row_scratch.clone(), vec![], &[])?.remove(0);
                let token =
                    context.bind(partial_index_copy.clone(), vec![], &[references[0].clone(), destination])?.remove(0);
                context.bind(WaitOperation, vec![], &[token])?;
                Ok(())
            })
            .unwrap();
        lowered_module(&partial_index_definition);
        let partial_index_verified = partial_index_definition.verify().unwrap();
        assert!(matches!(
            validate(
                &partial_index_verified,
                &Target::new(9, 0).unwrap(),
                &Options::default().with_tma(true),
                &KernelSchedule::default(),
            )
            .map_err(Error::into_cause),
            Err(Error::Unsupported { operation: "async_copy", reason })
                if reason == "native async copies require whole scratch destinations and whole TMA sources",
        ));
    }

    #[test]
    fn test_validate_rejects_async_copy_element_types() {
        // Single-byte elements have no grouped transport.
        let r#type = ArrayType::new_static(DataType::U8, [4]);
        let operation = KernelCallOperation::new(
            Grid::empty(),
            vec![KernelParameter::whole_array(r#type.clone(), KernelParameterAccess::ReadOnly).unwrap()],
        )
        .unwrap();
        let scratch = ScratchOperation::new(r#type, 16).unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _)| {
            let context = references[0].context();
            let destination = context.bind(scratch.clone(), vec![], &[])?.remove(0);
            let token =
                context.bind(AsyncCopyOperation::new(), vec![], &[references[0].clone(), destination])?.remove(0);
            context.bind(WaitOperation, vec![], &[token])?;
            Ok(())
        })
        .unwrap();
        let verified = definition.verify().unwrap();
        assert!(matches!(
            validate(&verified, &Target::new(9, 0).unwrap(), &Options::default(), &KernelSchedule::default())
                .map_err(Error::into_cause),
            Err(Error::Unsupported { operation: "async_copy", reason })
                if reason == "native async copies require 4- or 8-byte elements or aligned F16 or BF16 pairs",
        ));
    }

    #[test]
    fn test_validate_rejects_mapping_dimension_assertions() {
        // The bounds of `i - i` cannot prove that the subtraction never underflows, so it carries a runtime assertion,
        // which admission rejects in a block mapping exactly as lowering does.
        let coordinate = || Box::new(MappingExpression::GridCoordinate(0));
        let operation = KernelCallOperation::from_windows(
            Grid::new(vec![GridAxis::new(Dimension::Static(2), GridExecution::Parallel)]).unwrap(),
            vec![(
                ArrayType::new_static(DataType::F32, [2]),
                KernelParameterAccess::ReadOnly,
                ParameterWindow::BlockIndices {
                    block_shape: vec![1],
                    boundary: BoundaryPolicy::InBounds,
                    indices: vec![MappingExpression::Sub(coordinate(), coordinate())],
                },
            )],
            vec![],
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(operation, |_| Ok(())).unwrap();
        let verified = definition.verify().unwrap();
        assert!(matches!(
            validate(&verified, &Target::new(9, 0).unwrap(), &Options::default(), &KernelSchedule::default())
                .map_err(Error::into_cause),
            Err(Error::Unsupported { operation: "dimension_sub", reason })
                if reason == "runtime dimension assertions require native failure propagation",
        ));
    }

    #[test]
    fn test_validate_rejects_boundary_assertions() {
        // Coordinate product `c * (1 - c)` on `{0, 1}` is total over its dimension bounds and always evaluates to zero
        // when enumerated, yet its non-affine window start carries a boundary assertion that must be rejected both on
        // its own and when combined with a body assertion.
        for body_assertion in [false, true] {
            let coordinate = MappingExpression::GridCoordinate(0);
            let call = KernelCallOperation::from_windows(
                Grid::new(vec![GridAxis::sequential(2usize)]).unwrap(),
                vec![(
                    ArrayType::new_static(DataType::I32, [2]),
                    KernelParameterAccess::ReadWrite,
                    ParameterWindow::ElementStarts {
                        block_shape: vec![2],
                        boundary: BoundaryPolicy::InBounds,
                        starts: vec![coordinate.clone() * (MappingExpression::Constant(1) - coordinate)],
                    },
                )],
                vec![],
            )
            .unwrap();
            let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
                let context = references[0].context();
                if body_assertion {
                    let scalar = context.lift(ArrayIrValue::Array(Array::scalar(1i32)?))?;
                    context.bind(
                        ArrayIrOperation::DimensionFromScalar(DimensionFromScalarOperation::new(
                            DimensionVariable::new("extent", DimensionBounds::new(0, Some(4))?).into(),
                        )),
                        vec![],
                        &[scalar],
                    )?;
                }
                references[0].write(&references[0].read()?)
            })
            .unwrap();
            let verified = definition.verify().unwrap();
            assert_eq!(verified.call_effect_classes(), EffectClasses::single(EffectClass::OrderedAssertion));
            assert_eq!(definition.body().effects().classes().contains(EffectClass::OrderedAssertion), body_assertion,);
            assert!(matches!(
                validate(&verified, &Target::new(9, 0).unwrap(), &Options::default(), &KernelSchedule::default()),
                Err(Error::Unsupported { operation: "kernel_call", reason })
                    if reason == "runtime checks in grid or block mappings require native failure propagation",
            ));
        }
    }

    #[test]
    fn test_validate_rejects_promoted_reference_add_updates() {
        // Canonical inference promotes a `U8` update to the `F32` referent, but updates add in their own element type.
        let operation = KernelCallOperation::new(
            Grid::empty(),
            vec![
                KernelParameter::whole_array(
                    ArrayType::new_static(DataType::F32, [2]),
                    KernelParameterAccess::ReadWrite,
                )
                .unwrap(),
            ],
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _)| {
            let context = references[0].context();
            let update = context.lift(ArrayIrValue::Array(Array::vector(vec![1u8, 2])?))?;
            context.accumulate(&references[0], &update, BoundaryPolicy::InBounds)
        })
        .unwrap();
        let verified = definition.verify().unwrap();
        assert!(matches!(
            validate(&verified, &Target::new(9, 0).unwrap(), &Options::default(), &KernelSchedule::default())
                .map_err(Error::into_cause),
            Err(Error::Unsupported { operation: "reference_add_update", reason })
                if reason == "updates require the element type of their reference",
        ));
    }

    #[test]
    fn test_module_zero_and_sequential_grid() {
        for (extent, expected) in
            [(0, vec!["gpu.launch", "gpu.terminator"]), (2, vec!["gpu.launch", "scf.for", "gpu.terminator"])]
        {
            let grid = Grid::new(vec![GridAxis::new(Dimension::Static(extent), GridExecution::Sequential)]).unwrap();
            let definition: KernelDefinition =
                KernelDefinition::trace(KernelCallOperation::new(grid, vec![]).unwrap(), |_| Ok(())).unwrap();
            let verified = definition.verify().unwrap();
            let context = Context::new();
            let (module, arguments, slots, shared) = module(
                &context,
                &verified,
                &Target::new(9, 0).unwrap(),
                &Options::default(),
                &KernelSchedule::default(),
            )
            .unwrap();
            assert_eq!(arguments, Vec::<ArrayType>::new());
            assert_eq!(slots, Vec::<usize>::new());
            assert_eq!(shared, 0);
            assert_eq!(control_snapshot(&module), expected);
            assert_serializes(&module);
        }
    }

    #[test]
    fn test_lowering_apply_transform_dynamic_indices() {
        for (data_type, extension, signed) in [
            (DataType::I32, Some("arith.extsi"), true),
            (DataType::I64, None, true),
            (DataType::U8, Some("arith.extui"), false),
            (DataType::U32, Some("arith.extui"), false),
            (DataType::U64, None, false),
        ] {
            let context = Context::new();
            let source_type = ArrayType::new_static(DataType::F32, [3]);
            let index_type = ArrayType::scalar(data_type);
            let module = module::build(
                &context,
                &Target::new(9, 0).unwrap(),
                "clamped_index",
                &[(0, source_type.clone()), (1, index_type.clone())],
                &[],
                &[],
                &[],
                [1, 1, 1],
                |block, globals, _, _| {
                    let lowering = lowering(&context, block.argument(3)?.as_ref(), block.argument(9)?.as_ref());
                    let source = lowering.reference(
                        block,
                        Buffer {
                            owner: ValueId::new(RegionId::new(0), AtomId::new(0)),
                            storage: Storage::Global(globals[0]),
                            r#type: source_type.clone(),
                        },
                    )?;
                    let index = Lowered::Array(Buffer {
                        owner: ValueId::new(RegionId::new(0), AtomId::new(1)),
                        storage: Storage::Global(globals[1]),
                        r#type: index_type.clone(),
                    });
                    let view = lowering.apply_transform(
                        block,
                        &source,
                        &ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Dynamic },
                        &[index],
                    )?;
                    assert_eq!(view.shape, Vec::<usize>::new());
                    assert!(view.predicate.is_some());
                    Ok(())
                },
            )
            .unwrap();
            assert_eq!(module.verify(), Ok(true));
            let mut clamps = Vec::new();
            module.as_operation().unwrap().walk(WalkOrder::PreOrder, |operation| {
                let name = operation.name();
                let name = name.as_str().unwrap();
                if matches!(
                    name,
                    "arith.index_cast"
                        | "arith.index_castui"
                        | "arith.extsi"
                        | "arith.extui"
                        | "arith.cmpi"
                        | "arith.select"
                        | "arith.maxsi"
                        | "arith.minui"
                ) {
                    clamps.push(name.to_owned());
                }
                WalkResult::Advance
            });

            // Signed indices first count negative values from the end of the axis, then clamp to the valid range.
            let mut expected = extension.into_iter().map(str::to_owned).collect::<Vec<_>>();
            if signed {
                expected.extend(["arith.cmpi".to_owned(), "arith.select".to_owned(), "arith.maxsi".to_owned()]);
            }

            // The cast to the target index type follows the clamp, which always operates on widened values.
            expected.extend(["arith.minui", "arith.index_castui", "arith.minui", "arith.minui"].map(str::to_owned));

            // The window's validity predicate compares the clamped index against the axis extent.
            expected.push("arith.cmpi".to_owned());
            assert_eq!(clamps, expected);
        }
    }

    #[test]
    fn test_lowering_apply_transform_masked_scalar_preserves_predicate() {
        let context = Context::new();
        let source_type = ArrayType::new_static(DataType::F32, [3]);
        let module = module::build(
            &context,
            &Target::new(9, 0).unwrap(),
            "masked_scalar",
            &[(0, source_type.clone())],
            &[],
            &[],
            &[],
            [1, 1, 1],
            |block, globals, _, _| {
                let lowering = lowering(&context, block.argument(3)?.as_ref(), block.argument(9)?.as_ref());
                let source = lowering.reference(
                    block,
                    Buffer {
                        owner: ValueId::new(RegionId::new(0), AtomId::new(0)),
                        storage: Storage::Global(globals[0]),
                        r#type: source_type.clone(),
                    },
                )?;
                let zero = lowering.index(block, 0)?;
                let window = lowering.window(block, &source, &[zero], &[8])?;
                let scalar = lowering.apply_transform(
                    block,
                    &window,
                    &ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Static(7) },
                    &[],
                )?;
                assert_eq!(scalar.shape, Vec::<usize>::new());
                assert_eq!(scalar.valid.len(), 0);
                let predicate = scalar.predicate.unwrap();
                let (_, valid) = lowering.address(block, &scalar, zero)?;
                let guard = block.operations()?.last().unwrap()?;
                assert_eq!(guard.name().as_str(), Ok("arith.andi"));
                assert_eq!(guard.operand_value(1)?, predicate);
                assert_eq!(guard.result(0)?.as_ref(), valid);
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(module.verify(), Ok(true));
    }

    #[test]
    fn test_module_condition_preserves_branches() {
        let operation = KernelCallOperation::new(
            Grid::empty(),
            vec![
                KernelParameter::whole_array(ArrayType::scalar(DataType::Boolean), KernelParameterAccess::ReadOnly)
                    .unwrap(),
                KernelParameter::whole_array(ArrayType::scalar(DataType::I64), KernelParameterAccess::ReadWrite)
                    .unwrap(),
            ],
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _)| {
            let predicate = references[0].read()?;
            let value = references[1].read()?;
            let result = predicate.condition(
                |inputs| {
                    inputs[0].context().bind(
                        ArrayIrOperation::from(ArrayOperation::Add(AddOperation::new())),
                        vec![],
                        &[inputs[0].clone(), inputs[0].clone()],
                    )
                },
                Ok,
                vec![value],
            )?;
            references[1].write(&result[0])?;
            Ok(())
        })
        .unwrap();
        assert_eq!(
            definition.interpret(vec![Array::scalar(true).unwrap(), Array::scalar(7i64).unwrap()], 1),
            Ok(vec![Array::scalar(14i64).unwrap()])
        );
        assert_eq!(
            definition.interpret(vec![Array::scalar(false).unwrap(), Array::scalar(7i64).unwrap()], 1),
            Ok(vec![Array::scalar(7i64).unwrap()])
        );
        let verified = definition.verify().unwrap();
        let context = Context::new();
        let (module, _, _, _) =
            module(&context, &verified, &Target::new(9, 0).unwrap(), &Options::default(), &KernelSchedule::default())
                .unwrap();
        assert_eq!(module.verify(), Ok(true));
        let mut branch_adds = Vec::new();
        module.as_operation().unwrap().walk(WalkOrder::PreOrder, |operation| {
            if operation.name().as_str() == Ok("scf.if") && operation.region_count() == 2 {
                let mut counts = Vec::new();
                for region in operation.regions() {
                    let mut count = 0;
                    for block in region.unwrap().blocks().unwrap() {
                        for child in block.unwrap().operations().unwrap() {
                            child.unwrap().walk(WalkOrder::PreOrder, |nested| {
                                if nested.name().as_str() == Ok("arith.addi") {
                                    count += 1;
                                }
                                WalkResult::Advance
                            });
                        }
                    }
                    counts.push(count);
                }
                if counts.iter().any(|count| *count > 0) {
                    branch_adds.push(counts);
                }
            }
            WalkResult::Advance
        });
        assert_eq!(branch_adds, vec![vec![1, 0]]);
        assert_serializes(&module);
    }

    #[test]
    fn test_module_dimension_from_scalar_bounds() {
        for (data_type, extension, lower_predicate, upper_predicate) in [
            (
                DataType::I32,
                Some("arith.extsi"),
                arith::IntegerComparisonPredicate::SignedLessThan,
                arith::IntegerComparisonPredicate::SignedGreaterThan,
            ),
            (
                DataType::I64,
                None,
                arith::IntegerComparisonPredicate::SignedLessThan,
                arith::IntegerComparisonPredicate::SignedGreaterThan,
            ),
            (
                DataType::U8,
                Some("arith.extui"),
                arith::IntegerComparisonPredicate::UnsignedLessThan,
                arith::IntegerComparisonPredicate::UnsignedGreaterThan,
            ),
            (
                DataType::U32,
                Some("arith.extui"),
                arith::IntegerComparisonPredicate::UnsignedLessThan,
                arith::IntegerComparisonPredicate::UnsignedGreaterThan,
            ),
            (
                DataType::U64,
                None,
                arith::IntegerComparisonPredicate::UnsignedLessThan,
                arith::IntegerComparisonPredicate::UnsignedGreaterThan,
            ),
        ] {
            let call = KernelCallOperation::new(
                Grid::empty(),
                vec![
                    KernelParameter::whole_array(ArrayType::scalar(data_type), KernelParameterAccess::ReadOnly)
                        .unwrap(),
                    KernelParameter::whole_array(ArrayType::scalar(DataType::I64), KernelParameterAccess::WriteOnly)
                        .unwrap(),
                ],
            )
            .unwrap();
            let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
                let context = references[0].context();
                let source = references[0].read()?;
                let dimension = context.bind(
                    ArrayIrOperation::DimensionFromScalar(DimensionFromScalarOperation::new(
                        DimensionVariable::new("extent", DimensionBounds::new(2, Some(5)).unwrap()).into(),
                    )),
                    vec![],
                    &[source],
                )?;
                let scalar = context.bind(
                    ArrayIrOperation::DimensionToScalar(DimensionToScalarOperation),
                    vec![],
                    &dimension,
                )?;
                references[1].write(&scalar[0])?;
                Ok(())
            })
            .unwrap();

            let verified = definition.verify().unwrap();
            let context = Context::new();
            let (module, _, _, _) = module(
                &context,
                &verified,
                &Target::new(9, 0).unwrap(),
                &Options::default(),
                &KernelSchedule::default(),
            )
            .unwrap();
            assert_eq!(module.verify(), Ok(true));
            let mut literals = Vec::new();
            let mut comparisons = Vec::new();
            module.as_operation().unwrap().walk(WalkOrder::PreOrder, |operation| {
                if operation.name().as_str() == Ok("arith.constant")
                    && operation.result(0).unwrap().r#type().unwrap() == context.signless_integer_type(64).as_ref()
                {
                    literals.push((
                        operation.result(0).unwrap().as_ref(),
                        operation.integer_attribute("value").unwrap().signless_value(),
                    ));
                }
                if operation.name().as_str() == Ok("arith.cmpi")
                    && operation.operand_value(0).unwrap().r#type().unwrap()
                        == context.signless_integer_type(64).as_ref()
                {
                    let right = operation.operand_value(1).unwrap();
                    let bound = literals.iter().find(|(value, _)| *value == right).unwrap().1;
                    comparisons.push((operation.integer_attribute("predicate").unwrap().signless_value(), bound));
                }
                WalkResult::Advance
            });
            assert_eq!(comparisons, vec![(lower_predicate as i64, 2), (upper_predicate as i64, 4)]);
            let mut guarded = Vec::new();
            module.as_operation().unwrap().walk(WalkOrder::PreOrder, |operation| {
                if matches!(operation.name().as_str(), Ok("arith.extsi" | "arith.extui" | "llvm.intr.trap")) {
                    guarded.push(operation.name().as_str().unwrap().to_owned());
                }
                WalkResult::Advance
            });
            let mut expected = extension.into_iter().map(str::to_owned).collect::<Vec<_>>();
            expected.push("llvm.intr.trap".to_owned());
            assert_eq!(guarded, expected);
            assert_serializes(&module);
        }
    }

    #[test]
    fn test_validate_scalar_extent_range() {
        let definition = |bounds| {
            let call = KernelCallOperation::new(Grid::empty(), vec![]).unwrap();
            let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
            let input = builder.add_constant(ArrayIrValue::Array(Array::scalar(3u8).unwrap()));
            let operation = DimensionFromScalarOperation::new(DimensionType::new("extent", bounds));
            builder.add_instruction(operation, vec![], vec![input], None).unwrap();
            KernelDefinition::new(call, builder.build(vec![], vec![], vec![]).unwrap()).unwrap()
        };
        let impossible = definition(DimensionBounds::new(256, Some(300)).unwrap());
        assert_eq!(
            rejection(&impossible),
            ("dimension_from_scalar", "no input scalar satisfies the declared dimension bounds".to_owned())
        );

        let total = definition(DimensionBounds::non_negative(Some(256)).unwrap());
        let source = lowered_module(&total);
        assert!(source.contains("arith.extui"));
        assert!(!source.contains("llvm.intr.trap"));
    }

    #[test]
    fn test_module_while_preserves_dimension_captures() {
        for replace_coordinate in [false, true] {
            let grid = Grid::new(vec![GridAxis::new(Dimension::Static(2), GridExecution::Parallel)]).unwrap();
            let operation = KernelCallOperation::from_windows(
                grid,
                vec![(
                    ArrayType::new_static(DataType::Boolean, [2]),
                    KernelParameterAccess::WriteOnly,
                    ParameterWindow::BlockIndices {
                        block_shape: vec![1],
                        boundary: BoundaryPolicy::InBounds,
                        indices: vec![MappingExpression::GridCoordinate(0)],
                    },
                )],
                vec![],
            )
            .unwrap();
            let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, coordinates)| {
                let context = coordinates[0].context().clone();
                let types = vec![coordinates[0].r#type().into_owned(); 2];
                let (_, condition) = NestedTracingContext::trace(
                    context.clone(),
                    |inputs: Vec<_>| Ok(vec![inputs[0].context().lift(ArrayIrValue::Array(Array::scalar(true)?))?]),
                    types.clone(),
                )?;
                let (_, body) = NestedTracingContext::trace(
                    context.clone(),
                    |inputs: Vec<_>| {
                        if replace_coordinate { Ok(vec![inputs[1].clone(), inputs[0].clone()]) } else { Ok(inputs) }
                    },
                    types,
                )?;
                let outputs = context.bind(
                    ArrayIrOperation::While(WhileOperation::new().with_iteration_bound(1)?),
                    vec![condition, body],
                    &[coordinates[0].clone(), coordinates[0].clone()],
                )?;

                // Writing a comparison of the loop result keeps the loop live.
                let equal = context.compare_dimension(&outputs[0], ComparisonDirection::Equal, 0)?;
                references[0].write(&equal.reshape([1])?)?;
                Ok(())
            })
            .unwrap();
            let verified = definition.verify().unwrap();
            let context = Context::new();
            if replace_coordinate {
                assert!(matches!(
                    validate(&verified, &Target::new(9, 0).unwrap(), &Options::default(), &KernelSchedule::default())
                        .map_err(Error::into_cause),
                    Err(Error::Unsupported { operation: "while", reason })
                        if reason == "operation has no baseline GPU lowering"
                ));
            } else {
                let (module, _, _, _) = module(
                    &context,
                    &verified,
                    &Target::new(9, 0).unwrap(),
                    &Options::default(),
                    &KernelSchedule::default(),
                )
                .unwrap();
                assert_serializes(&module);
            }
        }
    }

    #[test]
    fn test_module_while_preserves_reference_captures() {
        let operation = KernelCallOperation::new(
            Grid::empty(),
            vec![
                KernelParameter::whole_array(ArrayType::scalar(DataType::I32), KernelParameterAccess::ReadWrite)
                    .unwrap(),
            ],
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _)| {
            let context = references[0].context().clone();
            let types = vec![references[0].r#type().into_owned()];
            let (_, condition) = NestedTracingContext::trace(
                context.clone(),
                |inputs: Vec<_>| Ok(vec![inputs[0].context().lift(ArrayIrValue::Array(Array::scalar(true)?))?]),
                types.clone(),
            )?;
            let (_, body) = NestedTracingContext::trace(context.clone(), |inputs: Vec<_>| Ok(inputs), types)?;
            let outputs = context.bind(
                ArrayIrOperation::While(WhileOperation::new().with_iteration_bound(3)?),
                vec![condition, body],
                &references,
            )?;

            // Reading through the returned reference keeps this otherwise pure loop live.
            references[0].write(&outputs[0].read()?)?;
            Ok(())
        })
        .unwrap();
        let verified = definition.verify().unwrap();
        let context = Context::new();
        let (module, _, _, bytes) =
            module(&context, &verified, &Target::new(9, 0).unwrap(), &Options::default(), &KernelSchedule::default())
                .unwrap();

        // Only the predicate and final read need storage. Both barriers must precede the decision to enter
        // the body or leave the loop, even when every carry passes through unchanged.
        assert_eq!(bytes, 2 * 16);
        let mut operations = Vec::new();
        module.as_operation().unwrap().walk(WalkOrder::PreOrder, |operation| {
            if operation.name().as_str() == Ok("scf.condition") {
                let predicate = producer(operation.operand_value(0).unwrap());
                assert_eq!(predicate.name().as_str(), Ok("scf.if"));
                let evaluate = predicate.region(0).unwrap().blocks().unwrap().next().unwrap().unwrap();
                for child in evaluate.operations().unwrap() {
                    let name = child.unwrap().name().as_str().unwrap().to_owned();
                    if matches!(name.as_str(), "gpu.barrier" | "memref.load" | "scf.yield") {
                        operations.push(name);
                    }
                }
            }
            WalkResult::Advance
        });
        assert_eq!(operations, ["gpu.barrier", "memref.load", "gpu.barrier", "scf.yield"]);
        assert_serializes(&module);
    }
}
