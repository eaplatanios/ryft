//! Cooperative lowering of canonical array values and reference effects into a CUDA thread block.
//!
//! A reference view records how many of its elements are valid along each axis, together with a predicate for its
//! indexed away axes, so every element access checks the validity of the window that it reads or writes. Reference
//! reads, writes, swaps, and add updates, [`TileLoadOperation`](ryft_kernels::TileLoadOperation),
//! [`MaskedLoadOperation`](ryft_kernels::MaskedLoadOperation),
//! [`MaskedStoreOperation`](ryft_kernels::MaskedStoreOperation), and
//! [`MaskedSwapOperation`](ryft_kernels::MaskedSwapOperation) access only the valid elements that their explicit
//! mask, if any, selects, and a load or swap takes the corresponding element of its `other` input, or zero for an
//! unmasked read, for every other element. A swap always reads before it writes, even when its old value is dead,
//! which is equivalent to a store because the read selects only the elements that the swap then overwrites. A
//! [`WindowMaskOperation`](ryft_kernels::WindowMaskOperation) stores that same validity predicate for every element of
//! an ordinary memory view without accessing the view.
//!
//! An atomic addition requires a whole, naturally aligned global F32 scalar with exclusive atomic access.
//! Thread zero in the first block of each program issues the update once, even when two blocks execute the
//! same program. The other threads participate in the barrier before the update's shared storage can be reused.
//!
//! The host rejects an in-bounds tile load whose window leaves its source view and any tile load whose window limit
//! exceeds the canonical dimension width, and the native module cannot report such a failure at run time. Admission
//! therefore requires the start bounds of every tile load to rule it out, so an admitted in-bounds load reads only
//! valid elements and lowers like a masked one.

use std::collections::HashMap;
use std::num::NonZeroU32;

use ryft_core::{
    Array, ArrayIrOperation, ArrayIrType, ArrayIrValue, ArrayOperation, ArrayReferenceTransform,
    ArrayReferenceTransformIndex, ArraySliceAxis, ArrayType, Atom, AtomId, ComparisonDirection, ConstantOperation,
    DataType, Dimension, EffectClass, InstructionId, Operation as CoreOperation, ReferenceAccessOperation,
    ReferenceTransform, RegionRef, Typed, ValueId, validated_reference_access_descriptors,
};
use ryft_kernels::{
    BoundaryPolicy, GridExecution, KernelExtension, KernelOperation, KernelParameterAccess, KernelSchedule,
    TILE_LOAD_OPERATION_NAME, TileLoadWindowError, VerifiedKernel,
};
use ryft_mlir::dialects::{arith, gpu, llvm, memref, nvvm, scf};
use ryft_mlir::{
    Block, Context, DetachedBlock, DetachedOp, Module, Operation, Type, TypeRef, UnknownLocationRef, Value, ValueRef,
};

use crate::kernels::gpu::lowering::memory::CopyToken;
use crate::kernels::gpu::lowering::module::element_type;
use crate::kernels::gpu::lowering::tmem::{Tmem, TmemToken};
use crate::kernels::gpu::synchronization::{CtaSynchronization, SynchronizationEvent};
use crate::kernels::gpu::{Error, GpuOperation, Options, Target, TmemOperation};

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

/// Physical flat storage paired with its canonical logical array type.
#[derive(Clone)]
struct Buffer<'c, 't> {
    /// Canonical owner shared by every alias of this physical allocation.
    owner: ValueId,

    /// Whether this buffer is an actual workgroup attribution rather than a global argument.
    shared: bool,

    /// Flat global or workgroup memref.
    value: KernelValue<'c, 't>,

    /// Logical shape, element type, and placement constraints.
    r#type: ArrayType,
}

/// An allocation-preserving logical view; validity is checked before every physical reference access.
#[derive(Clone)]
struct Reference<'c, 't> {
    /// Exact root-relative selection when established statically; dynamic windows carry no speculative proof.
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
    Array(Buffer<'c, 't>),
    Dimension(KernelValue<'c, 't>),
    Reference(Reference<'c, 't>),
    Token(CopyToken<'c, 't>),
    Tmem(Tmem<'c, 't>),
    TmemToken(TmemToken<'c, 't>),
}

impl<'c, 't> Lowered<'c, 't> {
    /// Extracts a verifier-established ordinary array input.
    fn array(&self) -> &Buffer<'c, 't> {
        let Self::Array(value) = self else { unreachable!() };
        value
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

    /// Local CTA rank in a two-block cluster; absent for ordinary single-CTA programs.
    cluster_rank: Option<KernelValue<'c, 't>>,

    /// Preallocated transport storage, keyed by the canonical source value identity.
    storage: HashMap<ValueId, Buffer<'c, 't>>,

    /// Native by-value TMA descriptor pointers, keyed by the canonical completion token.
    tma_descriptors: HashMap<ValueId, KernelValue<'c, 't>>,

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

    /// Loads one physical element. Callers must establish bounds before emitting this operation.
    fn load(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        buffer: &Buffer<'c, 't>,
        index: KernelValue<'c, 't>,
    ) -> Result<KernelValue<'c, 't>, Error> {
        append(
            block,
            memref::load(
                buffer.value,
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
        if let Some(rank) = self.cluster_rank.filter(|_| !buffer.shared) {
            let zero = self.index(block, 0)?;
            let leader =
                append(block, arith::cmpi(rank, zero, arith::IntegerComparisonPredicate::Equal, self.location)?)?;
            let mut body = self.context.block(&[] as &[(TypeRef, UnknownLocationRef)]);
            body.append_operation(memref::store(value, buffer.value, &[index], false, None, self.location)?)?;
            body.append_operation(scf::r#yield(&[], self.location)?)?;
            block.append_operation(scf::r#if(leader, &[], body.try_into()?, None, self.location)?)?;
        } else {
            block.append_operation(memref::store(value, buffer.value, &[index], false, None, self.location)?)?;
        }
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
        let upper = self.index(block, count)?;
        let mut body = self.context.block(&[(self.context.index_type().as_ref(), self.location)]);
        let index = body.argument(0)?.as_ref();
        function(self, &mut body, index)?;
        body.append_operation(scf::r#yield(&[], self.location)?)?;
        block.append_operation(scf::r#for(
            self.thread,
            upper,
            self.threads,
            &[],
            false,
            body.try_into()?,
            self.location,
        )?)?;
        Ok(())
    }

    /// Publishes completed shared-memory writes before subsequent cross-thread reads.
    fn barrier(&mut self, block: &mut DetachedBlock<'c, 't>) -> Result<(), Error> {
        if let Some(plans) = &self.synchronization {
            let participants = plans[0].participants().get();
            for thread in 0..participants {
                self.record_synchronization(None, thread, SynchronizationEvent::Barrier { site: self.next_barrier })?;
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
        if !buffer.shared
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
        let base = append(block, memref::extract_aligned_pointer_as_index(buffer.value, self.location)?)?;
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
    r#type.static_shape().map(|shape| shape.dimensions().to_vec()).ok_or_else(|| Error::Unsupported {
        operation: "array type",
        reason: "dynamic shapes must be specialized before GPU compilation".to_owned(),
    })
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

/// Checks source support before any native module is constructed or an artifact cache is consulted.
pub(super) fn validate<Extension: KernelExtension + Into<GpuOperation>>(
    kernel: &VerifiedKernel<'_, Extension>,
    target: &Target,
    options: &Options,
    schedule: &KernelSchedule,
) -> Result<validation::Plan, Error> {
    memory::validate_async_copies(
        kernel
            .definition()
            .body()
            .entry_region_ref()
            .instructions()
            .iter()
            .map(|instruction| instruction.operation()),
    )?;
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
    let mut async_copy_destinations = HashMap::<AtomId, Vec<usize>>::new();
    for (instruction_id, instruction) in kernel.definition().body().entry_region_ref().instructions_in_closure() {
        let supported = match instruction.operation() {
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
                let atoms = kernel.definition().body().regions().get(instruction_id.region()).unwrap().atoms();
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
                let atoms = kernel.definition().body().region(instruction_id.region())?.atoms();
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
            KernelOperation::Portable(ArrayIrOperation::Condition(_)) => instruction.outputs().iter().all(|id| {
                matches!(
                    kernel.definition().body().regions().get(instruction_id.region()).unwrap().atoms()[id.index()]
                        .r#type()
                        .as_ref(),
                    ryft_core::ArrayIrType::Array(_)
                )
            }),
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
            KernelOperation::TileLoad(operation) => {
                let atoms = kernel.definition().body().regions().get(instruction_id.region()).unwrap().atoms();
                let input_types = instruction
                    .inputs()
                    .iter()
                    .map(|input| atoms[input.index()].r#type().into_owned())
                    .collect::<Vec<_>>();
                operation.validate_total_windows(&input_types).map_err(|error| match error {
                    TileLoadWindowError::Type(error) => Error::Type(error),
                    TileLoadWindowError::Unproven { reason } => {
                        Error::Unsupported { operation: TILE_LOAD_OPERATION_NAME, reason: reason.to_owned() }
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
                // Native copies address whole roots. Reject partial transforms (views that select less than the whole
                // root) here, before any artifact lookup, instead of leaving them to fail during lowering. Full
                // identity slices and static zero indices on unit-extent axes keep the whole physical storage selected.
                let atoms = kernel.definition().body().regions().get(instruction_id.region()).unwrap().atoms();
                for (input, transforms) in [
                    (instruction.inputs()[0], operation.source_transforms()),
                    (instruction.inputs()[1], operation.destination_transforms()),
                ] {
                    let whole = match atoms[input.index()].r#type().as_ref() {
                        ArrayIrType::Reference(reference) => reference
                            .referent()
                            .static_shape()
                            .is_some_and(|shape| is_whole_reference_transforms(transforms, shape.dimensions())),
                        _ => false,
                    };
                    if !whole {
                        return Err(Error::Unsupported {
                            operation: operation.name(),
                            reason: "native async copies require transforms that select whole references".to_owned(),
                        });
                    }
                }
                // Every copied element is one native 4- or 8-byte transfer. The destination has the same element type,
                // because copies require exactly matching referent types.
                if !matches!(atoms[instruction.inputs()[0].index()].r#type().as_ref(),
                ArrayIrType::Reference(reference) if matches!(
                    reference.referent().data_type(),
                    DataType::I32 | DataType::U32 | DataType::F32 | DataType::I64 | DataType::U64 | DataType::F64
                )) {
                    return Err(Error::Unsupported {
                        operation: operation.name(),
                        reason: "native async copies require matching shapes and 4- or 8-byte elements".to_owned(),
                    });
                }
                let source_root_shape = match atoms[instruction.inputs()[0].index()].r#type().as_ref() {
                    ArrayIrType::Reference(reference) => {
                        reference.referent().static_shape().map(|shape| shape.dimensions().to_vec())
                    }
                    _ => None,
                };
                let consistent_destination = source_root_shape.is_some_and(|shape| {
                    async_copy_destinations.entry(instruction.inputs()[1]).or_insert_with(|| shape.clone()) == &shape
                });
                let entry = kernel.definition().body().entry_region_ref();
                let source = entry.input_ids().iter().position(|id| id == &instruction.inputs()[0]);
                let destination = entry
                    .instructions()
                    .iter()
                    .find(|candidate| candidate.outputs().contains(&instruction.inputs()[1]));
                let grid_axes = kernel.definition().operation().grid().axes();
                instruction_id.region() == entry.id()
                    && consistent_destination
                    && source.is_some_and(|index| {
                        kernel.definition().operation().parameters().get(index).is_some_and(|parameter| {
                            parameter.mapping().tiling_axes().is_some_and(|tiling| {
                                tiling.iter().all(|input| {
                                    input.is_none_or(|input_index| {
                                        !options.tma()
                                            && grid_axes
                                                .get(input_index)
                                                .is_some_and(|axis| axis.extent() == &Dimension::Static(1))
                                    })
                                })
                            }) && parameter
                                .r#type()
                                .static_shape()
                                .is_some_and(|shape| shape.dimensions() == parameter.mapping().block_shape())
                        })
                    })
                    && destination
                        .is_some_and(|instruction| matches!(instruction.operation(), KernelOperation::Scratch(_)))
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
    }
    validation::Plan::new(kernel, target, options, schedule)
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
        .map(|(owner, _)| if plan.tma_copies.iter().any(|copy| copy.destination == *owner) { 128 } else { 16 })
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
        &plan.tma_copies.iter().map(|copy| plan.parameter_slots[copy.source_parameter]).collect::<Vec<_>>(),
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
                if matches!(instruction.operation(), KernelOperation::AsyncCopy(_)) {
                    let source_id = ValueId::new(region.id(), instruction.inputs()[0]);
                    let destination_id = ValueId::new(region.id(), instruction.inputs()[1]);
                    if let Some(source_type) = synchronization_storage.get(&source_id).cloned() {
                        synchronization_storage.insert(destination_id, source_type);
                    }
                }
                if matches!(instruction.operation(), KernelOperation::Extension(extension)
                if matches!(extension.clone().into(), GpuOperation::Tmem(
                    TmemOperation::Allocate { .. } | TmemOperation::AllocateScales { .. }
                ))) {
                    let owner = instruction.outputs()[0];
                    let r#type = region.atoms()[owner.index()].r#type();
                    let ArrayIrType::Reference(reference) = r#type.as_ref() else { unreachable!() };
                    // The native address slot shares the source owner; simulation tracks its logical TMEM contents.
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
                    .map(|(copy, descriptor)| (copy.token, *descriptor))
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
                mma_stages: schedule.pipeline_stages().map(|stages| stages.get()).unwrap_or(1),
                synchronization: Some(vec![synchronization; target.blocks_per_cluster() as usize]),
                current_instruction: None,
                next_barrier: 0,
                storage: plan
                    .storage
                    .iter()
                    .zip(shared)
                    .map(|((id, r#type), value)| {
                        (*id, Buffer { owner: *id, shared: true, value: *value, r#type: r#type.clone() })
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
        plan: &validation::Plan,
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
                    shared: false,
                    value: globals[*slot],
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
        self.region(block, kernel.definition().body().entry_region_ref(), &inputs)?;
        if self.cluster_rank.is_some() {
            self.barrier(block)?;
        }
        Ok(())
    }

    /// Creates a whole-allocation view with canonical row-major strides.
    fn reference(&self, block: &mut DetachedBlock<'c, 't>, buffer: Buffer<'c, 't>) -> Result<Reference<'c, 't>, Error> {
        let shape = shape(&buffer.r#type)?;
        let strides = (0..shape.len()).map(|axis| shape[axis + 1..].iter().product()).collect();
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

    /// Reads valid lanes and selects explicit padding in a control-flow branch for all invalid lanes.
    fn read(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        reference: &Reference<'c, 't>,
        output: &Buffer<'c, 't>,
        other: Option<&Buffer<'c, 't>>,
        mask: Option<&Buffer<'c, 't>>,
    ) -> Result<(), Error> {
        self.distributed(block, output.r#type.element_count()?.unwrap(), |lowering, body, index| {
            let (offset, mut valid) = lowering.address(body, reference, index)?;
            if let Some(mask) = mask {
                let selected = lowering.load(body, mask, index)?;
                valid = append(body, arith::andi(valid, selected, lowering.location)?)?;
            }
            let mut selected = lowering.context.block::<TypeRef<'c, 't>, UnknownLocationRef<'c, 't>>(&[]);
            let value = lowering.load(&mut selected, &reference.buffer, offset)?;
            selected.append_operation(scf::r#yield(&[value], lowering.location)?)?;
            let mut unselected = lowering.context.block::<TypeRef<'c, 't>, UnknownLocationRef<'c, 't>>(&[]);
            let fallback = if let Some(other) = other {
                let other_index = if other.r#type.rank() == 0 { lowering.index(&mut unselected, 0)? } else { index };
                lowering.load(&mut unselected, other, other_index)?
            } else {
                lowering.literal(&mut unselected, output.r#type.data_type(), 0)?
            };
            unselected.append_operation(scf::r#yield(&[fallback], lowering.location)?)?;
            let value = append(
                body,
                scf::r#if(
                    valid,
                    &[element_type(lowering.context, output.r#type.data_type())?],
                    selected.try_into()?,
                    Some(unselected.try_into()?),
                    lowering.location,
                )?,
            )?;
            lowering.store(body, output, index, value)
        })?;
        self.barrier(block)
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
            let (offset, mut valid) = lowering.address(body, reference, index)?;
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

    /// Adds `update`, broadcast to the shape of a reference view, into the valid elements of that view. Each
    /// participant reads, adds into, and writes back only the elements that it owns, which is the read, addition, and
    /// write of one view that a reference add update stages in program order, so the update is not atomic.
    fn add_update(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        reference: &Reference<'c, 't>,
        update: &Buffer<'c, 't>,
    ) -> Result<(), Error> {
        let update_shape = shape(&update.r#type)?;
        let data_type = reference.buffer.r#type.data_type();
        self.distributed(block, reference.shape.iter().product(), |lowering, body, index| {
            let (offset, valid) = lowering.address(body, reference, index)?;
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
        if source.value == destination.value {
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
                    ArrayIrValue::Array(value) => {
                        let buffer = self.storage[&ValueId::new(region.id(), AtomId::new(index))].clone();
                        self.array(
                            block,
                            &ArrayOperation::Constant(ConstantOperation::new(value.clone())),
                            &[],
                            &buffer,
                        )?;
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
        for (instruction_index, instruction) in region.instructions().iter().enumerate() {
            self.current_instruction = Some(InstructionId::new(region.id(), instruction_index));
            let mut inputs =
                instruction.inputs().iter().map(|id| values[id.index()].clone().unwrap()).collect::<Vec<_>>();
            // Resolve each access path before lowering the memory operation. Dynamic bindings are trailing inputs;
            // the operation itself then receives its original base inputs with the viewed reference substituted.
            let operation = instruction.operation();
            let mut has_reference_access = false;
            for (input_index, descriptor) in
                validated_reference_access_descriptors(operation, instruction.inputs().len())?.iter().enumerate()
            {
                if let Some(descriptor) = descriptor {
                    has_reference_access = true;
                    // Empty paths also describe references with specialized storage, such as tensor memory.
                    // Preserve their native representation instead of treating them as ordinary memory buffers.
                    if descriptor.transforms().is_empty() {
                        continue;
                    }
                    let mut reference = inputs[input_index].reference().clone();
                    let mut binding_index = descriptor.bindings().start;
                    for transform in descriptor.transforms() {
                        let count = transform.binding_count();
                        reference = self.apply_transform(
                            block,
                            &reference,
                            transform,
                            &inputs[binding_index..binding_index + count],
                        )?;
                        binding_index += count;
                    }
                    inputs[input_index] = Lowered::Reference(reference);
                }
            }
            if has_reference_access {
                inputs.truncate(operation.base_input_count());
            }
            let output_ids =
                instruction.outputs().iter().map(|atom| ValueId::new(region.id(), *atom)).collect::<Vec<_>>();
            let output_buffers = output_ids.iter().map(|id| self.storage.get(id).cloned()).collect::<Vec<_>>();
            let output = || output_buffers[0].as_ref().unwrap();
            let results = match instruction.operation() {
                KernelOperation::Portable(ArrayIrOperation::Assert(_))
                | KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Assert(_))) => {
                    return Err(Error::Unsupported {
                        operation: "assert",
                        reason: "runtime assertions require native failure propagation".to_owned(),
                    });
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
                    }
                    vec![Lowered::Array(output().clone())]
                }
                KernelOperation::Extension(extension) => match extension.clone().into() {
                    GpuOperation::Tmem(operation) => match operation {
                        TmemOperation::Allocate { columns, .. } => vec![Lowered::Tmem(self.tmem_allocate(
                            block,
                            output_ids[0],
                            usize::from(columns),
                            output().value,
                            None,
                        )?)],
                        TmemOperation::AllocateScales { rows, blocks, data_type } => {
                            let scale_signs = if data_type == DataType::F8E4M3FN {
                                Some(Buffer {
                                    owner: output_ids[0],
                                    shared: true,
                                    value: self.instruction_scratch[&self.current_instruction.unwrap()][0],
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
                                output().value,
                                scale_signs,
                            )?)]
                        }
                        TmemOperation::CopyScales => {
                            let Lowered::Tmem(destination) = &inputs[1] else { unreachable!() };
                            let scratch = self.instruction_scratch[&self.current_instruction.unwrap()].clone();
                            vec![Lowered::TmemToken(self.tmem_scale_copy(
                                block,
                                inputs[0].array(),
                                destination,
                                output_ids[0],
                                output().value,
                                scratch[0],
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
                            let scratch = self.instruction_scratch[&self.current_instruction.unwrap()].clone();
                            vec![Lowered::TmemToken(self.tmem_mma(
                                block,
                                &[inputs[0].array().clone(), inputs[1].array().clone()],
                                destination,
                                output_ids[0],
                                output().value,
                                &[scratch[0], scratch[1]],
                                accumulate,
                                scales.as_ref(),
                            )?)]
                        }
                        TmemOperation::Commit => {
                            // Commit observes the same token again at Wait; update its canonical value slot.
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
                            self.tmem_load(block, source, output())?;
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
                    let zero = self.index(block, 0)?;
                    let mut value = self.load(block, inputs[0].array(), zero)?;
                    let data_type = inputs[0].array().r#type.data_type();
                    let signed = matches!(data_type, DataType::I32 | DataType::I64);
                    if data_type == DataType::I32 {
                        value =
                            append(block, arith::extsi(value, self.context.signless_integer_type(64), self.location)?)?;
                    } else if matches!(data_type, DataType::U8 | DataType::U32) {
                        value =
                            append(block, arith::extui(value, self.context.signless_integer_type(64), self.location)?)?;
                    }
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
                    self.read(block, inputs[0].reference(), output(), None, None)?;
                    vec![Lowered::Array(output().clone())]
                }
                KernelOperation::Portable(ArrayIrOperation::ReferenceWrite(_)) => {
                    self.write(block, inputs[0].reference(), inputs[1].array(), None)?;
                    vec![]
                }
                KernelOperation::Portable(ArrayIrOperation::ReferenceSwap(_)) => {
                    self.read(block, inputs[0].reference(), output(), None, None)?;
                    self.write(block, inputs[0].reference(), inputs[1].array(), None)?;
                    vec![Lowered::Array(output().clone())]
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
                            destination.buffer.value,
                            &[destination.offset],
                            lowering.location,
                        )?)?;
                        Ok(())
                    })?;
                    self.barrier(block)?;
                    vec![]
                }
                KernelOperation::Scratch(_) => vec![Lowered::Reference(self.reference(block, output().clone())?)],
                KernelOperation::AsyncCopy(_) => {
                    // Admission proved that both transform chains select the entire physical storage of their roots.
                    // Rebind the flat scratch destination at the source root's shape so whole-root copy and TMA
                    // descriptor lowering observe matching root shapes while later scratch accesses keep its own shape.
                    let source = values[instruction.inputs()[0].index()].as_ref().unwrap().reference();
                    let destination_root = values[instruction.inputs()[1].index()].as_ref().unwrap().reference();
                    let destination = self.reference(
                        block,
                        Buffer { r#type: source.buffer.r#type.clone(), ..destination_root.buffer.clone() },
                    )?;
                    vec![Lowered::Token(self.async_copy(block, source, &destination, output_ids[0])?)]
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
                    self.read(block, &window, output(), Some(inputs[rank + 1].array()), None)?;
                    vec![Lowered::Array(output().clone())]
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
                KernelOperation::MaskedSwap(_) => {
                    self.read(
                        block,
                        inputs[0].reference(),
                        output(),
                        Some(inputs[3].array()),
                        Some(inputs[2].array()),
                    )?;
                    self.write(block, inputs[0].reference(), inputs[1].array(), Some(inputs[2].array()))?;
                    vec![Lowered::Array(output().clone())]
                }
                KernelOperation::WindowMask(operation) => {
                    if !operation.transforms().is_empty() {
                        return Err(Error::Unsupported {
                            operation: instruction.operation().name(),
                            reason: "window masks do not yet support reference transforms".to_owned(),
                        });
                    }
                    // The reference input is not a reference access, so it keeps its native representation, and only
                    // ordinary memory views carry window validity.
                    let Lowered::Reference(reference) = &inputs[0] else {
                        return Err(Error::Unsupported {
                            operation: instruction.operation().name(),
                            reason: "window masks require an ordinary memory reference".to_owned(),
                        });
                    };
                    self.window_mask(block, reference, output())?;
                    vec![Lowered::Array(output().clone())]
                }
                KernelOperation::Portable(ArrayIrOperation::Condition(_)) => {
                    let zero = self.index(block, 0)?;
                    let predicate = self.load(block, inputs[0].array(), zero)?;
                    let mut branches = Vec::new();
                    for id in instruction.regions() {
                        let mut branch = self.context.block::<TypeRef<'c, 't>, UnknownLocationRef<'c, 't>>(&[]);
                        let results = self.region(&mut branch, region.with_id(*id)?, &inputs[1..])?;
                        for (result, destination) in results.iter().zip(&output_buffers) {
                            self.copy(&mut branch, result.array(), destination.as_ref().unwrap())?;
                        }
                        branch.append_operation(scf::r#yield(&[], self.location)?)?;
                        branches.push(branch.try_into()?);
                    }
                    let otherwise = branches.pop().unwrap();
                    let selected = branches.pop().unwrap();
                    block.append_operation(scf::r#if(predicate, &[], selected, Some(otherwise), self.location)?)?;
                    output_buffers.iter().map(|buffer| Lowered::Array(buffer.as_ref().unwrap().clone())).collect()
                }
                KernelOperation::Portable(ArrayIrOperation::While(operation)) => {
                    // The canonical while ABI has no separate capture prefix: every input is a carried value.
                    let mut carries = inputs.clone();
                    for (carry, destination) in carries.iter_mut().zip(&output_buffers) {
                        if let Lowered::Array(source) = carry {
                            let destination = destination.as_ref().unwrap();
                            self.copy(block, source, destination)?;
                            *source = destination.clone();
                        }
                    }
                    let initial = self.index(block, 0)?;
                    let bound = self.index(block, operation.iteration_bound().unwrap())?;
                    let index_type = self.context.index_type().as_ref();
                    let mut condition = self.context.block(&[(index_type, self.location)]);
                    let counter = condition.argument(0)?.as_ref();
                    let within_bound = append(
                        &mut condition,
                        arith::cmpi(
                            counter,
                            bound,
                            arith::IntegerComparisonPredicate::UnsignedLessThan,
                            self.location,
                        )?,
                    )?;
                    // Reaching the semantic bound skips the source condition, including all of its reference effects.
                    let mut evaluate = self.context.block::<TypeRef<'c, 't>, UnknownLocationRef<'c, 't>>(&[]);
                    let predicate = self.region(&mut evaluate, region.with_id(instruction.regions()[0])?, &carries)?;
                    let zero = self.index(&mut evaluate, 0)?;
                    let predicate = self.load(&mut evaluate, predicate[0].array(), zero)?;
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
                    let source_body = region.with_id(instruction.regions()[1])?;
                    let next = self.region(&mut body, source_body, &carries)?;
                    // Snapshot every next array into the already planned region-input storage before overwriting any
                    // carry. Sequential copies directly into carries would corrupt swaps and other alias permutations.
                    let mut snapshots = Vec::new();
                    for (next, input) in next.iter().zip(source_body.input_ids()) {
                        if let Lowered::Array(source) = next {
                            let snapshot = self.storage[&ValueId::new(source_body.id(), *input)].clone();
                            self.copy(&mut body, source, &snapshot)?;
                            snapshots.push(Some(snapshot));
                        } else {
                            snapshots.push(None);
                        }
                    }
                    for (snapshot, carry) in snapshots.iter().zip(&carries) {
                        if let Some(snapshot) = snapshot {
                            self.copy(&mut body, snapshot, carry.array())?;
                        }
                    }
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
                    carries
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
        }
        Ok(region.output_ids().iter().map(|id| values[id.index()].clone().unwrap()).collect())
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
                // A full slice leaves the address and validity unchanged. Preserve the whole-root proof needed by
                // asynchronous copies instead of routing this identity transform through the general window
                // calculation.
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
                        let zero = self.index(block, 0)?;
                        let value = self.load(block, inputs[0].array(), zero)?;
                        let unsigned = matches!(
                            inputs[0].array().r#type.data_type(),
                            DataType::U8 | DataType::U32 | DataType::U64,
                        );
                        let value = if unsigned {
                            append(block, arith::index_castui(value, self.context.index_type(), self.location)?)?
                        } else {
                            append(block, arith::index_cast(value, self.context.index_type(), self.location)?)?
                        };
                        let nonnegative = if unsigned {
                            value
                        } else {
                            // Negative indices count from the end of the axis once before clamping, exactly as the
                            // dynamic slices that reference discharge stages for this transform do.
                            let extent = self.index(block, source.shape[*axis])?;
                            let wrapped = append(block, arith::addi(value, extent, self.location)?)?;
                            let negative = append(
                                block,
                                arith::cmpi(
                                    value,
                                    zero,
                                    arith::IntegerComparisonPredicate::SignedLessThan,
                                    self.location,
                                )?,
                            )?;
                            let value = append(block, arith::select(negative, wrapped, value, self.location)?)?;
                            append(block, arith::maxsi(value, zero, self.location)?)?
                        };
                        let maximum = self.index(block, source.shape[*axis].saturating_sub(1))?;
                        append(block, arith::minui(nonnegative, maximum, self.location)?)?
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
    use pretty_assertions::assert_eq;
    use ryft_core::{
        AddOperation, ArrayIrType, CastOperation, Condition, ConditionOperation, Context as CoreContext,
        DimensionBounds, DimensionFromScalarOperation, DimensionToScalarOperation, DimensionType, DimensionValue,
        DimensionVariable, EffectClasses, GuardOperation, Layout, MAX_DIMENSION_EXTENT, NestedTracingContext,
        Placeholder, ProgramBuilder, ProgramError, ReferenceAtomicAddUpdate, ReferenceRead, ReferenceWrite,
        ReferenceWriteOperation, RegionId, Reshape, StridedLayout, WhileOperation,
    };
    use ryft_kernels::{
        AsyncCopyOperation, BlockMappingError, BoundaryPolicy, Grid, GridAxis, KernelCallOperation,
        KernelContextExtension, KernelDefinition, KernelParameter, KernelParameterAccess, MappingExpression,
        MaskedLoadOperation, ParameterWindow, ScratchOperation, TileLoadOperation, WaitOperation,
    };
    use ryft_macros::kernel;
    use ryft_mlir::dialects::mosaic::gpu::mosaic_gpu_serde_version;
    use ryft_mlir::{
        Attribute, BlockArgumentRef, IntegerAttributeRef, OperationRef, OperationResultRef, Region, WalkOrder,
        WalkResult,
    };
    use ryft_xla_sys::mlir::dialects::mosaic::gpu::MOSAIC_GPU_SERDE_VERSION;

    use super::*;

    /// Contributes one block reduction to a shared global scalar per logical grid point.
    #[kernel(crate = "ryft_kernels", grid(i = input.shape()[0].div_ceil(128)))]
    fn parallel_sum(
        #[input(data_type = F32, rank = 1, block = [128], index = [i])] input: &Array,
        #[inout(data_type = F32, rank = 0)] total: &mut Array,
    ) {
        total.atomic_accumulate(input.load().reduce_sum([0]));
    }

    /// Returns the operation that supplied `value` for the elected lane's guard.
    fn producer<'o, 'c, 't>(value: ValueRef<'o, 'c, 't>) -> OperationRef<'o, 'c, 't> {
        value.cast::<OperationResultRef>().unwrap().operation().unwrap()
    }

    /// Checks the exact election predicate for an update. A block contributes only when its rank is zero.
    fn assert_atomic_leader(operation: OperationRef<'_, '_, '_>, blocks: u32) {
        let guard = operation.parent_operation().unwrap().unwrap();
        assert_eq!(guard.name().as_str(), Ok("scf.if"));
        let predicate = producer(guard.operand_value(0).unwrap());
        let thread = if blocks == 2 {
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
        } else {
            predicate
        };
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

    /// Verifies and decodes the actual binary source consumed by the native runtime.
    fn assert_serializes(module: &Module<'_, '_>) {
        assert_eq!(module.verify(), Ok(true));
        let bytes = serialize(module).unwrap();
        let decoded = module.context().parse_module_from_bytes(&bytes).unwrap();
        assert_eq!(decoded.verify(), Ok(true));
        assert_eq!(mosaic_gpu_serde_version(&decoded), Ok(Some(i64::from(MOSAIC_GPU_SERDE_VERSION))));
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
        match validate(&verified, &Target::new(9, 0).unwrap(), &Options::default(), &KernelSchedule::default()) {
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
            Grid::new(vec![]).unwrap(),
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
            Grid::new(vec![]).unwrap(),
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
    fn test_module_scalar_reference_copy() {
        let operation = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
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
    fn test_module_async_copy_reference_transforms() {
        // Full identity slices keep the whole-root proof, so they are admitted and lower to the same native copy as a
        // copy without transforms.
        let r#type = ArrayType::new_static(DataType::F32, [3]);
        let operation = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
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
            Grid::new(vec![]).unwrap(),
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
            Grid::new(vec![]).unwrap(),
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
    fn test_module_masked_vector_load() {
        let r#type = ArrayType::new_static(DataType::I32, [4]);
        let operation = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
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
        // The constant value, the window mask, and the predicated masked store are each one distributed loop.
        assert_eq!(
            control_snapshot(&module),
            vec![
                "gpu.launch",
                "scf.for",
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
        module.as_operation().unwrap().walk(WalkOrder::PreOrder, |operation| {
            if operation.name().as_str() == Ok("arith.cmpi")
                && operation.operand_value(0).unwrap().r#type().unwrap() == context.index_type().as_ref()
                && operation.operand_value(1).unwrap().r#type().unwrap() == context.index_type().as_ref()
            {
                comparisons.push(operation.integer_attribute("predicate").unwrap().signless_value());
            }
            WalkResult::Advance
        });
        // The step comparison is the first equality, followed by the two element positions of the zero constant and
        // the unsigned bounds checks of the three window accesses.
        let equal = arith::IntegerComparisonPredicate::Equal as i64;
        let less = arith::IntegerComparisonPredicate::UnsignedLessThan as i64;
        assert_eq!(comparisons, vec![equal, equal, equal, less, less, less]);
        assert_eq!(
            control_snapshot(&module),
            vec![
                "gpu.launch",
                "scf.for",
                "scf.for",
                "gpu.barrier",
                "scf.if",
                "scf.for",
                "gpu.barrier",
                "scf.for",
                "scf.if",
                "gpu.barrier",
                "scf.for",
                "scf.if",
                "gpu.barrier",
                "scf.for",
                "scf.if",
                "gpu.barrier",
                "gpu.terminator",
            ],
        );
        assert_serializes(&module);
    }

    #[test]
    fn test_module_reference_atomic_add_update() {
        for (programs, blocks) in [(3, 1), (29, 1), (3, 2)] {
            let vector_type = ArrayType::new_static(DataType::F32, [programs * 128]);
            let scalar_type = ArrayType::scalar(DataType::F32);
            let definition = parallel_sum::definition(&vector_type, &scalar_type).unwrap();
            // These small integers and every partial sum are exactly representable in F32 in any order.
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
            let operation = KernelCallOperation::new(Grid::new(vec![]).unwrap(), vec![parameter]).unwrap();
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
        // One grid point makes the mixed accesses legal to the verifier. The adapter still rejects them.
        assert_eq!(
            rejection(&definition(Array::scalar(1f32).unwrap(), true)),
            (
                "reference_atomic_add_update",
                "atomic addition requires a read-write parameter with only atomic accesses".to_owned(),
            )
        );

        #[kernel(crate = "ryft_kernels")]
        fn indexed(#[inout(data_type = F32, rank = 1)] total: &mut Array) {
            total.index(0, 0).atomic_accumulate(1.0f32);
        }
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
    fn test_module_reference_add_update() {
        // A rank-0 update broadcasts to every element of the view, which each participant reads, adds into, and writes back.
        let operation = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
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
        let (module, _, _, _) =
            module(&context, &verified, &Target::new(9, 0).unwrap(), &Options::default(), &KernelSchedule::default())
                .unwrap();
        assert_eq!(
            control_snapshot(&module),
            vec!["gpu.launch", "scf.for", "gpu.barrier", "scf.for", "scf.if", "gpu.barrier", "gpu.terminator"],
        );
        assert_serializes(&module);
    }

    #[test]
    fn test_module_while_semantic_bound() {
        let operation = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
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
        // The always-true condition is deliberately unable to terminate this loop; only the semantic bound does.
        assert_eq!(
            definition.interpret(vec![Array::scalar(7i64).unwrap()], 1),
            Ok(vec![Array::scalar(10i64).unwrap()])
        );
        let verified = definition.verify().unwrap();
        let context = Context::new();
        let (module, _, _, _) =
            module(&context, &verified, &Target::new(9, 0).unwrap(), &Options::default(), &KernelSchedule::default())
                .unwrap();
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
            Grid::new(vec![]).unwrap(),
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
            let outputs = context
                .for_loop(0..1, vec![first, second], |_, inputs| Ok(vec![inputs[1].clone(), inputs[0].clone()]))?;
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
        let (module, _, _, _) =
            module(&context, &verified, &Target::new(9, 0).unwrap(), &Options::default(), &KernelSchedule::default())
                .unwrap();
        assert_serializes(&module);
    }

    #[test]
    fn test_validate_rejects_unsupported_array_operation() {
        let operation = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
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
        assert!(
            matches!(validate(&verified, &Target::new(9, 0).unwrap(), &Options::default(), &KernelSchedule::default()),
            Err(Error::Unsupported { operation: "sqrt", reason })
                if reason == "operation or its metadata has no baseline scalar implementation")
        );
    }

    #[test]
    fn test_validate_rejects_assertions() {
        let operation = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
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
        assert!(
            matches!(validate(&verified, &Target::new(9, 0).unwrap(), &Options::default(), &KernelSchedule::default()),
            Err(Error::Unsupported { operation: "assert", reason }) if reason == "runtime assertions require native failure propagation")
        );
    }

    #[test]
    fn test_validate_rejects_casts_and_guard_checks() {
        for (checked, native) in
            [(Some(true), false), (Some(false), false), (Some(true), true), (Some(false), true), (None, false)]
        {
            let operation = KernelCallOperation::new(
                Grid::new(vec![]).unwrap(),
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
                    .unwrap();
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
    fn test_validate_rejects_partial_async_copy_transforms() {
        // Admission rejects a partial source or destination selection before any native module is constructed.
        // `test_module_async_copy_reference_transforms` covers the admitted full identity slices.
        for (source_extent, destination_extent) in [(3, 2), (2, 3)] {
            let operation = KernelCallOperation::new(
                Grid::new(vec![]).unwrap(),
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
            let verified = definition.verify().unwrap();
            assert!(matches!(
                validate(&verified, &Target::new(9, 0).unwrap(), &Options::default(), &KernelSchedule::default()),
                Err(Error::Unsupported { operation: "async_copy", reason })
                    if reason == "native async copies require transforms that select whole references",
            ));
        }

        // Indexing an axis whose static extent exceeds 1 selects less than the whole physical storage and is rejected.
        let multi_row_operation = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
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
        let partial_index_verified = partial_index_definition.verify().unwrap();
        assert!(matches!(
            validate(
                &partial_index_verified,
                &Target::new(9, 0).unwrap(),
                &Options::default(),
                &KernelSchedule::default(),
            ),
            Err(Error::Unsupported { operation: "async_copy", reason })
                if reason == "native async copies require transforms that select whole references",
        ));
    }

    #[test]
    fn test_validate_rejects_async_copy_element_types() {
        // Every copied element is one native 4- or 8-byte transfer, so admission rejects 2-byte elements.
        let r#type = ArrayType::new_static(DataType::F16, [4]);
        let operation = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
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
            validate(&verified, &Target::new(9, 0).unwrap(), &Options::default(), &KernelSchedule::default()),
            Err(Error::Unsupported { operation: "async_copy", reason })
                if reason == "native async copies require matching shapes and 4- or 8-byte elements",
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
            validate(&verified, &Target::new(9, 0).unwrap(), &Options::default(), &KernelSchedule::default()),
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
        // Canonical inference promotes a U8 update to the F32 referent, but updates add in their own element type.
        let operation = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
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
            validate(&verified, &Target::new(9, 0).unwrap(), &Options::default(), &KernelSchedule::default()),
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
        for (data_type, cast, signed) in [
            (DataType::I32, "arith.index_cast", true),
            (DataType::I64, "arith.index_cast", true),
            (DataType::U8, "arith.index_castui", false),
            (DataType::U32, "arith.index_castui", false),
            (DataType::U64, "arith.index_castui", false),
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
                    let lowering = Lowering {
                        context: &context,
                        location: context.unknown_location(),
                        thread: block.argument(3)?.as_ref(),
                        threads: block.argument(9)?.as_ref(),
                        storage: HashMap::new(),
                        tma_descriptors: HashMap::new(),
                        instruction_scratch: HashMap::new(),
                        mma_stages: 1,
                        cluster_rank: None,
                        synchronization: None,
                        current_instruction: None,
                        next_barrier: 0,
                    };
                    let source = lowering.reference(
                        block,
                        Buffer {
                            owner: ValueId::new(RegionId::new(0), AtomId::new(0)),
                            shared: false,
                            value: globals[0],
                            r#type: source_type.clone(),
                        },
                    )?;
                    let index = Lowered::Array(Buffer {
                        owner: ValueId::new(RegionId::new(0), AtomId::new(1)),
                        shared: false,
                        value: globals[1],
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
            let mut expected = vec![cast.to_owned()];
            if signed {
                expected.extend(["arith.cmpi".to_owned(), "arith.select".to_owned(), "arith.maxsi".to_owned()]);
            }
            expected.extend(vec!["arith.minui".to_owned(); 3]);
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
                let lowering = Lowering {
                    context: &context,
                    location: context.unknown_location(),
                    thread: block.argument(3)?.as_ref(),
                    threads: block.argument(9)?.as_ref(),
                    storage: HashMap::new(),
                    tma_descriptors: HashMap::new(),
                    instruction_scratch: HashMap::new(),
                    mma_stages: 1,
                    cluster_rank: None,
                    synchronization: None,
                    current_instruction: None,
                    next_barrier: 0,
                };
                let source = lowering.reference(
                    block,
                    Buffer {
                        owner: ValueId::new(RegionId::new(0), AtomId::new(0)),
                        shared: false,
                        value: globals[0],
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
            Grid::new(vec![]).unwrap(),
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
                Grid::new(vec![]).unwrap(),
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
                    validate(&verified, &Target::new(9, 0).unwrap(), &Options::default(), &KernelSchedule::default()),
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
            Grid::new(vec![]).unwrap(),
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
            context.bind(
                ArrayIrOperation::While(WhileOperation::new().with_iteration_bound(1)?),
                vec![condition, body],
                &references,
            )?;
            Ok(())
        })
        .unwrap();
        let verified = definition.verify().unwrap();
        let context = Context::new();
        let (module, _, _, _) =
            module(&context, &verified, &Target::new(9, 0).unwrap(), &Options::default(), &KernelSchedule::default())
                .unwrap();
        assert_serializes(&module);
    }
}
