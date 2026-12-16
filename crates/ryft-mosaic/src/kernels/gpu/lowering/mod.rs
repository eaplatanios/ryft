//! Cooperative lowering of a verified kernel into a CUDA thread block or a pair of clustered blocks.
//!
//! The [compiler](crate::kernels::gpu::Compiler) checks each operation and its access requirements, then plans storage,
//! loop carries and native matrix transfers. It uses that plan to assign each kernel parameter a
//! [native buffer slot](crate::kernels::gpu::CompiledKernel::parameter_slots) and build the kernel body.
//!
//! Each logical program decodes parallel axes from the launch index and loops over sequential axes. At each grid
//! point, the block mappings select a window of each parameter before the body runs. Threads compute independent
//! output elements at a stride of one block. A thread that owns no elements still participates in the barriers that
//! publish outputs to its peers.
//!
//! Lowering tracks asynchronous copies and their completion tokens and packs matrix inputs for native instructions.
//! Before serialization, the compiler simulates communication within a [block](CtaSynchronization::simulate)
//! or [cluster](CtaSynchronization::simulate_cluster). Use [`Compiler::module`](crate::kernels::gpu::Compiler::module)
//! to inspect the MLIR, including the host entry point that loads the input and output buffer pointers.
//!
//! # Reference Access
//!
//! A reference view tracks the valid extent of each axis. Indexing removes an axis but preserves a predicate for
//! the selected coordinate. A [window mask](ryft_kernels::WindowMaskOperation) exposes this validity for each
//! element without reading the underlying storage.
//!
//! Reads, writes, swaps and add updates access only valid elements. [Masked loads](ryft_kernels::MaskedLoadOperation),
//! [stores](ryft_kernels::MaskedStoreOperation) and [swaps](ryft_kernels::MaskedSwapOperation) also check their
//! explicit mask. A masked load or swap takes the corresponding element of its `other` input for every excluded
//! element. An ordinary read uses zero. A swap snapshots a live result before writing. If verification shows that
//! the previous value is unused, the compiler issues only the store.
//!
//! An atomic addition requires a whole, naturally aligned global `F32` scalar with exclusive atomic access. Thread zero
//! in the first block of each program issues the update once, even when two blocks execute the same program. The other
//! threads participate in the barrier before the update's shared storage can be reused.
//!
//! [Tile loads](ryft_kernels::TileLoadOperation) use explicit padding. [Tile stores](ryft_kernels::TileStoreOperation)
//! clip each write to the valid part of the destination. Admission checks that tile limits fit the canonical dimension
//! width and that in-bounds windows fit their views. Checked scalar conversions retain their own traps.

use std::collections::{HashMap, HashSet};
use std::num::NonZeroU32;
use std::ops::Range;
use std::rc::Rc;

use ryft_core::{
    AddOperation, Array, ArrayIrOperation, ArrayIrType, ArrayIrValue, ArrayOperation, ArrayReferenceTransform,
    ArrayReferenceTransformIndex, ArraySliceAxis, ArrayType, Atom, AtomId, ConstantOperation, DataType, EffectClass,
    Instruction, InstructionId, Operation as CoreOperation, ReferenceAccessOperation, ReferenceTransform, RegionId,
    RegionRef, Typed, ValueId, validated_reference_access_descriptors,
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
    counted_loops: HashMap<InstructionId, (usize, Range<usize>)>,

    /// The entering array that can hold an elementwise sum in its own loop body.
    accumulators: HashMap<ValueId, AtomId>,

    /// Input buffer types followed by output buffer types, including both entries for each read-write parameter.
    buffer_types: Vec<ArrayType>,

    /// Index into [`Self::buffer_types`] for each kernel parameter, before inserting assertion tokens.
    buffer_indices: Vec<usize>,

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

    /// Whether the final CTA epilogue must relinquish its tensor memory allocation permit.
    uses_tmem: bool,

    /// Physical storage and scale placement for tensor memory products.
    matrix: MatrixPlan,

    /// Number of threads assigned to each prefetched operand. Warp zero issues the matrix work.
    producers: u32,
}

/// Maximum number of committed copy groups a single issuing thread can leave outstanding.
pub(super) fn copy_depth(schedule: &KernelSchedule) -> usize {
    schedule.buffering_depth().map_or(1, |depth| depth.get())
}

/// Checks source support and returns the storage and scheduling plan before construction or a cache lookup.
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

    for (id, instruction) in entry.instructions_in_closure() {
        validate_instruction(kernel, target, options, id, instruction)
            .map_err(|error| error.at_instruction(id, instruction.provenance()))?;
    }

    Plan::new(kernel, target, options, schedule)
}

/// Builds and simulates a verified kernel. Returns the MLIR module, the buffer types, the native slot for each kernel
/// parameter and the shared memory requirement in bytes, including alignment padding.
pub(super) fn module<'c, 't, Extension: KernelExtension + Into<GpuOperation>>(
    mlir_context: &'c Context<'t>,
    kernel: &VerifiedKernel<'_, Extension>,
    target: &Target,
    options: &Options,
    schedule: &KernelSchedule,
) -> Result<(Module<'c, 't>, Vec<ArrayType>, Vec<usize>, usize), Error> {
    let plan = validate(kernel, target, options, schedule)?;
    let call = kernel.definition().operation();
    let parallel_count = plan.parallel_count();
    let (shared_types, shared_alignments): (Vec<_>, Vec<_>) =
        plan.shared_layout().map(|(r#type, alignment)| (r#type.clone(), alignment)).unzip();

    // XLA inserts the ordered assertion token between the input and output buffers.
    let has_assertions = kernel.definition().body().effects().classes().contains(EffectClass::OrderedAssertion);
    let input_count = call.parameter_input_types().count();
    let buffer_layout = plan
        .buffer_types
        .iter()
        .enumerate()
        .map(|(index, r#type)| (index + usize::from(has_assertions && index >= input_count), r#type.clone()))
        .collect::<Vec<_>>();

    let module = module::build(
        mlir_context,
        target,
        "ryft_kernel",
        &buffer_layout,
        &shared_types,
        &shared_alignments,
        &plan.tma_copies.iter().map(|copy| plan.buffer_indices[copy.source_parameter()]).collect::<Vec<_>>(),
        [parallel_count.max(1) * target.blocks_per_cluster() as usize, 1, 1],
        |block, globals, shared, descriptors| {
            if parallel_count == 0 {
                return Ok(());
            }

            let location = mlir_context.unknown_location();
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
                CtaSynchronization::new(NonZeroU32::new(target.threads_per_block()).unwrap(), synchronization_storage)?;

            // `gpu.launch` supplies triples of block IDs, thread IDs, grid sizes and block sizes, followed by
            // cluster IDs when present. All work and cluster ranks use the X coordinate of each triple.
            let mut lowering = Lowering {
                mlir_context,
                location,
                thread: block.argument(3)?.as_ref(),
                threads: block.argument(9)?.as_ref(),
                cluster_rank: None,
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
                mma_stages: schedule.pipeline_stages().map_or(1, |stages| stages.get()),
                synchronization: vec![synchronization; target.blocks_per_cluster() as usize],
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

            let block_id = block.argument(0)?.as_ref();
            let mut remaining = if target.blocks_per_cluster() == 2 {
                let size = lowering.index(block, target.blocks_per_cluster() as usize)?;
                lowering.cluster_rank = Some(append(block, arith::remui(block_id, size, location)?)?);
                block.argument(12)?.as_ref()
            } else {
                block_id
            };

            // Decode the flattened launch index with the last parallel axis varying fastest.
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

            let synchronization = &lowering.synchronization;
            let result = if target.blocks_per_cluster() == 2 {
                synchronization[0].simulate_cluster(&synchronization[1]).map(|_| ())
            } else {
                synchronization[0].simulate().map(|_| ())
            };
            result.map_err(|error| {
                let instruction = error.instruction();
                let error = Error::from(error);
                if let Some(id) = instruction
                    && let Ok(source) = kernel.definition().body().instruction(id)
                {
                    error.at_instruction(id, source.provenance())
                } else {
                    error
                }
            })?;
            Ok(())
        },
    )?;
    let parameter_slots = plan.buffer_indices.iter().map(|&index| buffer_layout[index].0).collect();
    Ok((module, plan.buffer_types, parameter_slots, plan.shared_memory_bytes))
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

    /// Physical storage or the inputs needed to calculate an element on demand.
    storage: Storage<'c, 't>,

    /// Logical shape, element type, and placement constraints.
    r#type: ArrayType,
}

impl<'c, 't> Buffer<'c, 't> {
    /// Returns the uniform index value if it can be used without reading shared storage.
    fn uniform_index(&self) -> Option<KernelValue<'c, 't>> {
        if let Storage::View(view) = &self.storage
            && let ScalarView::Index(value) = view.as_ref()
        {
            Some(*value)
        } else {
            None
        }
    }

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
    /// A global input or output buffer. A read-write parameter uses its aliased output buffer.
    Global(KernelValue<'c, 't>),

    /// A workgroup allocation for a materialized array or a scratch reference.
    Shared(KernelValue<'c, 't>),

    /// A scalar expression with no corresponding allocation.
    View(Rc<ScalarView<'c, 't>>),
}

/// A uniform value or a deferred expression evaluated at the logical index requested by its consumer.
/// Deferred expressions have one use in the same region, a bounded depth and no intervening writes.
enum ScalarView<'c, 't> {
    /// A uniform `I64` literal, dimension, counted induction variable or arithmetic on these values.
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

    /// Validity carried by indexed away axes, including scalar views of masked windows.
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
    valid_extents: Vec<KernelValue<'c, 't>>,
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

    /// The completion barrier for a matrix multiplication or scale copy in tensor memory.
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

/// Threads that issue a native operation. Only the X launch dimension varies.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum Participants {
    /// All threads in warp zero of each block.
    FirstWarp,

    /// Thread zero of each block.
    FirstThread,

    /// Thread zero of the first block, including a single-block launch.
    ClusterLeader,
}

/// Mutable construction state for one logical program's cooperative CUDA block.
struct Lowering<'c, 't> {
    /// Owner of every generated operation and type.
    mlir_context: &'c Context<'t>,

    /// Source location used for generated operations.
    location: UnknownLocationRef<'c, 't>,

    /// Current thread's flattened CUDA thread index.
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

    /// Committed groups in FIFO order. Every thread participates in a group, even if it moves no data.
    copy_groups: Vec<(ValueId, KernelValue<'c, 't>)>,

    /// Canonical scratch roots whose consumers must participate in the copy-publication proof.
    copy_destinations: HashSet<ValueId>,

    /// Native operand transports owned by their canonical matrix instruction.
    instruction_scratch: HashMap<InstructionId, Vec<KernelValue<'c, 't>>>,

    /// Maximum outstanding committed warpgroup groups.
    mma_stages: usize,

    /// Communication events in emission order for each block in the cluster.
    synchronization: Vec<CtaSynchronization>,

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
            arith::constant(
                self.mlir_context.integer_attribute(self.mlir_context.index_type(), value as i64),
                self.location,
            )?,
        )
    }

    /// Emits an integer constant with the exact bit pattern required by the native instruction.
    fn integer(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        width: usize,
        bits: u64,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let value = self.mlir_context.integer_attribute(self.mlir_context.signless_integer_type(width), bits as i64);
        append(block, arith::constant(value, self.location)?)
    }

    /// Returns the aligned byte address used by shared memory descriptors and pointers.
    fn shared_address(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        value: KernelValue<'c, 't>,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let address = append(block, memref::extract_aligned_pointer_as_index(value, self.location)?)?;
        append(block, arith::index_castui(address, self.mlir_context.signless_integer_type(64), self.location)?)
    }

    /// Converts the shared address to the pointer used by native copies and barriers.
    fn shared_pointer(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        value: KernelValue<'c, 't>,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let address = self.shared_address(block, value)?;
        append(block, llvm::inttoptr(address, self.mlir_context.llvm_pointer_type(3)?, self.location)?)
    }

    /// Loads one logical element. Callers must establish bounds on the logical index. A tile view separately
    /// guards its physical access, so a padded element never reads beyond its source.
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
                element_type(self.mlir_context, buffer.r#type.data_type())?,
                false,
                None,
                self.location,
            )?,
        )
    }

    /// Stores one physical element. Callers must establish unique thread ownership and bounds.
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

    /// Runs the operation on the selected threads while keeping subsequent barriers outside the branch.
    fn with_participants<F>(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        participants: Participants,
        function: F,
    ) -> Result<(), Error>
    where
        F: FnOnce(&mut Self, &mut DetachedBlock<'c, 't>) -> Result<(), Error>,
    {
        let limit = self.index(block, if participants == Participants::FirstWarp { 32 } else { 1 })?;
        let predicate = append(
            block,
            arith::cmpi(self.thread, limit, arith::IntegerComparisonPredicate::UnsignedLessThan, self.location)?,
        )?;
        let predicate = if let Some(rank) = self.cluster_rank.filter(|_| participants == Participants::ClusterLeader) {
            let zero = self.index(block, 0)?;
            let elected =
                append(block, arith::cmpi(rank, zero, arith::IntegerComparisonPredicate::Equal, self.location)?)?;
            append(block, arith::andi(predicate, elected, self.location)?)?
        } else {
            predicate
        };
        let mut body = self.mlir_context.block::<TypeRef<'c, 't>, UnknownLocationRef<'c, 't>>(&[]);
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
        let mut body = self.mlir_context.block(&[(self.mlir_context.index_type().as_ref(), self.location)]);
        let index = body.argument(0)?.as_ref();
        function(self, &mut body, index)?;
        body.append_operation(scf::r#yield(&[], self.location)?)?;
        block.append_operation(scf::r#for(first, upper, stride, &[], false, body.try_into()?, self.location)?)?;
        Ok(())
    }

    /// Publishes completed shared memory writes before subsequent cross-thread reads.
    fn barrier(&mut self, block: &mut DetachedBlock<'c, 't>) -> Result<(), Error> {
        if self.cluster_rank.is_some() && !self.copy_groups.is_empty() {
            // The peer observes shared storage only after a full local drain.
            self.wait_groups(block, 0)?;
        }

        // The simulator only needs a local barrier if it orders new communication.
        // Always emit the native barrier and retain both sides of a cluster rendezvous.
        if self.cluster_rank.is_some() || self.synchronization[0].needs_barrier() {
            let site = self.next_barrier;
            let remaining = self.copy_groups.len();
            let event = if remaining == 0 {
                SynchronizationEvent::Barrier { site }
            } else {
                SynchronizationEvent::PipelineBarrier { site, remaining }
            };
            self.record_uniform_synchronization(event)?;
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

        self.record_uniform_synchronization(SynchronizationEvent::ClusterBarrier { site: self.next_barrier })?;
        self.next_barrier += 1;
        block.append_operation(nvvm::cluster_arrive(&[], &[], &[], false, self.location)?)?;
        block.append_operation(nvvm::cluster_wait(&[], &[], &[], false, self.location)?)?;
        Ok(())
    }

    /// Records a thread's operation in every block or just the elected one.
    fn record_synchronization(
        &mut self,
        cta_index: Option<usize>,
        thread: u32,
        event: SynchronizationEvent,
    ) -> Result<(), Error> {
        let instruction = self.current_instruction.unwrap();
        for (index, plan) in self.synchronization.iter_mut().enumerate() {
            if cta_index.is_none_or(|cta| cta == index) {
                plan.record(thread, instruction, event.clone())?;
            }
        }
        Ok(())
    }

    /// Records the same event for every thread. Launch and epilogue barriers have no source instruction.
    fn record_uniform_synchronization(&mut self, event: SynchronizationEvent) -> Result<(), Error> {
        // The simulator identifies collectives by instruction. Reserve a region outside the program for barriers
        // emitted by the launch itself. Such barriers have a site but no instruction provenance to report.
        let instruction = self.current_instruction.unwrap_or_else(|| InstructionId::new(RegionId::new(usize::MAX), 0));
        for plan in &mut self.synchronization {
            plan.record_uniform(instruction, event.clone())?;
        }
        Ok(())
    }

    /// Nests sequential grid axes inside each parallel program, resolves the parameter windows for its coordinates
    /// and lowers the entry region once for each combination.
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
            let mut body = self.mlir_context.block(&[(self.mlir_context.index_type().as_ref(), self.location)]);
            coordinates[axis] = body.argument(0)?.as_ref();
            self.grid(&mut body, kernel, plan, globals, coordinates, axis + 1)?;
            body.append_operation(scf::r#yield(&[], self.location)?)?;
            block.append_operation(scf::r#for(lower, upper, step, &[], false, body.try_into()?, self.location)?)?;
            return Ok(());
        }

        let mut inputs = Vec::new();
        for (index, (parameter, &buffer_index)) in call.parameters().iter().zip(&plan.buffer_indices).enumerate() {
            let starts = self.mapping(block, parameter.mapping(), coordinates)?;
            let root = self.reference(
                block,
                Buffer {
                    owner: ValueId::new(
                        kernel.definition().body().entry_region_ref().id(),
                        kernel.definition().body().input_ids()[index],
                    ),
                    storage: Storage::Global(globals[buffer_index]),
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
                // Admission bounds the full product for every nonempty shape.
                stride *= extent;
            }
        }

        let valid_extents = shape.iter().map(|extent| self.index(block, *extent)).collect::<Result<Vec<_>, _>>()?;
        Ok(Reference {
            static_transform: Some(ArrayReferenceTransform::Slice {
                axes: shape.iter().map(|extent| ArraySliceAxis::new(0, *extent, 1)).collect(),
            }),
            buffer,
            shape,
            offset: self.index(block, 0)?,
            strides,
            valid_extents,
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

            let clipped = append(block, arith::minui(starts[axis], source.valid_extents[axis], self.location)?)?;
            let remaining = append(block, arith::subi(source.valid_extents[axis], clipped, self.location)?)?;
            let extent = self.index(block, shape[axis])?;
            result.valid_extents[axis] = append(block, arith::minui(remaining, extent, self.location)?)?;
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
            arith::constant(
                self.mlir_context.integer_attribute(self.mlir_context.signless_integer_type(1), 1),
                self.location,
            )?,
        )?;
        if let Some(predicate) = reference.predicate {
            valid = append(block, arith::andi(valid, predicate, self.location)?)?;
        }

        for axis in (0..reference.shape.len()).rev() {
            // An empty axis makes every access invalid. Keep the index calculation defined even on that path.
            let extent = self.index(block, reference.shape[axis].max(1))?;
            let coordinate = append(block, arith::remui(remaining, extent, self.location)?)?;
            remaining = append(block, arith::divui(remaining, extent, self.location)?)?;
            let in_bounds = append(
                block,
                arith::cmpi(
                    coordinate,
                    reference.valid_extents[axis],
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

    /// Evaluates one element of a reference read. Branch before loading so masked threads and clipped tiles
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

        let mut selected = self.mlir_context.block::<TypeRef<'c, 't>, UnknownLocationRef<'c, 't>>(&[]);
        let value = self.load(&mut selected, &reference.buffer, offset)?;
        selected.append_operation(scf::r#yield(&[value], self.location)?)?;

        let mut unselected = self.mlir_context.block::<TypeRef<'c, 't>, UnknownLocationRef<'c, 't>>(&[]);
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
                &[element_type(self.mlir_context, data_type)?],
                selected.try_into()?,
                Some(unselected.try_into()?),
                self.location,
            )?,
        )
    }

    /// Issues independent global loads for a dynamically indexed `BF16` matrix before consuming their results.
    /// Expanding only complete groups keeps the distributed loop's ownership and bounds live registers per thread.
    /// Static tiles keep the loop because unrolling every tile would increase compilation cost.
    fn read_matrix(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        reference: &Reference<'c, 't>,
        output: &Buffer<'c, 't>,
    ) -> Result<(), Error> {
        let count = output.r#type.element_count()?.unwrap();
        let threads = self.synchronization[0].participants().get() as usize;
        if !matches!(reference.buffer.storage, Storage::Global(_))
            || reference.shape.len() != 2
            || output.r#type.data_type() != DataType::BF16
            || !count.is_multiple_of(threads)
            || !(2..=8).contains(&(count / threads))
        {
            return self.read(block, reference, output, None, None);
        }

        self.record_copy_read(reference)?;
        let mut values = Vec::with_capacity(count / threads);
        for offset in (0..count).step_by(threads) {
            let offset = self.index(block, offset)?;
            let index = append(block, arith::addi(self.thread, offset, self.location)?)?;
            values.push((index, self.read_element(block, reference, index, None, None)?));
        }

        for (index, value) in values {
            self.store(block, output, index, value)?;
        }
        self.barrier(block)
    }

    /// Reads valid elements and selects explicit padding in a control-flow branch for all invalid elements.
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

    /// Publishes disjoint valid elements of a reference write and makes shared destinations visible to the CTA.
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

            let mut selected = lowering.mlir_context.block::<TypeRef<'c, 't>, UnknownLocationRef<'c, 't>>(&[]);
            let value = lowering.load(&mut selected, input, index)?;
            lowering.store(&mut selected, &reference.buffer, offset, value)?;
            selected.append_operation(scf::r#yield(&[], lowering.location)?)?;
            body.append_operation(scf::r#if(valid, &[], selected.try_into()?, None, lowering.location)?)?;
            Ok(())
        })?;
        self.barrier(block)
    }

    /// Broadcasts `update` into the valid elements of the view. Each thread owns its elements for the entire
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

            let mut selected = lowering.mlir_context.block::<TypeRef<'c, 't>, UnknownLocationRef<'c, 't>>(&[]);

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
                            reason: "a captured reference must be passed as a kernel parameter".to_owned(),
                        });
                    }
                });
            }
        }

        // Nested regions borrow the parent location for setup. Restore it before publishing their outputs.
        for (index, instruction) in region.instructions().iter().enumerate() {
            let id = InstructionId::new(region.id(), index);
            let parent = self.current_instruction.replace(id);
            let result = self.instruction(block, plan, region, index, &mut values);
            self.current_instruction = parent;
            result.map_err(|error| error.at_instruction(id, instruction.provenance()))?;
        }

        Ok(region.output_ids().iter().map(|id| values[id.index()].clone().unwrap()).collect())
    }

    /// Resolves the instruction's inputs and binds its outputs in the enclosing region.
    fn instruction<Extension: KernelExtension + Into<GpuOperation>>(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        plan: &Plan,
        region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
        instruction_index: usize,
        values: &mut [Option<Lowered<'c, 't>>],
    ) -> Result<(), Error> {
        let instruction = &region.instructions()[instruction_index];
        let mut inputs = instruction.inputs().iter().map(|id| values[id.index()].clone().unwrap()).collect::<Vec<_>>();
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

        let output_ids = instruction.outputs().iter().map(|atom| ValueId::new(region.id(), *atom)).collect::<Vec<_>>();
        let direct = |id| plan.matrix.direct.get(&id).map(|input| values[input.index()].as_ref().unwrap().reference());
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

        let results = match operation {
            KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Constant(constant)))
                if validation::index_literal(constant.value()) =>
            {
                let bits = constant.value().elements::<i64>()?[0] as u64;
                vec![view(0, ScalarView::Index(self.literal(block, DataType::I64, bits)?))]
            }
            KernelOperation::Portable(ArrayIrOperation::Array(
                operation @ (ArrayOperation::Add(_) | ArrayOperation::Mul(_)),
            )) if output_buffers[0].is_none()
                && let Some(left) = inputs[0].array().uniform_index()
                && let Some(right) = inputs[1].array().uniform_index() =>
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
                if self.instruction_scratch.contains_key(&self.current_instruction.unwrap()) {
                    let scales = if let ArrayOperation::ScaledDot(operation) = operation {
                        [
                            operation.has_lhs_scale().then(|| &arrays[2]),
                            operation.has_rhs_scale().then(|| &arrays[2 + usize::from(operation.has_lhs_scale())]),
                        ]
                    } else {
                        [None, None]
                    };
                    self.wgmma(block, &arrays[..2], output(), scales)?;
                } else {
                    self.array(block, operation, &arrays, output())?;
                    if !validation::overlaps_tensor_memory(region.instructions(), instruction_index) {
                        self.barrier(block)?;
                    }
                }
                vec![Lowered::Array(output().clone())]
            }
            KernelOperation::Portable(ArrayIrOperation::Dimension(operation)) => {
                let dimensions = inputs.iter().map(Lowered::dimension).collect::<Vec<_>>();
                vec![Lowered::Dimension(self.dimension(block, operation, &dimensions)?)]
            }
            KernelOperation::Portable(ArrayIrOperation::DimensionSize(operation)) => {
                let extent = inputs[0].array().r#type.shape().dimensions()[operation.axis()].value().unwrap();
                vec![Lowered::Dimension(self.index(block, extent)?)]
            }
            KernelOperation::Portable(ArrayIrOperation::DimensionFromScalar(operation)) => {
                vec![Lowered::Dimension(self.dimension_from_scalar(block, operation, inputs[0].array())?)]
            }
            KernelOperation::Portable(ArrayIrOperation::DimensionToScalar(_)) => {
                let integer = self.mlir_context.signless_integer_type(64);
                let value = append(block, arith::index_cast(inputs[0].dimension(), integer, self.location)?)?;
                vec![view(0, ScalarView::Index(value))]
            }
            KernelOperation::Portable(ArrayIrOperation::ReferenceRead(_) | ArrayIrOperation::ReferenceFreeze(_)) => {
                if plan.matrix.prefetches.contains(&output_ids[0]) {
                    let source = self.copy_source(block, inputs[0].reference(), &[], &[])?;
                    let destination = self.reference(block, output().clone())?;
                    self.issue_copy(block, &source, &destination, output_ids[0], Some(plan.producers))?;
                } else if instruction.inputs().len() > inputs.len() {
                    // Resolving a dynamic view consumed the trailing index bindings.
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
                self.with_participants(block, Participants::ClusterLeader, |lowering, body| {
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
            KernelOperation::Portable(ArrayIrOperation::Compare(operation)) => {
                self.compare_dimensions(
                    block,
                    inputs[0].dimension(),
                    operation.direction(),
                    inputs[1].dimension(),
                    output(),
                )?;
                vec![Lowered::Array(output().clone())]
            }
            KernelOperation::Portable(ArrayIrOperation::Condition(_)) => {
                self.condition(block, plan, region, instruction, &inputs, output_buffers)?
            }
            KernelOperation::Portable(ArrayIrOperation::While(_)) => {
                self.while_loop(block, plan, region, instruction_index, inputs, &output_buffers)?
            }
            KernelOperation::Scratch(_) => vec![Lowered::Reference(self.reference(block, output().clone())?)],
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
            KernelOperation::AsyncCopy(operation) => {
                let source =
                    self.copy_source(block, inputs[0].reference(), operation.source_transforms(), &inputs[2..])?;
                vec![Lowered::Token(self.issue_copy(block, &source, inputs[1].reference(), output_ids[0], None)?)]
            }
            KernelOperation::Wait(_) => {
                let Lowered::Token(token) = &inputs[0] else { unreachable!() };
                self.wait(block, *token)?;
                vec![]
            }
            KernelOperation::MaskedLoad(_) => {
                self.read(block, inputs[0].reference(), output(), Some(inputs[2].array()), Some(inputs[1].array()))?;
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
                                r#type: ArrayType::new_static(DataType::U8, [usize::from(rows), usize::from(blocks)]),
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
                        let Lowered::Tmem(destination) = &inputs[if scaled { 4 } else { 2 }] else { unreachable!() };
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
                        let scratch = &self.instruction_scratch[transport];
                        let scratch = [scratch[0], scratch[1]];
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
                            &scratch,
                            accumulate,
                            scales.as_ref(),
                        )?)]
                    }
                    TmemOperation::Commit => {
                        let Lowered::TmemToken(token) = &inputs[0] else { unreachable!() };
                        self.tmem_commit(block, token)?;
                        Vec::new()
                    }
                    TmemOperation::Wait => {
                        let Lowered::TmemToken(token) = &inputs[0] else { unreachable!() };
                        self.tmem_wait(block, token)?;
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
                        self.tmem_release(block, source)?;
                        Vec::new()
                    }
                },
                GpuOperation::Wgmma => {
                    let arrays = inputs.iter().map(|input| input.array().clone()).collect::<Vec<_>>();
                    self.wgmma(block, &arrays, output(), [None, None])?;
                    vec![Lowered::Array(output().clone())]
                }
                native @ (GpuOperation::Nvfp4 { tensor_scale } | GpuOperation::Nvfp4Sparse { tensor_scale }) => {
                    let arrays = inputs.iter().map(|input| input.array().clone()).collect::<Vec<_>>();
                    let metadata = matches!(native, GpuOperation::Nvfp4Sparse { .. }).then(|| &arrays[5]);
                    self.nvfp4(block, &arrays, output(), tensor_scale, metadata)?;
                    vec![Lowered::Array(output().clone())]
                }
            },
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
    }

    /// Reads a scalar in every thread before a branch, loop backedge or sequential grid step can reuse its slot.
    fn read_scalar(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        input: &Buffer<'c, 't>,
    ) -> Result<KernelValue<'c, 't>, Error> {
        if let Some(value) = input.uniform_index() {
            return Ok(value);
        }

        let zero = self.index(block, 0)?;
        let value = self.load(block, input, zero)?;
        if matches!(input.storage, Storage::Shared(_)) {
            self.barrier(block)?;
        }
        Ok(value)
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
        let predicate = self.read_scalar(block, inputs[0].array())?;

        let mut branches = Vec::new();
        for id in instruction.regions() {
            let mut branch = self.mlir_context.block::<TypeRef<'c, 't>, UnknownLocationRef<'c, 't>>(&[]);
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
            // An empty or truncated range still returns its final induction value. Every thread sees the same `I64`
            // block argument. Neither the source predicate nor the unit increment needs a CTA barrier.
            let lower = self.literal(block, DataType::I64, range.start as u64)?;
            let upper = self.literal(block, DataType::I64, range.end as u64)?;
            let step = self.literal(block, DataType::I64, 1)?;
            let mut body =
                self.mlir_context.block(&[(self.mlir_context.signless_integer_type(64).as_ref(), self.location)]);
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
            let index_type = self.mlir_context.index_type().as_ref();
            let mut condition = self.mlir_context.block(&[(index_type, self.location)]);
            let counter = condition.argument(0)?.as_ref();
            let within_bound = append(
                &mut condition,
                arith::cmpi(counter, bound, arith::IntegerComparisonPredicate::UnsignedLessThan, self.location)?,
            )?;

            // Reaching the bound skips the source condition and all its reference effects.
            let mut evaluate = self.mlir_context.block::<TypeRef<'c, 't>, UnknownLocationRef<'c, 't>>(&[]);
            let predicate = self.region(&mut evaluate, plan, region.with_id(instruction.regions()[0])?, &carries)?;
            let predicate = self.read_scalar(&mut evaluate, predicate[0].array())?;
            evaluate.append_operation(scf::r#yield(&[predicate], self.location)?)?;

            let mut finished = self.mlir_context.block::<TypeRef<'c, 't>, UnknownLocationRef<'c, 't>>(&[]);
            let boolean_type = self.mlir_context.signless_integer_type(1);
            let false_value = append(
                &mut finished,
                arith::constant(self.mlir_context.integer_attribute(boolean_type, 0), self.location)?,
            )?;
            finished.append_operation(scf::r#yield(&[false_value], self.location)?)?;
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

            let mut body = self.mlir_context.block(&[(index_type, self.location)]);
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
    fn widen_index_scalar(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        value: KernelValue<'c, 't>,
        data_type: DataType,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let wide = self.mlir_context.signless_integer_type(64);
        match data_type {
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
                        // The enclosing access publishes its result before any binding can be reused.
                        let zero = self.index(block, 0)?;
                        let value = self.load(block, input, zero)?;
                        let value = self.widen_index_scalar(block, value, input.r#type.data_type())?;
                        let extent = source.shape[*axis] as u64;
                        let nonnegative = if input.r#type.data_type().is_signed() {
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
                        append(block, arith::index_castui(clamped, self.mlir_context.index_type(), self.location)?)?
                    }
                };
                let mut starts = vec![self.index(block, 0)?; source.shape.len()];
                starts[*axis] = index;
                let mut shape = source.shape.clone();
                shape[*axis] = 1;
                let mut result = self.window(block, source, &starts, &shape)?;
                result.shape.remove(*axis);
                result.strides.remove(*axis);
                let selected_valid = result.valid_extents.remove(*axis);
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
        operation: "array",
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

/// Checks the support and access requirements of a single verified instruction.
fn validate_instruction<Extension: KernelExtension + Into<GpuOperation>>(
    kernel: &VerifiedKernel<'_, Extension>,
    target: &Target,
    options: &Options,
    instruction_id: InstructionId,
    instruction: &Instruction<KernelOperation<Extension>>,
) -> Result<(), Error> {
    let definition = kernel.definition();
    let atoms = definition.body().region(instruction_id.region())?.atoms();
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

    let unsupported = |reason: &str| Error::Unsupported { operation: operation.name(), reason: reason.to_owned() };
    match operation {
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
        KernelOperation::Portable(ArrayIrOperation::Array(_)) => {}
        KernelOperation::Portable(ArrayIrOperation::Dimension(operation)) => {
            dimensions::validate_dimension(operation)?;
        }
        KernelOperation::Portable(ArrayIrOperation::DimensionSize(operation)) => {
            // A verified input may specialize an axis that was dynamic when the operation was created.
            let input = atoms[instruction.inputs()[0].index()].r#type();
            let ArrayIrType::Array(input) = input.as_ref() else { unreachable!() };
            if input.shape().dimensions()[operation.axis()].value().is_none() {
                return Err(unsupported("dimension sizes must be specialized before GPU compilation"));
            }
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
        }
        KernelOperation::Portable(
            ArrayIrOperation::Compare(_)
            | ArrayIrOperation::DimensionToScalar(_)
            | ArrayIrOperation::ReferenceRead(_)
            | ArrayIrOperation::ReferenceFreeze(_)
            | ArrayIrOperation::ReferenceWrite(_)
            | ArrayIrOperation::ReferenceSwap(_),
        ) => {}
        KernelOperation::Portable(ArrayIrOperation::ReferenceAddUpdate(_)) => {
            // The update is added in its own element type, which must be the referent element type because
            // reference views keep that type. Its shape may broadcast to the view, and admission otherwise follows
            // the baseline addition.
            let reference = atoms[instruction.inputs()[0].index()].r#type();
            let update = atoms[instruction.inputs()[1].index()].r#type();
            let (ArrayIrType::Reference(reference), ArrayIrType::Array(update)) = (reference.as_ref(), update.as_ref())
            else {
                unreachable!()
            };
            if update.data_type() != reference.referent().data_type() {
                return Err(unsupported("updates require the element type of their reference"));
            }
            let addition = ArrayOperation::Add(AddOperation::new());
            arrays::validate(&addition, &[update.clone(), update.clone()], update).map_err(|error| match error {
                Error::Unsupported { reason, .. } => Error::Unsupported { operation: operation.name(), reason },
                error => error,
            })?;
        }
        KernelOperation::Portable(ArrayIrOperation::ReferenceAtomicAddUpdate(operation)) => {
            let entry = definition.body().entry_region_ref();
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
                return Err(unsupported("atomic addition requires a read-write parameter with only atomic accesses"));
            }

            // The dense ABI checked by `Plan::new` supplies an aligned base pointer. A whole scalar starts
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
                    "atomic addition requires an in-bounds `f32` scalar and an `f32` scalar update",
                ));
            }
        }
        KernelOperation::Portable(ArrayIrOperation::Condition(_)) => {
            if instruction
                .outputs()
                .iter()
                .any(|id| !matches!(atoms[id.index()].r#type().as_ref(), ArrayIrType::Array(_)))
            {
                return Err(unsupported("conditional branches must return only arrays"));
            }
        }
        KernelOperation::Portable(ArrayIrOperation::While(_)) => {
            let program = definition.body();
            let condition = program.region(instruction.regions()[0])?;
            let outputs = condition.output_types();
            if !matches!(outputs.as_slice(), [ArrayIrType::Array(r#type)] if r#type.rank() == 0) {
                return Err(unsupported("loop conditions must return a scalar predicate"));
            }

            // Arrays move through shared slots. Other carries keep their entering reference or index.
            let body = program.region(instruction.regions()[1])?;
            for (input, output) in body.input_ids().iter().zip(body.output_ids()) {
                if input != output && !matches!(body.atoms()[input.index()].r#type().as_ref(), ArrayIrType::Array(_)) {
                    return Err(unsupported("loop bodies must forward reference and dimension carries unchanged"));
                }
            }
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
        }
        KernelOperation::Scratch(_)
        | KernelOperation::Wait(_)
        | KernelOperation::MaskedLoad(_)
        | KernelOperation::MaskedStore(_)
        | KernelOperation::MaskedSwap(_)
        | KernelOperation::WindowMask(_)
        | KernelOperation::Extension(_) => {}
        KernelOperation::AsyncCopy(operation) => {
            return memory::validate_copy(kernel, instruction_id, operation, target, options);
        }
        _ => return Err(unsupported("operation has no baseline GPU lowering")),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;

    use indoc::indoc;
    use pretty_assertions::assert_eq;
    use ryft_core::{
        ArrayElement, AssertOperation, CastOperation, CompareOperation, ComparisonDirection, Condition,
        ConditionOperation, Context as CoreContext, Dimension, DimensionBounds, DimensionFromScalarOperation,
        DimensionSizeOperation, DimensionToScalarOperation, DimensionType, DimensionValue, DimensionVariable,
        EffectClasses, GuardOperation, MAX_DIMENSION_EXTENT, NestedTracingContext, Placeholder, ProgramBuilder,
        ProgramError, ReferenceAtomicAddUpdate, ReferenceRead, ReferenceSwap, ReferenceWrite, ReferenceWriteOperation,
        Reshape, Shape, WhileOperation, bf16, f16,
    };
    use ryft_kernels::{
        AsyncCopyOperation, BlockMappingError, Grid, GridAxis, KernelCallOperation, KernelContextExtension,
        KernelDefinition, KernelParameter, MappingExpression, MaskedLoadOperation, ParameterWindow, ScratchOperation,
        TILE_LOAD_OPERATION_NAME, TILE_STORE_OPERATION_NAME, TileLoadOperation, TileStoreOperation, WaitOperation,
    };
    use ryft_macros::kernel;
    use ryft_mlir::dialects::arith::IntegerComparisonPredicate;
    use ryft_mlir::dialects::mosaic::gpu::{mosaic_gpu_serde_pass_manager, mosaic_gpu_serde_version};
    use ryft_mlir::dialects::nvgpu;
    use ryft_mlir::{
        Attribute, BlockArgumentRef, DialectHandle, OperationRef, OperationResultRef, Region, WalkOrder, WalkResult,
    };
    use ryft_xla_sys::mlir::dialects::mosaic::gpu::MOSAIC_GPU_SERDE_VERSION;

    use super::*;

    /// Rejection for an in-bounds tile load whose window cannot be proven valid.
    const IN_BOUNDS_REASON: &str =
        "in-bounds tile loads require start bounds that prove the window lies inside the source view";

    /// Sums the tiles of a pipelined copy, including those in the final drain.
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

    /// Creates a lowering with one block for isolated operation tests without native transport.
    pub(super) fn lowering<'c, 't>(
        mlir_context: &'c Context<'t>,
        thread: KernelValue<'c, 't>,
        threads: KernelValue<'c, 't>,
    ) -> Lowering<'c, 't> {
        Lowering {
            mlir_context,
            location: mlir_context.unknown_location(),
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
            synchronization: vec![CtaSynchronization::new(NonZeroU32::new(32).unwrap(), HashMap::new()).unwrap()],
            current_instruction: Some(InstructionId::new(RegionId::new(0), 0)),
            next_barrier: 0,
        }
    }

    /// Returns the operation that produced the given SSA result.
    pub(super) fn producer<'o, 'c, 't>(value: ValueRef<'o, 'c, 't>) -> OperationRef<'o, 'c, 't> {
        value.cast::<OperationResultRef>().unwrap().operation().unwrap()
    }

    /// Returns the operations in preorder so callers can inspect attributes outside the walk's context borrow.
    pub(super) fn operations<'o, 'c, 't>(module: &'o Module<'c, 't>) -> Vec<OperationRef<'o, 'c, 't>> {
        let mut operations = Vec::new();
        module.as_operation().unwrap().walk(WalkOrder::PreOrder, |operation| {
            operations.push(operation);
            WalkResult::Advance
        });
        operations
    }

    /// Returns the expected number of operations called `name` in program order.
    pub(super) fn named_operations<'o, 'c, 't, const N: usize>(
        module: &'o Module<'c, 't>,
        name: &str,
    ) -> [OperationRef<'o, 'c, 't>; N] {
        operations(module)
            .into_iter()
            .filter(|operation| operation.name().as_str() == Ok(name))
            .collect::<Vec<_>>()
            .try_into()
            .unwrap()
    }

    /// Returns the value of an integer or index constant used as an operand.
    pub(super) fn integer_constant(value: ValueRef<'_, '_, '_>) -> i64 {
        producer(value).integer_attribute("value").unwrap().signless_value()
    }

    /// Checks that the block rank comparison guards the access and returns the other condition.
    fn assert_cluster_leader<'o, 'c, 't>(predicate: OperationRef<'o, 'c, 't>) -> OperationRef<'o, 'c, 't> {
        assert_eq!(predicate.name().as_str(), Ok("arith.andi"));
        let leader = producer(predicate.operand_value(1).unwrap());
        assert_eq!(leader.name().as_str(), Ok("arith.cmpi"));
        assert_eq!(
            leader.integer_attribute("predicate").unwrap().signless_value(),
            IntegerComparisonPredicate::Equal as i64,
        );
        let rank = producer(leader.operand_value(0).unwrap());
        assert_eq!(rank.name().as_str(), Ok("arith.remui"));
        assert_eq!(rank.operand_value(0).unwrap().cast::<BlockArgumentRef>().unwrap().argument_index(), 0);
        assert_eq!(integer_constant(rank.operand_value(1).unwrap()), 2);
        assert_eq!(integer_constant(leader.operand_value(1).unwrap()), 0);
        producer(predicate.operand_value(0).unwrap())
    }

    /// Returns the global loads and stores in the order emitted, ignoring copies between shared buffers.
    fn global_accesses(module: &Module<'_, '_>) -> Vec<&'static str> {
        let mut accesses = Vec::new();
        for operation in operations(module) {
            match operation.name().as_str().unwrap() {
                "memref.load" if !operation.operand_value(0).unwrap().is::<BlockArgumentRef>() => accesses.push("load"),
                "memref.store" if !operation.operand_value(1).unwrap().is::<BlockArgumentRef>() => {
                    accesses.push("store")
                }
                _ => {}
            }
        }
        accesses
    }

    /// Extracts a small structural snapshot of native control flow, independent of SSA printer numbering.
    fn control_snapshot(module: &Module<'_, '_>) -> Vec<String> {
        let mut names = Vec::new();
        module.as_operation().unwrap().walk(WalkOrder::PreOrder, |operation| {
            let name = operation.name().as_str().unwrap().to_owned();
            if matches!(
                name.as_str(),
                "gpu.launch" | "gpu.barrier" | "gpu.terminator" | "scf.for" | "scf.while" | "scf.if",
            ) {
                names.push(name);
            }
            WalkResult::Advance
        });
        names
    }

    /// Renders the launch body without the host buffer loads or block argument list.
    fn launch_body(module: &Module<'_, '_>) -> String {
        let launch = operations(module)
            .into_iter()
            .find(|operation| operation.name().as_str() == Ok("gpu.launch"))
            .unwrap();
        let block = launch.region(0).unwrap().blocks().unwrap().next().unwrap().unwrap();
        block
            .to_string()
            .lines()
            .skip(1)
            .map(|line| line.strip_prefix("  ").unwrap())
            .collect::<Vec<_>>()
            .join("\n")
            + "\n"
    }

    /// Restores a serialized module in the supplied fresh context and verifies the restored operations.
    pub(super) fn deserialize<'c, 't>(restored_context: &'c Context<'t>, bytes: &[u8]) -> Module<'c, 't> {
        restored_context.allow_unregistered_dialects();
        for dialect in [
            DialectHandle::arith().unwrap(),
            DialectHandle::cf().unwrap(),
            DialectHandle::math().unwrap(),
            DialectHandle::scf().unwrap(),
            DialectHandle::vector().unwrap(),
            DialectHandle::mosaic_gpu().unwrap(),
            DialectHandle::func().unwrap(),
            DialectHandle::gpu().unwrap(),
            DialectHandle::llvm().unwrap(),
            DialectHandle::memref().unwrap(),
        ] {
            restored_context.load_dialect(dialect).unwrap();
        }

        let restored = restored_context.parse_module_from_bytes(bytes).unwrap();
        assert_eq!(mosaic_gpu_serde_version(&restored), Ok(Some(i64::from(MOSAIC_GPU_SERDE_VERSION))));
        restored_context.load_dialect(DialectHandle::nvgpu().unwrap()).unwrap();
        restored_context.load_dialect(DialectHandle::nvvm().unwrap()).unwrap();

        let manager = mosaic_gpu_serde_pass_manager(restored_context, false, None).unwrap();
        assert!(manager.run(&restored.as_operation().unwrap()).is_success());
        assert!(restored.verify().unwrap());
        restored
    }

    /// Serializes the source in place and verifies it in a fresh context with the runtime's dialect loading order.
    pub(super) fn assert_serializes(module: &Module<'_, '_>) {
        deserialize(&Context::new(), &serialize(module).unwrap());
    }

    /// Verifies and lowers a definition for the default test target before serialization.
    pub(super) fn lower_module<'c, 't>(mlir_context: &'c Context<'t>, definition: &KernelDefinition) -> Module<'c, 't> {
        let verified = definition.verify().unwrap();
        module(mlir_context, &verified, &Target::new(9, 0).unwrap(), &Options::default(), &KernelSchedule::default())
            .unwrap()
            .0
    }

    /// Verifies serialization and returns the original lowering before serialization rewrites it in place.
    pub(super) fn render_module(definition: &KernelDefinition) -> String {
        let mlir_context = Context::new();
        let module = lower_module(&mlir_context, definition);
        let rendering = module.to_string();
        assert_serializes(&module);
        rendering
    }

    /// Returns the failing operation and the reason for rejection.
    pub(super) fn rejection(definition: &KernelDefinition) -> (&'static str, String) {
        let verified = definition.verify().unwrap();
        let result = validate(&verified, &Target::new(9, 0).unwrap(), &Options::default(), &KernelSchedule::default());
        match result.map_err(Error::into_cause) {
            Err(Error::Unsupported { operation, reason }) => (operation, reason),
            Err(error) => panic!("expected an admission failure, got {error:?}"),
            Ok(_) => panic!("expected an admission failure"),
        }
    }

    /// Copies a complete parameter into separate scratch allocations to isolate descriptor limits.
    pub(super) fn tma_definition(copies: usize) -> KernelDefinition {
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

    /// Applies a cast or guard to two copies of one input.
    fn type_check_definition(operation: ArrayIrOperation<Array>) -> KernelDefinition {
        let parameter =
            KernelParameter::whole_array(ArrayType::scalar(DataType::F32), KernelParameterAccess::ReadWrite).unwrap();
        let call = KernelCallOperation::new(Grid::empty(), vec![parameter]).unwrap();
        KernelDefinition::trace(call, |(references, _)| {
            let value = references[0].read()?;
            let outputs = references[0].context().bind(operation, vec![], &[value.clone(), value])?;
            references[0].write(&outputs[0])
        })
        .unwrap()
    }

    /// Keeps the loop live by comparing its output coordinate with zero.
    fn dimension_loop(replace_coordinate: bool) -> KernelDefinition {
        let grid = Grid::new(vec![GridAxis::parallel(2)]).unwrap();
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
        KernelDefinition::trace(operation, |(references, coordinates)| {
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
        .unwrap()
    }

    /// Checks a byte against the requested dimension bounds.
    pub(super) fn scalar_extent_definition(bounds: DimensionBounds) -> KernelDefinition {
        let call = KernelCallOperation::new(Grid::empty(), vec![]).unwrap();
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let input = builder.add_constant(ArrayIrValue::Array(Array::scalar(3u8).unwrap()));
        let operation = DimensionFromScalarOperation::new(DimensionType::new("extent", bounds));
        builder.add_instruction(operation, vec![], vec![input], None).unwrap();
        KernelDefinition::new(call, builder.build(vec![], vec![], vec![]).unwrap()).unwrap()
    }

    /// Builds an atomic update with optional read access to its destination.
    fn atomic_definition(update: Array, mixed: bool) -> KernelDefinition {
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
    }

    /// Loads two elements at `start` in the selected view of a four-element input, padding with −1.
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
    fn unreachable_tile_load_definitions() -> [KernelDefinition; 2] {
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
        [empty_grid, untaken_branch]
    }

    #[test]
    fn test_validate_rejects_mapping_dimension_assertions() {
        // Bounds alone cannot prove that `i - i` never underflows. Its runtime assertion prevents admission.
        let coordinate = Box::new(MappingExpression::GridCoordinate(0));
        let operation = KernelCallOperation::from_windows(
            Grid::new(vec![GridAxis::parallel(2)]).unwrap(),
            vec![(
                ArrayType::new_static(DataType::F32, [2]),
                KernelParameterAccess::ReadOnly,
                ParameterWindow::BlockIndices {
                    block_shape: vec![1],
                    boundary: BoundaryPolicy::InBounds,
                    indices: vec![MappingExpression::Sub(coordinate.clone(), coordinate)],
                },
            )],
            vec![],
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(operation, |_| Ok(())).unwrap();
        assert_eq!(
            rejection(&definition),
            ("dimension_sub", "checked dimension arithmetic requires ordered failure handling".to_owned()),
        );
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
            assert_eq!(definition.body().effects().classes().contains(EffectClass::OrderedAssertion), body_assertion);
            assert!(matches!(
                validate(&verified, &Target::new(9, 0).unwrap(), &Options::default(), &KernelSchedule::default()),
                Err(Error::Unsupported { operation: "kernel_call", reason })
                    if reason == "runtime checks in grid or block mappings require native failure propagation",
            ));
        }
    }

    #[test]
    fn test_validate_rejects_dynamic_index_on_empty_axis() {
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
    fn test_validate_rejects_guards() {
        let r#type = ArrayType::scalar(DataType::F32);
        let array = ArrayIrType::Array(r#type.clone());
        for guard in [
            ArrayIrOperation::Guard(GuardOperation::new("kernel", vec![array; 2])),
            ArrayIrOperation::Array(ArrayOperation::Guard(GuardOperation::new("kernel", vec![r#type; 2]))),
        ] {
            let definition = type_check_definition(guard);
            assert_eq!(
                rejection(&definition),
                ("guard", "runtime type checks require native failure propagation".to_owned()),
            );
        }
    }

    #[test]
    fn test_validate_rejects_casts() {
        let r#type = ArrayType::scalar(DataType::F32);
        let array = ArrayIrType::Array(r#type.clone());
        for cast in [
            ArrayIrOperation::Cast(CastOperation::checked(array.clone(), vec![array; 2]).unwrap()),
            ArrayIrOperation::Array(ArrayOperation::Cast(
                CastOperation::unchecked(r#type.clone(), vec![r#type; 2]).unwrap(),
            )),
        ] {
            let definition = type_check_definition(cast);
            assert_eq!(
                rejection(&definition),
                ("cast", "casts are not supported by the baseline scalar lowering".to_owned()),
            );
        }
    }

    #[test]
    fn test_validate_rejects_assertions() {
        for assertion in [
            ArrayIrOperation::Assert(AssertOperation::new("check")),
            ArrayIrOperation::Array(ArrayOperation::Assert(AssertOperation::new("check"))),
        ] {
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
                predicate.context().bind(assertion, vec![], std::slice::from_ref(&predicate))?;
                Ok(())
            })
            .unwrap();
            assert_eq!(
                rejection(&definition),
                ("assert", "runtime assertions require native failure propagation".to_owned()),
            );
        }
    }

    #[test]
    fn test_validate_rejects_reference_add_update_types() {
        // Implicit promotion cannot change the reference element type. A matching type must still support addition.
        for (data_type, reason) in [
            (DataType::F32, "updates require the element type of their reference"),
            (DataType::U8, "packed data and scales support only bit-preserving array operations"),
        ] {
            let parameter =
                KernelParameter::whole_array(ArrayType::new_static(data_type, [2]), KernelParameterAccess::ReadWrite)
                    .unwrap();
            let operation = KernelCallOperation::new(Grid::empty(), vec![parameter]).unwrap();
            let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _)| {
                let context = references[0].context();
                let update = context.lift(ArrayIrValue::Array(Array::vector(vec![1u8, 2])?))?;
                context.accumulate(&references[0], &update, BoundaryPolicy::InBounds)
            })
            .unwrap();
            assert_eq!(rejection(&definition), ("reference_add_update", reason.to_owned()));
        }
    }

    #[test]
    fn test_validate_reference_atomic_add_update() {
        for update in [Array::scalar(1f64).unwrap(), Array::scalar(1i32).unwrap(), Array::vector(vec![1f32]).unwrap()] {
            assert_eq!(
                rejection(&atomic_definition(update, false)),
                (
                    "reference_atomic_add_update",
                    "atomic addition requires an in-bounds `f32` scalar and an `f32` scalar update".to_owned(),
                ),
            );
        }
    }

    #[test]
    fn test_validate_reference_atomic_add_update_rejects_masked_boundary() {
        let call = KernelCallOperation::from_windows(
            Grid::empty(),
            vec![(
                ArrayType::scalar(DataType::F32),
                KernelParameterAccess::ReadWrite,
                ParameterWindow::BlockIndices {
                    block_shape: vec![],
                    boundary: BoundaryPolicy::Masked,
                    indices: vec![],
                },
            )],
            vec![],
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
            let update = references[0].context().lift(ArrayIrValue::Array(Array::scalar(1f32)?))?;
            references[0].atomic_add_update(&update)
        })
        .unwrap();
        assert_eq!(
            rejection(&definition),
            (
                "reference_atomic_add_update",
                "atomic addition requires an in-bounds `f32` scalar and an `f32` scalar update".to_owned(),
            ),
        );
    }

    #[test]
    fn test_validate_reference_atomic_add_update_rejects_mixed_accesses() {
        // One grid point makes the mixed accesses legal to the verifier. The compiler still rejects them.
        assert_eq!(
            rejection(&atomic_definition(Array::scalar(1f32).unwrap(), true)),
            (
                "reference_atomic_add_update",
                "atomic addition requires a read-write parameter with only atomic accesses".to_owned(),
            ),
        );
    }

    #[test]
    fn test_validate_reference_atomic_add_update_rejects_transformed_destinations() {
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
            invalid_destination,
        );
        let definition =
            nested::definition(&ArrayType::scalar(DataType::Boolean), &ArrayType::scalar(DataType::F32)).unwrap();

        // Report the atomic update in the true branch, including its nested region.
        let verified = definition.verify().unwrap();
        let entry = definition.body().entry_region_ref();
        let (id, _) = entry
            .instructions_in_closure()
            .find(|(_, instruction)| {
                matches!(
                    instruction.operation(),
                    KernelOperation::Portable(ArrayIrOperation::ReferenceAtomicAddUpdate(_)),
                )
            })
            .unwrap();
        assert_ne!(id.region(), entry.id());
        let result = validate(&verified, &Target::new(9, 0).unwrap(), &Options::default(), &KernelSchedule::default());
        let Err(Error::Instruction { location, source }) = result else { panic!("expected a located error") };
        assert_eq!(location.instruction(), id);
        let Error::Unsupported { operation, reason } = *source else { panic!("expected unsupported atomic update") };
        assert_eq!((operation, reason), invalid_destination);
    }

    #[test]
    fn test_validate_reference_atomic_add_update_rejects_scratch_destinations() {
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
    }

    #[test]
    fn test_validate_rejects_infeasible_dimension_from_scalar() {
        let impossible = scalar_extent_definition(DimensionBounds::new(256, Some(300)).unwrap());
        assert_eq!(
            rejection(&impossible),
            ("dimension_from_scalar", "no input scalar satisfies the declared dimension bounds".to_owned()),
        );
    }

    #[test]
    fn test_validate_rejects_dimension_condition_output() {
        let grid = Grid::new(vec![GridAxis::parallel(2)]).unwrap();
        let call = KernelCallOperation::new(grid, vec![]).unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(call, |(_, coordinates)| {
            let context = coordinates[0].context();
            let predicate = context.compare_dimension(&coordinates[0], ComparisonDirection::Equal, 0)?;

            // Bind the operation directly because the authoring helper removes forwarded branch results.
            let (_, branch) = NestedTracingContext::trace(
                context.clone(),
                Ok::<Vec<_>, ProgramError>,
                vec![coordinates[0].r#type().into_owned()],
            )?;
            let step = context.bind(
                ArrayIrOperation::Condition(ConditionOperation::new()),
                vec![branch.clone(), branch],
                &[predicate, coordinates[0].clone()],
            )?;
            let scalar =
                context.bind(ArrayIrOperation::DimensionToScalar(DimensionToScalarOperation), vec![], &step)?;
            context.bind(
                ArrayIrOperation::DimensionFromScalar(DimensionFromScalarOperation::new(DimensionType::new(
                    "extent",
                    DimensionBounds::new(0, Some(2)).unwrap(),
                ))),
                vec![],
                &scalar,
            )?;
            Ok(())
        })
        .unwrap();
        assert_eq!(rejection(&definition), ("condition", "conditional branches must return only arrays".to_owned()));
    }

    #[test]
    fn test_validate_rejects_replaced_while_dimension_carries() {
        let definition = dimension_loop(true);
        assert_eq!(
            rejection(&definition),
            ("while", "loop bodies must forward reference and dimension carries unchanged".to_owned()),
        );
    }

    #[test]
    fn test_validate_tile_load() {
        let source = Array::vector(vec![3f32, 5.0, 7.0, 9.0]).unwrap();

        // Admission rejects a window that could require reporting an out-of-bounds load at run time.
        let definition = tile_load_definition(BoundaryPolicy::InBounds, 3, vec![]);
        assert_eq!(
            definition.interpret(vec![source], 1),
            Err(ProgramError::custom(BlockMappingError::OutOfBounds { axis: 0, start: 3, limit: 5, extent: 4 })),
        );
        assert_eq!(rejection(&definition), (TILE_LOAD_OPERATION_NAME, IN_BOUNDS_REASON.to_owned()));
    }

    #[test]
    fn test_validate_tile_load_view_bounds() {
        let source = Array::vector(vec![3f32, 5.0, 7.0, 9.0]).unwrap();

        // An in-bounds load whose start bounds prove a wholly valid window lowers like the masked load of that window.
        let definition = tile_load_definition(BoundaryPolicy::InBounds, 2, vec![]);
        assert_eq!(definition.interpret(vec![source.clone()], 1), Ok(vec![Array::vector(vec![7f32, 9.0]).unwrap()]));
        assert_eq!(render_module(&definition), render_module(&tile_load_definition(BoundaryPolicy::Masked, 2, vec![])));

        // The window at element 2 extends beyond the selected view `[5, 7, 9]` even though it lies inside the source.
        let slice = vec![ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(1, 3, 1)] }];
        let definition = tile_load_definition(BoundaryPolicy::InBounds, 1, slice.clone());
        assert_eq!(definition.interpret(vec![source.clone()], 1), Ok(vec![Array::vector(vec![7f32, 9.0]).unwrap()]));
        assert_eq!(
            render_module(&definition),
            render_module(&tile_load_definition(BoundaryPolicy::Masked, 1, slice.clone())),
        );
        let definition = tile_load_definition(BoundaryPolicy::InBounds, 2, slice);
        assert_eq!(
            definition.interpret(vec![source], 1),
            Err(ProgramError::custom(BlockMappingError::OutOfBounds { axis: 0, start: 2, limit: 4, extent: 3 })),
        );
        assert_eq!(rejection(&definition), (TILE_LOAD_OPERATION_NAME, IN_BOUNDS_REASON.to_owned()));
    }

    #[test]
    fn test_validate_tile_load_window_limit_overflow() {
        let source = Array::vector(vec![3f32, 5.0, 7.0, 9.0]).unwrap();

        // Both boundary policies reject a window limit beyond the canonical dimension width. Clipping the window to
        // an empty range would incorrectly suppress the error.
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
    fn test_validate_tile_load_unreachable() {
        // Admission cannot tell whether an in-bounds load runs, so it rejects the load even where the host never
        // executes it.
        let source = Array::vector(vec![3f32, 5.0, 7.0, 9.0]).unwrap();
        let [empty_grid, untaken_branch] = unreachable_tile_load_definitions();
        let output = Array::vector(vec![1f32, 2.0]).unwrap();
        assert_eq!(empty_grid.interpret(vec![source.clone(), output.clone()], 1), Ok(vec![output]));
        assert_eq!(rejection(&empty_grid), (TILE_LOAD_OPERATION_NAME, IN_BOUNDS_REASON.to_owned()));
        assert_eq!(untaken_branch.interpret(vec![source], 1), Ok(vec![Array::vector(vec![-1f32, -1.0]).unwrap()]));
        assert_eq!(rejection(&untaken_branch), (TILE_LOAD_OPERATION_NAME, IN_BOUNDS_REASON.to_owned()));
    }

    #[test]
    fn test_validate_tile_store_unproven() {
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
    fn test_validate_rejects_masked_atomic_add_update() {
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
    fn test_module() {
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
        let mlir_context = Context::new();
        let (module, buffer_types, slots, shared) = module(
            &mlir_context,
            &verified,
            &Target::new(9, 0).unwrap(),
            &Options::default(),
            &KernelSchedule::default(),
        )
        .unwrap();
        assert_eq!(buffer_types, vec![ArrayType::scalar(DataType::I32), ArrayType::scalar(DataType::I32)]);
        assert_eq!(slots, vec![1]);
        assert_eq!(shared, 16);
        assert_eq!(
            launch_body(&module),
            indoc! {"
                %c0 = arith.constant 0 : index
                %c0_4 = arith.constant 0 : index
                %c1_5 = arith.constant 1 : index
                scf.for %arg15 = %arg5 to %c1_5 step %arg11 {
                  %true = arith.constant true
                  %26 = scf.if %true -> (i32) {
                    %27 = memref.load %24[%c0_4] : memref<1xi32>
                    scf.yield %27 : i32
                  } else {
                    %c0_i32_7 = arith.constant 0 : i32
                    scf.yield %c0_i32_7 : i32
                  }
                  memref.store %26, %arg14[%arg15] : memref<1xi32, 3>
                }
                gpu.barrier
                %c1_6 = arith.constant 1 : index
                scf.for %arg15 = %arg5 to %c1_6 step %arg11 {
                  %true = arith.constant true
                  scf.if %true {
                    %26 = memref.load %arg14[%arg15] : memref<1xi32, 3>
                    memref.store %26, %24[%c0_4] : memref<1xi32>
                  }
                }
                gpu.barrier
                gpu.terminator
            "},
        );
        assert_serializes(&module);
    }

    #[test]
    fn test_module_empty_and_sequential_grids() {
        for (extent, expected) in
            [(0, vec!["gpu.launch", "gpu.terminator"]), (2, vec!["gpu.launch", "scf.for", "gpu.terminator"])]
        {
            let grid = Grid::new(vec![GridAxis::sequential(extent)]).unwrap();
            let definition: KernelDefinition =
                KernelDefinition::trace(KernelCallOperation::new(grid, vec![]).unwrap(), |_| Ok(())).unwrap();
            let verified = definition.verify().unwrap();
            let mlir_context = Context::new();
            let (module, buffer_types, slots, shared) = module(
                &mlir_context,
                &verified,
                &Target::new(9, 0).unwrap(),
                &Options::default(),
                &KernelSchedule::default(),
            )
            .unwrap();
            assert_eq!(buffer_types, Vec::<ArrayType>::new());
            assert_eq!(slots, Vec::<usize>::new());
            assert_eq!(shared, 0);
            assert_eq!(control_snapshot(&module), expected);
            assert_serializes(&module);
        }
    }

    #[test]
    fn test_module_mixed_grid_coordinates() {
        let grid = Grid::new(vec![GridAxis::parallel(2), GridAxis::sequential(3), GridAxis::parallel(4)]).unwrap();
        let call = KernelCallOperation::from_windows(
            grid,
            vec![(
                ArrayType::new_static(DataType::I32, [2, 3, 4]),
                KernelParameterAccess::ReadWrite,
                ParameterWindow::BlockIndices {
                    block_shape: vec![1, 1, 1],
                    boundary: BoundaryPolicy::InBounds,
                    indices: (0..3).map(MappingExpression::GridCoordinate).collect(),
                },
            )],
            vec![],
        )
        .unwrap();
        let definition: KernelDefinition =
            KernelDefinition::trace(call, |(references, _)| references[0].write(&references[0].read()?)).unwrap();
        let mlir_context = Context::new();
        let module = lower_module(&mlir_context, &definition);

        // The last parallel axis varies fastest. The middle coordinate comes from a loop inside each block.
        let operations = operations(&module);
        let coordinates = operations
            .iter()
            .filter(|operation| operation.name().as_str() == Ok("arith.remui"))
            .take(2)
            .collect::<Vec<_>>();
        let [column, row] = coordinates[..] else { panic!("expected two parallel axes") };
        let block = column.operand_value(0).unwrap();
        assert_eq!(block.cast::<BlockArgumentRef>().unwrap().argument_index(), 0);
        assert_eq!(integer_constant(column.operand_value(1).unwrap()), 4);
        let quotient = producer(row.operand_value(0).unwrap());
        assert_eq!(quotient.name().as_str(), Ok("arith.divui"));
        assert_eq!(quotient.operand_value(0).unwrap(), block);
        assert_eq!(integer_constant(quotient.operand_value(1).unwrap()), 4);
        assert_eq!(integer_constant(row.operand_value(1).unwrap()), 2);

        let sequence = operations.iter().find(|operation| operation.name().as_str() == Ok("scf.for")).unwrap();
        assert_eq!([0, 1, 2].map(|index| integer_constant(sequence.operand_value(index).unwrap())), [0, 3, 1]);
        let step = sequence.region(0).unwrap().blocks().unwrap().next().unwrap().unwrap().argument(0).unwrap();
        let starts = operations
            .iter()
            .filter(|operation| operation.name().as_str() == Ok("arith.minui"))
            .step_by(2)
            .take(3)
            .map(|operation| {
                let start = producer(operation.operand_value(0).unwrap());
                assert_eq!(start.name().as_str(), Ok("arith.muli"));
                assert_eq!(integer_constant(start.operand_value(1).unwrap()), 1);
                start.operand_value(0).unwrap()
            })
            .collect::<Vec<_>>();
        assert_eq!(starts, [row.result(0).unwrap().as_ref(), step.as_ref(), column.result(0).unwrap().as_ref()]);
        assert_serializes(&module);
    }

    #[test]
    fn test_module_cluster_grid_coordinates() {
        let grid = Grid::new(vec![GridAxis::parallel(4)]).unwrap();
        let definition: KernelDefinition =
            KernelDefinition::trace(KernelCallOperation::new(grid, vec![]).unwrap(), |_| Ok(())).unwrap();
        let verified = definition.verify().unwrap();
        let mlir_context = Context::new();
        let (module, ..) = module(
            &mlir_context,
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
                let denominator = integer_constant(operation.operand_value(1).unwrap());
                divisions.push((numerator, denominator));
            }
            WalkResult::Advance
        });
        assert_eq!(divisions, [(0, 2), (12, 4)]);
        assert_serializes(&module);
    }

    #[test]
    fn test_module_async_copy_pipeline() {
        let mlir_context = Context::new();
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
                    let (module, ..) = module(&mlir_context, &kernel, &target, &options, &schedule).unwrap();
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
                    let expected = (0..tiles).map(|tile| i64::from(depth == 2 && tile + 1 < tiles)).collect::<Vec<_>>();
                    assert_eq!(waits, expected);
                    assert_serializes(&module);
                }
            }
        }
    }

    #[test]
    fn test_module_async_copy_bf16_tail() {
        // A single row has a naturally aligned origin. Its final element belongs to thread zero alone.
        let mlir_context = Context::new();
        for width in [1, 3, 127] {
            let definition = tile_sum::definition::<bf16>(&ArrayType::new_static(DataType::BF16, [1, width])).unwrap();
            let verified = definition.verify().unwrap();
            let (module, ..) = module(
                &mlir_context,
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
    }

    #[test]
    fn test_module_async_copy_masked_prefix() {
        /// The first six elements are guaranteed to exist. Only the ordinary load may touch the masked tail.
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

        let definition = copy_prefix::definition(&ArrayType::new_static(DataType::BF16, [7])).unwrap();
        let mlir_context = Context::new();
        let module = lower_module(&mlir_context, &definition);

        let mut copies = Vec::new();
        let mut reads = Vec::new();
        for operation in operations(&module) {
            match operation.name().as_str().unwrap() {
                "nvgpu.device_async_copy" => {
                    let pairs = operation.parent_operation().unwrap().unwrap();
                    assert_eq!(pairs.name().as_str(), Ok("scf.for"));
                    let width = operation.integer_attribute(nvgpu::DST_ELEMENTS_ATTRIBUTE).unwrap().signless_value();
                    copies.push((integer_constant(pairs.operand_value(1).unwrap()), width));
                }
                "memref.load" if !operation.operand_value(0).unwrap().is::<BlockArgumentRef>() => {
                    let guard = operation.parent_operation().unwrap().unwrap();
                    assert_eq!(guard.name().as_str(), Ok("scf.if"));
                    let mask = producer(guard.operand_value(0).unwrap());
                    assert_eq!(mask.name().as_str(), Ok("arith.andi"));
                    let address = producer(operation.operand_value(1).unwrap());
                    let base = producer(address.operand_value(0).unwrap());
                    let offset = producer(base.operand_value(1).unwrap());
                    reads.push(integer_constant(offset.operand_value(0).unwrap()));
                }
                _ => {}
            }
        }
        assert_eq!(copies, [(3, 2)]);
        assert_eq!(reads, [6]);
        assert_serializes(&module);
    }

    #[test]
    fn test_module_async_copy_batched() {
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

        let definition = async_copy::definition(&ArrayType::new_static(DataType::F32, [67])).unwrap();
        let batched = definition.batched(2, &[Some(0), Some(0)], 10).unwrap();
        let singleton = definition.batched(1, &[Some(0), Some(0)], 10).unwrap();
        let interleaved = definition.batched(2, &[Some(1), Some(0)], 10).unwrap();
        let nested = batched.batched(3, &[Some(1), Some(0)], 10).unwrap();
        let shared = definition.batched(2, &[None, Some(0)], 10).unwrap();

        // The two input columns are interleaved in global memory but each copy passes through flat scratch.
        let columns = (0..67).flat_map(|row| [row as f32, (row + 67) as f32]).collect();
        let input = Array::matrix(67, 2, columns).unwrap();
        let expected = Array::matrix(2, 67, (0..134).map(|index| index as f32).collect()).unwrap();
        assert_eq!(interleaved.interpret(vec![input], 2), Ok(vec![expected]));

        let mlir_context = Context::new();
        let target = Target::new(12, 1).unwrap();
        let options = Options::default();
        let schedule = KernelSchedule::default();
        for (definition, source_stride) in
            [(&singleton, 67), (&batched, 67), (&interleaved, 2), (&nested, 3 * 67), (&shared, 1)]
        {
            let kernel = definition.verify().unwrap();
            let (module, _, _, bytes) = module(&mlir_context, &kernel, &target, &options, &schedule).unwrap();

            // Scratch and its loaded value each need 272 bytes for 67 `F32` elements after alignment.
            assert_eq!(bytes, 544);
            let mut groups = Vec::new();
            module.as_operation().unwrap().walk(WalkOrder::PreOrder, |operation| {
                let name = operation.name().as_str().unwrap().to_owned();
                if name == "nvgpu.device_async_copy" {
                    // The outermost source axis retains its physical stride after projection. Every program's
                    // scratch buffer is flat, even when the global source is interleaved across programs.
                    for (operand, stride) in [(1, 1), (3, source_stride)] {
                        let offset = producer(operation.operand_value(operand).unwrap());
                        let contribution = producer(offset.operand_value(1).unwrap());
                        assert_eq!(integer_constant(contribution.operand_value(1).unwrap()), stride);
                    }
                }
                if name.starts_with("nvgpu.") {
                    groups.push(name);
                }
                WalkResult::Advance
            });
            assert_eq!(
                groups,
                ["nvgpu.device_async_copy", "nvgpu.device_async_create_group", "nvgpu.device_async_wait"],
            );
            assert_serializes(&module);
        }

        let empty = definition.batched(0, &[Some(0), Some(0)], 10).unwrap();
        let kernel = empty.verify().unwrap();
        let (module, ..) = module(&mlir_context, &kernel, &target, &options, &schedule).unwrap();
        assert_eq!(control_snapshot(&module), ["gpu.launch", "gpu.terminator"]);
        assert_serializes(&module);
    }

    #[test]
    fn test_module_loop_async_copies() {
        /// Each iteration uses two body-local scratch allocations, consuming both before the next iteration.
        #[kernel(crate = "ryft_kernels", grid(batch = input.shape()[0]))]
        fn loop_copies<T: ArrayElement>(
            #[input(data_type = T, rank = 4, block = [1, input.shape()[1], 2, 4], index = [batch, 0, 0, 0])]
            input: &Array,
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

        let mlir_context = Context::new();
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
                let (module, _, _, shared) = module(&mlir_context, &kernel, &target, &options, &schedule).unwrap();
                storage.push(shared);
                let mut loops = 0;
                let mut copies = Vec::new();
                let mut waits = Vec::new();
                module.as_operation().unwrap().walk(WalkOrder::PreOrder, |operation| {
                    match operation.name().as_str().unwrap() {
                        "scf.while" => panic!("expected a counted tile loop"),
                        "scf.for"
                            if operation.operand_value(0).unwrap().r#type().unwrap()
                                == mlir_context.signless_integer_type(64).as_ref() =>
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
            }
            assert_eq!(storage[0], storage[1]);
        }
    }

    #[test]
    fn test_lowering_barrier_without_communication() {
        // Arithmetic still needs hardware barriers. The simulator can skip them when no new communication occurred.
        let array = ArrayType::new_static(DataType::F32, [4]);
        let operation = KernelCallOperation::new(
            Grid::empty(),
            vec![
                KernelParameter::whole_array(array.clone(), KernelParameterAccess::ReadOnly).unwrap(),
                KernelParameter::whole_array(array.clone(), KernelParameterAccess::WriteOnly).unwrap(),
            ],
        )
        .unwrap();
        let scratch = ScratchOperation::new(array, 16).unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _)| {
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
        let mlir_context = Context::new();
        let target = Target::new(9, 0).unwrap().with_threads_per_block(1024).unwrap();
        let (module, ..) =
            module(&mlir_context, &verified, &target, &Options::default(), &KernelSchedule::default()).unwrap();
        assert_eq!(control_snapshot(&module).iter().filter(|name| *name == "gpu.barrier").count(), 68);
    }

    #[test]
    fn test_lowering_barrier_drains_async_copy() {
        let call = KernelCallOperation::new(
            Grid::empty(),
            vec![
                KernelParameter::whole_array(ArrayType::scalar(DataType::Boolean), KernelParameterAccess::ReadOnly)
                    .unwrap(),
                KernelParameter::whole_array(
                    ArrayType::new_static(DataType::F32, [4]),
                    KernelParameterAccess::ReadOnly,
                )
                .unwrap(),
                KernelParameter::whole_array(
                    ArrayType::new_static(DataType::F32, [4]),
                    KernelParameterAccess::WriteOnly,
                )
                .unwrap(),
            ],
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
            let context = references[0].context();
            let predicate = references[0].read()?;
            let scratch = context.scratch::<f32>([4], 16)?;
            let token = context.async_copy(&references[1], &scratch)?;
            let data = references[1].read()?;
            let output = predicate.condition(
                |inputs| {
                    inputs[0].context().bind(
                        ArrayIrOperation::from(AddOperation::new()),
                        vec![],
                        &[inputs[0].clone(), inputs[0].clone()],
                    )
                },
                Ok,
                vec![data],
            )?;
            context.wait(&token)?;
            references[2].write(&output[0])
        })
        .unwrap();
        let kernel = definition.verify().unwrap();
        let mlir_context = Context::new();

        // In one block, the independent read can finish before the wait at the branch. A cluster must first
        // drain all copies before the read's rendezvous between blocks.
        for (blocks, prefix) in
            [(1, ["gpu.barrier", "wait", "gpu.barrier"]), (2, ["wait", "gpu.barrier", "nvvm.cluster.arrive"])]
        {
            let target = Target::new(9, 0).unwrap().with_blocks_per_cluster(blocks).unwrap();
            let (module, ..) =
                module(&mlir_context, &kernel, &target, &Options::default(), &KernelSchedule::default()).unwrap();
            let operations = operations(&module);
            let group = operations
                .iter()
                .position(|operation| operation.name().as_str() == Ok("nvgpu.device_async_create_group"))
                .unwrap();
            let mut events = Vec::new();
            for operation in &operations[group + 1..] {
                let name = operation.name();
                match name.as_str().unwrap() {
                    "nvgpu.device_async_wait" => {
                        assert_eq!(
                            operation.integer_attribute(nvgpu::NUM_GROUPS_ATTRIBUTE).unwrap().signless_value(),
                            0,
                        );
                        events.push("wait".to_owned());
                    }
                    "gpu.barrier" | "nvvm.cluster.arrive" => events.push(name.as_str().unwrap().to_owned()),
                    "scf.if" if producer(operation.operand_value(0).unwrap()).name().as_str() == Ok("memref.load") => {
                        events.push("branch".to_owned());
                        break;
                    }
                    _ => {}
                }
            }
            assert_eq!(&events[..3], &prefix);
            assert_eq!(events.last().unwrap(), "branch");
            assert_serializes(&module);
        }
    }

    #[test]
    fn test_lowering_address_index_predicate() {
        let mlir_context = Context::new();
        let source_type = ArrayType::new_static(DataType::F32, [3]);
        let module = module::build(
            &mlir_context,
            &Target::new(9, 0).unwrap(),
            "masked_scalar",
            &[(0, source_type.clone())],
            &[],
            &[],
            &[],
            [1, 1, 1],
            |block, globals, _, _| {
                let lowering = lowering(&mlir_context, block.argument(3)?.as_ref(), block.argument(9)?.as_ref());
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
                assert_eq!(scalar.valid_extents.len(), 0);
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
    fn test_lowering_read_matrix() {
        /// Select one matrix with a staged index and copy it to the output.
        #[kernel(crate = "ryft_kernels")]
        fn select_matrix(
            #[input(data_type = BF16, rank = 3)] matrices: &Array,
            #[output(data_type = BF16, shape = [matrices.shape()[1], matrices.shape()[2]])] output: &mut Array,
        ) {
            output.store(matrices.dynamic_index(0, 1i64).load());
        }

        let mlir_context = Context::new();
        let target = Target::new(12, 1).unwrap();
        let options = Options::default();
        let schedule = KernelSchedule::default();

        // A partial group of threads and a ninth value per thread must both keep the strided loop.
        for (rows, loads) in [(2, 1), (4, 2), (8, 4), (15, 1), (16, 8), (18, 1)] {
            let matrices = ArrayType::new_static(DataType::BF16, [2, rows, 16]);
            let definition = select_matrix::definition(&matrices).unwrap();
            let kernel = definition.verify().unwrap();
            let (module, ..) = module(&mlir_context, &kernel, &target, &options, &schedule).unwrap();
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
    fn test_lowering_read_masked() {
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
            Ok(vec![Array::vector(vec![3i32, -1, 5, -1]).unwrap()]),
        );
        let verified = definition.verify().unwrap();
        let mlir_context = Context::new();
        let (module, _, slots, _) = module(
            &mlir_context,
            &verified,
            &Target::new(9, 0).unwrap(),
            &Options::default(),
            &KernelSchedule::default(),
        )
        .unwrap();
        assert_eq!(slots, [0, 1]);

        // The guard combines window validity with the matching element of the mask. The false branch must load
        // the explicitly supplied vector, even when every element of that vector has the same value.
        let operations = operations(&module);
        let select = operations
            .iter()
            .find(|operation| operation.name().as_str() == Ok("scf.if") && operation.result_count() == 1)
            .unwrap();
        let guard = producer(select.operand_value(0).unwrap());
        assert_eq!(guard.name().as_str(), Ok("arith.andi"));
        assert_eq!(producer(guard.operand_value(0).unwrap()).name().as_str(), Ok("arith.andi"));
        let mask = producer(guard.operand_value(1).unwrap());
        assert_eq!(mask.name().as_str(), Ok("memref.load"));
        assert_eq!(mask.operand_value(0).unwrap().r#type().unwrap().to_string(), "memref<4xi1, 3>");

        let fallback = operations
            .iter()
            .find(|operation| {
                operation.name().as_str() == Ok("memref.store")
                    && operation.operand_value(0).unwrap().r#type().unwrap()
                        == mlir_context.signless_integer_type(32).as_ref()
            })
            .unwrap();
        assert_eq!(integer_constant(fallback.operand_value(0).unwrap()), -1);
        let branch = select.region(1).unwrap().blocks().unwrap().next().unwrap().unwrap();
        let result = branch.operations().unwrap().last().unwrap().unwrap();
        let other = producer(result.operand_value(0).unwrap());
        assert_eq!(other.name().as_str(), Ok("memref.load"));
        assert_eq!(other.operand_value(0).unwrap(), fallback.operand_value(1).unwrap());
        assert_eq!(other.operand_value(1).unwrap(), mask.operand_value(1).unwrap());
        assert_serializes(&module);
    }

    #[test]
    fn test_lowering_add_update() {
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
        let mlir_context = Context::new();
        let target = Target::new(9, 0).unwrap().with_blocks_per_cluster(2).unwrap();
        let (module, ..) =
            module(&mlir_context, &verified, &target, &Options::default(), &KernelSchedule::default()).unwrap();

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
    fn test_lowering_add_update_broadcast() {
        let parameter = KernelParameter::whole_array(
            ArrayType::new_static(DataType::I32, [2, 3]),
            KernelParameterAccess::ReadWrite,
        )
        .unwrap();
        let call = KernelCallOperation::new(Grid::empty(), vec![parameter]).unwrap();
        for (update, expected, extent) in [
            (Array::vector(vec![1i32, 2, 3]).unwrap(), vec![1, 2, 3, 1, 2, 3], 3),
            (Array::matrix(2, 1, vec![1i32, 2]).unwrap(), vec![1, 1, 1, 2, 2, 2], 2),
        ] {
            let definition: KernelDefinition = KernelDefinition::trace(call.clone(), |(references, _)| {
                let value = references[0].context().lift(ArrayIrValue::Array(update))?;
                references[0].context().accumulate(&references[0], &value, BoundaryPolicy::InBounds)
            })
            .unwrap();
            let input = Array::matrix(2, 3, vec![0i32; 6]).unwrap();
            assert_eq!(definition.interpret(vec![input], 1), Ok(vec![Array::matrix(2, 3, expected).unwrap()]));

            let mlir_context = Context::new();
            let module = lower_module(&mlir_context, &definition);

            let operations = operations(&module);
            let update = operations
                .iter()
                .find(|operation| {
                    operation.name().as_str() == Ok("memref.load")
                        && operation.operand_value(0).unwrap().is::<BlockArgumentRef>()
                })
                .unwrap();
            let mut offset = producer(update.operand_value(1).unwrap());

            // A unit axis contributes zero. A missing leading axis contributes no term at all.
            if extent == 2 {
                assert_eq!(integer_constant(offset.operand_value(1).unwrap()), 0);
                let product = producer(offset.operand_value(0).unwrap());
                assert_eq!(integer_constant(product.operand_value(1).unwrap()), 1);
                offset = producer(product.operand_value(0).unwrap());
            }
            let coordinate = producer(offset.operand_value(1).unwrap());
            assert_eq!(coordinate.name().as_str(), Ok("arith.remui"));
            assert_eq!(integer_constant(coordinate.operand_value(1).unwrap()), extent);
            assert_serializes(&module);
        }
    }

    #[test]
    fn test_lowering_window_mask() {
        // The second window has one valid element, and a store under the window mask initializes the masked output.
        let operation = KernelCallOperation::from_windows(
            Grid::new(vec![GridAxis::parallel(2)]).unwrap(),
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
        let batched = definition.batched(2, &[Some(0)], 10).unwrap();
        for case in [&definition, &batched] {
            let mlir_context = Context::new();
            let module = lower_module(&mlir_context, case);

            // The distributed store must use the mask that was published after initializing the literal.
            let operations = operations(&module);
            let mut stores =
                operations.iter().filter(|operation| operation.name().as_str() == Ok("memref.store")).rev();
            let store = stores.next().unwrap();
            let mask = stores.next().unwrap();
            let valid = producer(mask.operand_value(0).unwrap());
            assert_eq!(valid.name().as_str(), Ok("arith.andi"));
            let comparison = producer(valid.operand_value(1).unwrap());
            assert_eq!(
                comparison.integer_attribute("predicate").unwrap().signless_value(),
                IntegerComparisonPredicate::UnsignedLessThan as i64,
            );
            let guard = store.parent_operation().unwrap().unwrap();
            assert_eq!(guard.name().as_str(), Ok("scf.if"));
            let predicate = producer(guard.operand_value(0).unwrap());
            assert_eq!(predicate.name().as_str(), Ok("arith.andi"));
            let read = producer(predicate.operand_value(1).unwrap());
            assert_eq!(read.name().as_str(), Ok("memref.load"));
            assert_eq!(read.operand_value(0).unwrap(), mask.operand_value(1).unwrap());
            assert_serializes(&module);
        }
    }

    #[test]
    fn test_lowering_instruction_uniform_indices() {
        let grid = Grid::new(vec![GridAxis::sequential(2)]).unwrap();
        let call = KernelCallOperation::new(grid, vec![]).unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(call, |(_, coordinates)| {
            let context = coordinates[0].context();
            let scalar =
                context.bind(ArrayIrOperation::DimensionToScalar(DimensionToScalarOperation), vec![], &coordinates)?;
            let one = context.lift(ArrayIrValue::Array(Array::scalar(1i64)?))?;
            let sum = context.bind(ArrayIrOperation::from(AddOperation::new()), vec![], &[scalar[0].clone(), one])?;
            context.bind(
                ArrayIrOperation::DimensionFromScalar(DimensionFromScalarOperation::new(DimensionType::new(
                    "extent",
                    DimensionBounds::new(1, Some(3)).unwrap(),
                ))),
                vec![],
                &sum,
            )?;
            Ok(())
        })
        .unwrap();
        let kernel = definition.verify().unwrap();
        let mlir_context = Context::new();
        let (module, _, slots, bytes) = module(
            &mlir_context,
            &kernel,
            &Target::new(9, 0).unwrap(),
            &Options::default(),
            &KernelSchedule::default(),
        )
        .unwrap();
        assert_eq!(slots, Vec::<usize>::new());
        assert_eq!(bytes, 0);

        // Uniform arithmetic avoids storage and synchronization. The ordered check still executes.
        let instructions = operations(&module)
            .into_iter()
            .map(|operation| operation.name().as_str().unwrap().to_owned())
            .filter(|name| {
                matches!(
                    name.as_str(),
                    "arith.index_cast"
                        | "arith.addi"
                        | "gpu.barrier"
                        | "llvm.intr.trap"
                        | "memref.load"
                        | "memref.store",
                )
            })
            .collect::<Vec<_>>();
        assert_eq!(instructions, ["arith.index_cast", "arith.addi", "llvm.intr.trap", "arith.index_cast"]);
        assert_serializes(&module);
    }

    #[test]
    fn test_lowering_instruction_dimension_size_refined_input() {
        let variable = DimensionVariable::new("extent", DimensionBounds::new(2, Some(8)).unwrap());
        let declared = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Dynamic(variable)]));
        let size = DimensionSizeOperation::new(&declared, 0).unwrap();
        let call = KernelCallOperation::new(
            Grid::empty(),
            vec![
                KernelParameter::whole_array(
                    ArrayType::new_static(DataType::F32, [3]),
                    KernelParameterAccess::ReadOnly,
                )
                .unwrap(),
                KernelParameter::whole_array(ArrayType::scalar(DataType::I64), KernelParameterAccess::WriteOnly)
                    .unwrap(),
            ],
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
            let context = references[0].context();
            let extent = context.bind(ArrayIrOperation::DimensionSize(size), vec![], &[references[0].read()?])?;
            let scalar =
                context.bind(ArrayIrOperation::DimensionToScalar(DimensionToScalarOperation), vec![], &extent)?;
            references[1].write(&scalar[0])
        })
        .unwrap();

        // The selected dimension is static at the instruction even though its declaration permits other sizes.
        let mlir_context = Context::new();
        let module = lower_module(&mlir_context, &definition);
        let operations = operations(&module);
        let store = operations
            .iter()
            .find(|operation| {
                operation.name().as_str() == Ok("memref.store")
                    && !operation.operand_value(1).unwrap().is::<BlockArgumentRef>()
            })
            .unwrap();
        let cast = producer(store.operand_value(0).unwrap());
        assert_eq!(cast.name().as_str(), Ok("arith.index_cast"));
        assert_eq!(integer_constant(cast.operand_value(0).unwrap()), 3);
        assert_serializes(&module);
    }

    #[test]
    fn test_lowering_instruction_reference_swap() {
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
                    // A write-only destination must be initialized at every element.
                    let elements = if live { vec![true, false, true, false] } else { vec![true; 4] };
                    let mask = context.lift(ArrayIrValue::Array(Array::vector(elements)?))?;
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
            let mlir_context = Context::new();
            let module = lower_module(&mlir_context, &definition);
            let expected = if live { &["load", "load", "store", "store"][..] } else { &["load", "store"] };
            assert_eq!(global_accesses(&module), expected);
            assert_serializes(&module);
        }
    }

    #[test]
    fn test_lowering_instruction_reference_atomic_add_update() {
        /// Contributes one block reduction to a shared global scalar per logical grid point.
        #[kernel(crate = "ryft_kernels", grid(block = input.shape()[0].div_ceil(128)))]
        fn parallel_sum(
            #[input(data_type = F32, rank = 1, block = [128], index = [block])] input: &Array,
            #[inout(data_type = F32, rank = 0)] total: &mut Array,
        ) {
            total.atomic_accumulate(input.load().reduce_sum([0]));
        }

        let programs = 3;
        for blocks in [1, 2] {
            let vector_type = ArrayType::new_static(DataType::F32, [programs * 128]);
            let scalar_type = ArrayType::scalar(DataType::F32);
            let definition = parallel_sum::definition(&vector_type, &scalar_type).unwrap();

            // These small integers and every partial sum are exactly representable in `F32` in any order.
            let elements = (0..programs * 128).map(|index| (index % 13) as f32 - 6.0).collect::<Vec<_>>();
            let expected = Array::scalar(10.0f32 + elements.iter().sum::<f32>()).unwrap();
            let inputs = vec![Array::vector(elements).unwrap(), Array::scalar(10.0f32).unwrap()];
            assert_eq!(definition.interpret(inputs, programs), Ok(vec![expected]));

            let verified = definition.verify().unwrap();
            let mlir_context = Context::new();
            let target = Target::new(9, 0).unwrap().with_blocks_per_cluster(blocks).unwrap();
            let (module, buffer_types, slots, _) =
                module(&mlir_context, &verified, &target, &Options::default(), &KernelSchedule::default()).unwrap();
            assert_eq!(buffer_types, vec![vector_type, scalar_type.clone(), scalar_type]);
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

                    let guard = operation.parent_operation().unwrap().unwrap();
                    assert_eq!(guard.name().as_str(), Ok("scf.if"));
                    let predicate = producer(guard.operand_value(0).unwrap());
                    let thread = if blocks == 2 { assert_cluster_leader(predicate) } else { predicate };
                    assert_eq!(thread.name().as_str(), Ok("arith.cmpi"));
                    assert_eq!(
                        thread.integer_attribute("predicate").unwrap().signless_value(),
                        IntegerComparisonPredicate::UnsignedLessThan as i64,
                    );
                    assert_eq!(
                        thread.operand_value(0).unwrap().cast::<BlockArgumentRef>().unwrap().argument_index(),
                        3,
                    );
                    assert_eq!(integer_constant(thread.operand_value(1).unwrap()), 1);
                }
                WalkResult::Advance
            });
            assert_eq!(atomics, 1);
            assert_serializes(&module);
        }
    }

    #[test]
    fn test_lowering_instruction_tile_load_view() {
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

        let mlir_context = Context::new();

        // A single `BF16` page of 64 rows would consume the entire budget if materialized.
        let target = Target::new(12, 1).unwrap().with_maximum_shared_memory_bytes(16_384).unwrap();
        for (rows, expected_bytes) in [(16, 1904), (32, 2688), (64, 4256)] {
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
                module(&mlir_context, &kernel, &target, &Options::default(), &KernelSchedule::default()).unwrap();
            assert_eq!(bytes, expected_bytes);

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
    fn test_lowering_instruction_tile_load_padding() {
        let source = Array::vector(vec![3f32, 5.0, 7.0, 9.0]).unwrap();
        for (start, expected) in [(3, vec![9f32, -1.0]), (4, vec![-1.0, -1.0])] {
            let definition = tile_load_definition(BoundaryPolicy::Masked, start, vec![]);
            assert_eq!(definition.interpret(vec![source.clone()], 1), Ok(vec![Array::vector(expected).unwrap()]));
            let mlir_context = Context::new();
            let module = lower_module(&mlir_context, &definition);

            // The false branch retrieves the stored padding value even for a wholly invalid window.
            let operations = operations(&module);
            let padding = operations.iter().find(|operation| operation.name().as_str() == Ok("memref.store")).unwrap();
            let encoding = producer(padding.operand_value(0).unwrap());
            assert_eq!(encoding.name().as_str(), Ok("arith.bitcast"));
            assert_eq!(integer_constant(encoding.operand_value(0).unwrap()) as u32, (-1f32).to_bits());
            let read = operations.iter().find(|operation| operation.name().as_str() == Ok("memref.load")).unwrap();
            let guard = read.parent_operation().unwrap().unwrap();
            assert_eq!(guard.name().as_str(), Ok("scf.if"));
            let fallback = guard.region(1).unwrap().blocks().unwrap().next().unwrap().unwrap();
            let result = fallback.operations().unwrap().last().unwrap().unwrap();
            let load = producer(result.operand_value(0).unwrap());
            assert_eq!(load.name().as_str(), Ok("memref.load"));
            assert_eq!(load.operand_value(0).unwrap(), padding.operand_value(1).unwrap());
            assert_serializes(&module);
        }
    }

    #[test]
    fn test_lowering_instruction_tile_load_snapshot() {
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
        let mlir_context = Context::new();
        let (module, ..) =
            module(&mlir_context, &kernel, &target, &Options::default(), &KernelSchedule::default()).unwrap();
        assert_eq!(global_accesses(&module), ["load", "store", "store"]);
        assert_serializes(&module);
    }

    #[test]
    fn test_lowering_instruction_tile_store() {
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

        let definition = update_cache::definition(
            &ArrayType::scalar(DataType::I32),
            &ArrayType::new_static(DataType::I32, [6]),
            &ArrayType::new_static(DataType::I32, [3, 6]),
        )
        .unwrap();
        let batched = definition.batched(2, &[Some(0), Some(0), Some(0)], 2).unwrap();
        for definition in [&definition, &batched] {
            let verified = definition.verify().unwrap();
            let mlir_context = Context::new();
            let (module, _, slots, _) = module(
                &mlir_context,
                &verified,
                &Target::new(12, 1).unwrap(),
                &Options::default(),
                &KernelSchedule::default(),
            )
            .unwrap();

            // The assertion token precedes the output. The cache parameter uses its aliased output buffer.
            assert_eq!(slots, vec![0, 1, 4]);

            // Shared buffers are launch block arguments. Only global stores count toward the two clipped tiles.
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
    fn test_lowering_read_scalar_before_carry_reuse() {
        let parameter =
            KernelParameter::whole_array(ArrayType::scalar(DataType::I32), KernelParameterAccess::ReadWrite).unwrap();
        let call = KernelCallOperation::new(Grid::empty(), vec![parameter]).unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
            let result = references[0].context().for_loop(0..4, vec![references[0].read()?], |index, values| {
                let context = index.context();
                let one = context.lift(ArrayIrValue::Array(Array::scalar(1i32)?))?;
                let next = context.bind(
                    ArrayIrOperation::Array(ArrayOperation::Add(AddOperation::new())),
                    vec![],
                    &[values[0].clone(), one],
                )?;

                // The check must observe the old carry even though the dimension itself is unused.
                context.bind(
                    ArrayIrOperation::DimensionFromScalar(DimensionFromScalarOperation::new(DimensionType::new(
                        "extent",
                        DimensionBounds::new(0, Some(4)).unwrap(),
                    ))),
                    vec![],
                    &values,
                )?;
                Ok(next)
            })?;
            references[0].write(&result[0])
        })
        .unwrap();
        assert_eq!(definition.interpret(vec![Array::scalar(0i32).unwrap()], 1), Ok(vec![Array::scalar(4i32).unwrap()]));

        let verified = definition.verify().unwrap();
        let mlir_context = Context::new();
        let target = Target::new(9, 0).unwrap().with_threads_per_block(1024).unwrap();
        let (module, ..) =
            module(&mlir_context, &verified, &target, &Options::default(), &KernelSchedule::default()).unwrap();

        // Every thread reads slot zero. If a faster warp stores 4 first, a slower warp can take the trap.
        let mut carry = None;
        let mut events = Vec::new();
        module.as_operation().unwrap().walk(WalkOrder::PreOrder, |operation| {
            match operation.name().as_str().unwrap() {
                "memref.load"
                    if operation.operand_value(0).unwrap().is::<BlockArgumentRef>()
                        && operation.operand_value(1).unwrap().is::<OperationResultRef>() =>
                {
                    carry = Some(operation.operand_value(0).unwrap());
                    events.push("load");
                }
                "gpu.barrier" if carry.is_some() => events.push("barrier"),
                "llvm.intr.trap" => events.push("trap"),
                "memref.store" if carry == Some(operation.operand_value(1).unwrap()) => {
                    events.push("overwrite");
                    carry = None;
                }
                _ => {}
            }
            WalkResult::Advance
        });
        assert_eq!(events, ["load", "barrier", "trap", "overwrite"]);
        assert_serializes(&module);
    }

    #[test]
    fn test_lowering_read_scalar_condition() {
        // Only the first step zeroes the output before accumulation. The comparison with zero controls that branch.
        let grid = Grid::new(vec![GridAxis::sequential(2)]).unwrap();
        let operation = KernelCallOperation::from_windows(
            grid,
            vec![
                (
                    ArrayType::new_static(DataType::I32, [4]),
                    KernelParameterAccess::ReadOnly,
                    ParameterWindow::BlockIndices {
                        block_shape: vec![2],
                        boundary: BoundaryPolicy::InBounds,
                        indices: vec![MappingExpression::GridCoordinate(0)],
                    },
                ),
                (
                    ArrayType::new_static(DataType::I32, [2]),
                    KernelParameterAccess::WriteOnly,
                    ParameterWindow::BlockIndices {
                        block_shape: vec![2],
                        boundary: BoundaryPolicy::InBounds,
                        indices: vec![MappingExpression::Constant(0)],
                    },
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
        let mlir_context = Context::new();
        let module = lower_module(&mlir_context, &definition);

        // Every thread must load the predicate after publication and before entering the possibly empty branch.
        let sequence = operations(&module)
            .into_iter()
            .find(|operation| operation.name().as_str() == Ok("scf.for"))
            .unwrap();
        let body = sequence.region(0).unwrap().blocks().unwrap().next().unwrap().unwrap();
        let instructions = body
            .operations()
            .unwrap()
            .map(Result::unwrap)
            .filter(|operation| matches!(operation.name().as_str(), Ok("memref.load" | "gpu.barrier" | "scf.if")))
            .collect::<Vec<_>>();
        let branch = instructions.iter().position(|operation| operation.name().as_str() == Ok("scf.if")).unwrap();
        assert_eq!(instructions[branch - 3].name().as_str(), Ok("gpu.barrier"));
        let load = instructions[branch - 2];
        assert_eq!(load.name().as_str(), Ok("memref.load"));
        assert_eq!(instructions[branch - 1].name().as_str(), Ok("gpu.barrier"));
        assert_eq!(instructions[branch].operand_value(0).unwrap(), load.result(0).unwrap().as_ref());
        assert_serializes(&module);
    }

    #[test]
    fn test_lowering_condition() {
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
            Ok(vec![Array::scalar(14i64).unwrap()]),
        );
        assert_eq!(
            definition.interpret(vec![Array::scalar(false).unwrap(), Array::scalar(7i64).unwrap()], 1),
            Ok(vec![Array::scalar(7i64).unwrap()]),
        );
        let mlir_context = Context::new();
        let module = lower_module(&mlir_context, &definition);

        // Only the true branch doubles the scalar. The other branch forwards the input unchanged.
        let additions = operations(&module)
            .into_iter()
            .filter(|operation| operation.name().as_str() == Ok("arith.addi"))
            .collect::<Vec<_>>();
        let [sum] = additions[..] else { panic!("expected one addition in the selected branch") };
        let computation = sum.parent_operation().unwrap().unwrap();
        assert_eq!(computation.name().as_str(), Ok("scf.for"));
        let branch = computation.parent_operation().unwrap().unwrap();
        assert_eq!(branch.name().as_str(), Ok("scf.if"));
        assert_eq!(branch.region_count(), 2);
        assert_eq!(computation.parent_block().unwrap().unwrap().parent_region().unwrap(), branch.region(0).unwrap());
        assert_serializes(&module);
    }

    #[test]
    fn test_lowering_while_loop() {
        let parameter =
            KernelParameter::whole_array(ArrayType::scalar(DataType::I64), KernelParameterAccess::ReadWrite).unwrap();
        let operation = KernelCallOperation::new(Grid::empty(), vec![parameter]).unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _)| {
            let outputs = references[0].context().while_loop(
                3,
                vec![references[0].read()?],
                |context, _| context.lift(ArrayIrValue::Array(Array::scalar(true)?)),
                |context, inputs| {
                    let one = context.lift(ArrayIrValue::Array(Array::scalar(1i64)?))?;
                    Ok(vec![inputs[0].clone() + one])
                },
            )?;
            references[0].write(&outputs[0])
        })
        .unwrap();

        // The condition is always true, so only the iteration bound terminates the loop.
        assert_eq!(
            definition.interpret(vec![Array::scalar(7i64).unwrap()], 1),
            Ok(vec![Array::scalar(10i64).unwrap()]),
        );
        let verified = definition.verify().unwrap();
        let mlir_context = Context::new();
        let (module, _, _, bytes) = module(
            &mlir_context,
            &verified,
            &Target::new(9, 0).unwrap(),
            &Options::default(),
            &KernelSchedule::default(),
        )
        .unwrap();

        // The load, loop result, predicate and sum each occupy one aligned slot. The unit increment is a uniform `I64`
        // literal and needs no shared slot.
        assert_eq!(bytes, 4 * 16);

        // The source predicate must not run again after the third iteration.
        let [condition] = named_operations(&module, "scf.condition");
        let outer = condition.parent_operation().unwrap().unwrap();
        assert_eq!(outer.name().as_str(), Ok("scf.while"));
        assert_eq!(integer_constant(outer.operand_value(0).unwrap()), 0);
        let guard = producer(condition.operand_value(0).unwrap());
        assert_eq!(guard.name().as_str(), Ok("scf.if"));
        let within_bound = producer(guard.operand_value(0).unwrap());
        assert_eq!(within_bound.name().as_str(), Ok("arith.cmpi"));
        assert_eq!(
            within_bound.integer_attribute("predicate").unwrap().signless_value(),
            IntegerComparisonPredicate::UnsignedLessThan as i64,
        );
        assert_eq!(within_bound.operand_value(0).unwrap(), condition.operand_value(1).unwrap());
        assert_eq!(integer_constant(within_bound.operand_value(1).unwrap()), 3);
        let finished = guard.region(1).unwrap().blocks().unwrap().next().unwrap().unwrap();
        let result = finished.terminator().unwrap().unwrap();
        assert_eq!(integer_constant(result.operand_value(0).unwrap()), 0);
        assert_serializes(&module);
    }

    #[test]
    fn test_lowering_while_loop_final_index() {
        // The exit value is the start for empty ranges and the start plus the iteration bound for truncated ranges.
        for (start, end, expected) in [(4i64, 2i64, 4i64), (2, 12, 5)] {
            let output =
                KernelParameter::whole_array(ArrayType::scalar(DataType::I64), KernelParameterAccess::WriteOnly)
                    .unwrap();
            let call = KernelCallOperation::new(Grid::empty(), vec![output]).unwrap();
            let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
                let context = references[0].context();
                let initial = context.lift(ArrayIrValue::Array(Array::scalar(start)?))?;
                let result = context.while_loop(
                    3,
                    vec![initial],
                    |condition, inputs| {
                        let limit = condition.lift(ArrayIrValue::Array(Array::scalar(end)?))?;
                        let compare = ArrayOperation::Compare(CompareOperation::new(ComparisonDirection::LessThan));
                        let predicate =
                            condition.bind(ArrayIrOperation::from(compare), vec![], &[inputs[0].clone(), limit])?;
                        Ok(predicate[0].clone())
                    },
                    |body, inputs| {
                        let one = body.lift(ArrayIrValue::Array(Array::scalar(1i64)?))?;
                        body.bind(ArrayIrOperation::from(AddOperation::new()), vec![], &[inputs[0].clone(), one])
                    },
                )?;
                references[0].write(&result[0])
            })
            .unwrap();
            assert_eq!(definition.interpret(vec![], 1), Ok(vec![Array::scalar(expected).unwrap()]));

            let kernel = definition.verify().unwrap();
            let mlir_context = Context::new();
            let (module, _, _, bytes) = module(
                &mlir_context,
                &kernel,
                &Target::new(9, 0).unwrap(),
                &Options::default(),
                &KernelSchedule::default(),
            )
            .unwrap();
            let operations = operations(&module);
            let counted = operations.iter().find(|operation| operation.name().as_str() == Ok("scf.for")).unwrap();
            let upper = counted.operand_value(1).unwrap();
            assert_eq!(integer_constant(counted.operand_value(0).unwrap()), start);
            assert_eq!(integer_constant(upper), expected);
            assert_eq!(integer_constant(counted.operand_value(2).unwrap()), 1);
            let stores = operations
                .iter()
                .filter(|operation| operation.name().as_str() == Ok("memref.store"))
                .map(|operation| operation.operand_value(0).unwrap())
                .collect::<Vec<_>>();
            assert_eq!(stores, [upper]);
            assert_eq!(bytes, 0);
            assert_serializes(&module);
        }
    }

    #[test]
    fn test_lowering_while_loop_dimension_carries() {
        let definition = dimension_loop(false);
        let mlir_context = Context::new();
        let module = lower_module(&mlir_context, &definition);
        let operations = operations(&module);
        let coordinate = operations
            .iter()
            .find(|operation| operation.name().as_str() == Ok("arith.remui"))
            .unwrap()
            .result(0)
            .unwrap();
        let exit = operations.iter().position(|operation| operation.name().as_str() == Ok("scf.while")).unwrap();
        let comparison = operations[exit..]
            .iter()
            .find(|operation| {
                operation.name().as_str() == Ok("arith.cmpi")
                    && operation.operand_value(0).unwrap() == coordinate.as_ref()
            })
            .unwrap();
        assert_eq!(
            comparison.integer_attribute("predicate").unwrap().signless_value(),
            IntegerComparisonPredicate::Equal as i64,
        );
        assert_eq!(integer_constant(comparison.operand_value(1).unwrap()), 0);
        assert_serializes(&module);
    }

    #[test]
    fn test_lowering_while_loop_reference_carries() {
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
        let mlir_context = Context::new();
        let (module, _, _, bytes) = module(
            &mlir_context,
            &verified,
            &Target::new(9, 0).unwrap(),
            &Options::default(),
            &KernelSchedule::default(),
        )
        .unwrap();

        // Only the predicate and final read need storage. Both barriers must precede the decision to enter
        // the body or leave the loop, even when every carry passes through unchanged.
        assert_eq!(bytes, 2 * 16);
        let [condition] = named_operations(&module, "scf.condition");
        let predicate = producer(condition.operand_value(0).unwrap());
        let evaluate = predicate.region(0).unwrap().blocks().unwrap().next().unwrap().unwrap();
        let operations = evaluate
            .operations()
            .unwrap()
            .map(|operation| operation.unwrap().name().to_string())
            .filter(|name| matches!(name.as_str(), "gpu.barrier" | "memref.load" | "scf.yield"))
            .collect::<Vec<_>>();
        assert_eq!(operations, ["gpu.barrier", "memref.load", "gpu.barrier", "scf.yield"]);
        assert_serializes(&module);
    }

    #[test]
    fn test_lowering_loop_body_accumulator() {
        let parameter =
            KernelParameter::whole_array(ArrayType::scalar(DataType::I32), KernelParameterAccess::ReadWrite).unwrap();
        let call = KernelCallOperation::new(Grid::empty(), vec![parameter]).unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
            let output = references[0].context().for_loop(0..3, vec![references[0].read()?], |index, inputs| {
                let body = index.context();
                let one = body.lift(ArrayIrValue::Array(Array::scalar(1i32)?))?;
                body.bind(ArrayIrOperation::from(AddOperation::new()), vec![], &[inputs[0].clone(), one])
            })?;
            references[0].write(&output[0])
        })
        .unwrap();
        let mlir_context = Context::new();
        let module = lower_module(&mlir_context, &definition);

        // The sum's only consumer is the next iteration, so its store can overwrite the incoming carry.
        let mut updates = Vec::new();
        for operation in operations(&module) {
            if operation.name().as_str() == Ok("memref.store") {
                let source = producer(operation.operand_value(0).unwrap());
                if source.name().as_str() == Ok("arith.addi") {
                    let left = producer(source.operand_value(0).unwrap());
                    assert_eq!(left.name().as_str(), Ok("memref.load"));
                    updates.push((left.operand_value(0).unwrap(), operation.operand_value(1).unwrap()));
                }
            }
        }
        let [(source, destination)] = updates[..] else { panic!("expected one sum in the loop body") };
        assert_eq!(source, destination);
        assert_serializes(&module);
    }

    #[test]
    fn test_lowering_loop_body_swapped_carries() {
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
            Ok(vec![Array::scalar(11i64).unwrap()]),
        );
        let verified = definition.verify().unwrap();
        let mlir_context = Context::new();
        let (module, _, _, bytes) = module(
            &mlir_context,
            &verified,
            &Target::new(9, 0).unwrap(),
            &Options::default(),
            &KernelSchedule::default(),
        )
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
    fn test_lowering_loop_body_repeated_results() {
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
        let mlir_context = Context::new();
        let (module, _, _, bytes) = module(
            &mlir_context,
            &verified,
            &Target::new(9, 0).unwrap(),
            &Options::default(),
            &KernelSchedule::default(),
        )
        .unwrap();

        // Five reads, five carries, a predicate and one snapshot of the overwritten input. The three uses of the `I64`
        // literal need no shared slot.
        assert_eq!(bytes, 12 * 16);

        let operations = operations(&module);
        let loop_operation = operations.iter().find(|operation| operation.name().as_str() == Ok("scf.while")).unwrap();
        let mut writes = Vec::new();
        let body = loop_operation.region(1).unwrap().blocks().unwrap().next().unwrap().unwrap();
        for child in body.operations().unwrap() {
            child.unwrap().walk(WalkOrder::PreOrder, |operation| {
                if operation.name().as_str() == Ok("memref.store") {
                    let value = operation.operand_value(0).unwrap();
                    let source = producer(value);
                    let from = if source.name().as_str() == Ok("memref.load") {
                        Some(source.operand_value(0).unwrap())
                    } else {
                        assert_eq!(integer_constant(value), 11);
                        None
                    };
                    writes.push((from, operation.operand_value(1).unwrap()));
                }
                WalkResult::Advance
            });
        }
        let [(Some(first), snapshot), (None, overwritten), (Some(left), _), (Some(right), _), (None, _), (None, _)] =
            writes[..]
        else {
            panic!("expected one snapshot followed by five carry updates")
        };
        assert_eq!(first, overwritten);
        assert_ne!(first, snapshot);
        assert_eq!([left, right], [snapshot, snapshot]);
        assert_serializes(&module);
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
            let mlir_context = Context::new();
            let source_type = ArrayType::new_static(DataType::F32, [3]);
            let index_type = ArrayType::scalar(data_type);
            let module = module::build(
                &mlir_context,
                &Target::new(9, 0).unwrap(),
                "clamped_index",
                &[(0, source_type.clone()), (1, index_type.clone())],
                &[],
                &[],
                &[],
                [1, 1, 1],
                |block, globals, _, _| {
                    let lowering = lowering(&mlir_context, block.argument(3)?.as_ref(), block.argument(9)?.as_ref());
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
                    assert_eq!(producer(view.predicate.unwrap()).name().as_str(), Ok("arith.cmpi"));
                    Ok(())
                },
            )
            .unwrap();
            assert_eq!(module.verify(), Ok(true));
            if data_type == DataType::I32 {
                // A signed negative index counts from the end. Clamp before narrowing to the target index width.
                assert_eq!(
                    launch_body(&module),
                    indoc! {"
                        %c3 = arith.constant 3 : index
                        %c0 = arith.constant 0 : index
                        %c0_4 = arith.constant 0 : index
                        %26 = memref.load %24[%c0_4] : memref<1xi32>
                        %27 = arith.extsi %26 : i32 to i64
                        %c0_i64 = arith.constant 0 : i64
                        %c3_i64 = arith.constant 3 : i64
                        %28 = arith.cmpi slt, %27, %c0_i64 : i64
                        %29 = arith.select %28, %c3_i64, %c0_i64 : i64
                        %30 = arith.addi %27, %29 : i64
                        %31 = arith.maxsi %30, %c0_i64 : i64
                        %c2_i64 = arith.constant 2 : i64
                        %32 = arith.minui %31, %c2_i64 : i64
                        %33 = arith.index_castui %32 : i64 to index
                        %c0_5 = arith.constant 0 : index
                        %c1_6 = arith.constant 1 : index
                        %34 = arith.muli %33, %c1_6 : index
                        %35 = arith.addi %c0, %34 : index
                        %36 = arith.minui %33, %c3 : index
                        %37 = arith.subi %c3, %36 : index
                        %c1_7 = arith.constant 1 : index
                        %38 = arith.minui %37, %c1_7 : index
                        %c0_8 = arith.constant 0 : index
                        %39 = arith.cmpi ne, %38, %c0_8 : index
                        gpu.terminator
                    "},
                );
            }

            let mut widening = Vec::new();
            let mut comparisons = Vec::new();
            for operation in operations(&module) {
                let name = operation.name();
                match name.as_str().unwrap() {
                    "arith.extsi" | "arith.extui" => widening.push(name.as_str().unwrap().to_owned()),
                    "arith.cmpi" => {
                        comparisons.push(operation.integer_attribute("predicate").unwrap().signless_value())
                    }
                    "arith.minui"
                        if operation.result(0).unwrap().r#type().unwrap()
                            == mlir_context.signless_integer_type(64).as_ref() =>
                    {
                        assert_eq!(integer_constant(operation.operand_value(1).unwrap()), 2);
                    }
                    _ => {}
                }
            }
            assert_eq!(widening, extension.into_iter().collect::<Vec<_>>());
            let valid = IntegerComparisonPredicate::NotEqual as i64;
            let negative = IntegerComparisonPredicate::SignedLessThan as i64;
            assert_eq!(comparisons, if signed { vec![negative, valid] } else { vec![valid] });
        }
    }

    #[test]
    fn test_is_whole_reference_transforms() {
        let whole = ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(0, 4, 1)] };
        let partial = ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(1, 3, 1)] };
        let index = ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Static(0) };
        assert!(is_whole_reference_transforms(std::slice::from_ref(&whole), &[4]));
        assert!(is_whole_reference_transforms(&[index.clone(), whole], &[1, 4]));
        assert!(!is_whole_reference_transforms(&[partial], &[4]));
        assert!(!is_whole_reference_transforms(std::slice::from_ref(&index), &[2, 4]));
        assert!(!is_whole_reference_transforms(&[index], &[]));
        assert!(!is_whole_reference_transforms(
            &[ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Static(1) }],
            &[2, 4],
        ));
        assert!(!is_whole_reference_transforms(
            &[ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Dynamic }],
            &[1, 4],
        ));
    }
}
