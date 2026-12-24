//! A [`ProductPipeline`] overlaps one or two independent projections with a matrix product that accumulates their
//! transformed rows. A loop can also store the transformed rows directly or accumulate rows from staged inputs.
//! One lane owns each row and any row state carried to the next iteration. The update accumulates into a disjoint
//! range of tensor memory columns.
//!
//! Only immutable setup can move ahead of the loops. A chain of loops can keep the same sum when each intermediate
//! value has a single consumer. Each loop drains before the next loop takes ownership of its slots and barriers.

use std::iter::once;
use std::rc::Rc;

use ryft_core::{
    Array, ArrayIrOperation, ArrayIrType, ArrayIrValue, ArrayMemberType, ArrayType, Atom, AtomId, DataType,
    EffectClass, InstructionId, Operation as CoreOperation, RegionId, RegionRef, Typed, ValueId,
};
use ryft_kernels::{GridExecution, KernelExtension, KernelOperation, KernelParameterAccess, VerifiedKernel};
use ryft_mlir::dialects::arith::{FloatingPointComparisonPredicate, IntegerComparisonPredicate};
use ryft_mlir::dialects::{arith, llvm, memref, nvvm, scf, vector};
use ryft_mlir::{Attribute, Block, DetachedBlock, Operation, TypeRef, UnknownLocationRef, Value};

use crate::kernels::gpu::lowering::arrays::one_bits;
use crate::kernels::gpu::lowering::epilogue::{Epilogue, Initializer};
use crate::kernels::gpu::lowering::memory::descriptor_capacity;
use crate::kernels::gpu::lowering::module::element_type;
use crate::kernels::gpu::lowering::pipeline::{
    MATRIX_ALIGNMENT, MatrixCopy, Pipeline, PipelineStore, capture_starts, plan_product_loop, source_parameter,
};
use crate::kernels::gpu::lowering::placement::{Pair, slot};
use crate::kernels::gpu::lowering::rows::Rows;
use crate::kernels::gpu::lowering::scaled::ScaledProducts;
use crate::kernels::gpu::lowering::tmem::ProductInput;
use crate::kernels::gpu::lowering::validation::{atom_use_counts, read_only};
use crate::kernels::gpu::lowering::{
    KernelValue, LoopLoad, Lowered, Lowering, Participants, Plan, Reference, ScalarView, SharedMemory, Storage, append,
};
use crate::kernels::gpu::operations::GpuOperation;
use crate::kernels::gpu::synchronization::{ProductAction, ProductBarrier, ProductSynchronization};
use crate::kernels::gpu::{Error, LoopResources, Options, SPECIALIZED_THREADS, tensor_issuer};

/// A chain of loops that share an invariant input, a running sum and the same tensor memory layout.
pub(super) struct ProductPipeline {
    /// One flag per entry instruction. Only marked instructions run before the pipeline to supply captures and bounds.
    setup: Vec<bool>,

    /// Invariant left-hand side input loaded into tensor memory once for all loops, if the loops have a projection.
    input: Option<Initializer>,

    /// Parameter packed once in shared memory for the optional second projection.
    additional: Option<AtomId>,

    /// Initial sum, also used by the final stores when every loop is empty, if the loops have an update.
    sum: Option<Initializer>,

    /// Initial row scalars in the carry order of the first loop.
    initial: Vec<Initializer>,

    /// Loops in execution order. Each loop drains before the next one reuses its shared storage.
    loops: Vec<ProductLoop>,

    /// One tensor map for each strided matrix parameter, shared across all iterations and loops.
    matrices: Vec<MatrixCopy>,

    /// Stores that consume the final sum, row scalars and induction variable.
    epilogue: Epilogue,
}

impl ProductPipeline {
    /// Plans the entire chain before committing storage. Returns `None` if a loop cannot share the layout or if a
    /// reader outside the chain needs an intermediate value. Records the reason for a rejected pair in the plan.
    fn new<Extension: KernelExtension + Into<GpuOperation>>(
        plan: &mut Plan,
        kernel: &VerifiedKernel<'_, Extension>,
        requested: usize,
    ) -> Option<Self> {
        let program = kernel.definition().body();
        let entry = program.entry_region_ref();
        let call = kernel.definition().operation();
        if !entry.output_ids().is_empty()
            || entry
                .instructions()
                .iter()
                .any(|instruction| instruction.operation().effects().classes().contains(EffectClass::OrderedAssertion))
            || call.grid().axes().iter().any(|axis| axis.execution() != GridExecution::Parallel)
        {
            return None;
        }

        let starts = capture_starts(entry, None);
        let uses = atom_use_counts(entry);
        let mut setup = vec![true; entry.instructions().len()];
        let mut initialize = |atom| {
            let value = Initializer::new(kernel, atom)?;
            for index in value.instructions() {
                setup[index] = false;
            }
            Some(value)
        };

        let mut loops = Vec::<ProductLoop>::new();
        let mut matrices = Vec::<MatrixCopy>::new();
        let mut invariant = None;
        let mut sum = None;
        let mut initial_sum = None;
        let mut state = Vec::new();
        let mut seeds = Vec::new();
        let mut work = 0usize;
        for (index, instruction) in entry.instructions().iter().enumerate() {
            let KernelOperation::Portable(ArrayIrOperation::While(operation)) = instruction.operation() else {
                continue;
            };

            let id = InstructionId::new(entry.id(), index);
            let body = entry.with_id(instruction.regions()[1]).ok()?;
            let pair = plan.matrix.pair(kernel, id)?;
            let leader = pair.leader();
            if let Some(first) = loops.first()
                && (first.scaled.is_some() || pair.scaled())
            {
                return None;
            }

            // Each destination belongs to this loop alone. Another capture could move a read before the update,
            // and the final stores may assign its elements to different lanes.
            let stored = body
                .instructions()
                .iter()
                .filter(|instruction| matches!(instruction.operation(), KernelOperation::TileStore(_)))
                .filter_map(|store| {
                    let position = body.input_ids().iter().position(|input| *input == store.inputs()[0])?;
                    source_parameter(kernel.definition(), ValueId::new(entry.id(), instruction.inputs()[position]))
                })
                .collect::<Vec<_>>();
            if stored.iter().any(|&index| uses[entry.input_ids()[index].index()] != 1)
                || call.parameters().iter().enumerate().any(|(index, parameter)| {
                    parameter.access() == KernelParameterAccess::ReadWrite && !stored.contains(&index)
                })
            {
                plan.product_fallback = Some((leader, "a read-write parameter can change a staged input"));
                return None;
            }

            plan.product_fallback =
                Some((leader, "requires a bounded loop with aligned bulk copies or complete matrix windows"));

            let stages = operation.pipeline_stages().map_or(requested, |stages| stages.get());
            let operands = [pair.first(), pair.additional(), pair.update()];
            let swizzled = operands
                .into_iter()
                .flatten()
                .filter_map(|id| plan.matrix.product_tile(id))
                .filter(|tile| tile.swizzled())
                .map(|tile| tile.source())
                .collect::<Vec<_>>();
            let copies = plan_product_loop(kernel, id, stages, &starts, &swizzled)?;
            for matrix in copies.loads().iter().filter_map(|load| load.matrix()) {
                if let Some(existing) = matrices.iter().find(|copy| copy.input() == matrix.input()) {
                    if *existing != matrix {
                        return None;
                    }
                } else {
                    matrices.push(matrix);
                }
            }

            // The matrix issuer can take two extra steps to release the last slots of a signed loop.
            if copies.range().len() > i32::MAX as usize - 2 {
                return None;
            }

            let scaled = if pair.scaled() {
                Some(ScaledProducts::new(kernel, id, pair, &copies, &plan.matrix)?)
            } else {
                for id in operands.into_iter().flatten() {
                    copies.load_offset(plan.matrix.product_tile(id)?.source())?;
                }
                None
            };

            // All mutable positions other than the induction variable and the resident sum must be row scalars.
            plan.product_fallback = Some((leader, "requires exclusive carries and independent rows"));
            let mut carries = Vec::new();
            let mut row_inputs = Vec::new();
            for (position, (&input, &output)) in body.input_ids().iter().zip(body.output_ids()).enumerate() {
                if Some(position) == pair.sum()
                    || position == copies.counter()
                    || Some(position) == pair.input()
                    || Some(position) == pair.additional_input()
                    || scaled.as_ref().is_some_and(|scaled| scaled.captures(position))
                {
                    continue;
                }

                let value = body.atoms()[input.index()].r#type();
                let array = match value.as_array_type() {
                    Ok(array) if array.rank() != 0 => array,
                    _ if input == output => continue,
                    _ => return None,
                };
                if !matches!(array.static_shape()?.dimensions(), [128] | [128, 1]) {
                    return None;
                }

                if input == output {
                    row_inputs.push((position, initialize(instruction.inputs()[position])?));
                } else {
                    carries.push(position);
                }
            }

            let input = pair.input().filter(|_| scaled.is_none()).map(|position| instruction.inputs()[position]);
            let additional =
                pair.additional_input().filter(|_| scaled.is_none()).map(|position| instruction.inputs()[position]);
            let previous = pair.sum().map(|position| instruction.inputs()[position]);
            let incoming = carries.iter().map(|&position| instruction.inputs()[position]).collect::<Vec<_>>();
            let layout = (input, additional, previous.is_some(), pair.width());
            if loops.is_empty() {
                invariant = Some(layout);
                initial_sum = previous;
                seeds.extend(&incoming);
            } else if invariant != Some(layout) || sum != previous || incoming != state {
                return None;
            }
            if previous.iter().chain(&incoming).any(|input| uses[input.index()] != 1) {
                return None;
            }

            let products = [pair.first(), pair.additional()]
                .into_iter()
                .flatten()
                .map(|id| body.instructions()[id.index()].outputs()[0])
                .collect::<Vec<_>>();
            let mut left = pair.update().map(|id| body.instructions()[id.index()].inputs()[0]);
            if scaled.is_some()
                && let Some(codes) = left
            {
                let quantize = program.producer(ValueId::new(body.id(), codes)).ok()??;
                left = Some(body.instructions()[quantize.index()].inputs()[0]);
            }

            // Only the matrix issuer can read a swizzled input. Row computations need ordinary element order.
            let staged = copies
                .loads()
                .iter()
                .filter(|load| load.matrix().is_none())
                .map(|load| load.output().atom())
                .chain(copies.tables().map(|(_, entry)| entry))
                .chain(row_inputs.iter().map(|(position, _)| body.input_ids()[*position]))
                .collect::<Vec<_>>();
            let stored = copies.stores().iter().map(PipelineStore::value).collect::<Vec<_>>();
            let rows = Rows::new(body, pair.width(), products, left, pair.scale(), &carries, &staged, &stored)?;

            // The source limit accounts for each instruction once. Separately bound the scalar work introduced by
            // unrolling rows, including the widest possible rescale and final elementwise stores.
            work = work.checked_add(rows.work())?.checked_add(pair.channels() * 2)?;
            if work > Options::default().maximum_instructions() {
                plan.product_fallback = Some((leader, "unrolling the row operations exceeds the work limit"));
                return None;
            }

            sum = pair.sum().map(|position| instruction.outputs()[position]);
            state = carries.iter().map(|&position| instruction.outputs()[position]).collect();
            loops.push(ProductLoop { id, pair, scaled, copies, carries, row_inputs, rows });
            plan.product_fallback = Some((leader, "requires compatible loops, initial values and final stores"));
        }

        let last = loops.last()?;
        let (input, additional, ..) = invariant?;
        let input = match input {
            Some(atom) => Some(initialize(atom)?),
            None => None,
        };
        let additional = match additional {
            Some(atom) => Some(initialize(atom)?.parameter()?),
            None => None,
        };
        let sum_initial = match initial_sum {
            Some(atom) => Some(initialize(atom)?),
            None => None,
        };

        let initial = seeds.iter().copied().map(initialize).collect::<Option<Vec<_>>>()?;
        state.push(entry.instructions()[last.id.index()].outputs()[last.copies.counter()]);
        let epilogue = Epilogue::new(kernel, sum, &state)?;
        let reads = loops.iter().filter_map(|step| step.scaled.as_ref()).flat_map(ScaledProducts::reads);
        for index in loops.iter().map(|step| step.id.index()).chain(epilogue.instructions()).chain(reads) {
            setup[index] = false;
        }

        // Never materialize a snapshot of a resident value. Setup cannot consume one, even indirectly through an
        // unchanged loop output. All captures except the known resident positions must be available before issue.
        let mut available = vec![false; entry.atoms().len()];

        for input in entry.input_ids() {
            available[input.index()] = true;
        }

        for (index, atom) in entry.atoms().iter().enumerate() {
            if let Atom::Constant(value) = atom {
                available[index] = !matches!(value, ArrayIrValue::Array(value) if value.r#type().rank() != 0);
            }
        }

        for (index, instruction) in entry.instructions().iter().enumerate() {
            if !setup[index] {
                continue;
            }
            if !read_only(instruction.operation())
                || !instruction.regions().is_empty()
                || instruction.inputs().iter().any(|input| !available[input.index()])
            {
                return None;
            }
            for output in instruction.outputs() {
                let value = entry.atoms()[output.index()].r#type();
                if let ArrayIrType::Array(array) = value.as_ref()
                    && array.element_count().ok()?? != 1
                {
                    return None;
                }
                available[output.index()] = true;
            }
        }

        for step in &loops {
            for (position, input) in entry.instructions()[step.id.index()].inputs().iter().enumerate() {
                if !available[input.index()]
                    && Some(position) != step.pair.input()
                    && Some(position) != step.pair.additional_input()
                    && !step.scaled.as_ref().is_some_and(|scaled| scaled.captures(position))
                    && Some(position) != step.pair.sum()
                    && !step.carries.contains(&position)
                    && !step.row_inputs.iter().any(|&(index, _)| position == index)
                {
                    return None;
                }
            }
        }

        Some(Self { setup, input, additional, sum: sum_initial, initial, loops, matrices, epilogue })
    }

    /// Returns whether the ordinary lowering must emit the entry instruction at `index` before the first loop.
    pub(super) fn setup(&self, index: usize) -> bool {
        self.setup[index]
    }

    /// Returns all matrix descriptors shared by the loops.
    pub(super) fn matrices(&self) -> &[MatrixCopy] {
        &self.matrices
    }

    /// Returns the largest number of copy slots used by any loop in the chain.
    pub(super) fn stages(&self) -> usize {
        self.loops.iter().map(|step| step.copies.stages()).max().unwrap()
    }

    /// Returns the storage and copy depth of each loop in the chain.
    pub(super) fn resources(&self) -> impl Iterator<Item = (RegionId, LoopResources)> {
        self.loops.iter().map(|step| {
            let usage = LoopResources {
                stages: step.copies.stages(),
                shared_bytes: step.bytes() + step.shared_elements() * (step.pair.data_type().bit_width() / 8),
                columns: step.pair.columns(),
            };
            (step.pair.leader().region(), usage)
        })
    }

    /// Returns the pair containing the matrix instruction, if any.
    pub(super) fn pair(&self, id: InstructionId) -> Option<Pair> {
        self.loops
            .iter()
            .map(|step| step.pair)
            .find(|pair| [pair.first(), pair.additional(), pair.update()].contains(&Some(id)))
    }
}

/// A single-use loop body with its own transfer shape, trip count and row computations.
struct ProductLoop {
    /// Entry instruction that owns the condition and body regions.
    id: InstructionId,

    /// Matrix instructions and their disjoint tensor memory columns.
    pair: Pair,

    /// Shared matrices and scale groups for block-scaled products.
    scaled: Option<ScaledProducts>,

    /// Input transfers and the counter range over which they can be issued.
    copies: Pipeline,

    /// Loop state positions occupied by row scalars, excluding the sum and counter.
    carries: Vec<usize>,

    /// Read-only vectors that supply one scalar per row for every iteration of this loop.
    row_inputs: Vec<(usize, Initializer)>,

    /// Register layout and updates for one row of the intermediate tile.
    rows: Rows,
}

impl ProductLoop {
    /// The second projection keeps one complete, packed matrix across all iterations and loops.
    fn shared_elements(&self) -> usize {
        if self.scaled.is_none() && self.pair.additional().is_some() { 128 * self.pair.contraction() } else { 0 }
    }

    /// Returns the shared bytes occupied by all input slots, including index metadata and alignment padding.
    fn ring_bytes(&self) -> usize {
        self.copies.slot_bytes() * self.copies.stages()
    }

    /// Returns the size of the copy ring and its following barrier arrays in bytes.
    fn bytes(&self) -> usize {
        match &self.scaled {
            Some(scaled) => scaled.bytes(),
            None => self.ring_bytes() + ProductBarrier::count(self.copies.stages()) * 8,
        }
    }
}

impl Plan {
    /// Try a single resident sum before splitting channels. Leave the ordinary plan intact if the entire chain,
    /// including live captures and the final stores, cannot use the same allocation.
    pub(super) fn plan_product_pipeline<Extension: KernelExtension + Into<GpuOperation>>(
        &mut self,
        kernel: &VerifiedKernel<'_, Extension>,
        stages: usize,
        maximum: usize,
    ) -> Result<bool, Error> {
        let Some(products) = ProductPipeline::new(self, kernel, stages) else { return Ok(false) };
        if self.tma_copies.len() + products.matrices.len() > descriptor_capacity(self.buffer_types.len()) {
            let first = products.loops[0].pair.leader();
            self.product_fallback = Some((first, "the matrix descriptors exceed the kernel parameter limit"));
            return Ok(false);
        }

        let entry = kernel.definition().body().entry_region_ref();
        let mut storage = Vec::new();
        for (index, instruction) in entry.instructions().iter().enumerate() {
            if products.setup(index) {
                for &atom in instruction.outputs() {
                    let id = ValueId::new(entry.id(), atom);
                    if let Ok(index) = self.storage.binary_search_by_key(&id, |(id, _)| *id) {
                        storage.push(self.storage[index].clone());
                    }
                }
            }
        }

        storage.push((slot(0), ArrayType::scalar(DataType::U32)));
        let bytes = products.loops.iter().map(ProductLoop::bytes).max().unwrap();
        let mut buffers = storage.iter().map(|(_, array)| (array.clone(), 16)).collect::<Vec<_>>();

        if products.additional.is_some() {
            // The swizzled input starts on a 256-byte boundary and stays live across every rotation of the ring.
            let step = &products.loops[0];
            let array = ArrayType::new_static(step.pair.data_type(), [step.shared_elements()]);
            storage.push((slot(1), array.clone()));
            buffers.push((array, 256));
        }

        let alignment = if !products.matrices.is_empty() {
            MATRIX_ALIGNMENT
        } else if products.loops[0].scaled.is_some() {
            256
        } else {
            16
        };

        buffers.push((ArrayType::new_static(DataType::U8, [bytes]), alignment));

        let layout = match SharedMemory::new(buffers, maximum) {
            Ok(layout) => layout,
            Err(Error::SharedMemory { .. }) => {
                let first = products.loops[0].pair.leader();
                self.product_fallback = Some((first, "the complete copy ring exceeds the shared memory budget"));
                return Ok(false);
            }
            Err(error) => return Err(error),
        };

        self.storage = storage;
        self.pipeline_barriers = Some(self.storage.len());
        self.shared_memory = layout;

        self.instruction_scratch.clear();
        self.pipelines.clear();

        for step in &products.loops {
            for (table, _) in step.copies.tables() {
                self.pipeline_loads.insert(table, LoopLoad::Index);
            }

            for load in step.copies.loads() {
                let kind = if load.matrix().is_some() { LoopLoad::Matrix } else { LoopLoad::Prefetched };
                self.pipeline_loads.insert(load.instruction(), kind);
            }
        }

        self.paired = Some(Box::new(products));
        self.product_fallback = None;

        Ok(true)
    }
}

/// Dynamic addresses and loop bounds shared by the three participants. Iterations start at zero for slot selection,
/// even when the source induction variable starts elsewhere.
struct ProductRun<'o, 'c, 't> {
    /// Kernel plan that maps the matrix instructions to their input tile layouts.
    plan: &'o Plan,

    /// Loop whose copy, matrix and computation instructions are being emitted.
    step: &'o ProductLoop,

    /// Entry values indexed by loop input position. Resident matrices and row state are supplied separately.
    captures: Vec<Option<Lowered<'c, 't>>>,

    /// Shared memory descriptor of the second invariant matrix.
    additional: Option<KernelValue<'c, 't>>,

    /// Initial value of the source induction variable, added to each iteration ordinal.
    start: KernelValue<'c, 't>,

    /// Number of iterations after clipping the static range to the runtime limit.
    count: KernelValue<'c, 't>,

    /// Tensor memory address of the sum at the start of the shared allocation.
    tensor: KernelValue<'c, 't>,

    /// Shared memory byte address of the first copy slot.
    shared: KernelValue<'c, 't>,

    /// Shared memory byte address of the first barrier after the copy ring.
    barriers: KernelValue<'c, 't>,

    /// Synchronization sites recorded during emission for replay before the loop releases its storage.
    synchronization: ProductSynchronization,
}

impl<'c, 't> Lowering<'c, 't> {
    /// Runs all three participants on one allocation. A block rendezvous separates sibling loops so their rings can
    /// reuse the same storage, including after a loop whose runtime limit was zero.
    pub(super) fn product_pipeline<Extension: KernelExtension>(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        plan: &Plan,
        pipeline: &ProductPipeline,
        entry: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
        values: &[Option<Lowered<'c, 't>>],
    ) -> Result<(), Error> {
        let location = self.location;
        let address = self.storage[&slot(0)].memref();
        let columns = pipeline.loops[0].pair.columns();
        let tensor = self.tmem_allocate_columns(block, address, columns)?;
        let ring = self.pipeline_barriers.unwrap();
        let shared = append(block, memref::extract_aligned_pointer_as_index(ring, location)?)?;
        let word = self.mlir_context.signless_integer_type(32);
        let shared = append(block, arith::index_castui(shared, word, location)?)?;
        let lane = self.tmem_lane(block, tensor)?;
        let additional = if let Some(input) = pipeline.additional {
            let window = values[input.index()].as_ref().unwrap().reference();
            Some(self.tmem_product_input(block, window, self.storage[&slot(1)].memref())?)
        } else {
            None
        };
        let mut state = Vec::new();

        for (index, step) in pipeline.loops.iter().enumerate() {
            let instruction = &entry.instructions()[step.id.index()];
            let body = entry.with_id(instruction.regions()[1])?;
            let pair = step.pair;
            let copies = &step.copies;
            let mut captures = Vec::with_capacity(instruction.inputs().len());
            for input in instruction.inputs() {
                let mut capture = values[input.index()].clone();
                if let Some(Lowered::Array(buffer)) = &mut capture {
                    let scalar = self.read_scalar(block, buffer)?;
                    buffer.storage = Storage::View(Rc::new(ScalarView::Uniform(scalar)));
                }
                captures.push(capture);
            }

            let range = copies.range();
            let start = self.index(block, range.start)?;
            let mut end = self.literal(block, DataType::I64, range.end as u64)?;
            if let Some(limit) = copies.limit() {
                let limit = captures[limit].as_ref().unwrap().array();
                let value =
                    self.widen_index_scalar(block, limit.uniform_scalar().unwrap(), limit.r#type.data_type())?;
                let lower = self.literal(block, DataType::I64, range.start as u64)?;
                let value = append(block, arith::maxsi(value, lower, location)?)?;
                end = append(block, arith::minsi(value, end, location)?)?;
            }
            let upper = append(block, arith::index_castui(end, self.mlir_context.index_type(), location)?)?;
            let count = append(block, arith::subi(upper, start, location)?)?;
            let count = append(block, arith::index_castui(count, word, location)?)?;
            let barriers = self.add_offset(block, shared, step.ring_bytes())?;
            let synchronization = ProductSynchronization::new(step.id, copies.stages());

            // Check the issued projections and packed rows independently of the stride reserved by placement.
            let projections = pair.first().into_iter().chain(pair.additional()).count();
            let required = (projections * pair.width()).max(pair.width() / 2);
            synchronization.validate_columns(
                columns,
                pair.first().map(|_| {
                    let width = pair.invariant_columns();
                    pair.invariant()..pair.invariant() + width
                }),
                [0, 1].map(|slot| pair.intermediate(slot)..pair.intermediate(slot) + pair.stride()),
                pair.update().map(|_| 0..pair.channels()),
                required,
            )?;

            let mut run = ProductRun {
                plan,
                step,
                captures,
                additional,
                start,
                count,
                tensor,
                shared,
                barriers,
                synchronization,
            };
            if let Some(scaled) = &step.scaled {
                self.with_participants(block, Participants::Compute, |this, body| {
                    this.pack_scaled_inputs(body, scaled, shared, values)
                })?;
            }
            self.product_barriers(block, &run, true)?;

            self.issue_products(block, &mut run)?;
            state = self.compute_product_rows(block, |this, block| {
                if index == 0 {
                    this.tmem_fence(block, nvvm::Tcgen05FenceKind::After)?;

                    if let Some(input) = &pipeline.input {
                        this.initialize_matrix(block, lane, pair.invariant(), input, values)?;
                    }

                    if let Some(sum) = &pipeline.sum {
                        this.initialize_matrix(block, lane, 0, sum, values)?;
                    }

                    for initial in &pipeline.initial {
                        state.push(this.initialize_row(block, initial, values)?);
                    }
                }

                let mut inputs = Vec::new();
                for (position, input) in &step.row_inputs {
                    let scalar = this.initialize_row(block, input, values)?;
                    inputs.push((body.input_ids()[*position], scalar));
                }

                let zero = this.integer(block, 32, 0)?;
                this.product_event(block, &mut run, ProductAction::Initialize { warps: 4 }, zero)?;

                let mut updated = this.product_iterations(block, count, &state, |this, block, iteration, state| {
                    this.update_product_rows(block, &mut run, body, lane, iteration, inputs, state)
                })?;

                if pair.update().is_some() {
                    this.drain_products(block, &mut run)?;
                }

                if index + 1 == pipeline.loops.len() {
                    let counter = body.input_ids()[copies.counter()];
                    let counter_type = body.atoms()[counter.index()].r#type().as_array_type().unwrap().data_type();
                    let counter_type = element_type(this.mlir_context, counter_type)?;
                    updated.push(append(block, arith::index_castui(upper, counter_type, location)?)?);
                    this.store_outputs(block, lane, 0, &pipeline.epilogue, &updated, values)?;
                    updated.clear();
                }

                Ok(updated)
            })?;

            run.synchronization.simulate()?;

            self.product_barriers(block, &run, false)?;
        }

        self.tmem_release_columns(block, tensor, columns)
    }

    /// Each computation lane returns its own row state. Other warps never consume the inactive branch.
    fn compute_product_rows(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        emit: impl FnOnce(&mut Self, &mut DetachedBlock<'c, 't>) -> Result<Vec<KernelValue<'c, 't>>, Error>,
    ) -> Result<Vec<KernelValue<'c, 't>>, Error> {
        let location = self.location;
        let limit = self.index(block, 128)?;
        let predicate =
            append(block, arith::cmpi(self.thread, limit, IntegerComparisonPredicate::UnsignedLessThan, location)?)?;
        let mut active = self.mlir_context.block::<TypeRef<'c, 't>, UnknownLocationRef<'c, 't>>(&[]);
        let results = emit(self, &mut active)?;
        let types = results.iter().map(|value| value.r#type()).collect::<Result<Vec<_>, _>>()?;
        active.append_operation(scf::r#yield(&results, location)?)?;
        let inactive = if types.is_empty() {
            None
        } else {
            let mut other = self.mlir_context.block::<TypeRef<'c, 't>, UnknownLocationRef<'c, 't>>(&[]);
            let mut unused = Vec::with_capacity(types.len());
            for &r#type in &types {
                unused.push(append(&mut other, llvm::undef(r#type, location)?)?);
            }
            other.append_operation(scf::r#yield(&unused, location)?)?;
            Some(other.try_into()?)
        };
        let branch = block.append_operation(scf::r#if(predicate, &types, active.try_into()?, inactive, location)?)?;
        (0..types.len()).map(|index| Ok(branch.result(index)?.as_ref())).collect()
    }

    /// Initializes and publishes all barriers before the loop, or invalidates them after all participants drain.
    fn product_barriers(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        run: &ProductRun<'_, 'c, 't>,
        initialize: bool,
    ) -> Result<(), Error> {
        if !initialize {
            self.barrier(block)?;
        }
        let stages = run.step.copies.stages();
        self.with_participants(block, Participants::CopyIssuer, |this, body| {
            let barriers = [
                ProductBarrier::Initial,
                ProductBarrier::Input,
                ProductBarrier::Projection,
                ProductBarrier::Rows,
                ProductBarrier::Release,
            ];
            let scales = run.step.scaled.as_ref().map_or(0, |scaled| scaled.barriers().len());
            let counts = barriers
                .into_iter()
                .flat_map(|barrier| std::iter::repeat_n(barrier.arrivals(), barrier.slots(stages)));
            for (index, arrivals) in counts.chain(std::iter::repeat_n(1, scales)).enumerate() {
                let offset = 8 * index;
                let address = this.add_offset(body, run.barriers, offset)?;
                let pointer = this.shared_pointer_at(body, address)?;
                if initialize {
                    let count = this.integer(body, 32, arrivals as u64)?;
                    body.append_operation(nvvm::mbarrier_init(&[pointer, count], &[], &[], false, this.location)?)?;
                } else {
                    body.append_operation(nvvm::mbarrier_inval(&[pointer], &[], &[], false, this.location)?)?;
                }
            }
            if initialize {
                body.append_operation(nvvm::fence_mbarrier_init(&[], &[], &[], false, this.location)?)?;
            }
            Ok(())
        })?;
        if initialize {
            self.fence_async_shared(block)?;
            self.barrier(block)?;
        }
        Ok(())
    }

    /// Selects the ring slot and generation from the same iteration for the issuer and all its readers.
    pub(super) fn product_slot(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        base: KernelValue<'c, 't>,
        iteration: KernelValue<'c, 't>,
        slots: usize,
        stride: usize,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let count = self.integer(block, 32, slots as u64)?;
        let slot = append(block, arith::remui(iteration, count, self.location)?)?;
        let width = self.integer(block, 32, stride as u64)?;
        let offset = append(block, arith::muli(slot, width, self.location)?)?;
        append(block, arith::addi(base, offset, self.location)?)
    }

    /// Only the issuer in the matrix warp signals completion, even when all lanes packed the operands.
    pub(super) fn when_product_issuer(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        emit: impl FnOnce(&mut DetachedBlock<'c, 't>) -> Result<(), Error>,
    ) -> Result<(), Error> {
        let issuer = self.index(block, tensor_issuer(SPECIALIZED_THREADS) as usize)?;
        let elected =
            append(block, arith::cmpi(self.thread, issuer, IntegerComparisonPredicate::Equal, self.location)?)?;
        self.when(block, elected, emit)
    }

    /// Attach all outstanding matrix operations or scale copies to a single completion barrier.
    pub(super) fn commit_product(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        barrier: KernelValue<'c, 't>,
    ) -> Result<(), Error> {
        let group = self.mlir_context.nvvm_cta_group_kind_attribute(nvvm::CtaGroupKind::Cta1)?;
        block.append_operation(nvvm::tcgen05_commit(
            &[barrier],
            &[],
            &[("group", group.as_ref())],
            false,
            self.location,
        )?)?;
        Ok(())
    }

    /// Each role supplies its own loop step. The action selects the same slot in lowering and replay.
    fn product_event(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        run: &mut ProductRun<'_, 'c, 't>,
        action: ProductAction,
        step: KernelValue<'c, 't>,
    ) -> Result<(), Error> {
        let location = self.location;
        let copies = &run.step.copies;
        let stages = copies.stages();
        let iteration = match action.distance(stages) {
            0 => step,
            distance => {
                let distance = self.integer(block, 32, distance as u64)?;
                append(block, arith::subi(step, distance, location)?)?
            }
        };

        let barrier = action.barrier();
        let slots = barrier.slots(stages);
        let base = self.add_offset(block, run.barriers, barrier.offset(stages) * 8)?;
        let address = self.product_slot(block, base, iteration, slots, 8)?;
        let pointer = self.shared_pointer_at(block, address)?;
        run.synchronization.record(action);
        match action {
            ProductAction::Copy { .. } => {
                let slot = self.product_slot(block, run.shared, iteration, stages, copies.slot_bytes())?;
                let index = self.product_index(block, run, iteration)?;
                self.issue_product_copies(block, copies, &run.captures, index, slot, pointer)
            }
            ProductAction::Project | ProductAction::Accumulate => {
                let pair = run.step.pair;
                let project = action == ProductAction::Project;
                let id = if project { pair.first() } else { pair.update() }.unwrap();
                let base = self.add_offset(block, run.tensor, pair.intermediate(0))?;
                let tile = self.product_slot(block, base, iteration, 2, pair.stride())?;
                let slot = self.product_slot(block, run.shared, iteration, stages, copies.slot_bytes())?;
                let (left, output, width) = if project {
                    (self.add_offset(block, run.tensor, pair.invariant())?, tile, pair.width())
                } else {
                    (tile, run.tensor, pair.channels())
                };
                self.tmem_fence(block, nvvm::Tcgen05FenceKind::After)?;
                if let Some(scaled) = &run.step.scaled {
                    let scales = self.add_offset(block, run.tensor, pair.invariant())?;
                    return self.issue_scaled_products(
                        block,
                        scaled,
                        run.shared,
                        slot,
                        scales,
                        output,
                        run.barriers,
                        pointer,
                        iteration,
                        project,
                    );
                }
                let issue = |block: &mut DetachedBlock<'c, 't>, id, left, output| {
                    let layout = run.plan.matrix.product_tile(id).unwrap();
                    let right = self.add_offset(block, slot, copies.load_offset(layout.source()).unwrap())?;
                    self.tmem_product(block, left, right, output, layout, width, pair.data_type(), !project)
                };
                issue(block, id, ProductInput::Tensor(left), output)?;
                if project && let Some(id) = pair.additional() {
                    let output = self.add_offset(block, tile, pair.width())?;
                    issue(block, id, ProductInput::Shared(run.additional.unwrap()), output)?;
                }

                // Both projections write disjoint columns in the same slot. One commit releases them together.
                self.commit_product(block, pointer)
            }
            ProductAction::Release => {
                let release = |body: &mut DetachedBlock<'c, 't>| {
                    self.integer_intrinsic(body, "llvm.nvvm.mbarrier.arrive.shared", &[pointer], 64)?;
                    Ok(())
                };
                if run.step.scaled.is_some() { self.when_product_issuer(block, release) } else { release(block) }
            }
            ProductAction::Initialize { .. } | ProductAction::Publish { .. } => {
                self.tmem_complete(block, nvvm::Tcgen05WaitKind::Store)?;
                self.tmem_fence(block, nvvm::Tcgen05FenceKind::Before)?;
                let lanes = self.integer(block, 32, u64::from(u32::MAX))?;
                block.append_operation(nvvm::bar_warp_sync(&[lanes], &[], &[], false, location)?)?;
                let warp = self.index(block, 32)?;
                let lane = append(block, arith::remui(self.thread, warp, location)?)?;
                let zero = self.index(block, 0)?;
                let leader = append(block, arith::cmpi(lane, zero, IntegerComparisonPredicate::Equal, location)?)?;
                self.when(block, leader, |body| {
                    // Mosaic deserialization drops the scope attribute on nvvm.mbarrier.arrive.
                    self.integer_intrinsic(body, "llvm.nvvm.mbarrier.arrive.shared", &[pointer], 64)?;
                    Ok(())
                })
            }
            _ => {
                debug_assert!(action.is_wait());
                let count = self.integer(block, 32, slots as u64)?;
                let cycle = append(block, arith::divui(iteration, count, location)?)?;
                let one = self.integer(block, 32, 1)?;
                let phase = append(block, arith::andi(cycle, one, location)?)?;
                self.await_transfer(block, pointer, phase)
            }
        }
    }

    /// Converts a zero-based slot iteration to the source loop's induction variable.
    fn product_index(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        run: &ProductRun<'_, 'c, 't>,
        iteration: KernelValue<'c, 't>,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let ordinal = append(block, arith::index_castui(iteration, self.mlir_context.index_type(), self.location)?)?;
        append(block, arith::addi(run.start, ordinal, self.location)?)
    }

    /// Builds a loop over iteration ordinals with optional row state. The simultaneous yields also preserve the initial
    /// values when the loop is empty.
    fn product_iterations(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        count: KernelValue<'c, 't>,
        initial: &[KernelValue<'c, 't>],
        emit: impl FnOnce(
            &mut Self,
            &mut DetachedBlock<'c, 't>,
            KernelValue<'c, 't>,
            &[KernelValue<'c, 't>],
        ) -> Result<Vec<KernelValue<'c, 't>>, Error>,
    ) -> Result<Vec<KernelValue<'c, 't>>, Error> {
        let location = self.location;
        let mut arguments = vec![(count.r#type()?, location)];
        for value in initial {
            arguments.push((value.r#type()?, location));
        }
        let mut body = self.mlir_context.block(&arguments);
        let index = body.argument(0)?.as_ref();
        let carries = (1..arguments.len())
            .map(|index| Ok(body.argument(index)?.as_ref()))
            .collect::<Result<Vec<_>, Error>>()?;
        let updated = emit(self, &mut body, index, &carries)?;
        body.append_operation(scf::r#yield(&updated, location)?)?;
        let zero = self.integer(block, 32, 0)?;
        let one = self.integer(block, 32, 1)?;
        let result =
            block.append_operation(scf::r#for(zero, count, one, initial, false, body.try_into()?, location)?)?;
        (0..initial.len()).map(|index| Ok(result.result(index)?.as_ref())).collect()
    }

    /// Waits for the previous use of a slot before refilling it. The first rotation needs no release signal.
    fn copy_product_inputs(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        run: &mut ProductRun<'_, 'c, 't>,
        iteration: KernelValue<'c, 't>,
    ) -> Result<(), Error> {
        let pipeline = &run.step.copies;
        let stages = self.integer(block, 32, pipeline.stages() as u64)?;
        let reuse = append(
            block,
            arith::cmpi(iteration, stages, IntegerComparisonPredicate::UnsignedGreaterThanOrEqual, self.location)?,
        )?;

        self.when(block, reuse, |body| {
            self.product_event(body, run, ProductAction::WaitForReuse, iteration)?;

            // The row warps can read staged inputs through the generic proxy before releasing the slot.
            self.fence_async_shared(body)
        })?;

        let expected = pipeline.total_bytes();
        let transferred = pipeline.loads().iter().map(|load| load.bytes()).sum();
        self.product_event(block, run, ProductAction::Copy { expected, transferred }, iteration)
    }

    /// Computes the rows of one iteration and returns the next row state. Each warp waits for an earlier accumulation
    /// before rescaling its part of the sum or publishing the converted input of the update. A stored row needs no wait
    /// because only this lane writes it.
    fn update_product_rows<Extension: KernelExtension>(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        run: &mut ProductRun<'_, 'c, 't>,
        body: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
        lane: KernelValue<'c, 't>,
        iteration: KernelValue<'c, 't>,
        mut inputs: Vec<(AtomId, KernelValue<'c, 't>)>,
        state: &[KernelValue<'c, 't>],
    ) -> Result<Vec<KernelValue<'c, 't>>, Error> {
        let location = self.location;
        let step = run.step;
        let pair = step.pair;
        let copies = &step.copies;
        if pair.first().is_some() {
            self.product_event(block, run, ProductAction::WaitForProjection, iteration)?;
        }
        self.product_event(block, run, ProductAction::WaitForData, iteration)?;

        // The projections complete together. Each slot has a power-of-two width and two 256-column slots would
        // leave no room for the sum, so the entire slot fits in one load of at most 128 columns.
        let base = self.add_offset(block, lane, pair.intermediate(0))?;
        let tile = self.product_slot(block, base, iteration, 2, pair.stride())?;
        if let Some(first) = pair.first() {
            self.tmem_fence(block, nvvm::Tcgen05FenceKind::After)?;
            let projections = self.tmem_load_vector(block, tile, 0, pair.stride())?;
            for id in once(first).chain(pair.additional()) {
                inputs.push((body.instructions()[id.index()].outputs()[0], projections));
            }
        }

        let counter = body.input_ids()[copies.counter()];
        let counter_type = body.atoms()[counter.index()].r#type().as_array_type().unwrap().data_type();
        let index = self.product_index(block, run, iteration)?;
        let index =
            append(block, arith::index_castui(index, element_type(self.mlir_context, counter_type)?, location)?)?;
        inputs.push((counter, index));
        for (&atom, capture) in body.input_ids().iter().zip(&run.captures) {
            if atom == counter {
                continue;
            }
            match capture {
                Some(Lowered::Array(array)) => inputs.push((atom, array.uniform_scalar().unwrap())),
                Some(Lowered::Dimension(value)) => inputs.push((atom, *value)),
                _ => {}
            }
        }

        for (&position, &value) in step.carries.iter().zip(state) {
            inputs.push((body.input_ids()[position], value));
        }

        let slot = self.product_slot(block, run.shared, iteration, copies.stages(), copies.slot_bytes())?;

        for (table, (_, atom)) in copies.tables().enumerate() {
            inputs.push((atom, self.product_table_entry(block, copies, slot, table)?));
        }

        let mut offset = 0;
        for load in copies.loads() {
            let address = self.add_offset(block, slot, offset)?;
            inputs.push((load.output().atom(), address));
            offset += load.bytes();
        }

        let values = self.compute_rows(block, body, &step.rows, &inputs)?;
        let index = self.product_index(block, run, iteration)?;
        for (store, &value) in copies.stores().iter().zip(&values.stores) {
            let captures = &run.captures;
            let window =
                self.pipeline_store_window(block, store, |position| captures[position].as_ref().unwrap(), index)?;
            self.store_product_row(block, &window, value)?;
        }

        let Some(left) = values.left else {
            self.product_event(block, run, ProductAction::Publish { warps: 4 }, iteration)?;
            return Ok(values.updates);
        };

        // An earlier product can run during the row operations. Its completion must precede any write to the sum. The
        // first product already orders the last use of the alternating input tile, so without it the rows only wait for
        // that use, unless they also rescale the sum.
        let distance = if pair.first().is_some() || values.factor.is_some() { 1 } else { 2 };
        let first = self.integer(block, 32, distance as u64)?;
        let initialized = append(
            block,
            arith::cmpi(iteration, first, IntegerComparisonPredicate::UnsignedGreaterThanOrEqual, location)?,
        )?;
        self.when(block, initialized, |body| {
            self.product_event(body, run, ProductAction::WaitForPrevious { distance }, iteration)?;
            self.tmem_fence(body, nvvm::Tcgen05FenceKind::After)
        })?;

        if let Some(scale) = values.factor {
            // Tensor memory loads and stores are warp collectives. Skip the round trip only when every row has a factor
            // of exactly one. The unordered comparison keeps NaNs on the multiplication path.
            let one = self.literal(block, DataType::F32, one_bits(DataType::F32))?;
            let changed =
                append(block, arith::cmpf(scale, one, FloatingPointComparisonPredicate::NotEqual, location)?)?;
            let lanes = self.integer(block, 32, u64::from(u32::MAX))?;
            let rescale = self.integer_intrinsic(block, "llvm.nvvm.vote.any.sync", &[lanes, changed], 1)?;
            self.when(block, rescale, |block| {
                // The next input stays live across this loop. Rescaling 128 columns at once caused spills on the B200.
                let width = pair.channels().min(64);
                let scale = self.broadcast_vector(block, scale, width)?;
                for column in (0..pair.channels()).step_by(width) {
                    let sum = self.tmem_load_vector(block, lane, column, width)?;
                    let scaled = append(block, arith::mulf(sum, scale, location)?)?;
                    let words = self.tmem_pack_vector(block, scaled, DataType::F32, width)?;
                    self.tmem_store_vector(block, lane, column, words)?;
                }
                Ok(())
            })?;
        }

        if let Some(scaled) = &step.scaled {
            self.encode_product_row(block, scaled, run.shared, iteration, left)?;
        } else {
            let words = self.tmem_words(pair.width() / 2)?;
            let packed = append(
                block,
                vector::bit_cast(vector::BitCastArguments { source: left, result_type: words }, location)?,
            )?;
            self.tmem_store_vector(block, tile, 0, packed)?;
        }
        self.product_event(block, run, ProductAction::Publish { warps: 4 }, iteration)?;

        Ok(values.updates)
    }

    /// Writes this lane's consecutive elements of a stored tile.
    fn store_product_row(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        window: &Reference<'c, 't>,
        value: KernelValue<'c, 't>,
    ) -> Result<(), Error> {
        let data_type = window.buffer.r#type.data_type();
        let width = window.shape.iter().product::<usize>() / 128;
        let columns = self.index(block, width)?;
        let index = self.row_major_index(block, self.thread, columns, window.offset)?;
        if width == 1 {
            return self.store(block, &window.buffer, index, value);
        }
        let result_type = self.tmem_words(width * data_type.bit_width() / 32)?;
        let words =
            append(block, vector::bit_cast(vector::BitCastArguments { source: value, result_type }, self.location)?)?;
        self.store_global_vector(block, window, index, words)
    }

    /// Acquires the last update before reading the sum or reusing its storage. An empty loop has no pending update.
    fn drain_products(&self, block: &mut DetachedBlock<'c, 't>, run: &mut ProductRun<'_, 'c, 't>) -> Result<(), Error> {
        let zero = self.integer(block, 32, 0)?;
        let non_empty =
            append(block, arith::cmpi(run.count, zero, IntegerComparisonPredicate::NotEqual, self.location)?)?;
        self.when(block, non_empty, |body| self.product_event(body, run, ProductAction::Drain, run.count))?;
        self.tmem_fence(block, nvvm::Tcgen05FenceKind::After)
    }

    /// Emits the copy and matrix loops for their respective issuers. The extra matrix iteration completes the last
    /// accumulation without reading past the input range.
    fn issue_products(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        run: &mut ProductRun<'_, 'c, 't>,
    ) -> Result<(), Error> {
        self.with_participants(block, Participants::CopyIssuer, |this, block| {
            this.product_iterations(block, run.count, &[], |this, block, iteration, _| {
                this.copy_product_inputs(block, run, iteration)?;
                Ok(Vec::new())
            })?;
            Ok(())
        })?;

        let pair = run.step.pair;
        if pair.first().is_none() {
            // The rows of the current iteration become the input of its only product.
            return self.with_participants(block, Participants::TensorIssuer, |this, block| {
                let zero = this.integer(block, 32, 0)?;
                this.product_event(block, run, ProductAction::WaitForInitial, zero)?;
                this.product_iterations(block, run.count, &[], |this, block, iteration, _| {
                    let step = this.add_offset(block, iteration, 1)?;
                    this.product_event(block, run, ProductAction::WaitForInput, iteration)?;
                    this.product_event(block, run, ProductAction::WaitForRows, step)?;
                    this.product_event(block, run, ProductAction::Accumulate, step)?;
                    Ok(Vec::new())
                })?;
                Ok(())
            });
        }

        let participants = if pair.scaled() { Participants::TensorWarp } else { Participants::TensorIssuer };
        if pair.update().is_none() {
            // The computation warps finish reading an intermediate tile and its input slot before the issuer reuses the
            // tile two iterations later. The last two steps only release slots.
            return self.with_participants(block, participants, |this, block| {
                let zero = this.integer(block, 32, 0)?;
                let two = this.integer(block, 32, 2)?;
                this.product_event(block, run, ProductAction::WaitForInitial, zero)?;
                let end = this.add_offset(block, run.count, 2)?;
                this.product_iterations(block, end, &[], |this, block, iteration, _| {
                    let pending = append(
                        block,
                        arith::cmpi(
                            iteration,
                            two,
                            IntegerComparisonPredicate::UnsignedGreaterThanOrEqual,
                            this.location,
                        )?,
                    )?;
                    this.when(block, pending, |body| {
                        let one = this.integer(body, 32, 1)?;
                        let previous = append(body, arith::subi(iteration, one, this.location)?)?;
                        this.product_event(body, run, ProductAction::WaitForRows, previous)?;
                        this.product_event(body, run, ProductAction::Release, previous)
                    })?;
                    let more = append(
                        block,
                        arith::cmpi(iteration, run.count, IntegerComparisonPredicate::UnsignedLessThan, this.location)?,
                    )?;
                    this.when(block, more, |body| {
                        this.product_event(body, run, ProductAction::WaitForInput, iteration)?;
                        this.product_event(body, run, ProductAction::Project, iteration)
                    })?;
                    Ok(Vec::new())
                })?;
                Ok(())
            });
        }

        // Start the next projection before waiting for the current rows. The same issuer consumes the previous contents
        // of an intermediate slot before reusing it two iterations later. The last step only adds.
        self.with_participants(block, participants, |this, block| {
            let zero = this.integer(block, 32, 0)?;
            this.product_event(block, run, ProductAction::WaitForInitial, zero)?;
            let end = this.add_offset(block, run.count, 1)?;
            this.product_iterations(block, end, &[], |this, block, iteration, _| {
                let more = append(
                    block,
                    arith::cmpi(iteration, run.count, IntegerComparisonPredicate::UnsignedLessThan, this.location)?,
                )?;
                this.when(block, more, |body| {
                    this.product_event(body, run, ProductAction::WaitForInput, iteration)?;
                    this.product_event(body, run, ProductAction::Project, iteration)
                })?;

                let pending =
                    append(block, arith::cmpi(iteration, zero, IntegerComparisonPredicate::NotEqual, this.location)?)?;
                this.when(block, pending, |body| {
                    this.product_event(body, run, ProductAction::WaitForRows, iteration)?;
                    this.product_event(body, run, ProductAction::Accumulate, iteration)
                })?;

                Ok(Vec::new())
            })?;

            Ok(())
        })
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;

    use pretty_assertions::assert_eq;

    use ryft_core::DataType::{BF16, F32, U32};
    use ryft_core::{ArrayType, DataType};
    use ryft_kernels::{KernelCompiler, KernelDefinition, KernelSchedule};
    use ryft_macros::kernel;
    use ryft_mlir::Context;

    use crate::kernels::gpu::lowering::tests::{
        assert_serializes, double_projection_definition, integer_constant, producer,
    };
    use crate::kernels::gpu::tests::{named_operations, operations, projection_definition};
    use crate::kernels::gpu::{Compiler, Mma, Target};

    use super::*;

    /// Restores a matrix of 128 rows and 32 columns from cells of 8 rows and 8 columns.
    #[kernel(crate = "ryft_kernels", inline)]
    fn cells(row: &Array) -> Array {
        row.reshape([4, 16, 8, 8]).transpose([1, 2, 0, 3]).reshape([128, 32])
    }

    /// Replaces the matrix of every iteration with its product with one tile, which the entry block selects at runtime.
    #[kernel(crate = "ryft_kernels", inline_helpers(cells))]
    fn updated_products(
        #[input(data_type = BF16, rank = 2)] left: &Array,
        #[input(data_type = BF16, rank = 2)] right: &Array,
        #[input(data_type = U32, rank = 1)] left_row: &Array,
        #[input(data_type = U32, rank = 2)] right_rows: &Array,
        #[input(data_type = U32, rank = 1)] iterations: &Array,
        #[inout(data_type = BF16, rank = 2)] matrices: &mut Array,
    ) {
        let left_tiles = left.tiles([1, 4096]).pad(0.0);
        let right_tiles = right.tiles([1, 4096]).pad(0.0);
        let row_tiles = right_rows.tiles([1, 1]).pad(0);
        let inputs = matrices.tiles([1, 16384]).pad(0.0);
        let outputs = matrices.tiles([1, 16384]);
        let count = iterations.load().reshape([]);
        let left_matrix = cells(left_tiles.load([left_row.load().reshape([]), 0u32]));
        let mut index = 0u32;
        #[bound(16)]
        while index < count {
            let row = row_tiles.load([0u32, index]).reshape([]);
            let right_matrix = cells(right_tiles.load([row, 0u32]));
            let factors = inputs.load([index, 0u32]).reshape([128, 128]);
            let product = left_matrix.dot::<f32>(right_matrix.transpose([1, 0]));
            outputs.store([index, 0u32], (((factors as f32) * product) as bf16).reshape([1, 16384]));
            index += 1u32;
        }
    }

    /// Adds products of transposed matrices, whose columns have factors, with tiles that two tables select.
    #[kernel(crate = "ryft_kernels", inline_helpers(cells))]
    fn scaled_sum(
        #[input(data_type = BF16, rank = 2)] matrices: &Array,
        #[input(data_type = F32, rank = 2)] factors: &Array,
        #[input(data_type = BF16, rank = 2)] right: &Array,
        #[input(data_type = U32, rank = 2)] left_rows: &Array,
        #[input(data_type = U32, rank = 2)] right_rows: &Array,
        #[input(data_type = U32, rank = 1)] iterations: &Array,
        #[output(data_type = BF16, shape = [128, 32])] output: &mut Array,
    ) {
        let matrix_tiles = matrices.tiles([1, 16384]).pad(0.0);
        let factor_tiles = factors.tiles([1, 256]).pad(0.0);
        let right_tiles = right.tiles([1, 4096]).pad(0.0);
        let left_row_tiles = left_rows.tiles([1, 1]).pad(0);
        let right_row_tiles = right_rows.tiles([1, 1]).pad(0);
        let count = iterations.load().reshape([]);
        let mut sum = zeros::<f32>([128, 32]);
        let mut index = 0u32;
        #[bound(16)]
        while index < count {
            let left_row = left_row_tiles.load([0u32, index]).reshape([]);
            let right_row = right_row_tiles.load([0u32, index]).reshape([]);
            let matrix =
                matrix_tiles.load([left_row, 0u32]).reshape([2, 128, 64]).transpose([0, 2, 1]).reshape([128, 128]);
            let factor = factor_tiles
                .load([left_row, 0u32])
                .reshape([2, 1, 128])
                .broadcast([2, 64, 128], [0, 1, 2])
                .reshape([128, 128]);
            let right_matrix = cells(right_tiles.load([right_row, 0u32]));
            sum += (((matrix as f32) * factor) as bf16).dot::<f32>(right_matrix);
            index += 1u32;
        }
        output.store(sum as bf16);
    }

    /// Returns the types of `shapes`.
    fn types<const COUNT: usize>(shapes: [(DataType, &[usize]); COUNT]) -> [ArrayType; COUNT] {
        shapes.map(|(data_type, shape)| ArrayType::new_static(data_type, shape.to_vec()))
    }

    /// Checks the tensor memory allocation and returns whether each matrix instruction adds to its previous contents.
    fn accumulating_products(definition: &KernelDefinition, columns: i64) -> Vec<bool> {
        let kernel = definition.verify().unwrap();
        let target = Target::new(10, 0)
            .unwrap()
            .with_threads_per_block(192)
            .unwrap()
            .with_maximum_shared_memory_bytes(227 * 1024)
            .unwrap();
        let options = Options::default().with_mma(Mma::Tmem);
        let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(2).unwrap());
        Compiler.report(&kernel, &target, &options, &schedule).require_applied("product_pipeline").unwrap();
        let context = Context::new();
        let module = Compiler.module(&context, &kernel, &target, &options, &schedule).unwrap();
        assert!(module.verify().unwrap());
        let [allocation] = named_operations(&module, "nvvm.tcgen05.alloc");
        assert_eq!(integer_constant(allocation.operand_value(1).unwrap()), columns);
        let accumulates = operations(&module)
            .into_iter()
            .filter(|operation| {
                operation.name().as_str() == Ok("llvm.call_intrinsic")
                    && operation.string_attribute("intrin").unwrap().string().as_str()
                        == Ok("llvm.nvvm.tcgen05.mma.tensor")
            })
            .map(|operation| integer_constant(operation.operand_value(4).unwrap()) != 0)
            .collect();
        assert_serializes(&module);
        accumulates
    }

    #[test]
    fn test_lowering_product_pipeline_updated_products() {
        let types = types([
            (BF16, &[8, 4096]),
            (BF16, &[8, 4096]),
            (U32, &[1]),
            (U32, &[1, 16]),
            (U32, &[1]),
            (BF16, &[16, 16384]),
        ]);
        let [left, right, left_row, right_rows, iterations, matrices] = &types;
        let definition = updated_products::definition(left, right, left_row, right_rows, iterations, matrices).unwrap();

        // Each iteration updates a different tile. The first instruction overwrites the previous product and the
        // second adds the contribution of the remaining 16 elements.
        assert_eq!(accumulating_products(&definition, 512), [false, true]);
    }

    #[test]
    fn test_lowering_product_pipeline_scaled_sum() {
        let types = types([
            (BF16, &[32, 16384]),
            (F32, &[32, 256]),
            (BF16, &[8, 4096]),
            (U32, &[1, 16]),
            (U32, &[1, 16]),
            (U32, &[1]),
        ]);
        let [matrices, factors, right, left_rows, right_rows, iterations] = &types;
        let definition = scaled_sum::definition(matrices, factors, right, left_rows, right_rows, iterations).unwrap();

        // The 32-column sum and two packed 64-column inputs fit in a single 256-column allocation.
        let products = accumulating_products(&definition, 256);
        assert!(!products.is_empty());
        assert!(products.iter().all(|&accumulates| accumulates));
    }

    #[test]
    fn test_plan_plan_product_pipeline() {
        let definition = projection_definition::<1, 32, 1>(32, 32);
        let kernel = definition.verify().unwrap();
        let target = Target::new(10, 0).unwrap().with_threads_per_block(192).unwrap();
        let options = Options::default().with_mma(Mma::Tmem);
        let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(5).unwrap());

        // Three pairs of input tiles, two aligned scalar slots and eleven barriers.
        let bytes = 3 * 2 * 32 * 32 * 2 + 2 * 16 + 11 * 8;
        let exact = schedule.with_maximum_scratch_bytes(bytes);
        let plan = Plan::new(&kernel, &target, &options, &exact).unwrap();
        assert!(plan.pairs_products());
        assert_eq!(plan.shared_memory.bytes, bytes);
        assert!(plan.pipelines.is_empty());
        assert!(plan.instruction_scratch.is_empty());

        let limited = schedule.with_maximum_scratch_bytes(bytes - 1);
        assert!(matches!(
            Plan::new(&kernel, &target, &options, &limited),
            Err(Error::SharedMemory { required, maximum }) if maximum == bytes - 1 && required > maximum,
        ));
    }

    #[test]
    fn test_plan_plan_product_pipeline_fallback() {
        let target = Target::new(10, 0)
            .unwrap()
            .with_threads_per_block(192)
            .unwrap()
            .with_maximum_shared_memory_bytes(227 * 1024)
            .unwrap();
        let options = Options::default().with_mma(Mma::Tmem);
        let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(3).unwrap());

        // A reduction across rows needs other lanes. A writable input cannot be held as an immutable snapshot.
        let columns = projection_definition::<0, 32, 1>(32, 32);
        let rows = projection_definition::<1, 32, 1>(32, 32);
        let writable = rows.with_parameter_access(0, KernelParameterAccess::ReadWrite).unwrap();
        for (definition, reason) in [
            (columns, "requires exclusive carries and independent rows"),
            (writable, "a read-write parameter can change a staged input"),
        ] {
            let kernel = definition.verify().unwrap();
            let plan = Plan::new(&kernel, &target, &options, &schedule).unwrap();
            assert!(!plan.pairs_products());
            assert_eq!(plan.pipelines.len(), 1);
            assert_eq!(plan.pipeline_stages(), 3);

            let (first, _) = definition
                .body()
                .entry_region_ref()
                .instructions_in_closure()
                .find(|(id, _)| plan.matrix.placement.contains(*id))
                .unwrap();
            assert_eq!(plan.product_fallback, Some((first, reason)));
        }
    }

    #[test]
    fn test_lowering_product_pipeline() {
        let definition = projection_definition::<1, 32, 1>(32, 32);
        let kernel = definition.verify().unwrap();
        let target = Target::new(10, 0).unwrap().with_threads_per_block(192).unwrap();
        let options = Options::default().with_mma(Mma::Tmem);
        let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(2).unwrap());
        let context = Context::new();
        let module = Compiler.module(&context, &kernel, &target, &options, &schedule).unwrap();

        let [launch] = named_operations(&module, "gpu.launch");
        assert_eq!(integer_constant(launch.operand_value(1).unwrap()), 1);
        let [allocation] = named_operations(&module, "nvvm.tcgen05.alloc");
        assert_eq!(integer_constant(allocation.operand_value(1).unwrap()), 128);

        // The copy issuer must acquire the previous use of the slot before fencing its readers.
        let [_, fence] = named_operations(&module, "nvvm.fence.proxy");
        let reuse = fence.parent_block().unwrap().unwrap();
        let mut before = reuse.operations().unwrap().map(Result::unwrap).take_while(|operation| *operation != fence);
        assert!(before.any(|operation| operation.name().as_str() == Ok("nvvm.mbarrier.try_wait.parity")));

        // Start the next projection before adding the preceding update. Only the projection overwrites its tile.
        let mut sequence = Vec::new();
        for operation in operations(&module) {
            match operation.name().as_str().unwrap() {
                "llvm.call_intrinsic"
                    if operation.string_attribute("intrin").unwrap().string().as_str()
                        == Ok("llvm.nvvm.tcgen05.mma.tensor") =>
                {
                    let accumulate = integer_constant(operation.operand_value(4).unwrap()) != 0;
                    sequence.push(if accumulate { "add" } else { "overwrite" });
                }
                "nvvm.tcgen05.commit" => sequence.push("commit"),
                "gpu.barrier" => {
                    assert_eq!(operation.parent_operation().unwrap().unwrap().name().as_str(), Ok("gpu.launch"));
                }
                _ => {}
            }
        }
        assert_eq!(sequence, ["overwrite", "add", "commit", "add", "add", "commit"]);
        assert_serializes(&module);
    }

    #[test]
    fn test_lowering_product_pipeline_two_projections() {
        let definition = double_projection_definition(256, 256);
        let kernel = definition.verify().unwrap();
        let target = Target::new(10, 0)
            .unwrap()
            .with_threads_per_block(192)
            .unwrap()
            .with_maximum_shared_memory_bytes(227 * 1024)
            .unwrap();
        let options = Options::default().with_mma(Mma::Tmem);
        let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(3).unwrap());
        let context = Context::new();
        let module = Compiler.module(&context, &kernel, &target, &options, &schedule).unwrap();

        // The full sum needs 256 columns. Keeping the second invariant in shared memory leaves 128 columns for
        // the first invariant and two slots of 64 columns each for the projections.
        let [launch] = named_operations(&module, "gpu.launch");
        assert_eq!(integer_constant(launch.operand_value(1).unwrap()), 1);
        let [allocation] = named_operations(&module, "nvvm.tcgen05.alloc");
        assert_eq!(integer_constant(allocation.operand_value(1).unwrap()), 512);

        // Charge the packed matrix once alongside three pairs of staged tiles and the transaction barriers.
        let plan = Plan::new(&kernel, &target, &options, &schedule).unwrap();
        let (_, resources) = plan.paired.as_ref().unwrap().resources().next().unwrap();
        assert_eq!(resources.shared_bytes, 128 * 256 * 2 + 3 * 2 * 32 * 256 * 2 + 11 * 8);

        // One completion signal covers both projections. The update reuses the first tile in the other orientation.
        let mut groups = Vec::new();
        let mut issued = [0, 0];
        for operation in operations(&module) {
            match operation.name().as_str().unwrap() {
                "llvm.call_intrinsic" => match operation.string_attribute("intrin").unwrap().string().as_str().unwrap()
                {
                    "llvm.nvvm.tcgen05.mma.tensor" => issued[0] += 1,
                    "llvm.nvvm.tcgen05.mma.shared" => issued[1] += 1,
                    _ => {}
                },
                "nvvm.tcgen05.commit" => {
                    groups.push(issued);
                    issued = [0, 0];
                }
                _ => {}
            }
        }
        assert_eq!(groups, [[16, 16], [2, 0]]);

        // Both projections must read disjoint halves of the same register vector.
        let elements = named_operations::<64>(&module, "llvm.extractelement");
        let row = elements[0].operand_value(0).unwrap();
        let mut columns = elements.map(|element| {
            assert_eq!(element.operand_value(0).unwrap(), row);
            integer_constant(element.operand_value(1).unwrap())
        });
        columns.sort_unstable();
        assert!(columns.into_iter().eq(0..64));
        assert_serializes(&module);
    }

    #[test]
    fn test_lowering_product_pipeline_chain() {
        // Override just the first window. The second can reuse its ring with fewer slots.
        let (call, body, _) = projection_definition::<1, 64, 2>(32, 32).into_parts();
        let mut stages = NonZeroUsize::new(3);
        let body = body
            .map_operations(|operation| {
                if let KernelOperation::Portable(ArrayIrOperation::While(loop_operation)) = operation
                    && let Some(stages) = stages.take()
                {
                    return Ok(KernelOperation::Portable(ArrayIrOperation::While(
                        loop_operation.with_pipeline_stages(stages),
                    )));
                }
                Ok(operation.clone())
            })
            .unwrap();
        let definition = KernelDefinition::new(call, body).unwrap();
        let kernel = definition.verify().unwrap();
        let target = Target::new(10, 0).unwrap().with_threads_per_block(192).unwrap();
        let options = Options::default().with_mma(Mma::Tmem);
        let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(2).unwrap());
        let plan = Plan::new(&kernel, &target, &options, &schedule).unwrap();
        let windows = plan
            .paired
            .as_ref()
            .unwrap()
            .resources()
            .map(|(_, usage)| (usage.stages, usage.columns))
            .collect::<Vec<_>>();
        assert_eq!(windows, [(3, 256), (2, 256)]);

        let context = Context::new();
        let module = Compiler.module(&context, &kernel, &target, &options, &schedule).unwrap();

        // Both windows update the same resident sum. Pass the first loop's final scale directly to the second.
        let [allocation] = named_operations(&module, "nvvm.tcgen05.alloc");
        assert_eq!(integer_constant(allocation.operand_value(1).unwrap()), 256);
        let operations = operations(&module);
        let loops = operations
            .iter()
            .filter(|operation| operation.name().as_str() == Ok("scf.for") && operation.result_count() == 1)
            .collect::<Vec<_>>();
        let [first, second] = loops.as_slice() else { panic!("expected one row loop per window") };
        let rows = first.parent_operation().unwrap().unwrap();
        assert_eq!(rows.name().as_str(), Ok("scf.if"));
        assert_eq!(second.operand_value(3).unwrap(), rows.result(0).unwrap().as_ref());

        // Each warp must rescale even when the only factor different from one is a NaN.
        for multiply in named_operations::<2>(&module, "arith.mulf") {
            let branch = multiply.parent_operation().unwrap().unwrap();
            assert_eq!(branch.name().as_str(), Ok("scf.if"));
            let vote = producer(branch.operand_value(0).unwrap());
            assert_eq!(vote.string_attribute("intrin").unwrap().string().as_str(), Ok("llvm.nvvm.vote.any.sync"));
            let changed = producer(vote.operand_value(1).unwrap());
            assert_eq!(changed.name().as_str(), Ok("arith.cmpf"));
            assert_eq!(
                changed.integer_attribute("predicate").unwrap().signless_value(),
                FloatingPointComparisonPredicate::NotEqual as i64,
            );
            let factor = producer(multiply.operand_value(1).unwrap());
            assert_eq!(changed.operand_value(0).unwrap(), factor.operand_value(0).unwrap());
            let one = producer(changed.operand_value(1).unwrap());
            assert_eq!(integer_constant(one.operand_value(0).unwrap()), i64::from(1.0f32.to_bits()));
        }

        assert_serializes(&module);
    }
}
