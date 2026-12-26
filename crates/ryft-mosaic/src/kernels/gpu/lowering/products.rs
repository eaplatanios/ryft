//! Plans and emits the product pipeline, which overlaps the copies, matrix products and row arithmetic of a loop in one
//! block of 192 threads.
//!
//! In the full form of such a loop, one or two *projections* multiply invariant left-hand side inputs by tiles that
//! change in every iteration. The kernel then turns each row of the projections into a row of the left-hand side input
//! of the *update*, a product that accumulates into a running *sum*. The projections of one iteration do not depend on
//! the update of the previous one, so the compiler gives each kind of work to its own warps and runs them concurrently:
//!
//!   - The **copy warp** stages the tiles of future iterations in a shared memory ring. Only its first thread, the copy
//!     issuer, does any work.
//!   - The **matrix warp** issues the projections and the update. Only its first thread, the tensor issuer, does any
//!     work, except that the whole warp packs the inputs of block-scaled products.
//!   - Each of the 128 **computation threads** owns one row. It reads its row of the projections, computes its row of
//!     the update input and keeps any row state for the next iteration in registers.
//!
//! The sum, the invariant input of the first projection and two alternating *intermediate slots* occupy disjoint
//! columns of one tensor memory allocation. An intermediate slot holds the projections of one iteration until the
//! computation threads overwrite them with the update input. [`Pair`] describes these columns.
//!
//! Two shorter forms use the same machinery. A loop without a projection computes the update input from staged tiles. A
//! loop without an update carries row values or stores the transformed rows directly in global memory.
//!
//! # Planning and Emission
//!
//! During planning, [`Plan::plan_product_pipeline`] looks for a [`ProductPipeline`] and replaces the ordinary storage
//! of the kernel if it finds one. During emission, the entry region runs the instructions selected by
//! [`ProductPipeline::setup`] and hands the rest of the kernel to [`Lowering::product_pipeline`]. Only immutable setup
//! can move ahead of the loops. Other modules supply the parts of the pipeline:
//!
//!   - [`Pair`] recognizes the products of a loop and assigns their tensor memory columns.
//!   - [`Pipeline`] proves that every tile can run ahead and lays out one ring slot.
//!   - [`Rows`] checks and emits the arithmetic of one row.
//!   - [`ScaledProducts`] packs the inputs of block-scaled products.
//!   - [`Initializer`] and [`Epilogue`] supply the values before the first loop and the stores after the last one.
//!
//! A kernel can chain several loops that update the same sum if each intermediate value has a single consumer. Each
//! loop drains before the next loop takes ownership of its slots and barriers.
//!
//! # Timeline
//!
//! The diagram shows the steady state with three ring slots. Time advances to the right and the widths are not to
//! scale. In step `n` the matrix warp issues the projections of iteration `n` followed by the update of iteration
//! `n-1`. The computation threads work on `rows n` while the tensor cores run `update n-1`. They then publish the input
//! of `update n` while the tensor cores run `project n+1`.
//!
//! ```text
//!               step n                    step n+1                  step n+2
//!             ┌─────────────┐           ┌─────────────┐           ┌─────────────┐
//! copy warp   │ copy n+1    │           │ copy n+2    │           │ copy n+3    │
//!             └─────────────┘           └─────────────┘           └─────────────┘
//!             ┌─────────────┬───────────┬─────────────┬───────────┬─────────────┬───────────┐
//! matrix warp │ project n   │ update n-1│ project n+1 │ update n  │ project n+2 │ update n+1│
//!             └─────────────┴───────────┴─────────────┴───────────┴─────────────┴───────────┘
//!             ┌─────────────┬───────────┬─────────────┬───────────┬─────────────┬───────────┐
//! compute     │ publish n-1 │ rows n    │ publish n   │ rows n+1  │ publish n+1 │ rows n+2  │
//!             └─────────────┴───────────┴─────────────┴───────────┴─────────────┴───────────┘
//! ```
//!
//! The participants synchronize through completion barriers in shared memory. The table lists who signals each
//! [`ProductBarrier`] and which [`ProductAction`] waits for it. Here `S` is the number of ring slots, and the second
//! column gives the number of physical barriers that successive iterations use in turn. Each of the four computation
//! warps signals `Initial` and `Rows` once. Block-scaled products add [barriers](ScaledProducts::barriers) for the
//! copies of their scales.
//!
//!   | Barrier      | Slots | Signaled when              | Acquired by                       | Action              |
//!   | ------------ | ----- | -------------------------- | --------------------------------- | ------------------- |
//!   | `Initial`    | 1     | Warps wrote initial values | Matrix warp, before step zero     | `WaitForInitial`    |
//!   | `Input`      | `S`   | `copy n` finished          | Matrix warp, `project n`          | `WaitForInput`      |
//!   | `Input`      | `S`   | `copy n` finished          | Computation warps, `rows n`       | `WaitForData`       |
//!   | `Projection` | 2     | `project n` finished       | Computation warps, `rows n`       | `WaitForProjection` |
//!   | `Rows`       | 2     | Warps finished `publish n` | Matrix warp, `update n`           | `WaitForRows`       |
//!   | `Release`    | `S`   | `update n` finished        | Copy issuer, `copy n+S`           | `WaitForReuse`      |
//!   | `Release`    | `S`   | `update n` finished        | Computation warps, `publish n+1`  | `WaitForPrevious`   |
//!   | `Release`    | `S`   | The last update finished   | Computation warps, after the loop | `Drain`             |
//!
//! **Warmup.** The copy issuer fills the first `S` slots without waiting. The computation warps write the initial
//! contents of tensor memory and signal `Initial`. Step zero of the matrix warp only issues projections because no rows
//! exist yet.
//!
//! **Drain.** The matrix warp runs one step more than the loop has iterations. That last step only issues the update of
//! the last iteration, so it does not read past the input range. The computation warps wait for that update before they
//! read the sum.
//!
//! The other forms of the loop change the steps of the matrix warp as follows:
//!
//!   - With two projections, two ring slots and a sum split across blocks, each step issues the update first. See
//!     [`ProductLoop::update_first`].
//!   - Without a projection, step `n` waits for `copy n` and `publish n` and then issues `update n`. There is no extra
//!     step.
//!   - Without an update, step `n` first waits for the rows of iteration `n-2` and signals `Release` for them. It then
//!     issues `project n`, overwriting the same intermediate slot. Two extra steps release the last two iterations.
//!
//! [`ProductSynchronization`] records each wait and signal during emission and simulates the resulting protocol before
//! the loop releases its storage.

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

/// The schedule of a whole kernel whose loops all run as product pipelines. It covers a chain of one or more loops that
/// share an invariant input, a running sum and the same tensor memory layout, together with the values that enter the
/// chain and the stores that follow it.
///
/// [`Plan::plan_product_pipeline`] builds the only instance and keeps it in the plan. Emission reads it in
/// [`Lowering::product_pipeline`].
pub(super) struct ProductPipeline {
    /// One flag per entry instruction. Only marked instructions run before the pipeline to supply captures and bounds.
    /// The pipeline itself replaces all others.
    setup: Vec<bool>,

    /// Invariant left-hand side input of the first projection, loaded into tensor memory once for all loops. `None` if
    /// the loops have no projection or if the projections are block-scaled, because [`ScaledProducts`] packs their
    /// inputs in shared memory.
    input: Option<Initializer>,

    /// Entry reference to the parameter that supplies the invariant input of the second projection. The computation
    /// threads pack it in shared memory once. `None` without a second projection or with block-scaled products.
    additional: Option<AtomId>,

    /// Initial sum, if the loops have an update. The final stores read it back when every loop is empty.
    sum: Option<Initializer>,

    /// Initial row scalars in the carry order of the first loop.
    initial: Vec<Initializer>,

    /// Loops in execution order, with at least one element. Each loop drains before the next one reuses its shared
    /// storage.
    loops: Vec<ProductLoop>,

    /// One tensor map for each strided matrix parameter, shared across all iterations and loops.
    matrices: Vec<MatrixCopy>,

    /// Stores that consume the final sum, the final row scalars and the final value of the induction variable.
    epilogue: Epilogue,
}

impl ProductPipeline {
    /// Plans the entire chain without committing any storage. Returns `None` if a loop cannot use the schedule or share
    /// the layout, or if a reader outside the chain needs an intermediate value.
    ///
    /// The kernel must meet all of the following requirements. A quoted text is the reason that this function records
    /// in [`Plan::product_fallback`] when a loop fails that group of requirements. The other fields of `plan` do not
    /// change.
    ///
    ///   - **Entry region.** It has no outputs and no ordered assertions, and all grid axes are parallel.
    ///   - **Products.** Every loop of the entry region has one or two projections, an update or both, as recognized by
    ///     [`MatrixPlan::pair`](crate::kernels::gpu::lowering::MatrixPlan::pair). A loop with block-scaled products
    ///     must be the only loop.
    ///   - **Stored parameters**, "a read-write parameter can change a staged input". Nothing else in the entry region
    ///     uses a parameter that the loop stores, and the loop stores every read-write parameter.
    ///   - **Copies**, "requires a bounded loop with aligned bulk copies or complete matrix windows". The loop has at
    ///     least two stages and a static bound of two or more iterations. [`plan_product_loop`] accepts every tile load
    ///     and tile store of its body. The right-hand side inputs of the products come directly from the loaded tiles.
    ///     Loops that copy a matrix from the same parameter use the same tile shape. If the sum spans several blocks,
    ///     the loop stores no tiles.
    ///   - **Loop state**, "requires exclusive carries and independent rows". Apart from the counter, the sum and the
    ///     invariant inputs, the state holds unchanged scalars, references and dimensions, or arrays of shape `[128]`
    ///     or `[128, 1]` with one scalar per row. An unchanged row array needs an [`Initializer`].
    ///   - **Chain**, with the same reason. Every loop uses the same invariant inputs, projection width and number of
    ///     blocks per sum. Each loop takes the sum and the row state from the previous one in the same order and is
    ///     their only consumer.
    ///   - **Rows**, with the same reason. [`Rows::new`] can compute each row from the same row of the projections, the
    ///     staged tiles and the row state.
    ///   - **Work**, "unrolling the row operations exceeds the work limit". The unrolled row operations of all loops
    ///     stay within the default [`Options::maximum_instructions`].
    ///   - **Before and after**, "requires compatible loops, initial values and final stores". Each value that enters
    ///     the first loop has an [`Initializer`], and a sum that spans several blocks starts at zero. The second
    ///     invariant input is a complete parameter window. The instructions after the last loop form an [`Epilogue`].
    ///     Every other entry instruction is read-only, contains no regions, produces arrays with a single element and
    ///     does not read a value that the pipeline keeps in registers or tensor memory.
    ///
    /// # Parameters
    ///
    ///   - `plan`: Plan that supplies the placement of the products and receives the fallback reason.
    ///   - `kernel`: Kernel to match.
    ///   - `requested`: Number of ring slots for each loop without its own
    ///     [stage count](ryft_core::WhileOperation::pipeline_stages).
    ///   - `minimum_groups`: Smallest number of blocks that share the output columns of the sum. One requests a single
    ///     block, but a sum that does not fit in tensor memory still uses more.
    fn new<Extension: KernelExtension + Into<GpuOperation>>(
        plan: &mut Plan,
        kernel: &VerifiedKernel<'_, Extension>,
        requested: usize,
        minimum_groups: usize,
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
            let mut pair = plan.matrix.pair(kernel, id)?;
            while pair.groups() < minimum_groups {
                pair.partition(&plan.matrix)?;
            }

            let leader = pair.leader();
            if let Some(first) = loops.first()
                && (first.scaled.is_some() || pair.scaled())
            {
                return None;
            }

            // Each destination belongs to this loop alone. Another capture could move a read before the update,
            // and the final stores may assign its elements to different computation threads.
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
            let mut copies = plan_product_loop(kernel, id, stages, &starts, &swizzled)?;

            // Every block computes the complete projections, so a tile that a projection reads must keep its full
            // contraction. A tile that only the update reads can shrink to this block's output columns.
            let mut shared_update = false;
            if pair.groups() > 1 {
                let source = plan.matrix.product_tile(pair.update()?)?.source();
                let load = copies.loads().iter().find(|load| load.output() == source)?;
                if !copies.stores().is_empty()
                    || load.matrix()?.shape() != [pair.width(), pair.groups() * pair.channels()]
                    || plan.parallel_count > i32::MAX as usize / pair.groups()
                {
                    return None;
                }

                shared_update = swizzled.iter().filter(|&&tile| tile == source).count() > 1;
                if !shared_update {
                    copies.partition_matrix(source, pair.channels())?;
                }
            }

            for matrix in copies.loads().iter().filter_map(|load| load.matrix()) {
                if let Some(existing) = matrices.iter().find(|copy| copy.input() == matrix.input()) {
                    if *existing != matrix {
                        return None;
                    }
                } else {
                    matrices.push(matrix);
                }
            }

            // The loops over iterations use signed 32-bit counters. The tensor issuer can take two extra steps to
            // release the last slots, so leave room for them.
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

            // All mutable positions except the induction variable and the resident sum must hold one scalar per row.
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
            let layout = (input, additional, previous.is_some(), pair.width(), pair.groups());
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
            if scaled.as_ref().is_some_and(ScaledProducts::has_update)
                && let Some(codes) = left
            {
                let quantize = program.producer(ValueId::new(body.id(), codes)).ok()??;
                left = Some(body.instructions()[quantize.index()].inputs()[0]);
            }

            // Only the tensor cores can read a swizzled input. Row computations need ordinary element order.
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
            loops.push(ProductLoop { id, pair, scaled, copies, shared_update, carries, row_inputs, rows });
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
            Some(atom) => {
                let mut initial = initialize(atom)?;
                if last.pair.groups() > 1 {
                    initial.partition_sum(last.pair.channels())?;
                }
                Some(initial)
            }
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

    /// Returns whether the ordinary lowering must emit the entry instruction at `index` before the first loop. The
    /// pipeline replaces every other entry instruction.
    pub(super) fn setup(&self, index: usize) -> bool {
        self.setup[index]
    }

    /// Returns one transfer for each parameter that the copy issuer reads as a swizzled matrix. The host entry point
    /// builds one TMA descriptor for each of them, and all loops share it.
    pub(super) fn matrices(&self) -> &[MatrixCopy] {
        &self.matrices
    }

    /// Returns the largest number of copy slots used by any loop in the chain.
    pub(super) fn stages(&self) -> usize {
        self.loops.iter().map(|step| step.copies.stages()).max().unwrap()
    }

    /// Returns the resources of each loop in the chain for the compiler report, keyed by the loop's body region. The
    /// shared bytes cover the copy ring, the barriers and the packed invariant inputs before alignment. Loops that
    /// share this storage each report it in full.
    pub(super) fn resources(&self) -> impl Iterator<Item = (RegionId, LoopResources)> {
        self.loops.iter().map(|step| {
            let usage = LoopResources {
                stages: step.copies.stages(),
                shared_bytes: step.bytes()
                    + step.shared_elements().iter().sum::<usize>() * (step.pair.data_type().bit_width() / 8),
                columns: step.pair.columns(),
            };
            (step.pair.leader().region(), usage)
        })
    }

    /// Returns the products of the loop that contains the matrix instruction `id`, or `None` if `id` is not one of the
    /// projections or updates of this pipeline.
    pub(super) fn pair(&self, id: InstructionId) -> Option<Pair> {
        self.loops
            .iter()
            .map(|step| step.pair)
            .find(|pair| [pair.first(), pair.additional(), pair.update()].contains(&Some(id)))
    }

    /// Lays out shared memory for the whole kernel without committing the layout to the plan.
    ///
    /// On entry, `storage` holds the arrays of the setup instructions. This function appends an entry for each physical
    /// [`slot`] that emission looks up by name. The copy ring and its barriers form one final byte buffer without an
    /// entry in `storage`. All loops use this buffer in turn, so it has the size of the largest one. With `S` ring
    /// slots the layout is as follows.
    ///
    /// ```text
    /// ┌──────────────┬────────────┬─────────────┬─────────────┬─────────────┬──────────┐
    /// │ setup        │ `slot(0)`  │ `slot(1)`   │ `slot(2)`   │ copy ring   │ barriers │
    /// │ values       │ allocation │ second      │ suffix of   │ S slots     │ 5 + 2 S  │
    /// │              │ address    │ invariant   │ the first   │             │          │
    /// └──────────────┴────────────┴─────────────┴─────────────┴─────────────┴──────────┘
    /// ```
    ///
    /// The allocation address is the 32-bit address that the tensor memory allocator returns. The two packed inputs are
    /// present only when [`ProductLoop::shared_elements`] gives them a non-zero size. With block-scaled products the
    /// final buffer continues with the packed inputs of [`ScaledProducts`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::SharedMemory`] if the layout needs more than `maximum` bytes.
    fn shared_memory(&self, storage: &mut Vec<(ValueId, ArrayType)>, maximum: usize) -> Result<SharedMemory, Error> {
        storage.push((slot(0), ArrayType::scalar(DataType::U32)));
        let mut buffers = storage.iter().map(|(_, array)| (array.clone(), 16)).collect::<Vec<_>>();

        // The packed inputs stay live across every rotation of the ring.
        let first = &self.loops[0];
        for (index, elements) in first.shared_elements().into_iter().enumerate() {
            if elements != 0 {
                let array = ArrayType::new_static(first.pair.data_type(), [elements]);
                storage.push((slot(index + 1), array.clone()));
                buffers.push((array, 256));
            }
        }

        let alignment = if !self.matrices.is_empty() {
            MATRIX_ALIGNMENT
        } else if first.scaled.is_some() {
            256
        } else {
            16
        };
        let bytes = self.loops.iter().map(ProductLoop::bytes).max().unwrap();
        buffers.push((ArrayType::new_static(DataType::U8, [bytes]), alignment));
        SharedMemory::new(buffers, maximum)
    }
}

/// One loop of a [`ProductPipeline`], with its own tile shapes, number of iterations, ring depth and row computations.
///
/// The copy ring of the loop has one slot per stage, and iteration `i` uses slot `i % stages`. A slot holds all tiles
/// of one iteration in the order of [`Pipeline::loads`], followed by one 32-bit word per index table entry. The loop's
/// barrier arrays follow the ring. The two intermediate slots in tensor memory alternate independently of the ring
/// depth, so iteration `i` always uses intermediate slot `i % 2`.
struct ProductLoop {
    /// Entry instruction that owns the condition and body regions.
    id: InstructionId,

    /// Matrix instructions and their disjoint tensor memory columns.
    pair: Pair,

    /// Shared matrices and scale groups for block-scaled products, or `None` for ordinary products.
    scaled: Option<ScaledProducts>,

    /// Input transfers and the counter range over which they can be issued.
    copies: Pipeline,

    /// Whether the update reads this block's columns out of a complete tile that a projection also reads. If not, the
    /// copy issuer transfers only those columns, or the sum has a single block. In both cases the update reads its
    /// whole tile.
    shared_update: bool,

    /// Loop state positions occupied by row scalars that change in each iteration, excluding the sum and counter.
    carries: Vec<usize>,

    /// Loop state position and value of each read-only array that supplies one scalar per row for every iteration of
    /// this loop.
    row_inputs: Vec<(usize, Initializer)>,

    /// Register layout and computations for one row between the projections and the update.
    rows: Rows,
}

impl ProductLoop {
    /// Returns whether each step of the matrix warp issues the update of the previous iteration before the projections
    /// of the current one. This holds for loops with two ring slots, two projections and a sum split across blocks.
    ///
    /// With only two slots, the copy issuer cannot stage the tiles of iteration `n` until the update of iteration `n-2`
    /// completes. Accumulating first can release the old input before the next projection needs it. The computation
    /// threads wait for the staged tiles first and for the projections second, so they can read independent inputs
    /// while the two projections run.
    ///
    /// ```text
    ///                 step n                      step n+1
    /// default       │ project n   │ update n-1  │ project n+1 │ update n    │
    /// update first  │ update n-1  │ project n   │ update n    │ project n+1 │
    /// ```
    fn update_first(&self) -> bool {
        self.copies.stages() == 2 && self.pair.additional().is_some() && self.pair.groups() > 1
    }

    /// Returns the number of elements in the two invariant inputs packed in shared memory. The first entry is the
    /// complete input of the second projection. The second entry is the suffix of the first projection's input that
    /// does not fit in tensor memory, or zero if all of it fits. Both are zero without a second projection and for
    /// block-scaled products, because [`ScaledProducts`] reserves its own space.
    fn shared_elements(&self) -> [usize; 2] {
        if self.scaled.is_none() && self.pair.additional().is_some() {
            [128 * self.pair.contraction(), 128 * self.pair.shared_suffix()]
        } else {
            [0, 0]
        }
    }

    /// Returns the shared bytes occupied by all input slots, including index table entries and alignment padding. This
    /// is also the offset of the first barrier from the start of the ring.
    fn ring_bytes(&self) -> usize {
        let stride = self.copies.slot_bytes();
        if self.scaled.is_some() {
            return stride * self.copies.stages();
        }

        // No slot follows the final one, so it only needs to align the barriers after it to eight bytes.
        stride * (self.copies.stages() - 1) + self.copies.payload_bytes().next_multiple_of(8)
    }

    /// Returns the size in bytes of the copy ring and the barrier arrays that follow it. For block-scaled products this
    /// also covers the packed inputs after the barriers.
    fn bytes(&self) -> usize {
        match &self.scaled {
            Some(scaled) => scaled.bytes(),
            None => self.ring_bytes() + ProductBarrier::count(self.copies.stages()) * 8,
        }
    }
}

impl Plan {
    /// Replaces the ordinary schedule with a product pipeline and returns `true`, or returns `false` if the kernel does
    /// not qualify. [`ProductPipeline::new`] lists the requirements.
    ///
    /// The first attempt keeps the complete sum in one block, unless the sum is too wide for tensor memory. If the
    /// layout does not fit in shared memory, each further attempt doubles the number of blocks that own disjoint output
    /// columns of the sum, as long as that can shrink a transfer or the suffix of the first invariant input. All blocks
    /// repeat the projections.
    ///
    /// On success, this function replaces the storage, the shared memory layout, the instruction scratch and the copy
    /// pipelines of the ordinary plan. It also records how each tile load runs ahead and multiplies the number of
    /// parallel programs by the number of blocks per sum.
    ///
    /// The whole chain, including the live captures and the final stores, has to use the same allocation. Otherwise the
    /// ordinary plan stays intact, and only [`Plan::product_fallback`] changes. It names the first product of the loop
    /// that failed and the reason. The compiler report appends the reason to the description of that product, and
    /// [`Plan::new`] adds it to the error for a product that has no ordinary lowering. A loop whose products do not
    /// match at all leaves no reason of its own.
    ///
    /// # Parameters
    ///
    ///   - `kernel`: Kernel that the ordinary planning steps have already placed.
    ///   - `stages`: Number of ring slots for each loop without its own stage count.
    ///   - `maximum`: Largest number of shared memory bytes that the block may use.
    pub(super) fn plan_product_pipeline<Extension: KernelExtension + Into<GpuOperation>>(
        &mut self,
        kernel: &VerifiedKernel<'_, Extension>,
        stages: usize,
        maximum: usize,
    ) -> Result<bool, Error> {
        let entry = kernel.definition().body().entry_region_ref();
        let mut minimum_groups = 1;
        let mut storage = Vec::new();
        let (products, layout) = loop {
            let Some(mut products) = ProductPipeline::new(self, kernel, stages, minimum_groups) else {
                return Ok(false);
            };
            let pair = products.loops[0].pair;
            if self.tma_copies.len() + products.matrices.len() > descriptor_capacity(self.buffer_types.len()) {
                self.product_fallback =
                    Some((pair.leader(), "the matrix descriptors exceed the kernel parameter limit"));
                return Ok(false);
            }

            // Tensor memory may only have room for a prefix of the first invariant input. Only a complete parameter can
            // supply the suffix separately. For any other source, retry with a smaller sum, which may leave enough
            // columns for the entire input.
            minimum_groups = 2 * pair.groups();
            if pair.shared_suffix() > 0 {
                let input = products.input.as_mut().unwrap();
                if input.keep_prefix(2 * pair.invariant_columns()).is_none() {
                    continue;
                }
            }

            storage.clear();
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

            match products.shared_memory(&mut storage, maximum) {
                Ok(layout) => break (products, layout),
                Err(Error::SharedMemory { .. }) => {
                    self.product_fallback =
                        Some((pair.leader(), "the complete copy ring exceeds the shared memory budget"));

                    // Only a dedicated transfer or the shared suffix can shrink with the next partition.
                    if !pair.can_partition(&self.matrix)
                        || pair.shared_suffix() == 0 && products.loops.iter().all(|step| step.shared_update)
                    {
                        return Ok(false);
                    }
                }
                Err(error) => return Err(error),
            }
        };

        let pair = products.loops[0].pair;
        if pair.groups() > 1 {
            self.parallel_count *= pair.groups();
            self.channel_groups = Some((pair.groups(), pair.channels()));
        }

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

/// Emission state of one [`ProductLoop`]. It holds the addresses and loop bounds that the copy issuer, the matrix warp
/// and the computation threads share. All values are available in every thread of the block.
///
/// Iterations start at zero for slot selection, even when the source induction variable starts elsewhere.
struct ProductRun<'o, 'c, 't> {
    /// Kernel plan that maps the matrix instructions to their input tile layouts.
    plan: &'o Plan,

    /// Loop whose copy, matrix and computation instructions are being emitted.
    step: &'o ProductLoop,

    /// Entry values indexed by loop input position, with each captured array already read into a uniform scalar.
    /// Positions of resident matrices and row state hold `None` because those values are supplied separately.
    captures: Vec<Option<Lowered<'c, 't>>>,

    /// Shared memory descriptor of the suffix of the first invariant input, when only its prefix fits in tensor memory.
    suffix: Option<KernelValue<'c, 't>>,

    /// Shared memory descriptor of the invariant input of the second projection.
    additional: Option<KernelValue<'c, 't>>,

    /// Initial value of the source induction variable, added to each iteration ordinal.
    start: KernelValue<'c, 't>,

    /// Number of iterations as a 32-bit integer, after clipping the static range to the runtime limit. It can be zero.
    count: KernelValue<'c, 't>,

    /// Tensor memory address of the first column of the allocation that all loops share. The sum starts there.
    tensor: KernelValue<'c, 't>,

    /// Shared memory byte address of the first copy slot.
    shared: KernelValue<'c, 't>,

    /// Shared memory byte address of the first barrier after the copy ring.
    barriers: KernelValue<'c, 't>,

    /// Synchronization sites recorded during emission. The compiler simulates them before it emits the end of the loop.
    synchronization: ProductSynchronization,
}

impl<'c, 't> Lowering<'c, 't> {
    /// Emits all loops of `pipeline` and the final stores. Every thread of the block runs the emitted code, which then
    /// branches by role.
    ///
    /// The emitted code runs in the following order:
    ///
    ///   1. The block allocates one range of tensor memory columns, and the computation threads pack the invariant
    ///      inputs that stay in shared memory.
    ///   2. For each loop, the block reads the captured scalars and clips the loop bounds, and the copy issuer
    ///      initializes the barriers. The copy issuer, the matrix warp and the computation threads then run their own
    ///      loops concurrently. Before the first loop, the computation threads also write the initial contents of
    ///      tensor memory. After the last loop, they run the [`Epilogue`].
    ///   3. After each loop, a block barrier waits for all three roles and the copy issuer invalidates the barriers.
    ///      The next loop can then reuse the same storage, including after a loop whose runtime limit was zero.
    ///   4. The block releases the tensor memory columns.
    ///
    /// The caller must have emitted the [setup instructions](ProductPipeline::setup).
    ///
    /// # Parameters
    ///
    ///   - `block`: Block that receives the operations.
    ///   - `plan`: Plan that owns `pipeline`.
    ///   - `pipeline`: Chain of loops to emit.
    ///   - `entry`: Entry region of the kernel.
    ///   - `values`: Entry values indexed by atom. Values that the pipeline supplies itself are `None`.
    ///
    /// # Errors
    ///
    /// Returns an error if the tensor memory columns of a loop overlap or if the simulated protocol of a loop is
    /// invalid.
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
        let pair = pipeline.loops[0].pair;
        let columns = pair.columns();
        let tensor = self.tmem_allocate_columns(block, address, columns)?;
        let ring = self.pipeline_barriers.unwrap();
        let shared = append(block, memref::extract_aligned_pointer_as_index(ring, location)?)?;
        let word = self.mlir_context.signless_integer_type(32);
        let shared = append(block, arith::index_castui(shared, word, location)?)?;
        let lane = self.tmem_lane(block, tensor)?;
        let suffix = if pair.shared_suffix() > 0 {
            let input = pipeline.input.as_ref().unwrap().parameter().unwrap();
            let source = values[input.index()].as_ref().unwrap().reference();
            let starts = [self.index(block, 0)?, self.index(block, 2 * pair.invariant_columns())?];
            let window = self.window(block, source, &starts, &[128, pair.shared_suffix()])?;
            Some(self.tmem_product_input(block, &window, self.storage[&slot(2)].memref())?)
        } else {
            None
        };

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
                suffix,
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
                    this.store_outputs(block, lane, Some(pair.channels()), &pipeline.epilogue, &updated, values)?;
                    updated.clear();
                }

                Ok(updated)
            })?;

            run.synchronization.simulate()?;

            self.product_barriers(block, &run, false)?;
        }

        self.tmem_release_columns(block, tensor, columns)
    }

    /// Runs the operations built by `emit` on the 128 computation threads and returns the values from `emit`. Each
    /// computation thread gets its own row state. The threads of the other two warps get undefined values, which they
    /// never read.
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

    /// Initializes or invalidates all barriers of one loop, including those for the scale copies of block-scaled
    /// products. The copy issuer accesses the barriers and the whole block joins the surrounding block barrier.
    ///
    /// With `initialize` set, the copy issuer sets the arrival count of each barrier. A block barrier then publishes
    /// the barriers, along with the inputs that the computation threads packed in shared memory. Otherwise, a block
    /// barrier first waits until all participants have finished the loop, and the copy issuer then invalidates the
    /// barriers.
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

    /// Returns the address `base + (iteration % slots) * stride` of the slot for `iteration`. This function serves the
    /// copy ring, the barrier arrays, the intermediate slots in tensor memory and the packed inputs of block-scaled
    /// products.
    ///
    /// An issuer and all its readers must pass the same iteration. The *generation* of a slot counts its reuses and
    /// equals `iteration / slots`. A wait derives the parity of its barrier from the generation, so a reader cannot
    /// mistake the previous use of a slot for the current one.
    ///
    /// # Parameters
    ///
    ///   - `block`: Block that receives the operations.
    ///   - `base`: 32-bit address of the first slot.
    ///   - `iteration`: Zero-based iteration as a 32-bit integer.
    ///   - `slots`: Number of slots.
    ///   - `stride`: Distance between consecutive slots, in bytes for shared memory or in columns for tensor memory.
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

    /// Runs the operations built by `emit` only on the tensor issuer. The matrix warp uses it for block-scaled
    /// products. All its threads pack the inputs, but only the tensor issuer issues the products and signals
    /// completion.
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

    /// Commits all outstanding matrix products or scale copies of the calling thread to `barrier`, which receives one
    /// arrival when they complete. The thread that issued them must run the emitted operation. `barrier` is a pointer
    /// to a completion barrier in shared memory.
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

    /// Emits one synchronization site of the protocol and records it in the [`ProductSynchronization`] of `run`. The
    /// participants that `action` names must run the emitted code.
    ///
    /// Depending on `action`, the code issues the copies of one iteration, issues and commits the projections or the
    /// update, signals that rows are published or an input slot is free, or waits for one of these signals. The
    /// barrier, the slots and the generation all follow from `action` and `step`. The simulation uses the same
    /// [`ProductAction::barrier`] and [`ProductAction::distance`] functions, so it checks the slots that the device
    /// uses.
    ///
    /// # Parameters
    ///
    ///   - `block`: Block that receives the operations.
    ///   - `run`: Loop that the site belongs to.
    ///   - `action`: Site to emit.
    ///   - `step`: Current step of the calling role's own loop. The site accesses the iteration `step - distance`, so
    ///     the caller must not run it in the first `distance` steps.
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
                if let Some(scaled) = &run.step.scaled
                    && (project || scaled.has_update())
                {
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
                    let data_type = run.plan.matrix.product_data_type(id);
                    let mut right = self.add_offset(block, slot, copies.load_offset(layout.source()).unwrap())?;

                    // The update reads this block's output columns from a tile that the projections read in full. Each
                    // complete swizzle group stores all rows consecutively, so these columns form one contiguous
                    // interval. Shift only the update descriptor.
                    if !project && run.step.shared_update {
                        let bytes = self.index(block, layout.contraction() * data_type.bit_width() / 8)?;
                        let offset = append(block, arith::muli(self.first_channel.unwrap(), bytes, self.location)?)?;
                        let offset = append(block, arith::index_castui(offset, right.r#type()?, self.location)?)?;
                        right = append(block, arith::addi(right, offset, self.location)?)?;
                    }

                    self.tmem_product(block, left, right, output, layout, width, [data_type; 2], !project)
                };

                let pointer_type = self.mlir_context.llvm_pointer_type(6)?;
                let tensor = append(block, llvm::inttoptr(left, pointer_type, self.location)?)?;
                let input = match run.suffix {
                    Some(shared) if project => {
                        ProductInput::Split { tensor, shared, columns: pair.invariant_columns() }
                    }
                    _ => ProductInput::Tensor(tensor),
                };
                let submit = |block: &mut DetachedBlock<'c, 't>| {
                    issue(block, id, input, output)?;
                    if project && let Some(id) = pair.additional() {
                        let output = self.add_offset(block, tile, pair.width())?;
                        let input = ProductInput::Shared { descriptor: run.additional.unwrap(), rows: 128 };
                        issue(block, id, input, output)?;
                    }

                    // Both projections write disjoint columns in the same slot. One commit releases them together.
                    self.commit_product(block, pointer)
                };
                if pair.scaled() { self.when_product_issuer(block, submit) } else { submit(block) }
            }
            ProductAction::Release => {
                let release = |body: &mut DetachedBlock<'c, 't>| {
                    self.integer_intrinsic(body, "llvm.nvvm.mbarrier.arrive.shared", &[pointer], 64)?;
                    Ok(())
                };
                if run.step.scaled.is_some() { self.when_product_issuer(block, release) } else { release(block) }
            }
            ProductAction::Initialize { .. } | ProductAction::Publish { .. } => {
                // Every thread first completes its own tensor memory stores. The first thread of each warp then signals
                // for the whole warp.
                self.tmem_complete(block, nvvm::Tcgen05WaitKind::Store)?;
                self.tmem_fence(block, nvvm::Tcgen05FenceKind::Before)?;
                let lanes = self.integer(block, 32, u64::from(u32::MAX))?;
                block.append_operation(nvvm::bar_warp_sync(&[lanes], &[], &[], false, location)?)?;
                let warp = self.index(block, 32)?;
                let lane = append(block, arith::remui(self.thread, warp, location)?)?;
                let zero = self.index(block, 0)?;
                let leader = append(block, arith::cmpi(lane, zero, IntegerComparisonPredicate::Equal, location)?)?;
                self.when(block, leader, |body| {
                    // Mosaic deserialization drops the scope attribute on `nvvm.mbarrier.arrive`, so call the intrinsic
                    // instead.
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

    /// Converts a zero-based iteration to the value of the source loop's induction variable, as an MLIR index.
    fn product_index(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        run: &ProductRun<'_, 'c, 't>,
        iteration: KernelValue<'c, 't>,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let ordinal = append(block, arith::index_castui(iteration, self.mlir_context.index_type(), self.location)?)?;
        append(block, arith::addi(run.start, ordinal, self.location)?)
    }

    /// Builds a loop over the 32-bit iterations `0..count` and returns its final state. It starts with the values in
    /// `initial`. `emit` receives the iteration and the current state and returns the next state, whose values all
    /// change together at the end of the iteration. An empty loop returns `initial`.
    pub(super) fn product_iterations(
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

    /// Emits one iteration of the copy issuer, which stages all tiles of `iteration` in its ring slot. The issuer first
    /// waits for the previous use of the slot to end. The first rotation of the ring needs no such wait.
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

            // The computation warps can read staged inputs through the generic proxy before the slot is released. Order
            // those reads before the asynchronous copies overwrite the slot.
            self.fence_async_shared(body)
        })?;

        let expected = pipeline.total_bytes();
        let transferred = pipeline.loads().iter().map(|load| load.bytes()).sum();
        self.product_event(block, run, ProductAction::Copy { expected, transferred }, iteration)
    }

    /// Emits one iteration of the computation threads and returns the next row state in carry order.
    ///
    /// Each thread waits for the projections and the staged tiles, computes its row and writes any stored tiles. A
    /// stored row needs no further wait because only this thread writes it. If the loop has an update, the thread then
    /// waits for an earlier accumulation before it rescales its row of the sum and overwrites the intermediate slot, or
    /// the packed slot of a block-scaled update, with its row of the update input. Finally, each warp signals that its
    /// rows are complete.
    ///
    /// # Parameters
    ///
    ///   - `block`: Body of the loop over iterations.
    ///   - `run`: Loop being emitted.
    ///   - `body`: Body region of the source loop.
    ///   - `lane`: Tensor memory address of the calling warp's first row at the first column of the allocation.
    ///   - `iteration`: Zero-based iteration.
    ///   - `inputs`: Scalars of the read-only row arrays, keyed by body atom.
    ///   - `state`: Current row state in carry order.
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
        if pair.first().is_some() && !step.update_first() {
            self.product_event(block, run, ProductAction::WaitForProjection, iteration)?;
        }
        self.product_event(block, run, ProductAction::WaitForData, iteration)?;

        // The projections complete together. Each slot has a power-of-two width and two 256-column slots would
        // leave no room for the sum, so the entire slot fits in one load of at most 128 columns.
        let base = self.add_offset(block, lane, pair.intermediate(0))?;
        let tile = self.product_slot(block, base, iteration, 2, pair.stride())?;
        let project = |block: &mut DetachedBlock<'c, 't>| {
            self.tmem_fence(block, nvvm::Tcgen05FenceKind::After)?;
            self.tmem_load_vector(block, tile, 0, pair.stride())
        };
        if !step.update_first()
            && let Some(first) = pair.first()
        {
            let projections = project(block)?;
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

        let values = self.compute_rows(block, body, &step.rows, inputs, |block| {
            if !step.update_first() {
                return Ok(None);
            }
            self.product_event(block, run, ProductAction::WaitForProjection, iteration)?;
            project(block).map(Some)
        })?;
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

        // An earlier update can run during the row operations. Its completion must precede any write to the sum. A
        // projection already orders the last use of the intermediate slot. Without a projection, the rows wait for that
        // use, which is two iterations back, unless they also rescale the sum. A rescale needs the previous update.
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

        if let Some(scaled) = &step.scaled
            && scaled.has_update()
        {
            self.encode_product_row(block, scaled, run.shared, iteration, left)?;
        } else {
            let data_type = run.plan.matrix.product_data_type(pair.update().unwrap());
            let words = self.tmem_words(pair.width() * data_type.bit_width() / 32)?;
            let packed = append(
                block,
                vector::bit_cast(vector::BitCastArguments { source: left, result_type: words }, location)?,
            )?;
            self.tmem_store_vector(block, tile, 0, packed)?;
        }
        self.product_event(block, run, ProductAction::Publish { warps: 4 }, iteration)?;

        Ok(values.updates)
    }

    /// Writes the calling computation thread's row of a stored tile to global memory. Thread `t` owns the elements
    /// `t * width..(t + 1) * width` of the window, where `width` is its number of elements divided by 128. `value` is a
    /// scalar if `width` is one and a vector of `width` elements otherwise.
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

    /// Makes the computation threads wait for the update of the last iteration, so that they can read the sum or the
    /// next loop can reuse its storage. An empty loop has no pending update and skips the wait. The caller must only
    /// use this function for a loop with an update.
    fn drain_products(&self, block: &mut DetachedBlock<'c, 't>, run: &mut ProductRun<'_, 'c, 't>) -> Result<(), Error> {
        let zero = self.integer(block, 32, 0)?;
        let non_empty =
            append(block, arith::cmpi(run.count, zero, IntegerComparisonPredicate::NotEqual, self.location)?)?;
        self.when(block, non_empty, |body| self.product_event(body, run, ProductAction::Drain, run.count))?;
        self.tmem_fence(block, nvvm::Tcgen05FenceKind::After)
    }

    /// Emits the loops of the copy issuer and the matrix warp. The computation threads skip both loops.
    ///
    /// The copy issuer runs one step per iteration. The matrix warp depends on the products of the loop, where `count`
    /// is the number of iterations:
    ///
    ///   | Products              | Steps       | Work in step `n`                                                    |
    ///   | --------------------- | ----------- | ------------------------------------------------------------------- |
    ///   | Projection and update | `count + 1` | Project iteration `n`, then accumulate iteration `n-1`              |
    ///   | Update only           | `count`     | Accumulate iteration `n`                                            |
    ///   | Projection only       | `count + 2` | Release the slot of iteration `n-2`, then project iteration `n`     |
    ///
    /// The extra step of the first form completes the last accumulation without reading past the input range.
    /// [`ProductLoop::update_first`] reverses the order within its steps.
    ///
    /// Only the tensor issuer runs the matrix loop for ordinary products. The whole matrix warp runs it for
    /// block-scaled products because all its threads pack the inputs.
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
            // The computation warps finish reading an intermediate slot and its ring slot before the issuer reuses the
            // intermediate slot two iterations later. The last two steps only release ring slots.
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

        let mut issues = [
            (ProductAction::WaitForInput, ProductAction::Project),
            (ProductAction::WaitForRows, ProductAction::Accumulate),
        ];
        if run.step.update_first() {
            issues.reverse();
        }

        self.with_participants(block, participants, |this, block| {
            let zero = this.integer(block, 32, 0)?;
            this.product_event(block, run, ProductAction::WaitForInitial, zero)?;
            let end = this.add_offset(block, run.count, 1)?;
            this.product_iterations(block, end, &[], |this, block, iteration, _| {
                for (wait, issue) in issues {
                    let (bound, predicate) = if issue == ProductAction::Project {
                        (run.count, IntegerComparisonPredicate::UnsignedLessThan)
                    } else {
                        (zero, IntegerComparisonPredicate::NotEqual)
                    };
                    let active = append(block, arith::cmpi(iteration, bound, predicate, this.location)?)?;
                    this.when(block, active, |body| {
                        this.product_event(body, run, wait, iteration)?;
                        this.product_event(body, run, issue, iteration)
                    })?;
                }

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
    use ryft_mlir::{Context, Module};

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

    /// Counts tensor and shared input issues before each completion signal in program order.
    fn product_groups(module: &Module<'_, '_>) -> Vec<[usize; 2]> {
        let mut groups = Vec::new();
        let mut issued = [0, 0];
        for operation in operations(module) {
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
        assert_eq!(issued, [0, 0]);
        groups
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
    fn test_plan_plan_product_pipeline_partitioned_sum() {
        /// Updates a 512-column sum from a 32-column projection so the sum can be partitioned independently.
        #[kernel(crate = "ryft_kernels")]
        fn project(
            #[input(data_type = BF16, rank = 2)] left: &Array,
            #[input(data_type = BF16, rank = 2)] right: &Array,
            #[input(data_type = BF16, rank = 2)] weights: &Array,
            #[input(data_type = U32, rank = 0)] limit: &Array,
            #[output(data_type = F32, shape = [128, 512])] output: &mut Array,
        ) {
            let input = left.load();
            let projections = right.tiles([32, 256]).pad(0.0);
            let factors = weights.tiles([32, 512]).pad(0.0);
            let end = limit.load();

            let mut sum = zeros::<f32>([128, 512]);
            let mut index = 0u32;
            #[bound(4)]
            while index < end {
                let matrix = projections.load([index, 0u32]);
                let weight = factors.load([index, 0u32]);
                let row = input.dot::<f32>(matrix.transpose([1, 0]));
                sum += (row as bf16).dot::<f32>(weight);
                index += 1u32;
            }
            output.store(sum);
        }

        let [left, right, weights, limit] =
            types([(BF16, &[128, 256]), (BF16, &[128, 256]), (BF16, &[128, 512]), (U32, &[])]);
        let definition = project::definition(&left, &right, &weights, &limit).unwrap();
        let kernel = definition.verify().unwrap();
        let target = Target::new(10, 0)
            .unwrap()
            .with_threads_per_block(192)
            .unwrap()
            .with_maximum_shared_memory_bytes(227 * 1024)
            .unwrap();
        let options = Options::default().with_mma(Mma::Tmem);
        let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(2).unwrap());

        // Only the second transfer can shrink as the shared memory budget decreases.
        for (budget, channels) in [(80, 256), (56, 128), (44, 64)] {
            let schedule = schedule.with_maximum_scratch_bytes(budget * 1024);
            let plan = Plan::new(&kernel, &target, &options, &schedule).unwrap();
            let pipeline = plan.paired.as_ref().unwrap();
            assert_eq!(plan.channel_groups, Some((512 / channels, channels)));
            assert_eq!(pipeline.matrices()[0].shape(), [32, 256]);
            assert_eq!(pipeline.matrices()[1].shape(), [32, channels]);
            assert_eq!(pipeline.loops[0].copies.total_bytes(), 32 * (256 + channels) * 2);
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
        assert_eq!(product_groups(&module), [[16, 16], [2, 0]]);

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
    fn test_lowering_product_pipeline_narrow_projections() {
        /// Adds two 16-column projections and reuses the first projection's input tile to update the sum.
        #[kernel(crate = "ryft_kernels")]
        fn project(
            #[input(data_type = BF16, rank = 2)] left: &Array,
            #[input(data_type = BF16, rank = 2)] right: &Array,
            #[input(data_type = BF16, rank = 2)] first: &Array,
            #[input(data_type = BF16, rank = 2)] second: &Array,
            #[input(data_type = U32, rank = 0)] limit: &Array,
            #[output(data_type = F32, shape = [128, 512])] output: &mut Array,
            #[output(data_type = U32, shape = [])] count: &mut Array,
        ) {
            let input = left.load();
            let additional = right.load();
            let projections = first.tiles([16, 512]).pad(0.0);
            let weights = second.tiles([16, 512]).pad(0.0);
            let end = limit.load();

            let mut sum = zeros::<f32>([128, 512]);
            let mut index = 0u32;
            #[bound(5)]
            while index < end {
                let matrix = projections.load([index, 0u32]);
                let weight = weights.load([index, 0u32]);
                let row = input.dot::<f32>(matrix.transpose([1, 0])) + additional.dot::<f32>(weight.transpose([1, 0]));
                sum += (row as bf16).dot::<f32>(matrix);
                index += 1u32;
            }
            output.store(sum);
            count.store(index);
        }

        let [left, right, limit] = types([(BF16, &[128, 512]), (BF16, &[80, 512]), (U32, &[])]);
        let definition = project::definition(&left, &left, &right, &right, &limit).unwrap();
        let kernel = definition.verify().unwrap();
        let target = Target::new(10, 0)
            .unwrap()
            .with_threads_per_block(192)
            .unwrap()
            .with_maximum_shared_memory_bytes(227 * 1024)
            .unwrap();
        let options = Options::default().with_mma(Mma::Tmem);
        let schedule = |stages| KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(stages).unwrap());
        let context = Context::new();

        // Both projections need the complete tile. Two stages leave room for a shared suffix of the first input. A
        // third stage displaces it, so each block keeps fewer output channels instead.
        for (stages, groups, suffix, issues) in [(2, 2, 128, [[1, 0], [24, 40]]), (3, 4, 0, [[32, 32], [1, 0]])] {
            let schedule = schedule(stages);
            let plan = Plan::new(&kernel, &target, &options, &schedule).unwrap();
            let pipeline = plan.paired.as_ref().unwrap();
            let step = &pipeline.loops[0];
            assert_eq!(plan.parallel_count, groups);
            assert_eq!(step.pair.invariant_columns(), (512 - suffix) / 2);
            assert_eq!(step.pair.shared_suffix(), suffix);
            assert_eq!(pipeline.matrices().len(), 2);
            assert!(pipeline.matrices().iter().all(|matrix| matrix.shape() == [16, 512]));
            assert!(step.shared_update);

            let module = Compiler.module(&context, &kernel, &target, &options, &schedule).unwrap();
            assert_eq!(product_groups(&module), issues);
            assert_serializes(&module);
        }

        // The projection has no legal ordinary fallback if a fourth slot exceeds the budget.
        assert!(matches!(
            Plan::new(&kernel, &target, &options, &schedule(4)).map_err(Error::into_cause),
            Err(Error::Unsupported { operation: "dot", reason })
                if reason == "16 output columns require two paired `BF16` projections and a resident update \
                              (the complete copy ring exceeds the shared memory budget)",
        ));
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
