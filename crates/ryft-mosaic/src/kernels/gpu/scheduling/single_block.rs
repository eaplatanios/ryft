//! Schedules the copy warp, matrix warp and computation warps of a single-block product pipeline.
//!
//! In each iteration the copy warp stages the inputs of one or two projections and an update. The computation warps
//! transform the projections into the input of the update. The matrix warp can overlap each update with the next
//! projections because those projections read independent inputs and write a different slot.
//!
//! ```text
//!                    step 0       step 1                   step 2                   step 3
//! project first      project 0    project 1 → update 0     project 2 → update 1     update 2
//! update first       project 0    update 0 → project 1     update 1 → project 2     update 2
//! ```
//!
//! Both orders start with a projection and end with an update. Neither changes the order of accumulation. A loop that
//! only projects releases the slots after the row computations. A loop that only updates reads the staged inputs
//! directly. Each loop drains before the next one can reuse its slots.

use std::collections::BTreeMap;
use std::num::NonZeroUsize;
use std::ops::Range;

use ryft_core::{ArrayMemberType, DataType, InstructionId, Typed};

use crate::kernels::gpu::Error;
use crate::kernels::gpu::scheduling::placement::{SharedOffset, TENSOR_COLUMNS, TensorColumn};
use crate::kernels::gpu::scheduling::work::{LoopWork, WorkProduct};
use crate::kernels::gpu::synchronization::{ProductAction as Action, ProductBarrier};

/// The tensor core maps each warpgroup to 128 physical tensor rows.
pub(crate) const MATRIX_ROWS: usize = 128;

/// Records matrix instructions for [`Schedule::single_block`](super::Schedule::single_block). Visit the entry loops in
/// their original order. Within each loop, issue the projections together and the update either before or after them.
/// An update issued first consumes the rows of the preceding iteration. It needs two copy slots unless
/// [publishing a prefix](Self::publish_prefix), which releases the inputs independently.
///
/// The compiler checks each role against the inputs, carries and stores of the original loop. Two ordinary projections
/// can trade places. Block-scaled products retain their scale transfer order.
///
/// A chain can change its issue order at each loop boundary. The running sum stays in the same tensor memory columns,
/// and the next loop reuses the same copy ring once the previous loop drains. For that reason [`Self::partition`] and
/// [`Self::copy_ring_at`] apply to the whole chain.
pub struct SingleBlockProducts<'o> {
    /// Index of the kernel being scheduled. Products of any other kernel are rejected.
    work: &'o LoopWork,

    /// Roles recorded so far, keyed by the instruction of their entry loop. Only the last loop can receive another
    /// product, because the running sum visits the loops in source order.
    orders: BTreeMap<InstructionId, SingleBlockOrder>,

    /// Exact number of blocks that divide the columns of the running sum, or [`None`] to let the compiler use the
    /// fewest that fit. The count is a power of two and is copied to the order of every loop.
    partitions: Option<NonZeroUsize>,

    /// Pinned start of the copy ring in bytes from the start of each block's shared memory, or [`None`] to let the
    /// compiler place it. The offset is copied to the order of every loop.
    copy_ring: Option<usize>,
}

impl SingleBlockProducts<'_> {
    /// Records all products once. Keep the enclosing loop with each order because two loops can share a body.
    pub(super) fn build(
        work: &LoopWork,
        build: impl FnOnce(&mut SingleBlockProducts<'_>) -> Result<(), Error>,
    ) -> Result<BTreeMap<InstructionId, SingleBlockOrder>, Error> {
        let mut pipeline = SingleBlockProducts { work, orders: BTreeMap::new(), partitions: None, copy_ring: None };

        build(&mut pipeline)?;

        let count = pipeline.orders.len();
        for step in work.entry().loops() {
            let Some(order) = pipeline.orders.get_mut(&step.instruction()) else {
                return Err(step.invalid("missing loop in the product pipeline"));
            };

            if pipeline.partitions.is_some() && order.update.is_none() {
                return Err(step.invalid("partitioning a sum requires an update in every loop"));
            }

            order.partitions = pipeline.partitions;
            order.copy_ring = pipeline.copy_ring;
            if order.sum_column.is_some() != order.projection_column.is_some() {
                return Err(step.invalid("pin the sum and projection columns together"));
            }
            if order.stage_invariant && order.prefix.is_none() {
                return Err(step.invalid("staging the invariant input requires prefix publication"));
            }
            if order.prefix.is_none() && (order.sum_column.is_some() || order.shared.is_some()) {
                return Err(step.invalid("separate tensor and shared placement requires prefix publication"));
            }
            if order.prefix.is_some() && (count != 1 || order.partitions.is_some_and(|count| count.get() != 1)) {
                return Err(step.invalid("prefix publication requires one loop with an unpartitioned sum"));
            }

            for product in step.body().products() {
                let id = product.instruction();
                if !order.contains(id) {
                    return Err(work.invalid(Some(id), "missing product in the pipeline".into()));
                }
            }
        }

        if pipeline.orders.is_empty() {
            return Err(Error::Invalid { message: "a product pipeline requires an entry loop".into() });
        }

        Ok(pipeline.orders)
    }

    /// Issues a projection into its own columns of the intermediate slot. Both projections complete together.
    ///
    /// # Errors
    ///
    /// Rejects a repeated product, a third projection or a projection separated from the first by an update.
    /// The product must belong to an entry loop of this kernel that has not already drained.
    pub fn project(&mut self, product: &WorkProduct<'_>) -> Result<(), Error> {
        self.record_projection(product, None)
    }

    /// Adds a product to the loop's running sum once its rows are ready.
    ///
    /// # Errors
    ///
    /// Rejects a repeated product or a second update. The product must belong to an entry loop of this kernel
    /// that has not already drained.
    pub fn update(&mut self, product: &WorkProduct<'_>) -> Result<(), Error> {
        self.record_update(product, None)
    }

    /// Issues one projection and places its first row group at `column`. Each subsequent group starts one projection
    /// width later. Use with [`Self::update_at`] and [`Self::publish_prefix`].
    ///
    /// # Errors
    ///
    /// Propagates [`Self::project`] errors. Requires a single projection. Admission checks disjointness and capacity
    /// for the complete collection of row groups.
    pub fn project_at(&mut self, product: &WorkProduct<'_>, column: TensorColumn) -> Result<(), Error> {
        self.record_projection(product, Some(column))
    }

    /// Issues one update and places its running sum at `column`. The sum covers all row groups in order. The first
    /// projection may start before or after the sum.
    ///
    /// # Errors
    ///
    /// Propagates [`Self::update`] errors. Pin both products or neither. The compiler checks the ranges against the
    /// actual dimensions of the verified products.
    pub fn update_at(&mut self, product: &WorkProduct<'_>, column: TensorColumn) -> Result<(), Error> {
        self.record_update(product, Some(column))
    }

    /// Reserves three independent shared buffers for the projection's invariant input, the staged output, and the row
    /// scalars followed by the completion barriers. All offsets are absolute byte offsets. [`Self::copy_ring_at`]
    /// places the input slots separately.
    ///
    /// # Errors
    ///
    /// Requires a single recorded loop and rejects a repeated request. The completed schedule must publish a prefix.
    /// Admission checks alignment, capacity and overlap with every live buffer.
    pub fn shared_at(
        &mut self,
        invariant: SharedOffset,
        output: SharedOffset,
        handoffs: SharedOffset,
    ) -> Result<(), Error> {
        let step = self.work.entry().only_loop()?;
        if let Some(order) = self.orders.get_mut(&step.instruction())
            && order.shared.is_none()
        {
            order.shared = Some([invariant.bytes(), output.bytes(), handoffs.bytes()]);
            return Ok(());
        }
        Err(step.invalid("place the shared buffers once after recording a single loop"))
    }

    /// Distributes the columns of the running sum over exactly `blocks` blocks throughout the chain. Each block repeats
    /// the projections, updates its own columns in iteration order and stores only those columns. Without this request
    /// the compiler uses the fewest blocks that fit in tensor and shared memory.
    ///
    /// # Errors
    ///
    /// Rejects a repeated request or a count that is not a power of two. Each loop must have an update. Admission
    /// checks that each block gets complete groups of columns and enough storage for its inputs and sum.
    pub fn partition(&mut self, blocks: NonZeroUsize) -> Result<(), Error> {
        if self.partitions.is_some() {
            return Err(Error::Invalid { message: "the running sum already has a partition".into() });
        }

        if !blocks.is_power_of_two() {
            return Err(Error::Invalid { message: "the number of blocks per sum must be a power of two".into() });
        }

        self.partitions = Some(blocks);

        Ok(())
    }

    /// Places the copy ring at exactly `offset` in each block's shared memory. The loops reuse the ring in turn.
    /// Each loop places its completion barriers after its own slots. Block-scaled products pack their matrices
    /// starting at the next 256-byte boundary.
    ///
    /// # Errors
    ///
    /// Rejects a repeated request. Admission checks alignment and the shared memory budget for the complete chain.
    pub fn copy_ring_at(&mut self, offset: SharedOffset) -> Result<(), Error> {
        if self.copy_ring.is_some() {
            return Err(Error::Invalid { message: "the copy ring already has a pinned offset".into() });
        }
        self.copy_ring = Some(offset.bytes());
        Ok(())
    }

    /// Publishes the first `elements` of each update row before packing its tail. A separate warpgroup rescales the
    /// running sum. One row warpgroup owns each native matrix height. An aligned publication lets the matrix issuer
    /// start without waiting for the final fragment.
    ///
    /// # Errors
    ///
    /// Call once after recording an update followed by the projection that supplies its input. The prefix and tail must
    /// contain whole 32-element fragments. Admission also checks the actual dataflow, input slots, row owners,
    /// normalized output and physical placement.
    pub fn publish_prefix(&mut self, elements: NonZeroUsize) -> Result<(), Error> {
        let step = self.work.entry().only_loop()?;
        let order = self
            .orders
            .get_mut(&step.instruction())
            .ok_or_else(|| step.invalid("record the loop products before publishing a prefix"))?;
        let [Some(projection), None] = order.projections else {
            return Err(step.invalid("prefix publication requires exactly one projection"));
        };
        let Some(update) = order.update else {
            return Err(step.invalid("prefix publication requires an update"));
        };
        if !order.update_first || order.prefix.is_some() {
            return Err(step.invalid("record one update then one projection before publishing a single prefix"));
        }
        let body = step.body();
        let shape = |id| -> Option<[usize; 2]> {
            let value = body.products().find(|product| product.instruction() == id)?.output();
            body.body().atoms()[value.id().atom().index()]
                .r#type()
                .as_array_type()
                .ok()?
                .static_dimensions()?
                .try_into()
                .ok()
        };
        let Some([rows, width]) = shape(projection) else {
            return Err(step.invalid("the projection needs a static matrix output"));
        };
        let Some([height, channels]) = shape(update) else {
            return Err(step.invalid("the update needs a static matrix output"));
        };
        let prefix = elements.get();
        if prefix >= width || !prefix.is_multiple_of(32) || !width.is_multiple_of(32) {
            return Err(step.invalid(format!(
                "prefix {prefix} and tail must be non-empty multiples of 32 within the {width}-element projection"
            )));
        }
        if height != rows || rows == 0 || !rows.is_multiple_of(MATRIX_ROWS) {
            return Err(step.invalid("projection and update require the same complete native row groups"));
        }
        if order.columns(rows, width, channels).is_none() {
            return Err(step.invalid("publication needs disjoint, aligned tensor columns for all sums and projections"));
        }
        order.prefix = Some(elements);
        Ok(())
    }

    /// Lets each row warp publish its rescale factors directly to the corresponding correction warp. Each pair
    /// synchronizes through a separate named barrier with 64 participants.
    ///
    /// # Errors
    ///
    /// Call once after [publishing a prefix](Self::publish_prefix) in a single loop. Admission requires equal numbers
    /// of row and correction warps for each handoff and enough distinct barrier identifiers to avoid conflicts with
    /// other synchronization.
    pub fn pair_row_warps(&mut self) -> Result<(), Error> {
        let step = self.work.entry().only_loop()?;
        let Some(order) = self.orders.get_mut(&step.instruction()).filter(|order| order.prefix.is_some()) else {
            return Err(step.invalid("publish a prefix before pairing row warps"));
        };
        if order.pair_row_warps {
            return Err(step.invalid("the row warps are already paired"));
        }
        order.pair_row_warps = true;
        Ok(())
    }

    /// Moves the scalar added to a completed `F32` row sum into the first pair of the reduction. This changes the order
    /// of addition and can change rounding, overflow and cancellation. The order of loop iterations stays the same.
    ///
    /// # Errors
    ///
    /// Call once after [publishing a prefix](Self::publish_prefix) in a single loop. Admission requires
    /// [row reassociation](crate::kernels::gpu::Options::with_reassociated_rows) and exactly one eligible sum over a
    /// complete staged row. Its only use must add an independent `F32` scalar to the sum.
    pub fn seed_row_sum(&mut self) -> Result<(), Error> {
        let step = self.work.entry().only_loop()?;
        let Some(order) = self.orders.get_mut(&step.instruction()).filter(|order| order.prefix.is_some()) else {
            return Err(step.invalid("publish a prefix before seeding the row sum"));
        };
        if order.seed_row_sum {
            return Err(step.invalid("the row sum already has a seed"));
        }
        order.seed_row_sum = true;
        Ok(())
    }

    /// Lets the first prefix of `update` initialize the running sum. The tail and later visits still accumulate, and an
    /// empty loop retains the initial zero.
    ///
    /// Calling this method asserts that every first-visit row scale is finite, including after each new grid claim.
    /// Skipping the multiplication of zero by a non-finite scale would lose a NaN. The sign of a zero result can also
    /// change.
    ///
    /// # Errors
    ///
    /// Call once after [publishing a prefix](Self::publish_prefix) for the named update. Admission requires a paired
    /// pipeline in which this product updates the entire zero-initialized sum.
    pub fn initialize_with_update(&mut self, update: &WorkProduct<'_>) -> Result<(), Error> {
        let id = update.instruction();
        update.work().validate_source(self.work.source_hash(), id)?;
        let invalid = |message: &str| update.work().invalid(Some(id), message.into());
        let step = self.work.entry().only_loop()?.instruction();
        let Some(order) = self.orders.get_mut(&step).filter(|order| order.prefix.is_some()) else {
            return Err(invalid("publish a prefix before requesting update initialization"));
        };
        if update.path() != [step] || order.update != Some(id) {
            return Err(invalid("initialization requires the recorded update of the entry loop"));
        }
        if order.initialize_with_update {
            return Err(invalid("the update already initializes the sum"));
        }
        order.initialize_with_update = true;
        Ok(())
    }

    /// Uses the copy warp to stage the projection's loop-invariant input once per active program, between the first two
    /// streamed input copies. The matrix warp waits for each panel before use.
    ///
    /// # Errors
    ///
    /// Call once after recording the projection with [`Self::project`] or [`Self::project_at`]. The projection must
    /// feed another product in the same loop. The schedule also requires [`Self::publish_prefix`]. Admission checks the
    /// read-only input window, packing and placement.
    pub fn stage_invariant(&mut self, projection: &WorkProduct<'_>) -> Result<(), Error> {
        let id = projection.instruction();
        projection.work().validate_source(self.work.source_hash(), id)?;
        let invalid = |message: &str| projection.work().invalid(Some(id), message.into());
        let step = self.work.entry().only_loop()?;
        if projection.path() != [step.instruction()]
            || !step.body().projections().any(|product| product.instruction() == id)
        {
            return Err(invalid(
                "the staged input must belong to a projection feeding another product in the entry loop",
            ));
        }
        let Some(order) =
            self.orders.get_mut(&step.instruction()).filter(|order| order.projections == [Some(id), None])
        else {
            return Err(invalid("record the single projection before staging its invariant input"));
        };
        if order.stage_invariant {
            return Err(invalid("the invariant input is already staged"));
        }
        order.stage_invariant = true;
        Ok(())
    }

    /// Records a projection and its optional tensor column after checking the loop and issue order.
    fn record_projection(&mut self, product: &WorkProduct<'_>, column: Option<TensorColumn>) -> Result<(), Error> {
        let order = self.order(product)?;
        let id = product.instruction();

        if order.projections[0].is_none() {
            order.update_first = order.update.is_some();
            order.projections[0] = Some(id);
            order.projection_column = column;
        } else if order.projection_column.is_some() || column.is_some() {
            return Err(self.work.invalid(Some(id), "a pinned projection must be the only projection".into()));
        } else if order.projections[1].is_some() {
            return Err(self.work.invalid(Some(id), "a pipeline can issue at most two projections".into()));
        } else if order.update.is_some() && !order.update_first {
            return Err(self.work.invalid(Some(id), "both projections must issue together".into()));
        } else {
            order.projections[1] = Some(id);
        }

        Ok(())
    }

    /// Binds the single update and its optional tensor column to the loop.
    fn record_update(&mut self, product: &WorkProduct<'_>, column: Option<TensorColumn>) -> Result<(), Error> {
        let order = self.order(product)?;
        let id = product.instruction();
        if order.update.is_some() {
            return Err(self.work.invalid(Some(id), "a pipeline can issue at most one update".into()));
        }
        order.update = Some(id);
        order.sum_column = column;
        Ok(())
    }

    /// Checks the path before comparing instruction positions. A shared body can repeat a product in
    /// another loop, but the running sum must still visit the loops in the source order.
    fn order(&mut self, product: &WorkProduct<'_>) -> Result<&mut SingleBlockOrder, Error> {
        let id = product.instruction();

        let invalid = |message: &str| product.work().invalid(Some(id), message.into());

        product.work().validate_source(self.work.source_hash(), id)?;

        let &[step] = product.path() else {
            return Err(invalid("a pipeline product must belong to an entry loop"));
        };

        if self.orders.last_key_value().is_some_and(|(&last, _)| step < last) {
            return Err(invalid("pipeline loops must run in source order"));
        }

        let order = self.orders.entry(step).or_default();
        if order.prefix.is_some() {
            return Err(invalid("all products must be recorded before prefix publication"));
        }
        if order.contains(id) {
            return Err(invalid("product was already issued"));
        }

        Ok(order)
    }
}

/// How the block advances once its copy issuer requests a new program.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(super) enum ClaimProgress {
    /// Drain the entire program before reading the response.
    Together,

    /// Each role reads the same response when its own work finishes.
    Independent {
        /// Keep input slots live across successful claims.
        continuous_inputs: bool,

        /// Release each shared output panel when the store has read it.
        output_panel_releases: bool,
    },
}

/// The requested roles of the original products and any placement shared by the chain.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) struct SingleBlockOrder {
    /// Issue the next grid request once this loop has issued all of its input transfers.
    claim_after_inputs: Option<ClaimProgress>,

    /// Projections in issue order, which can differ from their order in the kernel. A loop with a single projection
    /// fills only the first entry, and a loop that only updates the sum fills neither.
    projections: [Option<InstructionId>; 2],

    /// Product added to the running sum, or [`None`] for a loop that only projects.
    update: Option<InstructionId>,

    /// Number of elements to make available before every update's final matrix instructions.
    prefix: Option<NonZeroUsize>,

    /// Whether to publish rescale factors separately for each warp pair.
    pair_row_warps: bool,

    /// Whether to start the row reduction with its independent scalar addend.
    seed_row_sum: bool,

    /// Whether the first prefix initializes the sum under the caller's finite-scale assumption.
    initialize_with_update: bool,

    /// Stage the sole projection's invariant input with the copy warp.
    stage_invariant: bool,

    /// First tensor column of the sum, if pinned.
    sum_column: Option<TensorColumn>,

    /// First tensor column of the projection, if pinned.
    projection_column: Option<TensorColumn>,

    /// Absolute offsets of the invariant, output and row handoff allocations.
    shared: Option<[usize; 3]>,

    /// Whether the update of the preceding iteration is issued before the projections.
    /// It stays `false` for a loop without projections, where there is nothing to reorder.
    update_first: bool,

    /// Exact number of blocks that divide the running sum, which is the same for every loop of the chain. [`None`]
    /// leaves the count to the compiler.
    partitions: Option<NonZeroUsize>,

    /// Pinned byte offset of the copy ring in each block's shared memory, which is the same for every loop of the
    /// chain. [`None`] leaves the location to the compiler.
    copy_ring: Option<usize>,
}

impl SingleBlockOrder {
    /// Returns the policy for progressing after the copy issuer claims another program.
    pub(super) fn claim_progress(self) -> Option<ClaimProgress> {
        self.claim_after_inputs
    }

    /// Whether the roles may advance across programs without first joining the block.
    pub(crate) fn independent_progress(self) -> bool {
        matches!(self.claim_after_inputs, Some(ClaimProgress::Independent { .. }))
    }

    /// Whether the store issuer releases each output panel before the final global drain.
    pub(crate) fn output_panel_releases(self) -> bool {
        matches!(self.claim_after_inputs, Some(ClaimProgress::Independent { output_panel_releases: true, .. }))
    }

    /// Returns the number of elements published before the tail, when the author requested two publications.
    pub(crate) fn prefix(self) -> Option<usize> {
        self.prefix.map(NonZeroUsize::get)
    }

    /// Whether each row warp synchronizes directly with its correction warp.
    pub(crate) fn pair_row_warps(self) -> bool {
        self.pair_row_warps
    }

    /// Whether the row sum includes its scalar addend from the first pair.
    pub(crate) fn seed_row_sum(self) -> bool {
        self.seed_row_sum
    }

    /// Whether the first prefix overwrites the zero sum.
    pub(crate) fn initialize_with_update(self) -> bool {
        self.initialize_with_update
    }

    /// Returns whether the copy warp must stage the projection's invariant input.
    pub(crate) fn stage_invariant(self) -> bool {
        self.stage_invariant
    }

    /// Returns the pinned invariant, output and row handoff starts.
    pub(crate) fn shared(self) -> Option<[usize; 3]> {
        self.shared
    }

    /// Returns the required byte offset of the copy ring, if the schedule provided one.
    pub(crate) fn copy_ring(self) -> Option<usize> {
        self.copy_ring
    }

    /// Returns whether a retry with a different number of blocks would violate the requested partition.
    pub(crate) fn has_fixed_partition(self) -> bool {
        self.partitions.is_some()
    }

    /// Enables claims without resetting a more specific policy already chosen by the caller.
    pub(super) fn enable_claims(&mut self) {
        self.claim_after_inputs.get_or_insert(ClaimProgress::Together);
    }

    /// Returns the policy for a previously enabled claim so the scheduler can refine it.
    pub(super) fn claim_progress_mut(&mut self) -> Option<&mut ClaimProgress> {
        self.claim_after_inputs.as_mut()
    }

    /// The sum and projected rows are simultaneously live and have one physical range per product.
    fn columns(self, rows: usize, width: usize, channels: usize) -> Option<[usize; 2]> {
        let groups = rows / MATRIX_ROWS;
        let count = groups.checked_mul(channels)?;
        let sum = self.sum_column.map_or(0, TensorColumn::column);
        let projection = self.projection_column.map_or(count, TensorColumn::column);
        let sum_end = sum.checked_add(count)?;
        let projection_end = projection.checked_add(groups.checked_mul(width)?)?;
        (sum.is_multiple_of(32)
            && projection.is_multiple_of(32)
            && sum_end.max(projection_end) <= TENSOR_COLUMNS
            && (sum_end <= projection || projection_end <= sum))
            .then_some([sum, projection])
    }

    /// Returns whether either group already issues this product.
    fn contains(&self, id: InstructionId) -> bool {
        self.update == Some(id) || self.projections.contains(&Some(id))
    }
}

/// Tensor memory shared by all loops in a single-block product pipeline. The computation warps consume
/// intermediate slots in alternation while the matrix warp accumulates into the same sum across loops.
///
///   | Columns                                          | Contents                                              |
///   | ------------------------------------------------ | ----------------------------------------------------- |
///   | `0..sum_columns()`                               | Running sums, if the loop has an update               |
///   | `intermediate(0)..intermediate(1)`               | Projections and update input of the even iterations   |
///   | `intermediate(1)..invariant()`                   | Projections and update input of the odd iterations    |
///   | `invariant()..invariant() + invariant_columns()` | Packed input of the first projection, or block scales |
///
/// With two groups of 128 rows the first slot always belongs to the first group and the second to the second
/// group. With double buffering, each group alternates between the two halves of its slot. The sums
/// occupy two consecutive intervals in the same order. The invariant inputs follow the same order in
/// shared memory when the sums and slots fill all tensor memory columns.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) struct SingleBlockLayout {
    /// Published rows use one slot per row group and keep the invariant in shared memory.
    publication: Option<[usize; 2]>,

    /// Number of rows whose sums and invariant inputs live simultaneously in this block.
    rows: usize,

    /// Number of blocks that own disjoint columns of the logical sum.
    groups: usize,

    /// Number of columns of the sum held by this block, or zero without an update.
    channels: usize,

    /// Columns of each intermediate slot.
    stride: usize,

    /// Columns of the complete invariant input or all block scales.
    input: usize,

    /// Elements per row of the second invariant matrix, which stays in shared memory.
    shared: usize,

    /// Whether a suffix of the first matrix can stay in shared memory alongside the second.
    split: bool,
}

impl SingleBlockLayout {
    /// Places the sum and both slots, leaving the remaining columns for the first invariant input or the scales. A
    /// projection needs `width` columns for its `F32` output. Without projections, a slot only holds the packed input
    /// of the update, with two elements per column. Each issue can update at most 256 columns.
    ///
    /// Returns `None` if the layout cannot fit, even after dividing the sum into complete swizzle groups.
    pub(crate) fn new(
        projections: usize,
        width: usize,
        contraction: usize,
        data_type: DataType,
        scales: Option<usize>,
        channels: usize,
        swizzle: Option<usize>,
    ) -> Option<Self> {
        let stride = if projections == 0 { width / 2 } else { projections * width };
        let shared = if projections == 2 && scales.is_none() { contraction } else { 0 };
        let mut layout = Self {
            publication: None,
            rows: 128,
            groups: 1,
            channels,
            stride,
            input: scales.unwrap_or(contraction / 2),
            shared,
            split: shared != 0 && channels != 0 && data_type == DataType::BF16,
        };

        while layout.channels > 256
            || layout.columns() > TENSOR_COLUMNS
            || projections != 0 && layout.invariant_columns() == 0
        {
            layout.partition(swizzle)?;
        }

        Some(layout)
    }

    /// One resident sum and one projection slot for each native row group. The projection input is packed in shared
    /// memory, leaving both tensor ranges independent of the contraction.
    pub(crate) fn published(
        rows: usize,
        width: usize,
        contraction: usize,
        channels: usize,
        order: SingleBlockOrder,
    ) -> Option<Self> {
        if !rows.is_multiple_of(MATRIX_ROWS)
            || !(1..=2).contains(&(rows / MATRIX_ROWS))
            || !width.is_power_of_two()
            || width > 128
            || contraction == 0
            || !contraction.is_multiple_of(32)
            || !(1..=256).contains(&channels)
        {
            return None;
        }
        Some(Self {
            publication: Some(order.columns(rows, width, channels)?),
            rows,
            groups: 1,
            channels,
            stride: width,
            input: (rows / MATRIX_ROWS) * (contraction / 2),
            shared: 0,
            split: false,
        })
    }

    /// Gives each of two groups of 128 rows its own sum, invariant input and intermediate slot.
    pub(crate) fn with_paired_rows(mut self) -> Option<Self> {
        self.rows = 256;
        self.input *= 2;
        // Two 128-column projections and two 128-column sums occupy the entire allocation. Place both
        // groups of the invariant input in shared memory in that case, keeping the same sum and slot offsets.
        self.split = self.invariant() == TENSOR_COLUMNS;
        (self.columns() <= TENSOR_COLUMNS).then_some(self)
    }

    /// Gives each group space for two projections by moving the invariant input to shared memory.
    /// Both groups must move together because they share the descriptor of the first row.
    pub(crate) fn with_double_buffered_rows(mut self) -> Option<Self> {
        if self.rows != 256 || self.publication.is_some() {
            return None;
        }

        self.stride *= 2;
        self.split = true;
        (self.invariant() == TENSOR_COLUMNS).then_some(self)
    }

    /// Applies the shared memory budget and any exact partition requested for the whole chain. Returning `None`
    /// prevents a retry from silently assigning a different number of blocks to a pinned sum.
    pub(crate) fn with_groups(
        mut self,
        minimum: usize,
        swizzle: Option<usize>,
        order: Option<SingleBlockOrder>,
    ) -> Option<Self> {
        let exact = order.and_then(|order| order.partitions);
        let required = minimum.max(exact.map_or(1, NonZeroUsize::get));
        while self.groups < required {
            self.partition(swizzle)?;
        }
        exact.is_none_or(|count| self.groups == count.get()).then_some(self)
    }

    /// Returns the start of all resident sums.
    pub(crate) fn sum_start(self) -> usize {
        self.publication.map_or(0, |columns| columns[0])
    }

    /// A published projection occupies one slot per group. Ordinary loops alternate two slots.
    pub(crate) fn slots(self) -> usize {
        if self.publication.is_some() { self.rows / MATRIX_ROWS } else { 2 }
    }

    /// Returns the number of computation threads, one per row.
    pub(crate) fn rows(self) -> usize {
        self.rows
    }

    /// Returns the number of tensor memory columns that hold all the running sums.
    pub(crate) fn sum_columns(self) -> usize {
        self.channels * (self.rows / 128)
    }

    /// Returns the number of independent blocks that compute the sum.
    pub(crate) fn groups(self) -> usize {
        self.groups
    }

    /// Returns the number of columns of the running sum that this block holds.
    pub(crate) fn channels(self) -> usize {
        self.channels
    }

    /// Returns the number of columns in each intermediate slot.
    pub(crate) fn stride(self) -> usize {
        self.stride
    }

    /// Returns the first column of the selected intermediate slot.
    pub(crate) fn intermediate(self, slot: usize) -> usize {
        debug_assert!(slot < self.slots());
        self.publication.map_or(self.sum_columns(), |columns| columns[1]) + slot * self.stride
    }

    /// Returns the first column reserved for the invariant input or block scales.
    pub(crate) fn invariant(self) -> usize {
        (self.sum_start() + self.sum_columns()).max(self.intermediate(0) + self.slots() * self.stride)
    }

    /// Returns the number of columns that start at [`Self::invariant`], before rounding the allocation.
    /// Two `BF16` projections with an update can keep a prefix of the first input in the remaining columns.
    /// Both ends of that prefix lie on 16-column boundaries.
    pub(crate) fn invariant_columns(self) -> usize {
        if self.publication.is_some() {
            0
        } else if self.split {
            self.input.min(TENSOR_COLUMNS.saturating_sub(self.invariant()))
        } else {
            self.input
        }
    }

    /// Returns the elements per row of the first invariant matrix that follow its tensor memory prefix. For
    /// example, a `BF16` contraction of 512 with 128 columns left for the prefix has a suffix of 256 elements.
    pub(crate) fn shared_suffix(self) -> usize {
        2 * (self.input - self.invariant_columns()) / (self.rows / 128)
    }

    /// Returns the shared elements of the second invariant input followed by the suffix of the first. The
    /// block-scaled packer places its own inputs, so both sizes are zero for block-scaled projections.
    pub(crate) fn shared_elements(self) -> [usize; 2] {
        [128 * self.shared, self.rows * self.shared_suffix()]
    }

    /// Returns the enclosing tensor memory allocation in columns, rounded up to a power of two.
    pub(crate) fn columns(self) -> usize {
        (self.invariant() + self.invariant_columns()).next_power_of_two()
    }

    /// Returns whether each half of this block's sum would still contain complete swizzle groups. This holds
    /// whether the transfer or only the descriptor is narrowed.
    pub(crate) fn can_partition(self, swizzle: Option<usize>) -> bool {
        self.publication.is_none()
            && self.rows == 128
            && swizzle.is_some_and(|columns| self.channels != 0 && self.channels.is_multiple_of(2 * columns))
    }

    /// Halves the columns held by this block and doubles the number of blocks computing the sum.
    fn partition(&mut self, swizzle: Option<usize>) -> Option<()> {
        if !self.can_partition(swizzle) {
            return None;
        }
        self.channels /= 2;
        self.groups *= 2;
        Some(())
    }
}

/// One step of the matrix warp. Each group has a single completion signal even with two projections.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum Groups {
    /// Issue only projections. Two extra steps at the end of the loop release the intermediate slots.
    Project,

    /// Issue only an update, which reads the staged inputs of the current iteration directly.
    Update,

    /// Project the current iteration, then update the sum with the rows of the preceding one.
    ProjectFirst,

    /// Update the sum with the rows of the preceding iteration, then project the current one.
    UpdateFirst,
}

/// The order of the matrix instructions and the corresponding handoffs to the row warps. Reversing the two
/// projections changes their issue order without changing the columns that the row warps read.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) struct SingleBlockStep {
    /// Groups that the matrix warp issues in each step and their relative order.
    groups: Groups,

    /// Whether the second projection of the kernel is issued before the first. This requires a dense loop with two
    /// projections, because block-scaled products retain their scale transfer order.
    reverse: bool,
}

impl SingleBlockStep {
    /// Assigns the verified projections and update to one step after staging and partitioning. A two-slot ring
    /// can stall the next projection until an earlier update releases its inputs. Issue the update first by
    /// default when two projections share that ring with a partitioned sum.
    ///
    /// # Errors
    ///
    /// Rejects a changed product role, a reversed update without the two-slot handoff, or a change to the
    /// lifetime of packed scales. The error identifies the product whose assignment failed.
    pub(crate) fn new(
        [first, second, update]: [Option<InstructionId>; 3],
        stages: usize,
        partitions: usize,
        scaled: bool,
        requested: Option<SingleBlockOrder>,
    ) -> Result<Self, (InstructionId, &'static str)> {
        let projections = [first, second];
        let update_first = stages == 2 && second.is_some() && partitions > 1 && update.is_some();

        let order =
            requested.unwrap_or(SingleBlockOrder { projections, update, update_first, ..SingleBlockOrder::default() });
        if order.update != update {
            return Err((order.update.or(update).unwrap(), "the update must be the product added to the running sum"));
        }

        let reverse = projections != order.projections;
        if reverse && (second.is_none() || order.projections != [second, first]) {
            return Err((order.projections[0].or(first).unwrap(), "expected the original projections"));
        }

        let leader = first.or(update).unwrap();

        if order.update_first && stages != 2 && order.prefix.is_none() {
            return Err((leader, "issuing the update first requires two copy stages"));
        }

        if scaled && (reverse || order.update_first != update_first) {
            return Err((leader, "block-scaled products require the original scale transfer order"));
        }

        let groups = if first.is_none() {
            Groups::Update
        } else if update.is_none() {
            Groups::Project
        } else if order.update_first {
            Groups::UpdateFirst
        } else {
            Groups::ProjectFirst
        };

        Ok(Self { groups, reverse })
    }

    /// Returns the issue order recorded in the compiler report.
    pub(crate) fn description(self) -> &'static str {
        match (self.groups, self.reverse) {
            (Groups::Project, false) => "project",
            (Groups::Project, true) => "project in reverse order",
            (Groups::Update, _) => "update",
            (Groups::ProjectFirst, false) => "project then update",
            (Groups::ProjectFirst, true) => "project in reverse order then update",
            (Groups::UpdateFirst, false) => "update then project",
            (Groups::UpdateFirst, true) => "update then project in reverse order",
        }
    }

    /// Orders the projections without changing their destinations or extending their shared lifetime.
    pub(crate) fn projections(self) -> [usize; 2] {
        if self.reverse { [1, 0] } else { [0, 1] }
    }

    /// Returns the extra steps needed to complete the final update or release the two intermediate slots.
    pub(crate) fn drain_steps(self) -> usize {
        match self.groups {
            Groups::Project => 2,
            Groups::Update => 0,
            Groups::ProjectFirst | Groups::UpdateFirst => 1,
        }
    }

    /// Returns all issues of one symbolic step. An update without projections acquires the current copy itself.
    /// The update and release sites count steps from one, so they share the same row barrier in all four cases.
    pub(crate) fn issues(self) -> &'static [Issue] {
        const PROJECT: Issue =
            Issue { guard: Guard::BeforeEnd, offset: 0, input: None, actions: [Action::WaitForInput, Action::Project] };
        const UPDATE: Issue = Issue {
            guard: Guard::AfterFirst,
            offset: 0,
            input: None,
            actions: [Action::WaitForRows, Action::Accumulate],
        };
        const RELEASE: Issue = Issue {
            guard: Guard::AfterSecond,
            offset: -1,
            input: None,
            actions: [Action::WaitForRows, Action::Release],
        };
        const DIRECT: Issue = Issue { guard: Guard::Always, offset: 1, input: Some(Action::WaitForInput), ..UPDATE };

        match self.groups {
            Groups::Project => &[RELEASE, PROJECT],
            Groups::Update => &[DIRECT],
            Groups::ProjectFirst => &[PROJECT, UPDATE],
            Groups::UpdateFirst => &[UPDATE, PROJECT],
        }
    }

    /// Determines which inputs the row warps must acquire before starting their arithmetic. An update issued
    /// first allows them to process independent inputs while waiting for the projections.
    pub(crate) fn rows(self) -> RowInputs {
        match self.groups {
            Groups::Project | Groups::ProjectFirst => RowInputs::Projected,
            Groups::Update => RowInputs::Staged,
            Groups::UpdateFirst => RowInputs::Deferred,
        }
    }

    /// A projection orders the last use of the intermediate slot. Without one, wait for that use two steps
    /// back. Rescaling the sum always requires the immediately preceding update.
    pub(crate) fn previous(self, rescale: bool) -> Action {
        let distance = if self.groups == Groups::Update && !rescale { 2 } else { 1 };
        Action::WaitForPrevious { distance }
    }

    /// Only a loop that accumulates a sum leaves a pending update for the computation warps.
    pub(crate) fn drain(self) -> Option<Action> {
        (self.groups != Groups::Project).then_some(Action::Drain)
    }
}

/// Condition on the matrix warp's step counter. The release of a projection-only slot trails its issue by two.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum Guard {
    /// Issue the group in every step.
    Always,

    /// Skip the steps that only drain the loop.
    BeforeEnd,

    /// Skip step zero, which has no preceding iteration.
    AfterFirst,

    /// Skip the first two steps.
    AfterSecond,
}

/// One group of matrix instructions. A direct input wait uses the current step. The remaining two actions use
/// the step shifted by `offset`, then apply their own [distance](Action::distance) to select a physical slot.
#[derive(Copy, Clone)]
pub(crate) struct Issue {
    /// Steps of the matrix warp in which the group is issued. The condition tests the step before adding `offset`.
    guard: Guard,

    /// Displacement in steps from the matrix warp's counter to the step at which `actions` select their slots. It is
    /// negative for a release that trails the projections and positive for an update of the current iteration.
    offset: i32,

    /// Wait for the copies of the current step, or [`None`] if the projections already acquire them.
    input: Option<Action>,

    /// A wait followed by the matrix instruction or slot release that depends on it.
    actions: [Action; 2],
}

impl Issue {
    /// Returns the condition for issuing this group.
    pub(crate) fn guard(self) -> Guard {
        self.guard
    }

    /// Returns the displacement from the matrix warp's step to the group's logical iteration.
    pub(crate) fn offset(self) -> i32 {
        self.offset
    }

    /// Returns the wait on the current step, before applying the offset.
    pub(crate) fn input(self) -> Option<Action> {
        self.input
    }

    /// Returns the actions to perform at the shifted step, in issue order.
    pub(crate) fn actions(self) -> [Action; 2] {
        self.actions
    }
}

/// Time at which the row warps acquire their intermediate slot.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum RowInputs {
    /// Read the projections and then the staged tiles.
    Projected,

    /// Read only the staged tiles.
    Staged,

    /// Read the staged tiles first and acquire the projections at the first dependent row operation.
    Deferred,
}

impl RowInputs {
    /// Returns the waits that precede the first row operation.
    pub(crate) fn waits(self) -> &'static [Action] {
        match self {
            Self::Projected => &[Action::WaitForProjection, Action::WaitForData],
            Self::Staged | Self::Deferred => &[Action::WaitForData],
        }
    }
}

/// The four warps of a computation group release their rows together at the end of every iteration.
pub(crate) const PUBLISH: Action = Action::Publish { warps: 4 };

/// The copy issuer acquires the slot from its previous reader before publishing its new contents.
pub(crate) fn copies(expected: usize, transferred: usize) -> [Action; 2] {
    [Action::WaitForReuse, Action::Copy { expected, transferred }]
}

/// Returns the byte range of completion barriers relative to the start of the copy ring. Packed scales
/// use the full slot stride. No ordinary slot follows the final one, so its payload need only align the first
/// barrier to eight bytes. Each scale transfer group needs one additional barrier.
pub(crate) fn barrier_bytes(stages: usize, stride: usize, payload: usize, scales: usize) -> Range<usize> {
    let start = if scales == 0 { (stages - 1) * stride + payload.next_multiple_of(8) } else { stages * stride };
    start..start + 8 * (ProductBarrier::count(stages) + scales)
}

/// Returns the arrival count of each barrier in physical order. All computation warps publish the initial inputs
/// together. Each group then publishes its own rows. Each scale copy has a separate completion.
pub(crate) fn arrivals(stages: usize, scales: usize, rows: usize) -> impl Iterator<Item = usize> {
    use ProductBarrier::{Input, Projection, Release, Rows};

    std::iter::once(rows / 32)
        .chain(
            [Input, Projection, Rows, Release]
                .into_iter()
                .flat_map(move |barrier| std::iter::repeat_n(barrier.arrivals(), barrier.slots(stages))),
        )
        .chain(std::iter::repeat_n(1, scales))
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use ryft_kernels::{KernelCompilationError, KernelCompiler, KernelSchedule};

    use crate::kernels::gpu::scheduling::{LoopSchedule, Schedule};
    use crate::kernels::gpu::tests::projection_definition;
    use crate::kernels::gpu::{Compiler, Mma, Options, Target};

    use super::*;

    /// Checks the first misplaced instruction in the original body or entry region.
    #[track_caller]
    fn assert_invalid(schedule: Result<Schedule, Error>, id: InstructionId, expected: &str) {
        let Err(Error::Instruction { location, source }) = schedule else { panic!("expected a located error") };
        assert_eq!(location.instruction(), id);
        assert!(matches!(*source, Error::Invalid { message } if message == expected));
    }

    #[test]
    fn test_single_block_products_project() {
        let definition = projection_definition::<1, 32, 1>(32, 32);
        let kernel = definition.verify().unwrap();
        let work = LoopWork::new(&kernel).unwrap();
        let body = work.entry().only_loop().unwrap().body();
        let projection = body.product(0).unwrap();
        let update = body.product(1).unwrap();

        let missing = Schedule::single_block(&work, |pipeline| pipeline.project(&projection));
        assert_invalid(missing, update.instruction(), "missing product in the pipeline");

        let duplicate = Schedule::single_block(&work, |pipeline| {
            pipeline.update(&update)?;
            pipeline.project(&update)
        });
        assert_invalid(duplicate, update.instruction(), "product was already issued");

        let definition = projection_definition::<1, 32, 2>(32, 32);
        let other = LoopWork::new(&definition.verify().unwrap()).unwrap();
        let foreign = Schedule::single_block(&other, |pipeline| pipeline.project(&projection));
        assert_invalid(foreign, projection.instruction(), "the instruction belongs to a different kernel");
    }

    #[test]
    fn test_single_block_products_update() {
        let definition = projection_definition::<1, 32, 2>(32, 32);
        let work = LoopWork::new(&definition.verify().unwrap()).unwrap();
        let first = work.entry().loop_at(0).unwrap().body();
        let second = work.entry().loop_at(1).unwrap();
        let update = first.product(1).unwrap();

        let missing = Schedule::single_block(&work, |pipeline| {
            pipeline.project(&first.product(0)?)?;
            pipeline.update(&update)
        });
        assert_invalid(missing, second.instruction(), "missing loop in the product pipeline");

        let reversed = Schedule::single_block(&work, |pipeline| {
            pipeline.project(&second.body().product(0)?)?;
            pipeline.update(&update)
        });
        assert_invalid(reversed, update.instruction(), "pipeline loops must run in source order");
    }

    #[test]
    fn test_single_block_products_project_at() {
        let definition = projection_definition::<1, 64, 1>(64, 128);
        let work = LoopWork::new(&definition.verify().unwrap()).unwrap();
        let step = work.entry().only_loop().unwrap();
        let body = step.body();
        let projection = TensorColumn::new(128).unwrap();
        let orders = SingleBlockProducts::build(&work, |pipeline| {
            pipeline.update_at(&body.product(1)?, TensorColumn::new(0)?)?;
            pipeline.project_at(&body.product(0)?, projection)?;
            pipeline.publish_prefix(NonZeroUsize::new(32).unwrap())
        })
        .unwrap();
        assert_eq!(orders[&step.instruction()].projection_column, Some(projection));
        let partial = Schedule::single_block(&work, |pipeline| {
            pipeline.project_at(&body.product(0)?, projection)?;
            pipeline.update(&body.product(1)?)
        });
        assert_invalid(partial, step.instruction(), "pin the sum and projection columns together");
    }

    #[test]
    fn test_single_block_products_update_at() {
        let definition = projection_definition::<1, 64, 1>(64, 128);
        let work = LoopWork::new(&definition.verify().unwrap()).unwrap();
        let step = work.entry().only_loop().unwrap();
        let body = step.body();
        let sum = TensorColumn::new(64).unwrap();
        let orders = SingleBlockProducts::build(&work, |pipeline| {
            pipeline.update_at(&body.product(1)?, sum)?;
            pipeline.project_at(&body.product(0)?, TensorColumn::new(0)?)?;
            pipeline.publish_prefix(NonZeroUsize::new(32).unwrap())
        })
        .unwrap();
        assert_eq!(orders[&step.instruction()].sum_column, Some(sum));
        let partial = Schedule::single_block(&work, |pipeline| {
            pipeline.update_at(&body.product(1)?, TensorColumn::new(0)?)?;
            pipeline.project(&body.product(0)?)?;
            pipeline.publish_prefix(NonZeroUsize::new(32).unwrap())
        });
        assert_invalid(partial, step.instruction(), "pin the sum and projection columns together");
    }

    #[test]
    fn test_single_block_products_shared_at() {
        let definition = projection_definition::<1, 64, 1>(64, 128);
        let work = LoopWork::new(&definition.verify().unwrap()).unwrap();
        let step = work.entry().only_loop().unwrap();
        let body = step.body();
        let [input, output, handoffs] = [0, 32768, 65536].map(SharedOffset::new);
        let orders = SingleBlockProducts::build(&work, |pipeline| {
            pipeline.update(&body.product(1)?)?;
            pipeline.project(&body.product(0)?)?;
            pipeline.publish_prefix(NonZeroUsize::new(32).unwrap())?;
            pipeline.shared_at(input, output, handoffs)?;
            assert!(pipeline.shared_at(output, input, handoffs).is_err());
            Ok(())
        })
        .unwrap();
        assert_eq!(orders[&step.instruction()].shared, Some([0, 32768, 65536]));
        let early = Schedule::single_block(&work, |pipeline| pipeline.shared_at(input, output, handoffs));
        assert_invalid(early, step.instruction(), "place the shared buffers once after recording a single loop");
    }

    #[test]
    fn test_single_block_products_partition() {
        let definition = projection_definition::<1, 32, 1>(32, 32);
        let work = LoopWork::new(&definition.verify().unwrap()).unwrap();
        let step = work.entry().only_loop().unwrap();

        let uneven = Schedule::single_block(&work, |pipeline| pipeline.partition(NonZeroUsize::new(3).unwrap()));
        let reason = "the number of blocks per sum must be a power of two";
        assert!(matches!(uneven, Err(Error::Invalid { message }) if message == reason));

        let missing = Schedule::single_block(&work, |pipeline| {
            pipeline.partition(NonZeroUsize::new(2).unwrap())?;
            for product in step.body().products() {
                pipeline.project(&product)?;
            }
            Ok(())
        });
        assert_invalid(missing, step.instruction(), "partitioning a sum requires an update in every loop");
    }

    #[test]
    fn test_single_block_products_copy_ring_at() {
        let definition = projection_definition::<1, 32, 1>(32, 32);
        let work = LoopWork::new(&definition.verify().unwrap()).unwrap();
        let step = work.entry().only_loop().unwrap();
        let body = step.body();
        let orders = SingleBlockProducts::build(&work, |pipeline| {
            pipeline.project(&body.product(0)?)?;
            pipeline.update(&body.product(1)?)?;
            pipeline.copy_ring_at(SharedOffset::new(4096))?;
            assert!(pipeline.copy_ring_at(SharedOffset::new(8192)).is_err());
            Ok(())
        })
        .unwrap();
        assert_eq!(orders[&step.instruction()].copy_ring, Some(4096));
    }

    #[test]
    fn test_single_block_products_publish_prefix() {
        let definition = projection_definition::<1, 64, 1>(64, 128);
        let work = LoopWork::new(&definition.verify().unwrap()).unwrap();
        let step = work.entry().only_loop().unwrap();
        let body = step.body();
        let plan = |sum, projection, prefix| {
            Schedule::single_block(&work, |pipeline| {
                pipeline.update_at(&body.product(1)?, TensorColumn::new(sum)?)?;
                pipeline.project_at(&body.product(0)?, TensorColumn::new(projection)?)?;
                pipeline.publish_prefix(NonZeroUsize::new(prefix).unwrap())
            })
        };
        plan(64, 0, 32).unwrap();
        plan(0, 128, 32).unwrap();
        for (sum, projection) in [(0, 64), (64, 1), (448, 0)] {
            assert_invalid(
                plan(sum, projection, 32),
                step.instruction(),
                "publication needs disjoint, aligned tensor columns for all sums and projections",
            );
        }
        assert_invalid(
            plan(0, 128, 64),
            step.instruction(),
            "prefix 64 and tail must be non-empty multiples of 32 within the 64-element projection",
        );
    }

    #[test]
    fn test_single_block_products_pair_row_warps() {
        let definition = projection_definition::<1, 64, 1>(64, 128);
        let work = LoopWork::new(&definition.verify().unwrap()).unwrap();
        let step = work.entry().only_loop().unwrap();
        let body = step.body();
        let plan = |publish, requests| {
            Schedule::single_block(&work, |pipeline| {
                pipeline.update(&body.product(1)?)?;
                pipeline.project(&body.product(0)?)?;
                if publish {
                    pipeline.publish_prefix(NonZeroUsize::new(32).unwrap())?;
                }
                for _ in 0..requests {
                    pipeline.pair_row_warps()?;
                }
                Ok(())
            })
        };
        for requests in [0, 1] {
            let schedule = LoopSchedule::from(plan(true, requests).unwrap());
            let order = schedule.single_block_order(step.instruction()).unwrap();
            assert_eq!(order.pair_row_warps(), requests == 1);
        }
        assert_invalid(plan(false, 1), step.instruction(), "publish a prefix before pairing row warps");
        assert_invalid(plan(true, 2), step.instruction(), "the row warps are already paired");
    }

    #[test]
    fn test_single_block_products_seed_row_sum() {
        let definition = projection_definition::<1, 64, 1>(64, 128);
        let work = LoopWork::new(&definition.verify().unwrap()).unwrap();
        let step = work.entry().only_loop().unwrap();
        let body = step.body();
        let plan = |publish, requests| {
            Schedule::single_block(&work, |pipeline| {
                pipeline.update(&body.product(1)?)?;
                pipeline.project(&body.product(0)?)?;
                if publish {
                    pipeline.publish_prefix(NonZeroUsize::new(32).unwrap())?;
                }
                for _ in 0..requests {
                    pipeline.seed_row_sum()?;
                }
                Ok(())
            })
        };
        for requests in [0, 1] {
            let schedule = LoopSchedule::from(plan(true, requests).unwrap());
            let order = schedule.single_block_order(step.instruction()).unwrap();
            assert_eq!(order.seed_row_sum(), requests == 1);
        }
        assert_invalid(plan(false, 1), step.instruction(), "publish a prefix before seeding the row sum");
        assert_invalid(plan(true, 2), step.instruction(), "the row sum already has a seed");
    }

    #[test]
    fn test_single_block_products_initialize_with_update() {
        let definition = projection_definition::<1, 64, 1>(64, 128);
        let kernel = definition.verify().unwrap();
        let work = LoopWork::new(&kernel).unwrap();
        let step = work.entry().only_loop().unwrap();
        let projection = step.body().product(0).unwrap();
        let update = step.body().product(1).unwrap();
        let plan = |publish, requests: &[&WorkProduct<'_>]| {
            Schedule::single_block(&work, |pipeline| {
                pipeline.update(&update)?;
                pipeline.project(&projection)?;
                if publish {
                    pipeline.publish_prefix(NonZeroUsize::new(32).unwrap())?;
                }
                for product in requests {
                    pipeline.initialize_with_update(product)?;
                }
                Ok(())
            })
        };
        for requests in [&[][..], &[&update][..]] {
            let schedule = LoopSchedule::from(plan(true, requests).unwrap());
            let order = schedule.single_block_order(step.instruction()).unwrap();
            assert_eq!(order.initialize_with_update(), !requests.is_empty());
        }
        assert_invalid(
            plan(false, &[&update]),
            update.instruction(),
            "publish a prefix before requesting update initialization",
        );
        assert_invalid(
            plan(true, &[&projection]),
            projection.instruction(),
            "initialization requires the recorded update of the entry loop",
        );
        assert_invalid(plan(true, &[&update, &update]), update.instruction(), "the update already initializes the sum");
        let other = LoopWork::new(&projection_definition::<1, 64, 1>(64, 64).verify().unwrap()).unwrap();
        let foreign = other.entry().only_loop().unwrap().body().product(1).unwrap();
        assert_invalid(plan(true, &[&foreign]), foreign.instruction(), "the instruction belongs to a different kernel");

        let options = Options::default().with_mma(Mma::Tmem).with_loop_schedule(plan(true, &[&update]).unwrap());
        let target = Target::new(10, 0).unwrap().with_maximum_shared_memory_bytes(227 * 1024).unwrap();
        let error = Compiler.admit(&kernel, &target, &options, &KernelSchedule::new()).unwrap_err();
        assert!(matches!(error, KernelCompilationError::Unsupported { .. }));
    }

    #[test]
    fn test_single_block_products_stage_invariant() {
        let definition = projection_definition::<1, 64, 1>(64, 128);
        let kernel = definition.verify().unwrap();
        let work = LoopWork::new(&kernel).unwrap();
        let step = work.entry().only_loop().unwrap();
        let body = step.body();
        let projection = body.product(0).unwrap();
        let update = body.product(1).unwrap();
        let plan = |stage| {
            Schedule::single_block(&work, |pipeline| {
                pipeline.update(&update)?;
                pipeline.project(&projection)?;
                pipeline.publish_prefix(NonZeroUsize::new(32).unwrap())?;
                if stage {
                    pipeline.stage_invariant(&projection)?;
                }
                Ok(())
            })
            .unwrap()
        };
        for stage in [false, true] {
            let schedule = LoopSchedule::from(plan(stage));
            assert_eq!(schedule.single_block_order(step.instruction()).unwrap().stage_invariant(), stage);
        }

        // No warp layout supplies a copy warp. An explicit request must fail instead of falling back.
        let options = Options::default().with_mma(Mma::Tmem).with_loop_schedule(plan(true));
        let target = Target::new(10, 0).unwrap().with_maximum_shared_memory_bytes(227 * 1024).unwrap();
        let error = Compiler.admit(&kernel, &target, &options, &KernelSchedule::new()).unwrap_err();
        assert!(matches!(error, KernelCompilationError::Unsupported { .. }));

        let missing = Schedule::single_block(&work, |pipeline| pipeline.stage_invariant(&projection));
        assert_invalid(
            missing,
            projection.instruction(),
            "record the single projection before staging its invariant input",
        );
        let wrong = Schedule::single_block(&work, |pipeline| {
            pipeline.project(&update)?;
            pipeline.stage_invariant(&update)
        });
        assert_invalid(
            wrong,
            update.instruction(),
            "the staged input must belong to a projection feeding another product in the entry loop",
        );
        let duplicate = Schedule::single_block(&work, |pipeline| {
            pipeline.project(&projection)?;
            pipeline.stage_invariant(&projection)?;
            pipeline.stage_invariant(&projection)
        });
        assert_invalid(duplicate, projection.instruction(), "the invariant input is already staged");
        let unpublished = Schedule::single_block(&work, |pipeline| {
            pipeline.update(&update)?;
            pipeline.project(&projection)?;
            pipeline.stage_invariant(&projection)
        });
        assert_invalid(unpublished, step.instruction(), "staging the invariant input requires prefix publication");

        let other = projection_definition::<1, 64, 1>(64, 64);
        let other = LoopWork::new(&other.verify().unwrap()).unwrap();
        let foreign = Schedule::single_block(&other, |pipeline| pipeline.stage_invariant(&projection));
        assert_invalid(foreign, projection.instruction(), "the instruction belongs to a different kernel");
    }

    #[test]
    fn test_pipeline_layout_with_paired_rows() {
        let layout = SingleBlockLayout::new(1, 128, 128, DataType::BF16, None, 128, None).unwrap();
        let paired = layout.with_paired_rows().unwrap();
        assert_eq!(paired.sum_columns(), 256);
        assert_eq!([paired.intermediate(0), paired.intermediate(1)], [256, 384]);
        assert_eq!(paired.invariant_columns(), 0);
        assert_eq!(paired.shared_elements(), [0, 256 * 128]);
    }

    #[test]
    fn test_pipeline_layout_with_groups() {
        // The update can shrink to one complete BF16 swizzle group. A further split would make two
        // blocks read different parts of the same group.
        let swizzle = Some(64);
        let layout = SingleBlockLayout::new(1, 32, 256, DataType::BF16, None, 512, swizzle).unwrap();
        let smallest = layout.with_groups(8, swizzle, None).unwrap();
        assert_eq!((smallest.groups(), smallest.channels()), (8, 64));
        assert!(layout.with_groups(16, swizzle, None).is_none());
    }
}
