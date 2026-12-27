//! Schedules whole products in the two blocks of a cluster.
//!
//! The first block keeps two invariant matrices, and its peer keeps two running sums. Both projections use one shared
//! slot for their changing input. The second copy must wait for the first product to finish. The peer has separate
//! slots and can copy both inputs together.
//!
//! ```text
//!                First Block                         Peer
//!  Setup         stage the invariants                initialize the sums
//!                ──────────────────── join ───────────────────────
//!  Iteration     copy X → project U                  stage both updates
//!                copy Y → project V
//!                write W and Z to the peer
//!                ────────────────── publish ──────────────────────
//!                reduce using Wᵀ                     update both sums
//!                ────────────────── release ──────────────────────
//!  Exit          wait for reductions                 store both sums
//!                retire local storage                retire local storage
//! ```
//!
//! Each horizontal line joins all threads of both blocks. The writes of `W` and `Z` precede publication, and the reads
//! by both updates precede release. The next iteration can therefore overwrite those tiles. Independent groups between
//! two joins can trade places without changing the data they read.

use std::sync::Arc;

use ryft_core::{ArrayMemberType, InstructionId, Typed};

use crate::kernels::gpu::Error;
use crate::kernels::gpu::scheduling::LoopSchedule;
use crate::kernels::gpu::scheduling::placement::{SharedOffset, TensorColumn};
use crate::kernels::gpu::scheduling::split_products::TILE_BYTES;
use crate::kernels::gpu::scheduling::work::{WorkLoad, WorkLoop, WorkProduct, WorkRegion};

/// The first two tiles in the peer receive the transformed rows. Each changing input has room for another
/// two tiles, enough for 256 channels. The first block uses the same offsets for its changing input and transpose.
pub(crate) const INPUT_OFFSETS: [usize; 2] = [2 * TILE_BYTES, 4 * TILE_BYTES];

/// Four warps read and write all 128 rows of each block's own tensor memory allocation.
pub(crate) const WHOLE_PRODUCT_THREADS: u32 = 4 * 32;

/// The complete whole-product schedule has three setup actions, eleven in each iteration and three at exit.
const ACTIONS: usize = 17;

/// Actions of both blocks in one loop. Pass the order to [`Schedule::whole_products`](super::Schedule::whole_products).
///
/// The order covers a fixed set of 17 actions. Three prepare the loop, eleven describe one iteration and three drain
/// it. An author can choose:
///
///   - which block acts first during setup, after publication and during the drain,
///   - the order of the two projections, of the two updates and of the two input copies in the peer,
///   - whether the peer stages its inputs before the first projection or after the rows are written, and
///   - the peer slot of each input and the tensor memory columns of each sum.
///
/// Admission rejects any other sequence at the product or load that is out of place.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct WholeProductOrder {
    /// Digest of the kernel and its loop hints, from [`LoopWork::source_hash`](super::LoopWork::source_hash). Admission
    /// rejects the order for any other kernel.
    source: [u8; 32],

    /// Actions of both blocks in the order in which the author recorded them. Every product of the loop is issued, but
    /// the sequence itself is unchecked until admission.
    actions: Arc<[Action]>,

    /// Tile load pinned to each peer input slot, indexed like [`INPUT_OFFSETS`]. An entry of [`None`] leaves the slot
    /// to the remaining load.
    slots: [Option<InstructionId>; 2],

    /// First tensor memory column pinned for each sum, in the issue order of the updates. An entry of [`None`] leaves
    /// the columns of that sum to the compiler.
    columns: [Option<TensorColumn>; 2],
}

impl WholeProductOrder {
    /// Runs `build` once. Start by [staging the invariants](WholeProductBlocks::stage_invariants)
    /// and [initializing the sums](WholeProductBlocks::initialize_sums). [Join](WholeProductBlocks::join) both blocks
    /// before recording one iteration. Its [release](WholeProductBlocks::release) ends the lifetime of the peer's
    /// inputs. Finish by [waiting for reductions](WholeProductBlocks::wait_reductions),
    /// [storing the sums](WholeProductBlocks::store_sums) and [retiring the allocations](WholeProductBlocks::retire).
    ///
    /// The compiler repeats the iteration up to the kernel's runtime limit. Setup and drain run even if that limit
    /// is zero. Within each phase the two blocks can issue their groups in either order.
    ///
    /// # Errors
    ///
    /// Propagates errors from `build` and rejects missing products and a `step` that is not the only loop in the entry
    /// region. Admission checks the sequence of both blocks, including the correspondence between each staged input
    /// and the product that consumes it.
    pub fn new(
        step: &WorkLoop<'_>,
        build: impl FnOnce(&mut WholeProductBlocks<'_>) -> Result<(), Error>,
    ) -> Result<Self, Error> {
        step.validate_only_entry_loop()?;
        let mut blocks = WholeProductBlocks {
            body: step.body(),
            actions: Vec::with_capacity(ACTIONS),
            slots: [None; 2],
            columns: [None; 2],
        };

        build(&mut blocks)?;

        for product in blocks.body.products() {
            if !blocks.issued(product.instruction()) {
                let message = "missing product in whole-product order";
                return Err(step.work().invalid(Some(product.instruction()), message.into()));
            }
        }

        Ok(Self {
            source: *step.work().source_hash(),
            actions: blocks.actions.into(),
            slots: blocks.slots,
            columns: blocks.columns,
        })
    }

    /// Builds the library schedule from two groups in issue order. Each projection reads a transposed tile. The peer
    /// stages the changing inputs in the same order as the updates. Use [`Self::new`] to choose the copy order
    /// independently.
    ///
    /// # Errors
    ///
    /// Rejects a missing or ambiguous reduction, a projection without a transposed tile or products that do not
    /// partition the work of `step`.
    pub fn from_products(
        step: &WorkLoop<'_>,
        projections: [&WorkProduct<'_>; 2],
        updates: [&WorkProduct<'_>; 2],
    ) -> Result<Self, Error> {
        /// Finds the changing input before the transpose, preserving the loop's path.
        fn load<'o>(projection: &WorkProduct<'o>) -> Result<WorkLoad<'o>, Error> {
            let input = projection.rhs().transpose_source([1, 0])?;
            projection.region().loads().find(|tile| tile.output() == input).ok_or_else(|| {
                projection
                    .work()
                    .invalid(Some(projection.instruction()), "expected a loaded projection tile".into())
            })
        }

        let reduction = step.body().only_reduction()?.product()?;
        let [u, v] = projections;
        let [p, q] = updates;
        Self::new(step, |blocks| {
            for action in library_order([u, v, p, q, &reduction], [load(u)?, load(v)?]) {
                match action {
                    Action::StageInvariants => blocks.stage_invariants()?,
                    Action::InitializeSums => blocks.initialize_sums()?,
                    Action::Join => blocks.join()?,
                    Action::StageProjection(tile) => blocks.stage_projection(&tile)?,
                    Action::Project(projection) => blocks.project(projection)?,
                    Action::WriteRows => blocks.write_rows()?,
                    Action::StageUpdates(updates) => blocks.stage_updates(updates)?,
                    Action::Publish => blocks.publish()?,
                    Action::Reduce(reduction) => blocks.reduce(reduction)?,
                    Action::Update(update) => blocks.update(update)?,
                    Action::Release => blocks.release()?,
                    Action::WaitReductions => blocks.wait_reductions()?,
                    Action::StoreSums => blocks.store_sums()?,
                    Action::Retire => blocks.retire()?,
                }
            }

            Ok(())
        })
    }

    /// Returns the digest of the verified definition and its loop hints.
    pub(super) fn source_hash(&self) -> &[u8; 32] {
        &self.source
    }
}

/// Records the two blocks' actions for [`WholeProductOrder::new`]. Every product and tile load must belong to
/// the selected loop. Each local transfer and matrix instruction waits for its own completion. Use the
/// [publication](Self::publish) and [release](Self::release) rendezvous to order access to the shared rows.
/// The builder rejects repeated products and more than 17 actions across setup, one iteration and drain.
pub struct WholeProductBlocks<'o> {
    /// Body of the only entry loop. Every product and tile load must belong to this use of the region.
    body: WorkRegion<'o>,

    /// Actions recorded so far across setup, one iteration and drain. There are at most [`ACTIONS`] of them, and no
    /// product is issued twice.
    actions: Vec<Action>,

    /// Tile load that [`Self::stage_at`] pinned to each peer input slot, indexed like [`INPUT_OFFSETS`]. A load
    /// occupies at most one slot.
    slots: [Option<InstructionId>; 2],

    /// First tensor memory column that [`Self::update_at`] pinned for each sum, in the issue order of the updates.
    columns: [Option<TensorColumn>; 2],
}

impl WholeProductBlocks<'_> {
    /// Loads the first block's two invariant matrices into shared and tensor memory, respectively.
    pub fn stage_invariants(&mut self) -> Result<(), Error> {
        self.push(Action::StageInvariants)
    }

    /// Writes the kernel's two initial sums to the peer's tensor memory, including any [pins](Self::update_at).
    pub fn initialize_sums(&mut self) -> Result<(), Error> {
        self.push(Action::InitializeSums)
    }

    /// Waits for both blocks to finish setup before entering the loop.
    pub fn join(&mut self) -> Result<(), Error> {
        self.push(Action::Join)
    }

    /// Copies the changing tile of one projection to the first block. The next [product](Self::project)
    /// consumes the tile before another copy can use the slot.
    pub fn stage_projection(&mut self, load: &WorkLoad<'_>) -> Result<(), Error> {
        if load.region() != &self.body {
            return Err(load.invalid("load belongs to a different kernel or use of the loop body"));
        }
        self.push(Action::StageProjection(load.instruction()))
    }

    /// Issues the projection that reads the [staged tile](Self::stage_projection) and waits for its completion.
    pub fn project(&mut self, product: &WorkProduct<'_>) -> Result<(), Error> {
        self.push(Action::Project(self.validate_product(product)?))
    }

    /// Evaluates the kernel's rows on the first block, writing both inputs to the peer and the transpose
    /// locally. The first block fences its writes before [publication](Self::publish).
    pub fn write_rows(&mut self) -> Result<(), Error> {
        self.push(Action::WriteRows)
    }

    /// Stages both updates' right-hand side inputs on the peer in one transaction. Issue this before the first
    /// projection copy or after [writing the rows](Self::write_rows). The slots follow the corresponding sums
    /// even when the copies trade places.
    pub fn stage_updates(&mut self, updates: [&WorkProduct<'_>; 2]) -> Result<(), Error> {
        let [first, second] = updates;
        let first = self.validate_product(first)?;
        let other = self.validate_product(second)?;
        if first == other {
            return Err(second.work().invalid(Some(other), "each update requires its own staged input".into()));
        }
        self.push(Action::StageUpdates([first, other]))
    }

    /// Reserves an exact byte offset in the peer for the tile of `load`. The reservation applies to the
    /// transfer recorded by [`Self::stage_updates`] in either copy order. Its update reads the tile there.
    /// An unpinned tile uses the remaining slot. The first block keeps a separate copy for its projection.
    ///
    /// # Errors
    ///
    /// Call before publication. Rejects a foreign or repeated load and an occupied or invalid slot.
    /// The two slots start at 64 and 128 KiB. Admission checks that the load feeds an update.
    pub fn stage_at(&mut self, load: &WorkLoad<'_>, offset: SharedOffset) -> Result<(), Error> {
        if load.region() != &self.body {
            return Err(load.invalid("load belongs to a different kernel or use of the loop body"));
        }
        if self.actions.contains(&Action::Publish) {
            return Err(load.invalid("reserve the peer input before publication"));
        }

        let start = offset.bytes();
        let Some(slot) = INPUT_OFFSETS.iter().position(|&offset| offset == start) else {
            return Err(load.invalid(format!("peer input at byte {start} must start at one of {INPUT_OFFSETS:?}")));
        };

        if self.slots.contains(&Some(load.instruction())) {
            return Err(load.invalid("the peer already stages this tile"));
        }

        if let Some(previous) = self.slots[slot] {
            let end = start + 2 * TILE_BYTES;
            return Err(load.invalid(format!("load `{previous}` already reserves peer bytes {start}..{end}")));
        }

        self.slots[slot] = Some(load.instruction());

        Ok(())
    }

    /// Waits for both blocks to complete the row writes and the peer's two copies.
    pub fn publish(&mut self) -> Result<(), Error> {
        self.push(Action::Publish)
    }

    /// Issues the first block's reduction product and starts adding the tile to its global destination.
    pub fn reduce(&mut self, product: &WorkProduct<'_>) -> Result<(), Error> {
        self.push(Action::Reduce(self.validate_product(product)?))
    }

    /// Accumulates a product into one of the peer's two sums. Keep the two updates together, before or
    /// after the first block's [reduction](Self::reduce).
    pub fn update(&mut self, product: &WorkProduct<'_>) -> Result<(), Error> {
        self.push(Action::Update(self.validate_product(product)?))
    }

    /// Accumulates into a sum at an exact tensor memory column in the peer. The sum occupies one column per
    /// output channel from initialization through the final store. An unpinned sum keeps its usual columns
    /// when possible, even if it is issued second.
    ///
    /// # Errors
    ///
    /// In addition to the errors of [`Self::update`], rejects an unsupported shape, a column that is not a
    /// multiple of the sum width or two sums pinned to the same column. Admission checks that both sums have
    /// the same width and occupy disjoint ranges.
    pub fn update_at(&mut self, product: &WorkProduct<'_>, column: TensorColumn) -> Result<(), Error> {
        let invalid = |message| product.work().invalid(Some(product.instruction()), message);
        let shape = product.output().r#type().as_array_type()?.static_dimensions();
        let Some(&[128, width @ (128 | 256)]) = shape.as_deref() else {
            return Err(invalid("an whole-product sum requires 128 rows and 128 or 256 columns".into()));
        };

        let start = column.column();
        if !start.is_multiple_of(width) {
            return Err(invalid(format!("the {width}-column sum cannot start at tensor column {start}")));
        }

        if self.columns.contains(&Some(column)) {
            return Err(invalid(format!("both sums occupy tensor columns {}..{}", start, start + width)));
        }

        let update = self.actions.iter().filter(|step| matches!(step, Action::Update(_))).count();
        if update >= self.columns.len() {
            return Err(invalid("an whole-product schedule has only two updates".into()));
        }

        self.update(product)?;
        self.columns[update] = Some(column);

        Ok(())
    }

    /// Joins both blocks after the reduction and both updates. Only then may the first block overwrite the peer's
    /// transformed rows in the next iteration.
    pub fn release(&mut self) -> Result<(), Error> {
        self.push(Action::Release)
    }

    /// Drains all outstanding global writes from the first block's reduction buffers.
    pub fn wait_reductions(&mut self) -> Result<(), Error> {
        self.push(Action::WaitReductions)
    }

    /// Applies the kernel's final conversions and stores each sum from the peer.
    pub fn store_sums(&mut self) -> Result<(), Error> {
        self.push(Action::StoreSums)
    }

    /// Retires each block's product barrier and tensor memory after its final reads and writes.
    pub fn retire(&mut self) -> Result<(), Error> {
        self.push(Action::Retire)
    }

    /// Checks the path before comparing instruction identities, which can repeat across shared bodies.
    fn validate_product(&self, product: &WorkProduct<'_>) -> Result<InstructionId, Error> {
        let instruction = product.instruction();
        if product.region() != &self.body {
            let message = "product belongs to a different kernel or use of the loop body";
            return Err(product.work().invalid(Some(instruction), message.into()));
        }
        Ok(instruction)
    }

    /// Staging an input names the product without issuing it.
    fn issued(&self, instruction: InstructionId) -> bool {
        self.actions.iter().any(|action| action.product() == Some(instruction))
    }

    /// Bounds the record independently of the trip count. Admission checks ordering against the actual work.
    fn push(&mut self, action: Action) -> Result<(), Error> {
        if self.actions.len() == ACTIONS {
            return Err(self
                .body
                .enclosing_loop()
                .unwrap()
                .invalid("an whole-product schedule has at most 17 actions"));
        }

        if let Some(instruction) = action.product()
            && self.issued(instruction)
        {
            return Err(self.body.work().invalid(Some(instruction), "product was already issued".into()));
        }

        self.actions.push(action);
        Ok(())
    }
}

/// Setup, one iteration and drain after assigning each product and copy to its physical slot.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct WholeProductPlan {
    /// Work before the loop in issue order. The last entry is always [`WholeProductSetup::Join`].
    setup: [WholeProductSetup; 3],

    /// Work of every iteration in issue order. [`WholeProductStep::Publish`] is always third and
    /// [`WholeProductStep::Release`] is always last. The two steps before each of them can trade places.
    steps: [WholeProductStep; 6],

    /// Work after the loop in issue order. The last entry is always [`WholeProductDrain::Retire`].
    drain: [WholeProductDrain; 3],

    /// Peer input slot of each sum as an index into [`INPUT_OFFSETS`], or [`None`] if the author pinned neither input.
    /// In that case each sum uses the slot at its own position, and the compiler can place the allocation freely.
    slots: Option<[u8; 2]>,

    /// First tensor memory column of each sum in the peer. The entries follow the order of the sums in the kernel, not
    /// the issue order of the updates.
    columns: [usize; 2],
}

impl WholeProductPlan {
    /// Resolves a library or user schedule against the actual projection, update and store identities.
    /// Changing the issue order preserves the assignment. A pinned column follows its sum through setup and drain.
    pub(crate) fn new(
        products: [InstructionId; 5],
        loads: [InstructionId; 2],
        channels: usize,
        schedule: &LoopSchedule,
    ) -> Result<Self, (InstructionId, &'static str)> {
        if let Some(order) = schedule.whole_product_order() {
            let pins = order.columns.map(|pin| pin.map(TensorColumn::column));
            let mut plan = Self::resolve(&order.actions, products, loads, channels, pins)?;
            for (slot, &load) in order.slots.iter().enumerate() {
                if let Some(load) = load {
                    let Some(input) = loads.iter().position(|&id| id == load) else {
                        return Err((load, "the staged tile must supply the changing input of an update"));
                    };

                    // Distinct loads occupy distinct slots. Pinning either determines the assignment of both.
                    plan.slots = Some(if input == slot { [0, 1] } else { [1, 0] });
                }
            }

            return Ok(plan);
        }

        Self::resolve(&library_order(products, loads), products, loads, channels, [None; 2])
    }

    /// Returns the two slots in sum order. Both the copies and the products use this assignment.
    pub(crate) fn inputs<T: Copy>(&self, slots: [T; 2]) -> [T; 2] {
        self.slots.map_or(slots, |indices| indices.map(|i| slots[usize::from(i)]))
    }

    /// Reports whether an absolute byte offset constrains the base of the pipeline allocation.
    pub(crate) fn has_pinned_inputs(&self) -> bool {
        self.slots.is_some()
    }

    /// Returns the first column of each peer accumulator in sum order, independent of the issue order.
    pub(crate) fn columns(&self) -> [usize; 2] {
        self.columns
    }

    /// The first block stages its invariant matrices while the peer initializes both running sums. The
    /// rendezvous publishes those writes even when the runtime limit skips every iteration.
    pub(crate) fn setup(&self) -> [WholeProductSetup; 3] {
        self.setup
    }

    /// Returns the operations of one iteration. Per-block actions can overlap between the two rendezvous.
    pub(crate) fn steps(&self) -> &[WholeProductStep; 6] {
        &self.steps
    }

    /// The reduction buffers remain live until the last global store completes. The peer can store both sums
    /// concurrently. Each block retires its own product barrier and tensor memory allocation.
    pub(crate) fn drain(&self) -> [WholeProductDrain; 3] {
        self.drain
    }

    /// Reports the resolved order, including which block issues first in each phase.
    pub(crate) fn description(&self) -> String {
        let setup = match self.setup[0] {
            WholeProductSetup::StageInvariants => "stage invariants, initialize sums",
            WholeProductSetup::InitializeSums => "initialize sums, stage invariants",
            WholeProductSetup::Join => unreachable!(),
        };

        let steps = self
            .steps
            .map(|step| match step {
                WholeProductStep::Project([first, _]) => ["project U, V", "project V, U"][usize::from(first)],
                WholeProductStep::StageUpdates([first, _]) => ["stage R, S", "stage S, R"][usize::from(first)],
                WholeProductStep::Publish => "publish rows",
                WholeProductStep::Reduce => "reduce D",
                WholeProductStep::Update([first, _]) => ["update P, Q", "update Q, P"][usize::from(first)],
                WholeProductStep::Release => "release rows",
            })
            .join(", ");

        let drain = match self.drain[0] {
            WholeProductDrain::WaitReductions => "wait for reductions, store sums",
            WholeProductDrain::StoreSums => "store sums, wait for reductions",
            WholeProductDrain::Retire => unreachable!(),
        };

        format!("{setup}, join, {steps}, {drain}, retire")
    }

    /// Checks the lifetime of each slot between the three cluster rendezvous. Adjacent actions on the same block share
    /// one branch in the emitter. The two blocks may exchange their branches within a phase.
    fn resolve(
        actions: &[Action],
        [u, v, p, q, d]: [InstructionId; 5],
        loads: [InstructionId; 2],
        channels: usize,
        pins: [Option<usize>; 2],
    ) -> Result<Self, (InstructionId, &'static str)> {
        let pair = |ids: [InstructionId; 2], slots: [InstructionId; 2], message| {
            if ids == slots {
                Ok([0, 1])
            } else if ids == [slots[1], slots[0]] {
                Ok([1, 0])
            } else {
                Err((if slots.contains(&ids[0]) { ids[1] } else { ids[0] }, message))
            }
        };

        // Each block waits for its own writes before joining the other. No setup work may depend on a non-empty loop,
        // including initialization of the final sums.
        let mut setup =
            [WholeProductSetup::StageInvariants, WholeProductSetup::InitializeSums, WholeProductSetup::Join];
        let rest = match actions {
            [Action::StageInvariants, Action::InitializeSums, Action::Join, rest @ ..] => rest,
            [Action::InitializeSums, Action::StageInvariants, Action::Join, rest @ ..] => {
                setup.swap(0, 1);
                rest
            }
            _ => return Err((u, "both blocks must finish setup and join before the first projection")),
        };

        // The first block has just one changing input slot. Its local product must finish before the second load
        // overwrites the first. The peer has two independent slots and waits for both copies.
        let Some(publish) = rest.iter().position(|action| *action == Action::Publish) else {
            return Err((p, "publish the transformed rows before the peer reads them"));
        };
        let (transfers, rest) = rest.split_at(publish);
        let (copies, projections, copies_first) = match transfers {
            [Action::StageUpdates(copies), projections @ ..] => (*copies, projections, true),
            [projections @ .., Action::StageUpdates(copies)] => (*copies, projections, false),
            _ => return Err((p, "stage both update inputs before publishing the rows")),
        };
        let [
            Action::StageProjection(x),
            Action::Project(first),
            Action::StageProjection(y),
            Action::Project(second),
            Action::WriteRows,
        ] = projections
        else {
            return Err((u, "stage each projection immediately before issuing it, then write the rows to the peer"));
        };

        let project = pair([*first, *second], [u, v], "expected a projection before publishing rows")?;
        for (load, slot) in [*x, *y].into_iter().zip(project) {
            if loads[usize::from(slot)] != load {
                return Err((load, "the staged tile must supply the changing input of the next projection"));
            }
        }

        let copies = pair(copies, [p, q], "expected the inputs of both running sums")?;

        // Both updates consume the peer's rows. The first block reads the transpose for the reduction.
        // Their last uses precede the same release, regardless of which block issues first.
        let (reduction, updates, updates_first, rest) = match &rest[1..] {
            [Action::Reduce(id), Action::Update(a), Action::Update(b), rest @ ..] => (*id, [*a, *b], false, rest),
            [Action::Update(a), Action::Update(b), Action::Reduce(id), rest @ ..] => (*id, [*a, *b], true, rest),
            _ => return Err((d, "issue the reduction and both updates after publishing the rows")),
        };
        if reduction != d {
            return Err((reduction, "expected the product added to a global tile"));
        }
        let updates = pair(updates, [p, q], "expected an update of a running sum")?;
        let [Action::Release, rest @ ..] = rest else {
            return Err((p, "release the rows after both updates and the reduction"));
        };

        // The reduction buffers stay live through the final asynchronous store. Each block retires its
        // own allocation only after completing its own drain.
        let mut drain = [WholeProductDrain::WaitReductions, WholeProductDrain::StoreSums, WholeProductDrain::Retire];
        match rest {
            [Action::WaitReductions, Action::StoreSums, Action::Retire] => {}
            [Action::StoreSums, Action::WaitReductions, Action::Retire] => drain.swap(0, 1),
            _ => return Err((d, "wait for reductions and store both sums before retiring the allocations")),
        }

        let mut steps = [
            WholeProductStep::Project(project),
            WholeProductStep::StageUpdates(copies),
            WholeProductStep::Publish,
            WholeProductStep::Reduce,
            WholeProductStep::Update(updates),
            WholeProductStep::Release,
        ];

        if copies_first {
            steps.swap(0, 1);
        }

        if updates_first {
            steps.swap(3, 4);
        }

        // Both sums have the same width. Reserve either pin before assigning its unpinned peer.
        let mut columns = [0, channels];
        for (i, slot) in updates.map(usize::from).into_iter().enumerate() {
            if let Some(column) = pins[i] {
                columns[slot] = column;
            } else if pins[1 - i] == Some(columns[slot]) {
                columns[slot] = (1 - slot) * channels;
            }
        }

        Ok(Self { setup, steps, drain, slots: None, columns })
    }
}

/// Setup operations of the two blocks, followed by their first rendezvous.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum WholeProductSetup {
    /// The first block loads the matrices that stay the same across iterations.
    StageInvariants,

    /// The peer writes both initial sums to tensor memory.
    InitializeSums,

    /// Both blocks meet before the first iteration.
    Join,
}

/// Each variant is one branch or a rendezvous between the two blocks. Indices identify physical slots after admission
/// has matched every product to its inputs and output.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum WholeProductStep {
    /// The first block stages and issues both projections in this order, then writes the rows to its peer.
    Project([u8; 2]),

    /// The peer copies the changing input of each sum in this order.
    StageUpdates([u8; 2]),

    /// Both blocks meet, after which the peer can read the rows.
    Publish,

    /// The first block issues the reduction and adds its result to global memory.
    Reduce,

    /// The peer updates the sums in this order.
    Update([u8; 2]),

    /// Both blocks meet, after which the first block can overwrite the rows.
    Release,
}

/// Exit operations of the first block and its peer, followed by local retirement.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum WholeProductDrain {
    /// The first block waits for its last global accumulation.
    WaitReductions,

    /// The peer converts and stores both sums.
    StoreSums,

    /// Each block invalidates its barriers and releases its tensor memory.
    Retire,
}

/// An operation before verification. A projection copy names the instruction that loads the changing input.
/// An update copy names the product that will consume it.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
enum Action<P = InstructionId, L = InstructionId> {
    /// See [`WholeProductBlocks::stage_invariants`].
    StageInvariants,

    /// See [`WholeProductBlocks::initialize_sums`].
    InitializeSums,

    /// See [`WholeProductBlocks::join`].
    Join,

    /// See [`WholeProductBlocks::stage_projection`].
    StageProjection(L),

    /// See [`WholeProductBlocks::project`].
    Project(P),

    /// See [`WholeProductBlocks::write_rows`].
    WriteRows,

    /// See [`WholeProductBlocks::stage_updates`].
    StageUpdates([P; 2]),

    /// See [`WholeProductBlocks::publish`].
    Publish,

    /// See [`WholeProductBlocks::reduce`].
    Reduce(P),

    /// See [`WholeProductBlocks::update`].
    Update(P),

    /// See [`WholeProductBlocks::release`].
    Release,

    /// See [`WholeProductBlocks::wait_reductions`].
    WaitReductions,

    /// See [`WholeProductBlocks::store_sums`].
    StoreSums,

    /// See [`WholeProductBlocks::retire`].
    Retire,
}

impl Action {
    /// Returns the instruction this action issues, if any.
    fn product(self) -> Option<InstructionId> {
        match self {
            Self::Project(id) | Self::Reduce(id) | Self::Update(id) => Some(id),
            Self::StageInvariants
            | Self::InitializeSums
            | Self::Join
            | Self::StageProjection(_)
            | Self::WriteRows
            | Self::StageUpdates(_)
            | Self::Publish
            | Self::Release
            | Self::WaitReductions
            | Self::StoreSums
            | Self::Retire => None,
        }
    }
}

/// The library order. A downstream author supplies product and load handles. Automatic selection already
/// knows the corresponding instruction identities and uses the same order without building a work index.
fn library_order<P: Copy, L>([u, v, p, q, d]: [P; 5], [x, y]: [L; 2]) -> [Action<P, L>; ACTIONS] {
    [
        Action::StageInvariants,
        Action::InitializeSums,
        Action::Join,
        Action::StageProjection(x),
        Action::Project(u),
        Action::StageProjection(y),
        Action::Project(v),
        Action::WriteRows,
        Action::StageUpdates([p, q]),
        Action::Publish,
        Action::Reduce(d),
        Action::Update(p),
        Action::Update(q),
        Action::Release,
        Action::WaitReductions,
        Action::StoreSums,
        Action::Retire,
    ]
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use ryft_core::RegionId;

    use crate::kernels::gpu::scheduling::work::LoopWork;
    use crate::kernels::gpu::tests::{projection_definition, shared_product_loops};

    use super::*;

    /// Provides two products for checking the ordering rules before admission assigns their roles.
    fn work() -> LoopWork {
        let definition = projection_definition::<1, 32, 1>(32, 32);
        LoopWork::new(&definition.verify().unwrap()).unwrap()
    }

    /// Provides the same instruction positions as [`work`] in a kernel with wider tiles.
    fn foreign_work() -> LoopWork {
        let definition = projection_definition::<1, 32, 1>(32, 64);
        LoopWork::new(&definition.verify().unwrap()).unwrap()
    }

    /// Checks the first invalid action and its position in the portable kernel.
    #[track_caller]
    fn assert_invalid(order: Result<WholeProductOrder, Error>, instruction: InstructionId, expected: &str) {
        let Err(Error::Instruction { location, source }) = order else { panic!("expected a located error") };
        assert_eq!(location.instruction(), instruction);
        assert!(matches!(*source, Error::Invalid { message } if message == expected));
    }

    #[test]
    fn test_whole_product_order_new() {
        let work = work();
        let step = work.entry().only_loop().unwrap();
        let missing = WholeProductOrder::new(&step, |blocks| blocks.stage_invariants());
        let first = step.body().product(0).unwrap().instruction();
        assert_invalid(missing, first, "missing product in whole-product order");

        let long = WholeProductOrder::new(&step, |blocks| {
            for _ in 0..=ACTIONS {
                blocks.join()?;
            }
            Ok(())
        });
        assert_invalid(long, step.instruction(), "an whole-product schedule has at most 17 actions");

        let work = LoopWork::new(&shared_product_loops().verify().unwrap()).unwrap();
        let step = work.entry().loop_at(0).unwrap();
        let ambiguous = WholeProductOrder::new(&step, |_| unreachable!());
        assert_invalid(ambiguous, step.instruction(), "a two-block product schedule requires a single entry loop");
    }

    #[test]
    fn test_whole_product_blocks_stage_projection() {
        let (work, foreign) = (work(), foreign_work());
        let step = work.entry().only_loop().unwrap();
        let other = foreign.entry().only_loop().unwrap().body().load(0).unwrap();
        let foreign = WholeProductOrder::new(&step, |blocks| blocks.stage_projection(&other));
        assert_invalid(foreign, other.instruction(), "load belongs to a different kernel or use of the loop body");
    }

    #[test]
    fn test_whole_product_blocks_project() {
        let (work, foreign) = (work(), foreign_work());
        let step = work.entry().only_loop().unwrap();
        let other = foreign.entry().only_loop().unwrap().body().product(0).unwrap();
        let foreign = WholeProductOrder::new(&step, |blocks| blocks.project(&other));
        assert_invalid(foreign, other.instruction(), "product belongs to a different kernel or use of the loop body");

        let product = step.body().product(0).unwrap();
        let duplicate = WholeProductOrder::new(&step, |blocks| {
            blocks.project(&product)?;
            blocks.project(&product)
        });
        assert_invalid(duplicate, product.instruction(), "product was already issued");
    }

    #[test]
    fn test_whole_product_blocks_stage_updates() {
        let work = work();
        let step = work.entry().only_loop().unwrap();
        let product = step.body().product(1).unwrap();
        let duplicate = WholeProductOrder::new(&step, |blocks| blocks.stage_updates([&product, &product]));
        assert_invalid(duplicate, product.instruction(), "each update requires its own staged input");
    }

    #[test]
    fn test_whole_product_blocks_stage_at() {
        let work = work();
        let step = work.entry().only_loop().unwrap();
        let first = step.body().load(0).unwrap();
        let second = step.body().load(1).unwrap();
        let stage = |load, offset| {
            WholeProductOrder::new(&step, |blocks| {
                blocks.stage_at(&first, SharedOffset::new(65536))?;
                blocks.stage_at(load, SharedOffset::new(offset))
            })
        };

        assert_invalid(stage(&first, 131072), first.instruction(), "the peer already stages this tile");
        assert_invalid(
            stage(&second, 65536),
            second.instruction(),
            &format!("load `{}` already reserves peer bytes 65536..131072", first.instruction()),
        );
        assert_invalid(
            stage(&second, 0),
            second.instruction(),
            "peer input at byte 0 must start at one of [65536, 131072]",
        );

        let late = WholeProductOrder::new(&step, |blocks| {
            blocks.publish()?;
            blocks.stage_at(&first, SharedOffset::new(65536))
        });
        assert_invalid(late, first.instruction(), "reserve the peer input before publication");
    }

    #[test]
    fn test_whole_product_blocks_update_at() {
        let work = work();
        let step = work.entry().only_loop().unwrap();
        let product = step.body().product(1).unwrap();
        let narrow = WholeProductOrder::new(&step, |blocks| blocks.update_at(&product, TensorColumn::new(0)?));
        assert_invalid(narrow, product.instruction(), "an whole-product sum requires 128 rows and 128 or 256 columns");
    }

    #[test]
    fn test_whole_product_plan_new() {
        let [u, v, p, q, d, x, y] = [0, 1, 2, 3, 4, 5, 6].map(|index| InstructionId::new(RegionId::new(0), index));
        let plan = WholeProductPlan::new([u, v, p, q, d], [x, y], 128, &LoopSchedule::Auto).unwrap();
        assert_eq!(
            plan.steps(),
            &[
                WholeProductStep::Project([0, 1]),
                WholeProductStep::StageUpdates([0, 1]),
                WholeProductStep::Publish,
                WholeProductStep::Reduce,
                WholeProductStep::Update([0, 1]),
                WholeProductStep::Release,
            ]
        );
    }

    #[test]
    fn test_whole_product_plan_resolve() {
        let [u, v, p, q, d, x, y] = [0, 1, 2, 3, 4, 5, 6].map(|index| InstructionId::new(RegionId::new(0), index));
        let products = [u, v, p, q, d];
        let loads = [x, y];
        let verify = |actions: &[Action]| WholeProductPlan::resolve(actions, products, loads, 128, [None; 2]);

        // A projection and update can have identical shapes. The copy and both uses must still match by identity.
        let wrong = library_order([u, p, v, q, d], loads);
        assert_eq!(verify(&wrong), Err((p, "expected a projection before publishing rows")));
        let wrong = library_order(products, [y, x]);
        assert_eq!(verify(&wrong), Err((y, "the staged tile must supply the changing input of the next projection")));
        let wrong = library_order([u, v, p, d, q], loads);
        assert_eq!(verify(&wrong), Err((d, "expected the inputs of both running sums")));
        let wrong = wrong.map(
            |action| {
                if let Action::StageUpdates(_) = action { Action::StageUpdates([p, q]) } else { action }
            },
        );
        assert_eq!(verify(&wrong), Err((q, "expected the product added to a global tile")));

        // Each rendezvous protects different writes. Omitting one must fail even if every product is present.
        for (missing, location, reason) in [
            (Action::Join, u, "both blocks must finish setup and join before the first projection"),
            (
                Action::WriteRows,
                u,
                "stage each projection immediately before issuing it, then write the rows to the peer",
            ),
            (Action::Publish, p, "publish the transformed rows before the peer reads them"),
            (Action::Release, p, "release the rows after both updates and the reduction"),
        ] {
            let mut actions = library_order(products, loads).to_vec();
            actions.retain(|&action| action != missing);
            assert_eq!(verify(&actions), Err((location, reason)));
        }
    }
}
