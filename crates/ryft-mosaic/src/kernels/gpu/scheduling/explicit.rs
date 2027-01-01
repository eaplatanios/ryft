//! Attaches a schedule to one verified kernel. The builder borrows the work index while the author selects loads and
//! products. The finished schedule owns only the source digest, instruction identities and physical choices. Cloning
//! a compiler binding therefore keeps neither the original program nor the author's closure alive.

use std::collections::BTreeMap;
use std::num::NonZeroUsize;
use std::ops::Range;
use std::sync::Arc;

use ryft_core::{ArrayIrOperation, ArrayIrType, ArrayOperation, InstructionId, Operation, Typed, ValueId};
use ryft_kernels::{GridExecution, KernelExtension, KernelOperation, VerifiedKernel};

use crate::kernels::gpu::scheduling::groups::{GroupOrder, ProductGroups};
use crate::kernels::gpu::scheduling::issues::MatrixOrder;
use crate::kernels::gpu::scheduling::placement::{SharedOffset, SplitProductOffset, SplitProductPlacement};
use crate::kernels::gpu::scheduling::single_block::{ClaimProgress, SingleBlockOrder, SingleBlockProducts};
use crate::kernels::gpu::scheduling::split_products::{FragmentJoin, ProjectionCopyOrder, SplitProductOrder};
use crate::kernels::gpu::scheduling::wgmma::{WgmmaGroups, WgmmaOrder};
use crate::kernels::gpu::scheduling::whole_products::WholeProductOrder;
use crate::kernels::gpu::scheduling::work::{
    LoopWork, WorkLoad, WorkLoop, WorkProduct, WorkRegion, WorkRow, WorkStore,
};
use crate::kernels::gpu::scheduling::{LoopSchedule, ProductSchedule};
use crate::kernels::gpu::{
    Error, GpuExtension, GpuOperation, Launch, MAXIMUM_COPY_GROUPS, Options, Target, TmemOperation, source_hash,
};

/// When the row warps publish the inputs of two split-product updates.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum RowPublication {
    /// Publish the second input as soon as the first projection completes. Admission requires that the input can be
    /// computed independently of the second projection. When the copy order permits, the default dense schedule
    /// advances both projections of the next iteration at 128 channels and the first projection at 256 channels.
    Early,

    /// Wait for both projections before publishing either input. Block-scaled updates require this order because they
    /// share a single transfer of both inputs' scales.
    Together,
}

/// An owned schedule for [`LoopSchedule::Explicit`]. Its source identity includes the loop hints. Applying it to a
/// different kernel or changing those hints fails admission, even when the parameter types agree.
///
/// [`Self::ordinary`] keeps the usual lowering of every instruction. Each of its `with_*` methods adds one independent
/// choice, in any order. They also extend the schedule returned by
/// [`ExplicitKernel::trace`](crate::kernels::gpu::ExplicitKernel::trace), which already holds the launch and the warp
/// roles of that kernel. This example requires a ring of two tiles for one load and distributes the grid dynamically.
///
/// ```rust
/// # use ryft_mosaic::kernels::gpu::{Error, Options, scheduling::{LoopWork, Schedule}};
/// # fn options(work: &LoopWork) -> Result<Options, Error> {
/// let load = work.entry().only_loop()?.body().load(0)?;
/// let schedule = Schedule::ordinary(work)
///     .with_copies(|copies| copies.stage(&load, 2, None))?
///     .with_dynamic_grid()?;
/// # Ok(Options::default().with_loop_schedule(schedule))
/// # }
/// ```
///
/// Use [`Self::single_block`] to order the products of one block, or [`Self::whole_products`] and
/// [`Self::split_products`] to divide work between blocks. A product schedule owns the copies and the row warps of its
/// loops, so it rejects the choices of an ordinary schedule. The compiler chooses a compatible launch unless
/// [`Options::with_launch`] pins one.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Schedule {
    /// Digest of the kernel and its loop hints, from [`LoopWork::source_hash`]. Every instruction identity in the
    /// assignment is meaningful only for a kernel with this digest.
    source: [u8; 32],

    /// Choices of the schedule. Clones share them until a `with_*` method changes one of the copies.
    assignment: Arc<Assignment>,
}

impl Schedule {
    /// Starts a schedule that lowers every instruction as usual. It makes no choice of its own, so it generates the
    /// same code as [`LoopSchedule::Ordinary`] until a `with_*` method adds one.
    #[inline]
    pub fn ordinary(work: &LoopWork) -> Self {
        Self::new(work, Assignment::Ordinary(OrdinaryChoices::default()))
    }

    /// Orders the projections and update of each single-block loop in the entry region. The closure runs once. For
    /// example, in a loop with a single running sum, issue the update of the preceding iteration before projecting the
    /// next one.
    ///
    /// ```rust
    /// # use ryft_mosaic::kernels::gpu::{Error, scheduling::{LoopWork, Schedule}};
    /// # fn schedule(work: &LoopWork) -> Result<Schedule, Error> {
    /// let body = work.entry().only_loop()?.body();
    /// Schedule::single_block(work, |pipeline| {
    ///     pipeline.update(&body.update(0)?.product())?;
    ///     for projection in body.projections() {
    ///         pipeline.project(&projection)?;
    ///     }
    ///     Ok(())
    /// })
    /// # }
    /// ```
    ///
    /// # Errors
    ///
    /// Propagates errors from `build` and rejects missing loops or products. Admission checks the requested roles,
    /// dependencies and number of copy stages.
    #[inline]
    pub fn single_block(
        work: &LoopWork,
        build: impl FnOnce(&mut SingleBlockProducts<'_>) -> Result<(), Error>,
    ) -> Result<Self, Error> {
        Ok(Self::new(work, Assignment::SingleBlock(SingleBlockProducts::build(work, build)?)))
    }

    /// Assigns the two projections and the reduction to the first block and the two sums to its peer, in the given
    /// order. Use [`ProductSchedule::WholeProducts`] for the library's order. Admission checks the products, their
    /// input sharing, the initial sums and the final stores.
    #[inline]
    pub fn whole_products(order: WholeProductOrder) -> Self {
        Self { source: *order.source_hash(), assignment: Arc::new(Assignment::WholeProducts(order)) }
    }

    /// Divides all five products between the two blocks and chooses when the second update can start. Use
    /// [`SplitProductPlacement::default`] to keep the built-in locations. Pin tensor columns with
    /// [`SplitProductPlacement::new`] for 128 projection rows or [`SplitProductPlacement::sharing_reduction`] for 256
    /// projection rows.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Invalid`] unless `step` is the only loop in the entry region. Admission checks the product
    /// dependencies, including whether the requested publication order is legal.
    pub fn split_products(
        step: &WorkLoop<'_>,
        publication: RowPublication,
        placement: SplitProductPlacement,
    ) -> Result<Self, Error> {
        step.validate_only_entry_loop()?;
        Ok(Self::new(
            step.work(),
            Assignment::SplitProducts(SplitProductChoices {
                instruction: step.instruction(),
                publication,
                placement,
                verify: true,
                order: None,
                matrix_order: None,
                row_fragments: None,
                fragment_join: FragmentJoin::AfterEvaluation,
                projection_mask: false,
                release_by_warp: false,
                slots: Vec::new(),
                overlapped_stores: false,
                initialize_with_updates: None,
                row_releases: false,
                row_copies: None,
                first_copies: Vec::new(),
                joint_copies: Vec::new(),
                copy_orders: Vec::new(),
            }),
        ))
    }

    /// Binds the launch of an explicit kernel even when it uses the entire block for every instruction.
    pub(crate) fn launch(
        work: &LoopWork,
        launch: Launch,
        assignments: Vec<(Range<usize>, Range<u32>)>,
        copy_warp: bool,
    ) -> Result<Self, Error> {
        let choices = OrdinaryChoices { launch: Some(launch), copy_warp, ..OrdinaryChoices::default() };
        let schedule = Self::new(work, Assignment::Ordinary(choices));

        if assignments.is_empty() {
            return Ok(schedule);
        }

        if launch.blocks_per_cluster() != 1 {
            return Err(Error::Invalid { message: "warp assignments require one block per cluster".into() });
        }

        let entry = work.entry();
        schedule.with_rows(launch.threads_per_block(), |roles| {
            for (instructions, warps) in assignments {
                let first = InstructionId::new(entry.id(), instructions.start);
                let before = roles.rows.len();
                roles.assign_region(&entry, instructions, &warps, false)?;
                if roles.rows.len() == before {
                    return Err(work.invalid(
                        Some(first),
                        "a warp role requires a computation, a reference access, an atomic update, a copy or a wait"
                            .into(),
                    ));
                }
            }

            Ok(())
        })
    }

    /// Binds the assignment to the kernel indexed by `work`.
    fn new(work: &LoopWork, assignment: Assignment) -> Self {
        Self { source: *work.source_hash(), assignment: Arc::new(assignment) }
    }

    /// Chooses the loads that must run ahead in one or more ordinary loops. The closure runs once. Other loops retain
    /// the kernel's pipeline settings. The compiler can prefetch additional eligible loads at the same depth.
    ///
    /// # Errors
    ///
    /// Rejects a product schedule, a second set of copies and an empty request, and propagates errors from `build`.
    /// Admission checks that every selected load has a stable source and a known future address. When two blocks
    /// share a program, each selected tile must also support a bulk transfer.
    pub fn with_copies(mut self, build: impl FnOnce(&mut Copies<'_>) -> Result<(), Error>) -> Result<Self, Error> {
        let choices = Self::ordinary_choices(&mut self.assignment, "copy rings")?;
        if !choices.loops.is_empty() {
            return Err(Error::Invalid { message: "the schedule already selects copy rings".into() });
        }

        build(&mut Copies { source: &self.source, loops: &mut choices.loops })?;
        if choices.loops.is_empty() {
            return Err(Error::Invalid { message: "a copy schedule requires at least one tile load".into() });
        }

        Ok(self)
    }

    /// Requests an asynchronous L2 prefetch of an entry-region tile at the start of each grid point. The first thread
    /// of the first block issues the hint. It visits all selected tiles in instruction order, independently of the
    /// order of the requests. The GPU can ignore the hint, so the kernel still performs the load. A prefetch allocates
    /// no shared storage, needs no wait and has no effect on host interpretation.
    ///
    /// # Errors
    ///
    /// Rejects a product schedule, a load from another kernel or inside a loop and a second prefetch of the same load.
    /// Admission requires a complete, contiguous read-only parameter window without reference transforms. The tile must
    /// itself be contiguous and fully in bounds at a constant offset. Its address and 32-bit byte count must be
    /// multiples of 16. The target must support `cp.async.bulk.prefetch` (PTX 8.0 or later).
    pub fn with_prefetch(mut self, load: &WorkLoad<'_>) -> Result<Self, Error> {
        let choices = Self::ordinary_choices(&mut self.assignment, "an L2 prefetch")?;
        load.work().validate_source(&self.source, load.instruction())?;
        if !load.path().is_empty() {
            return Err(load.invalid("an L2 prefetch requires a load in the entry region"));
        }

        let Err(position) = choices.prefetches.binary_search(&load.instruction()) else {
            return Err(load.invalid("the tile load already has an L2 prefetch"));
        };

        choices.prefetches.insert(position, load.instruction());

        Ok(self)
    }

    /// Orders any number of products and tile stores in a bounded loop. Each product keeps its inputs and each sum
    /// keeps its arithmetic. The compiler moves pure producers with their consumers and plans storage for the resulting
    /// order. [Copy rings](Self::with_copies) retain their loads and depths, and [warp roles](Self::with_rows) keep
    /// referring to the original rows. A register strip must remain contiguous after reordering.
    ///
    /// # Errors
    ///
    /// Rejects a product schedule, a second order, a loop from another kernel, a missing, duplicate or foreign product
    /// or store, a violated dependency and any change to the order of effects. Admission requires that the body has a
    /// single caller.
    pub fn with_groups(
        mut self,
        step: &WorkLoop<'_>,
        build: impl FnOnce(&mut ProductGroups<'_>) -> Result<(), Error>,
    ) -> Result<Self, Error> {
        let choices = Self::ordinary_choices(&mut self.assignment, "product groups")?;
        step.work().validate_source(&self.source, step.instruction())?;
        if choices.groups.is_some() {
            return Err(step.invalid("the schedule already specifies a product order"));
        }
        choices.groups = Some(GroupOrder::new(step, build)?);
        Ok(self)
    }

    /// Divides selected array computations among whole warps of one block. The kernel can contain native instructions
    /// such as [`GpuOperation::WarpMma`]. Each assignment writes a shared tile. All warps meet before another
    /// assignment can consume the output. Copies retain their original participants.
    ///
    /// # Errors
    ///
    /// Rejects a product schedule, a second assignment, an empty assignment and a block that is not one to 32 whole
    /// warps or differs from the launch of the explicit kernel. Propagates errors from `build`. Admission checks the
    /// launch, arithmetic and shared memory requirements of the selected instructions.
    pub fn with_rows(
        mut self,
        threads_per_block: u32,
        build: impl FnOnce(&mut WarpRoles<'_>) -> Result<(), Error>,
    ) -> Result<Self, Error> {
        let choices = Self::ordinary_choices(&mut self.assignment, "warp roles")?;
        if !choices.rows.is_empty() {
            return Err(Error::Invalid { message: "the schedule already assigns row warps".into() });
        }

        let requested = match Launch::new(threads_per_block) {
            Ok(launch) if threads_per_block.is_multiple_of(32) => launch,
            _ => return Err(Error::Invalid { message: "a row schedule requires one to 32 whole warps".into() }),
        };

        let launch = *choices.launch.get_or_insert(requested);
        if launch != requested {
            return Err(Error::Invalid {
                message: format!(
                    "warp roles for one block of {threads_per_block} threads cannot run on {}",
                    describe_launch(launch)
                ),
            });
        }

        build(&mut WarpRoles { source: &self.source, threads_per_block, rows: &mut choices.rows })?;
        if choices.rows.is_empty() {
            return Err(Error::Invalid { message: "a row schedule requires at least one instruction".into() });
        }

        Ok(self)
    }

    /// Sets the issue, commit and wait order for an explicit Hopper warpgroup product. The closure runs once while
    /// building the schedule. The product retains its input order and accumulator. This overrides the pipeline depth
    /// for this product alone. Call it again to choose the groups of another product. An order that matches the
    /// pipeline depth generates the same code and is absent from the compiler report.
    ///
    /// This example commits two instructions together. The product contracts 32 `BF16` or 64 `FP8` elements.
    ///
    /// ```rust
    /// # use ryft_mosaic::kernels::gpu::{Error, scheduling::{LoopWork, Schedule}};
    /// # fn schedule(work: &LoopWork) -> Result<Schedule, Error> {
    /// let product = work.entry().product(0)?;
    /// Schedule::ordinary(work).with_wgmma(&product, |groups| {
    ///     groups.issue()?;
    ///     groups.issue()?;
    ///     groups.commit()?;
    ///     groups.wait(0)
    /// })
    /// # }
    /// ```
    ///
    /// # Errors
    ///
    /// Rejects a product schedule, a foreign or repeated product and an incomplete contraction. Propagates
    /// [group errors](WgmmaGroups) and requires a final commit and wait for all outstanding groups.
    pub fn with_wgmma(
        mut self,
        product: &WorkProduct<'_>,
        build: impl FnOnce(&mut WgmmaGroups<'_>) -> Result<(), Error>,
    ) -> Result<Self, Error> {
        let choices = Self::ordinary_choices(&mut self.assignment, "WGMMA groups")?;
        let id = product.instruction();
        product.work().validate_source(&self.source, id)?;
        if choices.wgmma.contains_key(&id) {
            return Err(product.work().invalid(Some(id), "the warpgroup product already has a commit order".into()));
        }
        choices.wgmma.insert(id, WgmmaOrder::new(product, build)?);
        Ok(self)
    }

    /// Lets each cluster claim the work of another cluster that has yet to start. The launch covers the whole grid.
    /// As a cluster runs its current programs, it asks the GPU to cancel a pending cluster. Success gives it the
    /// canceled cluster's coordinates. Failure ends the loop once the current programs finish. Sequential axes stay
    /// together.
    ///
    /// This uses cluster launch control on SM 100 or later with a non-empty grid. A cluster can consist of one block
    /// or, on targets supporting multicast, up to four pairs. Each pair uses its own logical coordinates. Unlike
    /// [persistent workers](ryft_kernels::KernelSchedule::with_persistent_workers), this sets no limit on the number
    /// of clusters that can run. The host interpreter visits the same grid in its usual order.
    ///
    /// All roles in a cluster share each claim, including [warp roles](Self::with_rows) and the threads that the
    /// compiler dedicates to copies, products or stores. The compiler allocates the claim state and reuses it only
    /// after every role has read it, so one kernel body describes the work of all roles. Warp roles finish a claim
    /// together before the next one starts. Only the roles that the compiler creates can work on different claims at
    /// the same time.
    ///
    /// With tensor memory, prefer clusters of one or two blocks. The pairs of a larger cluster meet after each claim
    /// while they keep their tensor memory columns. In theory, two such clusters on the same processors can each hold
    /// columns that the other one needs before its pairs can meet, and then neither finishes. No run has shown this so
    /// far.
    ///
    /// # Errors
    ///
    /// Rejects a product schedule. Admission checks the target and the grid.
    #[inline]
    pub fn with_dynamic_grid(mut self) -> Result<Self, Error> {
        Self::ordinary_choices(&mut self.assignment, "a dynamic grid")?.dynamic_grid = true;
        Ok(self)
    }

    /// Lets the copy issuer of a [single-block schedule](Self::single_block) claim another program after issuing the
    /// current program's inputs. This keeps another block free to start that work while the copy issuer is still busy.
    /// By default all threads read the response after the program drains. See [`Self::with_independent_progress`] to
    /// let roles advance separately. Failure ends the loop. The initial launch covers the entire grid.
    ///
    /// # Errors
    ///
    /// Requires one entry loop in a single-block schedule. Admission requires a non-empty parallel grid, a target
    /// supporting [dynamic grids](Self::with_dynamic_grid), one block per program and room for a 16-byte response and
    /// an 8-byte barrier alongside all other shared allocations.
    pub fn with_dynamic_grid_after_inputs(mut self) -> Result<Self, Error> {
        let Assignment::SingleBlock(orders) = Arc::make_mut(&mut self.assignment) else {
            return Err(Error::Invalid {
                message: "claiming work after input issue requires a single-block schedule".into(),
            });
        };
        if orders.len() != 1 {
            return Err(Error::Invalid {
                message: "claiming work after input issue requires exactly one entry loop".into(),
            });
        }
        orders.values_mut().next().unwrap().enable_claims();
        Ok(self)
    }

    /// Lets each warp role advance to the next program once its own work finishes. Roles read the same grid response
    /// and acknowledge it before the copy issuer can replace it. The pipeline retains its tensor memory and barriers
    /// across programs. Each producer must still wait for the previous consumers of its storage.
    ///
    /// # Errors
    ///
    /// Requires [`Self::with_dynamic_grid_after_inputs`] first. Admission requires a paired pipeline in one block with
    /// staged invariant inputs and dedicated storage.
    pub fn with_independent_progress(mut self) -> Result<Self, Error> {
        let Some(progress) = self.claim_progress_mut() else {
            return Err(Error::Invalid {
                message: "independent progress requires a single-block grid claim after input issue".into(),
            });
        };
        if *progress == ClaimProgress::Together {
            *progress = ClaimProgress::Independent { continuous_inputs: false, output_panel_releases: false };
        }
        Ok(self)
    }

    /// Keeps the input ring live across successful grid claims. The copy issuer waits for each slot's previous
    /// consumers before replacing it and drains the ring only when claims end.
    ///
    /// # Errors
    ///
    /// Requires [`Self::with_independent_progress`] first. Admission requires a single paired loop with staged
    /// invariant inputs and dedicated storage for the ring.
    pub fn with_continuous_inputs(mut self) -> Result<Self, Error> {
        let Some(ClaimProgress::Independent { continuous_inputs, .. }) = self.claim_progress_mut() else {
            return Err(Error::Invalid { message: "continuous inputs require independent progress".into() });
        };
        *continuous_inputs = true;
        Ok(self)
    }

    /// Releases each shared output panel for the next program as soon as its transfer finishes reading that panel. The
    /// store issuer waits for all global writes when grid claims end. The default waits for all writes of each program
    /// before releasing its panels.
    ///
    /// # Errors
    ///
    /// Requires [`Self::with_independent_progress`] first. Admission requires disjoint write-only output windows and
    /// one release barrier per panel.
    pub fn with_output_panel_releases(mut self) -> Result<Self, Error> {
        let Some(ClaimProgress::Independent { output_panel_releases, .. }) = self.claim_progress_mut() else {
            return Err(Error::Invalid { message: "output panel releases require independent progress".into() });
        };
        *output_panel_releases = true;
        Ok(self)
    }

    /// Lets the next grid start while this one writes its results. Every thread waits for prior grids before reading
    /// inputs and signals before the selected tile store. A dependent grid can begin its own setup at that point, but
    /// it must still wait for this grid to finish before accessing its outputs.
    ///
    /// The runtime decides whether the grids overlap. Make this choice for each kernel in the chain so that the
    /// launcher can opt into programmatic stream serialization. Host interpretation keeps the calls sequential.
    ///
    /// # Errors
    ///
    /// Rejects a product schedule, a store from another kernel or inside a loop and a second store. Admission requires
    /// a non-empty parallel grid.
    pub fn with_dependent_launch(mut self, store: &WorkStore<'_>) -> Result<Self, Error> {
        let choices = Self::ordinary_choices(&mut self.assignment, "a dependent launch")?;
        let id = store.instruction();

        store.work().validate_source(&self.source, id)?;

        if !store.path().is_empty() {
            return Err(store.work().invalid(Some(id), "a dependent launch requires an entry tile store".into()));
        }

        if choices.launch_store.is_some() {
            return Err(store.work().invalid(Some(id), "the schedule already launches dependents".into()));
        }

        choices.launch_store = Some(id);

        Ok(self)
    }

    /// Tests the barrier of each explicit [tensor memory wait](super::super::TmemOperation::Wait) before suspending
    /// the waiting thread. If the product or scale copy finished while the block ran independent work, the test
    /// acquires the result without blocking. Otherwise the thread waits as usual.
    ///
    /// The thread retires the barrier and publishes the result to the block on either path. Readiness never enters the
    /// array program, so the host interpreter can execute the original waits.
    ///
    /// # Errors
    ///
    /// Rejects a product schedule. Admission requires at least one explicit wait in a non-empty grid.
    pub fn with_barrier_tests(mut self) -> Result<Self, Error> {
        Self::ordinary_choices(&mut self.assignment, "barrier tests")?.barrier_tests = true;
        Ok(self)
    }

    /// Redistributes registers between two warpgroups at block entry. Each limit is the final number of registers per
    /// thread in one group. For example, `[192, 64]` gives threads `0..128` the 64 registers per thread that threads
    /// `128..256` release from an initial allocation of 128. Use [warp roles](Self::with_rows) to assign the more
    /// demanding work to the larger group.
    ///
    /// Admission requires one block of 256 threads per cluster and support for
    /// [`setmaxnreg`](https://docs.nvidia.com/cuda/parallel-thread-execution/#miscellaneous-instructions-setmaxnreg).
    /// The compiler reports the required initial allocation and both limits under `unverified_register_limits`.
    /// [Host interpretation](super::super::Compiler::interpret) rejects this unchecked schedule.
    ///
    /// # Errors
    ///
    /// Rejects a product schedule and a second pair of limits. The limits must differ and lie in `24..=256`.
    /// Both limits and their average must be multiples of eight.
    ///
    /// # Safety
    ///
    /// Every launch must start with the average of the two limits allocated per thread. Check the native compiler's
    /// register allocation for the final kernel. An incorrect initial allocation can make a change run in the wrong
    /// direction, which is undefined behavior, or leave a warpgroup waiting indefinitely for registers.
    pub unsafe fn with_register_limits(mut self, limits: [u16; 2]) -> Result<Self, Error> {
        let choices = Self::ordinary_choices(&mut self.assignment, "register limits")?;
        if choices.register_limits.is_some() {
            return Err(Error::Invalid { message: "the schedule already limits registers".into() });
        }

        let [first, second] = limits;
        if first == second
            || limits.iter().any(|limit| !(24..=256).contains(limit) || !limit.is_multiple_of(8))
            || !first.midpoint(second).is_multiple_of(8)
        {
            return Err(Error::Invalid {
                message: format!(
                    "register limits must differ, be multiples of 8 in 24..=256 and average a multiple of 8, \
                     got {limits:?}",
                ),
            });
        }

        choices.register_limits = Some(limits);

        Ok(self)
    }

    /// Allows unchecked [register arithmetic](super::super::NativeBlock) in this kernel only. The checks on storage,
    /// reference accesses, completion and barriers still apply. The caller trusts the declaration of every intrinsic.
    /// The compiler reports the number of unchecked calls under `unverified_native_code`. The host interpreter refuses
    /// to evaluate them.
    ///
    /// # Errors
    ///
    /// Rejects a product schedule.
    #[inline]
    pub fn with_unverified_native_code(mut self) -> Result<Self, Error> {
        Self::ordinary_choices(&mut self.assignment, "unverified native code")?.native_code = true;
        Ok(self)
    }

    /// Assigns the setup, transfers, row exchange, reduction and drain of both blocks of a split-product schedule. This
    /// order includes all copy transactions. Use [`Self::with_matrix_order`] to choose the matrix instructions
    /// separately.
    ///
    /// # Errors
    ///
    /// Rejects a different loop or schedule family and a second order.
    pub fn with_split_product_order(mut self, order: SplitProductOrder) -> Result<Self, Error> {
        let choices = Self::split_product_choices(&mut self.assignment, "a split-product order")?;
        if order.source_hash() != &self.source || order.instruction() != choices.instruction {
            return Err(Error::Invalid { message: "the split-product order belongs to a different loop".into() });
        }

        if choices.order.is_some() {
            return Err(Error::Invalid { message: "the schedule already has a split-product order".into() });
        }

        choices.order = Some(order);

        Ok(self)
    }

    /// Replaces the split-product matrix warp's default issue order. The copy, row and reduction warps retain their
    /// schedules. Admission checks panel coverage, slot lifetimes and the waits between all four roles together.
    ///
    /// # Errors
    ///
    /// Rejects a different loop or schedule family and a second order.
    pub fn with_matrix_order(mut self, order: MatrixOrder) -> Result<Self, Error> {
        let choices = Self::split_product_choices(&mut self.assignment, "a matrix order")?;
        if order.source_hash() != &self.source || order.instruction() != choices.instruction {
            return Err(Error::Invalid { message: "the matrix order belongs to a different loop".into() });
        }

        if choices.matrix_order.is_some() {
            return Err(Error::Invalid { message: "the schedule already has a matrix order".into() });
        }

        choices.matrix_order = Some(order);

        Ok(self)
    }

    /// Processes each projection's rows in fragments of `columns` elements per thread. The row warps pack the second
    /// projection in two stages. Each warp publishes its packed values before it stages the outgoing quadrant in shared
    /// memory.
    ///
    /// # Errors
    ///
    /// Requires two distinct products of the selected loop, early publication, dependency verification and one choice
    /// of 32 columns. Admission checks that the products are the dense `BF16` projections in order and that both
    /// advance before the reduction with a join of the readers of all 256 rows.
    pub fn with_row_fragments(mut self, projections: [&WorkProduct<'_>; 2], columns: usize) -> Result<Self, Error> {
        let choices = Self::split_product_choices(&mut self.assignment, "row fragmentation")?;
        if choices.row_fragments.is_some() {
            return Err(Error::Invalid { message: "the schedule already specifies row fragments".into() });
        }
        if !choices.verify || choices.publication != RowPublication::Early || columns != 32 {
            return Err(Error::Invalid {
                message: "row fragments require verification, early publication and 32 columns per thread".into(),
            });
        }

        for projection in projections {
            let id = projection.instruction();
            projection.work().validate_source(&self.source, id)?;
            if projection.path() != [choices.instruction] {
                return Err(projection.work().invalid(Some(id), "the projection belongs to a different loop".into()));
            }
        }

        let ids = projections.map(|projection| projection.instruction());
        if ids[0] == ids[1] {
            return Err(Error::Invalid { message: "row fragments require two distinct projections".into() });
        }

        choices.row_fragments = Some((ids, columns));
        Ok(self)
    }

    /// Joins readers immediately after each tensor load of the second projection. The row warps then read the
    /// fragment's shared inputs and evaluate its expression before writing packed values. By default, the join follows
    /// that evaluation. Both orders protect the shared inputs until publication.
    ///
    /// # Errors
    ///
    /// Call once after [`Self::with_row_fragments`]. Incompatible with [`Self::with_shared_fragment_join`].
    pub fn with_fragment_read_joins(mut self) -> Result<Self, Error> {
        let choices = Self::split_product_choices(&mut self.assignment, "fragment read joins")?;
        if choices.row_fragments.is_none() {
            return Err(Error::Invalid { message: "fragment read joins require row fragments".into() });
        }
        choices.set_fragment_join(FragmentJoin::BeforeEvaluation)?;
        Ok(self)
    }

    /// Reads the low half of the second projection before the first publication join. That join orders the reads before
    /// packed stores. The high half needs no additional join. Each warp releases both stores together.
    ///
    /// # Errors
    ///
    /// Call once after [`Self::with_row_fragments`]. Incompatible with [`Self::with_fragment_read_joins`].
    pub fn with_shared_fragment_join(mut self) -> Result<Self, Error> {
        let choices = Self::split_product_choices(&mut self.assignment, "a shared fragment join")?;
        if choices.row_fragments.is_none() {
            return Err(Error::Invalid { message: "a shared fragment join requires row fragments".into() });
        }
        choices.set_fragment_join(FragmentJoin::Shared)?;
        Ok(self)
    }

    /// Moves the mask in `x - select(p, y, +inf)` to the projection, yielding `select(p, x, -inf) - y`.
    ///
    /// Calling this method asserts that the projection products and row shifts are finite even on masked lanes. The
    /// shifts must remain finite after any scaling for the exponential. Otherwise moving the mask can introduce or
    /// suppress a NaN.
    ///
    /// # Errors
    ///
    /// Call once for the first projection selected by [`Self::with_row_fragments`]. Admission checks that the
    /// subtraction and its mask have the required dataflow.
    pub fn with_projection_mask(mut self, projection: &WorkProduct<'_>) -> Result<Self, Error> {
        let choices = self.first_fragmented_projection(projection, "a projection mask")?;
        if choices.projection_mask {
            return Err(Error::Invalid { message: "the schedule already specifies a projection mask".into() });
        }
        choices.projection_mask = true;
        Ok(self)
    }

    /// Releases the upper columns of the first projection to the preceding reduction as soon as every warp has read its
    /// fragments. Each warp signals independently after its two reads. All row warps still join before the first packed
    /// store can overwrite another warp's source columns.
    ///
    /// # Errors
    ///
    /// Requires the first projection selected by [`Self::with_row_fragments`] and rejects a second request.
    pub fn with_projection_read_release(mut self, projection: &WorkProduct<'_>) -> Result<Self, Error> {
        let choices = self.first_fragmented_projection(projection, "a projection read release")?;
        if choices.release_by_warp {
            return Err(Error::Invalid { message: "the schedule already specifies a projection read release".into() });
        }
        choices.release_by_warp = true;
        Ok(self)
    }

    /// Binds the changing input of a split-product projection to a shared slot. The compiler can exchange two
    /// equal-sized slots. Any update reusing that storage moves with it. Split projections alternate slots, so `offset`
    /// selects the first iteration.
    ///
    /// # Errors
    ///
    /// Rejects a load from another loop, a duplicate pin and a different schedule family. Admission requires a distinct
    /// dense input at one of the compatible offsets listed in `product_placement`.
    pub fn with_projection_slot(mut self, load: &WorkLoad<'_>, offset: SplitProductOffset) -> Result<Self, Error> {
        let choices = Self::split_product_choices(&mut self.assignment, "a projection slot")?;
        let id = load.instruction();

        load.work().validate_source(&self.source, id)?;

        if load.path() != [choices.instruction] {
            return Err(load.invalid("the load belongs to a different loop"));
        }

        let Err(position) = choices.slots.binary_search_by_key(&id, |&(load, _)| load) else {
            return Err(load.invalid("the projection load already has a slot"));
        };

        if choices.slots.len() == 2 {
            return Err(load.invalid("a split-product schedule has only two projection slots"));
        }

        if choices.slots.iter().any(|&(_, other)| other == offset) {
            return Err(load.invalid(format!("two projection slots cannot start at byte {}", offset.bytes())));
        }

        choices.slots.insert(position, (id, offset));

        Ok(self)
    }

    /// Stages each running sum after its last update while the reduction drains. Sums are stored in update issue order,
    /// starting with sum one. Retirement still waits for both stores.
    ///
    /// # Errors
    ///
    /// Call once on a verified split-product schedule with [first-visit initialization](Self::initialize_with_updates).
    /// Both sums must use terminal additions on dense 256-by-128 `BF16` products. The fixed input slots must be free
    /// after the first final update. An explicit store order must agree with update order `[1, 0]`.
    pub fn with_overlapped_stores(mut self) -> Result<Self, Error> {
        let choices = Self::split_product_choices(&mut self.assignment, "an overlapped store request")?;
        if !choices.verify {
            return Err(Error::Invalid { message: "overlapped stores require dependency verification".into() });
        }
        if choices.overlapped_stores {
            return Err(Error::Invalid { message: "the schedule already specifies overlapped stores".into() });
        }
        choices.overlapped_stores = true;
        Ok(self)
    }

    /// Lets the first matrix visit initialize both zero sums instead of clearing them before the loop. Pass the two
    /// updates in either order. Later visits accumulate as usual. An empty loop still returns zero for both sums.
    ///
    /// # Errors
    ///
    /// Requires a verified split-product schedule and both updates of its loop. Call once. Admission requires wide
    /// dense `BF16` products that cover both zero-initialized destinations.
    pub fn initialize_with_updates(mut self, updates: [&WorkProduct<'_>; 2]) -> Result<Self, Error> {
        let choices = Self::split_product_choices(&mut self.assignment, "update initialization")?;
        if !choices.verify {
            return Err(Error::Invalid { message: "update initialization requires dependency verification".into() });
        }
        if choices.initialize_with_updates.is_some() {
            return Err(Error::Invalid { message: "the schedule already specifies update initialization".into() });
        }
        for product in updates {
            let id = product.instruction();
            product.work().validate_source(&self.source, id)?;
            if product.path() != [choices.instruction] {
                return Err(product.work().invalid(Some(id), "the product belongs to a different loop".into()));
            }
        }
        let body = updates[0].region();
        let mut ids = updates.map(|product| product.instruction());
        ids.sort_unstable();
        let mut expected = body.updates().map(|update| update.product().instruction());
        let pair = [expected.next(), expected.next()];
        if ids[0] == ids[1] || !ids.iter().all(|id| pair.contains(&Some(*id))) || expected.next().is_some() {
            return Err(Error::Invalid { message: "expected both running sums' updates".into() });
        }
        choices.initialize_with_updates = Some(Box::new(ids));
        Ok(self)
    }

    /// Issues one row load after each projection transaction. Pass the two staged loads in the order their values are
    /// first needed by the row publications. Each load has a separate completion so the first publication can proceed
    /// while the second copy is in flight.
    ///
    /// # Errors
    ///
    /// Requires a verified split-product schedule with early publication and two distinct loads of its loop. Call once.
    /// Admission checks both advancing `BF16` projections, publication in 32-column fragments and the first use of each
    /// load, including predicate dependencies.
    pub fn with_row_copies(mut self, loads: [&WorkLoad<'_>; 2]) -> Result<Self, Error> {
        let choices = Self::split_product_choices(&mut self.assignment, "a row copy request")?;
        if choices.row_copies.is_some() {
            return Err(Error::Invalid { message: "the schedule already specifies row copies".into() });
        }
        if !choices.verify || choices.publication != RowPublication::Early {
            return Err(Error::Invalid { message: "row copies require verification and early publication".into() });
        }
        for load in loads {
            load.work().validate_source(&self.source, load.instruction())?;
            if load.path() != [choices.instruction] {
                return Err(load.invalid("the load belongs to a different loop"));
            }
        }
        let ids = loads.map(|load| load.instruction());
        if ids[0] == ids[1] {
            return Err(loads[1].invalid("row copies require two distinct loads"));
        }
        choices.row_copies = Some(Box::new(ids));
        Ok(self)
    }

    /// Gives each row copy a local release barrier. The copy warp waits for the corresponding publication join before
    /// reusing the completion on the next visit.
    ///
    /// # Errors
    ///
    /// Requires [`Self::with_row_copies`] first. Admission checks the fragment joins, the last use of each input and
    /// space for two additional barriers per block.
    pub fn with_row_releases(mut self) -> Result<Self, Error> {
        let choices = Self::split_product_choices(&mut self.assignment, "a row release request")?;
        if choices.row_copies.is_none() {
            return Err(Error::Invalid { message: "row releases require independent row copies".into() });
        }
        choices.row_releases = true;
        Ok(self)
    }

    /// Stages an invariant input in the copy warp on the first iteration of a non-empty loop. A projection's left input
    /// shares the completion of its changing input. A reduction's right input uses a separate completion made available
    /// by a [joint copy](Self::with_joint_copy).
    ///
    /// # Errors
    ///
    /// Requires a verified split-product schedule. Call once per distinct product of its loop. Admission checks the
    /// product's role, the invariant input and the available completions.
    pub fn with_first_copy(mut self, product: &WorkProduct<'_>) -> Result<Self, Error> {
        let choices = Self::split_product_choices(&mut self.assignment, "a first copy")?;
        let id = choices.copy_product(&self.source, product)?;
        let Err(position) = choices.first_copies.binary_search(&id) else {
            return Err(product.work().invalid(Some(id), "the product already has a first copy".into()));
        };
        choices.first_copies.insert(position, id);
        Ok(self)
    }

    /// Issues the changing inputs of a projection and an update together on every iteration. Both consumers wait for
    /// the same completion. A [first copy](Self::with_first_copy) of the projection joins that transaction only on the
    /// first iteration.
    ///
    /// # Errors
    ///
    /// Requires a verified split-product schedule and two distinct products of its loop. Each product can belong to
    /// only one joint copy. Admission checks their roles, storage and dependencies.
    pub fn with_joint_copy(mut self, projection: &WorkProduct<'_>, update: &WorkProduct<'_>) -> Result<Self, Error> {
        let choices = Self::split_product_choices(&mut self.assignment, "a joint copy")?;
        let first = choices.copy_product(&self.source, projection)?;
        let second = choices.copy_product(&self.source, update)?;
        if first == second {
            return Err(update.work().invalid(Some(second), "a joint copy requires two distinct products".into()));
        }
        for id in [first, second] {
            if choices.joint_copies.iter().any(|&(a, b)| id == a || id == b) {
                return Err(projection.work().invalid(Some(id), "the product already belongs to a joint copy".into()));
            }
        }
        let position = choices.joint_copies.partition_point(|&(id, _)| id < first);
        choices.joint_copies.insert(position, (first, second));
        Ok(self)
    }

    /// Chooses which input the split-product copy warp stages first for every panel of `projection`. A streamed
    /// projection stages both inputs together. The two copies fill distinct slots and signal the same barrier. With no
    /// explicit order, the changing input goes first. A [split-product order](Self::with_split_product_order) instead
    /// orders whole transactions.
    ///
    /// # Errors
    ///
    /// Rejects a product from another loop, a duplicate choice, more than two selections and a different schedule
    /// family. Admission requires a projection with two streamed inputs. A resident or block-scaled input has no
    /// matching copy.
    pub fn with_projection_copy_order(
        mut self,
        projection: &WorkProduct<'_>,
        order: ProjectionCopyOrder,
    ) -> Result<Self, Error> {
        let choices = Self::split_product_choices(&mut self.assignment, "a projection copy order")?;
        let id = projection.instruction();

        let invalid = |message: &str| projection.work().invalid(Some(id), message.into());

        projection.work().validate_source(&self.source, id)?;

        if projection.path() != [choices.instruction] {
            return Err(invalid("the projection belongs to a different loop"));
        }

        let Err(position) = choices.copy_orders.binary_search_by_key(&id, |&(product, _)| product) else {
            return Err(invalid("the projection already has a copy order"));
        };

        if choices.copy_orders.len() == 2 {
            return Err(invalid("a split-product schedule has only two projections"));
        }

        choices.copy_orders.insert(position, (id, order));
        Ok(self)
    }

    /// Skips the dependency proof for a split-product schedule with explicit role and matrix orders. Admission still
    /// checks the selected instructions, transactions, target and storage. The report records `unverified` under
    /// `split_product_protocol`.
    ///
    /// # Errors
    ///
    /// Requires both orders for this split-product schedule. Overlapped stores, update initialization, row fragments
    /// and explicit row, first and joint copies always require verification.
    ///
    /// # Safety
    ///
    /// Before launching the kernel, ensure that all waits observe the intended generation and that every transfer and
    /// matrix operation completes before its result is consumed or its storage is reused, including across loop
    /// iterations and during the drain. A violation can deadlock the device or cause a data race.
    pub unsafe fn without_protocol_verification(mut self) -> Result<Self, Error> {
        let choices = Self::split_product_choices(&mut self.assignment, "an unverified protocol")?;
        if choices.row_fragments.is_some() {
            return Err(Error::Invalid { message: "row fragments require dependency verification".into() });
        }
        if choices.overlapped_stores {
            return Err(Error::Invalid { message: "overlapped stores require dependency verification".into() });
        }
        if choices.initialize_with_updates.is_some() {
            return Err(Error::Invalid { message: "update initialization requires dependency verification".into() });
        }
        if choices.row_copies.is_some() {
            return Err(Error::Invalid { message: "row copies require dependency verification".into() });
        }
        if !choices.first_copies.is_empty() || !choices.joint_copies.is_empty() {
            return Err(Error::Invalid { message: "first and joint copies require dependency verification".into() });
        }
        if choices.order.is_none() || choices.matrix_order.is_none() {
            return Err(Error::Invalid {
                message: "skipping verification requires explicit split-product and matrix orders".into(),
            });
        }
        choices.verify = false;
        Ok(self)
    }

    /// Whether the copy issuer drains the ring only after the final claim.
    pub(crate) fn continuous_inputs(&self) -> bool {
        let Assignment::SingleBlock(orders) = self.assignment() else { return false };
        orders.values().any(|order| {
            matches!(order.claim_progress(), Some(ClaimProgress::Independent { continuous_inputs: true, .. }))
        })
    }

    /// Whether the store issuer releases each panel independently of the global write.
    pub(super) fn output_panel_releases(&self) -> bool {
        let Assignment::SingleBlock(orders) = self.assignment() else { return false };
        orders.values().any(|order| order.output_panel_releases())
    }

    /// Whether each warp role advances independently after a successful grid claim.
    pub(crate) fn independent_progress(&self) -> bool {
        let Assignment::SingleBlock(orders) = self.assignment() else { return false };
        orders.values().any(|order| order.independent_progress())
    }

    /// Whether a single-copy-issuer branch must claim the next program after the loop's input transfers.
    pub(crate) fn claims_after_inputs(&self) -> bool {
        let Assignment::SingleBlock(orders) = self.assignment() else { return false };
        orders.values().any(|order| order.claim_progress().is_some())
    }

    /// Returns the choices that the library orders must follow to keep the row, copy and matrix warps in sync.
    pub(super) fn split_product_settings(&self, step: &WorkLoop<'_>) -> Result<&SplitProductChoices, Error> {
        let Assignment::SplitProducts(choices) = self.assignment.as_ref() else {
            return Err(step.invalid("the library orders require a split-product schedule"));
        };

        if step.work().source_hash() != &self.source || step.instruction() != choices.instruction {
            return Err(step.invalid("the split-product schedule belongs to a different loop"));
        }

        Ok(choices)
    }

    /// Returns the resolved request, which the compiler reads through the queries of [`LoopSchedule`].
    pub(super) fn assignment(&self) -> &Assignment {
        &self.assignment
    }

    /// Returns the family whose admission rules and launch constraints apply to this request.
    pub(crate) fn family(&self) -> &LoopSchedule {
        match self.assignment.as_ref() {
            Assignment::Ordinary(_) => &LoopSchedule::Ordinary,
            Assignment::SingleBlock(_) => &LoopSchedule::Products(ProductSchedule::SingleBlock),
            Assignment::WholeProducts(_) => &LoopSchedule::Products(ProductSchedule::WholeProducts),
            Assignment::SplitProducts(_) => &LoopSchedule::Products(ProductSchedule::SplitProducts),
        }
    }

    /// Returns the exact launch recorded by explicit tracing or a warp assignment.
    pub(crate) fn required_launch(&self) -> Option<Launch> {
        match self.assignment() {
            Assignment::Ordinary(choices) => choices.launch,
            Assignment::SingleBlock(_) | Assignment::WholeProducts(_) | Assignment::SplitProducts(_) => None,
        }
    }

    /// Checks the requested roles and launch against the target and grid. Each selected copy must also have a unique
    /// path from the entry region because the emitter assigns storage to the region itself.
    pub(crate) fn validate<Extension: GpuExtension>(
        &self,
        kernel: &VerifiedKernel<'_, Extension>,
        target: &Target,
        launch: Launch,
    ) -> Result<(), Error> {
        self.validate_source(kernel)?;
        let body = kernel.definition().body();
        let grid = kernel.definition().operation().grid();
        let empty = grid.parallel_count() == Some(0);
        if self.claims_after_inputs() {
            if empty || grid.axes().iter().any(|axis| axis.execution() == GridExecution::Sequential) {
                return Err(Error::Invalid {
                    message: "claiming work after input issue requires a non-empty grid of parallel axes".into(),
                });
            }
            OrdinaryChoices::validate_dynamic_grid(target, launch)?;
        }
        match self.assignment.as_ref() {
            Assignment::Ordinary(choices) => {
                if choices.dynamic_grid {
                    if empty {
                        return Err(Error::Invalid {
                            message: "a dynamic grid requires at least one parallel program".into(),
                        });
                    }

                    OrdinaryChoices::validate_dynamic_grid(target, launch)?;
                }

                if let Some(required) = choices.launch
                    && launch != required
                {
                    return Err(Error::Invalid {
                        message: format!("the schedule requires {}", describe_launch(required)),
                    });
                }

                let mut waits = false;
                let mut uses = vec![0usize; body.regions().len()];
                for (_, instruction) in body.entry_region_ref().instructions_in_closure() {
                    if let KernelOperation::Extension(extension) = instruction.operation() {
                        waits |= extension.operation() == GpuOperation::Tmem(TmemOperation::Wait.into());
                    }

                    for region in instruction.regions() {
                        uses[region.index()] += 1;
                    }
                }

                if choices.barrier_tests && (empty || !waits) {
                    return Err(Error::Invalid {
                        message: "a barrier test requires an explicit tensor memory wait in a non-empty grid".into(),
                    });
                }

                if choices.register_limits.is_some() {
                    if empty || launch.blocks_per_cluster() != 1 || launch.threads_per_block() != 256 {
                        return Err(Error::Invalid {
                            message:
                                "register limits require a non-empty grid with one block of 256 threads per cluster"
                                    .into(),
                        });
                    }

                    if !matches!(target.compute_capability(), (9..=12, 0) | (10, 1))
                        || target.ptx_version().is_some_and(|version| version < (8, 0))
                    {
                        return Err(Error::Invalid {
                            message:
                                "register limits require an architecture supporting `setmaxnreg` and PTX 8.0 or later"
                                    .into(),
                        });
                    }
                }

                if let Some(id) = choices.launch_store
                    && (empty
                        || grid.axes().iter().any(|axis| axis.execution() != GridExecution::Parallel)
                        || target.ptx_version().is_some_and(|version| version < (7, 8)))
                {
                    let instruction = body.instruction(id)?;
                    return Err(Error::Unsupported {
                        operation: instruction.operation().name(),
                        reason: "dependent launch requires a non-empty parallel grid and PTX 7.8 or later".into(),
                    }
                    .at_instruction(id, instruction.provenance()));
                }

                // Products and dense literals have their own issuers.
                for &id in choices.rows.keys() {
                    let instruction = body.instruction(id)?;
                    let assignable = match instruction.operation() {
                        KernelOperation::Portable(ArrayIrOperation::Array(operation)) => {
                            instruction.outputs().len() == 1
                                && !matches!(
                                    operation,
                                    ArrayOperation::Constant(_) | ArrayOperation::Dot(_) | ArrayOperation::ScaledDot(_)
                                )
                        }
                        operation => WarpRoles::is_access(operation),
                    };
                    if !assignable {
                        return Err(Error::Unsupported {
                            operation: instruction.operation().name(),
                            reason:
                                "a warp role requires an array output, a reference access, an atomic update, a copy \
                                 or a wait"
                                    .into(),
                        }
                        .at_instruction(id, instruction.provenance()));
                    }
                }

                let copies = choices.loops.values().map(|step| ("copy", step.path.as_slice()));
                let rows = choices.rows.values().map(|role| ("row", role.path.as_slice()));
                let products = choices.groups.iter().map(|order| ("product group", order.path()));
                let matrices = choices.wgmma.values().map(|order| ("WGMMA product", order.path()));
                for (kind, path) in copies.chain(rows).chain(products).chain(matrices) {
                    for &id in path {
                        let instruction = body.instruction(id)?;
                        let shared = match instruction.operation() {
                            KernelOperation::Portable(ArrayIrOperation::Condition(_)) => {
                                instruction.regions().iter().any(|region| uses[region.index()] != 1)
                            }
                            _ => uses[instruction.regions()[1].index()] != 1,
                        };
                        if shared {
                            return Err(Error::Invalid {
                                message: format!("a scheduled {kind} requires a region with a unique use"),
                            }
                            .at_instruction(id, instruction.provenance()));
                        }
                    }
                }
            }
            Assignment::SingleBlock(_) | Assignment::WholeProducts(_) | Assignment::SplitProducts(_) => {
                // The builders checked the entry loop against this exact source. Those of single-block and
                // whole-product schedules also checked its products, while admission checks the products of a
                // split-product schedule.
            }
        }

        Ok(())
    }

    /// Only a single entry loop can claim work after issuing inputs.
    fn claim_progress_mut(&mut self) -> Option<&mut ClaimProgress> {
        let Assignment::SingleBlock(orders) = Arc::make_mut(&mut self.assignment) else { return None };
        orders.values_mut().next()?.claim_progress_mut()
    }

    /// Validates the source and loop before comparing the local projection index.
    fn first_fragmented_projection(
        &mut self,
        projection: &WorkProduct<'_>,
        request: &str,
    ) -> Result<&mut SplitProductChoices, Error> {
        let choices = Self::split_product_choices(&mut self.assignment, request)?;
        let id = projection.instruction();
        projection.work().validate_source(&self.source, id)?;
        let Some(([first, _], _)) = choices.row_fragments else {
            return Err(Error::Invalid { message: format!("{request} requires row fragments") });
        };
        if projection.path() != [choices.instruction] || id != first {
            return Err(projection.work().invalid(Some(id), "expected the first fragmented projection".into()));
        }
        Ok(choices)
    }

    /// Opens the choices of an ordinary schedule. This borrows only the assignment, so that a builder can compare its
    /// handles with the source digest at the same time.
    fn ordinary_choices<'a>(
        assignment: &'a mut Arc<Assignment>,
        choice: &str,
    ) -> Result<&'a mut OrdinaryChoices, Error> {
        let Assignment::Ordinary(choices) = Arc::make_mut(assignment) else {
            return Err(Error::Invalid { message: format!("a product schedule does not support {choice}") });
        };
        Ok(choices)
    }

    /// Opens the choices of a split-product schedule in the same way as [`Self::ordinary_choices`].
    fn split_product_choices<'a>(
        assignment: &'a mut Arc<Assignment>,
        choice: &str,
    ) -> Result<&'a mut SplitProductChoices, Error> {
        let Assignment::SplitProducts(choices) = Arc::make_mut(assignment) else {
            return Err(Error::Invalid { message: format!("{choice} requires a split-product schedule") });
        };
        Ok(choices)
    }

    /// Rejects stale plans before using an instruction or atom index. The digest covers types, the regions of each
    /// instruction and their bindings.
    fn validate_source<Extension: KernelExtension>(&self, kernel: &VerifiedKernel<'_, Extension>) -> Result<(), Error> {
        if self.source != source_hash(kernel)? {
            return Err(Error::Invalid {
                message: "the loop schedule belongs to a different kernel or loop configuration".into(),
            });
        }

        Ok(())
    }
}

/// Copy requirements for one kernel. [`Schedule::with_copies`] gives the closure exclusive access to the builder.
/// Each loop shares a single depth among all of its loads.
pub struct Copies<'o> {
    /// Digest of the scheduled kernel. Loads of any other kernel are rejected.
    source: &'o [u8; 32],

    /// Rings requested so far, keyed by the instruction of the loop whose body contains the loads.
    loops: &'o mut BTreeMap<InstructionId, CopyLoop>,
}

impl Copies<'_> {
    /// Requires a ring of `stages` tiles for `load`. With `None` the compiler chooses its location. A pinned ring
    /// starts at exactly `offset` and uses one contiguous slot per stage. Sequential loops can share their rings
    /// after the previous loop drains. An inner loop cannot overwrite its parent's ring.
    ///
    /// # Errors
    ///
    /// Rejects a foreign or duplicate handle, a load outside a counted loop with a bounded trip count, a depth outside
    /// `2..=8` or above the iteration bound, or a conflict with another request or the loop's stage annotation.
    pub fn stage(&mut self, load: &WorkLoad<'_>, stages: usize, offset: Option<SharedOffset>) -> Result<(), Error> {
        load.work().validate_source(self.source, load.instruction())?;

        let step = load
            .region()
            .enclosing_loop()
            .ok_or_else(|| load.invalid("only a loop body can stage a tile load"))?;

        if !(2..=MAXIMUM_COPY_GROUPS).contains(&stages) {
            let message = format!("a copy ring requires between 2 and {MAXIMUM_COPY_GROUPS} stages, got {stages}");
            return Err(step.invalid(message));
        }

        let Some(iterations) = step.copy_iterations() else {
            return Err(step.invalid("a copy ring requires a counted loop with a bounded trip count"));
        };

        if stages > iterations {
            let message = format!("a ring of {stages} stages exceeds the loop's bound of {iterations} iterations");
            return Err(step.invalid(message));
        }

        if let Some(hint) = step.pipeline_stages()
            && hint.get() != stages
        {
            return Err(step.invalid(format!("the kernel requires {hint} stages for this loop, got {stages}")));
        }

        let stages = NonZeroUsize::new(stages).unwrap();
        let request = self.loops.entry(step.instruction()).or_insert_with(|| CopyLoop {
            path: load.path().to_vec(),
            stages,
            loads: BTreeMap::new(),
        });

        if request.path != load.path() {
            return Err(step.invalid("the schedule already selects this loop through another path"));
        }

        if request.stages != stages {
            return Err(step.invalid(format!("the loop already has a ring of {} stages, got {stages}", request.stages)));
        }

        if request.loads.contains_key(&load.instruction()) {
            return Err(load.invalid("a tile load can only be scheduled once"));
        }

        request.loads.insert(load.instruction(), (load.output().id(), offset));

        Ok(())
    }
}

/// Selects participants for array computations in an ordinary launch. Warp indices start at zero. For instance,
/// in a 128-thread block, `1..3` assigns threads 32 through 95. The other 64 threads join the publication barrier
/// without evaluating the expression.
pub struct WarpRoles<'o> {
    /// Digest of the scheduled kernel. Rows of any other kernel are rejected.
    source: &'o [u8; 32],

    /// Threads in the only block of each cluster. This is a multiple of 32 and bounds the warp indices of every role.
    threads_per_block: u32,

    /// Roles assigned so far, keyed by the instruction that they evaluate. Each instruction has at most one role.
    rows: &'o mut BTreeMap<InstructionId, RowRole>,
}

impl WarpRoles<'_> {
    /// Assigns `row` to the given warps. They divide its flattened output in row-major order and each thread advances
    /// by the number of participating threads. The compiler checks that the operation can run without a barrier inside
    /// the role.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Invalid`] at the instruction for an empty or out-of-bounds range, an instruction from a
    /// different kernel or a second assignment of the same instruction.
    #[inline]
    pub fn assign(&mut self, warps: Range<u32>, row: &WorkRow<'_>) -> Result<(), Error> {
        self.assign_strip(warps, 1, std::slice::from_ref(row))
    }

    /// Assigns one array computation or a chain of consecutive pointwise operations to the same warps. A thread
    /// evaluates `columns` adjacent elements of one row at a time. It keeps the intermediate outputs in registers
    /// and publishes the last one to shared memory. For example, four columns of a 128-column matrix give each
    /// warp a full row.
    ///
    /// Each intermediate output must feed only the next operation, without broadcasting. This lets the compiler
    /// evaluate the chain at its last instruction without moving any reference access or repeating arithmetic.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::assign`] and rejects an empty chain, non-consecutive operations, chains longer
    /// than eight or widths other than one, two, four or eight. Admission checks the shapes and uses of each output.
    pub fn assign_strip(&mut self, warps: Range<u32>, columns: usize, rows: &[WorkRow<'_>]) -> Result<(), Error> {
        let Some(first) = rows.first() else {
            return Err(Error::Invalid { message: "a row strip requires at least one operation".into() });
        };

        let start = first.instruction();
        for (offset, row) in rows.iter().enumerate() {
            let id = row.instruction();
            row.work().validate_source(self.source, id)?;
            self.validate_warps(row.region(), id, &warps)?;

            let invalid = |message: &str| row.work().invalid(Some(id), message.into());

            if !matches!(columns, 1 | 2 | 4 | 8) {
                return Err(invalid("a row strip must span one, two, four or eight columns"));
            }

            if offset >= 8 {
                return Err(invalid("a row strip has at most eight operations"));
            }

            if id != InstructionId::new(start.region(), start.index() + offset) || row.path() != first.path() {
                return Err(invalid("a row strip requires consecutive operations in one region"));
            }

            if self.rows.contains_key(&id) {
                return Err(invalid("a row can only be assigned once"));
            }
        }

        for (offset, row) in rows.iter().enumerate() {
            let role = RowRole {
                path: row.path().to_vec(),
                instruction: row.instruction(),
                warps: warps.clone(),
                columns,
                publish: offset + 1 == rows.len(),
            };
            self.rows.insert(row.instruction(), role);
        }

        Ok(())
    }

    /// Keep control flow outside the warp predicate. The whole block evaluates the same scalar condition, then
    /// selected warps fill each output on that path. All threads reach each publication barrier, even in a loop
    /// with a data-dependent exit. Visit the predicate too so a role cannot hide an effect in the condition.
    fn assign_region(
        &mut self,
        region: &WorkRegion<'_>,
        instructions: Range<usize>,
        warps: &Range<u32>,
        predicate: bool,
    ) -> Result<(), Error> {
        for index in instructions {
            let id = InstructionId::new(region.id(), index);
            let instruction = &region.body().instructions()[index];
            let invalid = |message: &str| region.work().invalid(Some(id), message.into());
            let unsupported =
                || invalid("expected arithmetic, a reference access, an atomic update, a copy, a wait or control flow");
            match instruction.operation() {
                KernelOperation::Portable(
                    ArrayIrOperation::Array(ArrayOperation::Constant(_))
                    | ArrayIrOperation::Dimension(_)
                    | ArrayIrOperation::DimensionSize(_)
                    | ArrayIrOperation::DimensionFromScalar(_)
                    | ArrayIrOperation::DimensionToScalar(_)
                    | ArrayIrOperation::Compare(_),
                ) => {}
                KernelOperation::Portable(ArrayIrOperation::Array(_)) => {
                    let row = region.row_at(index).ok_or_else(unsupported)?;

                    // Loop counters and scalar bounds can be held in registers by every thread.
                    let control = !region.path().is_empty()
                        && instruction.outputs().iter().chain(instruction.inputs()).all(|atom| {
                            let value = region.body().atoms()[atom.index()].r#type();
                            matches!(value.as_ref(), ArrayIrType::Array(array) if array.rank() == 0)
                        });
                    if !predicate && !control {
                        self.assign(warps.clone(), &row)?;
                    }
                }
                KernelOperation::TileStore(store) if store.is_reduction() => {
                    return Err(invalid("a deferred reduction cannot finish inside a warp role"));
                }
                operation if Self::is_access(operation) => {
                    if predicate {
                        return Err(invalid("a loop predicate cannot perform a memory operation in a warp role"));
                    }

                    self.validate_warps(region, id, warps)?;

                    let role = RowRole {
                        path: region.path().to_vec(),
                        instruction: id,
                        warps: warps.clone(),
                        columns: 1,
                        publish: true,
                    };

                    if self.rows.insert(id, role).is_some() {
                        return Err(invalid("a memory operation can only be assigned once"));
                    }
                }
                KernelOperation::Portable(
                    operation @ (ArrayIrOperation::Condition(_) | ArrayIrOperation::While(_)),
                ) => {
                    for (index, &child) in instruction.regions().iter().enumerate() {
                        let nested = region.nested(id, child);
                        let condition = index == 0 && matches!(operation, ArrayIrOperation::While(_));
                        self.assign_region(
                            &nested,
                            0..nested.body().instructions().len(),
                            warps,
                            predicate || condition,
                        )?;
                    }
                }
                _ => return Err(unsupported()),
            }
        }

        Ok(())
    }

    /// Only strict updates have a completion point at the instruction. A deferred reduction can outlive the role.
    fn is_access(operation: &KernelOperation<impl GpuExtension>) -> bool {
        match operation {
            KernelOperation::AsyncCopy(_)
            | KernelOperation::Wait(_)
            | KernelOperation::Portable(
                ArrayIrOperation::ReferenceRead(_)
                | ArrayIrOperation::ReferenceWrite(_)
                | ArrayIrOperation::ReferenceAtomicAddUpdate(_),
            ) => true,
            KernelOperation::TileStore(store) => store.is_atomic() && !store.is_reduction(),
            KernelOperation::Extension(extension) => {
                matches!(extension.operation(), GpuOperation::Atomic(_))
            }
            _ => false,
        }
    }

    /// Checks that the selected warps exist in the block.
    fn validate_warps(&self, region: &WorkRegion<'_>, id: InstructionId, warps: &Range<u32>) -> Result<(), Error> {
        let count = self.threads_per_block / 32;
        if warps.is_empty() || warps.end > count {
            let message = format!("expected a non-empty range of warps in `0..{count}`, got `{warps:?}`");
            return Err(region.work().invalid(Some(id), message));
        }
        Ok(())
    }
}

/// Physical work per participating thread. Only the last instruction of a strip publishes a shared tile.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct RowRole {
    /// Enclosing regions, which disambiguate a row before admission checks for shared bodies.
    path: Vec<InstructionId>,

    /// Position of the row in the submitted kernel. It stays the same when product groups move the row, while the key
    /// of [`OrdinaryChoices::rows`] follows the new position.
    instruction: InstructionId,

    /// Warps of the block that evaluate the row, counted from zero. The range is never empty.
    warps: Range<u32>,

    /// Adjacent elements of one matrix row that a thread evaluates at a time, which is one, two, four or eight. All
    /// instructions of a strip share this width.
    columns: usize,

    /// Whether all warps join after this instruction to publish its output or memory operation. This is `false` for all
    /// instructions of a strip except the last, because the others keep their outputs in registers.
    publish: bool,
}

impl RowRole {
    /// Returns the position in the submitted kernel, before any product groups moved the row.
    pub(crate) fn instruction(&self) -> InstructionId {
        self.instruction
    }

    /// Returns the participating warps in block order.
    pub(crate) fn warps(&self) -> &Range<u32> {
        &self.warps
    }

    /// Returns the number of adjacent columns each thread evaluates at a time.
    pub(crate) fn columns(&self) -> usize {
        self.columns
    }

    /// Whether all warps join after this instruction to publish its result or reference write.
    pub(crate) fn publishes(&self) -> bool {
        self.publish
    }
}

/// Independent choices for the ordinary walk. A choice left at its default preserves the original lowering.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) struct OrdinaryChoices {
    /// Blocks per cluster and threads per block of an explicit kernel or its warp roles.
    launch: Option<Launch>,

    /// Order of the products and stores in one loop. [`ordered`] applies it before any other choice.
    groups: Option<GroupOrder>,

    /// Copy rings, keyed by the instruction of their loop.
    loops: BTreeMap<InstructionId, CopyLoop>,

    /// Commit order of each selected warpgroup product.
    wgmma: BTreeMap<InstructionId, WgmmaOrder>,

    /// Warps that evaluate each assigned instruction.
    rows: BTreeMap<InstructionId, RowRole>,

    /// Entry loads to prefetch into L2, in instruction order.
    prefetches: Vec<InstructionId>,

    /// Whether the final warp issues the explicit copies of a warp-specialized pipeline.
    copy_warp: bool,

    /// Whether the launch needs a cancellation response and its completion barrier.
    dynamic_grid: bool,

    /// Entry store before which every thread signals the next grid.
    launch_store: Option<InstructionId>,

    /// Whether to test the current phase of each explicit tensor memory completion barrier.
    barrier_tests: bool,

    /// Registers per thread in warpgroup order.
    register_limits: Option<[u16; 2]>,

    /// Whether the kernel can contain user-declared intrinsics.
    native_code: bool,
}

impl OrdinaryChoices {
    /// Checks whether the target can claim another cluster's work and distribute its coordinates to all blocks.
    pub(crate) fn validate_dynamic_grid(target: &Target, launch: Launch) -> Result<(), Error> {
        if target.compute_capability() < (10, 0) || target.ptx_version().is_some_and(|version| version < (8, 6)) {
            return Err(Error::Invalid {
                message: "a dynamic grid requires SM 100 or later and PTX 8.6 or later".into(),
            });
        }

        // Multicast was architecture-specific in PTX 8.6. PTX 8.8 added family targets and PTX 9.0
        // renamed SM 101 to SM 110.
        if launch.blocks_per_cluster() > 1 {
            let multicast = match target.compute_capability() {
                (10, 0) | (10, 1) | (12, 0) => true,
                (10, 3) | (12, 1) => target.ptx_version().is_none_or(|version| version >= (8, 8)),
                (10, 7) => target.ptx_version().is_none_or(|version| version >= (9, 4)),
                (11, 0) => target.ptx_version().is_none_or(|version| version >= (9, 0)),
                _ => false,
            };
            if !multicast {
                return Err(Error::Invalid {
                    message: "a clustered dynamic grid requires cluster launch control multicast".into(),
                });
            }
        }

        Ok(())
    }

    /// Returns whether the caller left all choices except grid scheduling to the ordinary planner.
    pub(crate) fn only_grid(&self) -> bool {
        self == &Self { dynamic_grid: self.dynamic_grid, ..Self::default() }
    }

    /// Returns the required depth of the ring in the loop at `id`, if selected.
    pub(super) fn copy_stages(&self, id: InstructionId) -> Option<NonZeroUsize> {
        self.loops.get(&id).map(|step| step.stages)
    }

    /// Returns the selected loads with their tiles and the requested start of each ring, in program order.
    pub(crate) fn loads(&self) -> impl Iterator<Item = (InstructionId, ValueId, Option<SharedOffset>)> + '_ {
        self.loops
            .values()
            .flat_map(|step| step.loads.iter().map(|(&instruction, &(value, offset))| (instruction, value, offset)))
    }

    /// Returns the commit order of each selected warpgroup product.
    pub(crate) fn wgmma(&self) -> &BTreeMap<InstructionId, WgmmaOrder> {
        &self.wgmma
    }

    /// Drops the commit order of the product `id`, which then follows the groups of its pipeline.
    pub(crate) fn remove_wgmma(&mut self, id: &InstructionId) {
        self.wgmma.remove(id);
    }

    /// Returns the warps that evaluate each assigned instruction.
    pub(crate) fn rows(&self) -> &BTreeMap<InstructionId, RowRole> {
        &self.rows
    }

    /// Returns the entry loads to prefetch into L2, in instruction order.
    pub(crate) fn prefetches(&self) -> &[InstructionId] {
        &self.prefetches
    }

    /// Returns whether the final warp issues the explicit copies of a warp-specialized pipeline.
    pub(crate) fn copy_warp(&self) -> bool {
        self.copy_warp
    }

    /// Returns whether the launch needs a cancellation response and its completion barrier.
    pub(crate) fn dynamic_grid(&self) -> bool {
        self.dynamic_grid
    }

    /// Returns the entry store before which every thread signals the next grid.
    pub(crate) fn launch_store(&self) -> Option<InstructionId> {
        self.launch_store
    }

    /// Returns whether to test the current phase of each explicit tensor memory completion barrier.
    pub(crate) fn barrier_tests(&self) -> bool {
        self.barrier_tests
    }

    /// Returns the registers per thread in warpgroup order.
    pub(crate) fn register_limits(&self) -> Option<[u16; 2]> {
        self.register_limits
    }

    /// Returns whether the kernel can contain user-declared intrinsics.
    pub(crate) fn native_code(&self) -> bool {
        self.native_code
    }
}

/// Choices for a loop whose five products span both blocks.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct SplitProductChoices {
    /// The only loop in the entry region.
    instruction: InstructionId,

    /// When the row warps publish the inputs of the updates.
    publication: RowPublication,

    /// Warp joins, completion barriers and tensor columns.
    placement: SplitProductPlacement,

    /// Whether admission must prove the dependencies between the four roles.
    verify: bool,

    /// Actions of all four roles, or [`None`] for the library order.
    order: Option<SplitProductOrder>,

    /// Actions of the matrix issuer, or [`None`] for the library order.
    matrix_order: Option<MatrixOrder>,

    /// Projection instructions in publication order and the number of columns per thread in one fragment.
    row_fragments: Option<([InstructionId; 2], usize)>,

    /// Where the second projection's readers join before publication.
    fragment_join: FragmentJoin,

    /// Whether the first projection receives the mask before subtracting the row shift.
    projection_mask: bool,

    /// Whether each warp releases the first projection's upper columns independently.
    release_by_warp: bool,

    /// Shared slots of the changing projection inputs in the first iteration, in instruction order.
    slots: Vec<(InstructionId, SplitProductOffset)>,

    /// Whether to stage the sums while the reduction drains.
    overlapped_stores: bool,

    /// Products that initialize their destinations on the first visit, in instruction order.
    initialize_with_updates: Option<Box<[InstructionId; 2]>>,

    /// Whether each publication join releases its row copy independently.
    row_releases: bool,

    /// Row loads in first publication order, when each has its own completion.
    row_copies: Option<Box<[InstructionId; 2]>>,

    /// Products whose invariant inputs are staged on the first iteration, in instruction order.
    first_copies: Vec<InstructionId>,

    /// Products sharing a transfer completion, in projection instruction order.
    joint_copies: Vec<(InstructionId, InstructionId)>,

    /// Order of the two copies in each panel of a projection, in instruction order.
    copy_orders: Vec<(InstructionId, ProjectionCopyOrder)>,
}

impl SplitProductChoices {
    /// Returns when the row warps publish the inputs of the updates.
    pub(crate) fn publication(&self) -> RowPublication {
        self.publication
    }

    /// Returns the warp joins, completion barriers and tensor columns.
    pub(crate) fn placement(&self) -> SplitProductPlacement {
        self.placement
    }

    /// Returns whether admission must prove the dependencies between the four roles.
    pub(crate) fn verify(&self) -> bool {
        self.verify
    }

    /// Returns the actions of all four roles, or [`None`] for the library order.
    pub(crate) fn order(&self) -> Option<&SplitProductOrder> {
        self.order.as_ref()
    }

    /// Returns the actions of the matrix issuer, or [`None`] for the library order.
    pub(crate) fn matrix_order(&self) -> Option<&MatrixOrder> {
        self.matrix_order.as_ref()
    }

    /// Returns the projections and fragment width for staged row publication.
    pub(crate) fn row_fragments(&self) -> Option<([InstructionId; 2], usize)> {
        self.row_fragments
    }

    /// Preserves an explicit join choice across subsequent requests.
    fn set_fragment_join(&mut self, join: FragmentJoin) -> Result<(), Error> {
        let message = match self.fragment_join {
            FragmentJoin::AfterEvaluation => {
                self.fragment_join = join;
                return Ok(());
            }
            FragmentJoin::BeforeEvaluation => "the schedule already specifies fragment read joins",
            FragmentJoin::Shared => "the schedule already specifies a shared fragment join",
        };
        Err(Error::Invalid { message: message.into() })
    }

    /// Returns the join that protects the second projection's readers.
    pub(crate) fn fragment_join(&self) -> FragmentJoin {
        self.fragment_join
    }

    /// Returns whether to mask the first projection instead of its shift.
    pub(crate) fn projection_mask(&self) -> bool {
        self.projection_mask
    }

    /// Returns whether each row warp releases its own projection reads.
    pub(crate) fn release_by_warp(&self) -> bool {
        self.release_by_warp
    }

    /// Returns the shared slots of the changing projection inputs in the first iteration, in instruction order.
    pub(crate) fn slots(&self) -> &[(InstructionId, SplitProductOffset)] {
        &self.slots
    }

    /// Returns whether to stage each sum after its final update.
    pub(crate) fn overlapped_stores(&self) -> bool {
        self.overlapped_stores
    }

    /// Returns the updates requested for first-visit initialization, in instruction order.
    pub(crate) fn initialize_with_updates(&self) -> Option<[InstructionId; 2]> {
        self.initialize_with_updates.as_deref().copied()
    }

    /// Whether the copy warp waits for separate local releases from the row warps.
    pub(crate) fn row_releases(&self) -> bool {
        self.row_releases
    }

    /// Returns the independently staged row loads in first publication order.
    pub(crate) fn row_copies(&self) -> Option<[InstructionId; 2]> {
        self.row_copies.as_deref().copied()
    }

    /// Returns the products that stage their invariant inputs on the first iteration.
    pub(crate) fn first_copies(&self) -> &[InstructionId] {
        &self.first_copies
    }

    /// Returns the projection and update pairs that share a completion on each iteration.
    pub(crate) fn joint_copies(&self) -> &[(InstructionId, InstructionId)] {
        &self.joint_copies
    }

    /// Returns the order of the two copies in each panel of a projection, in instruction order.
    pub(crate) fn copy_orders(&self) -> &[(InstructionId, ProjectionCopyOrder)] {
        &self.copy_orders
    }

    /// Validates the handle before using its local instruction index to group transfers.
    fn copy_product(&self, source: &[u8; 32], product: &WorkProduct<'_>) -> Result<InstructionId, Error> {
        let id = product.instruction();
        product.work().validate_source(source, id)?;
        if product.path() != [self.instruction] {
            return Err(product.work().invalid(Some(id), "the product belongs to a different loop".into()));
        }
        if !self.verify {
            return Err(Error::Invalid { message: "first and joint copies require dependency verification".into() });
        }
        Ok(id)
    }
}

/// A two-block product owns the entry region. Copy rings belong to individual loops in the ordinary walk.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(super) enum Assignment {
    /// Lower every instruction as usual, apart from the selected choices.
    Ordinary(OrdinaryChoices),

    /// Order the products of a chain of single-block loops. The map has one entry for each loop in the entry region,
    /// keyed by the instruction of that loop.
    SingleBlock(BTreeMap<InstructionId, SingleBlockOrder>),

    /// Give each block of the cluster whole products of the only entry loop. The first block projects and reduces while
    /// its peer updates both sums.
    WholeProducts(WholeProductOrder),

    /// Divide every product of the only entry loop between the two blocks of the cluster.
    SplitProducts(SplitProductChoices),
}

/// All rings in one uniquely attached body advance together.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct CopyLoop {
    /// Loops from the entry region to the body that contains the loads, ending with the loop that owns the rings.
    /// Admission requires each of them to be the only use of its body.
    path: Vec<InstructionId>,

    /// Number of tiles in each ring, and therefore of iterations whose copies can be in flight. It lies in
    /// `2..=MAXIMUM_COPY_GROUPS` and does not exceed the iteration bound of the loop.
    stages: NonZeroUsize,

    /// Loaded tile and pinned start of the ring for each selected load, keyed by the instruction of the load. An offset
    /// of [`None`] leaves the location of that ring to the compiler.
    loads: BTreeMap<InstructionId, (ValueId, Option<SharedOffset>)>,
}

/// Describes the blocks per cluster and threads per block of a launch and whether each block runs its own program.
fn describe_launch(launch: Launch) -> String {
    let blocks = match launch.blocks_per_cluster() {
        1 => "one block".to_owned(),
        2 => "two blocks".to_owned(),
        count => format!("{count} blocks"),
    };
    let programs = if launch.shares_tiles() { " with one program each" } else { "" };
    format!("{} of {} threads{}", blocks, launch.threads_per_block(), programs)
}

/// Runs planning or emission on the requested order, preserving the identity of the submitted definition.
/// Liveness, packing, copy overlap and register reuse all depend on instruction order. They must run after
/// the permutation. The ordinary and specialized paths borrow the original program without rebuilding it.
pub(crate) fn ordered<Extension: KernelExtension, T>(
    kernel: &VerifiedKernel<'_, Extension>,
    options: &Options,
    run: impl FnOnce(&VerifiedKernel<'_, Extension>, &Options, &GroupOrder) -> Result<T, Error>,
) -> Option<Result<T, Error>> {
    let LoopSchedule::Explicit(schedule) = options.loop_schedule() else { return None };
    let Assignment::Ordinary(choices) = schedule.assignment() else { return None };
    let groups = choices.groups.as_ref().filter(|groups| !groups.indices().is_sorted())?;

    Some((|| {
        schedule.validate_source(kernel)?;
        let definition = groups.apply(kernel)?;
        let ordered = definition.verify()?;
        let mut choices = OrdinaryChoices { groups: Some(groups.applied()), ..choices.clone() };

        // Commit boundaries follow the selected product when the caller reorders a loop body.
        let positions = groups.positions();
        for (id, order) in std::mem::take(&mut choices.wgmma) {
            let position = if id.region() == groups.body() {
                InstructionId::new(groups.body(), positions[id.index()])
            } else {
                id
            };
            choices.wgmma.insert(position, order);
        }

        // Bind roles to their original instructions even when a producer moves to an earlier group.
        for (id, role) in std::mem::take(&mut choices.rows) {
            let mut position = id;
            if id.region() == groups.body() {
                let index = positions[id.index()];
                if !role.publishes() && positions.get(id.index() + 1) != Some(&(index + 1)) {
                    let instruction = kernel.definition().body().instruction(id)?;
                    return Err(Error::Invalid { message: "product groups cannot split a register strip".into() }
                        .at_instruction(id, instruction.provenance()));
                }
                position = InstructionId::new(groups.body(), index);
            }
            choices.rows.insert(position, role);
        }

        let source = source_hash(&ordered)?;
        let mut options = options.clone();
        #[cfg(feature = "xla")]
        if let Some(peers) = &mut options.peers {
            peers.reorder(schedule.source, source)?;
        }
        options.loop_schedule =
            LoopSchedule::Explicit(Schedule { source, assignment: Arc::new(Assignment::Ordinary(choices)) });

        run(&ordered, &options, groups).map_err(|error| groups.original(error))
    })())
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use ryft_core::{
        Add, Array, ArrayIrValue, ArrayType, ConstantOperation, Context, DataType, Mul, Reduce, ReferenceRead,
        ReferenceWrite, Transpose, bf16,
    };
    use ryft_kernels::{
        Grid, KernelCallOperation, KernelCompilationError, KernelCompiler, KernelCompilerConfiguration,
        KernelContextExtension, KernelDefinition, KernelParameter, KernelParameterAccess, KernelSchedule,
        KernelSetting, TILE_LOAD_OPERATION_NAME,
    };
    use ryft_macros::kernel;

    use crate::kernels::gpu::scheduling::placement::Completion::{
        Load, Partial, Projected, Ready, Reduced, Staged, Transformed, Updated,
    };
    use crate::kernels::gpu::scheduling::placement::{
        BarrierOffset, Completion, JoinIndex, TensorColumn, TensorView, WarpJoin,
    };
    use crate::kernels::gpu::scheduling::split_products::CopyWait::{Current, Previous};
    use crate::kernels::gpu::scheduling::split_products::SplitProductStep;
    use crate::kernels::gpu::scheduling::split_products::SplitProductStep::{
        Acquire, Arrive, ClearSums, Copy, Drain, DrainReductions, Exchange, InitializeBarriers, Issue, Join,
        PackInvariants, PackProjections, PackUpdates, PublishRows, Read, Release, Retire, StageMatrices, StageRows,
        StoreSum,
    };
    use crate::kernels::gpu::tests::{
        copy_definition, projection_definition, shared_product_loops, warp_mma_definition, wgmma_accumulate_definition,
    };
    use crate::kernels::gpu::{
        Compiler, ExplicitKernel, GpuOperation, MatrixRef, Mma, mxfp8_quantize, tmem_scaled_matmul,
    };

    use super::*;

    /// Indexes a loop with two loads, a projection and the update of a running sum.
    fn projection_work() -> LoopWork {
        LoopWork::new(&projection_definition::<1, 32, 1>(32, 32).verify().unwrap()).unwrap()
    }

    /// Indexes a kernel with the instruction positions of [`projection_work`] and wider tiles.
    fn other_work() -> LoopWork {
        LoopWork::new(&projection_definition::<1, 32, 1>(32, 64).verify().unwrap()).unwrap()
    }

    /// Negates three tiles of 64 elements, adds them to a running sum and stores the sum in the entry region.
    fn sum_definition(length: usize) -> KernelDefinition {
        /// The negation can run on one warp before all of them update the sum.
        #[kernel(crate = "ryft_kernels")]
        fn sum(
            #[input(data_type = F32, rank = 1)] input: &Array,
            #[inout(data_type = F32, rank = 1)] output: &mut Array,
        ) {
            let tiles = input.tiles([64]).pad(0.0);
            let outputs = output.tiles([64]);
            let mut total = zeros::<f32>([64]);
            for index in 0..3 {
                total += -tiles.load([index]);
            }
            outputs.store([0u32], total);
        }

        let input = ArrayType::new_static(DataType::F32, [length]);
        sum::definition(&input, &ArrayType::new_static(DataType::F32, [64])).unwrap()
    }

    /// Selects the negation in the loop of [`sum_definition`].
    fn negation(work: &LoopWork) -> WorkRow<'_> {
        let is_negation = |row: &WorkRow<'_>| {
            matches!(row.operation(), KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Neg(_))))
        };
        work.entry().only_loop().unwrap().body().rows().find(is_negation).unwrap()
    }

    /// Places the update that shares its weights with the reduction first for an `ORDER` of zero and second otherwise.
    fn project<const ORDER: usize, const WIDTH: usize>() -> KernelDefinition {
        /// Projects two tiles, updates two sums and adds a third contribution to a shared destination.
        #[kernel(crate = "ryft_kernels")]
        fn products<const ORDER: usize, const WIDTH: usize>(
            #[input(data_type = BF16, rank = 2)] left: &Array,
            #[input(data_type = BF16, rank = 2)] right: &Array,
            #[input(data_type = BF16, rank = 2)] first: &Array,
            #[input(data_type = BF16, rank = 2)] second: &Array,
            #[input(data_type = U32, rank = 0)] limit: &Array,
            #[inout(data_type = F32, rank = 2)] totals: &mut Array,
            #[output(data_type = BF16, shape = [128, WIDTH])] x: &mut Array,
            #[output(data_type = BF16, shape = [128, WIDTH])] y: &mut Array,
        ) {
            let left_matrix = left.load();
            let right_matrix = right.load();
            let first_tiles = first.tiles([128, WIDTH]).pad(0.0);
            let second_tiles = second.tiles([128, WIDTH]).pad(0.0);
            let updates = totals.tiles([128, WIDTH]);
            let end = limit.load();
            #[specialize]
            let mut first_sum = if WIDTH == 128 { full::<f32>([128, WIDTH], 3.0) } else { zeros::<f32>([128, WIDTH]) };
            let mut second_sum = zeros::<f32>([128, WIDTH]);
            let mut index = 0u32;

            #[bound(8)]
            while index < end {
                let row = index;
                let a = first_tiles.load([row, 0u32]);
                let b = second_tiles.load([row, 0u32]);
                #[specialize]
                if ORDER == 1 {
                    index += 1u32;
                }

                let u = left_matrix.dot::<f32>(a.transpose([1, 0]));
                let v = right_matrix.dot::<f32>(b.transpose([1, 0]));
                let shared = u * v;
                let weight = (shared + shared) as bf16;
                let other = u as bf16;

                #[specialize]
                if ORDER == 1 {
                    second_sum += other.dot::<f32>(b);
                    first_sum += weight.dot::<f32>(a);
                } else {
                    first_sum += weight.dot::<f32>(a);
                    second_sum += other.dot::<f32>(b);
                }

                let contribution = weight.transpose([1, 0]).dot::<f32>(left_matrix);
                updates.reduce_sum([row, 0u32], contribution);
                #[specialize]
                if ORDER == 0 {
                    index += 1u32;
                }
            }

            x.store(first_sum as bf16);
            y.store(second_sum as bf16);
        }

        let matrix = ArrayType::new_static(DataType::BF16, [128, WIDTH]);
        let tiles = ArrayType::new_static(DataType::BF16, [8 * 128, WIDTH]);
        let limit = ArrayType::scalar(DataType::U32);
        let totals = ArrayType::new_static(DataType::F32, [8 * 128, WIDTH]);
        products::definition::<ORDER, WIDTH>(&matrix, &matrix, &tiles, &tiles, &limit, &totals).unwrap()
    }

    /// Selects a two-block implementation at the requested block size for comparisons with automatic lowering.
    fn dual_configuration(threads: u32) -> (Target, Options) {
        let target = Target::new(10, 0).unwrap().with_maximum_shared_memory_bytes(227 * 1024).unwrap();
        let launch = Launch::new(threads).unwrap().with_blocks_per_cluster(2).unwrap();
        (target, Options::default().with_mma(Mma::Tmem).with_launch(launch))
    }

    /// Constructs the four roles independently of the matrix warp's instruction sequence. The dense and fully scaled
    /// fixtures own 128 output columns per block. The mixed fixture owns 64.
    fn split_product_order(step: &WorkLoop<'_>, publication: RowPublication) -> SplitProductOrder {
        let body = step.body();
        let encoded = body.projections().any(|product| product.lhs().scale().is_some());
        let scaled = body.only_reduction().unwrap().product().unwrap().lhs().scale().is_some();
        let mut steps = if scaled {
            vec![
                PackInvariants,
                InitializeBarriers,
                ClearSums,
                Join,
                Issue,
                PackProjections,
                StageRows,
                Arrive(Transformed),
            ]
        } else if encoded {
            // The row warps pack one projection. The copy warp supplies the other and both updates.
            vec![
                StageMatrices,
                PackInvariants,
                InitializeBarriers,
                ClearSums,
                Join,
                Copy { complete: Load(0, 1), wait: Previous(Projected(1)) },
                Copy { complete: Staged(0), wait: Previous(Updated(0)) },
                Copy { complete: Staged(1), wait: Previous(Updated(1)) },
                Drain(Updated(0)),
                Drain(Updated(1)),
                Issue,
                PackProjections,
                StageRows,
                Arrive(Load(0, 0)),
            ]
        } else {
            // The updates release the two halves of each projection tile independently.
            vec![
                StageMatrices,
                InitializeBarriers,
                ClearSums,
                Join,
                Copy { complete: Load(0, 0), wait: Previous(Partial(0)) },
                Copy { complete: Load(1, 0), wait: Previous(Updated(0)) },
                Copy { complete: Load(0, 1), wait: Previous(Partial(1)) },
                Copy { complete: Load(1, 1), wait: Previous(Updated(1)) },
                Copy { complete: Staged(1), wait: Current(Projected(0)) },
                Copy { complete: Staged(0), wait: Current(Projected(1)) },
                Drain(Partial(0)),
                Drain(Partial(1)),
                Drain(Updated(0)),
                Drain(Updated(1)),
                Issue,
                StageRows,
            ]
        };

        if publication == RowPublication::Early {
            steps.extend([Acquire(Projected(0)), PublishRows, Arrive(Transformed)]);
        }
        steps.push(Acquire(Projected(1)));
        if scaled {
            // The row warps must wait for the matrix warp to finish reading the single set of packed updates.
            steps.extend([PackUpdates, PublishRows, Arrive(Ready), Acquire(Reduced)]);
        } else {
            steps.extend([PublishRows, Exchange, Arrive(Ready)]);
        }

        // The reduction warps release the tensor columns as soon as the final read completes.
        steps.extend([Acquire(Reduced), Read(0)]);
        if encoded && !scaled {
            steps.extend([Release, SplitProductStep::Reduce(0), SplitProductStep::Reduce(32)]);
        } else {
            steps.extend([
                SplitProductStep::Reduce(0),
                SplitProductStep::Reduce(32),
                Read(64),
                Release,
                SplitProductStep::Reduce(64),
                SplitProductStep::Reduce(96),
            ]);
        }
        steps.extend([DrainReductions, Join, StoreSum(0), StoreSum(1), Retire]);
        SplitProductOrder::new(step, &steps).unwrap()
    }

    /// Checks both the selected instruction and the exact cause of a rejected choice.
    #[track_caller]
    fn assert_invalid_at(result: Result<Schedule, Error>, instruction: InstructionId, expected: &str) {
        let Err(Error::Instruction { location, source }) = result else { panic!("expected a located error") };
        assert_eq!(location.instruction(), instruction);
        let Error::Invalid { message } = *source else { panic!("expected an invalid choice") };
        assert_eq!(message, expected);
    }

    /// Checks the exact cause of a rejected choice that names no instruction.
    #[track_caller]
    fn assert_invalid(result: Result<Schedule, Error>, expected: &str) {
        let Err(Error::Invalid { message }) = result else { panic!("expected an invalid choice") };
        assert_eq!(message, expected);
    }

    /// Follows the reduction back to the sum that shares its rows. The scaled projection must issue first even when
    /// the ordinary projection precedes it in the kernel.
    #[track_caller]
    fn assert_scaled_matrix_order(definition: &KernelDefinition<GpuOperation>) {
        let kernel = definition.verify().unwrap();
        let work = LoopWork::new(&kernel).unwrap();
        let step = work.entry().only_loop().unwrap();
        let body = step.body();
        let first = body.projections().find(|product| product.lhs().scale().is_some()).unwrap();
        let second = body.projections().find(|product| *product != first).unwrap();
        let reduction = body.only_reduction().unwrap().product().unwrap();
        let scaled = reduction.lhs().scale().is_some();
        let rows = if scaled { reduction.lhs().quantization_source().unwrap() } else { reduction.lhs() };
        let shared = body.update_using_lhs(rows.transpose_source([1, 0]).unwrap()).unwrap();
        let other = body.updates().find(|update| *update != shared).unwrap();
        let (shared, other) = (shared.product(), other.product());

        let order = |early_commit| {
            MatrixOrder::new(&step, |issuer| {
                issuer.wait_previous(Completion::Released)?;
                issuer.wait(if scaled { Completion::Transformed } else { Completion::Load(0, 0) })?;
                issuer.product(&first, 0)?;
                issuer.product(&second, 0)?;
                if scaled {
                    // The projections share one scale transfer. Both updates and the reduction share another.
                    issuer.commit(Completion::Projected(1))?;
                    issuer.wait(Completion::Ready)?;
                    issuer.product(&shared, 0)?;
                    issuer.product(&other, 0)?;
                } else {
                    // The ordinary projection commits both projections. Each update waits for its own input.
                    issuer.wait(Completion::Ready)?;
                    issuer.wait(Completion::Staged(0))?;
                    issuer.product(&other, 0)?;
                    issuer.wait(Completion::Staged(1))?;
                    issuer.product(&shared, 0)?;
                }

                if early_commit {
                    issuer.commit(Completion::Reduced)?;
                    issuer.product(&reduction, 0)
                } else {
                    issuer.product(&reduction, 0)?;
                    issuer.commit(Completion::Reduced)
                }
            })
            .unwrap()
        };

        let complete = order(false);
        let plan = Schedule::split_products(&step, RowPublication::Together, SplitProductPlacement::default()).unwrap();
        assert_eq!(complete, MatrixOrder::from_products(&plan, &step, [&first, &second], [&shared, &other]).unwrap());

        let (target, options) = dual_configuration(448);
        let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(2).unwrap());
        let roles = split_product_order(&step, RowPublication::Together);
        assert_eq!(
            roles,
            SplitProductOrder::from_products(&plan, &step, [&first, &second], [&shared, &other]).unwrap()
        );
        let custom = |order| {
            let plan = plan.clone().with_split_product_order(roles.clone()).unwrap();
            options.clone().with_loop_schedule(plan.with_matrix_order(order).unwrap())
        };
        let automatic = Compiler.compile(&kernel, &target, &options, &schedule).unwrap();
        let explicit = Compiler.compile(&kernel, &target, &custom(complete), &schedule).unwrap();
        assert_eq!(explicit.hash(), automatic.hash());

        // Move the projections and reduction into the groups formerly occupied by the sums. Their scales must
        // follow the same permutation, including the single encoded projection in a mixed schedule.
        let placement = SplitProductPlacement::new(|pins| {
            pins.tensor(TensorView::Projection(1), TensorColumn::new(64)?)?;
            pins.tensor(TensorView::Reduction, TensorColumn::new(128)?)
        })
        .unwrap();
        let moved = Schedule::split_products(&step, RowPublication::Together, placement).unwrap();
        let moved = options.clone().with_loop_schedule(moved);
        let report = Compiler.report(&kernel, &target, &moved, &schedule);
        report.require_applied("split_product_protocol").unwrap();
        let KernelSetting::Applied(layout) = &report.settings()["product_placement"] else { panic!() };
        assert_eq!(
            layout.split_once(", completion bytes ").unwrap().0,
            "512 tensor columns, sums at [256, 384], projections at [0, 64], reduction at 128, \
             row and reduction joins [1, 2]",
        );
        let compiled = Compiler.compile(&kernel, &target, &moved, &schedule).unwrap();
        assert_eq!(compiled.shared_memory_bytes(), automatic.shared_memory_bytes());
        assert_ne!(compiled.hash(), automatic.hash());

        // All five products are present, but publishing the reduction before issuing it splits the last group.
        let (instruction, reason) = if scaled {
            (reduction.instruction(), "requires contiguous products sharing an encoded scale transfer")
        } else {
            (step.instruction(), "requires a commit immediately after its product group")
        };
        let error = Compiler.admit(&kernel, &target, &custom(order(true)), &schedule).unwrap_err();
        let KernelCompilationError::Unsupported { location: Some(location), requested, .. } = error else { panic!() };
        assert_eq!(location.instruction(), instruction);
        assert_eq!(requested, format!("cannot apply `Products(SplitProducts)` ({reason})"));

        if scaled {
            let early =
                Schedule::split_products(&step, RowPublication::Early, SplitProductPlacement::default()).unwrap();
            let early = options.with_loop_schedule(early);
            let error = Compiler.admit(&kernel, &target, &early, &schedule).unwrap_err();
            let KernelCompilationError::Unsupported { location: Some(location), requested, .. } = error else {
                panic!()
            };
            assert_eq!(location.instruction(), step.instruction());
            assert_eq!(
                requested,
                "cannot apply `Products(SplitProducts)` (block-scaled updates require both inputs to be \
                 published together)",
            );
        }
    }

    #[test]
    fn test_schedule_ordinary() {
        let definition = sum_definition(192);
        let kernel = definition.verify().unwrap();
        let work = LoopWork::new(&kernel).unwrap();
        let target = Target::new(9, 0).unwrap();
        let schedule = KernelSchedule::new();
        let compile = |options: &Options| {
            let report = Compiler.report(&kernel, &target, options, &schedule);
            let key = Compiler.code_generation_key(&target, options, &report).unwrap();
            (key, *Compiler.compile(&kernel, &target, options, &schedule).unwrap().hash())
        };

        // A schedule without further choices shares its compiled kernel with the named one.
        let explicit = Options::default().with_loop_schedule(Schedule::ordinary(&work));
        assert_eq!(compile(&explicit), compile(&Options::default().with_loop_schedule(LoopSchedule::Ordinary)));
    }

    #[test]
    fn test_schedule_ordinary_combined_choices() {
        let definition = sum_definition(192);
        let kernel = definition.verify().unwrap();
        let work = LoopWork::new(&kernel).unwrap();
        let load = work.entry().only_loop().unwrap().body().load(0).unwrap();
        let store = work.entry().store(0).unwrap();
        let row = negation(&work);
        let stage = |copies: &mut Copies<'_>| copies.stage(&load, 2, None);
        let assign = |roles: &mut WarpRoles<'_>| roles.assign(0..1, &row);
        let limits = [32, 64];

        // The order of the choices affects neither the schedule nor the compiled kernel.
        // SAFETY: The test never launches either schedule.
        let first = unsafe {
            Schedule::ordinary(&work)
                .with_copies(stage)
                .and_then(|schedule| schedule.with_rows(256, assign))
                .and_then(Schedule::with_dynamic_grid)
                .and_then(|schedule| schedule.with_dependent_launch(&store))
                .and_then(Schedule::with_unverified_native_code)
                .and_then(|schedule| schedule.with_register_limits(limits))
        }
        .unwrap();
        // SAFETY: As above.
        let second = unsafe { Schedule::ordinary(&work).with_register_limits(limits) }
            .and_then(Schedule::with_unverified_native_code)
            .and_then(|schedule| schedule.with_dependent_launch(&store))
            .and_then(Schedule::with_dynamic_grid)
            .and_then(|schedule| schedule.with_rows(256, assign))
            .and_then(|schedule| schedule.with_copies(stage))
            .unwrap();
        assert_eq!(first, second);

        let target = Target::new(10, 0).unwrap();
        let options = Options::default().with_loop_schedule(first);
        let schedule = KernelSchedule::new();
        let report = Compiler.report(&kernel, &target, &options, &schedule);
        let setting = |name: &str, id: InstructionId| format!("{name}[{},{}]", id.region().index(), id.index());
        for name in [
            "loop_schedule",
            "dynamic_grid",
            "launch_dependents",
            "unverified_register_limits",
            &setting("row_warps", row.instruction()),
            &setting("copy_ring", load.instruction()),
        ] {
            report.require_applied(name).unwrap();
        }
        Compiler.compile(&kernel, &target, &options, &schedule).unwrap();
    }

    #[test]
    fn test_schedule_ordinary_choices_of_product_schedule() {
        let work = projection_work();
        let step = work.entry().only_loop().unwrap();
        let load = step.body().load(0).unwrap();
        let product = step.body().product(0).unwrap();
        let sum = LoopWork::new(&sum_definition(192).verify().unwrap()).unwrap();
        let store = sum.entry().store(0).unwrap();
        let product_schedule =
            || Schedule::split_products(&step, RowPublication::Together, SplitProductPlacement::default()).unwrap();
        for (result, choice) in [
            (product_schedule().with_copies(|_| unreachable!()), "copy rings"),
            (product_schedule().with_prefetch(&load), "an L2 prefetch"),
            (product_schedule().with_groups(&step, |_| unreachable!()), "product groups"),
            (product_schedule().with_rows(128, |_| unreachable!()), "warp roles"),
            (product_schedule().with_wgmma(&product, |_| unreachable!()), "WGMMA groups"),
            (product_schedule().with_dynamic_grid(), "a dynamic grid"),
            (product_schedule().with_dependent_launch(&store), "a dependent launch"),
            (product_schedule().with_barrier_tests(), "barrier tests"),
            // SAFETY: The schedule is rejected before it can be launched.
            (unsafe { product_schedule().with_register_limits([32, 64]) }, "register limits"),
            (product_schedule().with_unverified_native_code(), "unverified native code"),
        ] {
            assert_invalid(result, &format!("a product schedule does not support {choice}"));
        }
    }

    #[test]
    fn test_schedule_single_block() {
        let definition = copy_definition(ArrayType::scalar(DataType::F32));
        let work = LoopWork::new(&definition.verify().unwrap()).unwrap();
        assert_invalid(Schedule::single_block(&work, |_| Ok(())), "a product pipeline requires an entry loop");
    }

    #[test]
    fn test_schedule_single_block_compilation() {
        /// Shares a tile between a projection and the update. The second projection optionally gates the first.
        #[kernel(crate = "ryft_kernels")]
        fn gated<const PROJECTIONS: usize>(
            #[input(data_type = BF16, rank = 2)] input: &Array,
            #[input(data_type = BF16, rank = 2)] weights: &Array,
            #[input(data_type = BF16, rank = 2)] gates: &Array,
            #[input(data_type = U32, rank = 0)] limit: &Array,
            #[output(data_type = F32, shape = [128, 64])] output: &mut Array,
        ) {
            let matrix = input.load();
            let tiles = weights.tiles([32, 64]).pad(0.0);
            let factors = gates.tiles([32, 64]).pad(0.0);
            let end = limit.load();
            let mut total = zeros::<f32>([128, 64]);
            let mut index = 0u32;

            #[bound(5)]
            while index < end {
                let tile = tiles.load([index, 0u32]);
                let values = matrix.dot::<f32>(tile.transpose([1, 0]));
                #[specialize]
                let rows = if PROJECTIONS == 2 {
                    let gate = factors.load([index, 0u32]);
                    values * matrix.dot::<f32>(gate.transpose([1, 0]))
                } else {
                    values
                };
                total += (rows as bf16).dot::<f32>(tile);
                index += 1u32;
            }
            output.store(total);
        }

        let matrix = ArrayType::new_static(DataType::BF16, [128, 64]);
        let tiles = ArrayType::new_static(DataType::BF16, [160, 64]);
        let limit = ArrayType::scalar(DataType::U32);
        let target = Target::new(10, 0).unwrap().with_maximum_shared_memory_bytes(227 * 1024).unwrap();
        let options = Options::default().with_mma(Mma::Tmem);
        let schedule = KernelSchedule::new();

        // Issue the pending update first. The same schedule handles both counts without selecting products by index.
        for definition in [
            gated::definition::<1>(&matrix, &tiles, &tiles, &limit).unwrap(),
            gated::definition::<2>(&matrix, &tiles, &tiles, &limit).unwrap(),
        ] {
            let kernel = definition.verify().unwrap();
            let work = LoopWork::new(&kernel).unwrap();
            let body = work.entry().only_loop().unwrap().body();
            let order = Schedule::single_block(&work, |pipeline| {
                for update in body.updates() {
                    pipeline.update(&update.product())?;
                }
                for projection in body.projections() {
                    pipeline.project(&projection)?;
                }
                Ok(())
            })
            .unwrap();
            let custom = options.clone().with_loop_schedule(order);

            let report = Compiler.report(&kernel, &target, &options, &schedule);
            assert_eq!(report.settings()["loop_schedule"], KernelSetting::Applied("single_block".into()));
            assert_eq!(report.effective_schedule().pipeline_stages(), NonZeroUsize::new(2));

            let automatic = Compiler.compile(&kernel, &target, &options, &schedule).unwrap();
            let compiled = Compiler.compile(&kernel, &target, &custom, &schedule).unwrap();
            assert_eq!(automatic.launch(), Launch::new(192).unwrap());
            assert_eq!(compiled.launch(), automatic.launch());
            assert_eq!(compiled.shared_memory_bytes(), automatic.shared_memory_bytes());
            assert_ne!(compiled.hash(), automatic.hash());
        }
    }

    #[test]
    fn test_schedule_whole_products() {
        for (definition, reordered) in
            [(project::<0, 128>(), project::<1, 128>()), (project::<0, 256>(), project::<1, 256>())]
        {
            let kernel = definition.verify().unwrap();
            let work = LoopWork::new(&kernel).unwrap();
            let step = work.entry().only_loop().unwrap();
            let body = step.body();
            let reduction = body.only_reduction().unwrap().product().unwrap();
            let shared = body.update_using_lhs(reduction.lhs().transpose_source([1, 0]).unwrap()).unwrap();
            let other = body.updates().find(|update| *update != shared).unwrap();
            let updates = [shared.product(), other.product()];
            let projections = updates.each_ref().map(|update| {
                body.projections()
                    .find(|product| product.rhs().transpose_source([1, 0]).unwrap() == update.rhs())
                    .unwrap()
            });
            let order = WholeProductOrder::from_products(&step, projections.each_ref(), updates.each_ref()).unwrap();

            let assemble = |reverse: bool, wait: bool| {
                WholeProductOrder::new(&step, |blocks| {
                    blocks.stage_invariants()?;
                    blocks.initialize_sums()?;
                    blocks.join()?;

                    for (projection, update) in projections.iter().zip(&updates) {
                        let load = body.loads().find(|load| load.output() == update.rhs()).unwrap();
                        blocks.stage_projection(&load)?;
                        blocks.project(projection)?;
                    }
                    blocks.write_rows()?;
                    let copies = if reverse { [&updates[1], &updates[0]] } else { updates.each_ref() };
                    blocks.stage_updates(copies)?;
                    blocks.publish()?;
                    blocks.reduce(&reduction)?;
                    blocks.update(&updates[0])?;
                    blocks.update(&updates[1])?;
                    blocks.release()?;

                    if wait {
                        blocks.wait_reductions()?;
                    }
                    blocks.store_sums()?;
                    blocks.retire()
                })
                .unwrap()
            };
            assert_eq!(assemble(false, true), order);

            let (target, options) = dual_configuration(128);
            let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(2).unwrap());
            let automatic = Compiler.compile(&kernel, &target, &options, &schedule).unwrap();
            let options = options.with_loop_schedule(Schedule::whole_products(order));
            let report = Compiler.report(&kernel, &target, &options, &schedule);
            assert_eq!(report.settings()["loop_schedule"], KernelSetting::Applied("whole_products".into()));
            let required = Compiler.compile(&kernel, &target, &options, &schedule).unwrap();
            assert_eq!(required.hash(), automatic.hash());

            // The peer can stage both inputs in the opposite order and still update the sums in the original order.
            let reverse = options.clone().with_loop_schedule(Schedule::whole_products(assemble(true, true)));
            let reversed = Compiler.report(&kernel, &target, &reverse, &schedule);
            assert_ne!(
                Compiler.code_generation_key(&target, &options, &report).unwrap(),
                Compiler.code_generation_key(&target, &reverse, &reversed).unwrap(),
            );
            let changed = Compiler.compile(&kernel, &target, &reverse, &schedule).unwrap();
            assert_ne!(changed.hash(), automatic.hash());
            assert_eq!(changed.shared_memory_bytes(), automatic.shared_memory_bytes());

            // The final asynchronous store still owns its source after the last iteration.
            let missing = options.clone().with_loop_schedule(Schedule::whole_products(assemble(false, false)));
            let error = Compiler.admit(&kernel, &target, &missing, &schedule).unwrap_err();
            let KernelCompilationError::Unsupported { location: Some(location), requested, .. } = error else {
                panic!()
            };
            assert_eq!(location.instruction(), reduction.instruction());
            assert_eq!(
                requested,
                "cannot apply `Products(WholeProducts)` (wait for reductions and store both sums before retiring \
                 the allocations)",
            );

            // An identical parameter list does not authorize using the original schedule after changing the body.
            let changed = reordered.verify().unwrap();
            assert!(matches!(
                Compiler.admit(&changed, &target, &options, &schedule),
                Err(KernelCompilationError::Compiler(Error::Invalid { message }))
                    if message == "the loop schedule belongs to a different kernel or loop configuration",
            ));
        }
    }

    #[test]
    fn test_schedule_whole_products_placement() {
        let definition = project::<0, 128>();
        let kernel = definition.verify().unwrap();
        let work = LoopWork::new(&kernel).unwrap();
        let step = work.entry().only_loop().unwrap();
        let body = step.body();
        let projections = [body.product(0).unwrap(), body.product(1).unwrap()];
        let updates = [body.update(0).unwrap().product(), body.update(1).unwrap().product()];
        let reduction = body.only_reduction().unwrap().product().unwrap();
        let (target, options) = dual_configuration(128);
        let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(2).unwrap());

        // Issue the second update first. Its default destination must move when the later update reserves it.
        let pinned = |first, second, offsets: &[usize]| {
            WholeProductOrder::new(&step, |blocks| {
                blocks.initialize_sums()?;
                blocks.stage_invariants()?;
                blocks.join()?;

                for (i, &bytes) in offsets.iter().enumerate() {
                    blocks.stage_at(&body.load(i)?, SharedOffset::new(bytes))?;
                }
                blocks.stage_updates([&updates[1], &updates[0]])?;
                for (i, projection) in projections.iter().enumerate() {
                    blocks.stage_projection(&body.load(i)?)?;
                    blocks.project(projection)?;
                }
                blocks.write_rows()?;
                blocks.publish()?;
                if let Some(column) = second {
                    blocks.update_at(&updates[1], TensorColumn::new(column)?)?;
                } else {
                    blocks.update(&updates[1])?;
                }
                blocks.update_at(&updates[0], TensorColumn::new(first)?)?;
                blocks.reduce(&reduction)?;
                blocks.release()?;

                blocks.store_sums()?;
                blocks.wait_reductions()?;
                blocks.retire()
            })
        };
        let placement = |first, second, offsets: &[usize], expected: &str| {
            let order = pinned(first, second, offsets).unwrap();
            let options = options.clone().with_loop_schedule(Schedule::whole_products(order));
            let report = Compiler.report(&kernel, &target, &options, &schedule);
            let expected_order = "128 threads per block, 128 channels, initialize sums, stage invariants, join, \
                                  stage S, R, project U, V, publish rows, update Q, P, reduce D, release rows, \
                                  store sums, wait for reductions, retire";
            assert_eq!(report.settings()["product_order"], KernelSetting::Applied(expected_order.into()));
            let KernelSetting::Applied(layout) = &report.settings()["product_placement"] else { panic!() };
            assert!(layout.contains(expected), "{layout}");
            let key = Compiler.code_generation_key(&target, &options, &report).unwrap();
            let compiled = Compiler.compile(&kernel, &target, &options, &schedule).unwrap();
            (key, *compiled.hash())
        };
        let original = placement(0, None, &[], "peer sums at [0, 128]");
        let swapped = placement(128, None, &[], "peer sums at [128, 0]");
        let both = placement(128, Some(0), &[], "peer sums at [128, 0]");
        let upper = placement(384, Some(256), &[], "peer sums at [384, 256]");
        assert_ne!(original.0, swapped.0);
        assert_ne!(original.1, swapped.1);
        assert_eq!(swapped, both);
        assert_ne!(both.0, upper.0);
        assert_ne!(both.1, upper.1);

        // Moving one input moves the other. The same products must now consume different shared addresses.
        let same = placement(0, None, &[65536], "peer inputs at bytes [65536, 131072]");
        let moved = placement(0, None, &[131072], "peer inputs at bytes [131072, 65536]");
        let paired = placement(0, None, &[131072, 65536], "peer inputs at bytes [131072, 65536]");
        assert_eq!(paired, moved);
        assert_eq!(same, original);
        assert_ne!(moved.0, original.0);
        assert_ne!(moved.1, original.1);

        for (first, second, expected) in [
            (64, None, "the 128-column sum cannot start at tensor column 64"),
            (128, Some(128), "both sums occupy tensor columns 128..256"),
        ] {
            let Err(Error::Instruction { location, source }) = pinned(first, second, &[]) else { panic!() };
            assert_eq!(location.instruction(), updates[0].instruction());
            assert!(matches!(*source, Error::Invalid { message } if message == expected));
        }
    }

    #[test]
    fn test_schedule_split_products() {
        let work = LoopWork::new(&shared_product_loops().verify().unwrap()).unwrap();
        let step = work.entry().loop_at(1).unwrap();
        assert_invalid_at(
            Schedule::split_products(&step, RowPublication::Together, SplitProductPlacement::default()),
            step.instruction(),
            "a two-block product schedule requires a single entry loop",
        );
    }

    #[test]
    fn test_schedule_split_products_compilation() {
        let definition = project::<0, 256>();
        let kernel = definition.verify().unwrap();
        let work = LoopWork::new(&kernel).unwrap();
        let step = work.entry().only_loop().unwrap();
        let (target, options) = dual_configuration(448);
        let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(2).unwrap());
        let automatic = Compiler.report(&kernel, &target, &options, &schedule);

        let key = Compiler.code_generation_key(&target, &options, &automatic).unwrap();

        // Both blocks reuse their buffers every other step, even without a kernel-wide stage count.
        let report = Compiler.report(&kernel, &target, &options, &KernelSchedule::new());
        assert_eq!(report.effective_schedule().pipeline_stages(), schedule.pipeline_stages());
        let effective = Compiler.code_generation_key(&target, &options, &report).unwrap();
        assert_eq!(automatic.tuning_key(key.clone()).unwrap(), report.tuning_key(effective).unwrap());

        let early = Schedule::split_products(&step, RowPublication::Early, SplitProductPlacement::default()).unwrap();
        let early = options.clone().with_loop_schedule(early);
        let report = Compiler.report(&kernel, &target, &early, &schedule);
        report.require_applied("split_product_protocol").unwrap();
        assert_eq!(automatic, report);
        assert_eq!(Compiler.code_generation_key(&target, &early, &report).unwrap(), key);

        // Pinning default locations constrains admission but leaves the same trial for the tuner.
        let placement = SplitProductPlacement::new(|pins| {
            pins.join(WarpJoin::Rows, JoinIndex::new(1)?)?;
            pins.barrier(Completion::Load(0, 0), BarrierOffset::new(0)?)?;
            pins.tensor(TensorView::Projection(0), TensorColumn::new(256)?)
        })
        .unwrap();
        let pinned = Schedule::split_products(&step, RowPublication::Early, placement).unwrap();
        let pinned = options.clone().with_loop_schedule(pinned);
        assert_ne!(
            Compiler.configuration_key(&target, &early, &schedule).unwrap(),
            Compiler.configuration_key(&target, &pinned, &schedule).unwrap(),
        );
        let report = Compiler.report(&kernel, &target, &pinned, &schedule);
        let pinned_key = Compiler.code_generation_key(&target, &pinned, &report).unwrap();
        assert_eq!(automatic.tuning_key(key.clone()).unwrap(), report.tuning_key(pinned_key).unwrap());

        // Waiting for both projections is legal. It leaves the same products and buffers but changes the issue order.
        let together =
            Schedule::split_products(&step, RowPublication::Together, SplitProductPlacement::default()).unwrap();
        let together = options.clone().with_loop_schedule(together);
        let report = Compiler.report(&kernel, &target, &together, &schedule);
        report.require_applied("split_product_protocol").unwrap();
        assert_ne!(Compiler.code_generation_key(&target, &together, &report).unwrap(), key);
        let first = Compiler.compile(&kernel, &target, &early, &schedule).unwrap();
        let second = Compiler.compile(&kernel, &target, &together, &schedule).unwrap();
        assert_eq!(first.shared_memory_bytes(), second.shared_memory_bytes());
        assert_ne!(first.hash(), second.hash());

        // Exchange the two issuing warps without moving any of the storage.
        let placement = SplitProductPlacement::new(|pins| pins.matrix_warp(12)).unwrap();
        let plan = Schedule::split_products(&step, RowPublication::Early, placement).unwrap();
        let swapped = options.clone().with_loop_schedule(plan);
        let report = Compiler.report(&kernel, &target, &swapped, &schedule);
        let KernelSetting::Applied(layout) = &report.settings()["product_placement"] else { panic!() };
        assert_eq!(layout.rsplit_once("], ").unwrap().1, "matrix warp 12, copy warp 13");
        assert_ne!(Compiler.code_generation_key(&target, &swapped, &report).unwrap(), key);
        let compiled = Compiler.compile(&kernel, &target, &swapped, &schedule).unwrap();
        assert_eq!(first.shared_memory_bytes(), compiled.shared_memory_bytes());
        assert_ne!(first.hash(), compiled.hash());

        // Pinning one completion displaces another. Every block must now use the same permutation of addresses.
        let placement = SplitProductPlacement::new(|pins| {
            pins.join(WarpJoin::Rows, JoinIndex::new(5)?)?;
            pins.barrier(Completion::Reduced, BarrierOffset::new(0)?)
        })
        .unwrap();
        let plan = Schedule::split_products(&step, RowPublication::Early, placement).unwrap();
        let moved = options.with_loop_schedule(plan);
        let report = Compiler.report(&kernel, &target, &moved, &schedule);
        let KernelSetting::Applied(layout) = &report.settings()["product_placement"] else { panic!() };
        assert_eq!(
            layout.split_once(", completion bytes ").unwrap().0,
            "512 tensor columns, sums at [0, 128], projections at [256, 320], reduction at 384, \
             row and reduction joins [5, 2]",
        );
        assert_ne!(Compiler.code_generation_key(&target, &moved, &report).unwrap(), key);
        let third = Compiler.compile(&kernel, &target, &moved, &schedule).unwrap();
        assert_eq!(first.shared_memory_bytes(), third.shared_memory_bytes());
        assert_ne!(first.hash(), third.hash());
    }

    #[test]
    fn test_schedule_launch() {
        let definition = copy_definition(ArrayType::new_static(DataType::F32, [64]));
        let kernel = definition.verify().unwrap();
        let work = LoopWork::new(&kernel).unwrap();
        let block = Launch::new(64).unwrap();
        let cluster = block.with_blocks_per_cluster(2).unwrap();
        let role = || vec![(0..1, 0..1)];
        assert_invalid(
            Schedule::launch(&work, cluster, role(), false),
            "warp assignments require one block per cluster",
        );

        // A launch without warp roles does not count as an assignment, so an extension can still add them.
        let launch = Schedule::launch(&work, block, vec![], false).unwrap();
        assert_invalid(launch.clone().with_rows(64, |_| Ok(())), "a row schedule requires at least one instruction");
        assert_invalid(
            launch.with_rows(128, |_| unreachable!()),
            "warp roles for one block of 128 threads cannot run on one block of 64 threads",
        );
        let launch = Schedule::launch(&work, cluster, vec![], false).unwrap();
        assert_invalid(
            launch.with_rows(64, |_| unreachable!()),
            "warp roles for one block of 64 threads cannot run on two blocks of 64 threads",
        );
        let launch = Schedule::launch(&work, cluster.with_blocks_per_program(1).unwrap(), vec![], false).unwrap();
        assert_invalid(
            launch.with_rows(64, |_| unreachable!()),
            "warp roles for one block of 64 threads cannot run on two blocks of 64 threads with one program each",
        );

        let assigned = Schedule::launch(&work, block, role(), false).unwrap();
        assert_invalid(assigned.with_rows(64, |_| unreachable!()), "the schedule already assigns row warps");
    }

    #[test]
    fn test_schedule_launch_empty_role() {
        // A constant has no participants of its own because every thread can materialize the value.
        let array = ArrayType::new_static(DataType::I32, [2]);
        let parameter = KernelParameter::whole_array(array, KernelParameterAccess::ReadWrite).unwrap();
        let call = KernelCallOperation::new(Grid::empty(), vec![parameter]).unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
            let constant = ArrayOperation::Constant(ConstantOperation::new(Array::vector(vec![1i32, 2])?));
            let operation = KernelOperation::Portable(ArrayIrOperation::Array(constant));
            let bias = references[0].context().bind(operation, vec![], &[])?;
            references[0].write(&references[0].read()?.add(&bias[0])?)
        })
        .unwrap();
        let work = LoopWork::new(&definition.verify().unwrap()).unwrap();
        assert_invalid_at(
            Schedule::launch(&work, Launch::new(32).unwrap(), vec![(0..1, 0..1)], false),
            InstructionId::new(work.entry().id(), 0),
            "a warp role requires a computation, a reference access, an atomic update, a copy or a wait",
        );
    }

    #[test]
    fn test_schedule_launch_unsupported_role() {
        let definition = sum_definition(192);
        let work = LoopWork::new(&definition.verify().unwrap()).unwrap();
        let step = work.entry().only_loop().unwrap();
        let load = step.body().load(0).unwrap();

        // The role extends to the loop body, but no role can contain a tile load.
        let index = step.instruction().index();
        assert_invalid_at(
            Schedule::launch(&work, Launch::new(64).unwrap(), vec![(index..index + 1, 0..1)], false),
            load.instruction(),
            "expected arithmetic, a reference access, an atomic update, a copy, a wait or control flow",
        );
    }

    #[test]
    fn test_schedule_with_copies() {
        let work = projection_work();
        let step = work.entry().only_loop().unwrap();
        let first = step.body().load(0).unwrap();
        let second = step.body().load(1).unwrap();
        let offset = SharedOffset::new(4096);

        // The order of the builder calls does not affect the identity or placement of the loads.
        let schedule = Schedule::ordinary(&work)
            .with_copies(|copies| {
                copies.stage(&second, 2, Some(offset))?;
                copies.stage(&first, 2, None)
            })
            .unwrap();
        let requested = LoopSchedule::from(schedule.clone());
        assert_eq!(requested.copy_stages(step.instruction()), NonZeroUsize::new(2));
        assert_eq!(
            requested.ordinary_choices().unwrap().loads().collect::<Vec<_>>(),
            [
                (first.instruction(), first.output().id(), None),
                (second.instruction(), second.output().id(), Some(offset)),
            ],
        );

        assert_invalid(schedule.with_copies(|_| unreachable!()), "the schedule already selects copy rings");
        assert_invalid(
            Schedule::ordinary(&work).with_copies(|_| Ok(())),
            "a copy schedule requires at least one tile load",
        );
    }

    #[test]
    fn test_schedule_with_prefetch() {
        /// Sums two tiles from the same input window.
        #[kernel(crate = "ryft_kernels")]
        fn sum(
            #[input(data_type = F32, rank = 1)] input: &Array,
            #[output(data_type = F32, shape = [4])] output: &mut Array,
        ) {
            let tiles = input.tiles([4]).pad(0.0);
            output.store(tiles.load([0u32]) + tiles.load([1u32]));
        }

        let definition = sum::definition(&ArrayType::new_static(DataType::F32, [8])).unwrap();
        let work = LoopWork::new(&definition.verify().unwrap()).unwrap();
        let first = work.entry().load(0).unwrap();
        let second = work.entry().load(1).unwrap();
        let plan = Schedule::ordinary(&work).with_prefetch(&second).unwrap().with_prefetch(&first).unwrap();
        let requested = LoopSchedule::from(plan.clone());
        assert_eq!(requested.ordinary_choices().unwrap().prefetches, [first.instruction(), second.instruction()]);
        assert_eq!(plan, Schedule::ordinary(&work).with_prefetch(&first).unwrap().with_prefetch(&second).unwrap());
        assert_invalid_at(
            plan.clone().with_prefetch(&second),
            second.instruction(),
            "the tile load already has an L2 prefetch",
        );

        // The same instruction position in a kernel with a different parameter window cannot select this tile.
        let other = sum::definition(&ArrayType::new_static(DataType::F32, [12])).unwrap();
        let other = LoopWork::new(&other.verify().unwrap()).unwrap();
        let foreign = other.entry().load(0).unwrap();
        assert_invalid_at(
            plan.with_prefetch(&foreign),
            first.instruction(),
            "the instruction belongs to a different kernel",
        );

        let nested = projection_work();
        let load = nested.entry().only_loop().unwrap().body().load(0).unwrap();
        assert_invalid_at(
            Schedule::ordinary(&nested).with_prefetch(&load),
            load.instruction(),
            "an L2 prefetch requires a load in the entry region",
        );
    }

    #[test]
    fn test_schedule_with_groups() {
        let work = projection_work();
        let step = work.entry().only_loop().unwrap();
        let plan = Schedule::ordinary(&work)
            .with_groups(&step, |groups| {
                for product in step.body().products() {
                    groups.issue(&[&product])?;
                }
                Ok(())
            })
            .unwrap();
        assert_invalid_at(
            plan.with_groups(&step, |_| unreachable!()),
            step.instruction(),
            "the schedule already specifies a product order",
        );

        let other = other_work();
        let foreign = other.entry().only_loop().unwrap();
        assert_invalid_at(
            Schedule::ordinary(&work).with_groups(&foreign, |_| unreachable!()),
            foreign.instruction(),
            "the instruction belongs to a different kernel",
        );
    }

    #[test]
    fn test_schedule_with_groups_compilation() {
        /// Feeds a third product from two projections and publishes both projections in program order.
        #[kernel(crate = "ryft_kernels")]
        fn projections(
            #[input(data_type = BF16, rank = 2)] input: &Array,
            #[input(data_type = BF16, rank = 2)] weights: &Array,
            #[input(data_type = U32, rank = 0)] limit: &Array,
            #[inout(data_type = F32, rank = 2)] first: &mut Array,
            #[inout(data_type = F32, rank = 2)] second: &mut Array,
            #[output(data_type = F32, shape = [16, 16])] output: &mut Array,
        ) {
            let matrix = input.load();
            let tiles = weights.tiles([16, 16]).pad(0.0);
            let x = first.tiles([16, 16]);
            let y = second.tiles([16, 16]);
            let end = limit.load();
            let mut total = zeros::<f32>([16, 16]);
            let mut index = 0u32;

            #[bound(5)]
            while index < end {
                let tile = tiles.load([index, 0u32]);
                let u = matrix.dot::<f32>(tile.transpose([1, 0]));
                let v = tile.dot::<f32>(matrix);
                let rows = (u * v) as bf16;
                total += rows.dot::<f32>(tile);
                x.reduce_sum([index, 0u32], u);
                y.reduce_sum([index, 0u32], v);
                index += 1u32;
            }
            output.store(total);
        }

        let input = ArrayType::new_static(DataType::BF16, [16, 16]);
        let tiles = ArrayType::new_static(DataType::BF16, [80, 16]);
        let limit = ArrayType::scalar(DataType::U32);
        let output = ArrayType::new_static(DataType::F32, [80, 16]);
        let definition = projections::definition(&input, &tiles, &limit, &output, &output).unwrap();
        let kernel = definition.verify().unwrap();
        let work = LoopWork::new(&kernel).unwrap();
        let step = work.entry().only_loop().unwrap();
        let body = step.body();
        let update = body.update(0).unwrap().product();
        let group = |stores: &[usize]| {
            let copies = Schedule::ordinary(&work).with_copies(|copies| copies.stage(&body.load(0)?, 2, None))?;
            copies.with_groups(&step, |groups| {
                groups.issue(&[&body.product(1)?, &body.product(0)?])?;
                groups.issue(&[&update])?;
                for &index in stores {
                    groups.store(&body.store(index)?)?;
                }
                Ok(())
            })
        };
        for (stores, expected) in [
            (&[0][..], "missing tile store in the requested groups"),
            (&[0, 0], "the product or store was already scheduled"),
            (&[1, 0], "the requested order crosses a reference access or nested region"),
        ] {
            let Error::Instruction { source, .. } = group(stores).unwrap_err() else { panic!() };
            assert!(matches!(*source, Error::Invalid { message } if message == expected));
        }

        let rows = body.rows_feeding(update.lhs()).unwrap();
        let transpose = body.rows_feeding(body.product(0).unwrap().rhs()).unwrap();
        let plan = group(&[0, 1])
            .unwrap()
            .with_rows(128, |roles| {
                roles.assign(2..3, &transpose[0])?;
                roles.assign_strip(0..2, 4, &rows)
            })
            .unwrap();
        let target = Target::new(10, 0).unwrap();
        let schedule = KernelSchedule::new();
        let options = Options::default().with_loop_schedule(plan);
        let report = Compiler.report(&kernel, &target, &options, &schedule);
        report.require_applied(&format!("loop_order[{}]", body.id().index())).unwrap();

        // Validate the source before applying a permutation that names a region absent from this kernel.
        let other = copy_definition(ArrayType::scalar(DataType::F32));
        assert!(matches!(
            Compiler.admit(&other.verify().unwrap(), &target, &options, &schedule),
            Err(KernelCompilationError::Compiler(Error::Invalid { message }))
                if message == "the loop schedule belongs to a different kernel or loop configuration",
        ));

        // The transpose moved with its consumer. The report still refers to the submitted instruction.
        let row = transpose[0].instruction();
        report.require_applied(&format!("row_warps[{},{}]", row.region().index(), row.index())).unwrap();
        let products = body.products().map(|product| product.instruction()).collect::<Vec<_>>();
        for (index, (id, _)) in definition.body().entry_region_ref().instructions_in_closure().enumerate() {
            if id == row {
                assert!(!report.settings().contains_key(&format!("precision[{index}]")));
            } else if products.contains(&id) {
                report.require_applied(&format!("precision[{index}]")).unwrap();
                assert_eq!(
                    report.settings()[&format!("instruction[{index}]")],
                    KernelSetting::Applied("scalar dot".into())
                );
            }
        }

        let explicit = Compiler.compile(&kernel, &target, &options, &schedule).unwrap();
        let baseline = Options::default().with_launch(Launch::new(128).unwrap());
        let original = Compiler.compile(&kernel, &target, &baseline, &schedule).unwrap();
        assert_eq!(explicit.launch(), original.launch());
        assert_ne!(explicit.hash(), original.hash());
    }

    #[test]
    fn test_schedule_with_rows() {
        let definition = sum_definition(192);
        let work = LoopWork::new(&definition.verify().unwrap()).unwrap();
        let schedule = Schedule::ordinary(&work);
        for threads in [0, 48, 1056] {
            assert_invalid(
                schedule.clone().with_rows(threads, |_| unreachable!()),
                "a row schedule requires one to 32 whole warps",
            );
        }
        assert_invalid(schedule.clone().with_rows(64, |_| Ok(())), "a row schedule requires at least one instruction");

        let assigned = schedule.with_rows(64, |roles| roles.assign(0..1, &negation(&work))).unwrap();
        assert_invalid(assigned.with_rows(64, |_| unreachable!()), "the schedule already assigns row warps");
    }

    #[test]
    fn test_schedule_with_wgmma() {
        let definition = wgmma_accumulate_definition(64, [DataType::BF16; 2]);
        let kernel = definition.verify().unwrap();
        let work = LoopWork::new(&kernel).unwrap();
        let product = work.entry().product(0).unwrap();
        let separate = Schedule::ordinary(&work)
            .with_wgmma(&product, |groups| {
                for _ in 0..2 {
                    groups.issue()?;
                    groups.commit()?;
                }
                groups.wait(1)?;
                groups.wait(0)
            })
            .unwrap();
        let id = product.instruction();
        assert_invalid_at(
            separate.clone().with_wgmma(&product, |_| unreachable!()),
            id,
            "the warpgroup product already has a commit order",
        );

        let other = LoopWork::new(&warp_mma_definition().verify().unwrap()).unwrap();
        let warp = other.entry().product(0).unwrap();
        assert_invalid_at(
            separate.clone().with_wgmma(&warp, |_| unreachable!()),
            warp.instruction(),
            "the instruction belongs to a different kernel",
        );
        assert_invalid_at(
            Schedule::ordinary(&other).with_wgmma(&warp, |_| unreachable!()),
            warp.instruction(),
            "WGMMA groups require an explicit warpgroup product",
        );

        // A pipeline of two groups issues and awaits the same groups, so both requests share one compiled kernel. The
        // order still matters for the default depth, which drains every group before the next issue.
        let target = Target::new(9, 0).unwrap();
        let setting = format!("wgmma_order[{},{}]", id.region().index(), id.index());
        let compile = |choice: LoopSchedule, stages| {
            let options = Options::default().with_launch(Launch::new(128).unwrap()).with_loop_schedule(choice);
            let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(stages).unwrap());
            let report = Compiler.report(&kernel, &target, &options, &schedule);
            let key = Compiler.code_generation_key(&target, &options, &report).unwrap();
            let key = report.tuning_key(key).unwrap();
            let hash = *Compiler.compile(&kernel, &target, &options, &schedule).unwrap().hash();
            ((key, hash), report.settings().contains_key(&setting))
        };
        let (automatic, _) = compile(LoopSchedule::Ordinary, 2);
        assert_eq!(compile(separate.clone().into(), 2), (automatic, false));
        let (automatic, _) = compile(LoopSchedule::Ordinary, 1);
        let (explicit, reported) = compile(separate.into(), 1);
        assert_ne!(explicit.1, automatic.1);
        assert!(reported);
    }

    #[test]
    fn test_schedule_with_wgmma_of_traced_kernel() {
        let left = Array::matrix(64, 144, vec![bf16::from_f32(1.0); 64 * 144]).unwrap();
        let right = Array::matrix(144, 8, vec![bf16::from_f32(0.5); 144 * 8]).unwrap();
        let output = ArrayType::new_static(DataType::F32, [64, 8]);
        let parameters = vec![
            KernelParameter::whole_array(left.r#type().into_owned(), KernelParameterAccess::ReadOnly).unwrap(),
            KernelParameter::whole_array(right.r#type().into_owned(), KernelParameterAccess::ReadOnly).unwrap(),
            KernelParameter::whole_array(output, KernelParameterAccess::WriteOnly).unwrap(),
        ];
        let call = KernelCallOperation::new(Grid::empty(), parameters).unwrap();
        let target = Target::new(9, 0).unwrap();
        let (definition, choice) = ExplicitKernel::trace(call, Launch::new(128).unwrap(), |_, references, _| {
            let left = MatrixRef::new(&references[0])?;
            let right = MatrixRef::new(&references[1])?;
            references[2].write(&left.wgmma(&right, None)?)
        })
        .unwrap();

        // Nine instructions would need an intermediate wait to commit each separately. Commit three at
        // a time and keep the second group in flight while issuing the third.
        let kernel = definition.verify().unwrap();
        let work = LoopWork::new(&kernel).unwrap();
        let product = work.entry().product(0).unwrap();
        let order = |sizes: [usize; 3]| {
            choice
                .clone()
                .with_wgmma(&product, |groups| {
                    for (index, size) in sizes.into_iter().enumerate() {
                        for _ in 0..size {
                            groups.issue()?;
                        }
                        groups.commit()?;
                        if index == 1 {
                            groups.wait(1)?;
                        }
                    }
                    groups.wait(0)
                })
                .unwrap()
        };
        let options = Options::default().with_loop_schedule(order([3, 3, 3]));
        let schedule = KernelSchedule::new();
        let outputs = Compiler.interpret(&kernel, &target, &options, &schedule, vec![left, right], 1).unwrap();
        assert_eq!(outputs, vec![Array::matrix(64, 8, vec![72.0f32; 64 * 8]).unwrap()]);

        // The number of commits alone cannot identify the code. Changing just the first boundary moves
        // the commit before the third issue.
        let compile = |options: &Options| {
            let report = Compiler.report(&kernel, &target, options, &schedule);
            let key = Compiler.code_generation_key(&target, options, &report).unwrap();
            let compiled = Compiler.compile(&kernel, &target, options, &schedule).unwrap();
            (key, compiled)
        };
        let (key, compiled) = compile(&options);
        let (other_key, other) = compile(&Options::default().with_loop_schedule(order([2, 4, 3])));
        assert_ne!(key, other_key);
        assert_ne!(compiled.module(), other.module());

        let result = choice.with_wgmma(&product, |groups| {
            for _ in 0..9 {
                groups.issue()?;
                groups.commit()?;
            }
            groups.wait(0)
        });
        assert_invalid_at(result, product.instruction(), "WGMMA cannot have more than eight outstanding groups");
    }

    #[test]
    fn test_schedule_with_dynamic_grid() {
        let work = projection_work();
        let once = Schedule::ordinary(&work).with_dynamic_grid().unwrap();
        assert_ne!(once, Schedule::ordinary(&work));
        assert_eq!(once.clone().with_dynamic_grid().unwrap(), once);
    }

    #[test]
    fn test_schedule_with_dynamic_grid_after_inputs() {
        let work = projection_work();
        let body = work.entry().only_loop().unwrap().body();
        let order = Schedule::single_block(&work, |pipeline| {
            pipeline.project(&body.product(0)?)?;
            pipeline.update(&body.product(1)?)
        })
        .unwrap();
        assert!(!order.claims_after_inputs());
        let schedule = order.with_dynamic_grid_after_inputs().unwrap();
        assert!(schedule.claims_after_inputs());
        assert_eq!(schedule.clone().with_dynamic_grid_after_inputs().unwrap(), schedule);
        assert_invalid(
            Schedule::ordinary(&work).with_dynamic_grid_after_inputs(),
            "claiming work after input issue requires a single-block schedule",
        );
    }

    #[test]
    fn test_schedule_with_independent_progress() {
        let work = projection_work();
        let body = work.entry().only_loop().unwrap().body();
        let order = Schedule::single_block(&work, |pipeline| {
            pipeline.project(&body.product(0)?)?;
            pipeline.update(&body.product(1)?)
        })
        .unwrap();
        let ordinary = Schedule::ordinary(&work);
        for schedule in [ordinary.clone(), ordinary.with_dynamic_grid().unwrap(), order.clone()] {
            assert_invalid(
                schedule.with_independent_progress(),
                "independent progress requires a single-block grid claim after input issue",
            );
        }

        let together = order.with_dynamic_grid_after_inputs().unwrap();
        let independent = together.clone().with_independent_progress().unwrap();
        assert!(!together.independent_progress());
        assert!(independent.claims_after_inputs());
        assert!(LoopSchedule::from(independent.clone()).independent_progress());
        assert_eq!(independent.clone().with_independent_progress().unwrap(), independent);
        assert_eq!(independent.clone().with_dynamic_grid_after_inputs().unwrap(), independent);
    }

    #[test]
    fn test_schedule_with_continuous_inputs() {
        let work = projection_work();
        let body = work.entry().only_loop().unwrap().body();
        let order = Schedule::single_block(&work, |pipeline| {
            pipeline.project(&body.product(0)?)?;
            pipeline.update(&body.product(1)?)
        })
        .unwrap();
        let together = order.with_dynamic_grid_after_inputs().unwrap();
        let independent = together.clone().with_independent_progress().unwrap();
        for schedule in [Schedule::ordinary(&work), together] {
            assert_invalid(schedule.with_continuous_inputs(), "continuous inputs require independent progress");
        }
        let continuous = independent.clone().with_continuous_inputs().unwrap();
        assert_ne!(independent, continuous);
        assert!(!independent.continuous_inputs());
        assert_eq!(continuous.clone().with_dynamic_grid_after_inputs().unwrap(), continuous);
        assert_eq!(continuous.clone().with_independent_progress().unwrap(), continuous);
        assert_eq!(continuous.clone().with_continuous_inputs().unwrap(), continuous);
        let schedule = LoopSchedule::from(continuous);
        assert!(schedule.independent_progress());
        assert!(schedule.continuous_inputs());
        assert_eq!(schedule.description(), "Explicit(Products(SingleBlock), independent progress, continuous inputs)");
    }

    #[test]
    fn test_schedule_with_output_panel_releases() {
        let work = projection_work();
        let body = work.entry().only_loop().unwrap().body();
        let order = Schedule::single_block(&work, |pipeline| {
            pipeline.project(&body.product(0)?)?;
            pipeline.update(&body.product(1)?)
        })
        .unwrap();
        let together = order.clone().with_dynamic_grid_after_inputs().unwrap();
        for schedule in [Schedule::ordinary(&work), order, together.clone()] {
            assert_invalid(schedule.with_output_panel_releases(), "output panel releases require independent progress");
        }

        let independent = together.with_independent_progress().unwrap();
        let panels = independent.clone().with_output_panel_releases().unwrap();
        assert!(!independent.output_panel_releases());
        assert!(panels.output_panel_releases());
        assert!(!panels.continuous_inputs());
        assert_eq!(panels.clone().with_output_panel_releases().unwrap(), panels);
        assert_eq!(panels.clone().with_independent_progress().unwrap(), panels);
        let both = panels.with_continuous_inputs().unwrap();
        assert_eq!(independent.with_continuous_inputs().unwrap().with_output_panel_releases().unwrap(), both);
        assert_eq!(both.clone().with_dynamic_grid_after_inputs().unwrap(), both);
        assert_eq!(
            LoopSchedule::from(both).description(),
            "Explicit(Products(SingleBlock), independent progress, continuous inputs, output panel releases)",
        );
    }

    #[test]
    fn test_schedule_with_dependent_launch() {
        let work = LoopWork::new(&sum_definition(192).verify().unwrap()).unwrap();
        let store = work.entry().store(0).unwrap();
        let plan = Schedule::ordinary(&work).with_dependent_launch(&store).unwrap();
        assert_invalid_at(
            plan.with_dependent_launch(&store),
            store.instruction(),
            "the schedule already launches dependents",
        );

        let other = LoopWork::new(&sum_definition(256).verify().unwrap()).unwrap();
        let foreign = other.entry().store(0).unwrap();
        assert_invalid_at(
            Schedule::ordinary(&work).with_dependent_launch(&foreign),
            foreign.instruction(),
            "the instruction belongs to a different kernel",
        );
    }

    #[test]
    fn test_schedule_with_dependent_launch_in_loop() {
        /// Stores one tile in each iteration.
        #[kernel(crate = "ryft_kernels")]
        fn copy(
            #[input(data_type = F32, rank = 1)] input: &Array,
            #[inout(data_type = F32, rank = 1)] output: &mut Array,
        ) {
            let tiles = input.tiles([4]).pad(0.0);
            let outputs = output.tiles([4]);
            for index in 0..2 {
                outputs.reduce_sum([index], tiles.load([index]));
            }
        }

        let array = ArrayType::new_static(DataType::F32, [8]);
        let definition = copy::definition(&array, &array).unwrap();
        let work = LoopWork::new(&definition.verify().unwrap()).unwrap();
        let store = work.entry().only_loop().unwrap().body().store(0).unwrap();
        assert_invalid_at(
            Schedule::ordinary(&work).with_dependent_launch(&store),
            store.instruction(),
            "a dependent launch requires an entry tile store",
        );
    }

    #[test]
    fn test_schedule_with_barrier_tests() {
        let definition = copy_definition(ArrayType::scalar(DataType::F32));
        let kernel = definition.verify().unwrap();
        let work = LoopWork::new(&kernel).unwrap();
        let choice = Schedule::ordinary(&work).with_barrier_tests().unwrap();
        let options = Options::default().with_launch(Launch::new(128).unwrap()).with_loop_schedule(choice);
        let target = Target::new(10, 0).unwrap();
        assert!(matches!(
            Compiler.admit(&kernel, &target, &options, &KernelSchedule::new()),
            Err(KernelCompilationError::Compiler(Error::Invalid { message }))
                if message == "a barrier test requires an explicit tensor memory wait in a non-empty grid",
        ));
    }

    #[test]
    fn test_schedule_with_register_limits() {
        let definition = copy_definition(ArrayType::scalar(DataType::F32));
        let kernel = definition.verify().unwrap();
        let work = LoopWork::new(&kernel).unwrap();
        for limits in [[16, 64], [32, u16::MAX], [40, 41], [128, 128], [40, 64]] {
            // SAFETY: No schedule with these invalid limits is launched.
            let result = unsafe { Schedule::ordinary(&work).with_register_limits(limits) };
            assert_invalid(
                result,
                &format!(
                    "register limits must differ, be multiples of 8 in 24..=256 and average a multiple of 8, \
                     got {limits:?}",
                ),
            );
        }

        // SAFETY: The test never launches the kernel. A launch would require 128 registers per thread at entry.
        let choice = unsafe { Schedule::ordinary(&work).with_register_limits([24, 232]) }.unwrap();
        // SAFETY: As above.
        let repeated = unsafe { choice.clone().with_register_limits([24, 232]) };
        assert_invalid(repeated, "the schedule already limits registers");

        let options = Options::default().with_launch(Launch::new(256).unwrap()).with_loop_schedule(choice);
        let target = Target::new(10, 0).unwrap();
        let inputs = vec![Array::scalar(1.0f32).unwrap()];
        assert!(matches!(
            Compiler.interpret(&kernel, &target, &options, &KernelSchedule::new(), inputs, 1),
            Err(KernelCompilationError::Compiler(Error::Invalid { message }))
                if message == "cannot interpret an unverified GPU schedule",
        ));

        for (target, options, expected) in [
            (
                target.clone(),
                options.clone().with_launch(Launch::new(192).unwrap()),
                "register limits require a non-empty grid with one block of 256 threads per cluster",
            ),
            (
                target.with_ptx_version(7, 8),
                options,
                "register limits require an architecture supporting `setmaxnreg` and PTX 8.0 or later",
            ),
        ] {
            assert!(matches!(
                Compiler.admit(&kernel, &target, &options, &KernelSchedule::new()),
                Err(KernelCompilationError::Compiler(Error::Invalid { message })) if message == expected,
            ));
        }
    }

    #[test]
    fn test_schedule_with_split_product_order() {
        let work = projection_work();
        let step = work.entry().only_loop().unwrap();
        let order = SplitProductOrder::new(&step, &[SplitProductStep::Join]).unwrap();
        let split_products =
            || Schedule::split_products(&step, RowPublication::Together, SplitProductPlacement::default()).unwrap();
        assert_invalid(
            split_products()
                .with_split_product_order(order.clone())
                .unwrap()
                .with_split_product_order(order.clone()),
            "the schedule already has a split-product order",
        );
        assert_invalid(
            Schedule::ordinary(&work).with_split_product_order(order),
            "a split-product order requires a split-product schedule",
        );

        let other = other_work();
        let foreign = SplitProductOrder::new(&other.entry().only_loop().unwrap(), &[SplitProductStep::Join]).unwrap();
        assert_invalid(
            split_products().with_split_product_order(foreign),
            "the split-product order belongs to a different loop",
        );
    }

    #[test]
    fn test_schedule_with_matrix_order() {
        let work = projection_work();
        let other = other_work();
        let step = work.entry().only_loop().unwrap();
        let order = |step: &WorkLoop<'_>| {
            MatrixOrder::new(step, |issuer| step.body().products().try_for_each(|product| issuer.product(&product, 0)))
                .unwrap()
        };
        let split_products =
            || Schedule::split_products(&step, RowPublication::Together, SplitProductPlacement::default()).unwrap();
        assert_invalid(
            split_products().with_matrix_order(order(&step)).unwrap().with_matrix_order(order(&step)),
            "the schedule already has a matrix order",
        );
        assert_invalid(
            split_products().with_matrix_order(order(&other.entry().only_loop().unwrap())),
            "the matrix order belongs to a different loop",
        );
        assert_invalid(
            Schedule::ordinary(&work).with_matrix_order(order(&step)),
            "a matrix order requires a split-product schedule",
        );
    }

    #[test]
    fn test_schedule_with_matrix_order_compilation() {
        let definition = project::<0, 256>();
        let kernel = definition.verify().unwrap();
        let work = LoopWork::new(&kernel).unwrap();
        let step = work.entry().only_loop().unwrap();
        let body = step.body();

        // The left input of the first update also supplies the reduction. The other update can start once the rows
        // derived from the first projection are ready. Delay the next projection independently of row publication.
        let order = |advance: bool, release: bool| {
            MatrixOrder::new(&step, |issuer| {
                let first = body.product(0)?;
                let second = body.product(1)?;
                let reduction = body.only_reduction()?.product()?;
                let shared = body.update_using_lhs(reduction.lhs().transpose_source([1, 0])?)?;
                let other = body.updates().find(|update| *update != shared).unwrap();
                if !advance {
                    issuer.product(&first, 0)?;
                }
                issuer.product(&second, 0)?;
                issuer.wait(Completion::Staged(0))?;
                issuer.wait(Completion::Transformed)?;
                issuer.product(&other.product(), 0)?;
                if advance {
                    issuer.advance(&first)?;
                }
                issuer.wait(Completion::Staged(1))?;
                issuer.wait(Completion::Ready)?;
                issuer.product(&shared.product(), 0)?;
                if release {
                    issuer.wait_previous(Completion::Released)?;
                }
                issuer.product(&reduction, 0)?;
                issuer.commit(Completion::Reduced)
            })
            .unwrap()
        };
        let (target, options) = dual_configuration(448);
        let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(2).unwrap());
        let plan = Schedule::split_products(&step, RowPublication::Early, SplitProductPlacement::default()).unwrap();
        let roles = split_product_order(&step, RowPublication::Early);
        assert_eq!(
            roles,
            SplitProductOrder::from_products(
                &plan,
                &step,
                [&body.product(0).unwrap(), &body.product(1).unwrap()],
                [&body.update(0).unwrap().product(), &body.update(1).unwrap().product()],
            )
            .unwrap(),
        );
        let custom = |order| {
            let plan = plan.clone().with_split_product_order(roles.clone()).unwrap();
            options.clone().with_loop_schedule(plan.with_matrix_order(order).unwrap())
        };
        let automatic = Compiler.compile(&kernel, &target, &options, &schedule).unwrap();
        let grouped = MatrixOrder::from_products(
            &plan,
            &step,
            [&body.product(0).unwrap(), &body.product(1).unwrap()],
            [&body.update(0).unwrap().product(), &body.update(1).unwrap().product()],
        )
        .unwrap();
        assert_eq!(grouped, order(true, true));
        let advanced = Compiler.compile(&kernel, &target, &custom(grouped), &schedule).unwrap();
        let delayed = Compiler.compile(&kernel, &target, &custom(order(false, true)), &schedule).unwrap();
        assert_eq!(advanced.hash(), automatic.hash());
        assert_ne!(delayed.hash(), automatic.hash());
        assert_eq!(delayed.shared_memory_bytes(), automatic.shared_memory_bytes());

        let incomplete = custom(order(true, false));
        let error = Compiler.admit(&kernel, &target, &incomplete, &schedule).unwrap_err();
        let KernelCompilationError::Unsupported { location: Some(location), requested, .. } = error else { panic!() };
        assert_eq!(location.instruction(), step.instruction());
        assert_eq!(
            requested,
            "cannot apply `Products(SplitProducts)` (the matrix order omits a required panel, wait or commit)"
        );
    }

    #[test]
    fn test_schedule_with_matrix_order_mxfp8() {
        /// Both sums read the same tile. The second sum uses the same rows as the reduction before transposition.
        #[kernel(crate = "ryft_kernels", extension = GpuOperation)]
        fn products(
            #[input(data_type = F8E4M3FN, rank = 2)] left: &Array,
            #[input(data_type = F8E4M3FN, rank = 2)] right: &Array,
            #[input(data_type = F8E8M0FNU, rank = 2)] factors: &Array,
            #[input(data_type = F8E4M3FN, rank = 2)] rows: &Array,
            #[input(data_type = F8E8M0FNU, rank = 2)] scales: &Array,
            #[input(data_type = F8E4M3FN, rank = 2)] fixed: &Array,
            #[input(data_type = F8E8M0FNU, rank = 2)] blocks: &Array,
            #[inout(data_type = F32, rank = 2)] totals: &mut Array,
            #[output(data_type = BF16, shape = [128, 256])] x: &mut Array,
            #[output(data_type = BF16, shape = [128, 256])] y: &mut Array,
        ) {
            let a = left.load();
            let b = right.load();
            let scale = factors.load();
            let values = rows.tiles([128, 256]).pad(0);
            let groups = scales.tiles([128, 8]).pad(1);
            let weights = fixed.tiles([256, 128]).pad(0);
            let weight_scales = blocks.tiles([256, 4]).pad(1);
            let source = fixed.load();
            let source_scales = blocks.load();
            let updates = totals.tiles([128, 256]);
            let mut first = zeros::<f32>([128, 256]);
            let mut second = zeros::<f32>([128, 256]);
            let mut index = 0u32;

            #[bound(2)]
            while index < 2u32 {
                let tile = values.load([index, 0u32]).transpose([1, 0]);
                let row_scales = groups.load([index, 0u32]);
                let p = tmem_scaled_matmul(a, tile, scale, row_scales);
                let q = tmem_scaled_matmul(b, tile, scale, row_scales);
                let (shared, shared_scales) = mxfp8_quantize(p);
                let (other, other_scales) = mxfp8_quantize(q);
                let (transposed, columns) = mxfp8_quantize(p.transpose([1, 0]));
                let matrix = weights.load([0u32, 0u32]).transpose([1, 0]);
                let matrix_scales = weight_scales.load([0u32, 0u32]);

                first += tmem_scaled_matmul(other, matrix, other_scales, matrix_scales);
                second += tmem_scaled_matmul(shared, matrix, shared_scales, matrix_scales);
                let contribution = tmem_scaled_matmul(transposed, source.transpose([1, 0]), columns, source_scales);
                updates.reduce_sum([index, 0u32], contribution);
                index += 1u32;
            }

            x.store(first as bf16);
            y.store(second as bf16);
        }

        let matrix = ArrayType::new_static(DataType::F8E4M3FN, [128, 256]);
        let definition = products::definition(
            &matrix,
            &matrix,
            &ArrayType::new_static(DataType::F8E8M0FNU, [128, 8]),
            &ArrayType::new_static(DataType::F8E4M3FN, [256, 256]),
            &ArrayType::new_static(DataType::F8E8M0FNU, [256, 8]),
            &ArrayType::new_static(DataType::F8E4M3FN, [256, 128]),
            &ArrayType::new_static(DataType::F8E8M0FNU, [256, 4]),
            &ArrayType::new_static(DataType::F32, [256, 256]),
        )
        .unwrap();
        assert_scaled_matrix_order(&definition);
    }

    #[test]
    fn test_schedule_with_matrix_order_nvfp4_projection() {
        /// Both updates depend on the ordinary `FP8` projection and the packed `NVFP4` projection.
        #[kernel(crate = "ryft_kernels", extension = GpuOperation)]
        fn products(
            #[input(data_type = U8, rank = 2)] fixed: &Array,
            #[input(data_type = F8E4M3FN, rank = 2)] scales: &Array,
            #[input(data_type = U8, rank = 2)] tiles: &Array,
            #[input(data_type = F8E4M3FN, rank = 2)] blocks: &Array,
            #[input(data_type = F8E4M3FN, rank = 2)] left: &Array,
            #[input(data_type = F8E5M2, rank = 2)] right: &Array,
            #[inout(data_type = F32, rank = 2)] totals: &mut Array,
            #[output(data_type = BF16, shape = [128, 128])] x: &mut Array,
            #[output(data_type = BF16, shape = [128, 128])] y: &mut Array,
        ) {
            let elements = fixed.load();
            let factors = scales.load();
            let codes = tiles.tiles([128, 64]).pad(0);
            let groups = blocks.tiles([128, 8]).pad(1);
            let matrix = left.load();
            let rows = right.tiles([128, 128]).pad(0);
            let updates = totals.tiles([128, 128]);
            let mut first = zeros::<f32>([128, 128]);
            let mut second = zeros::<f32>([128, 128]);
            let mut index = 0u32;

            #[bound(2)]
            while index < 2u32 {
                let input = rows.load([index, 0u32]);
                let a = matrix.dot::<f32>(input.transpose([1, 0]));
                let b = tmem_scaled_matmul(elements, codes.load([index, 0u32]), factors, groups.load([index, 0u32]));
                let shared = (a + b).maximum(-448.0).minimum(448.0) as f8e4m3fn;
                let other = (a - b).maximum(-448.0).minimum(448.0) as f8e4m3fn;

                first += shared.dot::<f32>(input);
                second += other.dot::<f32>(input);
                updates.reduce_sum([index, 0u32], shared.transpose([1, 0]).dot::<f32>(matrix));
                index += 1u32;
            }

            x.store(first as bf16);
            y.store(second as bf16);
        }

        let definition = products::definition(
            &ArrayType::new_static(DataType::U8, [128, 64]),
            &ArrayType::new_static(DataType::F8E4M3FN, [128, 8]),
            &ArrayType::new_static(DataType::U8, [256, 64]),
            &ArrayType::new_static(DataType::F8E4M3FN, [256, 8]),
            &ArrayType::new_static(DataType::F8E4M3FN, [128, 128]),
            &ArrayType::new_static(DataType::F8E5M2, [256, 128]),
            &ArrayType::new_static(DataType::F32, [256, 128]),
        )
        .unwrap();
        assert_scaled_matrix_order(&definition);
    }

    #[test]
    fn test_schedule_with_projection_slot() {
        let work = projection_work();
        let step = work.entry().only_loop().unwrap();
        let first = step.body().load(0).unwrap();
        let second = step.body().load(1).unwrap();
        let offset = SplitProductOffset::new(65536);
        let split_products =
            Schedule::split_products(&step, RowPublication::Together, SplitProductPlacement::default()).unwrap();
        let pinned = split_products.clone().with_projection_slot(&first, offset).unwrap();
        assert_invalid_at(
            pinned.clone().with_projection_slot(&first, SplitProductOffset::new(0)),
            first.instruction(),
            "the projection load already has a slot",
        );
        assert_invalid_at(
            pinned.with_projection_slot(&second, offset),
            second.instruction(),
            "two projection slots cannot start at byte 65536",
        );

        let other = other_work();
        let foreign = other.entry().only_loop().unwrap().body().load(0).unwrap();
        assert_invalid_at(
            split_products.with_projection_slot(&foreign, offset),
            foreign.instruction(),
            "the instruction belongs to a different kernel",
        );
        assert_invalid(
            Schedule::ordinary(&work).with_projection_slot(&first, offset),
            "a projection slot requires a split-product schedule",
        );
    }

    #[test]
    fn test_schedule_with_projection_slot_compilation() {
        let definition = project::<0, 256>();
        let kernel = definition.verify().unwrap();
        let work = LoopWork::new(&kernel).unwrap();
        let step = work.entry().only_loop().unwrap();
        let first = step.body().load(0).unwrap();
        let second = step.body().load(1).unwrap();
        let (target, options) = dual_configuration(448);
        let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(2).unwrap());
        let placement = |plan| {
            let options = options.clone().with_loop_schedule(plan);
            let report = Compiler.report(&kernel, &target, &options, &schedule);
            report.require_applied("split_product_protocol").unwrap();
            let key = Compiler.code_generation_key(&target, &options, &report).unwrap();
            let module = Compiler.compile(&kernel, &target, &options, &schedule).unwrap();
            (key, module.hash().to_vec(), module.shared_memory_bytes())
        };

        // The two stages alternate the slots. Pinning either first-iteration load determines both addresses.
        let plan = Schedule::split_products(&step, RowPublication::Early, SplitProductPlacement::default()).unwrap();
        let low = SplitProductOffset::new(65536);
        let high = SplitProductOffset::new(98304);
        let original = placement(plan.clone());
        let moved = plan.clone().with_projection_slot(&first, high).unwrap();
        let changed = placement(moved.clone());
        assert_eq!(changed, placement(moved.with_projection_slot(&second, low).unwrap()));
        assert_eq!(original, placement(plan.clone().with_projection_slot(&first, low).unwrap()));
        assert_ne!(original.0, changed.0);
        assert_ne!(original.1, changed.1);
        assert_eq!(original.2, changed.2);

        let invalid = plan.with_projection_slot(&first, SplitProductOffset::new(65537)).unwrap();
        let options = options.with_loop_schedule(invalid);
        let error = Compiler.admit(&kernel, &target, &options, &schedule).unwrap_err();
        let KernelCompilationError::Unsupported { location: Some(location), requested, .. } = error else { panic!() };
        assert_eq!(location.instruction(), first.instruction());
        assert_eq!(
            requested,
            "cannot apply `Products(SplitProducts)` (requires an equal-sized projection slot at the requested \
             byte offset)",
        );
    }

    #[test]
    fn test_schedule_with_row_fragments() {
        let work = LoopWork::new(&project::<0, 256>().verify().unwrap()).unwrap();
        let step = work.entry().only_loop().unwrap();
        let body = step.body();
        let first = body.product(0).unwrap();
        let second = body.product(1).unwrap();
        let pair = [&first, &second];
        let plan = Schedule::split_products(&step, RowPublication::Early, SplitProductPlacement::default()).unwrap();
        let fragments = plan.clone().with_row_fragments(pair, 32).unwrap();
        let requested = LoopSchedule::from(fragments.clone());

        assert_eq!(
            requested.split_product_choices().unwrap().row_fragments(),
            Some(([first.instruction(), second.instruction()], 32)),
        );
        assert_invalid(fragments.clone().with_row_fragments(pair, 32), "the schedule already specifies row fragments");
        assert_invalid(
            plan.clone().with_row_fragments([&first, &first], 32),
            "row fragments require two distinct projections",
        );
        let other = other_work();
        let foreign = other.entry().only_loop().unwrap().body().product(0).unwrap();
        assert_invalid_at(
            plan.clone().with_row_fragments([&first, &foreign], 32),
            foreign.instruction(),
            "the instruction belongs to a different kernel",
        );
        assert_invalid(
            Schedule::ordinary(&work).with_row_fragments(pair, 32),
            "row fragmentation requires a split-product schedule",
        );

        let together =
            Schedule::split_products(&step, RowPublication::Together, SplitProductPlacement::default()).unwrap();
        let required = "row fragments require verification, early publication and 32 columns per thread";
        assert_invalid(together.with_row_fragments(pair, 32), required);
        for width in [0, 16, 64] {
            assert_invalid(plan.clone().with_row_fragments(pair, width), required);
        }

        let order = MatrixOrder::new(&step, |issuer| body.products().try_for_each(|p| issuer.product(&p, 0))).unwrap();
        let both = plan
            .with_matrix_order(order)
            .unwrap()
            .with_split_product_order(split_product_order(&step, RowPublication::Early))
            .unwrap();
        // SAFETY: The unchecked plan only tests validation. No kernel is launched.
        let unchecked = unsafe { both.without_protocol_verification() }.unwrap();
        assert_invalid(unchecked.with_row_fragments(pair, 32), required);
        // SAFETY: This request must fail before it can be installed.
        let disabled = unsafe { fragments.without_protocol_verification() };
        assert_invalid(disabled, "row fragments require dependency verification");
    }

    #[test]
    fn test_schedule_with_fragment_read_joins() {
        let work = LoopWork::new(&project::<0, 256>().verify().unwrap()).unwrap();
        let step = work.entry().only_loop().unwrap();
        let body = step.body();
        let plan = Schedule::split_products(&step, RowPublication::Early, SplitProductPlacement::default()).unwrap();
        assert_invalid(plan.clone().with_fragment_read_joins(), "fragment read joins require row fragments");
        let fragments = plan.with_row_fragments([&body.product(0).unwrap(), &body.product(1).unwrap()], 32).unwrap();
        assert_eq!(fragments.split_product_settings(&step).unwrap().fragment_join(), FragmentJoin::AfterEvaluation);
        let joined = fragments.clone().with_fragment_read_joins().unwrap();
        assert_eq!(joined.split_product_settings(&step).unwrap().fragment_join(), FragmentJoin::BeforeEvaluation);
        let reads = "the schedule already specifies fragment read joins";
        assert_invalid(joined.clone().with_fragment_read_joins(), reads);
        assert_invalid(joined.with_shared_fragment_join(), reads);

        let plan = Schedule::split_products(&step, RowPublication::Early, SplitProductPlacement::default()).unwrap();
        assert_invalid(plan.with_shared_fragment_join(), "a shared fragment join requires row fragments");
        let shared = fragments.with_shared_fragment_join().unwrap();
        assert_eq!(shared.split_product_settings(&step).unwrap().fragment_join(), FragmentJoin::Shared);
        let duplicate = "the schedule already specifies a shared fragment join";
        assert_invalid(shared.clone().with_shared_fragment_join(), duplicate);
        assert_invalid(shared.with_fragment_read_joins(), duplicate);
    }

    #[test]
    fn test_schedule_with_projection_mask() {
        let work = LoopWork::new(&project::<0, 256>().verify().unwrap()).unwrap();
        let step = work.entry().only_loop().unwrap();
        let body = step.body();
        let first = body.product(0).unwrap();
        let second = body.product(1).unwrap();
        let plan = Schedule::split_products(&step, RowPublication::Early, SplitProductPlacement::default()).unwrap();
        assert_invalid(plan.clone().with_projection_mask(&first), "a projection mask requires row fragments");
        assert_invalid(
            Schedule::ordinary(&work).with_projection_mask(&first),
            "a projection mask requires a split-product schedule",
        );
        let fragments = plan.with_row_fragments([&first, &second], 32).unwrap();
        let other = other_work();
        let foreign = other.entry().only_loop().unwrap().body().product(0).unwrap();
        assert_invalid_at(
            fragments.clone().with_projection_mask(&foreign),
            foreign.instruction(),
            "the instruction belongs to a different kernel",
        );
        assert_invalid_at(
            fragments.clone().with_projection_mask(&second),
            second.instruction(),
            "expected the first fragmented projection",
        );
        let masked = fragments.clone().with_projection_mask(&first).unwrap();
        assert!(!fragments.split_product_settings(&step).unwrap().projection_mask());
        assert!(masked.split_product_settings(&step).unwrap().projection_mask());
        assert_ne!(fragments, masked);
        assert_invalid(masked.clone().with_projection_mask(&first), "the schedule already specifies a projection mask");
        // SAFETY: The request must be rejected before construction of a kernel.
        let disabled = unsafe { masked.without_protocol_verification() };
        assert_invalid(disabled, "row fragments require dependency verification");
    }

    #[test]
    fn test_schedule_with_projection_read_release() {
        let work = LoopWork::new(&project::<0, 256>().verify().unwrap()).unwrap();
        let step = work.entry().only_loop().unwrap();
        let body = step.body();
        let first = body.product(0).unwrap();
        let second = body.product(1).unwrap();
        let plan = Schedule::split_products(&step, RowPublication::Early, SplitProductPlacement::default()).unwrap();
        assert_invalid(
            plan.clone().with_projection_read_release(&first),
            "a projection read release requires row fragments",
        );
        assert_invalid(
            Schedule::ordinary(&work).with_projection_read_release(&first),
            "a projection read release requires a split-product schedule",
        );
        let fragments = plan.with_row_fragments([&first, &second], 32).unwrap();
        let other = other_work();
        let foreign = other.entry().only_loop().unwrap().body().product(0).unwrap();
        assert_invalid_at(
            fragments.clone().with_projection_read_release(&foreign),
            foreign.instruction(),
            "the instruction belongs to a different kernel",
        );
        assert_invalid_at(
            fragments.clone().with_projection_read_release(&second),
            second.instruction(),
            "expected the first fragmented projection",
        );
        let independent = fragments.clone().with_projection_read_release(&first).unwrap();
        assert!(!fragments.split_product_settings(&step).unwrap().release_by_warp());
        assert!(independent.split_product_settings(&step).unwrap().release_by_warp());
        assert_ne!(fragments, independent);
        assert_invalid(
            independent.clone().with_projection_read_release(&first),
            "the schedule already specifies a projection read release",
        );
        // SAFETY: The request must be rejected before construction of a kernel.
        let disabled = unsafe { independent.without_protocol_verification() };
        assert_invalid(disabled, "row fragments require dependency verification");
    }

    #[test]
    fn test_schedule_with_overlapped_stores() {
        let work = LoopWork::new(&project::<0, 256>().verify().unwrap()).unwrap();
        let step = work.entry().only_loop().unwrap();
        let plan = Schedule::split_products(&step, RowPublication::Early, SplitProductPlacement::default()).unwrap();
        let overlap = plan.clone().with_overlapped_stores().unwrap();
        assert!(!plan.split_product_settings(&step).unwrap().overlapped_stores());
        assert!(overlap.split_product_settings(&step).unwrap().overlapped_stores());
        assert_ne!(plan, overlap);
        assert_invalid(overlap.with_overlapped_stores(), "the schedule already specifies overlapped stores");
        assert_invalid(
            Schedule::ordinary(&work).with_overlapped_stores(),
            "an overlapped store request requires a split-product schedule",
        );
    }

    #[test]
    fn test_schedule_initialize_with_updates() {
        let work = LoopWork::new(&project::<1, 256>().verify().unwrap()).unwrap();
        let step = work.entry().only_loop().unwrap();
        let body = step.body();
        // The kernel adds to the second sum first.
        let first = body.update(1).unwrap().product();
        let second = body.update(0).unwrap().product();
        let projection = body.product(0).unwrap();
        let reduction = body.only_reduction().unwrap().product().unwrap();
        let plan = Schedule::split_products(&step, RowPublication::Early, SplitProductPlacement::default()).unwrap();
        assert_eq!(plan.split_product_settings(&step).unwrap().initialize_with_updates(), None);
        for pair in [[&first, &first], [&projection, &second], [&first, &reduction]] {
            assert_invalid(plan.clone().initialize_with_updates(pair), "expected both running sums' updates");
        }
        let other = LoopWork::new(&project::<0, 256>().verify().unwrap()).unwrap();
        let foreign = other.entry().only_loop().unwrap().body().update(1).unwrap().product();
        assert_invalid_at(
            plan.clone().initialize_with_updates([&first, &foreign]),
            foreign.instruction(),
            "the instruction belongs to a different kernel",
        );
        let reversed = plan.clone().initialize_with_updates([&second, &first]).unwrap();
        let initialized = plan.initialize_with_updates([&first, &second]).unwrap();
        assert_eq!(initialized, reversed);
        assert_eq!(
            initialized.split_product_settings(&step).unwrap().initialize_with_updates(),
            Some([second.instruction(), first.instruction()])
        );
        assert_invalid(
            initialized.initialize_with_updates([&first, &second]),
            "the schedule already specifies update initialization",
        );
    }

    #[test]
    fn test_schedule_with_row_copies() {
        let work = projection_work();
        let step = work.entry().only_loop().unwrap();
        let first = step.body().load(0).unwrap();
        let second = step.body().load(1).unwrap();
        let loads = [&second, &first];
        let plan = Schedule::split_products(&step, RowPublication::Early, SplitProductPlacement::default()).unwrap();
        assert_eq!(plan.split_product_settings(&step).unwrap().row_copies(), None);
        let copies = plan.clone().with_row_copies(loads).unwrap();
        assert_eq!(
            copies.split_product_settings(&step).unwrap().row_copies(),
            Some([second.instruction(), first.instruction()])
        );
        assert_invalid(copies.with_row_copies(loads), "the schedule already specifies row copies");
        assert_invalid_at(
            plan.clone().with_row_copies([&first, &first]),
            first.instruction(),
            "row copies require two distinct loads",
        );
        let other = other_work();
        let foreign = other.entry().only_loop().unwrap().body().load(1).unwrap();
        for pair in [[&foreign, &first], [&first, &foreign]] {
            assert_invalid_at(
                plan.clone().with_row_copies(pair),
                foreign.instruction(),
                "the instruction belongs to a different kernel",
            );
        }
        let together =
            Schedule::split_products(&step, RowPublication::Together, SplitProductPlacement::default()).unwrap();
        assert_invalid(together.with_row_copies(loads), "row copies require verification and early publication");
        assert_invalid(
            Schedule::ordinary(&work).with_row_copies(loads),
            "a row copy request requires a split-product schedule",
        );
    }

    #[test]
    fn test_schedule_with_row_releases() {
        let work = projection_work();
        let step = work.entry().only_loop().unwrap();
        let body = step.body();
        let plan = Schedule::split_products(&step, RowPublication::Early, SplitProductPlacement::default()).unwrap();
        let copies = plan.clone().with_row_copies([&body.load(1).unwrap(), &body.load(0).unwrap()]).unwrap();
        assert_invalid(plan.clone().with_row_releases(), "row releases require independent row copies");
        let releases = copies.clone().with_row_releases().unwrap();
        assert!(!copies.split_product_settings(&step).unwrap().row_releases());
        assert!(releases.split_product_settings(&step).unwrap().row_releases());
        assert_ne!(copies, releases);
        assert_eq!(releases.clone().with_row_releases().unwrap(), releases);
        assert_invalid(
            // SAFETY: Validation rejects this request before any launch.
            unsafe { releases.without_protocol_verification() },
            "row copies require dependency verification",
        );
    }

    #[test]
    fn test_schedule_with_first_copy() {
        let work = LoopWork::new(&project::<0, 256>().verify().unwrap()).unwrap();
        let step = work.entry().only_loop().unwrap();
        let body = step.body();
        let first = body.product(0).unwrap();
        let second = body.product(1).unwrap();
        let plan = Schedule::split_products(&step, RowPublication::Early, SplitProductPlacement::default()).unwrap();
        let copies = plan.clone().with_first_copy(&second).unwrap().with_first_copy(&first).unwrap();
        assert_eq!(
            copies.split_product_settings(&step).unwrap().first_copies(),
            &[first.instruction(), second.instruction()]
        );
        assert_invalid_at(copies.with_first_copy(&first), first.instruction(), "the product already has a first copy");
        let other = other_work();
        let foreign = other.entry().only_loop().unwrap().body().product(0).unwrap();
        assert_invalid_at(
            plan.with_first_copy(&foreign),
            foreign.instruction(),
            "the instruction belongs to a different kernel",
        );
        assert_invalid(
            Schedule::ordinary(&work).with_first_copy(&first),
            "a first copy requires a split-product schedule",
        );
    }

    #[test]
    fn test_schedule_with_joint_copy() {
        let work = LoopWork::new(&project::<0, 256>().verify().unwrap()).unwrap();
        let step = work.entry().only_loop().unwrap();
        let body = step.body();
        let first = body.product(0).unwrap();
        let second = body.product(1).unwrap();
        let mut updates = body.updates();
        let left = updates.next().unwrap().product();
        let right = updates.next().unwrap().product();
        let plan = Schedule::split_products(&step, RowPublication::Early, SplitProductPlacement::default()).unwrap();
        let pair = plan.clone().with_first_copy(&second).unwrap().with_joint_copy(&second, &right).unwrap();
        let copies = pair.clone().with_joint_copy(&first, &left).unwrap();
        let choices = copies.split_product_settings(&step).unwrap();
        assert_eq!(choices.first_copies(), &[second.instruction()]);
        assert_eq!(
            choices.joint_copies(),
            &[(first.instruction(), left.instruction()), (second.instruction(), right.instruction())]
        );
        let duplicate = "the product already belongs to a joint copy";
        assert_invalid_at(pair.clone().with_joint_copy(&second, &left), second.instruction(), duplicate);
        assert_invalid_at(pair.with_joint_copy(&first, &right), right.instruction(), duplicate);
        assert_invalid_at(
            plan.clone().with_joint_copy(&first, &first),
            first.instruction(),
            "a joint copy requires two distinct products",
        );
        let other = other_work();
        let foreign = other.entry().only_loop().unwrap().body().product(1).unwrap();
        assert_invalid_at(
            plan.with_joint_copy(&first, &foreign),
            foreign.instruction(),
            "the instruction belongs to a different kernel",
        );
        assert_invalid(
            Schedule::ordinary(&work).with_joint_copy(&first, &left),
            "a joint copy requires a split-product schedule",
        );
    }

    #[test]
    fn test_schedule_with_projection_copy_order() {
        let work = projection_work();
        let step = work.entry().only_loop().unwrap();
        let first = step.body().product(0).unwrap();
        let order = ProjectionCopyOrder::InvariantFirst;
        let schedule =
            Schedule::split_products(&step, RowPublication::Together, SplitProductPlacement::default()).unwrap();
        let schedule = schedule.with_projection_copy_order(&first, order).unwrap();
        let requested = LoopSchedule::from(schedule.clone());
        assert_eq!(requested.split_product_choices().unwrap().copy_orders, [(first.instruction(), order)]);
        assert_invalid_at(
            schedule.with_projection_copy_order(&first, ProjectionCopyOrder::ChangingFirst),
            first.instruction(),
            "the projection already has a copy order",
        );
        assert_invalid(
            Schedule::ordinary(&work).with_projection_copy_order(&first, order),
            "a projection copy order requires a split-product schedule",
        );
    }

    #[test]
    fn test_schedule_without_protocol_verification() {
        let work = projection_work();
        let step = work.entry().only_loop().unwrap();
        let order = SplitProductOrder::new(&step, &[SplitProductStep::Join]).unwrap();
        let schedule =
            Schedule::split_products(&step, RowPublication::Together, SplitProductPlacement::default()).unwrap();

        // SAFETY: No unchecked schedule in this test is launched.
        let incomplete = unsafe { schedule.with_split_product_order(order).unwrap().without_protocol_verification() };
        assert_invalid(incomplete, "skipping verification requires explicit split-product and matrix orders");
    }

    #[test]
    fn test_schedule_without_protocol_verification_copies() {
        let work = LoopWork::new(&project::<0, 256>().verify().unwrap()).unwrap();
        let step = work.entry().only_loop().unwrap();
        let body = step.body();
        let projection = body.product(0).unwrap();
        let update = body.updates().next().unwrap().product();
        let order = MatrixOrder::new(&step, |issuer| body.products().try_for_each(|p| issuer.product(&p, 0))).unwrap();
        let plan = Schedule::split_products(&step, RowPublication::Early, SplitProductPlacement::default())
            .unwrap()
            .with_matrix_order(order)
            .unwrap()
            .with_split_product_order(split_product_order(&step, RowPublication::Early))
            .unwrap();
        let first = body.load(0).unwrap();
        let second = body.load(1).unwrap();
        let other = body.update(1).unwrap().product();
        let overlap = plan.clone().with_overlapped_stores().unwrap();
        let checked = "overlapped stores require dependency verification";
        // SAFETY: Validation rejects this request before any launch.
        assert_invalid(unsafe { overlap.without_protocol_verification() }, checked);
        let initialized = plan.clone().initialize_with_updates([&update, &other]).unwrap();
        let verification = "update initialization requires dependency verification";
        // SAFETY: Validation rejects this request before any launch.
        assert_invalid(unsafe { initialized.without_protocol_verification() }, verification);
        let rows = plan.clone().with_row_copies([&first, &second]).unwrap();
        // SAFETY: This request must fail before any launch.
        assert_invalid(unsafe { rows.without_protocol_verification() }, "row copies require dependency verification");
        let required = "first and joint copies require dependency verification";
        for scheduled in [
            plan.clone().with_first_copy(&projection).unwrap(),
            plan.clone().with_joint_copy(&projection, &update).unwrap(),
        ] {
            // SAFETY: Validation rejects this request before any launch.
            assert_invalid(unsafe { scheduled.without_protocol_verification() }, required);
        }
        // SAFETY: This test only validates requests and never launches the unchecked schedule.
        let unchecked = unsafe { plan.without_protocol_verification() }.unwrap();
        assert_invalid(
            unchecked.clone().with_row_copies([&first, &second]),
            "row copies require verification and early publication",
        );
        assert_invalid(unchecked.clone().with_overlapped_stores(), checked);
        assert_invalid(unchecked.clone().initialize_with_updates([&update, &other]), verification);
        assert_invalid(unchecked.clone().with_first_copy(&projection), required);
        assert_invalid(unchecked.with_joint_copy(&projection, &update), required);
    }

    #[test]
    fn test_schedule_without_protocol_verification_compilation() {
        let definition = project::<0, 256>();
        let kernel = definition.verify().unwrap();
        let work = LoopWork::new(&kernel).unwrap();
        let step = work.entry().only_loop().unwrap();
        let body = step.body();
        let (target, options) = dual_configuration(448);
        let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(2).unwrap());
        let plan = Schedule::split_products(&step, RowPublication::Together, SplitProductPlacement::default()).unwrap();
        let plan = plan.with_split_product_order(split_product_order(&step, RowPublication::Together)).unwrap();
        let order = MatrixOrder::from_products(
            &plan,
            &step,
            [&body.product(0).unwrap(), &body.product(1).unwrap()],
            [&body.update(0).unwrap().product(), &body.update(1).unwrap().product()],
        )
        .unwrap();
        let complete = plan.clone().with_matrix_order(order).unwrap();
        let key = |plan| {
            let requested = options.clone().with_loop_schedule(plan);
            let report = Compiler.report(&kernel, &target, &requested, &schedule);
            report.require_applied("split_product_protocol").unwrap();
            Compiler.code_generation_key(&target, &requested, &report).unwrap()
        };

        // SAFETY: The matrix and role orders above have just passed the dependency proof. Only their keys are compared.
        let checked = key(complete.clone());
        let unchecked = unsafe { complete.without_protocol_verification() }.unwrap();
        assert_ne!(checked, key(unchecked));

        // All actions are present. Delaying the first projection until the rows are ready lets the row warps
        // read its tensor columns before the matrix warp writes them.
        let stale = MatrixOrder::new(&step, |issuer| {
            issuer.product(&body.product(1)?, 0)?;
            issuer.wait(Completion::Ready)?;
            issuer.product(&body.product(0)?, 0)?;
            issuer.wait(Completion::Staged(0))?;
            issuer.product(&body.update(1)?.product(), 0)?;
            issuer.wait(Completion::Staged(1))?;
            issuer.product(&body.update(0)?.product(), 0)?;
            issuer.wait_previous(Completion::Released)?;
            issuer.product(&body.only_reduction()?.product()?, 0)?;
            issuer.commit(Completion::Reduced)
        })
        .unwrap();
        let plan = plan.with_matrix_order(stale).unwrap();
        let stale = options.clone().with_loop_schedule(plan.clone());
        let error = Compiler.admit(&kernel, &target, &stale, &schedule).unwrap_err();
        let KernelCompilationError::Compiler(Error::Instruction { location, source }) = error else { panic!() };
        assert_eq!(location.instruction(), step.instruction());
        let expected = "split-product loop reads `256..320` in `Rows(0)` before `Matrix` writes generation 0";
        assert!(matches!(*source, Error::Invalid { message } if message == expected));

        // SAFETY: This deliberately stale order is compiled only for inspection. Never launch it.
        let unchecked = unsafe { plan.without_protocol_verification() }.unwrap();
        let unchecked = options.with_loop_schedule(unchecked);
        let report = Compiler.report(&kernel, &target, &unchecked, &schedule);
        assert_eq!(report.settings()["split_product_protocol"], KernelSetting::Applied("unverified".into()));
        Compiler.compile(&kernel, &target, &unchecked, &schedule).unwrap();
        let error = Compiler.interpret(&kernel, &target, &unchecked, &schedule, vec![], 1).unwrap_err();
        let KernelCompilationError::Compiler(Error::Invalid { message }) = error else { panic!() };
        assert_eq!(message, "cannot interpret an unverified GPU schedule");
    }

    #[test]
    fn test_schedule_split_product_settings() {
        let (work, other) = (projection_work(), other_work());
        let step = work.entry().only_loop().unwrap();
        let foreign = other.entry().only_loop().unwrap();
        let schedule =
            Schedule::split_products(&step, RowPublication::Early, SplitProductPlacement::default()).unwrap();
        assert_eq!(schedule.split_product_settings(&step).unwrap().publication(), RowPublication::Early);
        for (schedule, step, expected) in [
            (&schedule, &foreign, "the split-product schedule belongs to a different loop"),
            (&Schedule::ordinary(&work), &step, "the library orders require a split-product schedule"),
        ] {
            let Err(Error::Instruction { location, source }) = schedule.split_product_settings(step) else { panic!() };
            assert_eq!(location.instruction(), step.instruction());
            assert!(matches!(*source, Error::Invalid { message } if message == expected));
        }
    }

    #[test]
    fn test_schedule_validate() {
        let definition = sum_definition(192);
        let kernel = definition.verify().unwrap();
        let work = LoopWork::new(&kernel).unwrap();
        let load = work.entry().only_loop().unwrap().body().load(0).unwrap();
        let schedule = Schedule::ordinary(&work);
        let copies = schedule.clone().with_copies(|copies| copies.stage(&load, 2, None)).unwrap();
        let rows = schedule.with_rows(64, |roles| roles.assign(0..1, &negation(&work))).unwrap();
        let target = Target::new(10, 0).unwrap();
        let block = Launch::new(32).unwrap();
        copies.validate(&kernel, &target, block.with_blocks_per_cluster(2).unwrap()).unwrap();
        assert!(matches!(
            rows.validate(&kernel, &target, block),
            Err(Error::Invalid { message }) if message == "the schedule requires one block of 64 threads",
        ));

        let other = copy_definition(ArrayType::scalar(DataType::F32));
        assert!(matches!(
            copies.validate(&other.verify().unwrap(), &target, block),
            Err(Error::Invalid { message })
                if message == "the loop schedule belongs to a different kernel or loop configuration",
        ));
    }

    #[test]
    fn test_schedule_validate_shared_region() {
        let definition = shared_product_loops();
        let kernel = definition.verify().unwrap();
        let work = LoopWork::new(&kernel).unwrap();
        let step = work.entry().loop_at(0).unwrap();
        let product = step.body().product(0).unwrap();
        let schedule = Schedule::ordinary(&work).with_groups(&step, |groups| groups.issue(&[&product])).unwrap();
        let target = Target::new(9, 0).unwrap();
        let Err(Error::Instruction { location, source }) =
            schedule.validate(&kernel, &target, Launch::new(32).unwrap())
        else {
            panic!("expected a located error");
        };
        assert_eq!(location.instruction(), step.instruction());
        assert!(matches!(
            *source,
            Error::Invalid { message } if message == "a scheduled product group requires a region with a unique use",
        ));
    }

    #[test]
    fn test_copies_stage() {
        let work = projection_work();
        let step = work.entry().only_loop().unwrap();
        let first = step.body().load(0).unwrap();
        let second = step.body().load(1).unwrap();
        let other = other_work();
        assert_invalid_at(
            Schedule::ordinary(&other).with_copies(|copies| copies.stage(&first, 2, None)),
            first.instruction(),
            "the instruction belongs to a different kernel",
        );

        // The loop runs at most three iterations. A required depth cannot be clipped to this limit.
        for (stages, expected) in [
            (1, "a copy ring requires between 2 and 8 stages, got 1"),
            (9, "a copy ring requires between 2 and 8 stages, got 9"),
            (4, "a ring of 4 stages exceeds the loop's bound of 3 iterations"),
        ] {
            assert_invalid_at(
                Schedule::ordinary(&work).with_copies(|copies| copies.stage(&first, stages, None)),
                step.instruction(),
                expected,
            );
        }

        assert_invalid_at(
            Schedule::ordinary(&work).with_copies(|copies| {
                copies.stage(&first, 2, None)?;
                copies.stage(&second, 3, None)
            }),
            step.instruction(),
            "the loop already has a ring of 2 stages, got 3",
        );
        assert_invalid_at(
            Schedule::ordinary(&work).with_copies(|copies| {
                copies.stage(&first, 2, None)?;
                copies.stage(&first, 2, None)
            }),
            first.instruction(),
            "a tile load can only be scheduled once",
        );
    }

    #[test]
    fn test_copies_stage_unknown_counter() {
        /// The index grows by a different amount in each iteration, so the compiler cannot compute the lookahead.
        #[kernel(crate = "ryft_kernels")]
        fn sum(
            #[input(data_type = F32, rank = 1)] input: &Array,
            #[input(data_type = U32, rank = 0)] limit: &Array,
            #[output(data_type = F32, shape = [4])] output: &mut Array,
        ) {
            let tiles = input.tiles([4]).pad(0.0);
            let end = limit.load();
            let mut total = zeros::<f32>([4]);
            let mut index = 0u32;
            #[bound(4)]
            while index < end {
                total += tiles.load([index]);
                index += index + 1u32;
            }
            output.store(total);
        }

        let definition =
            sum::definition(&ArrayType::new_static(DataType::F32, [16]), &ArrayType::scalar(DataType::U32)).unwrap();
        let work = LoopWork::new(&definition.verify().unwrap()).unwrap();
        let step = work.entry().only_loop().unwrap();
        let load = step.body().load(0).unwrap();
        assert_invalid_at(
            Schedule::ordinary(&work).with_copies(|copies| copies.stage(&load, 2, None)),
            step.instruction(),
            "a copy ring requires a counted loop with a bounded trip count",
        );
    }

    #[test]
    fn test_copies_stage_unknown_address() {
        /// A changing carry supplies the row. Only the counter has a known range during lookahead.
        #[kernel(crate = "ryft_kernels")]
        fn select(
            #[input(data_type = U8, rank = 1)] source: &Array,
            #[output(data_type = U8, shape = [4])] output: &mut Array,
        ) {
            let tiles = source.tiles([4]).pad(0);
            let mut tile = tiles.load([0u32]);
            let mut row = 0u32;
            let mut index = 0u32;
            #[bound(4)]
            while index < 4u32 {
                tile = tiles.load([row]);
                row += index;
                index += 1u32;
            }
            output.store(tile);
        }

        let definition = select::definition(&ArrayType::new_static(DataType::U8, [16])).unwrap();
        let kernel = definition.verify().unwrap();
        let work = LoopWork::new(&kernel).unwrap();
        let initial = work.entry().load(0).unwrap();
        assert_invalid_at(
            Schedule::ordinary(&work).with_copies(|copies| copies.stage(&initial, 2, None)),
            initial.instruction(),
            "only a loop body can stage a tile load",
        );

        let load = work.entry().only_loop().unwrap().body().load(0).unwrap();
        let copies = Schedule::ordinary(&work).with_copies(|copies| copies.stage(&load, 2, None)).unwrap();
        let target = Target::new(9, 0).unwrap();
        let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(2).unwrap());
        Compiler.admit(&kernel, &target, &Options::default(), &schedule).unwrap();

        // Automatic staging may decline this load. Explicit staging must point to the load that blocked it.
        let options = Options::default().with_loop_schedule(copies);
        let Err(KernelCompilationError::Unsupported { operation, requested, location: Some(location), .. }) =
            Compiler.admit(&kernel, &target, &options, &schedule)
        else {
            panic!("expected a rejected tile load");
        };
        assert_eq!(location.instruction(), load.instruction());
        assert_eq!(operation, TILE_LOAD_OPERATION_NAME);
        assert_eq!(requested, "tile coordinates cannot be bounded before the iteration");
    }

    #[test]
    fn test_warp_roles_assign() {
        let definition = sum_definition(192);
        let work = LoopWork::new(&definition.verify().unwrap()).unwrap();
        let row = negation(&work);
        let assign = |warps: Range<u32>| Schedule::ordinary(&work).with_rows(64, |roles| roles.assign(warps, &row));
        assign(1..2).unwrap();
        for warps in [1..1, 1..3] {
            let expected = format!("expected a non-empty range of warps in `0..2`, got `{warps:?}`");
            assert_invalid_at(assign(warps), row.instruction(), &expected);
        }

        let repeated = Schedule::ordinary(&work).with_rows(64, |roles| {
            roles.assign(0..1, &row)?;
            roles.assign(1..2, &row)
        });
        assert_invalid_at(repeated, row.instruction(), "a row can only be assigned once");

        let other = other_work();
        let foreign = Schedule::ordinary(&other).with_rows(64, |roles| roles.assign(0..1, &row));
        assert_invalid_at(foreign, row.instruction(), "the instruction belongs to a different kernel");
    }

    #[test]
    fn test_warp_roles_assign_strip() {
        // One warp evaluates four adjacent columns per thread. The square can stay in a register only when the
        // following multiplication consumes each element once.
        let cube = |reuse| {
            let input = Array::matrix(4, 128, vec![2.0f32; 512]).unwrap();
            let parameter =
                KernelParameter::whole_array(input.r#type().into_owned(), KernelParameterAccess::ReadWrite).unwrap();
            let call = KernelCallOperation::new(Grid::empty(), vec![parameter]).unwrap();
            KernelDefinition::<GpuOperation>::trace(call, |(references, _)| {
                let input = references[0].read()?;
                let square = input.mul(&input)?;
                let result = square.mul(if reuse { &square } else { &input })?;
                let zero = input.context().scalar::<i64>(0)?;
                input.context().tile_store(&references[0], [4, 128], &[zero.clone(), zero], &result)
            })
            .unwrap()
        };
        let target = Target::new(10, 0).unwrap();
        let schedule = KernelSchedule::new();
        for reuse in [false, true] {
            let definition = cube(reuse);
            let kernel = definition.verify().unwrap();
            let work = LoopWork::new(&kernel).unwrap();
            let entry = work.entry();
            let rows = entry.rows_feeding(entry.store(0).unwrap().input()).unwrap();
            let plan = Schedule::ordinary(&work).with_rows(64, |roles| roles.assign_strip(1..2, 4, &rows)).unwrap();
            let options = Options::default().with_loop_schedule(plan);
            if reuse {
                assert!(matches!(
                    Compiler.admit(&kernel, &target, &options, &schedule),
                    Err(KernelCompilationError::Unsupported { location: Some(location), requested, .. })
                        if location.instruction() == rows[0].instruction()
                            && requested == "a register result must feed only the next operation at the same shape",
                ));
                continue;
            }

            let report = Compiler.report(&kernel, &target, &options, &schedule);
            for (row, destination) in rows.iter().zip(["registers", "shared memory"]) {
                let id = row.instruction();
                let setting = format!("row_warps[{},{}]", id.region().index(), id.index());
                assert_eq!(
                    report.settings()[&setting],
                    KernelSetting::Applied(format!("1..2, strip width 4, {destination}")),
                );
            }
            let baseline = Options::default().with_launch(Launch::new(64).unwrap());
            let shared = Compiler.compile(&kernel, &target, &baseline, &schedule).unwrap();
            let fused = Compiler.compile(&kernel, &target, &options, &schedule).unwrap();
            assert_eq!(shared.shared_memory_bytes() - fused.shared_memory_bytes(), 512 * 4);
        }
    }

    #[test]
    fn test_warp_roles_assign_strip_loop() {
        // Each thread in warp zero updates four columns in place. Warp one then reduces the final rows.
        let matrix = ArrayType::new_static(DataType::F32, [32, 4]);
        let parameters = vec![
            KernelParameter::whole_array(matrix.clone(), KernelParameterAccess::ReadOnly).unwrap(),
            KernelParameter::whole_array(matrix, KernelParameterAccess::ReadOnly).unwrap(),
            KernelParameter::whole_array(ArrayType::new_static(DataType::F32, [32]), KernelParameterAccess::WriteOnly)
                .unwrap(),
        ];
        let call = KernelCallOperation::new(Grid::empty(), parameters).unwrap();
        let definition = KernelDefinition::<GpuOperation>::trace(call, |(references, _)| {
            let context = references[0].context();
            let outputs = context.while_loop(
                2,
                None,
                vec![references[0].read()?, references[1].read()?],
                |context, _| context.lift(ArrayIrValue::Array(Array::scalar(true)?)),
                |_, inputs| {
                    let square = inputs[1].mul(&inputs[1])?;
                    Ok(vec![inputs[0].add(&square)?, inputs[1].clone()])
                },
            )?;
            references[2].write(&outputs[0].sum(&[1])?)
        })
        .unwrap();

        let kernel = definition.verify().unwrap();
        let work = LoopWork::new(&kernel).unwrap();
        let entry = work.entry();
        let body = entry.only_loop().unwrap().body();
        let rows = body.rows_feeding(body.carry(0).unwrap().output()).unwrap();
        let reduction = entry.rows().next().unwrap();
        let plan = Schedule::ordinary(&work)
            .with_rows(64, |roles| {
                roles.assign_strip(0..1, 4, &rows)?;
                roles.assign(1..2, &reduction)
            })
            .unwrap();

        let target = Target::new(10, 0).unwrap();
        let options = Options::default().with_loop_schedule(plan);
        let schedule = KernelSchedule::new();
        let baseline = Options::default().with_launch(Launch::new(64).unwrap());
        let ordinary = Compiler.compile(&kernel, &target, &baseline, &schedule).unwrap();
        let explicit = Compiler.compile(&kernel, &target, &options, &schedule).unwrap();
        assert_eq!(ordinary.shared_memory_bytes() - explicit.shared_memory_bytes(), 32 * 4 * 4);
    }

    #[test]
    fn test_warp_roles_assign_strip_transpose() {
        // The shape and use count agree, but transposition changes which thread needs an intermediate element.
        let matrix = ArrayType::new_static(DataType::F32, [16, 16]);
        let parameter = KernelParameter::whole_array(matrix, KernelParameterAccess::ReadWrite).unwrap();
        let call = KernelCallOperation::new(Grid::empty(), vec![parameter]).unwrap();
        let definition = KernelDefinition::<GpuOperation>::trace(call, |(references, _)| {
            let input = references[0].read()?;
            references[0].write(&input.mul(&input)?.matrix_transpose()?)
        })
        .unwrap();
        let kernel = definition.verify().unwrap();
        let work = LoopWork::new(&kernel).unwrap();
        let rows = work.entry().rows().collect::<Vec<_>>();
        let plan = Schedule::ordinary(&work).with_rows(64, |roles| roles.assign_strip(0..1, 4, &rows)).unwrap();
        let target = Target::new(10, 0).unwrap();
        let options = Options::default().with_loop_schedule(plan);
        assert!(matches!(
            Compiler.admit(&kernel, &target, &options, &KernelSchedule::new()),
            Err(KernelCompilationError::Unsupported { location: Some(location), requested, .. })
                if location.instruction() == rows[0].instruction()
                    && requested == "a register strip requires consecutive pointwise operations",
        ));
    }

    #[test]
    fn test_warp_roles_assign_strip_invalid() {
        // Ten doublings form a chain that is longer than one strip.
        let array = ArrayType::new_static(DataType::F32, [64]);
        let parameter = KernelParameter::whole_array(array, KernelParameterAccess::ReadWrite).unwrap();
        let call = KernelCallOperation::new(Grid::empty(), vec![parameter]).unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
            let mut value = references[0].read()?;
            for _ in 0..10 {
                value = value.add(&value)?;
            }
            references[0].write(&value)
        })
        .unwrap();
        let work = LoopWork::new(&definition.verify().unwrap()).unwrap();
        let rows = work.entry().rows().collect::<Vec<_>>();
        let strip = |columns, rows: &[WorkRow<'_>]| {
            Schedule::ordinary(&work).with_rows(64, |roles| roles.assign_strip(0..1, columns, rows))
        };
        strip(8, &rows[..8]).unwrap();
        assert_invalid(strip(1, &[]), "a row strip requires at least one operation");
        assert_invalid_at(
            strip(3, &rows[..2]),
            rows[0].instruction(),
            "a row strip must span one, two, four or eight columns",
        );
        assert_invalid_at(strip(1, &rows), rows[8].instruction(), "a row strip has at most eight operations");
        assert_invalid_at(
            strip(1, &[rows[0].clone(), rows[2].clone()]),
            rows[2].instruction(),
            "a row strip requires consecutive operations in one region",
        );
    }
}
