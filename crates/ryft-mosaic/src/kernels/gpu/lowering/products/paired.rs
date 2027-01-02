//! Overlap row transformations with a separate owner of the running sums.
//!
//! Each projection completes the preceding update of its group. Only after this completion may row warps load the
//! projection or correction warps change the sum. Groups project once before the loop, then alternate an update of
//! visit i with a projection of visit i+1. The final updates commit directly to the epilogue. Each phase is consumed by
//! all its readers before the next generation can complete.
//!
//! The projection slots and the sums occupy distinct tensor columns. A row warp reads all projected elements before
//! reusing the second half of its slot for packed update inputs. The first publication joins the sum correction with
//! the prefix of those inputs. Only the tail publication allows the remaining native matrix instructions to issue.
//!
//! Row warps that evaluate no mask add their row sums behind both publications, where the sums no longer delay a
//! product. This covers rows without a mask and the path of a masked row whose warp has proven that no column is
//! masked. The other path and rows whose mask has no provable bounds add each fragment before its publication. Warps
//! with delayed sums first wait for their own tail publication. The wait orders no memory access and only ends once all
//! row warps of the group have arrived, but it keeps the assembler from moving the sums ahead of the stores. The next
//! generation cannot complete before the wait ends, because it needs an arrival from each waiting warp.
//!
//! With independent progress, rows acquire the preceding output before replacing their scalars. This also orders the
//! final sum read before the next initialization through the scale publication. Correction acquires the preceding store
//! before reusing an output panel. With separate releases each panel can be reused after its own shared read. The store
//! issuer then drains global writes at grid exit. Both acquisitions precede the next output even on empty visits,
//! preventing phase overrun.

use std::iter::repeat_n;
use std::ops::Range;

use ryft_core::{Array, ArrayIrValue, ArrayMemberType, AtomId, DataType, RegionRef, Typed, ValueId};
use ryft_kernels::{KernelExtension, KernelOperation, VerifiedKernel};
use ryft_mlir::dialects::arith::{FloatingPointComparisonPredicate, IntegerComparisonPredicate};
use ryft_mlir::dialects::builtin::VectorTypeDimension;
use ryft_mlir::dialects::nvvm::{Tcgen05FenceKind, Tcgen05LdStShape, Tcgen05WaitKind};
use ryft_mlir::dialects::vector::{BitCastArguments, ShuffleArguments};
use ryft_mlir::dialects::{arith, llvm, nvvm, scf, vector};
use ryft_mlir::{Block, DetachedBlock, Operation, Type, TypeRef, UnknownLocationRef, Value};

use super::{ProductLoop, ProductPipeline, ProductRun, SingleBlockOrder};
use crate::kernels::gpu::Error;
use crate::kernels::gpu::lowering::arrays::one_bits;
use crate::kernels::gpu::lowering::epilogue::{Epilogue, Normalization};
use crate::kernels::gpu::lowering::module::element_type;
use crate::kernels::gpu::lowering::paired_ring::{Invariant, PairedRing, PairedRingRun};
use crate::kernels::gpu::lowering::pipeline::{MATRIX_ALIGNMENT, MatrixCopy};
use crate::kernels::gpu::lowering::rows::{RowStep, SumSeed};
use crate::kernels::gpu::lowering::stores::PairedStore;
use crate::kernels::gpu::lowering::tiles::TileLayout;
use crate::kernels::gpu::lowering::tmem::{Accumulate, ProductInput};
use crate::kernels::gpu::lowering::{KernelValue, Lowered, Lowering, Participants, append};
use crate::kernels::gpu::scheduling::single_block::MATRIX_ROWS;
use crate::kernels::gpu::scheduling::{WarpLayout, WarpRole};

/// Transfer and row ownership established by a verified paired product loop.
pub(super) struct Paired {
    /// The copy warp owns this input when a packed transfer was requested.
    invariant: Option<MatrixCopy>,

    /// User-specified role placement, independent of the numerical program.
    layout: WarpLayout,

    /// Number of update input elements in the first publication.
    prefix: usize,

    /// The first prefix initializes the entire zero sum when the caller permits finite first scales.
    initialize_with_update: bool,

    /// Each row warp can hand off its factors to just the matching correction warp.
    pair_row_warps: bool,

    /// Release the shared source of each output group separately.
    release_panels: bool,

    /// An independent scalar added to the first pair of a fragmented row sum.
    seed: Option<SumSeed>,

    /// Number of native row groups sharing the same input slots.
    groups: usize,

    /// Absolute shared offsets of the invariant, output and handoffs if explicitly placed.
    pins: Option<[usize; 3]>,

    /// Bytes occupied by all independently released input slots.
    ring_bytes: usize,

    /// Physical arrivals for the independent input slots, followed by a slot per handoff and group.
    arrivals: Vec<usize>,

    /// Byte offset of the output panels relative to the input slots when placed together.
    output: usize,

    /// Offset of the first barrier relative to the handoffs or to the entire ring.
    barriers: usize,

    /// Entry output written by the store issuer.
    destination: AtomId,

    /// The divisor is shared with the correction warps in the epilogue.
    normalization: Normalization,

    /// Complete, disjoint, `BF16` output windows.
    store: PairedStore,
}

impl Paired {
    /// Recognizes one swizzled projection and one swizzled update. Row expressions can only read the completed
    /// projection, invariant scalars and the loop carries. Each matrix alone owns its input release, because no other
    /// operation reads a staged tile.
    pub(super) fn new<Extension: KernelExtension>(
        kernel: &VerifiedKernel<'_, Extension>,
        step: &ProductLoop,
        order: SingleBlockOrder,
        layout: &WarpLayout,
        epilogue: &Epilogue,
        invariant: Option<MatrixCopy>,
        seed: Option<SumSeed>,
    ) -> Option<Self> {
        let prefix = order.prefix()?;
        let pins = order.shared();
        let pair = step.pair;
        let placement = pair.layout();
        let [(projection, DataType::BF16), (update, DataType::BF16)] = step.native.as_slice() else { return None };
        let [first, second] = step.copies.loads() else { return None };
        let groups = placement.rows() / MATRIX_ROWS;
        let shape = |contiguous: bool, contraction, channels| {
            if contiguous { [contraction, channels] } else { [channels, contraction] }
        };
        if placement.slots() != groups
            || placement.invariant_columns() != 0
            || projection.layout().contraction() != placement.shared_suffix()
            || update.layout().contraction() != pair.width()
            || placement.groups() != 1
            || pair.double_buffers_rows()
            || !step.rows.rescales()
            || step.shared_update
            || step.scaled.is_some()
            || !step.row_inputs.is_empty()
            || first.matrix()?.data_type() != DataType::BF16
            || second.matrix()?.data_type() != DataType::BF16
            || first.matrix()?.shape()
                != shape(projection.layout().contiguous_columns(), placement.shared_suffix(), pair.width())
            || second.matrix()?.shape()
                != shape(update.layout().contiguous_columns(), pair.width(), placement.channels())
            || projection.layout().source() != first.output()
            || update.layout().source() != second.output()
            || !matches!(pair.width(), 64 | 128)
            || prefix == 0
            || prefix >= pair.width()
            || !prefix.is_multiple_of(32)
        {
            return None;
        }

        let (destination, normalization) = epilogue.normalized_output(step.carries.len())?;
        let reference = ValueId::new(kernel.definition().body().entry(), destination);
        let store = PairedStore::new(kernel, reference, placement.channels())?;
        if store.matrix().data_type() != DataType::BF16 || store.groups() != groups {
            return None;
        }

        if let Some(matrix) = invariant
            && matrix.packed_groups()? != groups
        {
            return None;
        }

        let ring = PairedRing::new(&step.copies, groups, invariant.is_some())?;
        let mut arrivals = ring.arrivals().collect::<Vec<_>>();
        let ring_bytes = ring.bytes();
        let output = ring_bytes.checked_next_multiple_of(MATRIX_ALIGNMENT)?;

        // The factor may still be in use when a row finishes its last update input. Keep a second, disjoint array of
        // final divisors so no late correction can observe a divisor.
        let scalars = if pins.is_some() { 0 } else { output.checked_add(store.bytes())? };
        let barriers = scalars.checked_add(2 * placement.rows() * 4)?;
        let rows = layout.warps(WarpRole::Rows).map_or(0, |range| range.len()) / groups;
        let correction = layout.warps(WarpRole::Correction).map_or(0, |range| range.len());
        arrivals.extend(
            Signal::shared(order.pair_row_warps())
                .flat_map(|signal| repeat_n(signal.arrivals(rows, correction), groups)),
        );

        Some(Self {
            invariant,
            initialize_with_update: order.initialize_with_update(),
            pair_row_warps: order.pair_row_warps(),
            release_panels: order.output_panel_releases(),
            seed,
            layout: layout.clone(),
            groups,
            pins,
            ring_bytes,
            prefix,
            arrivals,
            output,
            barriers,
            destination,
            normalization,
            store,
        })
    }

    /// Whether the copy warp stages an invariant input for both row groups.
    pub(super) fn stages_invariant(&self) -> bool {
        self.invariant.is_some()
    }

    /// Returns the requested byte offsets for the invariant inputs, outputs and handoffs.
    pub(super) fn pins(&self) -> Option<[usize; 3]> {
        self.pins
    }

    /// Returns the total shared memory occupied by the input slots, in bytes.
    pub(super) fn ring_bytes(&self) -> usize {
        self.ring_bytes
    }

    /// Size of all groups staged by the correction warps.
    pub(super) fn output_bytes(&self) -> usize {
        self.store.bytes()
    }

    /// Every physical tensor row needs one owner. The correction warps visit groups in sequence.
    pub(super) fn validate(&self) -> Result<(), Error> {
        let warps = MATRIX_ROWS / 32;
        let mut roles = vec![
            (WarpRole::Rows, self.groups * warps),
            (WarpRole::Correction, warps),
            (WarpRole::Matrix, 1),
            (WarpRole::Store, 1),
            (WarpRole::Copy, 1),
        ];

        if let Some(reserve) = self.layout.warps(WarpRole::Reserve) {
            roles.push((WarpRole::Reserve, reserve.len()));
        }

        self.layout.validate_roles(&roles)?;

        if self.pair_row_warps {
            Self::scale_barriers(
                self.groups,
                self.layout.warps(WarpRole::Rows).unwrap().len(),
                self.layout.warps(WarpRole::Correction).unwrap().len(),
            )?;
        }

        for role in [WarpRole::Rows, WarpRole::Correction] {
            if !self.layout.warps(role).unwrap().start.is_multiple_of(warps) {
                return Err(Error::Invalid {
                    message: format!("{role:?} must start at a tensor memory warpgroup boundary"),
                });
            }
        }

        Ok(())
    }

    /// Returns the layout that determines the physical block.
    pub(super) fn layout(&self) -> &WarpLayout {
        &self.layout
    }

    /// Returns the descriptor that stages the output.
    pub(super) fn matrix(&self) -> MatrixCopy {
        self.store.matrix()
    }

    /// Returns the expected counts of all hardware barriers in address order.
    pub(super) fn arrivals(&self) -> Vec<usize> {
        self.arrivals.clone()
    }

    /// Returns the storage occupied by all barriers relative to the handoffs or the ring.
    pub(super) fn barriers(&self) -> Range<usize> {
        self.barriers..self.barriers + 8 * self.arrivals.len()
    }

    /// Describes the selected matrix issue order for the launch report.
    pub(super) fn description(&self) -> String {
        let copy = if self.invariant.is_some() { ", staged invariant input" } else { "" };
        let seed = if self.seed.is_some() { ", seeded row sum" } else { "" };
        let scales = if self.pair_row_warps { ", warp-paired factors" } else { "" };
        let initial = if self.initialize_with_update { ", first prefix initializes the sum" } else { "" };
        format!(
            "paired updates before projections, prefix {} elements, separate correction and output \
             transfer{copy}{initial}{seed}{scales}",
            self.prefix
        )
    }

    /// One shared release barrier per group when the store issuer releases panels separately.
    pub(super) fn output_panel_releases(&self) -> Option<usize> {
        self.release_panels.then_some(self.groups)
    }

    /// Reports the actual owners of each handoff.
    pub(super) fn participants(&self) -> String {
        let assignments = self.layout.assignments().collect::<Vec<_>>();
        let mut text = format!("warps {:?}, input and row barrier arrivals {:?}", assignments, self.arrivals);
        if self.pair_row_warps {
            let ids = Self::FIRST_PAIR..Self::FIRST_PAIR + self.groups * (MATRIX_ROWS / 32);
            text.push_str(&format!(", factor barriers {ids:?} with 64 threads each"));
        }
        text
    }

    // IDs 0..3 are reserved for block synchronization and cooperating subgroups. The roles use relative warp numbers,
    // independent of their physical placement.
    const FIRST_PAIR: usize = 3;

    /// Reserves named barriers for the row and correction warps of each group.
    fn scale_barriers(groups: usize, rows: usize, correction: usize) -> Result<Range<usize>, Error> {
        if correction == 0
            || correction != MATRIX_ROWS / 32
            || correction.checked_mul(groups) != Some(rows)
            || rows == 0
        {
            return Err(Error::Invalid {
                message: "pairing requires one correction warp for each row warp of every group".into(),
            });
        }

        if rows > 16 - Self::FIRST_PAIR {
            return Err(Error::Invalid {
                message: format!("pairing {rows} row warps exceeds the available CTA barrier identifiers"),
            });
        }

        Ok(Self::FIRST_PAIR..Self::FIRST_PAIR + rows)
    }
}

/// Each signal has one generation counter per group. The first four repeat on every iteration. Complete counts
/// non-empty programs, Divisor and Output count all programs. Without independent progress these last three signals
/// start at zero on every program. Ready has two producers.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum Signal {
    /// The matrix warp has completed the projection.
    Projected,

    /// The row warps have published the rescaling factors.
    Scale,

    /// Both the first packed columns and the corrected accumulator are available.
    Ready,

    /// The last packed columns are ready.
    Tail,

    /// The matrix warp has committed the final update.
    Complete,

    /// The row warps have published the normalization divisor.
    Divisor,

    /// The correction warps have staged the output panel.
    Output,
}

impl Signal {
    const ALL: [Self; 7] =
        [Self::Projected, Self::Scale, Self::Ready, Self::Tail, Self::Complete, Self::Divisor, Self::Output];

    /// Only the scale handoff can be replaced by a named barrier. Keep the other slots dense and use this same iterator
    /// for initialization and address calculation.
    fn shared(paired: bool) -> impl Iterator<Item = Self> {
        Self::ALL.into_iter().filter(move |signal| !paired || *signal != Self::Scale)
    }

    /// A matrix commit contributes one arrival. Row owners contribute one per warp.
    fn arrivals(self, rows: usize, correction: usize) -> usize {
        match self {
            Self::Projected | Self::Complete => 1,
            Self::Scale | Self::Tail | Self::Divisor => rows,
            Self::Output => correction,
            Self::Ready => rows + correction,
        }
    }
}

/// Static sites in program order for each independent thread role. Group numbers on the issuer and correction sides
/// refer to separate physical slots. The rows use their local group index.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum Site {
    /// Commit a matrix completion for the given group.
    Commit(Signal, usize),

    /// Acquire a handoff for the given group.
    Wait(Signal, usize),

    /// Signal a handoff for the given group.
    Publish(Signal, usize),

    /// Wait for the previous output before reusing its storage.
    PreviousOutput,

    /// Wait for the previous store of the selected panel.
    PreviousStore(usize),

    /// Wait for outstanding reads to reach the given depth.
    ReadWait(usize),

    /// Release a panel after its transfer has read the shared source.
    Stored(usize),

    /// Load the projection into row registers.
    LoadProjection,

    /// Initialize the selected accumulator explicitly.
    Initialize(usize),

    /// Initialize the selected accumulator with the first product prefix.
    FirstPrefix(usize),

    /// Rescale the selected accumulator.
    Rescale(usize),

    /// Write the indicated range of packed columns.
    Write(RangeKey),

    /// Issue the product for the selected group and column range.
    Multiply(usize, RangeKey),

    /// Start a global transfer of the selected panel.
    Transfer(usize),

    /// Wait for all outstanding writes.
    Drain,
}

/// Half-open contraction range, measured in source elements on both sides of a publication.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct RangeKey(
    /// First source element in the range.
    usize,
    /// First source element after the range.
    usize,
);

/// Sites collected during emission. The input-ring verifier separately checks matrix and copy ownership. The row trace
/// proves the completion that precedes each correction and slot reuse.
#[derive(Default, PartialEq, Eq)]
struct Trace {
    /// Product issues and completion signals from the matrix warp.
    matrix: Vec<Site>,

    /// Projection reads and publication of the packed update inputs.
    rows: Vec<Site>,

    /// Rescaling and normalization of accumulated rows.
    correction: Vec<Site>,

    /// Output transfers and releases of their shared panels.
    store: Vec<Site>,
}

impl Trace {
    /// The projection between two updates retires all reads of the packed input and all writes to the sum. A row waits
    /// for this completion before replacing the scale or any packed word. The first update has no predecessor. For the
    /// last one another commit replaces the following projection. The final statistics and staged outputs each have a
    /// single use. If `delayed` is true, the rows wait for their own tail before they add the delayed sums.
    fn expected(
        prefix: usize,
        width: usize,
        groups: usize,
        progress: bool,
        initialize: bool,
        release_panels: bool,
        delayed: bool,
    ) -> Self {
        let first = RangeKey(0, prefix);
        let last = RangeKey(prefix, width);
        let mut matrix = (0..groups).map(|group| Site::Commit(Signal::Projected, group)).collect::<Vec<_>>();
        let mut correction = Vec::new();
        let mut store = Vec::new();
        for group in 0..groups {
            matrix.push(Site::Wait(Signal::Ready, group));
            if initialize {
                matrix.push(Site::FirstPrefix(group));
            }

            matrix.extend([
                Site::Multiply(group, first),
                Site::Wait(Signal::Tail, group),
                Site::Multiply(group, last),
                Site::Commit(Signal::Complete, group),
                Site::Commit(Signal::Projected, group),
            ]);

            correction.push(Site::Wait(Signal::Scale, group));

            if !initialize {
                correction.push(Site::Initialize(group));
            }

            correction.extend([Site::Rescale(group), Site::Publish(Signal::Ready, group)]);
        }

        if progress && !release_panels {
            correction.push(Site::PreviousStore(0));
        }

        for group in 0..groups {
            correction.push(Site::Wait(Signal::Divisor, group));

            if release_panels {
                correction.push(Site::PreviousStore(group));
            }

            correction.extend([Site::Wait(Signal::Complete, group), Site::Publish(Signal::Output, group)]);
            store.extend([Site::Wait(Signal::Output, group), Site::Transfer(group)]);
        }

        if release_panels {
            for group in 0..groups {
                store.extend([Site::ReadWait(groups - group - 1), Site::Stored(group)]);
            }
        } else {
            store.push(Site::Drain);
            if progress {
                store.push(Site::Stored(0));
            }
        }

        let mut rows = Vec::new();

        if progress {
            rows.push(Site::PreviousOutput);
        }

        rows.extend([
            Site::Wait(Signal::Projected, 0),
            Site::LoadProjection,
            Site::Publish(Signal::Scale, 0),
            Site::Write(first),
            Site::Publish(Signal::Ready, 0),
            Site::Write(last),
            Site::Publish(Signal::Tail, 0),
        ]);

        if delayed {
            rows.push(Site::Wait(Signal::Tail, 0));
        }

        rows.push(Site::Publish(Signal::Divisor, 0));

        Self { matrix, rows, correction, store }
    }

    /// Checks each emitted role against the required order of publications and waits. The wait for the tail in the rows
    /// is optional, but it must directly follow the publication of the tail.
    fn verify(
        &self,
        prefix: usize,
        width: usize,
        groups: usize,
        progress: bool,
        initialize: bool,
        release_panels: bool,
    ) -> Result<(), Error> {
        let delayed = self.rows.contains(&Site::Wait(Signal::Tail, 0));
        if release_panels && !progress
            || *self != Self::expected(prefix, width, groups, progress, initialize, release_panels, delayed)
        {
            return Err(Error::Invalid {
                message: "paired projections, correction, fragment publications or output ownership do not match"
                    .into(),
            });
        }
        Ok(())
    }
}

/// Addresses and completion sites of a single role. A row warp receives its group's address directly. The other roles
/// choose the group explicitly.
struct Handoffs<'a, 'c, 't> {
    /// Verified participants and barrier layout.
    plan: &'a Paired,

    /// Shared barrier address for the role or its assigned row group.
    base: KernelValue<'c, 't>,

    /// Current loop visit, absent for actions outside the loop.
    visit: Option<KernelValue<'c, 't>>,

    /// Events emitted by this role in program order.
    sites: &'a mut Vec<Site>,
}

impl<'c, 't> Lowering<'c, 't> {
    /// Runs one verified paired loop. With independent progress the surrounding block barriers publish the input
    /// descriptor and drain all roles only once for the whole grid.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn paired_products<Extension: KernelExtension>(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        plan: &Paired,
        run: &ProductRun<'_, 'c, 't>,
        pipeline: &ProductPipeline,
        body: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
        values: &[Option<Lowered<'c, 't>>],
        upper: KernelValue<'c, 't>,
    ) -> Result<(), Error> {
        let ring = PairedRing::new(&run.step.copies, plan.groups, plan.invariant.is_some()).unwrap();
        let invariant = if let Some(matrix) = plan.invariant {
            let window = values[matrix.input().atom().index()].as_ref().unwrap().reference();
            let address = self.pinned_product_address(block, 2)?;
            Some(Invariant::new(matrix, window, address, run.step.pair.layout().shared_suffix()))
        } else {
            None
        };

        let mut inputs =
            PairedRingRun::new(run.step.id, &ring, &run.captures, run.start, run.count, run.shared, run.barriers);
        let base = self.add_offset(block, run.barriers, 8 * ring.arrivals().count())?;
        let (output, factors) = if plan.pins.is_some() {
            (self.pinned_product_address(block, 3)?, self.pinned_product_address(block, 4)?)
        } else {
            let output = self.add_offset(block, run.shared, plan.output)?;
            (output, self.add_offset(block, output, plan.store.bytes())?)
        };

        let mut trace = Trace::default();

        self.with_input_issuer(block, |this, block| this.copy_paired_inputs(block, &mut inputs, invariant))?;
        self.with_participants(block, Participants::Role(WarpRole::Matrix), |this, block| {
            let mut events = Handoffs { plan, base, visit: None, sites: &mut trace.matrix };
            this.elected(block, |this, block| this.issue_paired(block, plan, run, &mut inputs, &mut events))
        })?;

        self.with_participants(block, Participants::Role(WarpRole::Rows), |this, block| {
            let physical = this.thread;
            this.thread = this.role_thread(block, WarpRole::Rows)?;
            let mut events = Handoffs { plan, base, visit: None, sites: &mut trace.rows };
            this.paired_rows(block, plan, run, pipeline, body, values, upper, factors, &mut events)?;
            this.thread = physical;
            Ok(())
        })?;

        self.with_participants(block, Participants::Role(WarpRole::Correction), |this, block| {
            let physical = this.thread;
            this.thread = this.role_thread(block, WarpRole::Correction)?;
            let mut events = Handoffs { plan, base, visit: None, sites: &mut trace.correction };
            this.correct_paired(block, plan, run, factors, output, &mut events)?;
            this.thread = physical;
            Ok(())
        })?;

        self.with_participants(block, Participants::Issuer(WarpRole::Store), |this, block| {
            let mut events = Handoffs { plan, base, visit: None, sites: &mut trace.store };
            let window = values[plan.destination.index()].as_ref().unwrap().reference();
            for group in 0..plan.groups {
                this.wait_paired(block, &mut events, Signal::Output, group)?;
                this.transfer_output(block, plan.store, output, window, group)?;
                events.sites.push(Site::Transfer(group));
            }

            if let Some(progress) = this.progress
                && plan.release_panels
            {
                // Each commit covers exactly one row group. Only newer groups may still read shared storage when the
                // issuer releases this panel.
                for (group, &release) in progress.stored()[..plan.groups].iter().enumerate() {
                    let remaining = plan.groups - group - 1;
                    this.wait_stores(block, remaining, true)?;
                    events.sites.push(Site::ReadWait(remaining));
                    this.fence_async_shared(block)?;
                    this.integer_intrinsic(block, "llvm.nvvm.mbarrier.arrive.shared", &[release], 64)?;
                    events.sites.push(Site::Stored(group));
                }
            } else {
                this.finish_outputs(block)?;
                events.sites.push(Site::Drain);
                if let Some(progress) = this.progress {
                    this.fence_async_shared(block)?;
                    this.integer_intrinsic(block, "llvm.nvvm.mbarrier.arrive.shared", &[progress.stored()[0]], 64)?;
                    events.sites.push(Site::Stored(0));
                }
            }
            Ok(())
        })?;

        inputs.verify()?;
        trace.verify(
            plan.prefix,
            run.step.pair.width(),
            plan.groups,
            self.progress.is_some(),
            plan.initialize_with_update,
            plan.release_panels,
        )
    }

    /// Returns a pointer to one physical barrier of the group relative to the role's base.
    fn paired_signal(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        events: &mut Handoffs<'_, 'c, 't>,
        site: Site,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let (signal, group) = match site {
            Site::Commit(signal, group) | Site::Wait(signal, group) | Site::Publish(signal, group) => (signal, group),
            Site::PreviousOutput => (Signal::Output, 0),
            _ => unreachable!(),
        };
        events.sites.push(site);
        let slot = Signal::shared(events.plan.pair_row_warps)
            .position(|candidate| candidate == signal)
            .ok_or_else(|| Error::Invalid { message: "a warp-paired factor cannot use a shared barrier".into() })?;
        let address = self.add_offset(block, events.base, 8 * (events.plan.groups * slot + group))?;
        self.shared_pointer_at(block, address)
    }

    /// A row's local warp index spans all groups. The consumer visits one group at a time, so it adds that group's
    /// stride to its local index. Both sides skip empty visits. A new arrival cannot lap its consumer since the next
    /// projection follows every Ready publication.
    fn paired_scale(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        events: &mut Handoffs<'_, 'c, 't>,
        site: Site,
    ) -> Result<(), Error> {
        let (name, group) = match site {
            Site::Publish(Signal::Scale, 0) => ("llvm.nvvm.barrier.cta.arrive.count", 0),
            Site::Wait(Signal::Scale, group) if group < events.plan.groups => {
                ("llvm.nvvm.barrier.cta.sync.count", group)
            }
            _ => return Err(Error::Invalid { message: "invalid warp pair for factor publication".into() }),
        };
        let lanes = self.index(block, 32)?;
        let warp = append(block, arith::divui(self.thread, lanes, self.location)?)?;
        let base = self.index(block, Paired::FIRST_PAIR + group * (MATRIX_ROWS / 32))?;
        let id = append(block, arith::addi(warp, base, self.location)?)?;
        let word = self.mlir_context.signless_integer_type(32);
        let id = append(block, arith::index_castui(id, word, self.location)?)?;
        let count = self.integer(block, 32, 64)?;
        self.void_intrinsic(block, name, &[id, count])?;
        events.sites.push(site);
        Ok(())
    }

    /// Waits for the current generation. A signal cannot complete twice before this wait because the subsequent
    /// projection depends on every reader via Ready and Tail.
    fn wait_paired(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        events: &mut Handoffs<'_, 'c, 't>,
        signal: Signal,
        group: usize,
    ) -> Result<(), Error> {
        let barrier = self.paired_signal(block, events, Site::Wait(signal, group))?;
        let phase = match (signal, events.visit) {
            (Signal::Projected | Signal::Scale | Signal::Ready | Signal::Tail, Some(visit)) => {
                let visit = match self.progress {
                    Some(progress) => append(block, arith::addi(progress.visits(), visit, self.location)?)?,
                    None => visit,
                };
                self.product_phase(block, visit, 1)?
            }
            (Signal::Complete | Signal::Divisor | Signal::Output, None) => match self.progress {
                Some(progress) if signal == Signal::Complete => progress.active(),
                Some(progress) => progress.phase(),
                None => self.integer(block, 32, 0)?,
            },
            _ => return Err(Error::Invalid { message: format!("paired {signal:?} wait is outside its generation") }),
        };
        self.await_transfer(block, barrier, phase)
    }

    /// Both releases count every program. The first program starts with exclusive ownership. Rows address their own
    /// group, whereas all correction warps wait for the same store issuer.
    fn wait_previous_paired(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        events: &mut Handoffs<'_, 'c, 't>,
        site: Site,
    ) -> Result<(), Error> {
        let Some(progress) = self.progress else { return Ok(()) };
        let first = self.integer(block, 1, 1)?;
        let previous = append(block, arith::xori(progress.first(), first, self.location)?)?;
        self.when(block, previous, |body| {
            let barrier = match site {
                Site::PreviousOutput => self.paired_signal(body, events, site)?,
                Site::PreviousStore(group) => {
                    events.sites.push(site);
                    progress.stored()[group]
                }
                _ => unreachable!(),
            };
            let one = self.integer(body, 32, 1)?;
            let phase = append(body, arith::xori(progress.phase(), one, self.location)?)?;
            self.await_transfer(body, barrier, phase)
        })
    }

    /// Publishes the preceding writes of all lanes with one arrival per warp. Tensor writes must first be completed by
    /// their issuing lanes. A staged output also crosses the async proxy.
    fn publish_paired(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        events: &mut Handoffs<'_, 'c, 't>,
        signal: Signal,
        group: usize,
    ) -> Result<(), Error> {
        let barrier = self.paired_signal(block, events, Site::Publish(signal, group))?;
        if matches!(signal, Signal::Ready | Signal::Tail) {
            self.tmem_complete(block, Tcgen05WaitKind::Store)?;
            self.tmem_fence(block, Tcgen05FenceKind::Before)?;
        }

        if signal == Signal::Output {
            if self.progress.is_some() {
                // The next program can initialize the same sum after this release and its own Scale.
                self.tmem_fence(block, Tcgen05FenceKind::Before)?;
            }
            self.fence_async_shared(block)?;
        }

        let lanes = self.integer(block, 32, u64::from(u32::MAX))?;
        block.append_operation(nvvm::bar_warp_sync(&[lanes], &[], &[], false, self.location)?)?;
        let warp = self.index(block, 32)?;
        let lane = append(block, arith::remui(self.thread, warp, self.location)?)?;
        let zero = self.index(block, 0)?;
        let leader = append(block, arith::cmpi(lane, zero, IntegerComparisonPredicate::Equal, self.location)?)?;
        self.when(block, leader, |body| {
            self.integer_intrinsic(body, "llvm.nvvm.mbarrier.arrive.shared", &[barrier], 64)?;
            Ok(())
        })
    }

    /// Issues the projection of one group from a resident invariant tile. A commit grants the row warps both the new
    /// projection and completion of the previous update of this group.
    fn project_paired(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        run: &ProductRun<'_, 'c, 't>,
        events: &mut Handoffs<'_, 'c, 't>,
        group: usize,
        right: KernelValue<'c, 't>,
    ) -> Result<(), Error> {
        let pair = run.step.pair;
        let layout = pair.layout();
        let offset = group * MATRIX_ROWS * layout.shared_suffix() * 2;
        let input = if let Some(matrix) = run.step.paired.as_ref().unwrap().invariant {
            let address = self.pinned_product_address(block, 2)?;
            let address = self.add_offset(block, address, offset)?;
            let tile =
                TileLayout::swizzled_matrix(matrix.input(), MATRIX_ROWS, layout.shared_suffix(), false, DataType::BF16);
            self.tmem_swizzled_input(block, address, tile)?
        } else {
            let stride = self.integer(block, 64, (offset / 16) as u64)?;
            let descriptor = append(block, arith::addi(run.suffix.unwrap(), stride, self.location)?)?;
            ProductInput::Shared { descriptor, rows: MATRIX_ROWS }
        };

        let output = self.add_offset(block, run.tensor, layout.intermediate(group))?;

        self.tmem_fence(block, Tcgen05FenceKind::After)?;
        self.tmem_product(
            block,
            input,
            right,
            output,
            run.step.native[0].0.layout(),
            pair.width(),
            [DataType::BF16; 2],
            false,
        )?;

        let slot = self.paired_signal(block, events, Site::Commit(Signal::Projected, group))?;
        self.commit_product(block, slot)
    }

    /// Each update waits for the prefix and corrected sum together, then waits separately for the final fragment. A
    /// single elected thread issues all parts of both products in order.
    fn issue_paired(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        plan: &Paired,
        run: &ProductRun<'_, 'c, 't>,
        inputs: &mut PairedRingRun<'_, 'c, 't>,
        events: &mut Handoffs<'_, 'c, 't>,
    ) -> Result<(), Error> {
        let zero = self.integer(block, 32, 0)?;
        let active = append(block, arith::cmpi(run.count, zero, IntegerComparisonPredicate::NotEqual, self.location)?)?;

        self.when(block, active, |body| {
            let right = self.paired_input(body, inputs, zero, false)?;
            for group in 0..plan.groups {
                if plan.invariant.is_some() {
                    self.acquire_invariant(body, inputs, group, zero)?;
                }
                self.project_paired(body, run, events, group, right)?;
                inputs.used(zero, false, group)?;
            }
            self.release_paired_input(body, inputs, zero, false)
        })?;

        let pair = run.step.pair;
        let layout = pair.layout();
        let tile = run.step.native[1].0.layout();
        self.product_iterations(block, run.count, &[], |this, body, iteration, _| {
            let next = this.add_offset(body, iteration, 1)?;
            inputs.visits(zero, iteration, next)?;
            events.visit = Some(iteration);
            let compare = |kind| arith::cmpi(next, run.count, kind, this.location);
            let more = append(body, compare(IntegerComparisonPredicate::UnsignedLessThan)?)?;
            let last = append(body, compare(IntegerComparisonPredicate::Equal)?)?;
            let right = this.paired_input(body, inputs, iteration, true)?;
            let right = this.tmem_descriptor_at(body, right, tile.descriptor())?;
            for group in 0..plan.groups {
                let output = this.tmem_address(body, run.tensor, layout.sum_start() + group * layout.channels())?;
                let offset = layout.intermediate(group) + pair.width() / 2;
                let left = ProductInput::Tensor(this.tmem_address(body, run.tensor, offset)?);
                for (signal, start, end) in [(Signal::Ready, 0, plan.prefix), (Signal::Tail, plan.prefix, pair.width())]
                {
                    this.wait_paired(body, events, signal, group)?;
                    this.tmem_fence(body, Tcgen05FenceKind::After)?;

                    // Only slice zero of the first prefix overwrites the accumulator. Every later K slice, including
                    // the separately published tail, adds to that sum.
                    let accumulate = if plan.initialize_with_update && start == 0 {
                        let later = arith::cmpi(iteration, zero, IntegerComparisonPredicate::NotEqual, this.location)?;
                        events.sites.push(Site::FirstPrefix(group));
                        Accumulate::Runtime(append(body, later)?)
                    } else {
                        Accumulate::Constant(true)
                    };

                    this.tmem_issue_range(
                        body,
                        left,
                        right,
                        output,
                        Some(tile),
                        [DataType::BF16; 2],
                        DataType::F32,
                        tile.contraction(),
                        layout.channels(),
                        accumulate,
                        None,
                        Some(start / 16..end / 16),
                    )?;

                    events.sites.push(Site::Multiply(group, RangeKey(start, end)));
                }

                inputs.used(iteration, true, group)?;
                this.when(body, last, |body| {
                    let barrier = this.paired_signal(body, events, Site::Commit(Signal::Complete, group))?;
                    this.commit_product(body, barrier)
                })?;

                if group + 1 == plan.groups {
                    this.release_paired_input(body, inputs, iteration, true)?;
                }

                this.when(body, more, |body| {
                    let right = if group == 0 {
                        this.paired_input(body, inputs, next, false)?
                    } else {
                        this.paired_address(body, inputs, next, false)?
                    };

                    this.project_paired(body, run, events, group, right)?;
                    inputs.used(next, false, group)?;

                    if group + 1 == plan.groups {
                        this.release_paired_input(body, inputs, next, false)?;
                    }

                    Ok(())
                })?;
            }

            Ok(Vec::new())
        })?;

        Ok(())
    }

    /// One scalar per logical row at four-byte alignment. Only the generating row and corresponding correction lane
    /// ever access an element.
    fn paired_scalar(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        base: KernelValue<'c, 't>,
        row: KernelValue<'c, 't>,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let row = append(block, arith::index_castui(row, base.r#type()?, self.location)?)?;
        let width = self.integer(block, 32, 4)?;
        let offset = append(block, arith::muli(row, width, self.location)?)?;
        let address = append(block, arith::addi(base, offset, self.location)?)?;
        self.shared_pointer_at(block, address)
    }

    /// Issue one load for each 32-column fragment, then complete the row before consuming any fragment. A single
    /// 128-word instruction can exceed the initial register budget even when these warps request more registers at
    /// entry. Joining the fragments in column order preserves the reduction.
    fn load_projection(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        tile: KernelValue<'c, 't>,
        columns: usize,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let mut fragments = (0..columns)
            .step_by(32)
            .map(|start| self.tmem_issue_load(block, tile, start, 32, Tcgen05LdStShape::Shape32x32b))
            .collect::<Result<Vec<_>, _>>()?;
        self.tmem_complete(block, Tcgen05WaitKind::Load)?;
        let mut width = 32;
        while fragments.len() > 1 {
            width *= 2;
            let indices = (0..width as i64).collect::<Vec<_>>();
            let mask = self.mlir_context.dense_i64_array_attribute(&indices)?;
            let result_type = self.tmem_words(width)?;
            for i in 0..fragments.len() / 2 {
                let arguments =
                    ShuffleArguments { first: fragments[i * 2], second: fragments[i * 2 + 1], result_type, mask };
                fragments[i] = append(block, vector::shuffle(arguments, self.location)?)?;
            }
            fragments.truncate(fragments.len() / 2);
        }
        let dimensions = [VectorTypeDimension::Fixed(columns)];
        let vector = self.mlir_context.vector_type(self.mlir_context.float32_type(), &dimensions, self.location)?;
        append(block, arith::bitcast(fragments[0], vector, self.location)?)
    }

    /// Each row has one owner throughout the loop, including its statistics stores. The epilogue denominator goes to
    /// another array so a row never overwrites a scale still being consumed.
    #[allow(clippy::too_many_arguments)]
    fn paired_rows<Extension: KernelExtension>(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        plan: &Paired,
        run: &ProductRun<'_, 'c, 't>,
        pipeline: &ProductPipeline,
        body: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
        values: &[Option<Lowered<'c, 't>>],
        upper: KernelValue<'c, 't>,
        factors: KernelValue<'c, 't>,
        events: &mut Handoffs<'_, 'c, 't>,
    ) -> Result<(), Error> {
        let step = run.step;
        let pair = step.pair;
        let layout = pair.layout();
        let rows = self.index(block, MATRIX_ROWS)?;
        let group = append(block, arith::divui(self.thread, rows, self.location)?)?;
        let group = append(block, arith::index_castui(group, run.count.r#type()?, self.location)?)?;
        events.base = self.product_slot(block, events.base, group, plan.groups, 8)?;
        let lane = self.tmem_lane(block, run.tensor)?;
        let base = self.add_offset(block, lane, layout.intermediate(0))?;
        let tile = self.product_slot(block, base, group, plan.groups, layout.stride())?;
        let factor = self.paired_scalar(block, factors, self.thread)?;
        let divisors = self.add_offset(block, factors, 4 * layout.rows())?;
        let divisor = self.paired_scalar(block, divisors, self.thread)?;

        let mut initial = Vec::new();
        for row in &pipeline.initial {
            initial.push(self.initialize_row(block, row, values)?);
        }

        let counter = body.input_ids()[step.copies.counter()];
        let counter_type = body.atoms()[counter.index()].r#type().as_array_type()?.data_type();
        let counter_type = element_type(self.mlir_context, counter_type)?;

        // The empty path writes a divisor without publishing Scale or waiting for a projection.
        self.wait_previous_paired(block, events, Site::PreviousOutput)?;
        let mut state = self.product_iterations(block, run.count, &initial, |this, block, iteration, state| {
            events.visit = Some(iteration);
            this.wait_paired(block, events, Signal::Projected, 0)?;
            this.tmem_fence(block, Tcgen05FenceKind::After)?;

            let projection = this.load_projection(block, tile, pair.width())?;
            events.sites.push(Site::LoadProjection);
            let projected = body.instructions()[pair.first().unwrap().index()].outputs()[0];
            let index = this.product_index(block, run.start, iteration)?;
            let index = append(block, arith::index_castui(index, counter_type, this.location)?)?;
            let mut inputs = vec![(projected, projection), (counter, index)];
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

            let emit = |block: &mut DetachedBlock<'c, 't>, events: &mut Handoffs<'_, 'c, 't>, proven: bool| {
                this.fragment_rows(block, body, &step.rows, &inputs, plan.prefix, plan.seed, proven, |block, event| {
                    match event {
                        RowStep::Factor(scale) => {
                            block.append_operation(llvm::store(scale, factor, Some(4), false, this.location)?)?;
                            if plan.pair_row_warps {
                                this.paired_scale(block, events, Site::Publish(Signal::Scale, 0))
                            } else {
                                this.publish_paired(block, events, Signal::Scale, 0)
                            }
                        }
                        RowStep::Fragment { first, elements } => {
                            for (part, elements) in elements.as_chunks::<32>().0.iter().enumerate() {
                                let vector = this.register_vector(block, elements, DataType::BF16)?;
                                let cast = BitCastArguments { source: vector, result_type: this.tmem_words(16)? };
                                let packed = append(block, vector::bit_cast(cast, this.location)?)?;
                                this.tmem_store_vector(block, tile, (pair.width() + first) / 2 + part * 16, packed)?;
                            }

                            events.sites.push(Site::Write(RangeKey(first, first + elements.len())));
                            let signal = if first == 0 { Signal::Ready } else { Signal::Tail };
                            this.publish_paired(block, events, signal, 0)
                        }
                        RowStep::Published => this.wait_paired(block, events, Signal::Tail, 0),
                    }
                })
            };

            let Some(proof) = this.prove_fragment_rows(block, body, &step.rows, &inputs)? else {
                return emit(block, events, false);
            };

            // Each path holds the complete iteration, so the path without a mask has no branch between its loads and
            // its publications. Both must have the same handoffs, except that only the path without a mask can delay
            // its sums and wait for the tail. The trace records the handoffs of that path.
            let start = events.sites.len();
            let mut direct = this.mlir_context.block::<TypeRef<'c, 't>, UnknownLocationRef<'c, 't>>(&[]);
            let results = emit(&mut direct, events, true)?;
            let types = results.iter().map(|result| result.r#type()).collect::<Result<Vec<_>, _>>()?;
            direct.append_operation(scf::r#yield(&results, this.location)?)?;
            let sites = events.sites.split_off(start);

            let mut fallback = this.mlir_context.block::<TypeRef<'c, 't>, UnknownLocationRef<'c, 't>>(&[]);
            let results = emit(&mut fallback, events, false)?;
            fallback.append_operation(scf::r#yield(&results, this.location)?)?;
            let shared = sites.iter().filter(|&&site| site != Site::Wait(Signal::Tail, 0));
            if !events.sites[start..].iter().eq(shared) {
                return Err(Error::Invalid { message: "the two paths of a masked row have different handoffs".into() });
            }

            events.sites.truncate(start);
            events.sites.extend(sites);

            let (direct, fallback) = (direct.try_into()?, fallback.try_into()?);
            let branch = block.append_operation(scf::r#if(proof, &types, direct, Some(fallback), this.location)?)?;
            (0..types.len()).map(|index| Ok(branch.result(index)?.as_ref())).collect()
        })?;

        let denominator = state[plan.normalization.divisor()];
        block.append_operation(llvm::store(denominator, divisor, Some(4), false, self.location)?)?;
        self.publish_paired(block, events, Signal::Divisor, 0)?;
        state.push(append(block, arith::index_castui(upper, counter_type, self.location)?)?);
        let rows = self.final_rows(block, &pipeline.epilogue, &state)?;
        self.store_statistics(block, &pipeline.epilogue, self.thread, &rows, values, None)
    }

    /// Correction owns both sums while the corresponding update is pending. All threads of a warp enter each tensor
    /// operation together. By default, scale the initial zero too, since a non-finite factor gives NaN. On an empty
    /// loop the epilogue reads zero directly, without waiting for a nonexistent commit.
    fn correct_paired(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        plan: &Paired,
        run: &ProductRun<'_, 'c, 't>,
        factors: KernelValue<'c, 't>,
        output: KernelValue<'c, 't>,
        events: &mut Handoffs<'_, 'c, 't>,
    ) -> Result<(), Error> {
        let layout = run.step.pair.layout();
        let lane = self.tmem_lane(block, run.tensor)?;
        let zero = self.integer(block, 32, 0)?;
        let lanes = self.integer(block, 32, u64::from(u32::MAX))?;
        let one = self.literal(block, DataType::F32, one_bits(DataType::F32))?;
        let float = self.mlir_context.float32_type().as_ref();
        let active = append(block, arith::cmpi(run.count, zero, IntegerComparisonPredicate::NotEqual, self.location)?)?;
        self.product_iterations(block, run.count, &[], |this, block, iteration, _| {
            events.visit = Some(iteration);
            let initial =
                append(block, arith::cmpi(iteration, zero, IntegerComparisonPredicate::Equal, this.location)?)?;
            for group in 0..plan.groups {
                if plan.pair_row_warps {
                    this.paired_scale(block, events, Site::Wait(Signal::Scale, group))?;
                } else {
                    this.wait_paired(block, events, Signal::Scale, group)?;
                }

                let base = this.add_offset(block, factors, 4 * group * MATRIX_ROWS)?;
                let factor = this.paired_scalar(block, base, this.thread)?;
                let scale = append(block, llvm::load(factor, float, Some(4), false, this.location)?)?;
                let changed =
                    append(block, arith::cmpf(scale, one, FloatingPointComparisonPredicate::NotEqual, this.location)?)?;
                if !plan.initialize_with_update {
                    this.when(block, initial, |block| {
                        this.tmem_fence(block, Tcgen05FenceKind::After)?;
                        let zero = this.literal(block, DataType::F32, 0)?;
                        let scaled = append(block, arith::mulf(zero, scale, this.location)?)?;
                        let vector = this.broadcast_vector(block, scaled, 16)?;
                        let words = this.tmem_pack_vector(block, vector, DataType::F32, 16)?;
                        for column in (0..layout.channels()).step_by(16) {
                            this.tmem_store_vector(
                                block,
                                lane,
                                layout.sum_start() + group * layout.channels() + column,
                                words,
                            )?;
                        }
                        events.sites.push(Site::Initialize(group));
                        Ok(())
                    })?;
                }

                let previous =
                    append(block, arith::cmpi(iteration, zero, IntegerComparisonPredicate::NotEqual, this.location)?)?;
                let changed = append(block, arith::andi(previous, changed, this.location)?)?;
                let rescale = this.integer_intrinsic(block, "llvm.nvvm.vote.any.sync", &[lanes, changed], 1)?;

                this.when(block, rescale, |block| {
                    this.tmem_fence(block, Tcgen05FenceKind::After)?;
                    let scale = this.broadcast_vector(block, scale, 16)?;
                    for column in (0..layout.channels()).step_by(16) {
                        let index = layout.sum_start() + group * layout.channels() + column;
                        let sum = this.tmem_load_vector(block, lane, index, 16)?;
                        let scaled = append(block, arith::mulf(sum, scale, this.location)?)?;
                        let words = this.tmem_pack_vector(block, scaled, DataType::F32, 16)?;
                        this.tmem_store_vector(block, lane, index, words)?;
                    }
                    events.sites.push(Site::Rescale(group));
                    Ok(())
                })?;

                this.publish_paired(block, events, Signal::Ready, group)?;
            }

            Ok(Vec::new())
        })?;

        events.visit = None;

        // Sum correction can overlap the previous transfer. Staging either output path cannot.
        if !plan.release_panels {
            self.wait_previous_paired(block, events, Site::PreviousStore(0))?;
        }

        let divisors = self.add_offset(block, factors, 4 * layout.rows())?;
        for group in 0..plan.groups {
            self.wait_paired(block, events, Signal::Divisor, group)?;

            let start = self.index(block, group * MATRIX_ROWS)?;
            let row = append(block, arith::addi(self.thread, start, self.location)?)?;
            let pointer = self.paired_scalar(block, divisors, row)?;
            let divisor = append(block, llvm::load(pointer, float, Some(4), false, self.location)?)?;
            let factor = plan.normalization.factor(self, block, divisor, 16)?;
            if plan.release_panels {
                self.wait_previous_paired(block, events, Site::PreviousStore(group))?;
            }

            self.when(block, active, |body| {
                self.wait_paired(body, events, Signal::Complete, group)?;
                self.tmem_fence(body, Tcgen05FenceKind::After)?;

                for column in (0..layout.channels()).step_by(16) {
                    let sum =
                        self.tmem_load_vector(body, lane, layout.sum_start() + group * layout.channels() + column, 16)?;
                    let quotient = plan.normalization.apply(self, body, sum, factor)?;
                    let packed = self.tmem_pack_vector(body, quotient, DataType::BF16, 8)?;
                    self.stage_output(body, plan.store, output, row, column, packed, 16)?;
                }

                Ok(())
            })?;

            let empty = append(block, arith::cmpi(run.count, zero, IntegerComparisonPredicate::Equal, self.location)?)?;

            self.when(block, empty, |body| {
                let initial = self.literal(body, DataType::F32, 0)?;
                let initial = self.broadcast_vector(body, initial, 16)?;
                let quotient = plan.normalization.apply(self, body, initial, factor)?;
                let packed = self.tmem_pack_vector(body, quotient, DataType::BF16, 8)?;
                for column in (0..layout.channels()).step_by(16) {
                    self.stage_output(body, plan.store, output, row, column, packed, 16)?;
                }

                Ok(())
            })?;

            self.publish_paired(block, events, Signal::Output, group)?;
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_paired_scale_barriers() {
        for groups in [1, 2] {
            let ids = Paired::scale_barriers(groups, 4 * groups, 4).unwrap();
            assert_eq!(ids, 3..3 + groups * 4);
            for (producer, id) in ids.enumerate() {
                let group = producer / 4;
                let consumer = producer % 4;
                assert_eq!(id, Paired::FIRST_PAIR + group * 4 + consumer);
            }
        }
        for (groups, rows, correction) in [(0, 0, 4), (1, 4, 0), (2, 7, 4), (2, 8, 3), (4, 16, 4)] {
            assert!(Paired::scale_barriers(groups, rows, correction).is_err());
        }
        assert_eq!(Signal::shared(false).collect::<Vec<_>>(), Signal::ALL);
        assert_eq!(Signal::shared(true).count(), Signal::ALL.len() - 1);
        assert!(!Signal::shared(true).any(|s| s == Signal::Scale));
    }

    #[test]
    fn test_trace_verify_initial_prefix() {
        for progress in [false, true] {
            for groups in [1, 2] {
                let mut trace = Trace::expected(96, 128, groups, progress, true, false, true);
                trace.verify(96, 128, groups, progress, true, false).unwrap();
                assert!(trace.verify(96, 128, groups, progress, false, false).is_err());
                assert!(!trace.correction.iter().any(|site| matches!(site, Site::Initialize(_))));
                trace.matrix.retain(|site| *site != Site::FirstPrefix(groups - 1));
                assert!(trace.verify(96, 128, groups, progress, true, false).is_err());
            }
        }
    }

    #[test]
    fn test_trace_verify_independent_progress() {
        for groups in [1, 2] {
            let mut trace = Trace::expected(32, 128, groups, true, false, false, true);
            trace.verify(32, 128, groups, true, false, false).unwrap();
            assert!(trace.verify(32, 128, groups, false, false, false).is_err());
            assert!(
                Trace::expected(32, 128, groups, false, false, false, true)
                    .verify(32, 128, groups, true, false, false)
                    .is_err()
            );

            // A row must acquire its prior output even when no projection will run.
            assert_eq!(trace.rows.remove(0), Site::PreviousOutput);
            assert!(trace.verify(32, 128, groups, true, false, false).is_err());
            trace.rows.insert(0, Site::PreviousOutput);

            // Both the empty and non-empty epilogues must wait before staging the first panel.
            let wait = trace.correction.iter().position(|&site| site == Site::PreviousStore(0)).unwrap();
            let first = trace.correction.iter().position(|&site| site == Site::Publish(Signal::Output, 0)).unwrap();
            trace.correction.swap(wait, first);
            assert!(trace.verify(32, 128, groups, true, false, false).is_err());
            trace.correction.swap(wait, first);

            // The single arrival must follow the full store drain, including the last group.
            let end = trace.store.len();
            assert_eq!(&trace.store[end - 2..], &[Site::Drain, Site::Stored(0)]);
            trace.store.swap(end - 2, end - 1);
            assert!(trace.verify(32, 128, groups, true, false, false).is_err());
        }
    }

    #[test]
    fn test_trace_verify_output_panel_releases() {
        for groups in [1, 2] {
            let mut trace = Trace::expected(32, 128, groups, true, false, true, true);
            trace.verify(32, 128, groups, true, false, true).unwrap();
            assert!(trace.verify(32, 128, groups, false, false, true).is_err());
            assert!(trace.verify(32, 128, groups, true, false, false).is_err());
            // The source of each transfer remains busy until its own read wait. An empty program must also wait before
            // staging new output into either panel.
            for group in 0..groups {
                let wait = trace.correction.iter().position(|&site| site == Site::PreviousStore(group)).unwrap();
                let publish =
                    trace.correction.iter().position(|&site| site == Site::Publish(Signal::Output, group)).unwrap();
                trace.correction.swap(wait, publish);
                assert!(trace.verify(32, 128, groups, true, false, true).is_err());
                trace.correction.swap(wait, publish);

                let read = 2 * (groups + group);
                let remaining = groups - group - 1;
                assert_eq!(&trace.store[read..read + 2], &[Site::ReadWait(remaining), Site::Stored(group)]);
                trace.store.swap(read, read + 1);
                assert!(trace.verify(32, 128, groups, true, false, true).is_err());
                trace.store.swap(read, read + 1);
                trace.store[read] = Site::ReadWait(remaining + 1);
                assert!(trace.verify(32, 128, groups, true, false, true).is_err());
                trace.store[read] = Site::ReadWait(remaining);
            }
            if groups == 2 {
                trace.store.swap(5, 7);
                assert!(trace.verify(32, 128, groups, true, false, true).is_err());
            }
        }
    }

    #[test]
    fn test_trace_verify() {
        for (prefix, width, groups) in [(32, 64, 1), (32, 128, 2), (64, 128, 1), (96, 128, 2)] {
            // Rows without delayed sums do not wait for their tail.
            let trace = Trace::expected(prefix, width, groups, false, false, false, false);
            assert!(!trace.rows.contains(&Site::Wait(Signal::Tail, 0)));
            trace.verify(prefix, width, groups, false, false, false).unwrap();
            let mut trace = Trace::expected(prefix, width, groups, false, false, false, true);
            trace.verify(prefix, width, groups, false, false, false).unwrap();
            assert!(trace.verify(prefix / 2, width, groups, false, false, false).is_err());
            // A ready sum alone cannot release the matrix issuer while the prefix is being written.
            trace.rows.swap(3, 4);
            assert!(trace.verify(prefix, width, groups, false, false, false).is_err());
            trace.rows.swap(3, 4);
            // The wait for the tail may not precede its own publication, which would never complete it.
            trace.rows.swap(6, 7);
            assert!(trace.verify(prefix, width, groups, false, false, false).is_err());
            trace.rows.swap(6, 7);
            // The issuer must consume the tail before committing a complete sum.
            trace.matrix.swap(groups + 2, groups + 3);
            assert!(trace.verify(prefix, width, groups, false, false, false).is_err());
            trace.matrix.swap(groups + 2, groups + 3);
            // A correction warp may not publish a sum before it has finished scaling it.
            trace.correction.swap(2, 3);
            assert!(trace.verify(prefix, width, groups, false, false, false).is_err());
            trace.correction.swap(2, 3);
            trace.store.retain(|site| *site != Site::Drain);
            assert!(trace.verify(prefix, width, groups, false, false, false).is_err());
        }
        assert_eq!(Signal::Ready.arrivals(2, 4), Signal::Scale.arrivals(2, 4) + Signal::Output.arrivals(2, 4));
    }
}
