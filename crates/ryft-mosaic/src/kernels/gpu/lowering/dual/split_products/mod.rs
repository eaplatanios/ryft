//! Lowers the [split-product schedule](crate::kernels::gpu::scheduling::split_products) for [`DualProducts`]. Both
//! blocks of a cluster contribute to every matrix instruction.
//!
//! The names `A`, `B`, `F`, `X`, `Y`, `R`, `S`, `U`, `V`, `W`, `Z`, `P`, `Q` and `D` are those of the
//! [`dual`](crate::kernels::gpu::lowering::dual) module, and `N` is the number of channels. A product is
//! _dense_ if both of its inputs are ordinary matrices and _block-scaled_ if both carry block scales.
//!
//! [`Protocol::emit`] is the entry point. [`DualProducts::emit`] calls it after planning has sized the shared
//! allocation and checked the [`Protocol`]. The check and the emitted code read the same protocol and the same
//! [`Layout`], so they agree on the transaction sizes, the barriers, the order of issues and the storage ranges.
//! The [`protocol`] module describes the proof across iterations.
//!
//! # Division of Rows and Columns
//!
//! With 128 projection rows, block `r` supplies 64 rows of the left-hand side input and the part of
//! the right-hand side input that belongs to half of the output columns. A cluster computes `C = min(N, 256)` output
//! columns of `P`, `Q` and `D`, starting at `c`. For 512 channels, two clusters share each grid point and `c` is 0 or
//! 256.
//!
//!   | Product      | Left-hand side input of block `r`  | Right-hand side input of block `r`       |
//!   | ------------ | ---------------------------------- | ---------------------------------------- |
//!   | `U = A · Xᵀ` | Rows `64r` to `64r + 63` of `A`    | Rows `64r` to `64r + 63` of `X`          |
//!   | `V = B · Yᵀ` | Rows `64r` to `64r + 63` of `B`    | Rows `64r` to `64r + 63` of `Y`          |
//!   | `P += W · R` | Rows `64r` to `64r + 63` of `W`    | `C / 2` columns of `R` from `c + rC / 2` |
//!   | `Q += Z · S` | Rows `64r` to `64r + 63` of `Z`    | `C / 2` columns of `S` from `c + rC / 2` |
//!   | `D = Wᵀ · F` | Columns `64r` to `64r + 63` of `W` | `C / 2` columns of `F` from `c + rC / 2` |
//!
//! The tensor memory of block `r` receives rows `64r` to `64r + 63` of each result, with all output columns that the
//! cluster computes. The eight row warps divide the 64 rows of `U`, `V`, `W` and `Z` into squares of 32 rows and 32
//! columns.
//!
//! ```text
//!  column           0          32         64         96         128
//!                   ┌──────────┬──────────┬──────────┬──────────┐
//!  row 64r          │ warp 0   │ warp 4   │ warp 2   │ warp 6   │
//!                   ├──────────┼──────────┼──────────┼──────────┤
//!  row 64r + 32     │ warp 1   │ warp 5   │ warp 3   │ warp 7   │
//!                   └──────────┴──────────┴──────────┴──────────┘
//! ```
//!
//! Only `D` needs rows that the other block computed, because its left-hand side input is a set of columns of `W`.
//! Each block therefore keeps one quadrant of its rows and sends the other to the _exchange tile_ of its peer.
//!
//! ```text
//!  column            0                       64                      128
//!                    ┌───────────────────────┬───────────────────────┐
//!  block 0 computes  │ stays in block 0      │ sent to block 1       │  rows 0 to 63
//!                    ├───────────────────────┼───────────────────────┤
//!  block 1 computes  │ sent to block 0       │ stays in block 1      │  rows 64 to 127
//!                    └───────────────────────┴───────────────────────┘
//!                      exchange tile of        exchange tile of
//!                      block 0                 block 1
//! ```
//!
//! With 256 projection rows, block `r` keeps 128 rows of `A` and `B`. Each row warp handles 32 rows and 64 columns of
//! `U` and `V`. The first four warps cover the first 64 columns, the next four cover the rest. Ordinarily each group
//! packs its own columns independently. Advancing both projections places both packs in the lower half after joining
//! readers. This frees the upper half of the first projection for the reduction. Each block still supplies 64 rows of
//! `X` and `Y`, computes 64 rows of `D` and exchanges one quadrant of `W`. Each quadrant now holds 128 rows and 64
//! columns.
//!
//! When two row slots fit, each copy warp stages the inputs with one element per row after the transfer that waits for
//! the preceding first update. That update guarantees that all row warps have acquired the previous phase. They can
//! still be computing `W`, so the transfer overwrites the slot from two iterations ago.
//!
//! # Panels
//!
//! In this module a _panel_ is the part of a projection's contracted dimension that a block stages at a time. A slot of
//! 32 KiB holds 64 rows of 256 `BF16` or 512 `F8E4M3FN` elements. A `BF16` projection with 512 channels therefore needs
//! two panels, and the second accumulates into the result of the first. The copy warp overwrites both inputs of the
//! first panel with the second one as soon as the first product completes. All other projections fit in one panel,
//! and their left-hand side input stays in shared memory for the whole loop. Every cluster computes the complete
//! projections, even if it owns only half of the output columns.
//!
//! With `BF16` rows and 256 channels, each changing tile is _split_ into two halves ([`SplitProductSources::split`]).
//! `X` and `R` are the same tile in this case, and so are `Y` and `S`. A projection reads 64 rows with all 256 columns
//! and an update reads all 128 rows with 128 columns. Their common quadrant is already in place, so the update needs a
//! copy of only one more quadrant. Each update commits its halves separately, which lets the copy warp refill the first
//! half earlier.

use std::mem::{replace, take};
use std::ops::Range;

use ryft_core::{Array, ArrayIrValue, ArrayMemberType, AtomId, DataType, InstructionId, RegionRef, Typed};
use ryft_kernels::{KernelExtension, KernelOperation};
use ryft_mlir::dialects::arith::IntegerComparisonPredicate;
use ryft_mlir::dialects::nvvm::{SharedSpace, Tcgen05FenceKind, Tcgen05WaitKind};
use ryft_mlir::dialects::{arith, memref, nvvm, scf};
use ryft_mlir::{Block, DetachedBlock};

use crate::kernels::gpu::Error;
use crate::kernels::gpu::lowering::dual::accumulation::SumOutput;
use crate::kernels::gpu::lowering::dual::work::ProductLoop;
use crate::kernels::gpu::lowering::dual::{DualProducts, Projection, Sources, SplitProductSources, TILE_BYTES};
use crate::kernels::gpu::lowering::memory::Reduction;
use crate::kernels::gpu::lowering::pipeline::MatrixCopy;
use crate::kernels::gpu::lowering::placement::slot;
use crate::kernels::gpu::lowering::tiles::{MatrixInput, TileLayout};
use crate::kernels::gpu::lowering::tmem::Accumulate;
use crate::kernels::gpu::lowering::{KernelValue, Lowered, Lowering, append, element_type, register_paths};
use crate::kernels::gpu::scheduling::explicit::SplitProductChoices;
use crate::kernels::gpu::scheduling::placement::{
    Completion, PROJECTION_COLUMNS, SIGNALS, SUM_COLUMNS, TENSOR_COLUMNS,
};
use crate::kernels::gpu::scheduling::split_products::{
    CopyAction, CopyWait, Issue, Layout, MatrixSource, READERS_DONE, REDUCTION_THREADS, ROW_THREADS, RowAction,
    SOURCE_RELEASED, SplitProductOrder, SplitProductProtocol, SplitProductStep, Transfer, WideBuffers,
};
use crate::kernels::gpu::scheduling::{WarpLayout, WarpRole};

mod barriers;
mod protocol;

pub(crate) use self::barriers::SplitProductBarriers;

impl SplitProductSources {
    /// Binds the layout to the sizes of the input panels and the optional packed input.
    pub(super) fn layout(&self) -> Layout {
        if let Some(buffers) = self.wide {
            return Layout::wide_rows(buffers);
        }

        let panels = [0, 1].map(|i| match self.projections[i] {
            Projection::Ordinary { fixed, .. } => fixed.panel([64, self.columns(i)]).bytes(),
            Projection::Scaled(_) => 0,
        });
        let right = self.reduction.panel([128, self.block_columns()]).bytes();
        let packed = self.scaled().map_or(0, |projection| projection.bytes());
        Layout::new(panels, packed, right, self.reduction.data_type(), self.split(), self.reverse)
    }

    /// Returns the byte offset of the tiles with one value per row, which follow the reduction buffers.
    pub(super) fn rows(&self) -> usize {
        self.layout().exchange().end
            + Reduction::split_product_shared_bytes(self.wide == Some(WideBuffers::PairedReduction))
    }
}

/// Physical warp assignments for the fixed tensor fragment owners and their issuing warps.
pub(super) struct Roles {
    /// Block threads that transform projection rows.
    rows: Range<usize>,

    /// Block threads that read and accumulate the reduction.
    reductions: Range<usize>,

    /// Warp that issues matrix instructions in the leader block.
    matrix: usize,

    /// Warp that stages the changing matrix inputs.
    copy: usize,

    /// Warp that forwards exchange completions in the peer block. Defaults to the matrix warp.
    relay: usize,
}

impl Roles {
    /// Resolves the verified layout, using the chosen placement for unassigned issuers.
    fn new(products: &DualProducts) -> Self {
        let layout = products.warp_layout.as_ref();
        let warp = |role, fallback| layout.and_then(|layout| layout.warps(role)).map_or(fallback, |range| range.start);
        let matrix = warp(WarpRole::Matrix, products.placement.matrix_warp());
        Self {
            rows: layout.and_then(|layout| layout.threads(WarpRole::Rows)).unwrap_or(ROW_THREADS),
            reductions: layout.and_then(|layout| layout.threads(WarpRole::Reduction)).unwrap_or(REDUCTION_THREADS),
            matrix,
            copy: warp(WarpRole::Copy, products.placement.copy_warp()),
            relay: warp(WarpRole::Relay, matrix),
        }
    }

    /// Describes the threads that compute rows, accumulate the reduction and issue products.
    pub(super) fn participants(&self) -> String {
        format!(
            "rows by threads {:?}, reduction by threads {:?}, products by one thread of warp {} in the first block",
            self.rows, self.reductions, self.matrix,
        )
    }

    /// Returns the number of warps that transform rows in each block.
    pub(super) fn row_warps(&self) -> usize {
        self.rows.len() / 32
    }

    /// Returns the number of warps that accumulate the reduction in each block.
    pub(super) fn reduction_warps(&self) -> usize {
        self.reductions.len() / 32
    }

    /// Returns the index of the warp that issues matrix instructions.
    pub(super) fn matrix_warp(&self) -> usize {
        self.matrix
    }

    /// Returns the index of the warp that stages matrix inputs.
    pub(super) fn copy_warp(&self) -> usize {
        self.copy
    }
}

/// Each block spans a maximal contiguous range of threads with one register budget. Only the role loops move into the
/// branches. Setup and drain retain their original cluster join sites.
struct Entries<'c, 't>(
    /// Exclusive thread bound and body of each branch in thread order. An empty list uses the common body.
    Vec<(usize, DetachedBlock<'c, 't>)>,
);

impl<'c, 't> Entries<'c, 't> {
    /// Opens a branch for each contiguous thread range with the same register request.
    fn new(lowering: &mut Lowering<'c, 't>) -> Result<Self, Error> {
        let mut paths = Vec::new();
        if take(&mut lowering.split_registers) {
            let layout = lowering.warp_layout.as_ref().unwrap();
            let limits = layout.register_limits().unwrap();
            let width = if layout.has_per_warp_limits() { 32 } else { 128 };

            // The reserve suffix owns no signals, allocation or output. In a single visit it can retire after setup. No
            // later CTA join may count it. The cluster synchronizes all non-exited threads and both blocks retain their
            // full set of communicating warps.
            let reserve = layout.threads(WarpRole::Reserve).filter(|r| r.end == layout.threads_per_block());
            for path in register_paths(limits, width) {
                let mut body = lowering.mlir_context.block_with_no_arguments();
                let groups = path.start / width..path.end / width;
                lowering.register_groups(
                    &mut body,
                    groups.start,
                    &limits[groups],
                    layout.initial_registers().unwrap(),
                    width,
                )?;

                if let Some(range) = &reserve
                    && path.end == range.end
                {
                    let exit = |block: &mut DetachedBlock<'c, 't>| {
                        block.append_operation(nvvm::exit(&[], &[], &[], false, lowering.location)?)?;
                        Ok(())
                    };

                    // A shared budget requires a common request before the reserve warps branch.
                    if path.start == range.start {
                        exit(&mut body)?;
                    } else {
                        let first = lowering.index(&mut body, range.start)?;
                        let ge = IntegerComparisonPredicate::UnsignedGreaterThanOrEqual;
                        let idle = append(&mut body, arith::cmpi(lowering.thread, first, ge, lowering.location)?)?;
                        lowering.when(&mut body, idle, exit)?;
                    }

                    lowering.drain_threads = Some(range.start);
                }

                paths.push((path.end, body));
            }
        }

        Ok(Self(paths))
    }

    /// Selection only changes the enclosing control path. Retain the original guard, rank and election.
    fn select<'a>(&'a mut self, common: &'a mut DetachedBlock<'c, 't>, first: usize) -> &'a mut DetachedBlock<'c, 't> {
        if self.0.is_empty() {
            return common;
        }
        &mut self.0.iter_mut().find(|(end, _)| first < *end).unwrap().1
    }

    /// Joins all register branches before the common cluster drain.
    fn finish(mut self, lowering: &Lowering<'c, 't>, block: &mut DetachedBlock<'c, 't>) -> Result<(), Error> {
        if self.0.is_empty() {
            return Ok(());
        }

        let location = lowering.location;
        let (end, mut body) = self.0.remove(0);
        let mut tail = if self.0.len() == 1 {
            self.0.pop().unwrap().1
        } else {
            let mut rest = lowering.mlir_context.block_with_no_arguments();
            self.finish(lowering, &mut rest)?;
            rest
        };

        let bound = lowering.index(block, end)?;
        let less = IntegerComparisonPredicate::UnsignedLessThan;
        let test = append(block, arith::cmpi(lowering.thread, bound, less, location)?)?;

        body.append_operation(scf::r#yield(&[], location)?)?;
        tail.append_operation(scf::r#yield(&[], location)?)?;
        block.append_operation(scf::r#if(test, &[], body.try_into()?, Some(tail.try_into()?), location)?)?;

        Ok(())
    }
}

impl DualProducts {
    /// Require the fragment widths used by the tensor loads, while allowing either ordering of the consumers and
    /// flexible physical locations for the control warps.
    pub(super) fn validate_warps(&self, layout: &WarpLayout) -> Result<(), Error> {
        let Sources::SplitProducts(inputs) = &self.sources else {
            return Err(Error::Invalid { message: "warp assignments require dense split products".into() });
        };

        if inputs.scaled().is_some() || !self.verify {
            return Err(Error::Invalid { message: "warp assignments require verified dense products".into() });
        }

        let mut required = vec![
            (WarpRole::Rows, ROW_THREADS.len() / 32),
            (WarpRole::Reduction, REDUCTION_THREADS.len() / 32),
            (WarpRole::Matrix, 1),
            (WarpRole::Copy, 1),
        ];

        if inputs.wide() && layout.warps(WarpRole::Relay).is_some() {
            required.push((WarpRole::Relay, 1));
        }

        if let Some(reserve) = layout.warps(WarpRole::Reserve) {
            required.push((WarpRole::Reserve, reserve.len()));
        }

        layout.validate_roles(&required)?;

        if self.placement.has_issuer_pin()
            && (layout.warps(WarpRole::Matrix).unwrap().start != self.placement.matrix_warp()
                || layout.warps(WarpRole::Copy).unwrap().start != self.placement.copy_warp())
        {
            return Err(Error::Invalid { message: "warp assignments conflict with the pinned issuer warps".into() });
        }

        for role in [WarpRole::Rows, WarpRole::Reduction] {
            if !layout.warps(role).unwrap().start.is_multiple_of(4) {
                return Err(Error::Invalid { message: format!("{role:?} requires aligned tensor warpgroups") });
            }
        }

        Ok(())
    }

    /// The matrix warp of the peer can serve as the relay when no dedicated warp is reserved.
    pub(super) fn roles(&self) -> Roles {
        Roles::new(self)
    }

    /// Resolves caller-selected loads and products before checking the resulting protocol. Each pin selects
    /// the orientation of the same pair of changing slots. A second pin must agree with the first.
    pub(super) fn apply_split_product_schedule(
        &mut self,
        choices: &SplitProductChoices,
        work: &ProductLoop<'_>,
    ) -> Result<(), (InstructionId, &'static str)> {
        for &(id, offset) in choices.slots() {
            let Sources::SplitProducts(inputs) = &mut self.sources else {
                return Err((id, "packed projections have no dense copy slots"));
            };

            let loads = inputs.projections.each_ref().map(|projection| match projection {
                Projection::Ordinary { load, .. } => Some(self.copies.loads()[*load].instruction()),
                Projection::Scaled(_) => None,
            });

            let Some(index) = loads.iter().position(|&load| load == Some(id)) else {
                return Err((id, "a projection slot requires its changing input load"));
            };

            if loads[0] == loads[1] {
                return Err((id, "the load supplies both projections"));
            }

            let layout = inputs.layout();
            if layout.changing(index) != offset.bytes() {
                if inputs.reverse || !layout.can_exchange() || layout.changing(1 - index) != offset.bytes() {
                    return Err((id, "requires an equal-sized projection slot at the requested byte offset"));
                }

                inputs.reverse = true;
            }
        }

        self.verify = choices.verify();

        let protocol = self.protocol.as_mut().unwrap();
        if let Some(order) = choices.order() {
            protocol.order_roles(order).map_err(|reason| (self.id, reason))?;
            if protocol.interleaved() && !self.verify {
                return Err((self.id, "interleaving update and projection copies requires dependency verification"));
            }
        }

        protocol.order_projection_copies(choices.copy_orders(), work.projections())?;

        if let Some(order) = choices.matrix_order() {
            protocol.order_matrices(order, work.projections(), work.updates(), work.reduction())?;
        }

        if !choices.first_copies().is_empty() || !choices.joint_copies().is_empty() {
            let dense = matches!(&self.sources, Sources::SplitProducts(inputs)
                if inputs.wide == Some(WideBuffers::SeparateUpdates) && inputs.scaled().is_none()
                && inputs.reduction.data_type() == DataType::BF16);
            if !dense || !self.verify {
                return Err((
                    self.id,
                    "copy transactions require verified dense `BF16` projections with independent update slots",
                ));
            }

            let mut first = [false; 2];
            let mut joint = [None; 2];
            let mut reduction = false;

            let projection = |id| {
                work.projections()
                    .iter()
                    .position(|&p| p == id)
                    .ok_or((id, "expected a projection with one invariant input"))
            };

            for &id in choices.first_copies() {
                if id == work.reduction() {
                    reduction = true;
                } else {
                    first[projection(id)?] = true;
                }
            }

            for &(id, update) in choices.joint_copies() {
                let slot = work
                    .updates()
                    .iter()
                    .rev()
                    .position(|&p| p == update)
                    .ok_or((update, "expected a running sum's update in the projection transaction"))?;
                joint[projection(id)?] = Some(slot);
            }

            protocol.configure_copies(first, joint, reduction).map_err(|reason| (self.id, reason))?;
        }

        if let Some(ids) = choices.initialize_with_updates() {
            let mut expected = work.updates();
            expected.sort_unstable();
            if ids != expected || !self.verify {
                return Err((self.id, "initialization requires both verified updates of this loop"));
            }

            protocol.configure_initialization();
        }

        if choices.overlapped_stores() {
            protocol.enable_overlapped_stores().map_err(|reason| (self.id, reason))?;
        }

        if let Some((ids, columns)) = choices.row_fragments() {
            if ids != work.projections() {
                return Err((self.id, "row fragments must select both projections in publication order"));
            }

            let dense = matches!(&self.sources, Sources::SplitProducts(inputs)
                if inputs.wide() && inputs.scaled().is_none() && inputs.reduction.data_type() == DataType::BF16);
            if !dense || !protocol.reader_handoff() || !protocol.advances_second_projection() {
                return Err((self.id, "row fragments require advancing both dense `BF16` projections with 256 rows"));
            }

            let row_warps = self.roles().rows.len() / 32;
            self.protocol.as_mut().unwrap().set_row_fragments(
                columns,
                row_warps,
                choices.release_by_warp(),
                choices.fragment_join(),
            );
        }

        Ok(())
    }
}

/// The library schedule with the selected tensor maps bound to its transfers.
pub(super) type Protocol = SplitProductProtocol<MatrixCopy>;

impl Protocol {
    /// Binds the matrix inputs selected by the schedule. Only dense products require tensor maps.
    pub(super) fn new(products: &DualProducts, early: bool, order: Option<&SplitProductOrder>) -> Self {
        let inputs = match &products.sources {
            Sources::WholeProducts { .. } => unreachable!(),
            Sources::SplitProducts(inputs) => Some(inputs),
            Sources::Scaled(_) => None,
        };

        let panels = inputs.map_or([0, 0], |inputs| {
            [0, 1].map(|i| match inputs.projections[i] {
                Projection::Ordinary { .. } => products.channels / inputs.columns(i),
                Projection::Scaled(_) => 0,
            })
        });

        let rows = inputs.map(|inputs| inputs.reduction.data_type());
        let wide = inputs.and_then(|inputs| inputs.wide);
        Self::build(products.channels, panels, rows, early, wide, order, |requested, shape| {
            let inputs = inputs.unwrap();
            let changing = |i: usize| products.copies.loads()[i].matrix().unwrap();
            let source = match requested {
                MatrixSource::Fixed(i) | MatrixSource::Changing(i) => {
                    let Projection::Ordinary { fixed, load } = inputs.projections[i] else { unreachable!() };
                    if matches!(requested, MatrixSource::Fixed(_)) { fixed } else { changing(load) }
                }
                MatrixSource::Update(i) => changing(inputs.updates[i]),
            };

            let matrix = source.panel(shape);
            (matrix, matrix.bytes())
        })
    }

    /// Emits the loop of `products` with both blocks contributing to every product, followed by the final stores.
    ///
    /// Warps 0 to 7 process rows, warps 8 to 11 stream the reduction, and the last two warps issue transfers and
    /// products. Only one thread of each issuing warp participates. No barrier across the whole block occurs inside
    /// the loops. Setup stages the invariant matrices, clears any sums not initialized by the first update, initializes
    /// the completion barriers and joins both blocks. The row warps store the sums after the final join by default.
    /// They can also acquire each final update and store it before that join. Both orders retire the barriers before
    /// releasing tensor memory and store the initial zeros for empty loops.
    ///
    /// # Parameters
    ///
    ///   - `lowering`: Resources and native operations for this kernel.
    ///   - `block`: MLIR block that receives the operations.
    ///   - `products`: Plan of the loop, which must use a split-product schedule.
    ///   - `body`: Body region of the loop.
    ///   - `values`: Lowered values of the entry region, indexed by atom. It must contain the references to the kernel
    ///     parameters and the outputs of all retained setup instructions.
    ///   - `captures`: Lowered loop inputs, indexed by their position in the loop state.
    ///   - `inputs`: Uniform inputs of the row computation, paired with the body atoms that they supply. The function
    ///     adds the inputs with one value per row and the counter.
    ///   - `count`: Number of iterations as a 32-bit integer, which must be equal in both blocks.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit<'c, 't, Extension: KernelExtension>(
        &self,
        lowering: &mut Lowering<'c, 't>,
        block: &mut DetachedBlock<'c, 't>,
        products: &DualProducts,
        body: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
        values: &[Option<Lowered<'c, 't>>],
        captures: &[Option<Lowered<'c, 't>>],
        mut inputs: Vec<(AtomId, KernelValue<'c, 't>)>,
        count: KernelValue<'c, 't>,
    ) -> Result<(), Error> {
        let location = lowering.location;
        let word = lowering.mlir_context.signless_integer_type(32);
        let copies = &products.copies;
        let (dense, scaled) = match &products.sources {
            Sources::WholeProducts { .. } => unreachable!(),
            Sources::SplitProducts(inputs) => (Some(inputs), None),
            Sources::Scaled(sources) => (None, Some(sources.as_ref())),
        };
        let packed = products.sources.scaled();
        let mixed = dense.is_some() && packed.is_some();
        let columns = products.channels.min(256);
        let split = self.split();
        let wide = dense.is_some_and(SplitProductSources::wide);
        let fixed_rows = if wide { 128 } else { 64 };
        let projection_columns = products.projection_columns();

        let zero = lowering.index(block, 0)?;
        let width = lowering.index(block, columns / 2)?;
        let rank = lowering.pair_rank.unwrap();
        let height = lowering.index(block, 64)?;
        let first_row = append(block, arith::muli(rank, height, location)?)?;
        let first_channel = lowering.first_channel.unwrap_or(zero);
        let offset = append(block, arith::muli(rank, width, location)?)?;
        let column = append(block, arith::addi(first_channel, offset, location)?)?;
        let leader = append(block, arith::cmpi(rank, zero, IntegerComparisonPredicate::Equal, location)?)?;
        let rank = append(block, arith::index_castui(rank, word, location)?)?;

        let compare = |block: &mut DetachedBlock<'c, 't>, index, predicate| {
            let bound = lowering.index(block, index)?;
            append(block, arith::cmpi(lowering.thread, bound, predicate, location)?)
        };

        let roles = products.roles();
        let in_range = |block: &mut DetachedBlock<'c, 't>, range: Range<usize>| -> Result<_, Error> {
            let upper = compare(block, range.end, IntegerComparisonPredicate::UnsignedLessThan)?;
            if range.start == 0 {
                return Ok(upper);
            }

            let lower = compare(block, range.start, IntegerComparisonPredicate::UnsignedGreaterThanOrEqual)?;
            append(block, arith::andi(lower, upper, location)?)
        };

        let first = compare(block, 0, IntegerComparisonPredicate::Equal)?;
        let row_leader = compare(block, roles.rows.start, IntegerComparisonPredicate::Equal)?;
        let writers = in_range(block, roles.rows.start..roles.rows.start + 128)?;

        // Empty loops have no matrix writer and must still return both initialized sums. The complete cluster executes
        // the same joins in either case.
        let clear = if self.initialize_with_updates() {
            let zero = lowering.integer(block, 32, 0)?;
            let empty = append(block, arith::cmpi(count, zero, IntegerComparisonPredicate::Equal, location)?)?;
            append(block, arith::andi(writers, empty, location)?)?
        } else {
            writers
        };

        let sender = compare(block, roles.rows.start + 128, IntegerComparisonPredicate::Equal)?;
        let rows = in_range(block, roles.rows.clone())?;
        let reducer = compare(block, roles.reductions.start, IntegerComparisonPredicate::Equal)?;
        let reductions = in_range(block, roles.reductions.clone())?;

        // The matrix role must include the entire warp for the election. The copy role uses only the first thread
        // of its warp.
        let placement = &products.placement;
        let loader = compare(block, 32 * roles.copy, IntegerComparisonPredicate::Equal)?;
        let relay = if wide {
            let first = compare(block, 32 * roles.relay, IntegerComparisonPredicate::Equal)?;
            let one = lowering.integer(block, 32, 1)?;
            let peer = append(block, arith::cmpi(rank, one, IntegerComparisonPredicate::Equal, location)?)?;
            Some(append(block, arith::andi(first, peer, location)?)?)
        } else {
            None
        };

        let issuer = in_range(block, 32 * roles.matrix..32 * (roles.matrix + 1))?;
        let issuer = append(block, arith::andi(leader, issuer, location)?)?;

        let tensor = lowering.tmem_allocate_columns(block, lowering.storage[&slot(0)].memref(), TENSOR_COLUMNS)?;

        // `lane` is the tensor memory address of column 0 in the tensor memory rows that belong to the current warp.
        // Warps whose indices differ by a multiple of four share the same tensor memory rows.
        let lane = lowering.tmem_lane(block, tensor)?;
        let result = lowering.add_offset(block, tensor, placement.column(products.reduction_column()))?;
        let shared =
            append(block, memref::extract_aligned_pointer_as_index(lowering.pipeline_barriers.unwrap(), location)?)?;
        let shared = append(block, arith::index_castui(shared, word, location)?)?;

        let right = shared;
        let mut fixed = [shared; 2];
        let mut dynamic = [shared; 2];
        let mut updates = [shared; 2];
        let layout = dense.map(SplitProductSources::layout);
        if let Some(layout) = &layout {
            for i in 0..2 {
                fixed[i] = lowering.add_offset(block, shared, layout.fixed(i))?;
                dynamic[i] = lowering.add_offset(block, shared, layout.changing(i))?;
                updates[i] = lowering.add_offset(block, shared, layout.update(i))?;
            }
        }

        let packed_base = if mixed { fixed[0] } else { shared };
        let (left, exchange, scales, reduction_slots) = if let Some(sources) = scaled {
            let [x, y, z] = sources.transformed();
            let data = [lowering.add_offset(block, shared, x.data())?, lowering.add_offset(block, shared, y.data())?];
            let scales = [
                lowering.add_offset(block, shared, x.scales())?,
                lowering.add_offset(block, shared, y.scales())?,
                lowering.add_offset(block, shared, z.scales())?,
            ];
            (
                data,
                lowering.add_offset(block, shared, z.data())?,
                Some(scales),
                lowering.add_offset(block, shared, sources.bytes())?,
            )
        } else {
            let layout = layout.as_ref().unwrap();
            let [w, z, tile] = [layout.transformed(0), layout.transformed(1), layout.exchange()];
            let first = lowering.add_offset(block, shared, w.start)?;
            let second = lowering.add_offset(block, first, z.start - w.start)?;
            let exchange = lowering.add_offset(block, second, tile.start - z.start)?;
            ([first, second], exchange, None, lowering.add_offset(block, exchange, tile.len())?)
        };

        let mut completions = [shared; SIGNALS];
        let base = products.bytes() - 8 * self.signal_count();
        for (completion, &slot) in completions.iter_mut().zip(products.placement.slots()) {
            let address = lowering.add_offset(block, shared, base + 8 * usize::from(slot))?;
            *completion = lowering.shared_pointer_at(block, address)?;
        }

        let barriers = SplitProductBarriers::new(placement, completions, wide).with_participants(
            roles.rows.len(),
            roles.reductions.len(),
            self.release_by_warp(),
        );

        let row_releases = if self.row_releases() {
            let release = |block: &mut DetachedBlock<'c, 't>, slot: usize| {
                let address = lowering.add_offset(block, shared, base + 8 * (SIGNALS + 1 + slot))?;
                lowering.shared_pointer_at(block, address)
            };
            Some([release(block, 0)?, release(block, 1)?])
        } else {
            None
        };

        let barriers = if self.row_copies().is_some() {
            let address = lowering.add_offset(block, shared, base + 8 * SIGNALS)?;
            barriers.with_row_copies(lowering.shared_pointer_at(block, address)?, row_releases.map(|slots| slots[0]))
        } else {
            barriers
        };

        let source = |matrix: MatrixCopy| values[matrix.input().atom().index()].as_ref().unwrap().reference();

        for &step in self.setup() {
            match step {
                SplitProductStep::StageMatrices => {
                    let inputs = dense.unwrap();

                    // Every invariant matrix that fits in one panel stays in shared memory for the whole loop,
                    // including the columns of the reduction's right-hand side input that this block supplies.
                    let mut windows = Vec::with_capacity(3);
                    if self.reduction_copy().is_none() {
                        let matrix = inputs.reduction.panel([2 * fixed_rows, inputs.block_columns()]);
                        let window = lowering.window(block, source(matrix), &[zero, column], &matrix.shape())?;
                        windows.push((matrix, window, right));
                    }

                    let fixed_start = if wide {
                        let height = lowering.index(block, fixed_rows)?;
                        append(block, arith::muli(lowering.pair_rank.unwrap(), height, location)?)?
                    } else {
                        first_row
                    };

                    for (i, &address) in fixed.iter().enumerate() {
                        if let Projection::Ordinary { fixed, .. } = inputs.projections[i]
                            && inputs.columns(i) == products.channels
                            && !self.first_copy(i)
                        {
                            let matrix = fixed.panel([fixed_rows, products.channels]);
                            let window =
                                lowering.window(block, source(matrix), &[fixed_start, zero], &matrix.shape())?;
                            windows.push((matrix, window, address));
                        }
                    }

                    let mut resident = Vec::with_capacity(windows.len());
                    for (matrix, window, address) in &windows {
                        resident.push((*matrix, window, lowering.shared_pointer_at(block, *address)?));
                    }

                    if !resident.is_empty() {
                        lowering.stage_matrices(block, &resident, barriers.completion(Completion::Load(0, 0)))?;
                    }
                }
                SplitProductStep::PackInvariants => lowering.when(block, writers, |block| {
                    lowering.pack_invariant_inputs(block, packed.unwrap(), packed_base, values)
                })?,
                SplitProductStep::InitializeBarriers => lowering.when(block, first, |block| {
                    for (&barrier, &arrivals) in barriers.completions().iter().zip(self.arrivals()) {
                        lowering.init_signal(block, barrier, arrivals)?;
                    }

                    if let Some(barrier) = barriers.late_rows() {
                        lowering.init_signal(block, barrier, 1)?;
                    }

                    for barrier in row_releases.into_iter().flatten() {
                        lowering.init_signal(block, barrier, 1)?;
                    }

                    block.append_operation(nvvm::fence_mbarrier_init(&[], &[], &[], false, location)?)?;

                    Ok(())
                })?,
                SplitProductStep::ClearSums => lowering.when(block, clear, |block| {
                    lowering.tmem_fence(block, Tcgen05FenceKind::After)?;
                    let zero = lowering.integer(block, 32, 0)?;
                    let words = lowering.broadcast_vector(block, zero, 64)?;
                    for start in (0..PROJECTION_COLUMNS[0]).step_by(64) {
                        lowering.tmem_store_vector(block, lane, placement.column(start), words)?;
                    }
                    lowering.tmem_complete(block, Tcgen05WaitKind::Store)?;
                    lowering.tmem_fence(block, Tcgen05FenceKind::Before)
                })?,
                SplitProductStep::Join => {
                    lowering.fence_async_shared(block)?;
                    lowering.barrier(block)?;
                }
                _ => unreachable!(),
            }
        }

        let one = lowering.integer(block, 32, 1)?;
        let start = lowering.integer(block, 32, 0)?;
        let row_bytes = lowering.integer(block, 32, products.row_copy_bytes as u64)?;
        let index_type = lowering.mlir_context.index_type();

        // With split `BF16` panels the second projection feeds the first update. Alternate slots so the first completed
        // update always frees the next first projection's storage.
        let slots = |block: &mut DetachedBlock<'c, 't>, phase| -> Result<_, Error> {
            let even = append(block, arith::cmpi(phase, start, IntegerComparisonPredicate::Equal, location)?)?;
            let first = append(block, arith::select(even, dynamic[0], dynamic[1], location)?)?;
            let second = append(block, arith::select(even, dynamic[1], dynamic[0], location)?)?;
            Ok([first, second])
        };

        let mut entries = Entries::new(lowering)?;
        if let (Some(inputs), Some(layout)) = (dense, &layout) {
            let loads = inputs.projections.each_ref().map(|projection| match projection {
                Projection::Ordinary { load, .. } => Some(&copies.loads()[*load]),
                Projection::Scaled(_) => None,
            });
            lowering.when_active(entries.select(block, 32 * roles.copy), loader, |this, block| {
                // The copies of both blocks credit the same barrier on the leader, so `bytes` counts both of them.
                let transaction = |this: &Lowering<'c, 't>, block: &mut DetachedBlock<'c, 't>, completion, bytes| {
                    let barrier = barriers.completion(completion);
                    this.when(block, leader, |block| this.expect_transfer(block, barrier, bytes))?;
                    this.mapped_barrier(block, barrier, start)
                };

                this.product_iterations(block, count, &[], |this, block, iteration, _| {
                    let index = append(block, arith::index_castui(iteration, index_type, location)?)?;
                    let phase = append(block, arith::andi(iteration, one, location)?)?;
                    let mut windows = [None, None];
                    for (window, load) in windows.iter_mut().zip(loads) {
                        if let Some(load) = load {
                            *window =
                                Some(this.pipeline_window(block, load, |p| captures[p].as_ref().unwrap(), index)?);
                        }
                    }

                    let previous =
                        append(block, arith::cmpi(iteration, start, IntegerComparisonPredicate::NotEqual, location)?)?;
                    let alternate = append(block, arith::xori(phase, one, location)?)?;
                    let wait = |block: &mut DetachedBlock<'c, 't>, dependency| match dependency {
                        CopyWait::Previous(signal) => this.when(block, previous, |block| {
                            this.wait_cluster_barrier(block, barriers.completion(signal), alternate)
                        }),
                        CopyWait::Current(signal) => {
                            this.wait_cluster_barrier(block, barriers.completion(signal), phase)
                        }
                    };

                    if split {
                        let bytes = this.integer(block, 32, TILE_BYTES as u64)?;
                        let slots = slots(block, phase)?;
                        for transfer in self.projections() {
                            wait(block, transfer.wait())?;
                            let completion = transaction(this, block, transfer.completion(), bytes)?;
                            let offset = this.index(block, transfer.panel() * 128)?;
                            let half = layout.projection(transfer.index(), transfer.panel());
                            let address = this.add_offset(block, slots[transfer.index()], half.start)?;
                            this.issue_matrix_panel(
                                block,
                                transfer.matrix(),
                                windows[transfer.index()].as_ref().unwrap(),
                                first_row,
                                offset,
                                address,
                                completion,
                            )?;
                        }

                        // A projection reads half the rows and an update reads half the columns. Their common quadrant
                        // is already in place. Only the other 64 rows need a new transfer.
                        let row = append(block, arith::subi(height, first_row, location)?)?;
                        let peer = append(block, arith::xori(rank, one, location)?)?;
                        let stride = this.integer(block, 32, layout.projection(0, 0).len() as u64)?;
                        for transfer in self.updates() {
                            wait(block, transfer.wait())?;
                            let completion = transaction(this, block, transfer.completion(), bytes)?;
                            let address = this.row_major_index(block, peer, stride, slots[transfer.index()])?;
                            this.issue_matrix_panel(
                                block,
                                transfer.matrix(),
                                windows[transfer.index()].as_ref().unwrap(),
                                row,
                                column,
                                address,
                                completion,
                            )?;
                        }
                    } else {
                        // Independent transactions reuse each local barrier after the corresponding update consumed the
                        // previous generation. Its matrix tile may share the wait.
                        let mut acquired = [false; 2];
                        let mut acquire = |block: &mut DetachedBlock<'c, 't>, dependency| {
                            if self.row_copies().is_some()
                                && let CopyWait::Previous(Completion::Updated(slot)) = dependency
                                && replace(&mut acquired[slot], true)
                            {
                                return Ok(());
                            }
                            wait(block, dependency)
                        };

                        let stage_rows = |block: &mut DetachedBlock<'c, 't>,
                                          selected: Option<usize>|
                         -> Result<(), Error> {
                            let chosen = selected.map(|i| self.row_copies().unwrap()[i]);
                            let barrier = if selected == Some(1) {
                                barriers.late_rows().unwrap()
                            } else {
                                barriers.completion(Completion::Partial(0))
                            };

                            let base = this.row_major_index(block, phase, row_bytes, shared)?;
                            if chosen.is_none() {
                                this.expect_transfer(block, barrier, row_bytes)?;
                            }

                            let mut offset = products.sources.row_offset();
                            for (i, load) in products.sources.row_loads(copies).enumerate() {
                                if chosen.is_none_or(|which| which == i) {
                                    if chosen.is_some() {
                                        let bytes = this.integer(block, 32, load.bytes() as u64)?;
                                        this.expect_transfer(block, barrier, bytes)?;
                                    }

                                    let source =
                                        this.pipeline_window(block, load, |p| captures[p].as_ref().unwrap(), index)?;
                                    let address = this.add_offset(block, base, offset)?;
                                    let pointer = this.shared_pointer_at(block, address)?;
                                    this.bulk_copy(block, &source, pointer, barrier, load.bytes(), false)?;
                                }

                                offset += load.bytes();
                            }

                            Ok(())
                        };

                        let combined = |dependency| {
                            self.row_copies().is_none()
                                && products.row_copy_bytes != 0
                                && dependency == CopyWait::Previous(Completion::Updated(0))
                        };

                        let issue_update = |block: &mut DetachedBlock<'c, 't>,
                                            transfer: &Transfer<MatrixCopy>,
                                            completion| {
                            let slot = transfer.index();
                            let load = &copies.loads()[inputs.updates[1 - slot]];
                            let window = this.pipeline_window(block, load, |p| captures[p].as_ref().unwrap(), index)?;
                            this.issue_matrix_panel(
                                block,
                                transfer.matrix(),
                                &window,
                                zero,
                                column,
                                updates[slot],
                                completion,
                            )
                        };

                        for action in self.copy_actions() {
                            match action {
                                CopyAction::Projection(transfer) => {
                                    acquire(block, transfer.wait())?;
                                    let i = transfer.index();
                                    let joint = self.joint_update(i);
                                    if let Some(update) = joint {
                                        acquire(block, update.wait())?;
                                    }

                                    let offset = this.index(block, transfer.panel() * inputs.columns(i))?;
                                    let recurring = transfer.bytes() + joint.map_or(0, Transfer::bytes);
                                    let bytes = this.integer(block, 32, recurring as u64)?;
                                    let completion = if self.first_copy(i) {
                                        // Both blocks contribute to the same phase. Only the first phase includes the
                                        // invariant. Its last reader must finish before the sum stores.
                                        let Projection::Ordinary { fixed: matrix, .. } = inputs.projections[i] else {
                                            unreachable!()
                                        };
                                        let matrix = matrix.panel([fixed_rows, products.channels]);
                                        let initial =
                                            this.integer(block, 32, (recurring + 2 * matrix.bytes()) as u64)?;
                                        let bytes = append(block, arith::select(previous, bytes, initial, location)?)?;
                                        let completion = transaction(this, block, transfer.completion(), bytes)?;
                                        let first = append(
                                            block,
                                            arith::cmpi(iteration, start, IntegerComparisonPredicate::Equal, location)?,
                                        )?;

                                        this.when(block, first, |block| {
                                            let rows = this.index(block, fixed_rows)?;
                                            let row =
                                                append(block, arith::muli(this.pair_rank.unwrap(), rows, location)?)?;
                                            this.issue_matrix_panel(
                                                block,
                                                matrix,
                                                source(matrix),
                                                row,
                                                zero,
                                                fixed[i],
                                                completion,
                                            )
                                        })?;

                                        completion
                                    } else {
                                        transaction(this, block, transfer.completion(), bytes)?
                                    };

                                    // Both blocks contribute a changing panel. Only contractions with several panels
                                    // also replace the matching panel of the left-hand side input before the next
                                    // issue.
                                    let changing = (transfer.matrix(), windows[i].as_ref().unwrap(), dynamic[i]);
                                    let mut copy = |(matrix, input, address)| {
                                        this.issue_matrix_panel(
                                            block, matrix, input, first_row, offset, address, completion,
                                        )
                                    };

                                    if let Some(matrix) = transfer.fixed() {
                                        let invariant = (matrix, source(matrix), fixed[i]);
                                        for panel in self.copy_order(i).pair(changing, invariant) {
                                            copy(panel)?;
                                        }
                                    } else {
                                        copy(changing)?;
                                    }

                                    if let Some(update) = joint {
                                        issue_update(block, update, completion)?;
                                    }

                                    if self.row_copies().is_some() {
                                        // A local release protects the completion phase. The payload alternates slots,
                                        // so the late publication can still read both.
                                        if let Some(releases) = row_releases {
                                            this.when(block, previous, |body| {
                                                this.wait_cluster_barrier(body, releases[i], alternate)
                                            })?;
                                        } else {
                                            acquire(block, CopyWait::Previous(Completion::Updated(i)))?;
                                        }
                                        stage_rows(block, Some(i))?;
                                    } else if combined(transfer.wait())
                                        || joint.is_some_and(|update| combined(update.wait()))
                                    {
                                        stage_rows(block, None)?;
                                    }
                                }
                                CopyAction::Reduction(signal) => {
                                    let first = append(
                                        block,
                                        arith::cmpi(iteration, start, IntegerComparisonPredicate::Equal, location)?,
                                    )?;
                                    this.when(block, first, |block| {
                                        let matrix = inputs.reduction.panel([2 * fixed_rows, inputs.block_columns()]);
                                        let bytes = this.integer(block, 32, (2 * matrix.bytes()) as u64)?;
                                        let completion = transaction(this, block, signal, bytes)?;
                                        this.issue_matrix_panel(
                                            block,
                                            matrix,
                                            source(matrix),
                                            zero,
                                            column,
                                            right,
                                            completion,
                                        )
                                    })?;
                                }
                                CopyAction::Update(transfer) => {
                                    acquire(block, transfer.wait())?;
                                    let bytes = this.integer(block, 32, transfer.bytes() as u64)?;
                                    let completion = transaction(this, block, transfer.completion(), bytes)?;
                                    issue_update(block, transfer, completion)?;
                                    if combined(transfer.wait()) {
                                        stage_rows(block, None)?;
                                    }
                                }
                            }
                        }
                    }

                    Ok(Vec::new())
                })?;

                // For an empty range the resident sums still hold their initial zeros and no completion is pending.
                let active = append(block, arith::cmpi(count, start, IntegerComparisonPredicate::NotEqual, location)?)?;
                this.when(block, active, |block| {
                    let last = append(block, arith::subi(count, one, location)?)?;
                    let phase = append(block, arith::andi(last, one, location)?)?;
                    for &signal in self.drain() {
                        this.wait_cluster_barrier(block, barriers.completion(signal), phase)?;
                    }

                    for barrier in row_releases.into_iter().flatten() {
                        this.wait_cluster_barrier(block, barrier, phase)?;
                    }

                    if wide {
                        this.when(block, leader, |block| {
                            this.wait_cluster_barrier(block, barriers.completion(SOURCE_RELEASED), phase)
                        })?;
                    }

                    Ok(())
                })?;

                Ok(())
            })?;
        }

        // Only the leader issues products. The first lane of its peer's matrix warp can therefore publish the incoming
        // quadrant and acknowledge the remote read independently of either block's reduction stores.
        if let Some(relay) = relay {
            lowering.when_active(entries.select(block, 32 * roles.relay), relay, |this, block| {
                this.product_iterations(block, count, &[], |this, block, iteration, _| {
                    let phase = append(block, arith::andi(iteration, one, location)?)?;
                    this.wait_cluster_barrier(block, barriers.completion(Completion::Received), phase)?;
                    this.signal_leader(block, &barriers, Completion::Ready)?;
                    this.signal_leader(block, &barriers, SOURCE_RELEASED)?;
                    Ok(Vec::new())
                })?;
                Ok(())
            })?;
        }

        lowering.when_active(entries.select(block, 32 * roles.matrix), issuer, |this, block| {
            // Elect once for the entire loop. The same thread must issue all products and their commits.
            let elected = append(block, nvvm::elect_sync(&[], &[], &[], true, location)?)?;
            this.when_active(block, elected, |this, block| {
                let project = |this: &Lowering<'c, 't>,
                               block: &mut DetachedBlock<'c, 't>,
                               panel: usize,
                               i: usize,
                               phase,
                               complete| {
                    let (inputs, layout) = (dense.unwrap(), layout.as_ref().unwrap());
                    let Projection::Ordinary { fixed: invariant, load } = inputs.projections[i] else { unreachable!() };
                    let load = &copies.loads()[load];
                    let types = [invariant.data_type(), load.matrix().unwrap().data_type()];
                    let columns = inputs.columns(i);
                    let output = this.add_offset(block, tensor, placement.column(projection_columns[i]))?;
                    let halves = layout.halves();
                    let tile = TileLayout::swizzled_matrix(load.output(), 64, columns / halves, false, types[1]);
                    let input = if split { slots(block, phase)?[i] } else { dynamic[i] };
                    for half in 0..halves {
                        this.wait_leader(block, barriers.completion(Completion::Load(panel + half, i)), phase)?;
                        this.tmem_fence(block, Tcgen05FenceKind::After)?;
                        let offset = layout.projection(i, half).start;
                        let left = this.add_offset(block, fixed[i], offset)?;
                        let right = this.add_offset(block, input, offset)?;
                        let right = MatrixInput::new(tile, right);
                        if wide {
                            this.issue_wide_product(block, left, right, output, None)?;
                        } else {
                            this.issue_split_product(block, left, right, output, 128, types, panel + half != 0, false)?;
                        }
                    }
                    this.commit_split_product(block, barriers.completion(complete), 0b11)
                };

                // Prime each advanced projection once. An empty loop has no input transfers to wait for.
                for &issue in self.issues() {
                    let Issue::Project { index, panel, advance: true, complete } = issue else { continue };
                    let active =
                        append(block, arith::cmpi(count, start, IntegerComparisonPredicate::NotEqual, location)?)?;
                    this.when(block, active, |block| project(this, block, panel, index, start, complete))?;
                }

                this.product_iterations(block, count, &[], |this, block, iteration, _| {
                    let phase = append(block, arith::andi(iteration, one, location)?)?;
                    for &issue in self.issues() {
                        match issue {
                            Issue::Wait(CopyWait::Previous(signal)) => {
                                let previous = append(
                                    block,
                                    arith::cmpi(iteration, start, IntegerComparisonPredicate::NotEqual, location)?,
                                )?;
                                this.when(block, previous, |block| {
                                    let alternate = append(block, arith::xori(phase, one, location)?)?;
                                    this.wait_leader(block, barriers.completion(signal), alternate)
                                })?;
                            }
                            Issue::Wait(CopyWait::Current(signal)) => {
                                if wide && signal == Completion::Ready {
                                    this.wait_leader(block, barriers.completion(Completion::Received), phase)?;
                                }
                                this.wait_leader(block, barriers.completion(signal), phase)?
                            }
                            Issue::Project { index, panel, advance: false, complete } => {
                                project(this, block, panel, index, phase, complete)?;
                            }
                            Issue::Project { index, panel, advance: true, complete } => {
                                let next = append(block, arith::addi(iteration, one, location)?)?;
                                let more = append(
                                    block,
                                    arith::cmpi(next, count, IntegerComparisonPredicate::NotEqual, location)?,
                                )?;
                                this.when(block, more, |block| {
                                    let alternate = append(block, arith::xori(phase, one, location)?)?;
                                    project(this, block, panel, index, alternate, complete)
                                })?;
                            }
                            Issue::Encoded { project, copied } => {
                                this.tmem_fence(block, Tcgen05FenceKind::After)?;
                                this.issue_encoded_products(
                                    block,
                                    packed.unwrap(),
                                    packed_base,
                                    tensor,
                                    placement,
                                    barriers.completion(copied),
                                    phase,
                                    project,
                                )?;
                            }
                            Issue::Update { slot } => {
                                let i = 1 - slot;
                                let (inputs, layout) = (dense.unwrap(), layout.as_ref().unwrap());
                                let halves = layout.halves();
                                let data_type = inputs.reduction.data_type();
                                this.tmem_fence(block, Tcgen05FenceKind::After)?;
                                let output = this.add_offset(block, tensor, placement.column(SUM_COLUMNS[i]))?;
                                let load = &copies.loads()[inputs.updates[i]];
                                let types = [data_type, load.matrix().unwrap().data_type()];
                                let tile = TileLayout::swizzled_matrix(
                                    load.output(),
                                    128 / halves,
                                    inputs.block_columns(),
                                    true,
                                    types[1],
                                );
                                let input = if split { slots(block, phase)?[i] } else { updates[slot] };
                                for half in 0..halves {
                                    let [lhs, rhs] = layout.update_inputs(half);
                                    let rhs = this.add_offset(block, input, rhs.start)?;
                                    let rhs = MatrixInput::new(tile, rhs);
                                    if wide {
                                        // The first projection feeds the second sum, and vice versa.
                                        let packed_column =
                                            placement.column(projection_columns[slot] + products.packed_offset());
                                        let lhs = this.add_offset(block, tensor, packed_column)?;
                                        let accumulate = if self.initialize_with_updates() && half == 0 {
                                            let later = arith::cmpi(
                                                iteration,
                                                start,
                                                IntegerComparisonPredicate::NotEqual,
                                                location,
                                            )?;
                                            Accumulate::Runtime(append(block, later)?)
                                        } else {
                                            Accumulate::Constant(true)
                                        };
                                        this.issue_wide_product(block, lhs, rhs, output, Some(accumulate))?;
                                    } else {
                                        let lhs = this.add_offset(block, left[i], lhs.start)?;
                                        this.issue_split_product(block, lhs, rhs, output, columns, types, true, false)?;
                                    }

                                    let completion = if half + 1 < halves {
                                        Completion::Partial(slot)
                                    } else {
                                        Completion::Updated(slot)
                                    };

                                    this.commit_split_product(block, barriers.completion(completion), 0b11)?;
                                }
                            }
                            Issue::Reduce => {
                                if let Some(signal) = self.reduction_copy() {
                                    let first = append(
                                        block,
                                        arith::cmpi(iteration, start, IntegerComparisonPredicate::Equal, location)?,
                                    )?;
                                    this.when(block, first, |block| {
                                        this.wait_leader(block, barriers.completion(signal), start)
                                    })?;
                                }

                                if self.reader_handoff() {
                                    // The following projection occupies the current reduction columns. There is no
                                    // following projection to release on the final visit.
                                    let next = append(block, arith::addi(iteration, one, location)?)?;
                                    let more = append(
                                        block,
                                        arith::cmpi(next, count, IntegerComparisonPredicate::NotEqual, location)?,
                                    )?;
                                    this.when(block, more, |block| {
                                        this.wait_leader(block, barriers.completion(READERS_DONE), phase)
                                    })?;
                                }

                                let inputs = dense.unwrap();
                                let data_type = inputs.reduction.data_type();
                                this.tmem_fence(block, Tcgen05FenceKind::After)?;
                                let layout = TileLayout::swizzled_matrix(
                                    inputs.reduction.input(),
                                    2 * fixed_rows,
                                    inputs.block_columns(),
                                    true,
                                    data_type,
                                );

                                this.issue_split_product(
                                    block,
                                    exchange,
                                    MatrixInput::new(layout, right),
                                    result,
                                    columns,
                                    [data_type; 2],
                                    false,
                                    true,
                                )?;
                            }
                            Issue::Commit { complete } => {
                                this.commit_split_product(block, barriers.completion(complete), 0b11)?;
                            }
                        }
                    }

                    this.tmem_fence(block, Tcgen05FenceKind::Before)?;

                    Ok(Vec::new())
                })?;

                Ok(())
            })
        })?;

        let store_sums = |this: &mut Lowering<'c, 't>, block: &mut DetachedBlock<'c, 't>| {
            // With no visits, the setup join already covers the zero stores. Never wait on an unissued update.
            // Otherwise, the row warps acquire the last generation locally.
            let pending = if self.overlapped_stores() {
                let active = append(block, arith::cmpi(count, start, IntegerComparisonPredicate::NotEqual, location)?)?;
                let last = append(block, arith::subi(count, one, location)?)?;
                let phase = append(block, arith::andi(last, one, location)?)?;
                Some((active, phase))
            } else {
                this.tmem_fence(block, Tcgen05FenceKind::After)?;
                None
            };

            for i in self.stores() {
                if let Some((active, phase)) = pending {
                    let completed = barriers.completion(Completion::Updated(1 - i));
                    this.when(block, active, |block| this.wait_cluster_barrier(block, completed, phase))?;
                    this.tmem_fence(block, Tcgen05FenceKind::After)?;
                }
                let update = &products.updates[i];
                let address = this.add_offset(block, lane, placement.column(SUM_COLUMNS[i]))?;
                match &update.output {
                    SumOutput::Store(output) => {
                        this.store_split_product_output(block, address, rank, first_channel, output, values)?;
                    }
                    SumOutput::Add(output) => {
                        output.emit(this, block, address, rank, fixed, values, &barriers)?;
                    }
                }
            }

            this.tmem_fence(block, Tcgen05FenceKind::Before)
        };

        lowering.when_split_rows(entries.select(block, roles.rows.start), rows, roles.rows.start, |this, block| {
            for (position, initial) in &products.row_inputs {
                let value = this.initialize_split_product_row(block, initial, rank, values)?;
                inputs.push((body.input_ids()[*position], value));
            }

            let projections = projection_columns.map(|column| placement.column(column));
            this.product_iterations(block, count, &[], |this, block, iteration, _| {
                let phase = append(block, arith::andi(iteration, one, location)?)?;
                let index = append(block, arith::index_castui(iteration, index_type, location)?)?;
                let counter = body.input_ids()[copies.counter()];
                let data_type = body.atoms()[counter.index()].r#type().as_array_type().unwrap().data_type();
                let r#type = element_type(this.mlir_context, data_type)?;
                inputs.push((counter, append(block, arith::index_castui(index, r#type, location)?)?));
                for action in self.row_actions() {
                    match action {
                        RowAction::Stage { pack } => {
                            let base = if products.row_copy_bytes != 0 {
                                this.wait_cluster_barrier(block, barriers.completion(Completion::Partial(0)), phase)?;
                                this.row_major_index(block, phase, row_bytes, shared)?
                            } else {
                                shared
                            };
                            let mut offset = products.sources.row_offset();
                            let mut rows = Vec::new();
                            for load in products.sources.row_loads(copies) {
                                let address = this.add_offset(block, base, offset)?;
                                inputs.push((load.output().atom(), address));
                                rows.push((load, address));
                                offset += load.bytes();
                            }
                            if products.row_copy_bytes != 0 {
                                continue;
                            }

                            this.when(block, writers, |block| {
                                if pack {
                                    let scaled = packed.unwrap();
                                    this.pack_changing_inputs(
                                        block,
                                        scaled,
                                        packed_base,
                                        copies,
                                        captures,
                                        index,
                                        true,
                                    )?;
                                    this.fence_async_shared(block)?;
                                }
                                for &(load, address) in &rows {
                                    let source =
                                        this.pipeline_window(block, load, |p| captures[p].as_ref().unwrap(), index)?;
                                    let pointer = this.shared_pointer_at(block, address)?;
                                    this.stage_rows(block, &source, pointer)?;
                                }
                                Ok(())
                            })?;
                            this.join_split_product_rows(block, &barriers, None)?;
                        }
                        RowAction::Acquire(completion) => {
                            this.acquire_split_product(block, &barriers, completion, phase)?;
                        }
                        RowAction::PackUpdates => {
                            this.when(block, writers, |block| {
                                this.pack_changing_inputs(
                                    block,
                                    scaled.unwrap(),
                                    shared,
                                    copies,
                                    captures,
                                    index,
                                    false,
                                )
                            })?;
                        }
                        RowAction::Publish { early } => {
                            this.publish_split_product_rows(
                                block,
                                body,
                                &products.rows,
                                &inputs,
                                lane,
                                projections,
                                rank,
                                left[0],
                                left[1],
                                exchange,
                                early.then_some((iteration, phase)),
                                self.advances_second_projection(),
                                scales,
                                self.fragment_columns(),
                                self.fragment_join(),
                                &barriers,
                            )?;

                            let space = if scaled.is_some() { SharedSpace::Cluster } else { SharedSpace::Cta };
                            this.join_split_product_rows(block, &barriers, Some(space))?;
                            if let Some(releases) = row_releases {
                                this.when(block, row_leader, |body| {
                                    // The fragment loop already released the first completion.
                                    let signal = releases[1];
                                    this.integer_intrinsic(body, "llvm.nvvm.mbarrier.arrive.shared", &[signal], 64)?;
                                    Ok(())
                                })?;
                            }
                        }
                        RowAction::Arrive { signal: Completion::Partial(1), exchange: false }
                            if self.fragment_columns().is_some() =>
                        {
                            // Each warp has already published its own packed stores before writing the outgoing rows.
                        }
                        RowAction::Arrive { signal, exchange: send } => {
                            // With wide rows the matrix warps wait for the exchange.
                            this.when(block, if send { sender } else { row_leader }, |block| {
                                if send {
                                    let bytes = layout.as_ref().unwrap().quadrant(0).len();
                                    let received = barriers.completion(Completion::Received);
                                    this.exchange_rows(block, rank, left[0], exchange, received, bytes, wide)?;
                                    if wide {
                                        return Ok(());
                                    }
                                    this.wait_cluster_barrier(block, received, phase)?;
                                }
                                this.signal_leader(block, &barriers, signal)
                            })?;
                        }
                    }
                }

                Ok(Vec::new())
            })?;

            if self.overlapped_stores() {
                store_sums(this, block)?;
            }

            Ok(())
        })?;

        lowering.when_active(entries.select(block, roles.reductions.start), reductions, |this, block| {
            this.product_iterations(block, count, &[], |this, block, iteration, _| {
                let phase = append(block, arith::andi(iteration, one, location)?)?;
                let index = append(block, arith::index_castui(iteration, index_type, location)?)?;
                let full =
                    this.pipeline_store_window(block, &copies.stores()[0], |i| captures[i].as_ref().unwrap(), index)?;
                let destination = this.window(block, &full, &[zero, first_channel], &[128, columns])?;

                this.acquire_split_product(block, &barriers, Completion::Reduced, phase)?;

                if products.contiguous {
                    this.reduce_fragments(block, &destination, result, rank, reduction_slots, reducer, &barriers)?;
                    return Ok(Vec::new());
                }

                this.reduce_split_product(
                    block,
                    products.reduction,
                    &destination,
                    result,
                    rank,
                    reduction_slots,
                    reducer,
                    self.reduction_steps(),
                    products.sources.paired_reduction(),
                    &barriers,
                )?;

                Ok(Vec::new())
            })?;

            this.wait_split_product_reductions(block, reducer, false, &barriers)
        })?;

        entries.finish(lowering, block)?;

        // The other block can still arrive at the barriers of the leader, which the lighter order does not cover.
        lowering.global_barrier(block)?;

        if !self.overlapped_stores() {
            lowering.when_split_rows(block, rows, roles.rows.start, store_sums)?;
        }

        lowering.when(block, first, |block| {
            for &barrier in barriers.completions() {
                lowering.invalidate_signal(block, barrier)?;
            }

            if let Some(barrier) = barriers.late_rows() {
                lowering.invalidate_signal(block, barrier)?;
            }

            for barrier in row_releases.into_iter().flatten() {
                lowering.invalidate_signal(block, barrier)?;
            }

            Ok(())
        })?;

        lowering.tmem_release_columns(block, tensor, TENSOR_COLUMNS)
    }
}

impl<'c, 't> Lowering<'c, 't> {
    /// Within the row role all window indices, warpgroup numbers and sender elections are relative to its first thread.
    /// The physical warpgroup is aligned, so tensor lane addresses remain valid.
    fn when_split_rows(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        active: KernelValue<'c, 't>,
        start: usize,
        emit: impl FnOnce(&mut Self, &mut DetachedBlock<'c, 't>) -> Result<(), Error>,
    ) -> Result<(), Error> {
        self.when_active(block, active, |this, block| {
            let physical = this.thread;
            if start != 0 {
                let base = this.index(block, start)?;
                this.thread = append(block, arith::subi(physical, base, this.location)?)?;
            }
            let result = emit(this, block);
            this.thread = physical;
            result
        })
    }

    /// Sends one quadrant of this block's transformed rows to the peer.
    ///
    /// Each block computes two quadrants with 64 columns each. The caller has already
    /// stored the diagonal quadrant (i.e., the one whose columns have the same range as the block's rows) in the
    /// local exchange tile. This function copies the other one into the exchange tile of the peer. The copies in both
    /// directions must complete before the reduction reads the tiles, so the caller signals the matrix warp only
    /// afterward. A single thread per block runs the emitted operations.
    ///
    /// # Parameters
    ///
    ///   - `block`: MLIR block that receives the operations.
    ///   - `rank`: Cluster rank of this block as a 32-bit integer.
    ///   - `source`: Shared memory address of this block's source tile, in bytes.
    ///   - `exchange`: Shared memory address of the exchange tile, in bytes. Its offset is equal in both blocks.
    ///   - `received`: Local completion barrier for the incoming quadrant.
    ///   - `bytes`: Size of one quadrant in bytes.
    ///   - `wide`: Whether the shared source holds only the outgoing quadrant.
    #[allow(clippy::too_many_arguments)]
    fn exchange_rows(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        rank: KernelValue<'c, 't>,
        source: KernelValue<'c, 't>,
        exchange: KernelValue<'c, 't>,
        received: KernelValue<'c, 't>,
        bytes: usize,
        wide: bool,
    ) -> Result<(), Error> {
        let location = self.location;
        let one = self.integer(block, 32, 1)?;
        let peer = append(block, arith::xori(rank, one, location)?)?;
        let bytes = self.integer(block, 32, bytes as u64)?;
        let source = if wide { source } else { self.row_major_index(block, peer, bytes, source)? };
        let source = self.shared_pointer_at(block, source)?;
        let destination = self.row_major_index(block, rank, bytes, exchange)?;
        let destination = self.shared_pointer_at(block, destination)?;
        self.send_rows(block, peer, source, destination, received, bytes)
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;

    use pretty_assertions::assert_eq;

    use ryft_kernels::{
        KernelCompilationError, KernelCompiler, KernelCompilerConfiguration, KernelSchedule, KernelSetting,
    };
    use ryft_mlir::{Context, Operation};

    use crate::kernels::gpu::lowering::dual::tests::{
        cluster_options, project_definition, project_rows_definition, target,
    };
    use crate::kernels::gpu::lowering::tests::{integer_constant, producer};
    use crate::kernels::gpu::scheduling::explicit::{RowPublication, Schedule};
    use crate::kernels::gpu::scheduling::placement::SplitProductPlacement;
    use crate::kernels::gpu::scheduling::split_products::SplitProductStep::{
        Acquire, ClearSums, Copy, InitializeBarriers, Read, Reduce, Release, StageMatrices, StageRows, StoreSum,
    };
    use crate::kernels::gpu::scheduling::split_products::{ProjectionCopyOrder, SPLIT_PRODUCT_THREADS};
    use crate::kernels::gpu::scheduling::work::LoopWork;
    use crate::kernels::gpu::scheduling::{LoopSchedule, MatrixIssuer, MatrixOrder, WarpPhase};
    use crate::kernels::gpu::tests::{named_operations, operations};
    use crate::kernels::gpu::{Compiler, Options};

    use super::*;

    #[test]
    fn test_dual_products_apply_split_product_schedule_roles() {
        let definition = project_definition::<128>();
        let kernel = definition.verify().unwrap();
        let work = LoopWork::new(&kernel).unwrap();
        let step = work.entry().only_loop().unwrap();
        let body = step.body();
        let plan = Schedule::split_products(&step, RowPublication::Together, SplitProductPlacement::default()).unwrap();
        let order = SplitProductOrder::from_products(
            &plan,
            &step,
            [&body.product(0).unwrap(), &body.product(1).unwrap()],
            [&body.update(0).unwrap().product(), &body.update(1).unwrap().product()],
        )
        .unwrap();
        let target = target();
        let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(2).unwrap());
        let options = |steps: &[SplitProductStep]| {
            let order = SplitProductOrder::new(&step, steps).unwrap();
            let plan = plan.clone().with_split_product_order(order).unwrap();
            cluster_options(SPLIT_PRODUCT_THREADS).with_loop_schedule(LoopSchedule::Explicit(plan))
        };
        let position = |action| order.steps().iter().position(|&step| step == action).unwrap();
        let key = |steps| {
            let options = options(steps);
            let report = Compiler.report(&kernel, &target, &options, &schedule);
            report.require_applied("split_product_protocol").unwrap();
            Compiler.code_generation_key(&target, &options, &report).unwrap()
        };

        // Clear the sums before barrier initialization and reduce the second pair of slabs before the first.
        // Each pair writes one group in each half of the destination. The column coordinates count groups of 32.
        let mut steps = order.steps().to_vec();
        steps.swap(position(ClearSums), position(InitializeBarriers));
        steps.swap(position(StageRows), position(Acquire(Completion::Projected(1))));
        steps.swap(position(Reduce(0)), position(Reduce(32)));
        steps.swap(position(StoreSum(0)), position(StoreSum(1)));
        assert_ne!(key(&steps), key(order.steps()));

        let context = Context::new();
        let module = Compiler.module(&context, &kernel, &target, &options(&steps), &schedule).unwrap();
        let mut groups = Vec::new();
        for operation in operations(&module) {
            if operation.name().as_str() == Ok("llvm.call_intrinsic")
                && operation.string_attribute("intrin").unwrap().string().as_str()
                    == Ok("llvm.nvvm.cp.async.bulk.tensor.reduce.tile.3d")
            {
                let group = producer(operation.operand_value(4).unwrap());
                groups.push(if group.name().as_str() == Ok("arith.addi") {
                    integer_constant(group.operand_value(1).unwrap())
                } else {
                    0
                });
            }
        }
        assert_eq!(groups, [1, 3, 0, 2]);

        let load = Completion::Load(0, 0);
        for (original, replacement, reason) in [
            (
                StageMatrices,
                ClearSums,
                "each required split-product setup step must occur exactly once before the join",
            ),
            (
                Copy { complete: load, wait: CopyWait::Previous(Completion::Updated(0)) },
                Copy { complete: load, wait: CopyWait::Current(Completion::Updated(0)) },
                "each copy must wait for the reader of its destination slot",
            ),
            (Release, Read(0), "the split-product steps do not match the required role boundaries and handoffs"),
            (Reduce(0), Reduce(32), "each read must supply both slab pairs exactly once"),
            (StoreSum(1), StoreSum(0), "a split-product order must store each running sum exactly once"),
        ] {
            let mut steps = order.steps().to_vec();
            steps[position(original)] = replacement;
            let error = Compiler.admit(&kernel, &target, &options(&steps), &schedule).unwrap_err();
            let KernelCompilationError::Unsupported { location: Some(location), requested, .. } = error else {
                panic!()
            };
            assert_eq!(location.instruction(), step.instruction());
            assert_eq!(requested, format!("cannot apply `Products(SplitProducts)` ({reason})"));
        }
    }

    #[test]
    fn test_schedule_with_warp_program() {
        let definition = project_definition::<128>();
        let kernel = definition.verify().unwrap();
        let work = LoopWork::new(&kernel).unwrap();
        let step = work.entry().only_loop().unwrap();
        let body = step.body();
        let projections = [&body.product(0).unwrap(), &body.product(1).unwrap()];
        let updates = [&body.update(0).unwrap().product(), &body.update(1).unwrap().product()];
        let plan = Schedule::split_products(&step, RowPublication::Together, SplitProductPlacement::default()).unwrap();
        let target = target();
        let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(2).unwrap());
        let copies = WarpPhase::Iteration(WarpRole::Copy);
        let options = |order: [usize; 4]| {
            let plan = plan
                .clone()
                .with_warp_program(&step, projections, updates, |program| {
                    let original = program.actions(copies)?;
                    let actions = order.map(|i| original[i]);
                    program.set(copies, &actions)?;
                    let drain = WarpPhase::Drain(WarpRole::Copy);
                    let mut waits = program.actions(drain)?.to_vec();
                    waits.reverse();
                    program.set(drain, &waits)
                })
                .unwrap();
            cluster_options(SPLIT_PRODUCT_THREADS).with_loop_schedule(plan)
        };

        // Transfer the first update as soon as the first projection releases its slot. The second projection can wait
        // until afterwards. Inspect the actual tensor descriptors.
        let context = Context::new();
        let descriptors = |options: &Options| {
            let module = Compiler.module(&context, &kernel, &target, options, &schedule).unwrap();
            named_operations::<7>(&module, "nvvm.cp.async.bulk.tensor.shared.cluster.global").map(|op| {
                let descriptor = producer(op.operand_value(1).unwrap());
                descriptor.dense_integer_32_array_attribute_usize_value("rawConstantIndices", 0).unwrap()
            })
        };
        let normal = options([0, 1, 2, 3]);
        let interleaved = options([0, 2, 1, 3]);
        let mut expected = descriptors(&normal);
        assert_ne!(expected[4], expected[5]);
        expected.swap(4, 5);
        assert_eq!(descriptors(&interleaved), expected);
        let key = |options: &Options| {
            let report = Compiler.report(&kernel, &target, options, &schedule);
            report.require_applied("split_product_protocol").unwrap();
            Compiler.code_generation_key(&target, options, &report).unwrap()
        };
        assert_ne!(key(&normal), key(&interleaved));

        // Moving the same update ahead of its own projection creates a real dependency cycle.
        let cyclic = options([2, 0, 1, 3]);
        let error = Compiler.admit(&kernel, &target, &cyclic, &schedule).unwrap_err();
        assert!(error.to_string().contains("cyclic wait"), "{error}");
        let result = plan.with_warp_program(&step, projections, updates, |program| {
            assert!(program.actions(WarpPhase::Iteration(WarpRole::Reserve)).is_err());
            assert!(program.set(copies, &[StageRows]).is_err());
            assert!(program.set(WarpPhase::Drain(WarpRole::Copy), &[]).is_err());
            let first = program.actions(copies)?[0];
            program.set(copies, &[first, first])
        });
        assert!(matches!(result, Err(Error::Invalid { message }) if message.contains("repeated")));
    }

    #[test]
    fn test_dual_products_apply_split_product_schedule_copies() {
        let definition = project_definition::<512>();
        let kernel = definition.verify().unwrap();
        let work = LoopWork::new(&kernel).unwrap();
        let step = work.entry().only_loop().unwrap();
        let plan = Schedule::split_products(&step, RowPublication::Together, SplitProductPlacement::default()).unwrap();
        let target = target();
        let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(2).unwrap());
        let options = cluster_options(SPLIT_PRODUCT_THREADS);
        let original = Compiler.report(&kernel, &target, &options, &schedule);
        let key = Compiler.code_generation_key(&target, &options, &original).unwrap();
        let body = step.body();
        let library = SplitProductOrder::from_products(
            &plan,
            &step,
            [&body.product(0).unwrap(), &body.product(1).unwrap()],
            [&body.update(0).unwrap().product(), &body.update(1).unwrap().product()],
        )
        .unwrap();

        // Move each transaction together with the wait for its slot. All other steps keep their positions.
        let order = |signals: [Completion; 6]| {
            let transaction = |signal| {
                let copy = |step: &&SplitProductStep| matches!(step, Copy { complete, .. } if *complete == signal);
                *library.steps().iter().find(copy).unwrap()
            };
            let mut signals = signals.into_iter();
            let steps = library.steps().iter().map(|&step| match step {
                Copy { .. } => transaction(signals.next().unwrap()),
                step => step,
            });
            let order = SplitProductOrder::new(&step, &steps.collect::<Vec<_>>()).unwrap();
            options.clone().with_loop_schedule(plan.clone().with_split_product_order(order).unwrap())
        };
        let loads = [
            Completion::Load(0, 0),
            Completion::Load(0, 1),
            Completion::Load(1, 0),
            Completion::Load(1, 1),
            Completion::Staged(0),
            Completion::Staged(1),
        ];
        assert_eq!(Compiler.report(&kernel, &target, &order(loads), &schedule), original);

        // Start the second projection first in each panel and stage the updates in reverse order. Each
        // transaction still reads the same pair of tensor maps. The matrix issue order stays unchanged.
        let mut reversed = loads;
        for pair in reversed.as_chunks_mut::<2>().0 {
            pair.reverse();
        }
        let reversed = order(reversed);
        let report = Compiler.report(&kernel, &target, &reversed, &schedule);
        report.require_applied("split_product_protocol").unwrap();
        assert_ne!(Compiler.code_generation_key(&target, &reversed, &report).unwrap(), key);
        let context = Context::new();
        let module = Compiler.module(&context, &kernel, &target, &reversed, &schedule).unwrap();
        let transfers = named_operations::<11>(&module, "nvvm.cp.async.bulk.tensor.shared.cluster.global");
        let sources = transfers.map(|operation| {
            let descriptor = producer(operation.operand_value(1).unwrap());
            descriptor.dense_integer_32_array_attribute_usize_value("rawConstantIndices", 0).unwrap() / 128
        });
        assert_eq!(sources, [4, 3, 1, 2, 0, 3, 1, 2, 0, 5, 6]);

        let mut repeated = loads;
        repeated[5] = repeated[4];
        let error = Compiler.admit(&kernel, &target, &order(repeated), &schedule).unwrap_err();
        let KernelCompilationError::Unsupported { location: Some(location), requested, .. } = error else { panic!() };
        assert_eq!(location.instruction(), step.instruction());
        assert_eq!(
            requested,
            "cannot apply `Products(SplitProducts)` (the copy order must contain every projection and update \
             transaction exactly once)",
        );

        // The second panel waits for the first product to release its slot. Staging this panel before the first
        // would leave the matrix and copy warps waiting for each other.
        let mut cyclic = loads;
        cyclic.swap(0, 2);
        let error = Compiler.admit(&kernel, &target, &order(cyclic), &schedule).unwrap_err();
        let KernelCompilationError::Compiler(Error::Instruction { location, source }) = error else { panic!() };
        assert_eq!(location.instruction(), step.instruction());
        let expected = "split-product loop has a cyclic wait in `Copy(0)` at generation 0";
        assert!(matches!(*source, Error::Invalid { message } if message == expected));
    }

    #[test]
    fn test_dual_products_apply_split_product_schedule_reversed_copies() {
        let definition = project_definition::<128>();
        let kernel = definition.verify().unwrap();
        let work = LoopWork::new(&kernel).unwrap();
        let step = work.entry().only_loop().unwrap();
        let body = step.body();
        let plan = Schedule::split_products(&step, RowPublication::Early, SplitProductPlacement::default()).unwrap();
        let projections = [&body.product(0).unwrap(), &body.product(1).unwrap()];
        let updates = [&body.update(0).unwrap().product(), &body.update(1).unwrap().product()];
        let order = SplitProductOrder::from_products(&plan, &step, projections, updates).unwrap();

        // Copying the second input first holds up both loads until the second update releases its slot.
        let mut steps = order.steps().to_vec();
        let first = steps.iter().position(|step| matches!(step, Copy { .. })).unwrap();
        steps.swap(first, first + 1);
        let reversed = SplitProductOrder::new(&step, &steps).unwrap();
        let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(2).unwrap());
        for order in [order, reversed] {
            let plan = plan.clone().with_split_product_order(order).unwrap();
            let matrices = MatrixOrder::from_products(&plan, &step, projections, updates).unwrap();
            for plan in [plan.clone(), plan.with_matrix_order(matrices).unwrap()] {
                let options = cluster_options(SPLIT_PRODUCT_THREADS).with_loop_schedule(LoopSchedule::Explicit(plan));
                Compiler.admit(&kernel, &target(), &options, &schedule).unwrap();
            }
        }
    }

    #[test]
    fn test_dual_products_apply_split_product_schedule_projection_copies() {
        let definition = project_definition::<512>();
        let kernel = definition.verify().unwrap();
        let work = LoopWork::new(&kernel).unwrap();
        let step = work.entry().only_loop().unwrap();
        let first = step.body().product(0).unwrap();
        let plan = Schedule::split_products(&step, RowPublication::Together, SplitProductPlacement::default()).unwrap();
        let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(2).unwrap());
        let target = target();
        let options = cluster_options(SPLIT_PRODUCT_THREADS);
        let report = Compiler.report(&kernel, &target, &options, &schedule);
        let key = Compiler.code_generation_key(&target, &options, &report).unwrap();

        let default = plan.clone().with_projection_copy_order(&first, ProjectionCopyOrder::ChangingFirst).unwrap();
        let default = options.clone().with_loop_schedule(LoopSchedule::Explicit(default));
        assert_eq!(Compiler.report(&kernel, &target, &default, &schedule), report);

        let plan = plan.with_projection_copy_order(&first, ProjectionCopyOrder::InvariantFirst).unwrap();
        let options = options.with_loop_schedule(LoopSchedule::Explicit(plan));
        let report = Compiler.report(&kernel, &target, &options, &schedule);
        report.require_applied("split_product_protocol").unwrap();
        assert_ne!(Compiler.code_generation_key(&target, &options, &report).unwrap(), key);

        // The tensor maps of both invariant inputs precede the changing inputs. Only the first projection
        // reverses its copies in both panels. Each pair still credits one completion barrier.
        let context = Context::new();
        let module = Compiler.module(&context, &kernel, &target, &options, &schedule).unwrap();
        let transfers = named_operations::<11>(&module, "nvvm.cp.async.bulk.tensor.shared.cluster.global");
        let sources = transfers.map(|operation| {
            let descriptor = producer(operation.operand_value(1).unwrap());
            descriptor.dense_integer_32_array_attribute_usize_value("rawConstantIndices", 0).unwrap() / 128
        });
        assert_eq!(sources, [4, 0, 2, 3, 1, 0, 2, 3, 1, 6, 5]);
        for [left, right] in transfers[1..9].as_chunks::<2>().0 {
            assert_eq!(left.operand_value(5).unwrap(), right.operand_value(5).unwrap());
        }
    }

    #[test]
    fn test_dual_products_apply_split_product_schedule_projection_copies_split() {
        let definition = project_definition::<256>();
        let kernel = definition.verify().unwrap();
        let work = LoopWork::new(&kernel).unwrap();
        let step = work.entry().only_loop().unwrap();
        let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(2).unwrap());
        for (index, reason) in [
            (0, "a projection copy order requires two inputs staged together in each panel"),
            (2, "a projection copy order requires a projection"),
        ] {
            let product = step.body().product(index).unwrap();
            let plan =
                Schedule::split_products(&step, RowPublication::Together, SplitProductPlacement::default()).unwrap();
            let plan = plan.with_projection_copy_order(&product, ProjectionCopyOrder::InvariantFirst).unwrap();
            let options = cluster_options(SPLIT_PRODUCT_THREADS).with_loop_schedule(LoopSchedule::Explicit(plan));
            let error = Compiler.admit(&kernel, &target(), &options, &schedule).unwrap_err();
            let KernelCompilationError::Unsupported { location: Some(location), requested, .. } = error else {
                panic!()
            };
            assert_eq!(location.instruction(), product.instruction());
            assert_eq!(requested, format!("cannot apply `Products(SplitProducts)` ({reason})"));
        }
    }

    #[test]
    fn test_dual_products_apply_split_product_schedule_matrices() {
        let definition = project_definition::<512>();
        let kernel = definition.verify().unwrap();
        let work = LoopWork::new(&kernel).unwrap();
        let step = work.entry().only_loop().unwrap();
        let body = step.body();
        let [first, second] = [0, 1].map(|index| body.product(index).unwrap());
        let updates = [0, 1].map(|index| body.update(index).unwrap().product());
        let reduction = body.only_reduction().unwrap().product().unwrap();
        let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(2).unwrap());
        let options = |project: &dyn Fn(&mut MatrixIssuer<'_>) -> Result<(), Error>| {
            let order = MatrixOrder::new(&step, |issuer| {
                project(issuer)?;
                issuer.wait(Completion::Ready)?;
                issuer.wait(Completion::Staged(0))?;
                issuer.product(&updates[1], 0)?;
                issuer.wait(Completion::Staged(1))?;
                issuer.product(&updates[0], 0)?;
                issuer.wait_previous(Completion::Released)?;
                issuer.product(&reduction, 0)?;
                issuer.commit(Completion::Reduced)
            })
            .unwrap();
            let plan =
                Schedule::split_products(&step, RowPublication::Together, SplitProductPlacement::default()).unwrap();
            let plan = plan.with_matrix_order(order).unwrap();
            cluster_options(SPLIT_PRODUCT_THREADS).with_loop_schedule(LoopSchedule::Explicit(plan))
        };
        let panels = options(&|issuer| {
            for panel in 0..2 {
                issuer.product(&first, panel)?;
                issuer.product(&second, panel)?;
            }
            Ok(())
        });
        Compiler.admit(&kernel, &target(), &panels, &schedule).unwrap();

        // The first panel initializes the output that the second one accumulates into. An update has a single panel,
        // and only a projection with one panel can advance.
        let late = options(&|issuer| {
            issuer.product(&first, 1)?;
            issuer.product(&second, 0)
        });
        let unavailable = options(&|issuer| {
            issuer.product(&updates[1], 1)?;
            issuer.product(&first, 0)?;
            issuer.product(&second, 0)
        });
        let advanced = options(&|issuer| {
            issuer.advance(&first)?;
            issuer.product(&second, 0)
        });
        for (options, product, reason) in [
            (late, &first, "requires the earlier panel of the same projection first"),
            (unavailable, &updates[1], "requires an available panel"),
            (advanced, &first, "cannot advance this product into the next iteration"),
        ] {
            let error = Compiler.admit(&kernel, &target(), &options, &schedule).unwrap_err();
            let KernelCompilationError::Unsupported { location: Some(location), requested, .. } = error else {
                panic!()
            };
            assert_eq!(location.instruction(), product.instruction());
            assert_eq!(requested, format!("cannot apply `Products(SplitProducts)` ({reason})"));
        }
    }

    #[test]
    fn test_dual_products_apply_split_product_schedule_wide_matrices() {
        let definition = project_rows_definition::<256, 128>();
        let kernel = definition.verify().unwrap();
        let work = LoopWork::new(&kernel).unwrap();
        let step = work.entry().only_loop().unwrap();
        let body = step.body();
        let plan = Schedule::split_products(&step, RowPublication::Early, SplitProductPlacement::default()).unwrap();
        let projections = [&body.product(0).unwrap(), &body.product(1).unwrap()];
        let updates = [&body.update(0).unwrap().product(), &body.update(1).unwrap().product()];
        let reduction = body.only_reduction().unwrap().product().unwrap();
        let default = MatrixOrder::from_products(&plan, &step, projections, updates).unwrap();
        let order = |late: bool| {
            MatrixOrder::new(&step, |issuer| {
                issuer.product(projections[1], 0)?;
                if !late {
                    issuer.wait_previous(Completion::Released)?;
                }
                issuer.product(projections[0], 0)?;
                if late {
                    issuer.wait_previous(Completion::Released)?;
                }
                issuer.wait(Completion::Staged(0))?;
                issuer.wait(Completion::Transformed)?;
                issuer.product(updates[1], 0)?;
                issuer.wait(Completion::Staged(1))?;
                issuer.wait(Completion::Partial(1))?;
                issuer.product(updates[0], 0)?;
                issuer.wait(Completion::Ready)?;
                issuer.product(&reduction, 0)?;
                issuer.commit(Completion::Reduced)
            })
            .unwrap()
        };
        let options = |order| {
            cluster_options(SPLIT_PRODUCT_THREADS).with_loop_schedule(plan.clone().with_matrix_order(order).unwrap())
        };
        let schedule = KernelSchedule::new();

        // Only the projection issued after the wait can overwrite the previous reduction.
        for (order, column) in [(default, 448), (order(false), 320)] {
            let report = Compiler.report(&kernel, &target(), &options(order), &schedule);
            report.require_applied("split_product_protocol").unwrap();
            let KernelSetting::Applied(layout) = &report.settings()["product_placement"] else { panic!() };
            assert!(layout.contains(&format!("reduction at {column},")));
        }

        let error = Compiler.admit(&kernel, &target(), &options(order(true)), &schedule).unwrap_err();
        let KernelCompilationError::Compiler(Error::Instruction { location, source }) = error else { panic!() };
        assert_eq!(location.instruction(), step.instruction());
        let expected = "split-product loop has unordered `Matrix` and `Matrix` accesses to block 0 tensor columns \
             `256..384` at generations 1 and 0";
        assert!(matches!(*source, Error::Invalid { message } if message == expected));
    }

    #[test]
    fn test_protocol_emit_matrix_warp() {
        let definition = project_definition::<256>();
        let kernel = definition.verify().unwrap();
        let work = LoopWork::new(&kernel).unwrap();
        let step = work.entry().only_loop().unwrap();
        let placement = SplitProductPlacement::new(|pins| pins.matrix_warp(12)).unwrap();
        let plan = Schedule::split_products(&step, RowPublication::Early, placement).unwrap();
        let options = cluster_options(SPLIT_PRODUCT_THREADS).with_loop_schedule(LoopSchedule::Explicit(plan));
        let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(2).unwrap());
        let context = Context::new();
        let module = Compiler.module(&context, &kernel, &target(), &options, &schedule).unwrap();

        // Electing one thread per warp requires both bounds. Otherwise the copy warp elects a second issuer.
        let [election] = named_operations(&module, "nvvm.elect.sync");
        let guard = election.parent_operation().unwrap().unwrap();
        let issuer = producer(guard.operand_value(0).unwrap());
        assert_eq!(issuer.name().as_str(), Ok("arith.andi"));
        let leader = producer(issuer.operand_value(0).unwrap());
        assert_eq!(
            leader.integer_attribute("predicate").unwrap().signless_value(),
            IntegerComparisonPredicate::Equal as i64
        );
        assert_eq!(integer_constant(leader.operand_value(1).unwrap()), 0);
        let warp = producer(issuer.operand_value(1).unwrap());
        assert_eq!(warp.name().as_str(), Ok("arith.andi"));
        let lower = producer(warp.operand_value(0).unwrap());
        let upper = producer(warp.operand_value(1).unwrap());

        // The first three transfers precede the loop. The rest run on the first thread of the other warp
        // in both blocks.
        let transfers = named_operations::<9>(&module, "nvvm.cp.async.bulk.tensor.shared.cluster.global");
        let copies = transfers[3].parent_operation().unwrap().unwrap();
        let guard = copies.parent_operation().unwrap().unwrap();
        let loader = producer(guard.operand_value(0).unwrap());
        for (comparison, predicate, bound) in [
            (lower, IntegerComparisonPredicate::UnsignedGreaterThanOrEqual, 384),
            (upper, IntegerComparisonPredicate::UnsignedLessThan, 416),
            (loader, IntegerComparisonPredicate::Equal, 416),
        ] {
            assert_eq!(comparison.operand_value(0).unwrap(), lower.operand_value(0).unwrap());
            assert_eq!(comparison.integer_attribute("predicate").unwrap().signless_value(), predicate as i64);
            assert_eq!(integer_constant(comparison.operand_value(1).unwrap()), bound);
        }
    }
}
