//! Checks the split-product schedule before any MLIR construction.
//!
//! One vertex is an action of a role or an asynchronous completion. Edges follow program order within a role, from
//! each issue to its completion and from all arrivals of one generation to each of its waits. The order in which the
//! verifier visits the roles contributes no edges. A read or write lasts from issue through completion. Two conflicting
//! accesses must have a path from the end of one to the start of the other.
//!
//! ```text
//!  copy warp 0 ──▶ transfer ──┐
//!                             ├──▶ leader wait ──▶ issue ──▶ commit ──▶ …
//!  copy warp 1 ──▶ transfer ──┘                      │          │
//!                                                    ▼          ▼
//!                                               completion ──▶ arrival ──▶ row wait
//! ```
//!
//! Each projection belongs to the iteration that consumes it, even if the issuer starts it one iteration earlier.
//! Extending a run preserves the order of the existing issues. The first projection can start between the updates
//! and the second between the last update and the reduction. Final drains only add sinks. The reachability relation
//! on the last two iterations therefore suffices to check the next extension. These iterations cover both permutations
//! of the split slots. [`Protocol::validate`] stops only at the bound or when the relation repeats with the same slot
//! permutation. A first-visit copy initializes an invariant slot once. Its acquisition precedes every later use in
//! matrix issue order. Stores reuse that slot after the final rendezvous or once each block has acquired the final
//! update and all uses of the slot have completed.

use std::collections::VecDeque;
use std::mem::replace;
use std::ops::Range;

use ryft_core::DataType;

use crate::kernels::gpu::Error;
use crate::kernels::gpu::lowering::dual::contiguous::{BYTES, GROUPS, SLOTS};
use crate::kernels::gpu::lowering::dual::scaled::ScaledSources;
use crate::kernels::gpu::lowering::dual::split_products::Protocol;
use crate::kernels::gpu::lowering::dual::{DualProducts, Projection, Sources, SumOutput, TILE_BYTES};
use crate::kernels::gpu::lowering::memory::Reduction;
use crate::kernels::gpu::lowering::scaled::Tile;
use crate::kernels::gpu::lowering::tmem::scale_width;
use crate::kernels::gpu::scheduling::placement::{
    Completion, GROUP_COLUMNS, PROJECTION_COLUMNS, REDUCTION_COLUMN, SIGNALS, SUM_COLUMNS, TENSOR_COLUMNS,
};
use crate::kernels::gpu::scheduling::split_products::{
    CopyAction, CopyWait, FragmentJoin, Issue, Layout, READERS_DONE, REDUCTION_SLAB, ROW_THREADS, SOURCE_RELEASED,
    SplitProductStep,
};
use crate::kernels::gpu::synchronization::{MAXIMUM_EVENTS, SynchronizationError};

/// The second row transfer has a private completion after the ordinary, permutable barriers.
const SECOND_ROW: usize = SIGNALS;

impl Protocol {
    /// Checks that the roles of both blocks cannot race, deadlock or leave work pending for any trip count of the loop.
    ///
    /// Each exit is checked before it serves as the starting point of the next iteration. Every active barrier advances
    /// exactly once per iteration. No obligation crosses a boundary except a wait on the preceding generation or a
    /// lookahead of one iteration. Thus, an equal boundary with equal parity has the same successors and drains.
    ///
    /// # Parameters
    ///
    ///   - `products`: Plan of the loop, which supplies the storage and the physical locations of this protocol.
    ///   - `bound`: Largest number of iterations. The check stops earlier once the boundaries repeat.
    ///   - `verify`: Whether to check the dependencies. A kernel can opt out of this proof, but its transactions must
    ///     still have valid sizes because the lowering uses them to credit the completion barriers.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Synchronization`] if a transaction has an unsupported size or if the check exceeds
    /// [`MAXIMUM_EVENTS`], and [`Error::Invalid`] with the first violation if the dependencies are not safe.
    pub(crate) fn validate(&self, products: &DualProducts, bound: usize, verify: bool) -> Result<(), Error> {
        for transfer in self.projections().iter().chain(self.updates()) {
            let bytes = 2 * (transfer.matrix().bytes() + transfer.fixed().map_or(0, |matrix| matrix.bytes()));
            if bytes != transfer.bytes()
                || !bytes.is_multiple_of(16)
                || bytes >= 1 << 20
                || self.split() && bytes != TILE_BYTES
            {
                return Err(SynchronizationError::Copy {
                    instruction: products.id,
                    reason: "requires matching transaction bytes from both copy warps",
                }
                .into());
            }
        }

        if self.initialize_with_updates() {
            let full = matches!(&products.sources, Sources::SplitProducts(inputs)
                if inputs.wide() && inputs.layout().halves() == 1 && inputs.reduction.shape() == [256, 128]
                    && inputs.reduction.data_type() == DataType::BF16);
            if !verify
                || !full
                || products.channels != GROUP_COLUMNS
                || !products.updates.iter().all(|update| update.initial.is_zero())
                || self.updates().len() != 2
                || self
                    .updates()
                    .iter()
                    .any(|update| update.matrix().data_type() != DataType::BF16 || update.matrix().shape() != [128, 64])
                || !self.setup().contains(&SplitProductStep::ClearSums)
            {
                return Err(Error::Invalid {
                    message: "initializing sums with updates requires verified, full 256-by-128 \
                              BF16 products and zero initial sums"
                        .into(),
                });
            }
        }

        if self.overlapped_stores() {
            let dense = matches!(&products.sources, Sources::SplitProducts(inputs)
                if inputs.wide() && inputs.projections.iter().all(|source|
                    matches!(source, Projection::Ordinary { fixed, .. } if fixed.data_type() == DataType::BF16)));
            let updates = self.issues().iter().filter_map(|issue| match issue {
                Issue::Update { slot } => Some(*slot),
                _ => None,
            });
            if !verify
                || !self.initialize_with_updates()
                || !dense
                || !updates.eq([0, 1])
                || products.roles().rows.len() != ROW_THREADS.len()
                || self.stores() != [1, 0]
                || !products.updates.iter().all(|update| matches!(update.output, SumOutput::Add(_)))
            {
                return Err(Error::Invalid {
                    message: "overlapped stores require verified dense BF16 products, initialization by updates \
                              and two additions in order [1, 0]"
                        .into(),
                });
            }
        }

        if self.grouped_copies() {
            if !verify {
                return Err(Error::Invalid { message: "copy transactions require dependency verification".into() });
            }
            self.validate_transactions(products)?;
        }

        if self.row_releases() && (!verify || self.row_copies().is_none()) {
            return Err(Error::Invalid { message: "row releases require verified independent row copies".into() });
        }
        if let Some(indices) = self.row_copies() {
            let mut rows = products.sources.row_loads(&products.copies);
            let paired = match (rows.next(), rows.next(), rows.next()) {
                (Some(a), Some(b), None) => {
                    let valid = |bytes: usize| bytes != 0 && bytes < 1 << 20 && bytes.is_multiple_of(16);
                    valid(a.bytes()) && valid(b.bytes()) && a.bytes() + b.bytes() == products.row_copy_bytes
                }
                _ => false,
            };
            let wide = matches!(&products.sources, Sources::SplitProducts(inputs)
                if inputs.wide() && inputs.projections.iter().all(|source|
                    matches!(source, Projection::Ordinary { fixed, .. } if fixed.data_type() == DataType::BF16)));
            if !paired
                || !matches!(indices, [0, 1] | [1, 0])
                || !wide
                || self.fragment_columns().is_none()
                || self.signal_count() != SIGNALS + 1 + 2 * usize::from(self.row_releases())
            {
                return Err(Error::Invalid {
                    message: "independent row copies require two staged inputs and fragmented 256-row BF16 products"
                        .into(),
                });
            }
        }

        if self.release_by_warp() && self.fragment_columns().is_none() {
            return Err(Error::Invalid { message: "a projection read release requires row fragments".into() });
        }
        if let Some(width) = self.fragment_columns() {
            if !verify {
                return Err(Error::Invalid { message: "row fragments require dependency verification".into() });
            }
            let threads = products.roles().rows.len();
            let readers = if self.release_by_warp() { 2 * (threads / 32) } else { 2 };
            if self.arrivals()[READERS_DONE.index()] != readers {
                return Err(Error::Invalid {
                    message: format!("expected {readers} arrivals from the first projection's readers"),
                });
            }
            if width != 32
                || threads != ROW_THREADS.len()
                || self.arrivals()[Completion::Partial(1).index()] != 2 * (threads / 32)
                || !self.publishes_early()
                || !self.reader_handoff()
                || !self.advances_second_projection()
            {
                return Err(Error::Invalid {
                    message: "row fragments require both advances, early publication and one arrival per row warp"
                        .into(),
                });
            }
        }

        if let Some(index) = products.placement.shared_projection() {
            if !verify {
                return Err(Error::Invalid {
                    message: "shared reduction placement requires dependency verification".into(),
                });
            }
            let required = self.reduction_projection();
            if required != index {
                return Err(Error::Invalid {
                    message: format!(
                        "matrix order requires reduction storage in projection {required}, requested {index}"
                    ),
                });
            }
        }

        if !verify {
            return Ok(());
        }

        // With first-visit initialization the empty path alone executes the clear. Check it separately, then check the
        // emitted loop body even when the bound is zero.
        let mut previous = [None, None];
        let mut work = 0;
        let first = usize::from(!self.initialize_with_updates());
        for count in first..=bound.max(1) {
            let graph = self.graph(products, count);
            work += graph.nodes.len();
            if work > MAXIMUM_EVENTS {
                return Err(SynchronizationError::Limit { resource: "event", maximum: MAXIMUM_EVENTS }.into());
            }

            let summarize = count >= 3 && count < bound;
            let boundary = graph.validate(self, products, summarize)?;
            if summarize {
                let last = &mut previous[count % 2];
                if last.as_ref() == Some(&boundary) {
                    break;
                }
                *last = Some(boundary);
            }
        }

        Ok(())
    }

    /// Whether a resident panel or an update has moved into a transaction on the copy warp.
    fn grouped_copies(&self) -> bool {
        self.reduction_copy().is_some() || (0..2).any(|i| self.first_copy(i) || self.joint_update(i).is_some())
    }

    /// Each projection transaction must fit both on the first visit and on subsequent visits. Its resident input covers
    /// half the source rows, the reduction input half the source columns.
    fn validate_transactions(&self, products: &DualProducts) -> Result<(), Error> {
        let invalid = || SynchronizationError::Copy {
            instruction: products.id,
            reason: "requires complete, aligned split-product transactions from both copy warps",
        };
        let Sources::SplitProducts(inputs) = &products.sources else { return Err(invalid().into()) };
        let layout = inputs.layout();
        if !layout.wide() || !self.reader_handoff() || self.projections().len() != 2 {
            return Err(invalid().into());
        }
        let valid = |bytes: usize| bytes != 0 && bytes < 1 << 20 && bytes.is_multiple_of(16);
        for transfer in self.projections() {
            let i = transfer.index();
            let Projection::Ordinary { fixed, .. } = inputs.projections[i] else { return Err(invalid().into()) };
            let mut bytes = transfer.bytes();
            if bytes != 2 * layout.projection(i, 0).len() {
                return Err(invalid().into());
            }
            if let Some(update) = self.joint_update(i) {
                if update.bytes() != 2 * layout.update_inputs(0)[1].len()
                    || self.update_completion(update.index()) != transfer.completion()
                {
                    return Err(invalid().into());
                }
                bytes += update.bytes();
            }
            if !valid(bytes)
                || self.first_copy(i) && (fixed.bytes() != 2 * layout.fixed_bytes(i) || !valid(bytes + fixed.bytes()))
            {
                return Err(invalid().into());
            }
        }
        if self.reduction_copy().is_some()
            && (inputs.reduction.bytes() != 2 * layout.right().len() || !valid(inputs.reduction.bytes()))
        {
            return Err(invalid().into());
        }
        Ok(())
    }

    /// Lists the actions of all roles in both blocks for the first `count` iterations and the final drain.
    fn graph(&self, products: &DualProducts, count: usize) -> Graph {
        let layout = match &products.sources {
            Sources::SplitProducts(inputs) => Some(inputs.layout()),
            Sources::WholeProducts { .. } | Sources::Scaled(_) => None,
        };
        let layout = layout.as_ref();

        let mut graph = Graph::new(count, products.sources.row_offset()..products.bytes() - 8 * self.signal_count());
        if count == 0 {
            // The zero stores complete before the first join. No role waits for an unissued product.
            for rank in 0..2 {
                let clear = graph.step(Role::Rows(rank), 0);
                for column in SUM_COLUMNS {
                    graph.write(clear, clear, rank, Storage::tensor(column, GROUP_COLUMNS));
                }
            }
        } else {
            if let Some(layout) = layout {
                for rank in 0..2 {
                    self.copies(&mut graph, products, layout, rank);
                }
            }

            self.products(&mut graph, products, layout);
            for rank in 0..2 {
                self.rows(&mut graph, products, layout, rank);
                self.reductions(&mut graph, products, rank);
            }
        }

        let add = matches!(products.updates[0].output, SumOutput::Add(_));
        if add || self.initialize_with_updates() {
            self.finish_sums(&mut graph, layout.unwrap(), add);
        }
        graph
    }

    /// A final update covers the sum and the preceding uses of both fixed slots. With overlapped stores, each block
    /// acquires that multicast locally, without ordering the stage after the reduction. A named row barrier publishes
    /// the panels and another broadcasts the issuers' completion waits to every writer of the next sum.
    fn finish_sums(&self, graph: &mut Graph, layout: &Layout, add: bool) {
        if !self.overlapped_stores() || graph.count == 0 {
            // The setup join already covers zero stores on an empty loop.
            graph.join_rows();
        }
        for rank in 0..2 {
            let role = Role::Rows(rank);
            for sum in self.stores() {
                if self.overlapped_stores() && graph.count != 0 {
                    graph.wait(role, graph.count, rank, CopyWait::Previous(Completion::Updated(1 - sum)));
                }
                let stage = graph.step(role, graph.count);
                graph.read(stage, stage, rank, Storage::tensor(SUM_COLUMNS[sum], GROUP_COLUMNS));
                if !add {
                    continue;
                }
                let panels = [0, 1].map(|panel| layout.fixed(panel));
                for panel in panels {
                    graph.write(stage, stage, rank, Storage::shared(panel, TILE_BYTES));
                }

                let publish = graph.step(role, graph.count);
                let writes = panels.map(|panel| {
                    let read = graph.completion(publish);
                    graph.read(publish, read, rank, Storage::shared(panel, TILE_BYTES));
                    let write = graph.completion(read);
                    graph.additions.push(write);
                    write
                });
                let drain = graph.step(role, graph.count);
                for write in writes {
                    graph.order(write, drain);
                }
            }
        }
        if self.overlapped_stores() {
            graph.join_rows();
        }
    }

    /// The matrix transfers credit the leader. Each block transfers its own row inputs to alternating
    /// slots and credits a local barrier, so the proof tracks the two transfers independently.
    fn copies(&self, graph: &mut Graph, products: &DualProducts, layout: &Layout, rank: usize) {
        let role = Role::Copy(rank);
        for generation in 0..graph.count {
            // Each local barrier has only one phase per generation, even with alternating data slots. Unless the rows
            // release it directly, update i proves that all readers acquired the preceding phase of input i. Only an
            // actual update can also release its matrix slot.
            let mut acquired = [false; 2];
            let mut wait = |graph: &mut Graph, dependency| {
                if self.row_copies().is_some()
                    && let CopyWait::Previous(Completion::Updated(i)) = dependency
                    && replace(&mut acquired[i], true)
                {
                    return;
                }
                graph.wait(role, generation, rank, dependency);
            };
            for action in self.copy_actions() {
                let (transfer, update) = match action {
                    CopyAction::Projection(transfer) => (transfer, false),
                    CopyAction::Update(transfer) => (transfer, true),
                    CopyAction::Reduction(signal) => {
                        // The reduction input has only one barrier phase for the entire loop.
                        if generation == 0 {
                            let start = graph.step(role, generation);
                            let end = graph.completion(start);
                            let right = layout.right();
                            graph.write(start, end, rank, Storage::shared(right.start, right.len()));
                            graph.arrive(end, 0, signal, usize::from(rank == 0));
                        }
                        continue;
                    }
                };
                let index = transfer.index();
                let joint = if update { None } else { self.joint_update(index) };
                wait(graph, transfer.wait());
                if let Some(other) = joint {
                    wait(graph, other.wait());
                }
                let start = graph.step(role, generation);
                let end = graph.completion(start);
                if !update && generation == 0 && self.first_copy(index) {
                    graph.write(start, end, rank, Storage::shared(layout.fixed(index), layout.fixed_bytes(index)));
                }
                let offset = if self.split() {
                    let half = if update { 1 - rank } else { transfer.panel() };
                    layout.changing(index ^ (generation % 2)) + layout.projection(index, half).start
                } else if update {
                    layout.update(index)
                } else {
                    layout.changing(index)
                };

                graph.write(start, end, rank, Storage::shared(offset, transfer.matrix().bytes()));

                if let Some(fixed) = transfer.fixed() {
                    graph.write(start, end, rank, Storage::shared(layout.fixed(index), fixed.bytes()));
                }

                if let Some(other) = joint {
                    let offset = layout.update(other.index());
                    graph.write(start, end, rank, Storage::shared(offset, other.matrix().bytes()));
                }
                graph.arrive(end, 0, transfer.completion(), usize::from(rank == 0));

                if let Some(rows) = self.row_copies() {
                    if !update {
                        if self.row_releases() {
                            if generation > 0 {
                                graph.wait_slot(role, generation, rank, generation - 1, SECOND_ROW + 1 + index);
                            }
                        } else {
                            wait(graph, CopyWait::Previous(Completion::Updated(index)));
                        }
                        let start = graph.step(role, generation);
                        let end = graph.completion(start);
                        let input = graph.row_input(products, generation, rows[index]);
                        graph.write(start, end, rank, input);
                        let slot = [Completion::Partial(0).index(), SECOND_ROW][index];
                        graph.arrive_slot(end, rank, slot, 1);
                    }
                    continue;
                }
                let release = CopyWait::Previous(Completion::Updated(0));
                if products.row_copy_bytes != 0
                    && (transfer.wait() == release || joint.is_some_and(|other| other.wait() == release))
                {
                    let start = graph.step(role, generation);
                    let end = graph.completion(start);
                    let mut offset = graph.rows.start + generation % 2 * products.row_copy_bytes;
                    for load in products.sources.row_loads(&products.copies) {
                        graph.write(start, end, rank, Storage::shared(offset, load.bytes()));
                        offset += load.bytes();
                    }
                    graph.arrive(end, rank, Completion::Partial(0), 1);
                }
            }
        }

        for &signal in self.drain() {
            graph.wait(role, graph.count - 1, rank, CopyWait::Current(signal));
        }
        if self.row_releases() {
            for i in 0..2 {
                graph.wait_slot(role, graph.count - 1, rank, graph.count - 1, SECOND_ROW + 1 + i);
            }
        }
        if layout.wide() && rank == 0 {
            graph.wait(role, graph.count - 1, rank, CopyWait::Current(SOURCE_RELEASED));
        }
    }

    /// Visits the actual prologue, guarded lookahead and ordinary issues of the elected thread. A tensor commit covers
    /// all earlier issues, including any projection or update that has no separate completion of its own.
    fn products(&self, graph: &mut Graph, products: &DualProducts, layout: Option<&Layout>) {
        let width = products.channels.min(256) / 2;
        let halves = layout.map_or(1, |layout| layout.halves());
        for &issue in self.issues() {
            if matches!(issue, Issue::Project { advance: true, .. }) {
                self.project(graph, products, layout.unwrap(), 0, issue);
            }
        }

        for generation in 0..graph.count {
            for &issue in self.issues() {
                match issue {
                    Issue::Wait(wait) => {
                        if layout.is_some_and(Layout::wide) && wait == CopyWait::Current(Completion::Ready) {
                            graph.wait(Role::Matrix, generation, 0, CopyWait::Current(Completion::Received));
                        }
                        graph.wait(Role::Matrix, generation, 0, wait);
                    }
                    Issue::Project { advance, .. } => {
                        let next = generation + usize::from(advance);
                        if next < graph.count {
                            self.project(graph, products, layout.unwrap(), next, issue);
                        }
                    }
                    Issue::Encoded { project, copied } => {
                        let base = layout.map_or(0, |layout| layout.fixed(0));
                        let sources = products.sources.scaled().unwrap();
                        let mut column = if project { REDUCTION_COLUMN } else { PROJECTION_COLUMNS[0] };
                        let packed = if project { self.packed().unwrap() } else { Completion::Ready };
                        let start = graph.consume(generation, packed);
                        let end = graph.completion(start);
                        for tile in sources.tiles(project).flatten() {
                            let columns = scale_width(128, tile.blocks());
                            for rank in 0..2 {
                                graph.read(start, end, rank, Storage::scales(base, tile));
                                graph.scale(start, end, rank, Storage::tensor(column, columns));
                            }
                            column += columns;
                        }

                        graph.commit(generation, copied, ScaledSources::SCALE_MASK);
                        graph.wait(Role::Matrix, generation, 0, CopyWait::Current(copied));

                        let start = graph.step(Role::Matrix, generation);
                        let end = graph.completion(start);
                        let first = if project { REDUCTION_COLUMN } else { PROJECTION_COLUMNS[0] };
                        for rank in 0..2 {
                            graph.read(start, end, rank, Storage::tensor(first, column - first));
                            for (i, [left, right]) in sources.tiles(project).enumerate() {
                                graph.read(start, end, rank, Storage::data(base, left));
                                graph.read(start, end, rank, Storage::data(base, right));

                                let output = if project {
                                    Storage::tensor(PROJECTION_COLUMNS[i], 64)
                                } else {
                                    Storage::tensor([SUM_COLUMNS[0], SUM_COLUMNS[1], REDUCTION_COLUMN][i], width)
                                };

                                if !project && i < SUM_COLUMNS.len() {
                                    graph.accumulate(start, end, rank, output);
                                } else {
                                    graph.write(start, end, rank, output);
                                }
                            }
                        }
                    }
                    Issue::Update { slot } => {
                        let layout = layout.unwrap();
                        let i = 1 - slot;
                        let input =
                            if self.split() { layout.changing(i ^ (generation % 2)) } else { layout.update(slot) };
                        let rows = if self.publishes_early() && slot == 0 {
                            Completion::Transformed
                        } else if layout.wide() {
                            Completion::Partial(1)
                        } else {
                            Completion::Ready
                        };

                        for half in 0..halves {
                            let start = graph.consume(generation, rows);
                            graph.inputs.push((start, self.update_completion(slot)));
                            let end = graph.completion(start);
                            let [left, right] = layout.update_inputs(half);
                            for rank in 0..2 {
                                if layout.wide() {
                                    let column = products.projection_columns()[slot] + products.packed_offset();
                                    graph.read(start, end, rank, Storage::tensor(column, 64));
                                } else {
                                    let offset = layout.transformed(i).start + left.start;
                                    graph.read(start, end, rank, Storage::shared(offset, left.len()));
                                }
                                graph.read(start, end, rank, Storage::shared(input + right.start, right.len()));
                                let columns = if layout.wide() { products.channels } else { width };
                                // One issue models the full contraction. Only its first K slice can replace the
                                // destination and every later slice accumulates.
                                let sum = Storage::tensor(SUM_COLUMNS[i], columns);
                                if self.initialize_with_updates() && generation == 0 {
                                    graph.write(start, end, rank, sum);
                                } else {
                                    graph.accumulate(start, end, rank, sum);
                                }
                            }

                            let signal =
                                if half + 1 < halves { Completion::Partial(slot) } else { Completion::Updated(slot) };

                            graph.commit(generation, signal, 0b11);
                        }
                    }
                    Issue::Reduce => {
                        let first = self.reduction_copy().filter(|_| generation == 0);
                        if let Some(signal) = first {
                            graph.wait(Role::Matrix, generation, 0, CopyWait::Current(signal));
                        }
                        if self.reader_handoff() && generation + 1 < graph.count {
                            graph.wait(Role::Matrix, generation, 0, CopyWait::Current(READERS_DONE));
                        }
                        let layout = layout.unwrap();
                        let start = graph.consume(generation, Completion::Ready);
                        if let Some(signal) = first {
                            graph.inputs.push((start, signal));
                        }
                        let end = graph.completion(start);
                        for rank in 0..2 {
                            for input in [layout.exchange(), layout.right()] {
                                graph.read(start, end, rank, Storage::shared(input.start, input.len()));
                            }
                            graph.write(start, end, rank, Storage::tensor(products.reduction_column(), width));
                        }
                    }
                    Issue::Commit { complete } => graph.commit(generation, complete, 0b11),
                }
            }
        }
    }

    /// Records every half separately. The first half may start before the transfer of the second half completes.
    fn project(&self, graph: &mut Graph, products: &DualProducts, layout: &Layout, generation: usize, issue: Issue) {
        let Issue::Project { index, panel, complete, .. } = issue else { unreachable!() };
        let column = products.projection_columns()[index];
        for half in 0..layout.halves() {
            let signal = Completion::Load(panel + half, index);
            graph.wait(Role::Matrix, generation, 0, CopyWait::Current(signal));
            let start = graph.step(Role::Matrix, generation);
            if self.grouped_copies() {
                graph.inputs.push((start, signal));
            }
            let end = graph.completion(start);
            let slot = if self.split() { index ^ (generation % 2) } else { index };
            let input = layout.projection(index, half);
            for rank in 0..2 {
                let fixed = layout.fixed(index) + input.start;
                let changing = layout.changing(slot) + input.start;
                graph.read(start, end, rank, Storage::shared(fixed, layout.fixed_bytes(index) / layout.halves()));
                graph.read(start, end, rank, Storage::shared(changing, input.len()));

                let output = Storage::tensor(column, if layout.wide() { 128 } else { 64 });
                if panel + half == 0 {
                    graph.write(start, end, rank, output);
                } else {
                    graph.accumulate(start, end, rank, output);
                }
            }
        }

        graph.commit(generation, complete, 0b11);
    }

    /// A publication ends at a join of all eight warps. With 256 projection rows the first publication only writes
    /// tensor memory. The second also stages the quadrants in shared memory. The peer copy completes on the destination's
    /// barrier. The matrix warps acquire both transfers. With 128 projection rows the sending thread waits instead.
    fn rows(&self, graph: &mut Graph, products: &DualProducts, layout: Option<&Layout>, rank: usize) {
        let role = Role::Rows(rank);
        let packed = products.sources.scaled();
        let base = layout.map_or(0, |layout| layout.fixed(0));
        let columns = products.projection_columns();
        let wide = layout.is_some_and(Layout::wide);
        for generation in 0..graph.count {
            // With early publication, `Z` and its projection belong to the first of two passes.
            let mut early = self.publishes_early();
            for &step in self.row_steps() {
                if let SplitProductStep::Acquire(signal) = step {
                    if self.fragment_join() != FragmentJoin::Shared || signal != Completion::Projected(1) {
                        graph.wait(role, generation, rank, CopyWait::Current(signal));
                    }

                    if self.row_copies().is_some() && signal == Completion::Projected(1) {
                        graph.wait_slot(role, generation, rank, generation, SECOND_ROW);
                    }

                    if self.fragment_columns().is_some() {
                        // The two previous-generation waits move to the actual shared writes.
                        continue;
                    }

                    if wide && rank == 0 && signal == Completion::Projected(1) {
                        graph.wait(role, generation, rank, CopyWait::Previous(SOURCE_RELEASED));
                    }

                    if signal == Completion::Projected(1) && self.advances_second_projection() {
                        graph.wait(role, generation, rank, CopyWait::Previous(Completion::Reduced));
                    }

                    continue;
                }

                if let Some(width) = self.fragment_columns() {
                    match step {
                        SplitProductStep::PublishRows => {
                            let start = graph.step(role, generation);
                            graph.fragment_rows(start, products, layout.unwrap(), early, width, self);

                            if self.row_releases() {
                                let release = graph.step(role, generation);
                                graph.arrive_slot(release, rank, SECOND_ROW + 1 + usize::from(!early), 1);
                            }

                            early = false;
                            continue;
                        }
                        SplitProductStep::Arrive(Completion::Partial(1)) => {
                            // Each row warp signals inside the second publication, before the outgoing stores.
                            continue;
                        }
                        _ => {}
                    }
                }

                let node = graph.step(role, generation);
                if step == SplitProductStep::PublishRows && !graph.rows.is_empty() {
                    let bytes = graph.rows.len() - products.row_copy_bytes;
                    let offset = graph.rows.start + generation % 2 * products.row_copy_bytes;
                    graph.read(node, node, rank, Storage::shared(offset, bytes));
                }

                match step {
                    SplitProductStep::PackProjections => {
                        for [_, tile] in packed.unwrap().tiles(true) {
                            graph.write(node, node, rank, Storage::data(base, tile));
                            graph.write(node, node, rank, Storage::scales(base, tile));
                        }
                    }
                    SplitProductStep::StageRows => {
                        if products.row_copy_bytes != 0 {
                            graph.wait(role, generation, rank, CopyWait::Current(Completion::Partial(0)));
                        } else if !graph.rows.is_empty() {
                            graph.write(node, node, rank, Storage::shared(graph.rows.start, graph.rows.len()));
                        }
                    }
                    SplitProductStep::PackUpdates => {
                        for [_, tile] in packed.unwrap().tiles(false).take(SUM_COLUMNS.len()) {
                            graph.write(node, node, rank, Storage::data(base, tile));
                            graph.write(node, node, rank, Storage::scales(base, tile));
                        }
                    }
                    SplitProductStep::PublishRows if early => {
                        early = false;
                        if wide {
                            graph.pack_rows(node, rank, columns[0], products.packed_offset(), self.reader_handoff());
                        } else {
                            let rows = layout.unwrap().transformed(1);
                            graph.read(node, node, rank, Storage::tensor(columns[0], 64));
                            graph.write(node, node, rank, Storage::shared(rows.start, rows.len()));
                        }
                    }
                    SplitProductStep::PublishRows => {
                        for &column in &columns[usize::from(self.publishes_early())..] {
                            if wide {
                                graph.pack_rows(node, rank, column, products.packed_offset(), false);
                            } else {
                                graph.read(node, node, rank, Storage::tensor(column, 64));
                            }
                        }

                        let Some(layout) = layout else {
                            // The two blocks write disjoint groups of columns of the transpose in each destination. The
                            // corresponding scale bytes interleave, with two of the four bytes of each word per source
                            // block.
                            for (i, [tile, _]) in packed.unwrap().tiles(false).enumerate() {
                                if i < SUM_COLUMNS.len() {
                                    graph.write(node, node, rank, Storage::data(base, tile));
                                    graph.write(node, node, rank, Storage::scales(base, tile));
                                    continue;
                                }

                                for target in 0..2 {
                                    graph.write(node, node, target, Storage::data(base, tile).partition(rank));
                                    graph.write(node, node, target, Storage::scales(base, tile).partition(rank));
                                }
                            }

                            continue;
                        };

                        for sum in 0..SUM_COLUMNS.len() - usize::from(self.publishes_early()) {
                            let rows = layout.transformed(sum);
                            graph.write(node, node, rank, Storage::shared(rows.start, rows.len()));
                        }

                        let quadrant = layout.quadrant(rank);
                        let offset = layout.exchange().start + quadrant.start;

                        graph.write(node, node, rank, Storage::shared(offset, quadrant.len()));
                    }
                    SplitProductStep::Exchange => {
                        let layout = layout.unwrap();
                        let peer = 1 - rank;
                        let end = graph.completion(node);
                        let [source, destination] = [peer, rank].map(|rank| layout.quadrant(rank));
                        let offset = layout.transformed(0).start + if wide { 0 } else { source.start };
                        // The leader acquires one transfer directly. For the other transfer the relay's first arrival
                        // only publishes its destination. Reserve the leader's source until the full release, so the
                        // path through the reduction cannot by itself authorize reuse.
                        let released = if wide && rank == 0 {
                            graph.wait(Role::Relay, generation, peer, CopyWait::Current(Completion::Received));
                            let ready = graph.step(Role::Relay, generation);
                            graph.arrive(ready, 0, Completion::Ready, 1);
                            let released = graph.step(Role::Relay, generation);
                            graph.arrive(released, 0, SOURCE_RELEASED, 1);
                            released
                        } else {
                            end
                        };
                        graph.read(node, released, rank, Storage::shared(offset, source.len()));
                        let offset = layout.exchange().start + destination.start;
                        graph.write(node, end, peer, Storage::shared(offset, destination.len()));
                        // The local thread contributes the arrival and the peer supplies the bytes.
                        graph.arrive(node, rank, Completion::Received, 1);
                        graph.arrive(end, peer, Completion::Received, 0);
                        if !wide {
                            graph.wait(role, generation, rank, CopyWait::Current(Completion::Received));
                        }
                    }
                    SplitProductStep::Arrive(signal @ Completion::Partial(1)) if wide => {
                        // Thread 0 signals the local update while thread 128 starts the peer copy. Neither
                        // thread waits for the other after the row join.
                        let local = graph.completion(node);
                        graph.arrive(local, 0, signal, 1);
                    }
                    SplitProductStep::Arrive(Completion::Ready) if wide => {
                        // The peer's matrix warp handles this signal in the exchange above.
                    }
                    SplitProductStep::Arrive(signal) => graph.arrive(node, 0, signal, 1),
                    _ => unreachable!(),
                }
            }
        }
    }

    /// The read wait after each commit permits three pending groups. Only the corresponding shared read, never the
    /// global add, has to complete before the next overwrite. The final full wait covers all global adds, including the
    /// last three shared reads.
    fn fragment_groups(&self, graph: &mut Graph, products: &DualProducts, rank: usize) {
        let role = Role::Reduction(rank);
        let base = graph.rows.start - SLOTS * BYTES;
        let mut sources = VecDeque::new();
        let mut writes = Vec::new();
        for generation in 0..graph.count {
            graph.wait(role, generation, rank, CopyWait::Current(Completion::Reduced));
            let read = graph.step(role, generation);
            graph.read(read, read, rank, Storage::tensor(products.reduction_column(), 64));
            let release = graph.step(role, generation);
            graph.arrive(release, 0, Completion::Released, 1);
            for group in 0..GROUPS {
                let slot = base + group % SLOTS * BYTES;
                let stage = graph.step(role, generation);
                graph.write(stage, stage, rank, Storage::shared(slot, BYTES));
                let issue = graph.step(role, generation);
                let end = graph.completion(issue);
                graph.read(issue, end, rank, Storage::shared(slot, BYTES));
                sources.push_back(end);
                let write = graph.completion(end);
                graph.additions.push(write);
                writes.push(write);
                let wait = graph.step(role, generation);
                if sources.len() == SLOTS {
                    graph.order(sources.pop_front().unwrap(), wait);
                }
            }
        }
        let drain = graph.step(role, graph.count - 1);
        for write in writes {
            graph.order(write, drain);
        }
    }

    /// Each bulk group transfers one or two pairs of slabs. The source can be reused after its reads finish.
    /// With paired slabs the warps join after both the last tensor read and the preceding group's shared reads.
    /// The final drain also waits for the global writes.
    fn reductions(&self, graph: &mut Graph, products: &DualProducts, rank: usize) {
        if products.contiguous {
            self.fragment_groups(graph, products, rank);
            return;
        }
        let column = products.reduction_column();
        let paired = products.sources.paired_reduction();
        let role = Role::Reduction(rank);
        let steps = self.reduction_steps();
        let bytes = Reduction::split_product_shared_bytes(paired);
        let offset = graph.rows.start - bytes;
        let mut pending = None;
        let mut writes = Vec::new();
        for generation in 0..graph.count {
            graph.wait(role, generation, rank, CopyWait::Current(Completion::Reduced));
            let mut staged = false;
            for &step in steps {
                match step {
                    SplitProductStep::Read(first) => {
                        let columns = 2 * REDUCTION_SLAB[1];
                        let start = graph.step(role, generation);
                        graph.read(start, start, rank, Storage::tensor(column + first, columns));
                    }
                    SplitProductStep::Release => {
                        let release = graph.step(role, generation);
                        if paired && let Some(end) = pending.take() {
                            graph.order(end, release);
                        }
                        graph.arrive(release, 0, Completion::Released, 1);
                    }
                    SplitProductStep::Reduce(_) => {
                        // The same warps stage both pairs. Reserve all four slabs when they submit the group.
                        if paired {
                            staged = !staged;
                            if staged {
                                continue;
                            }
                        }

                        let stage = graph.step(role, generation);
                        if let Some(end) = pending {
                            graph.order(end, stage);
                        }

                        graph.write(stage, stage, rank, Storage::shared(offset, bytes));

                        let start = graph.step(role, generation);
                        let end = graph.completion(start);
                        graph.read(start, end, rank, Storage::shared(offset, bytes));
                        pending = Some(end);

                        // A bulk read wait releases the shared slabs. Global accumulation can still be
                        // pending until the issuing thread waits for all writes at the end of the loop.
                        writes.push(graph.completion(end));
                    }
                    _ => unreachable!(),
                }
            }
        }

        let drain = graph.step(role, graph.count - 1);
        for write in writes {
            graph.order(write, drain);
        }
    }
}

/// A role advances independently of the other roles. The matrix issuer and relay each run in a single block.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum Role {
    /// Warp that copies ordinary matrices to shared memory in the block with the given cluster rank.
    Copy(usize),

    /// Thread in the first block that issues every product and scale copy on behalf of both blocks.
    Matrix,

    /// Thread in the second block that publishes its incoming quadrant and releases the first block's source.
    Relay,

    /// Eight warps that compute and publish the transformed rows in the block with the given cluster rank.
    Rows(usize),

    /// Four warps that add the third product to global memory in the block with the given cluster rank.
    Reduction(usize),
}

impl Role {
    /// Returns the position of the role's program counter.
    fn index(self) -> usize {
        match self {
            Self::Copy(rank) => rank,
            Self::Matrix => 2,
            Self::Rows(rank) => 3 + rank,
            Self::Reduction(rank) => 5 + rank,
            Self::Relay => 7,
        }
    }
}

/// One contiguous interval of shared bytes or tensor columns in the destination block. The two halves of a scaled
/// transpose are interleaved in memory. A reader of the whole tile overlaps both partitions.
#[derive(Debug)]
struct Storage {
    /// Whether `range` counts tensor memory columns instead of shared memory bytes.
    tensor: bool,

    /// Selected bytes, relative to the start of the pipeline's shared allocation, or selected tensor memory columns.
    /// Columns are logical until [`Graph::validate`] translates them to their physical placement.
    range: Range<usize>,

    /// Interleaved parts of `range` that the access touches. Bit `i` stands for the part that the block with cluster
    /// rank `i` writes. Both bits are set for every access other than a partitioned transpose store.
    partitions: u8,
}

impl Storage {
    /// Selects `bytes` from the pipeline's shared allocation.
    fn shared(offset: usize, bytes: usize) -> Self {
        Self { tensor: false, range: offset..offset + bytes, partitions: 0b11 }
    }

    /// Selects `columns` of the tensor allocation in all rows.
    fn tensor(first: usize, columns: usize) -> Self {
        Self { tensor: true, range: first..first + columns, partitions: 0b11 }
    }

    /// Selects the local codes of a packed tile.
    fn data(base: usize, tile: Tile) -> Self {
        Self::shared(base + tile.data(), tile.scales() - tile.data())
    }

    /// Selects the scale groups reserved by [`Tile::partition`].
    fn scales(base: usize, tile: Tile) -> Self {
        let rows = if tile.column_halves() { 256 } else { 128 };
        Self::shared(base + tile.scales(), 128 * scale_width(rows, tile.blocks()))
    }

    /// Restricts a transpose store to the columns supplied by the given source block.
    fn partition(mut self, rank: usize) -> Self {
        self.partitions = 1 << rank;
        self
    }

    /// Returns whether at least one byte or column belongs to both selections.
    fn overlaps(&self, other: &Self) -> bool {
        self.tensor == other.tensor
            && self.partitions & other.partitions != 0
            && self.range.start < other.range.end
            && other.range.start < self.range.end
    }
}

/// Issue order protects an accumulator and a product's tensor memory input against a later product's writes.
/// Accesses by another role require an explicit completion.
#[derive(Copy, Clone, PartialEq, Eq)]
enum AccessMode {
    /// Leaves the storage unchanged, so it can overlap other reads.
    Read,

    /// Replaces the previous contents. The first product of an accumulation also uses this mode.
    Write,

    /// Replaces tensor memory columns with block scales. A later product cannot accumulate into them.
    Scale,

    /// Adds a product to tensor memory columns that an earlier product or the setup before the loop initialized.
    Accumulate,
}

/// A reservation starts at issue and ends at completion. A synchronous access occupies a single vertex.
struct Access {
    /// Index in [`Graph::nodes`] of the step or issue that begins the access.
    start: usize,

    /// Index in [`Graph::nodes`] of the vertex after which the storage is free again. This is the completion of an
    /// asynchronous access and equals `start` for a synchronous one.
    end: usize,

    /// Cluster rank of the block that owns the storage, which can differ from the block that runs the access.
    rank: usize,

    /// Bytes or columns that stay reserved from `start` through `end`.
    storage: Storage,

    /// Effect on the storage, which decides whether an overlapping access needs an order.
    mode: AccessMode,
}

/// A vertex in the partial order. A role's program counter advances only on synchronous steps and issues.
struct Node {
    /// Role that runs the step. A completion keeps the role of its issue.
    role: Role,

    /// Zero-based loop iteration that owns the work. A projection issued ahead belongs to the following iteration.
    generation: usize,

    /// Indices in [`Graph::nodes`] of the direct predecessors. The completion of an access or a commit lists its issue
    /// first. Waits receive the producers of their [`Phase`] only during validation.
    predecessors: Vec<usize>,
}

/// One physical barrier in one block at one full generation. Both copy warps are predecessors of a transfer, but
/// only the leader contributes the expected byte count and arrival. Placement is a bijection between the logical
/// signals and their physical slots, so the proof uses the same logical indices as the emitter's barrier table.
#[derive(Default)]
struct Phase {
    /// Number of arrivals credited to the barrier. In a phase that is used, this must equal the count with which the
    /// protocol initializes the barrier.
    arrivals: usize,

    /// Indices in [`Graph::nodes`] of the vertices that must precede every wait. This includes transfers of the peer
    /// that contribute no arrival of their own.
    producers: Vec<usize>,

    /// Indices in [`Graph::nodes`] of the waits for this generation, all of which must precede the producers of the
    /// next one.
    waits: Vec<usize>,
}

/// Dependencies of a finite prefix and its guarded drain. The seven program counters and the outstanding tensor
/// instructions are independent. In particular, a commit never makes an asynchronous operation synchronous.
struct Graph {
    /// Number of loop iterations in the prefix. Zero models the empty initialization path.
    count: usize,

    /// Shared memory bytes of the tiles with one value per row, relative to the pipeline's allocation. The range is
    /// empty if the loop loads no such tiles. The reduction buffers end where it starts, and the completion barriers
    /// start where it ends.
    rows: Range<usize>,

    /// All vertices in the order in which the roles were visited, which implies no dependency.
    nodes: Vec<Node>,

    /// Index in `nodes` of the latest step of each role, at the position that [`Role::index`] returns.
    last: [Option<usize>; 8],

    /// Indices in `nodes` of the asynchronous matrix work that the next commit covers. After a commit, its completed
    /// prefix stands for all earlier work.
    tensor: Vec<usize>,

    /// Global completion nodes, independent of shared-source read completion.
    additions: Vec<usize>,

    /// Barrier phases, indexed by generation, cluster rank of the block and [`Completion::index`].
    /// The optional local slots hold the second row completion and the two publication releases.
    phases: Vec<[[Phase; SIGNALS + 3]; 2]>,

    /// Reservations of shared and tensor memory by all roles in both blocks.
    accesses: Vec<Access>,

    /// Matrix issues in `nodes`, each with a completion that must already have been acquired. The completion refers to
    /// the first block's barrier in the generation of the issue.
    inputs: Vec<(usize, Completion)>,
}

impl Graph {
    /// Creates empty generation records for all barriers of both blocks.
    fn new(count: usize, rows: Range<usize>) -> Self {
        Self {
            count,
            rows,
            nodes: Vec::new(),
            last: [None; 8],
            tensor: Vec::new(),
            additions: Vec::new(),
            phases: (0..count).map(|_| Default::default()).collect(),
            accesses: Vec::new(),
            inputs: Vec::new(),
        }
    }

    /// Appends a site in role order, without ordering it against any other role.
    fn step(&mut self, role: Role, generation: usize) -> usize {
        let index = self.nodes.len();
        let predecessors = self.last[role.index()].replace(index).into_iter().collect();
        self.nodes.push(Node { role, generation, predecessors });
        index
    }

    /// Orders the row roles of both blocks after all participants of the cluster rendezvous.
    fn join_rows(&mut self) {
        let last = self.last;
        for rank in 0..2 {
            let joined = self.step(Role::Rows(rank), self.count);
            for end in last.into_iter().flatten() {
                self.order(end, joined);
            }
        }
    }

    /// Records an input publication that must already precede this issue in the graph. The same shared bytes can
    /// contain a projection input and a later update input in one iteration.
    fn consume(&mut self, generation: usize, published: Completion) -> usize {
        let start = self.step(Role::Matrix, generation);
        self.inputs.push((start, published));
        start
    }

    /// Records an asynchronous completion. The issuing role does not wait for its own previous operation, even when
    /// both operations will eventually signal the same barrier.
    fn completion(&mut self, start: usize) -> usize {
        let index = self.nodes.len();
        let Node { role, generation, .. } = self.nodes[start];
        if role == Role::Matrix {
            self.tensor.push(index);
        }
        self.nodes.push(Node { role, generation, predecessors: vec![start] });
        index
    }

    /// Orders one operation after a predecessor outside its own sequence.
    fn order(&mut self, before: usize, after: usize) {
        self.nodes[after].predecessors.push(before);
    }

    /// Adds a contribution to a barrier on the destination block.
    fn arrive(&mut self, node: usize, rank: usize, signal: Completion, arrivals: usize) {
        self.arrive_slot(node, rank, signal.index(), arrivals);
    }

    /// Credits an ordinary completion or the private local slot.
    fn arrive_slot(&mut self, node: usize, rank: usize, slot: usize, arrivals: usize) {
        let phase = &mut self.phases[self.nodes[node].generation][rank][slot];
        phase.arrivals += arrivals;
        phase.producers.push(node);
    }

    /// Commits the tensor prefix to each participating block. The next commit covers the same products and copies.
    /// Its completion gives no guarantee about delivery of this commit's notifications. Each destination must
    /// therefore acquire its own arrival before reusing or retiring the barrier.
    fn commit(&mut self, generation: usize, signal: Completion, mask: u16) {
        let start = self.step(Role::Matrix, generation);
        let prefix = self.nodes.len();
        let predecessors = std::mem::take(&mut self.tensor);
        self.nodes.push(Node { role: Role::Matrix, generation, predecessors });
        self.tensor.push(prefix);

        for rank in 0..2 {
            if mask & (1 << rank) != 0 {
                let end = self.nodes.len();
                self.nodes.push(Node { role: Role::Matrix, generation, predecessors: vec![start, prefix] });
                self.arrive(end, rank, signal, 1);
            }
        }
    }

    /// Matches a wait by generation, even when its native parity would agree with an older publication.
    fn wait(&mut self, role: Role, generation: usize, rank: usize, wait: CopyWait) {
        let (source, signal) = match wait {
            CopyWait::Previous(_) if generation == 0 => return,
            CopyWait::Previous(signal) => (generation - 1, signal),
            CopyWait::Current(signal) => (generation, signal),
        };
        self.wait_slot(role, generation, rank, source, signal.index());
    }

    /// Registers a consumer against one specific phase of the destination barrier.
    fn wait_slot(&mut self, role: Role, generation: usize, rank: usize, source: usize, slot: usize) {
        let node = self.step(role, generation);
        self.phases[source][rank][slot].waits.push(node);
    }

    /// The input order of the loop determines the addresses, independently of the copy order.
    fn row_input(&self, products: &DualProducts, generation: usize, index: usize) -> Storage {
        let mut loads = products.sources.row_loads(&products.copies);
        let slot = self.rows.start + generation % 2 * products.row_copy_bytes;
        let offset = loads.by_ref().take(index).map(|load| load.bytes()).sum::<usize>();
        Storage::shared(slot + offset, loads.next().unwrap().bytes())
    }

    /// Reserves a read through the last consumer.
    fn read(&mut self, start: usize, end: usize, rank: usize, storage: Storage) {
        self.accesses.push(Access { start, end, rank, storage, mode: AccessMode::Read });
    }

    /// The read ends at the cross-group join for a low-half pack. With centered packs, each group replaces only columns
    /// from its own read. A handoff credits the preceding reduction, starting at phase zero for the read of the second
    /// projection tile.
    fn pack_rows(&mut self, node: usize, rank: usize, column: usize, offset: usize, release: bool) {
        self.read(node, node, rank, Storage::tensor(column, 128));
        let generation = self.nodes[node].generation;
        if release && generation > 0 {
            let ready = self.step(Role::Rows(rank), generation - 1);
            self.arrive(ready, 0, READERS_DONE, 1);
        }
        let store = self.step(Role::Rows(rank), generation);
        self.write(store, store, rank, Storage::tensor(column + offset, 64));
    }

    /// A warp reads the same rows in both stages. Its completed reads release the previous reduction independently of
    /// all other warps. The lower columns remain protected by the join before packing.
    fn release_reads(&mut self, start: usize, column: usize, width: usize, warps: usize) {
        let Node { role, generation, .. } = self.nodes[start];
        let Role::Rows(rank) = role else { unreachable!() };
        let join = self.step(role, generation);
        for warp in 0..warps {
            let group = warp / (warps / 2);
            let read = self.completion(start);
            for stage in 0..2 {
                let offset = (stage * 2 + group) * width;
                self.read(start, read, rank, Storage::tensor(column + offset, width));
            }
            if generation == 0 {
                self.order(read, join);
            } else {
                // The signal names the consumer's generation. This visit's cross-group join follows the signal. All
                // warp completions independently precede the consumer's wait.
                let signal = self.nodes.len();
                self.nodes.push(Node { role, generation: generation - 1, predecessors: vec![read] });
                self.arrive(signal, 0, READERS_DONE, 1);
                self.order(signal, join);
            }
        }
    }

    /// Each group reads one fragment per stage. Both groups join before a packed write can replace either group's
    /// columns. With a shared join, the first publication covers the lower half of the second projection. Its upper
    /// half stays live through the last packed store.
    fn fragment_rows(
        &mut self,
        start: usize,
        products: &DualProducts,
        layout: &Layout,
        early: bool,
        width: usize,
        protocol: &Protocol,
    ) {
        let Node { role, generation, .. } = self.nodes[start];
        let Role::Rows(rank) = role else { unreachable!() };
        let column = products.projection_columns()[usize::from(!early)];
        let reads = |graph: &mut Self, fragments: Range<usize>| {
            let load = graph.step(role, generation);
            let join = graph.step(role, generation);
            for fragment in fragments {
                let end = graph.completion(load);
                graph.read(load, end, rank, Storage::tensor(column + fragment * width, width));
                graph.order(end, join);
            }
        };

        // Either pass can load shared inputs after its tensor readers join. Reserve those inputs throughout each
        // publication, including the evaluation between the two stages.
        let inputs = |graph: &mut Self, end| {
            if let Some([first, second]) = protocol.row_copies() {
                // Only the first input can be referenced by the early expression. The second expression can still read
                // it, so protect both through its last store.
                graph.read(start, end, rank, graph.row_input(products, generation, first));
                if !early {
                    graph.read(start, end, rank, graph.row_input(products, generation, second));
                }
            } else if !graph.rows.is_empty() {
                let bytes = graph.rows.len() - products.row_copy_bytes;
                let offset = graph.rows.start + generation % 2 * products.row_copy_bytes;
                graph.read(start, end, rank, Storage::shared(offset, bytes));
            }
        };

        if early {
            if protocol.release_by_warp() {
                self.release_reads(start, column, width, products.roles().rows.len() / 32);
            } else {
                reads(self, 0..4);
                if generation > 0 {
                    let ready = self.step(role, generation - 1);
                    self.arrive(ready, 0, READERS_DONE, 1);
                }
            }

            let store = self.step(role, generation);
            let published = if protocol.fragment_join() == FragmentJoin::Shared {
                self.wait(role, generation, rank, CopyWait::Current(Completion::Projected(1)));
                let load = self.step(role, generation);
                let joined = self.step(role, generation);
                self.read(load, joined, rank, Storage::tensor(products.projection_columns()[1], 2 * width));
                joined
            } else {
                store
            };

            inputs(self, published);
            self.write(store, published, rank, Storage::tensor(column, 2 * width));

            return;
        }

        // The first store covers only the first 32 columns. The second load still reads the high 64. Only the local
        // stage writes the exchange tile. Its previous reader is the reduction.
        let stores = [0, 1].map(|stage| {
            if protocol.fragment_join() != FragmentJoin::Shared {
                reads(self, 2 * stage..2 * stage + 2);
            }

            if stage == 0 {
                self.wait(role, generation, rank, CopyWait::Previous(Completion::Reduced));
            }

            let store = self.step(role, generation);
            if stage == rank {
                let quadrant = layout.quadrant(rank);
                let offset = layout.exchange().start + quadrant.start;
                self.write(store, store, rank, Storage::shared(offset, quadrant.len()));
            }

            store
        });

        // Each warp waits for both of its stores. The matrix issuer needs every warp's arrival. It does not wait for
        // the outgoing writes or the join preceding the peer transfer.
        let packed = self.step(role, generation);
        inputs(self, packed);

        if protocol.fragment_join() == FragmentJoin::Shared {
            // No second cross-warp join. Keep the upper half live through the last packed store.
            self.read(start, packed, rank, Storage::tensor(column + 2 * width, 2 * width));
        }

        for (stage, store) in stores.into_iter().enumerate() {
            self.write(store, packed, rank, Storage::tensor(column + stage * width, width));
        }

        let arrivals = (0..products.roles().rows.len() / 32)
            .map(|_| {
                let warp = self.completion(packed);
                self.arrive(warp, 0, Completion::Partial(1), 1);
                warp
            })
            .collect::<Vec<_>>();

        if rank == 0 {
            self.wait(role, generation, rank, CopyWait::Previous(SOURCE_RELEASED));
        }

        let outgoing = self.step(role, generation);
        let join = self.step(role, generation);
        let source = layout.transformed(0);
        self.write(outgoing, join, rank, Storage::shared(source.start, source.len()));
        for warp in arrivals {
            self.order(warp, join);
        }
    }

    /// Reserves a write through the last producer.
    fn write(&mut self, start: usize, end: usize, rank: usize, storage: Storage) {
        self.accesses.push(Access { start, end, rank, storage, mode: AccessMode::Write });
    }

    /// A copy of block scales can reuse tensor columns after their last reader. No product may accumulate into it.
    fn scale(&mut self, start: usize, end: usize, rank: usize, storage: Storage) {
        self.accesses.push(Access { start, end, rank, storage, mode: AccessMode::Scale });
    }

    /// Records the native dependency of an accumulating product on the earlier value of its own destination.
    fn accumulate(&mut self, start: usize, end: usize, rank: usize, storage: Storage) {
        self.accesses.push(Access { start, end, rank, storage, mode: AccessMode::Accumulate });
    }

    /// Only the leader contributes an arrival, so counting arrivals cannot detect a missing peer copy. Match both
    /// ranks' writes independently against the layout before ordering the consumers.
    fn validate_copy_members(&self, protocol: &Protocol, layout: &Layout) -> Result<(), Error> {
        for (generation, blocks) in self.phases.iter().enumerate() {
            let check = |signal: Completion, slots: [Option<Range<usize>>; 3]| {
                let invalid = || Error::Invalid {
                    message: format!("incomplete copy transaction `{signal:?}` in generation {generation}"),
                };
                let producers = &blocks[0][signal.index()].producers;
                if producers.len() != 2 {
                    return Err(invalid());
                }
                for rank in 0..2 {
                    let end = producers
                        .iter()
                        .copied()
                        .find(|&id| self.nodes[id].role == Role::Copy(rank) && self.nodes[id].generation == generation)
                        .ok_or_else(invalid)?;
                    let writes = self
                        .accesses
                        .iter()
                        .filter(|a| a.end == end && a.rank == rank && !a.storage.tensor && a.mode == AccessMode::Write);
                    if !writes.map(|a| &a.storage.range).eq(slots.iter().flatten()) {
                        return Err(invalid());
                    }
                }
                Ok(())
            };
            for i in 0..2 {
                let fixed = (generation == 0 && protocol.first_copy(i))
                    .then(|| layout.fixed(i)..layout.fixed(i) + layout.fixed_bytes(i));
                let changing = layout.changing(i)..layout.changing(i) + layout.projection(i, 0).len();
                let update = protocol.joint_update(i).map(|other| {
                    let start = layout.update(other.index());
                    start..start + layout.update_inputs(0)[1].len()
                });
                check(Completion::Load(0, i), [fixed, Some(changing), update])?;
            }
            if generation == 0
                && let Some(signal) = protocol.reduction_copy()
            {
                check(signal, [Some(layout.right()), None, None])?;
            }
        }
        Ok(())
    }

    /// Check complete physical sum groups, including the last reader. Native accumulation orders successive issues to
    /// the same destination. Before the common join the reader must acquire its own block's final multicast directly,
    /// even if another role also waits on that phase.
    fn validate_initialization(
        &self,
        products: &DualProducts,
        overlapped: bool,
        precedes: impl Fn(usize, usize) -> bool,
    ) -> Result<(), Error> {
        for rank in 0..2 {
            for (sum, column) in SUM_COLUMNS.into_iter().enumerate() {
                let invalid = || Error::Invalid {
                    message: format!(
                        "sum {sum} on block {rank} requires one complete initialization, ordered \
                         updates and a final read"
                    ),
                };
                let storage = Storage::tensor(products.placement.column(column), GROUP_COLUMNS);
                let accesses = self.accesses.iter().filter(|a| a.rank == rank && a.storage.overlaps(&storage));
                let mut reads = accesses.clone().filter(|a| a.mode == AccessMode::Read);
                let store = reads.next().ok_or_else(invalid)?;
                let writes = accesses.filter(|a| a.mode != AccessMode::Read);
                if reads.next().is_some()
                    || store.storage.range != storage.range
                    || self.nodes[store.start].role != Role::Rows(rank)
                    || self.nodes[store.start].generation != self.count
                    || writes.clone().count() != self.count.max(1)
                {
                    return Err(invalid());
                }

                if overlapped && self.count != 0 {
                    let phase = &self.phases[self.count - 1][rank][Completion::Updated(1 - sum).index()];
                    let [wait] = self.nodes[store.start].predecessors.as_slice() else { return Err(invalid()) };
                    if self.nodes[*wait].role != Role::Rows(rank)
                        || self.nodes[*wait].generation != self.count
                        || !phase.waits.contains(wait)
                    {
                        return Err(invalid());
                    }
                }

                let mut previous = None;
                for generation in 0..self.count.max(1) {
                    let write =
                        writes.clone().find(|a| self.nodes[a.start].generation == generation).ok_or_else(invalid)?;
                    let mode = if generation == 0 { AccessMode::Write } else { AccessMode::Accumulate };
                    if write.mode != mode || write.storage.range != storage.range || !precedes(write.end, store.start) {
                        return Err(invalid());
                    }
                    if self.count == 0 {
                        if self.nodes[write.start].role != Role::Rows(rank) {
                            return Err(invalid());
                        }
                        continue;
                    }
                    let phase = &self.phases[generation][rank][Completion::Updated(1 - sum).index()];
                    let [arrival] = phase.producers.as_slice() else { return Err(invalid()) };
                    if self.nodes[write.start].role != Role::Matrix
                        || previous.is_some_and(|start| !precedes(start, write.start))
                        || !precedes(write.end, *arrival)
                        || !precedes(*arrival, store.start)
                    {
                        return Err(invalid());
                    }
                    previous = Some(write.start);
                }
            }
        }
        Ok(())
    }

    /// Each local completion can advance once its row readers have joined. The first payload remains live through the
    /// late pass, so a later visit must still use the alternate slot. Check the two reads independently of the release
    /// and let the storage proof check both lifetimes.
    fn validate_row_releases(
        &self,
        products: &DualProducts,
        protocol: &Protocol,
        precedes: impl Fn(usize, usize) -> bool,
    ) -> Result<(), Error> {
        let rows = protocol.row_copies().unwrap();
        let Sources::SplitProducts(inputs) = &products.sources else { unreachable!() };
        let outgoing = inputs.layout().transformed(0);
        for (generation, blocks) in self.phases.iter().enumerate() {
            for (rank, signals) in blocks.iter().enumerate() {
                for (i, ready) in [Completion::Partial(0).index(), SECOND_ROW].into_iter().enumerate() {
                    let invalid = || Error::Invalid {
                        message: format!("invalid row release {i} on block {rank} in generation {generation}"),
                    };
                    let phase = &signals[SECOND_ROW + 1 + i];
                    let ([release], [wait]) = (phase.producers.as_slice(), phase.waits.as_slice()) else {
                        return Err(invalid());
                    };
                    let [join] = self.nodes[*release].predecessors.as_slice() else { return Err(invalid()) };
                    if self.nodes[*release].role != Role::Rows(rank)
                        || self.nodes[*release].generation != generation
                        || self.nodes[*wait].role != Role::Copy(rank)
                        || self.nodes[*wait].generation != (generation + 1).min(self.count - 1)
                    {
                        return Err(invalid());
                    }

                    // The early store ends the first publication. The late publication joins after the outgoing shared
                    // writes, beyond the packed tensor stores.
                    let input = self.row_input(products, generation, rows[i]);
                    let reads = self.accesses.iter().filter(|a| {
                        a.rank == rank
                            && a.mode == AccessMode::Read
                            && !a.storage.tensor
                            && a.storage.range == input.range
                            && self.nodes[a.start].generation == generation
                    });
                    let acquired = signals[ready].waits[0];
                    let published = if i == 0 {
                        reads.clone().any(|a| a.end == *join) && reads.clone().any(|a| precedes(*release, a.start))
                    } else {
                        reads.clone().any(|a| precedes(a.end, *join))
                            && self.accesses.iter().any(|a| {
                                a.rank == rank
                                    && a.end == *join
                                    && a.mode == AccessMode::Write
                                    && !a.storage.tensor
                                    && a.storage.range == outgoing
                            })
                    };
                    if !published
                        || reads.clone().count() != 2 - i
                        || !reads.clone().all(|a| precedes(acquired, a.start))
                    {
                        return Err(invalid());
                    }

                    if let Some(next) = self.phases.get(generation + 1) {
                        let copy = next[rank][ready].producers[0];
                        let [issue] = self.nodes[copy].predecessors.as_slice() else { return Err(invalid()) };
                        if self.nodes[*issue].predecessors.as_slice() != [*wait] {
                            return Err(invalid());
                        }
                    } else {
                        // Both final acquisitions must follow the matrix drain, even if no later transfer would make
                        // reusing a stale phase observable.
                        let prior =
                            if i == 0 { protocol.drain().last().ok_or_else(invalid)?.index() } else { SECOND_ROW + 1 };
                        if !signals[prior]
                            .waits
                            .iter()
                            .any(|&id| self.nodes[id].role == Role::Copy(rank) && precedes(id, *wait))
                        {
                            return Err(invalid());
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// Resolves each wait and proves that every pair of overlapping accesses with a writer is ordered. No edges are
    /// added for conflicts. In particular, a missing wait cannot turn into a valid schedule by visiting the writer
    /// before the reader.
    fn validate(mut self, protocol: &Protocol, products: &DualProducts, summarize: bool) -> Result<Vec<bool>, Error> {
        let invalid = |reason: String| Error::Invalid { message: format!("split-product loop {reason}") };
        if protocol.grouped_copies() {
            let Sources::SplitProducts(inputs) = &products.sources else { unreachable!() };
            self.validate_copy_members(protocol, &inputs.layout())?;
        }
        let physical = |slot| {
            if slot >= SIGNALS { slot as u8 } else { products.placement.slots()[slot] }
        };
        for (generation, blocks) in self.phases.iter().enumerate() {
            for (rank, signals) in blocks.iter().enumerate() {
                for (slot, phase) in signals.iter().enumerate() {
                    if let Some(rows) = protocol.row_copies()
                        && (slot == Completion::Partial(0).index() || slot == SECOND_ROW)
                    {
                        let missing = || {
                            invalid(format!(
                                "requires one local copy and wait on block {rank} barrier {} generation {generation}",
                                physical(slot)
                            ))
                        };
                        let ([end], [wait]) = (phase.producers.as_slice(), phase.waits.as_slice()) else {
                            return Err(missing());
                        };
                        let index = rows[usize::from(slot == SECOND_ROW)];
                        let input = self.row_input(products, generation, index);
                        if self.nodes[*end].role != Role::Copy(rank)
                            || self.nodes[*wait].role != Role::Rows(rank)
                            || self.nodes[*end].generation != generation
                            || self.nodes[*wait].generation != generation
                            || !self.accesses.iter().any(|a| {
                                a.end == *end
                                    && a.rank == rank
                                    && a.mode == AccessMode::Write
                                    && !a.storage.tensor
                                    && a.storage.range == input.range
                            })
                        {
                            return Err(missing());
                        }
                    }
                    if phase.producers.is_empty() && phase.waits.is_empty() && phase.arrivals == 0 {
                        continue;
                    }
                    if slot >= protocol.signal_count() {
                        return Err(invalid("uses an unallocated row barrier".into()));
                    }
                    let expected = protocol.arrivals().get(slot).copied().unwrap_or(1);
                    let slot = physical(slot);
                    if phase.arrivals != expected {
                        return Err(invalid(format!(
                            "has {} arrivals on block {rank} barrier {slot} generation {generation}, \
                             expected {expected}",
                            phase.arrivals,
                        )));
                    }
                    if phase.waits.is_empty()
                        && phase.producers.iter().any(|&index| self.nodes[index].role == Role::Matrix)
                    {
                        return Err(invalid(format!(
                            "exits with a pending matrix commit on block {rank} barrier {slot} generation {generation}",
                        )));
                    }
                    for &wait in &phase.waits {
                        self.nodes[wait].predecessors.extend(&phase.producers);
                    }
                }
            }
        }

        // Compute transitive predecessors in topological order. A pass with no progress exposes a cycle. The bit sets
        // keep the working set proportional to the small prefix needed for the induction.
        let mut resolved = vec![false; self.nodes.len()];
        let words = self.nodes.len().div_ceil(64);
        let mut ancestors = vec![0u64; self.nodes.len() * words];
        let mut remaining = self.nodes.len();
        while remaining != 0 {
            let before = remaining;
            for (index, node) in self.nodes.iter().enumerate() {
                if resolved[index] || node.predecessors.iter().any(|&id| !resolved[id]) {
                    continue;
                }
                for &id in &node.predecessors {
                    for word in 0..words {
                        ancestors[index * words + word] |= ancestors[id * words + word];
                    }
                    ancestors[index * words + id / 64] |= 1 << (id % 64);
                }
                resolved[index] = true;
                remaining -= 1;
            }
            if remaining == before {
                let index = resolved.iter().position(|&done| !done).unwrap();
                let node = &self.nodes[index];
                return Err(invalid(format!(
                    "has a cyclic wait in `{:?}` at generation {}",
                    node.role, node.generation,
                )));
            }
        }

        let precedes = |a: usize, b: usize| ancestors[b * words + a / 64] & (1 << (a % 64)) != 0;

        if protocol.row_releases() {
            self.validate_row_releases(products, protocol, precedes)?;
        }

        for &(issue, signal) in &self.inputs {
            let generation = self.nodes[issue].generation;
            let producers = &self.phases[generation][0][signal.index()].producers;
            if producers.is_empty() || producers.iter().any(|&producer| !precedes(producer, issue)) {
                return Err(invalid(format!(
                    "issues a matrix operation before acquiring `{signal:?}` in generation {generation}",
                )));
            }
        }

        // An uncommitted product has no path to a role's final action.
        let drained = |end| self.last.iter().flatten().any(|&last| precedes(end, last));
        if self.additions.iter().any(|&end| !drained(end)) {
            return Err(invalid("exits with a pending global addition".to_owned()));
        }
        if self.tensor.iter().any(|&end| !drained(end)) {
            return Err(invalid("exits with a pending matrix operation".to_owned()));
        }

        // Translate each complete reservation before comparing lifetimes. Products, row readers and scale copies
        // use offsets relative to one group, so no access can straddle independently placed groups.
        for access in &mut self.accesses {
            if access.storage.tensor {
                let range = &mut access.storage.range;
                if range.start >= range.end
                    || range.end > TENSOR_COLUMNS
                    || range.start / GROUP_COLUMNS != (range.end - 1) / GROUP_COLUMNS
                {
                    return Err(invalid(format!("requires tensor columns `{range:?}` within one 128-column group")));
                }
                let start = products.placement.column(range.start);
                *range = start..start + range.len();
            }
        }

        if protocol.initialize_with_updates() {
            self.validate_initialization(products, protocol.overlapped_stores(), precedes)?;
        }

        let shared = self.rows.end;
        let reduction = products.placement.column(products.reduction_column());
        for (index, access) in self.accesses.iter().enumerate() {
            let limit = if access.storage.tensor { TENSOR_COLUMNS } else { shared };
            if access.storage.range.is_empty() || access.storage.range.end > limit {
                return Err(invalid(format!("accesses storage outside the allocation at `{:?}`", access.storage)));
            }

            if access.start != access.end && !drained(access.end) {
                return Err(invalid(format!("exits with a pending `{:?}` access", self.nodes[access.start].role)));
            }

            for other in &self.accesses[..index] {
                if access.rank != other.rank || !access.storage.overlaps(&other.storage) {
                    continue;
                }

                let a = &self.nodes[access.start];
                let b = &self.nodes[other.start];

                // Order each repeated reader against its own copy two generations earlier. Transitivity then
                // covers conflicts beyond the retained boundary. Other readers may overlap.
                let repeated = a.generation.abs_diff(b.generation) == 2 && a.role == b.role;
                if access.mode == AccessMode::Read && other.mode == AccessMode::Read && !repeated {
                    continue;
                }

                // Orient the pair by issue order, independently of the order in which we visited the roles.
                // If neither issue precedes the other, the reservations cannot be ordered either.
                let (first, second) =
                    if precedes(access.start, other.start) { (access, other) } else { (other, access) };
                let ordered = precedes(first.end, second.start);

                // The row warps read each projection before packing its middle columns. Only the reduction warps
                // read the product that replaces the upper half of one projection.
                let reads_product = match self.nodes[first.start].role {
                    Role::Rows(_) => {
                        self.nodes[second.start].role == Role::Matrix && second.storage.range.start != reduction
                    }
                    Role::Reduction(_) => true,
                    Role::Copy(_) | Role::Matrix | Role::Relay => false,
                };
                if a.generation == b.generation
                    && first.storage.tensor
                    && first.mode == AccessMode::Read
                    && reads_product
                    && matches!(second.mode, AccessMode::Write | AccessMode::Accumulate)
                    && ordered
                {
                    return Err(invalid(format!(
                        "reads `{:?}` in `{:?}` before `{:?}` writes generation {}",
                        first.storage.range, self.nodes[first.start].role, self.nodes[second.start].role, a.generation,
                    )));
                }

                // The same warp issues both products. PTX orders a product's tensor memory A reads before later D
                // writes, even when their shapes differ. Accumulation requires the same address and shape.
                let reuse = first.mode == AccessMode::Read
                    && second.mode == AccessMode::Write
                    && first.storage.tensor
                    && matches!(&products.sources, Sources::SplitProducts(inputs) if inputs.wide());
                let accumulation = second.mode == AccessMode::Accumulate
                    && matches!(first.mode, AccessMode::Write | AccessMode::Accumulate)
                    && access.storage.range == other.storage.range;
                if ordered
                    || (reuse || accumulation)
                        && a.role == Role::Matrix
                        && b.role == Role::Matrix
                        && precedes(first.start, second.start)
                {
                    continue;
                }

                let space = if access.storage.tensor { "tensor columns" } else { "shared bytes" };
                return Err(invalid(format!(
                    "has unordered `{:?}` and `{:?}` accesses to block {} {} `{:?}` at generations {} and {}",
                    a.role, b.role, access.rank, space, access.storage.range, a.generation, b.generation,
                )));
            }
        }

        // Once a generation is complete, all consumers must acquire it before the next completion can change parity.
        for (generation, pair) in self.phases.windows(2).enumerate() {
            for rank in 0..2 {
                for slot in 0..protocol.signal_count() {
                    let phase = &pair[0][rank][slot];
                    let next = &pair[1][rank][slot];
                    if !next.producers.is_empty()
                        && (phase.waits.is_empty()
                            || phase
                                .waits
                                .iter()
                                .any(|&wait| next.producers.iter().any(|&producer| !precedes(wait, producer))))
                    {
                        let slot = physical(slot);
                        return Err(invalid(format!(
                            "reuses block {rank} barrier {slot} before all waits on generation {generation}",
                        )));
                    }
                }
            }
        }

        if !summarize {
            return Ok(Vec::new());
        }

        // Older vertices can be forgotten after their dependencies have been propagated. Both slot permutations are
        // retained so that the next append sees the preceding issue, delayed releases and all surviving reservations.
        let boundary = self
            .nodes
            .iter()
            .enumerate()
            .filter_map(|(i, node)| (node.generation + 2 >= self.count).then_some(i))
            .collect::<Vec<_>>();
        let mut relation = Vec::with_capacity(boundary.len() * boundary.len());
        for &a in &boundary {
            for &b in &boundary {
                relation.push(precedes(a, b));
            }
        }

        Ok(relation)
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;

    use pretty_assertions::assert_eq;

    use ryft_core::bf16;
    use ryft_kernels::{KernelCompiler, KernelCompilerConfiguration, KernelDefinition, KernelSchedule};
    use ryft_mlir::dialects::nvvm::{SharedSpace, Tcgen05FenceKind};
    use ryft_mlir::{Block, Context, Operation, OperationRef, Region, Value};

    use crate::kernels::gpu::lowering::dual::scaled::tests::scaled_definition;
    use crate::kernels::gpu::lowering::dual::tests::{
        bounded_rows_definition, cluster_options, fragment_definition, mixed_definition, paired_rows_definition,
        project_definition, project_rows_definition, scaled_projection_definition, target, terminal_definition,
    };
    use crate::kernels::gpu::lowering::tests::{
        Site, assert_serializes, evaluate, integer_constant, producer, proven_paths, thread_sites,
    };
    use crate::kernels::gpu::lowering::{EntrySchedule, Plan};
    use crate::kernels::gpu::scheduling::split_products::SPLIT_PRODUCT_THREADS;
    use crate::kernels::gpu::scheduling::split_products::tests::{drain_mut, issues_mut, replace_first_panel};
    use crate::kernels::gpu::scheduling::{
        LoopSchedule, LoopWork, MatrixOrder, ProductSchedule, RowPublication, Schedule, SplitProductPlacement,
        TensorColumn, TensorView, WarpAssignments, WarpLayout, WarpRole, WorkLoop, WorkProduct,
    };
    use crate::kernels::gpu::tests::{is_named, named_operations, operations};
    use crate::kernels::gpu::{Compiler, GpuExtension, Launch, Options};

    use super::*;

    /// Lists the sites of one thread from the initialization of the barriers to their retirement. The dependency
    /// graph supplies every action of the two issuing warps. The other warps follow the protocol's steps.
    fn verified_sites(
        products: &DualProducts,
        count: usize,
        rank: usize,
        thread: usize,
        drain: Option<usize>,
    ) -> Vec<Site> {
        let protocol = products.protocol.as_ref().unwrap();
        let placement = &products.placement;
        let roles = products.roles();
        let row_thread = thread.wrapping_sub(roles.rows.start);
        let layout = match &products.sources {
            Sources::SplitProducts(inputs) => Some(inputs.layout()),
            _ => None,
        };
        let wide = layout.as_ref().is_some_and(Layout::wide);
        let other = |name: &str| Site::Other(name.to_owned());
        let shared_release = || other("llvm.nvvm.fence.release.sync_restrict.space.cta.scope.cluster");
        let wait = |signal: Completion, generation: usize| Site::Wait {
            barrier: [rank, signal.index()],
            parity: generation % 2,
            cluster: true,
        };
        let [row_join, reduction_join] = placement.joins().map(usize::from);
        let join = |index, threads| Site::Join { index, threads };
        let rendezvous = [other("gpu.barrier"), other("nvvm.cluster.arrive"), other("nvvm.cluster.wait")];

        let mut sites = Vec::new();
        if thread == 0 {
            let initialize = |(signal, &arrivals)| Site::Initialize { barrier: [rank, signal], arrivals };
            sites.extend(protocol.arrivals().iter().enumerate().map(initialize));
            for slot in SIGNALS..protocol.signal_count() {
                sites.push(Site::Initialize { barrier: [rank, slot], arrivals: 1 });
            }
            sites.push(other("nvvm.fence.mbarrier.init"));
        }
        if row_thread < 128 && (count == 0 || !protocol.initialize_with_updates()) {
            sites.extend([Site::Fence(Tcgen05FenceKind::After), Site::Fence(Tcgen05FenceKind::Before)]);
        }
        sites.push(Site::Publish(SharedSpace::Cta));
        sites.extend(rendezvous.clone());

        if roles.rows.contains(&thread) {
            for generation in 0..count {
                let mut early = protocol.publishes_early();
                for &step in protocol.row_steps() {
                    match step {
                        SplitProductStep::PackProjections if row_thread < 128 => {
                            sites.push(Site::Publish(SharedSpace::Cta))
                        }
                        SplitProductStep::StageRows if products.row_copy_bytes != 0 => {
                            sites.push(wait(Completion::Partial(0), generation));
                        }
                        SplitProductStep::StageRows => sites.push(join(row_join, roles.rows.len())),
                        SplitProductStep::Acquire(signal) => {
                            if protocol.fragment_join() != FragmentJoin::Shared || signal != Completion::Projected(1) {
                                sites.extend([wait(signal, generation), Site::Fence(Tcgen05FenceKind::After)]);
                            }

                            if protocol.row_copies().is_some() && signal == Completion::Projected(1) {
                                sites.push(Site::Wait {
                                    barrier: [rank, SECOND_ROW],
                                    parity: generation % 2,
                                    cluster: true,
                                });
                            }

                            if protocol.fragment_columns().is_some() {
                                continue;
                            }

                            if wide && rank == 0 && signal == Completion::Projected(1) && generation > 0 {
                                sites.push(wait(SOURCE_RELEASED, generation - 1));
                            }

                            if signal == Completion::Projected(1)
                                && protocol.advances_second_projection()
                                && generation > 0
                            {
                                sites.extend([
                                    wait(Completion::Reduced, generation - 1),
                                    Site::Fence(Tcgen05FenceKind::After),
                                ]);
                            }
                        }
                        SplitProductStep::PublishRows if !early && protocol.fragment_columns().is_some() => {
                            for stage in 0..2 {
                                if protocol.fragment_join() != FragmentJoin::Shared {
                                    sites.extend([
                                        Site::Fence(Tcgen05FenceKind::Before),
                                        join(row_join, roles.rows.len()),
                                    ]);
                                }

                                if stage == 0 && generation > 0 {
                                    sites.extend([
                                        wait(Completion::Reduced, generation - 1),
                                        Site::Fence(Tcgen05FenceKind::After),
                                    ]);
                                }
                            }

                            sites.push(Site::Fence(Tcgen05FenceKind::Before));

                            if row_thread.is_multiple_of(32) {
                                sites.push(shared_release());
                                sites
                                    .push(Site::Arrive { barrier: [0, Completion::Partial(1).index()], relaxed: true });
                            }

                            if rank == 0 && generation > 0 {
                                sites.push(wait(SOURCE_RELEASED, generation - 1));
                            }

                            sites.extend([
                                Site::Fence(Tcgen05FenceKind::Before),
                                Site::Publish(SharedSpace::Cta),
                                join(row_join, roles.rows.len()),
                            ]);

                            if protocol.row_releases() && row_thread == 0 {
                                sites.push(Site::Arrive { barrier: [rank, SECOND_ROW + 2], relaxed: false });
                            }
                        }
                        SplitProductStep::PublishRows => {
                            if protocol.reader_handoff() {
                                let release = early && generation > 0;
                                if release && protocol.release_by_warp() {
                                    sites.push(Site::Fence(Tcgen05FenceKind::Before));
                                    if row_thread.is_multiple_of(32) {
                                        sites.push(shared_release());
                                        sites.push(Site::Arrive { barrier: [0, READERS_DONE.index()], relaxed: true });
                                    }
                                }

                                sites.extend([Site::Fence(Tcgen05FenceKind::Before), join(row_join, roles.rows.len())]);

                                if release && !protocol.release_by_warp() && row_thread == 0 {
                                    sites.push(Site::Arrive { barrier: [0, READERS_DONE.index()], relaxed: false });
                                }
                            }

                            if early && protocol.fragment_join() == FragmentJoin::Shared {
                                sites.extend([
                                    wait(Completion::Projected(1), generation),
                                    Site::Fence(Tcgen05FenceKind::After),
                                ]);
                            }

                            sites.push(Site::Fence(Tcgen05FenceKind::Before));

                            if !wide || !early {
                                let space = if layout.is_some() { SharedSpace::Cta } else { SharedSpace::Cluster };
                                sites.push(Site::Publish(space));
                            }

                            sites.push(join(row_join, roles.rows.len()));

                            if protocol.row_releases() && row_thread == 0 {
                                sites.push(Site::Arrive { barrier: [rank, SECOND_ROW + 1], relaxed: false });
                            }

                            early = false;
                        }
                        SplitProductStep::Exchange if row_thread == 128 => {
                            let layout = layout.as_ref().unwrap();
                            let [source, destination] = [1 - rank, rank].map(|rank| layout.quadrant(rank));
                            let bytes = source.len();
                            let received = Completion::Received.index();
                            let peer = 1 - rank;

                            sites.extend([
                                Site::Expect { barrier: [rank, received], bytes },
                                Site::Exchange {
                                    barrier: [peer, received],
                                    destination: [peer, layout.exchange().start + destination.start],
                                    source: layout.transformed(0).start + if wide { 0 } else { source.start },
                                    bytes,
                                },
                            ]);

                            if !wide {
                                sites.push(wait(Completion::Received, generation));
                            }
                        }
                        SplitProductStep::Arrive(Completion::Partial(1)) if protocol.fragment_columns().is_some() => {}
                        SplitProductStep::Arrive(Completion::Ready) if wide => {}
                        SplitProductStep::Arrive(signal) => {
                            let sender = if layout.is_some() && signal == Completion::Ready { 128 } else { 0 };
                            if row_thread == sender {
                                if wide {
                                    sites.push(shared_release());
                                }
                                sites.push(Site::Arrive { barrier: [0, signal.index()], relaxed: wide });
                            }
                        }
                        _ => {}
                    }
                }
            }
        } else if roles.reductions.contains(&thread) {
            let issuer = thread == roles.reductions.start;
            for generation in 0..count {
                sites.extend([wait(Completion::Reduced, generation), Site::Fence(Tcgen05FenceKind::After)]);
                if products.contiguous {
                    sites.push(Site::Fence(Tcgen05FenceKind::Before));
                    sites.push(join(reduction_join, roles.reductions.len()));
                    if issuer {
                        sites.push(shared_release());
                        sites.push(Site::Arrive { barrier: [0, Completion::Released.index()], relaxed: true });
                    }
                    for group in 0..GROUPS {
                        sites.push(Site::Publish(SharedSpace::Cta));
                        sites.push(join(reduction_join, roles.reductions.len()));
                        if issuer {
                            let slot = layout.as_ref().unwrap().exchange().end + group % SLOTS * BYTES;
                            sites.push(Site::Contiguous { slot, bytes: BYTES });
                            sites.push(other("nvvm.cp.async.bulk.commit.group"));
                            sites.push(Site::ReleaseStores { remaining: SLOTS - 1 });
                        }
                        sites.push(join(reduction_join, roles.reductions.len()));
                    }
                    continue;
                }
                let paired = products.sources.paired_reduction();
                let mut staged = false;
                for &step in protocol.reduction_steps() {
                    match step {
                        SplitProductStep::Release => {
                            sites.push(Site::Fence(Tcgen05FenceKind::Before));
                            if paired && issuer {
                                sites.push(Site::WaitStores { reads_only: true });
                            }
                            sites.push(join(reduction_join, roles.reductions.len()));
                            if issuer {
                                if wide {
                                    sites.push(shared_release());
                                }
                                let barrier = [0, Completion::Released.index()];
                                sites.push(Site::Arrive { barrier, relaxed: wide });
                            }
                        }
                        SplitProductStep::Reduce(_) => {
                            if paired {
                                staged = !staged;
                                if staged {
                                    continue;
                                }
                            } else {
                                if issuer {
                                    sites.push(Site::WaitStores { reads_only: true });
                                }
                                sites.push(join(reduction_join, roles.reductions.len()));
                            }
                            sites.extend([
                                Site::Publish(SharedSpace::Cta),
                                join(reduction_join, roles.reductions.len()),
                            ]);
                            if issuer {
                                let reduce = other("llvm.nvvm.cp.async.bulk.tensor.reduce.tile.3d");
                                sites.extend(std::iter::repeat_n(reduce, if paired { 4 } else { 2 }));
                                sites.push(other("nvvm.cp.async.bulk.commit.group"));
                            }
                        }
                        _ => {}
                    }
                }
            }
            if issuer {
                sites.push(Site::WaitStores { reads_only: false });
            }
            sites.push(join(reduction_join, roles.reductions.len()));
        } else if wide && rank == 1 && thread == 32 * roles.relay {
            for generation in 0..count {
                sites.push(wait(Completion::Received, generation));
                sites.push(shared_release());
                sites.push(Site::Arrive { barrier: [0, Completion::Ready.index()], relaxed: true });
                sites.push(Site::Arrive { barrier: [0, SOURCE_RELEASED.index()], relaxed: false });
            }
        } else if count != 0 {
            let graph = protocol.graph(products, count);
            let copies = thread == 32 * roles.copy;
            for (index, node) in graph.nodes.iter().enumerate() {
                let active = if copies {
                    node.role == Role::Copy(rank)
                } else {
                    node.role == Role::Matrix && rank == 0 && thread == 32 * roles.matrix
                };
                if !active {
                    continue;
                }

                // A completion belongs to the site that issued it. Both destinations of a commit follow one site.
                let mut arrivals = Vec::new();
                for (generation, blocks) in graph.phases.iter().enumerate() {
                    for (block, phases) in blocks.iter().enumerate() {
                        for (signal, phase) in phases.iter().enumerate() {
                            let barrier = [block, signal];

                            // Only the matrix issuer waits for a commit of its own, which needs no cluster scope.
                            let cluster =
                                copies || phase.producers.iter().any(|&index| graph.nodes[index].role != Role::Matrix);

                            if phase.waits.contains(&index) {
                                sites.push(Site::Wait { barrier, parity: generation % 2, cluster });
                            }

                            if phase.producers.iter().any(|&end| graph.nodes[end].predecessors.first() == Some(&index))
                            {
                                arrivals.push(barrier);
                            }
                        }
                    }
                }

                let accesses = graph.accesses.iter().filter(|access| access.start == index && access.rank == rank);
                let accesses = accesses.collect::<Vec<_>>();
                let start = |access: &Access| access.storage.range.start;
                let column = |access: &Access| placement.column(access.storage.range.start);
                if copies {
                    if let &[barrier] = arrivals.as_slice() {
                        if barrier[1] == Completion::Partial(0).index() || barrier[1] == SECOND_ROW {
                            let bytes = accesses.iter().map(|access| access.storage.range.len()).sum();
                            sites.push(Site::Expect { barrier, bytes });
                        } else if rank == 0 {
                            let bytes = accesses.iter().map(|access| 2 * access.storage.range.len()).sum();
                            sites.push(Site::Expect { barrier, bytes });
                        }
                        sites.extend(accesses.iter().map(|access| Site::Copy { barrier, destination: start(access) }));
                    }
                } else if let Some(&barrier) = arrivals.first() {
                    let mask = arrivals.iter().map(|[block, _]| 1 << block).sum();
                    sites.push(Site::Commit { barrier, mask });

                    // The last commit of an iteration covers the reduction.
                    if barrier[1] == Completion::Reduced.index() {
                        sites.push(Site::Fence(Tcgen05FenceKind::Before));
                    }
                } else if let [first, second, rest @ ..] = accesses.as_slice() {
                    // Every issue acquires its inputs. The second half of a split update shares those of the first.
                    let partial = |barrier: &[usize; 2]| barrier[1] / 2 == Completion::Partial(0).index() / 2;
                    if !matches!(sites.last(), Some(Site::Commit { barrier, .. }) if partial(barrier)) {
                        sites.push(Site::Fence(Tcgen05FenceKind::After));
                    }
                    if second.mode == AccessMode::Scale {
                        sites.push(Site::CopyScales { source: start(first), column: column(second) });
                        continue;
                    }

                    // An encoded product also reads its scales from tensor memory.
                    let accesses = if first.storage.tensor && !wide { &accesses[1..] } else { &accesses };
                    debug_assert!(!rest.is_empty());
                    for [left, right, output] in accesses.as_chunks::<3>().0 {
                        let left = if left.storage.tensor { column(left) } else { start(left) };
                        sites.push(Site::Product { inputs: [left, start(right)], column: column(output) });
                    }
                }
            }
        }

        let finish_sums = |sites: &mut Vec<Site>| {
            if !roles.rows.contains(&thread) {
                return;
            }
            if !protocol.overlapped_stores() {
                sites.push(Site::Fence(Tcgen05FenceKind::After));
            }
            for sum in protocol.stores() {
                if protocol.overlapped_stores() {
                    if count != 0 {
                        sites.push(wait(Completion::Updated(1 - sum), count - 1));
                    }
                    sites.push(Site::Fence(Tcgen05FenceKind::After));
                }
                if matches!(products.updates[sum].output, SumOutput::Add(_)) {
                    sites.push(Site::Publish(SharedSpace::Cta));
                    sites.push(join(row_join, roles.rows.len()));
                    if row_thread.is_multiple_of(128) {
                        for panel in 0..2 {
                            let bytes = TILE_BYTES / 2;
                            let slot = layout.as_ref().unwrap().fixed(panel) + row_thread / 128 * bytes;
                            sites.push(Site::Contiguous { slot, bytes });
                        }
                        sites.push(other("nvvm.cp.async.bulk.commit.group"));
                        sites.push(Site::WaitStores { reads_only: false });
                    }
                    sites.push(join(row_join, roles.rows.len()));
                }
            }
            sites.push(Site::Fence(Tcgen05FenceKind::Before));
        };
        if protocol.overlapped_stores() {
            finish_sums(&mut sites);
        }
        if let Some(active) = drain {
            if thread >= active {
                sites.push(Site::Exit);
                return sites;
            }
            sites.push(join(0, active));
            sites.extend_from_slice(&rendezvous[1..]);
        } else {
            sites.extend(rendezvous);
        }
        if !protocol.overlapped_stores() {
            finish_sums(&mut sites);
        }
        if thread == 0 {
            sites.extend((0..protocol.signal_count()).map(|signal| Site::Retire { barrier: [rank, signal] }));
        }
        sites
    }

    /// Compares every synchronizing operation of each thread role with the sequence that the proof covers.
    #[track_caller]
    fn assert_emits_verified_sites<Extension: GpuExtension>(
        definition: &KernelDefinition<Extension>,
        schedule: &KernelSchedule,
    ) {
        let options = cluster_options(SPLIT_PRODUCT_THREADS)
            .with_loop_schedule(LoopSchedule::Products(ProductSchedule::SplitProducts));
        check_sites(definition, schedule, options, 2);
    }

    /// Checks that the emitted sites match the verified protocol with the default drain.
    fn check_sites<Extension: GpuExtension>(
        definition: &KernelDefinition<Extension>,
        schedule: &KernelSchedule,
        options: Options,
        maximum: usize,
    ) {
        check_drain(definition, schedule, options, maximum, None)
    }

    /// Checks synchronization for every participating thread, including the requested drain.
    fn check_drain<Extension: GpuExtension>(
        definition: &KernelDefinition<Extension>,
        schedule: &KernelSchedule,
        options: Options,
        maximum: usize,
        drain: Option<usize>,
    ) {
        let kernel = definition.verify().unwrap();
        let target = target();
        let plan = Plan::new(&kernel, &target, &options, schedule).unwrap();
        let EntrySchedule::Dual(products) = plan.entry else { panic!("expected split products") };

        let context = Context::new();
        let module = Compiler.module(&context, &kernel, &target, &options, schedule).unwrap();
        let [launch] = named_operations(&module, "gpu.launch");
        let body = launch.region(0).unwrap().blocks().unwrap().next().unwrap().unwrap();
        let steps = body.operations().unwrap().collect::<Result<Vec<_>, _>>().unwrap();
        let contains = |operation: &OperationRef<'_, '_, '_>, name| {
            let block = operation.region(0).ok().and_then(|region| region.blocks().unwrap().next());
            block.is_some_and(|block| {
                block.unwrap().operations().unwrap().any(|operation| operation.unwrap().name().as_str() == Ok(name))
            })
        };
        let first = steps.iter().rposition(|step| contains(step, "nvvm.mbarrier.init")).unwrap();
        let last = steps.iter().rposition(|step| contains(step, "nvvm.mbarrier.inval")).unwrap();
        let limit = operations(&module)
            .into_iter()
            .skip_while(|operation| operation.name().as_str() != Ok("nvvm.tcgen05.alloc"))
            .find(|operation| operation.name().as_str() == Ok("scf.for"))
            .unwrap()
            .operand_value(1)
            .unwrap();

        let signals = products.protocol.as_ref().unwrap().signal_count();
        let mut slots = products.placement.slots().to_vec();
        slots.extend((SIGNALS..signals).map(|slot| slot as u8));

        // These are all trip counts of the test kernels. Two iterations use both parities and both slot permutations.
        for count in 0..=maximum {
            for rank in 0..2 {
                let threads =
                    products.warp_layout.as_ref().map_or(SPLIT_PRODUCT_THREADS as usize, |l| l.threads_per_block());
                for index in (0..threads).step_by(32).flat_map(|start| [start, start + 1]) {
                    let sites = thread_sites(
                        body,
                        &steps[first..=last],
                        rank,
                        index,
                        products.bytes() - 8 * signals,
                        &slots,
                        Some((limit, count)),
                    );
                    let expected = verified_sites(&products, count, rank, index, drain);
                    assert_eq!(sites, expected, "thread {index} of block {rank} with {count} iterations");
                }
            }
        }
    }

    /// Builds the actual protocol so that a mutation changes a site the emitter consumes.
    fn split_products<Extension: GpuExtension>(definition: KernelDefinition<Extension>) -> Box<DualProducts> {
        let kernel = definition.verify().unwrap();
        let options = cluster_options(SPLIT_PRODUCT_THREADS)
            .with_loop_schedule(LoopSchedule::Products(ProductSchedule::SplitProducts));
        let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(2).unwrap());
        let plan = Plan::new(&kernel, &target(), &options, &schedule).unwrap();
        let EntrySchedule::Dual(products) = plan.entry else { panic!("expected split products") };
        products
    }

    /// Issue the two projections of the next iteration before the current reduction.
    fn advanced_order(step: &WorkLoop<'_>) -> MatrixOrder {
        advance_before(step, &step.body().only_reduction().unwrap().product().unwrap())
    }

    /// A reduction may store the product through a transposed view.
    fn advance_before(step: &WorkLoop<'_>, reduction: &WorkProduct<'_>) -> MatrixOrder {
        let body = step.body();
        MatrixOrder::new(step, |issuer| {
            issuer.wait(Completion::Staged(0))?;
            issuer.wait(Completion::Transformed)?;
            issuer.product(&body.update(1)?.product(), 0)?;
            issuer.wait_previous(Completion::Released)?;
            issuer.advance(&body.product(0)?)?;
            issuer.wait(Completion::Staged(1))?;
            issuer.wait(Completion::Partial(1))?;
            issuer.product(&body.update(0)?.product(), 0)?;
            issuer.advance(&body.product(1)?)?;
            issuer.wait(Completion::Ready)?;
            issuer.product(reduction, 0)?;
            issuer.commit(Completion::Reduced)
        })
        .unwrap()
    }

    /// Dropping one warp, either pre-overwrite wait, or a reader join must invalidate the proof.
    fn check_fragment_dependencies(products: &DualProducts) {
        let protocol = products.protocol.as_ref().unwrap();
        let signal = Completion::Partial(1).index();
        let warps = products.roles().rows.len() / 32;
        assert_eq!(protocol.arrivals()[signal], 2 * warps);
        for rank in 0..2 {
            let role = Role::Rows(rank);
            let mut graph = protocol.graph(products, 3);
            let phase = &mut graph.phases[1][0][signal];
            assert_eq!(phase.producers.iter().filter(|&&id| graph.nodes[id].role == role).count(), warps);
            let missing = phase.producers.iter().position(|&id| graph.nodes[id].role == role).unwrap();
            phase.producers.remove(missing);
            phase.arrivals -= 1;
            let error = graph.validate(protocol, products, false).unwrap_err();
            assert!(error.to_string().contains("arrivals"), "{error}");

            let mut graph = protocol.graph(products, 3);
            let phase = &mut graph.phases[0][rank][Completion::Reduced.index()];
            phase.waits.retain(|&id| graph.nodes[id].role != role);
            let error = graph.validate(protocol, products, false).unwrap_err();
            assert!(error.to_string().contains("unordered"), "{error}");

            // Delay the read until the final row step. The first store would then overwrite unread columns.
            for column in products.projection_columns() {
                let mut graph = protocol.graph(products, 2);
                let read = graph
                    .accesses
                    .iter()
                    .find(|access| {
                        access.mode == AccessMode::Read
                            && access.rank == rank
                            && access.storage.tensor
                            && access.storage.range == (column..column + 32)
                            && graph.nodes[access.start].role == role
                    })
                    .unwrap()
                    .end;
                for node in &mut graph.nodes {
                    node.predecessors.retain(|&id| id != read);
                }
                let last = graph.last[role.index()].unwrap();
                graph.order(read, last);
                let error = graph.validate(protocol, products, false).unwrap_err();
                assert!(error.to_string().contains("unordered"), "{error}");
            }

            // Keep the arrival count but release every warp of this block before the second store has completed.
            let mut graph = protocol.graph(products, 2);
            let column = products.projection_columns()[1];
            let store = graph
                .accesses
                .iter()
                .find(|access| {
                    access.mode == AccessMode::Write
                        && access.rank == rank
                        && access.storage.tensor
                        && access.storage.range == (column..column + 32)
                        && graph.nodes[access.start].role == role
                })
                .unwrap()
                .start;
            for &id in &graph.phases[0][0][signal].producers {
                if graph.nodes[id].role == role {
                    graph.nodes[id].predecessors = vec![store];
                }
            }
            let error = graph.validate(protocol, products, false).unwrap_err();
            assert!(error.to_string().contains("unordered"), "{error}");
        }

        let mut graph = protocol.graph(products, 3);
        graph.phases[0][0][SOURCE_RELEASED.index()].waits.clear();
        let error = graph.validate(protocol, products, false).unwrap_err();
        assert!(error.to_string().contains("unordered"), "{error}");
    }

    /// Move both groups of row warps away from the first thread of the block.
    fn fragment_layout() -> WarpLayout {
        WarpLayout::new(|roles| {
            roles.assign(WarpRole::Reduction, 0..4)?;
            roles.assign(WarpRole::Rows, 4..12)?;
            roles.assign(WarpRole::Matrix, 12..13)?;
            roles.assign(WarpRole::Copy, 13..14)?;
            roles.assign(WarpRole::Relay, 14..15)?;
            roles.assign(WarpRole::Reserve, 15..16)
        })
        .unwrap()
    }

    #[test]
    fn test_protocol_contiguous_reduction() {
        let options = cluster_options(SPLIT_PRODUCT_THREADS)
            .with_loop_schedule(LoopSchedule::Products(ProductSchedule::SplitProducts));
        let schedule = KernelSchedule::new();
        let definition = fragment_definition::<256, 128, 4, 1>();
        let kernel = definition.verify().unwrap();
        let plan = Plan::new(&kernel, &target(), &options, &schedule).unwrap();
        let EntrySchedule::Dual(products) = plan.entry else { panic!("expected split products") };
        assert!(products.contiguous);
        assert!(products.reduction().is_none());
        let protocol = products.protocol.as_ref().unwrap();
        protocol.validate(&products, i32::MAX as usize, true).unwrap();
        check_sites(&definition, &schedule, options.clone(), 4);
        for invalid in [
            fragment_definition::<256, 128, 4, 2>(),
            fragment_definition::<256, 128, 4, 3>(),
            fragment_definition::<256, 128, 4, 4>(),
        ] {
            assert!(Plan::new(&invalid.verify().unwrap(), &target(), &options, &schedule).is_err());
        }

        // Remove the source wait preceding first reuse, then the one preceding loop wrap. A final drain cannot
        // substitute for either of these reader dependencies.
        for rank in 0..2 {
            for index in [0, GROUPS - SLOTS] {
                let mut graph = protocol.graph(&products, 2);
                let read = graph
                    .accesses
                    .iter()
                    .filter(|access| {
                        access.rank == rank
                            && !access.storage.tensor
                            && access.mode == AccessMode::Read
                            && graph.nodes[access.start].role == Role::Reduction(rank)
                    })
                    .nth(index)
                    .unwrap()
                    .end;
                for node in &mut graph.nodes {
                    if node.predecessors.len() > 1 {
                        node.predecessors.retain(|&before| before != read);
                    }
                }
                let reason = graph.validate(protocol, &products, false).unwrap_err();
                assert!(reason.to_string().contains("unordered"), "{reason}");
            }
        }
        let mut graph = protocol.graph(&products, 2);
        let last = *graph.additions.last().unwrap();
        for node in &mut graph.nodes {
            node.predecessors.retain(|&before| before != last);
        }
        let reason = graph.validate(protocol, &products, false).unwrap_err();
        assert!(reason.to_string().contains("pending global addition"), "{reason}");
    }

    #[test]
    fn test_protocol_terminal_accumulations() {
        let options = cluster_options(SPLIT_PRODUCT_THREADS)
            .with_loop_schedule(LoopSchedule::Products(ProductSchedule::SplitProducts));
        let schedule = KernelSchedule::new();
        let valid = terminal_definition::<0>();
        let kernel = valid.verify().unwrap();
        let plan = Plan::new(&kernel, &target(), &options, &schedule).unwrap();
        let EntrySchedule::Dual(products) = plan.entry else { panic!("expected split products") };
        let protocol = products.protocol.as_ref().unwrap();
        protocol.validate(&products, i32::MAX as usize, true).unwrap();
        check_sites(&valid, &schedule, options, 4);
        // A missing wait before the second sum risks overwriting the first source. Redirect that dependency to the final
        // wait so the launch still drains all global writes on exit.
        let mut graph = protocol.graph(&products, 2);
        let waits = graph.additions.len();
        let first = graph.additions[waits - 4];
        let last = graph.additions[waits - 1];
        for node in &mut graph.nodes {
            node.predecessors.retain(|&before| before != first);
            if node.predecessors.contains(&last) {
                node.predecessors.push(first);
            }
        }
        let reason = graph.validate(protocol, &products, false).unwrap_err();
        assert!(reason.to_string().contains("unordered"), "{reason}");

        let mut graph = protocol.graph(&products, 2);
        let last = *graph.additions.last().unwrap();
        for node in &mut graph.nodes {
            node.predecessors.retain(|&before| before != last);
        }
        let reason = graph.validate(protocol, &products, false).unwrap_err();
        assert!(reason.to_string().contains("pending global addition"), "{reason}");
    }

    #[test]
    fn test_protocol_projection_read_release() {
        let definition = bounded_rows_definition::<256, 128, 8>();
        let kernel = definition.verify().unwrap();
        let work = LoopWork::new(&kernel).unwrap();
        let step = work.entry().only_loop().unwrap();
        let body = step.body();
        let first = body.product(0).unwrap();
        let second = body.product(1).unwrap();
        let plan = Schedule::split_products(&step, RowPublication::Early, SplitProductPlacement::default())
            .unwrap()
            .with_matrix_order(advanced_order(&step))
            .unwrap()
            .with_row_fragments([&first, &second], 32)
            .unwrap()
            .with_projection_read_release(&first)
            .unwrap();
        let options = cluster_options(512).with_warp_layout(fragment_layout()).with_loop_schedule(plan);
        let schedule = KernelSchedule::new();
        let plan = Plan::new(&kernel, &target(), &options, &schedule).unwrap();
        let EntrySchedule::Dual(products) = plan.entry else { panic!("expected split products") };
        let protocol = products.protocol.as_ref().unwrap();
        assert!(protocol.release_by_warp());
        assert!(protocol.order().contains("first projection read release per warp"));
        assert_eq!(protocol.arrivals()[READERS_DONE.index()], 16);
        protocol.validate(&products, i32::MAX as usize, true).unwrap();
        assert!(protocol.validate(&products, 2, false).is_err());
        let incomplete = WarpLayout::new(|roles| {
            roles.assign(WarpRole::Reduction, 0..4)?;
            roles.assign(WarpRole::Rows, 4..11)?;
            roles.assign(WarpRole::Matrix, 11..12)?;
            roles.assign(WarpRole::Copy, 12..13)?;
            roles.assign(WarpRole::Reserve, 13..16)
        })
        .unwrap();
        assert!(products.validate_warps(&incomplete).is_err());

        // With n visits there are n - 1 reader releases. The final reduction has no future readers. The first release
        // and the first reuse of its parity must each cover all warps of both ranks.
        let graph = protocol.graph(&products, 4);
        let slot = READERS_DONE.index();
        for (generation, blocks) in graph.phases.iter().enumerate() {
            let phase = &blocks[0][slot];
            assert_eq!(phase.waits.len(), usize::from(generation < 3));
            assert_eq!(phase.arrivals, if generation < 3 { 16 } else { 0 });
            assert_eq!(phase.producers.len(), phase.arrivals);
            for rank in 0..2 {
                let mut readers = Vec::new();
                for &signal in &phase.producers {
                    if graph.nodes[signal].role != Role::Rows(rank) {
                        continue;
                    }
                    let [read] = graph.nodes[signal].predecessors[..] else { panic!("expected one warp") };
                    assert!(!readers.contains(&read));
                    readers.push(read);
                    assert_eq!(graph.nodes[read].generation, generation + 1);
                    let columns = graph
                        .accesses
                        .iter()
                        .filter(|access| access.end == read && access.storage.tensor && access.mode == AccessMode::Read)
                        .map(|access| access.storage.range.start - products.projection_columns()[0])
                        .collect::<Vec<_>>();
                    let offset = if readers.len() <= 4 { 0 } else { 32 };
                    assert_eq!(columns, [offset, offset + 64]);
                }
                assert_eq!(readers.len(), phase.arrivals / 2);
            }
        }
        for generation in [0, 2] {
            let mut graph = protocol.graph(&products, 4);
            graph.phases[generation][0][slot].waits.clear();
            assert!(graph.validate(protocol, &products, false).is_err());

            for rank in 0..2 {
                let mut graph = protocol.graph(&products, 4);
                let phase = &mut graph.phases[generation][0][slot];
                let index = phase.producers.iter().position(|&id| graph.nodes[id].role == Role::Rows(rank)).unwrap();
                let signal = phase.producers.remove(index);
                phase.arrivals -= 1;
                let error = graph.validate(protocol, &products, false).unwrap_err();
                assert!(error.to_string().contains("arrivals"), "{error}");

                // Crediting a neighbor twice leaves the same count but one warp's upper columns unprotected.
                let mut graph = protocol.graph(&products, 4);
                let phase = &mut graph.phases[generation][0][slot];
                phase.producers[index] = phase.producers[index + 1];
                let error = graph.validate(protocol, &products, false).unwrap_err();
                assert!(error.to_string().contains("unordered"), "{error}");

                // Preserve the count but signal before this warp's reads finish. Keep the reads ordered before the
                // packed store so that only the reduction can race them.
                let mut graph = protocol.graph(&products, 4);
                let read = graph.nodes[signal].predecessors[0];
                let join = graph.nodes.iter().position(|node| node.predecessors.contains(&signal)).unwrap();
                graph.nodes[signal].predecessors[0] = graph.nodes[read].predecessors[0];
                graph.order(read, join);
                let error = graph.validate(protocol, &products, false).unwrap_err();
                assert!(error.to_string().contains("unordered"), "{error}");

                // The matrix acquire cannot protect destructive writes from the other row warps.
                let mut graph = protocol.graph(&products, 4);
                graph.nodes[join].predecessors.retain(|&id| id != signal);
                let error = graph.validate(protocol, &products, false).unwrap_err();
                assert!(error.to_string().contains("unordered"), "{error}");
            }
        }

        check_sites(&definition, &schedule, options.clone(), 8);
        let context = Context::new();
        let module = Compiler.module(&context, &kernel, &target(), &options, &schedule).unwrap();
        // Both warp signals need a full mask after the tensor fence. The first one must fall after both loads and
        // before the first packed store, regardless of the generated arithmetic.
        let [read, update] = named_operations(&module, "nvvm.bar.warp.sync");
        for sync in [read, update] {
            let mask = integer_constant(sync.operand_value(0).unwrap());
            assert_eq!(mask as u32, u32::MAX);
        }
        let operations = operations(&module);
        let index = |op| operations.iter().position(|&current| current == op).unwrap();
        let loads = named_operations::<7>(&module, "nvvm.tcgen05.ld");
        let stores = named_operations::<8>(&module, "nvvm.tcgen05.st");
        assert!(index(loads[1]) < index(read) && index(read) < index(stores[4]));
        assert!(index(stores[7]) < index(update));
    }

    #[test]
    fn test_protocol_row_fragments() {
        let definition = bounded_rows_definition::<256, 128, 8>();
        let kernel = definition.verify().unwrap();
        let work = LoopWork::new(&kernel).unwrap();
        let step = work.entry().only_loop().unwrap();
        let body = step.body();
        let first = body.product(0).unwrap();
        let second = body.product(1).unwrap();
        let order = advanced_order(&step);
        let layout = fragment_layout();
        let placement = SplitProductPlacement::sharing_reduction(0, |pins| {
            pins.tensor(TensorView::Projection(0), TensorColumn::new(384)?)?;
            pins.tensor(TensorView::Projection(1), TensorColumn::new(0)?)?;
            pins.tensor(TensorView::Sum(0), TensorColumn::new(128)?)?;
            pins.tensor(TensorView::Sum(1), TensorColumn::new(256)?)
        })
        .unwrap();
        let plan = Schedule::split_products(&step, RowPublication::Early, placement)
            .unwrap()
            .with_matrix_order(order)
            .unwrap();
        let schedule = KernelSchedule::new();
        let options = cluster_options(512).with_warp_layout(layout);
        let update = body.update(1).unwrap().product();
        for pair in [[&second, &first], [&first, &update]] {
            let wrong = options.clone().with_loop_schedule(plan.clone().with_row_fragments(pair, 32).unwrap());
            let error = Plan::new(&kernel, &target(), &wrong, &schedule).err().unwrap();
            assert!(error.to_string().contains("both projections in publication order"), "{error}");
        }
        let ordinary =
            Schedule::split_products(&step, RowPublication::Early, SplitProductPlacement::default()).unwrap();
        let wrong = options.clone().with_loop_schedule(ordinary.with_row_fragments([&first, &second], 32).unwrap());
        let error = Plan::new(&kernel, &target(), &wrong, &schedule).err().unwrap();
        assert!(error.to_string().contains("advancing both dense"), "{error}");

        let plan = plan.with_row_fragments([&first, &second], 32).unwrap();
        let masked = options.clone().with_loop_schedule(plan.clone().with_projection_mask(&first).unwrap());
        let error = Plan::new(&kernel, &target(), &masked, &schedule).err().unwrap();
        assert!(error.to_string().contains("masking requires a single-use projection"), "{error}");

        let joined = options.clone().with_loop_schedule(plan.clone().with_fragment_read_joins().unwrap());
        let options = options.with_loop_schedule(plan);
        let plan = Plan::new(&kernel, &target(), &options, &schedule).unwrap();
        let EntrySchedule::Dual(products) = plan.entry else { panic!("expected split products") };
        let protocol = products.protocol.as_ref().unwrap();
        assert_eq!(protocol.fragment_columns(), Some(32));
        assert_eq!(protocol.fragment_join(), FragmentJoin::AfterEvaluation);
        assert!(!protocol.release_by_warp());
        assert_eq!(protocol.arrivals()[READERS_DONE.index()], 2);
        assert!(protocol.order().contains("32-column row fragments"));
        protocol.validate(&products, i32::MAX as usize, true).unwrap();
        let error = protocol.validate(&products, 2, false).unwrap_err();
        assert!(error.to_string().contains("row fragments require dependency verification"), "{error}");
        check_fragment_dependencies(&products);
        check_sites(&definition, &schedule, options.clone(), 8);

        // Check every transfer in both stages of both projections, including after displacement of the row warps.
        let context = Context::new();
        let module = Compiler.module(&context, &kernel, &target(), &options, &schedule).unwrap();
        let immediate = Compiler.module(&context, &kernel, &target(), &joined, &schedule).unwrap();
        check_sites(&definition, &schedule, joined, 8);
        // Only the second projection needs a shared input here. Each join still separates the tensor load from the
        // destructive store, even when the shared input moves past the join.
        for (variant, expected) in [(&module, ["shared", "tensor", "join"]), (&immediate, ["tensor", "join", "shared"])]
        {
            let stores = named_operations::<8>(variant, "nvvm.tcgen05.st");
            let ops = operations(variant);
            let index = |op| ops.iter().position(|&current| current == op).unwrap();
            for stage in 0..2 {
                let span = &ops[index(stores[5 + stage]) + 1..index(stores[6 + stage])];
                let mut order = Vec::new();
                for op in span {
                    if is_named(op, "llvm.load") {
                        order.push("shared");
                    } else if is_named(op, "nvvm.tcgen05.ld") {
                        order.push("tensor");
                    } else if is_named(op, "llvm.nvvm.barrier.cta.sync.count") && order.contains(&"tensor") {
                        order.push("join");
                    }
                }
                assert_eq!(order, expected);
            }
        }
        // The representative lane may arrive only after all lanes have fenced both stores.
        let [sync] = named_operations(&module, "nvvm.bar.warp.sync");
        let mask = integer_constant(sync.operand_value(0).unwrap());
        assert_eq!(mask as u32, u32::MAX);
        let [launch] = named_operations(&module, "gpu.launch");
        let block = launch.region(0).unwrap().blocks().unwrap().next().unwrap().unwrap();
        let thread = block.argument(3).unwrap().as_ref();
        let loads = named_operations::<7>(&module, "nvvm.tcgen05.ld");
        let stores = named_operations::<8>(&module, "nvvm.tcgen05.st");
        for warp in 0..4 {
            let address = |operation: OperationRef<'_, '_, '_>, group: usize| {
                let lane = group * 128 + warp * 32;
                evaluate(operation.operand_value(0).unwrap(), vec![(thread, lane)]) - ((warp * 32) << 16)
            };
            for (group, reads, writes) in [
                (1, [384, 448, 0, 64, 448, 128, 256], [128, 192, 256, 320, 384, 416, 0, 32]),
                (2, [416, 480, 32, 96, 448, 192, 320], [128, 192, 256, 320, 400, 432, 16, 48]),
            ] {
                for (i, &op) in loads.iter().enumerate() {
                    assert_eq!(address(op, if i == 4 { 0 } else { group }), reads[i]);
                }
                for (i, &op) in stores.iter().enumerate() {
                    assert_eq!(address(op, if i < 4 { 1 } else { group }), writes[i]);
                }
            }
        }
    }

    #[test]
    fn test_protocol_masked_row_fragments() {
        let definition = fragment_definition::<256, 128, 8, 6>();
        let kernel = definition.verify().unwrap();
        let work = LoopWork::new(&kernel).unwrap();
        let step = work.entry().only_loop().unwrap();
        let body = step.body();
        let placement = SplitProductPlacement::sharing_reduction(0, |pins| {
            pins.tensor(TensorView::Projection(0), TensorColumn::new(384)?)?;
            pins.tensor(TensorView::Projection(1), TensorColumn::new(0)?)?;
            pins.tensor(TensorView::Sum(0), TensorColumn::new(128)?)?;
            pins.tensor(TensorView::Sum(1), TensorColumn::new(256)?)
        })
        .unwrap();
        let plan = Schedule::split_products(&step, RowPublication::Early, placement)
            .unwrap()
            .with_matrix_order(advanced_order(&step))
            .unwrap()
            .with_row_fragments([&body.product(0).unwrap(), &body.product(1).unwrap()], 32)
            .unwrap();
        let options = cluster_options(512).with_warp_layout(fragment_layout()).with_loop_schedule(plan);
        let schedule = KernelSchedule::new();

        // The instruction budget covers the row arithmetic of both paths.
        let plan = Plan::new(&kernel, &target(), &options, &schedule).unwrap();
        let EntrySchedule::Dual(products) = plan.entry else { panic!("expected split products") };
        assert_eq!(products.rows.work(), 2 * 1_927);

        let context = Context::new();
        let module = Compiler.module(&context, &kernel, &target(), &options, &schedule).unwrap();

        // Only the path after a failed proof may contain the mask. Each thread owns two fragments of 32 columns.
        let [direct, fallback] = proven_paths(&module);
        let masks = [&direct, &fallback]
            .map(|path| path.iter().filter(|operation| is_named(operation, "arith.select")).count());
        assert_eq!(masks, [0, 64]);

        // Both paths access the same memory and use the same handoffs in the same order.
        let [direct, fallback] = [direct, fallback].map(|path| {
            path.iter()
                .filter_map(|operation| {
                    let name = operation.name().as_str().unwrap().to_string();
                    if name == "llvm.call_intrinsic" {
                        Some(operation.string_attribute("intrin").unwrap().string().as_str().unwrap().to_string())
                    } else {
                        (name.starts_with("nvvm.") || matches!(&*name, "llvm.load" | "llvm.store")).then_some(name)
                    }
                })
                .collect::<Vec<_>>()
        });
        assert!(direct.iter().any(|name| name.contains("mbarrier")));
        assert_eq!(direct, fallback);
    }

    #[test]
    fn test_protocol_overlapped_stores() {
        let definition = terminal_definition::<0>();
        let kernel = definition.verify().unwrap();
        let work = LoopWork::new(&kernel).unwrap();
        let step = work.entry().only_loop().unwrap();
        let body = step.body();
        let plan = Schedule::split_products(&step, RowPublication::Early, SplitProductPlacement::default())
            .unwrap()
            .with_matrix_order(advance_before(&step, &body.product(4).unwrap()))
            .unwrap()
            .with_row_fragments([&body.product(0).unwrap(), &body.product(1).unwrap()], 32)
            .unwrap()
            .initialize_with_updates([&body.update(0).unwrap().product(), &body.update(1).unwrap().product()])
            .unwrap()
            .with_overlapped_stores()
            .unwrap();
        let options = cluster_options(512).with_warp_layout(fragment_layout()).with_loop_schedule(plan);
        let schedule = KernelSchedule::new();
        let plan = Plan::new(&kernel, &target(), &options, &schedule).unwrap();
        let EntrySchedule::Dual(products) = plan.entry else { panic!("expected split products") };
        let protocol = products.protocol.as_ref().unwrap();
        assert!(protocol.overlapped_stores());
        assert_eq!(protocol.stores(), [1, 0]);
        assert!(protocol.validate(&products, 1, false).is_err());
        for bound in [0, 1, 3, i32::MAX as usize] {
            protocol.validate(&products, bound, true).unwrap();
        }
        check_sites(&definition, &schedule, options, 4);

        // Each row group needs its own final acquisition. The copy warp still waits on the same signal, including at
        // the first wrap, so an exit drain alone cannot detect this.
        for count in [1, 3] {
            for rank in 0..2 {
                for slot in 0..2 {
                    let mut graph = protocol.graph(&products, count);
                    let phase = &mut graph.phases[count - 1][rank][Completion::Updated(slot).index()];
                    let total = phase.waits.len();
                    phase.waits.retain(|&id| graph.nodes[id].role != Role::Rows(rank));
                    assert_eq!(phase.waits.len() + 1, total);
                    let reason = graph.validate(protocol, &products, false).unwrap_err();
                    assert!(reason.to_string().contains("final read"), "{reason}");
                }
            }
        }

        // The final reduction still reads its right input. Using it for the first staging panel would require an
        // additional dependency despite the completed update.
        let Sources::SplitProducts(inputs) = &products.sources else { unreachable!() };
        let mut graph = protocol.graph(&products, 3);
        let panel = graph
            .accesses
            .iter_mut()
            .find(|a| {
                !a.storage.tensor && a.mode == AccessMode::Write && graph.nodes[a.start].generation == graph.count
            })
            .unwrap();
        panel.storage.range = inputs.layout().right();
        let reason = graph.validate(protocol, &products, false).unwrap_err();
        assert!(reason.to_string().contains("unordered"), "{reason}");

        let mut graph = protocol.graph(&products, 3);
        let last = *graph.additions.last().unwrap();
        for node in &mut graph.nodes {
            node.predecessors.retain(|&before| before != last);
        }
        let reason = graph.validate(protocol, &products, false).unwrap_err();
        assert!(reason.to_string().contains("pending global addition"), "{reason}");

        let direct = split_products(bounded_rows_definition::<256, 128, 4>());
        let mut invalid = direct.protocol.as_ref().unwrap().clone();
        invalid.configure_initialization();
        invalid.enable_overlapped_stores().unwrap();
        assert!(invalid.validate(&direct, 1, true).is_err());
        let terminal = split_products(terminal_definition::<0>());
        let mut invalid = terminal.protocol.as_ref().unwrap().clone();
        invalid.enable_overlapped_stores().unwrap();
        assert!(invalid.validate(&terminal, 1, true).is_err());
    }

    #[test]
    fn test_protocol_initialize_with_updates() {
        let definition = bounded_rows_definition::<256, 128, 4>();
        let kernel = definition.verify().unwrap();
        let work = LoopWork::new(&kernel).unwrap();
        let step = work.entry().only_loop().unwrap();
        let body = step.body();
        let placement = SplitProductPlacement::sharing_reduction(0, |pins| {
            pins.tensor(TensorView::Projection(0), TensorColumn::new(384)?)?;
            pins.tensor(TensorView::Projection(1), TensorColumn::new(0)?)?;
            pins.tensor(TensorView::Sum(0), TensorColumn::new(128)?)?;
            pins.tensor(TensorView::Sum(1), TensorColumn::new(256)?)
        })
        .unwrap();
        let plan = Schedule::split_products(&step, RowPublication::Early, placement)
            .unwrap()
            .with_matrix_order(advanced_order(&step))
            .unwrap()
            .with_row_fragments([&body.product(0).unwrap(), &body.product(1).unwrap()], 32)
            .unwrap();
        let clear = cluster_options(512).with_warp_layout(fragment_layout()).with_loop_schedule(plan.clone());
        let plan = plan
            .initialize_with_updates([&body.update(0).unwrap().product(), &body.update(1).unwrap().product()])
            .unwrap();
        let schedule = KernelSchedule::new();
        let options = cluster_options(512).with_warp_layout(fragment_layout()).with_loop_schedule(plan);
        let key = |options: &Options| {
            let target = target();
            let report = Compiler.report(&kernel, &target, options, &schedule);
            Compiler.code_generation_key(&target, options, &report).unwrap()
        };
        assert_ne!(key(&clear), key(&options));
        let plan = Plan::new(&kernel, &target(), &options, &schedule).unwrap();
        let EntrySchedule::Dual(products) = plan.entry else { panic!("expected split products") };
        let protocol = products.protocol.as_ref().unwrap();
        assert!(protocol.initialize_with_updates());
        assert!(protocol.validate(&products, 2, false).is_err());
        for bound in [0, 1, i32::MAX as usize] {
            protocol.validate(&products, bound, true).unwrap();
        }
        check_sites(&definition, &schedule, options.clone(), 4);

        // The site trace groups the K slices of one product. Check its actual predicate on each slice, including the
        // third visit where a parity test would overwrite the sum again.
        let context = Context::new();
        let module = Compiler.module(&context, &kernel, &target(), &options, &schedule).unwrap();
        let updates = named_operations::<16>(&module, "llvm.nvvm.tcgen05.mma.tensor");
        for (slot, product) in updates.as_chunks::<8>().0.iter().enumerate() {
            for (slice, op) in product.iter().enumerate() {
                let iteration = op.parent_block().unwrap().unwrap().argument(0).unwrap().as_ref();
                let dst = evaluate(op.operand_value(0).unwrap(), vec![]);
                assert_eq!(dst, products.placement.column(SUM_COLUMNS[1 - slot]));
                for visit in 0..4 {
                    let enabled = evaluate(op.operand_value(4).unwrap(), vec![(iteration, visit)]);
                    assert_eq!(enabled != 0, slice != 0 || visit != 0);
                }
            }
        }

        // The four zero stores are still present under the empty-loop guard. Check their addresses against the same
        // physical groups that the matrix instructions write.
        let [launch] = named_operations(&module, "gpu.launch");
        let block = launch.region(0).unwrap().blocks().unwrap().next().unwrap().unwrap();
        let thread = block.argument(3).unwrap().as_ref();
        let stores = named_operations::<8>(&module, "nvvm.tcgen05.st");
        for (i, op) in stores[..4].iter().enumerate() {
            let dst = evaluate(op.operand_value(0).unwrap(), vec![(thread, products.roles().rows.start)]);
            assert_eq!(dst, products.placement.column(i * 64));
            let value = producer(op.operand_value(1).unwrap());
            assert_eq!(value.name().as_str(), Ok("vector.broadcast"));
            assert_eq!(integer_constant(value.operand_value(0).unwrap()), 0);
        }

        for rank in 0..2 {
            for (sum, column) in SUM_COLUMNS.into_iter().enumerate() {
                let destination = |a: &Access| a.rank == rank && a.storage.tensor && a.storage.range.start == column;
                let mut empty = protocol.graph(&products, 0);
                empty.accesses.retain(|a| !destination(a) || a.mode != AccessMode::Write);
                assert!(empty.validate(protocol, &products, false).is_err());

                for (generation, mode) in [(0, AccessMode::Accumulate), (1, AccessMode::Write)] {
                    let mut graph = protocol.graph(&products, 3);
                    let write = graph
                        .accesses
                        .iter_mut()
                        .find(|a| destination(a) && graph.nodes[a.start].generation == generation)
                        .unwrap();
                    write.mode = mode;
                    assert!(graph.validate(protocol, &products, false).is_err());
                }
                let mut graph = protocol.graph(&products, 2);
                let write = graph.accesses.iter_mut().find(|a| destination(a)).unwrap();
                write.storage.range.end -= 1;
                assert!(graph.validate(protocol, &products, false).is_err());

                let mut graph = protocol.graph(&products, 2);
                graph.phases[1][rank][Completion::Updated(1 - sum).index()].waits.clear();
                assert!(graph.validate(protocol, &products, false).is_err());
            }
        }

        let narrow = split_products(project_definition::<128>());
        let mut invalid = narrow.protocol.as_ref().unwrap().clone();
        invalid.configure_initialization();
        assert!(invalid.validate(&narrow, 1, true).is_err());
    }

    #[test]
    fn test_protocol_row_copies() {
        let definition = paired_rows_definition();
        let kernel = definition.verify().unwrap();
        let work = LoopWork::new(&kernel).unwrap();
        let step = work.entry().only_loop().unwrap();
        let body = step.body();
        let first = body.product(0).unwrap();
        let second = body.product(1).unwrap();
        let plan = Schedule::split_products(&step, RowPublication::Early, SplitProductPlacement::default())
            .unwrap()
            .with_matrix_order(advanced_order(&step))
            .unwrap()
            .with_joint_copy(&second, &body.update(1).unwrap().product())
            .unwrap()
            .with_row_fragments([&first, &second], 32)
            .unwrap()
            .with_row_copies([&body.load(2).unwrap(), &body.load(3).unwrap()])
            .unwrap();
        let released = plan.clone().with_row_releases().unwrap();
        let shared = released.clone().with_shared_fragment_join().unwrap();
        let schedule = KernelSchedule::new();

        // Each fragment adds its own offsets before packing. Only the shared join moves the second fragment's
        // additions ahead of the first packed store. The four initial stores clear the two sums.
        for (choice, interleaved) in [(released.clone(), true), (shared.clone(), false)] {
            let options = cluster_options(512).with_warp_layout(fragment_layout()).with_loop_schedule(choice);
            let context = Context::new();
            let module = Compiler.module(&context, &kernel, &target(), &options, &schedule).unwrap();
            let stores = named_operations::<8>(&module, "nvvm.tcgen05.st");
            let ops = operations(&module);
            let index = |op| ops.iter().position(|&current| current == op).unwrap();
            let adds = |slice: &[_]| slice.iter().any(|op| is_named(op, "arith.addf"));
            assert!(adds(&ops[index(stores[3]) + 1..index(stores[4])]));
            assert_eq!(adds(&ops[index(stores[4]) + 1..index(stores[5])]), interleaved);
        }

        let options = cluster_options(512).with_warp_layout(fragment_layout()).with_loop_schedule(plan);
        let plan = Plan::new(&kernel, &target(), &options, &schedule).unwrap();
        let EntrySchedule::Dual(products) = plan.entry else { panic!("expected split products") };
        let protocol = products.protocol.as_ref().unwrap();
        assert_eq!(protocol.row_copies(), Some([0, 1]));
        assert_eq!(protocol.signal_count(), SIGNALS + 1);
        for bound in [0, 1, i32::MAX as usize] {
            protocol.validate(&products, bound, true).unwrap();
        }
        assert!(protocol.validate(&products, 2, false).is_err());
        check_sites(&definition, &schedule, options, 7);

        let mut duplicate = protocol.clone();
        duplicate.configure_rows([1, 1]);
        assert!(duplicate.validate(&products, 1, true).is_err());

        let graph = protocol.graph(&products, 4);
        let row_slots = [Completion::Partial(0).index(), SECOND_ROW];
        for rank in 0..2 {
            for (i, slot) in row_slots.into_iter().enumerate() {
                for (generation, blocks) in graph.phases.iter().enumerate() {
                    let projected = &blocks[0][Completion::Load(0, i).index()];
                    let transfer =
                        *projected.producers.iter().find(|&&id| graph.nodes[id].role == Role::Copy(rank)).unwrap();
                    let row = &blocks[rank][slot];
                    let start = graph.nodes[row.producers[0]].predecessors[0];
                    let mut previous = graph.nodes[start].predecessors[0];
                    if generation != 0 {
                        let release = &graph.phases[generation - 1][rank][Completion::Updated(i).index()];
                        assert_eq!(release.waits, [previous]);
                        previous = graph.nodes[previous].predecessors[0];
                    }
                    assert_eq!(previous, graph.nodes[transfer].predecessors[0]);
                }

                // The final phase must be acquired even when no later copy reuses it.
                let mut graph = protocol.graph(&products, 3);
                graph.phases[2][rank][slot].waits.clear();
                assert!(graph.validate(protocol, &products, false).is_err());

                // The projection's completion alone cannot protect the local barrier's parity.
                let mut graph = protocol.graph(&products, 3);
                graph.phases[0][rank][Completion::Updated(i).index()].waits.clear();
                assert!(graph.validate(protocol, &products, false).is_err());
            }

            // The early transfer can overlap the late pass of the previous iteration. A store into the previous slot
            // would race a possible second read of the first input.
            let mut graph = protocol.graph(&products, 2);
            let end = graph.phases[1][rank][row_slots[0]].producers[0];
            let start = graph.nodes[end].predecessors[0];
            graph.write(start, end, rank, graph.row_input(&products, 0, 0));
            let error = graph.validate(protocol, &products, false).unwrap_err();
            assert!(error.to_string().contains("unordered"), "{error}");
        }

        let options = cluster_options(512).with_warp_layout(fragment_layout()).with_loop_schedule(released);
        let plan = Plan::new(&kernel, &target(), &options, &schedule).unwrap();
        let EntrySchedule::Dual(released) = plan.entry else { panic!("expected split products") };
        let protocol = released.protocol.as_ref().unwrap();
        assert!(protocol.row_releases());
        assert_eq!(protocol.signal_count(), SIGNALS + 3);
        assert_eq!(released.bytes(), products.bytes() + 16);
        for bound in [0, 1, i32::MAX as usize] {
            protocol.validate(&released, bound, true).unwrap();
        }
        for rank in 0..2 {
            for signal in [SECOND_ROW + 1, SECOND_ROW + 2] {
                for generation in 0..3 {
                    let mut graph = protocol.graph(&released, 3);
                    graph.phases[generation][rank][signal].waits.clear();
                    assert!(graph.validate(protocol, &released, false).is_err());
                    let mut graph = protocol.graph(&released, 3);
                    graph.phases[generation][rank][signal].producers.clear();
                    assert!(graph.validate(protocol, &released, false).is_err());
                }
            }
            // Releasing the first completion does not permit overwriting its payload.
            let mut graph = protocol.graph(&released, 2);
            let end = graph.phases[1][rank][row_slots[0]].producers[0];
            let start = graph.nodes[end].predecessors[0];
            graph.write(start, end, rank, graph.row_input(&released, 0, 0));
            assert!(graph.validate(protocol, &released, false).is_err());
        }
        check_sites(&definition, &schedule, options, 7);

        let options = cluster_options(512).with_warp_layout(fragment_layout()).with_loop_schedule(shared);
        let plan = Plan::new(&kernel, &target(), &options, &schedule).unwrap();
        let EntrySchedule::Dual(shared) = plan.entry else { panic!("expected split products") };
        let protocol = shared.protocol.as_ref().unwrap();
        assert_eq!(protocol.fragment_join(), FragmentJoin::Shared);
        for bound in [0, 1, i32::MAX as usize] {
            protocol.validate(&shared, bound, true).unwrap();
        }
        check_sites(&definition, &schedule, options, 7);

        // Neither a late statistic nor an earlier publication substitutes for the second projection's acquire.
        for rank in 0..2 {
            for generation in 0..3 {
                for slot in [Completion::Projected(1).index(), SECOND_ROW] {
                    let mut graph = protocol.graph(&shared, 3);
                    graph.phases[generation][rank][slot].waits.retain(|&id| graph.nodes[id].role != Role::Rows(rank));
                    assert!(graph.validate(protocol, &shared, false).is_err());
                }
            }
        }
    }

    #[test]
    fn test_protocol_copy_transactions() {
        let definition = bounded_rows_definition::<256, 128, 8>();
        let kernel = definition.verify().unwrap();
        let work = LoopWork::new(&kernel).unwrap();
        let step = work.entry().only_loop().unwrap();
        let plan = Schedule::split_products(&step, RowPublication::Early, SplitProductPlacement::default()).unwrap();
        let options = cluster_options(SPLIT_PRODUCT_THREADS)
            .with_loop_schedule(plan.with_matrix_order(advanced_order(&step)).unwrap());
        let schedule = KernelSchedule::new();
        let plan = Plan::new(&kernel, &target(), &options, &schedule).unwrap();
        let EntrySchedule::Dual(products) = plan.entry else { panic!("expected split products") };
        let original = products.protocol.as_ref().unwrap();
        for (first, joint) in [([true, false], [None, None]), ([false; 2], [None, Some(0)])] {
            let mut protocol = original.clone();
            protocol.configure_copies(first, joint, false).unwrap();
            protocol.validate(&products, i32::MAX as usize, true).unwrap();
            assert!(protocol.validate(&products, 2, false).is_err());
        }

        let mut protocol = original.clone();
        protocol.configure_copies([true; 2], [None, Some(0)], true).unwrap();
        for bound in [0, 1, i32::MAX as usize] {
            protocol.validate(&products, bound, true).unwrap();
        }
        let right = protocol.reduction_copy().unwrap();
        let joint = Completion::Load(0, 1);
        assert_eq!(right, Completion::Staged(0));
        assert_eq!(protocol.update_completion(0), joint);
        assert_eq!(protocol.update_completion(1), Completion::Staged(1));

        let graph = protocol.graph(&products, 4);
        for (generation, blocks) in graph.phases.iter().enumerate() {
            let initial = usize::from(generation == 0);
            assert_eq!(blocks[0][right.index()].arrivals, initial);
            assert_eq!(blocks[0][right.index()].waits.len(), initial);
            for rank in 0..2 {
                let producer = |signal: Completion| {
                    *blocks[0][signal.index()]
                        .producers
                        .iter()
                        .find(|&&i| graph.nodes[i].role == Role::Copy(rank))
                        .unwrap()
                };
                let bytes = |signal| {
                    let end = producer(signal);
                    graph
                        .accesses
                        .iter()
                        .filter(|a| a.end == end && a.rank == rank && a.mode == AccessMode::Write)
                        .map(|a| 2 * a.storage.range.len())
                        .sum::<usize>()
                };
                assert_eq!(bytes(Completion::Load(0, 0)), 32768 + 65536 * initial);
                assert_eq!(bytes(joint), 65536 + 65536 * initial);
                if generation == 0 {
                    assert_eq!(bytes(right), 65536);
                }

                // The local row transfer still starts immediately after the joint copy issues.
                let rows = &blocks[rank][Completion::Partial(0).index()];
                assert_eq!(rows.arrivals, 1);
                let row_start = graph.nodes[rows.producers[0]].predecessors[0];
                let joint_start = graph.nodes[producer(joint)].predecessors[0];
                assert_eq!(graph.nodes[row_start].predecessors, [joint_start]);
            }
        }

        // A cropped panel has a valid individual byte count but does not cover the selected destination.
        let mut cropped = protocol.clone();
        let panel = cropped.projections()[0].matrix().panel([32, 128]);
        replace_first_panel(&mut cropped, panel, 2 * panel.bytes());
        let error = cropped.validate(&products, 1, true).unwrap_err();
        assert!(matches!(error, Error::Synchronization(SynchronizationError::Copy { .. })));

        // The peer contributes no arrival count. A missing member must still invalidate the transaction.
        let mut graph = protocol.graph(&products, 3);
        let phase = &graph.phases[1][0][joint.index()];
        let peer = *phase.producers.iter().find(|&&i| graph.nodes[i].role == Role::Copy(1)).unwrap();
        let update = graph.accesses.iter().rposition(|access| access.end == peer).unwrap();
        graph.accesses.remove(update);
        let error = graph.validate(&protocol, &products, false).unwrap_err();
        assert!(error.to_string().contains("incomplete copy transaction"), "{error}");

        let mut graph = protocol.graph(&products, 3);
        graph.phases[0][0][right.index()].waits.clear();
        let error = graph.validate(&protocol, &products, false).unwrap_err();
        assert!(error.to_string().contains("before acquiring"), "{error}");

        // Acquiring the projection alone does not free the update's destination on either rank.
        for rank in 0..2 {
            let mut graph = protocol.graph(&products, 3);
            let phase = &mut graph.phases[0][rank][Completion::Updated(0).index()];
            phase.waits.retain(|&id| graph.nodes[id].role != Role::Copy(rank));
            assert!(graph.validate(&protocol, &products, false).is_err());
        }
    }

    #[test]
    fn test_protocol_advanced_projections() {
        let definition = bounded_rows_definition::<256, 128, 8>();
        let kernel = definition.verify().unwrap();
        let work = LoopWork::new(&kernel).unwrap();
        let step = work.entry().only_loop().unwrap();
        let plan = Schedule::split_products(&step, RowPublication::Early, SplitProductPlacement::default()).unwrap();
        let order = advanced_order(&step);
        let options =
            cluster_options(SPLIT_PRODUCT_THREADS).with_loop_schedule(plan.with_matrix_order(order.clone()).unwrap());
        let schedule = KernelSchedule::new();
        let plan = Plan::new(&kernel, &target(), &options, &schedule).unwrap();
        let EntrySchedule::Dual(products) = plan.entry else { panic!("expected split products") };
        let protocol = products.protocol.as_ref().unwrap();
        assert!(protocol.reader_handoff());
        assert_eq!(products.packed_offset(), 0);
        assert_eq!(products.reduction_column(), products.projection_columns()[0] + 64);
        protocol.validate(&products, i32::MAX as usize, true).unwrap();
        check_sites(&definition, &schedule, options.clone(), 8);
        let assign = |layout: &mut WarpAssignments, reversed: bool| {
            layout.assign(WarpRole::Reduction, 0..4)?;
            layout.assign(WarpRole::Rows, 4..12)?;
            layout.assign(WarpRole::Matrix, if reversed { 13..14 } else { 12..13 })?;
            layout.assign(WarpRole::Copy, if reversed { 12..13 } else { 13..14 })?;
            layout.assign(WarpRole::Relay, 14..15)?;
            layout.assign(WarpRole::Reserve, 15..16)
        };
        let plan_for = |reversed: bool, idle: Option<u16>| {
            WarpLayout::new(|layout| {
                assign(layout, reversed)?;
                match idle {
                    None => Ok(()),
                    // SAFETY: This test inspects the compiled layout without launching it.
                    Some(0) => unsafe { layout.registers([136, 136, 136, 104]) },
                    Some(idle) => {
                        let mut limits = [136; 16];
                        limits[12..15].fill(104);
                        limits[15] = idle;
                        // SAFETY: The test never executes the non-uniform request, which violates the PTX contract.
                        unsafe { layout.experimental_warp_registers(128, limits) }
                    }
                }
            })
            .unwrap()
        };
        for reversed in [false, true] {
            let layout = plan_for(reversed, None);
            let options = options
                .clone()
                .with_launch(
                    Launch::new(layout.threads_per_block() as u32).unwrap().with_blocks_per_cluster(2).unwrap(),
                )
                .with_warp_layout(layout);
            check_sites(&definition, &schedule, options, 8);
        }
        for idle in [0, 104, 24] {
            let requested = options
                .clone()
                .with_launch(Launch::new(512).unwrap().with_blocks_per_cluster(2).unwrap())
                .with_warp_layout(plan_for(false, Some(idle)));
            check_drain(&definition, &schedule, requested.clone(), 8, Some(480));
            let context = Context::new();
            let module = Compiler.module(&context, &kernel, &target(), &requested, &schedule).unwrap();
            assert!(module.verify().unwrap());
            let [launch] = named_operations(&module, "gpu.launch");
            let [_] = named_operations(&module, "nvvm.exit");
            let mut requests = Vec::new();
            let mut joins = 0;
            let mut drains = 0;
            for op in operations(&module) {
                match op.name().as_str().unwrap() {
                    "nvvm.setmaxregister" => {
                        requests.push(op.integer_attribute("regCount").unwrap().signless_value());
                        let parent = op.parent_operation().unwrap().unwrap();
                        assert_eq!(parent.name().as_str(), Ok("scf.if"));
                        let path = op.parent_block().unwrap().unwrap();
                        let children = path.operations().unwrap().map(Result::unwrap).collect::<Vec<_>>();
                        assert_eq!(children[0], op);
                        if requests.last() == Some(&24) {
                            assert_eq!(children.len(), 3);
                            assert_eq!(children[1].name().as_str(), Ok("nvvm.exit"));
                        } else {
                            assert!(children.iter().any(|child| child.name().as_str() == Ok("scf.if")));
                        }
                    }
                    "llvm.call_intrinsic"
                        if op.string_attribute("intrin").unwrap().string().as_str()
                            == Ok("llvm.nvvm.barrier.cta.sync.count") =>
                    {
                        if integer_constant(op.operand_value(0).unwrap()) == 0 {
                            assert_eq!(integer_constant(op.operand_value(1).unwrap()), 480);
                            drains += 1;
                        }
                    }
                    name if name.starts_with("nvvm.cluster.") || name == "gpu.barrier" => {
                        assert_eq!(op.parent_operation().unwrap().unwrap(), launch);
                        joins += 1;
                    }
                    _ => {}
                }
            }
            assert!(joins > 0);
            assert_eq!(drains, 3);
            assert_eq!(requests, if idle == 24 { vec![136, 104, 24] } else { vec![136, 104] });
            assert_serializes(&module);
        }
        // Rows span two different budgets. Redistribute before the common setup instead of selecting the path of the
        // first row warp for the entire role.
        let layout = WarpLayout::new(|layout| {
            assign(layout, false)?;
            // SAFETY: Emit and inspect the module without launching it.
            unsafe { layout.registers([136, 144, 128, 104]) }
        })
        .unwrap();
        let fallback = options
            .clone()
            .with_launch(Launch::new(512).unwrap().with_blocks_per_cluster(2).unwrap())
            .with_warp_layout(layout);
        check_sites(&definition, &schedule, fallback.clone(), 8);
        let context = Context::new();
        let module = Compiler.module(&context, &kernel, &target(), &fallback, &schedule).unwrap();
        let before_setup = operations(&module)
            .into_iter()
            .take_while(|op| op.name().as_str() != Ok("gpu.barrier"))
            .filter(|op| op.name().as_str() == Ok("nvvm.setmaxregister"))
            .map(|op| op.integer_attribute("regCount").unwrap().signless_value())
            .collect::<Vec<_>>();
        assert_eq!(before_setup, [136, 144, 104]);

        // Displace every group and put the second projection below the first. The reduction must occupy the upper half
        // released by the first projection, regardless of physical order.
        let pinned = |alias, issuer| {
            let placement = SplitProductPlacement::sharing_reduction(alias, |pins| {
                pins.matrix_warp(issuer)?;
                pins.tensor(TensorView::Projection(0), TensorColumn::new(384)?)?;
                pins.tensor(TensorView::Projection(1), TensorColumn::new(0)?)?;
                pins.tensor(TensorView::Sum(0), TensorColumn::new(128)?)?;
                pins.tensor(TensorView::Sum(1), TensorColumn::new(256)?)
            })
            .unwrap();
            let plan = Schedule::split_products(&step, RowPublication::Early, placement).unwrap();
            cluster_options(512)
                .with_warp_layout(plan_for(false, None))
                .with_loop_schedule(plan.with_matrix_order(order.clone()).unwrap())
        };
        let relocated = pinned(0, 12);
        let plan = Plan::new(&kernel, &target(), &relocated, &schedule).unwrap();
        let EntrySchedule::Dual(moved) = plan.entry else { panic!("expected split products") };
        assert!(moved.placement(0).contains("sums at [128, 256], projections at [384, 0], reduction at 448"));
        let proof = moved.protocol.as_ref().unwrap();
        proof.validate(&moved, i32::MAX as usize, true).unwrap();
        assert!(proof.validate(&moved, 2, false).is_err());
        check_sites(&definition, &schedule, relocated.clone(), 8);
        let context = Context::new();
        let module = Compiler.module(&context, &kernel, &target(), &relocated, &schedule).unwrap();
        let [launch] = named_operations(&module, "gpu.launch");
        let block = launch.region(0).unwrap().blocks().unwrap().next().unwrap().unwrap();
        let thread = block.argument(3).unwrap().as_ref();
        // Check every emitted tensor memory transfer separately from the matrix and barrier sites. The first four
        // stores clear the sums. The reduction uses the load between rows and outputs.
        let loads = named_operations::<8>(&module, "nvvm.tcgen05.ld");
        let stores = named_operations::<6>(&module, "nvvm.tcgen05.st");
        for warp in 0..4 {
            let address = |operation: OperationRef<'_, '_, '_>, group: usize| {
                let lane = group * 128 + warp * 32;
                evaluate(operation.operand_value(0).unwrap(), vec![(thread, lane)]) - ((warp * 32) << 16)
            };
            for (group, reads, writes) in [
                (1, [384, 0, 16, 32, 48, 448, 128, 256], [128, 192, 256, 320, 384, 0]),
                (2, [448, 64, 80, 96, 112, 448, 192, 320], [128, 192, 256, 320, 416, 32]),
            ] {
                for (i, &op) in loads.iter().enumerate() {
                    assert_eq!(address(op, if i == 5 { 0 } else { group }), reads[i]);
                }
                for (i, &op) in stores.iter().enumerate() {
                    assert_eq!(address(op, if i < 4 { 1 } else { group }), writes[i]);
                }
            }
        }
        for (invalid, reason) in [
            (pinned(1, 12), "matrix order requires reduction storage in projection 0"),
            (pinned(0, 13), "warp assignments conflict with the pinned issuer warps"),
        ] {
            let error = Plan::new(&kernel, &target(), &invalid, &schedule).err().unwrap();
            assert!(error.to_string().contains(reason), "{error}");
        }
        let misaligned = WarpLayout::new(|layout| {
            layout.assign(WarpRole::Matrix, 0..1)?;
            layout.assign(WarpRole::Rows, 1..9)?;
            layout.assign(WarpRole::Reduction, 9..13)?;
            layout.assign(WarpRole::Copy, 13..14)?;
            Ok(())
        })
        .unwrap();
        assert!(products.validate_warps(&misaligned).is_err());

        let mut graph = protocol.graph(&products, 2);
        graph.phases[0][0][READERS_DONE.index()].waits.clear();
        assert!(graph.validate(protocol, &products, false).is_err());
        let mut graph = protocol.graph(&products, 3);
        graph.phases[0][0][Completion::Released.index()].waits.clear();
        assert!(graph.validate(protocol, &products, false).is_err());
        for rank in 0..2 {
            let mut graph = protocol.graph(&products, 3);
            let phase = &mut graph.phases[0][rank][Completion::Reduced.index()];
            phase.waits.retain(|&i| graph.nodes[i].role != Role::Rows(rank));
            assert!(graph.validate(protocol, &products, false).is_err());
        }
    }

    #[test]
    fn test_protocol_graph_emitted_sites() {
        let schedule = KernelSchedule::new();
        assert_emits_verified_sites(&project_definition::<128>(), &schedule);
        assert_emits_verified_sites(&project_definition::<256>(), &schedule);
        assert_emits_verified_sites(&project_definition::<512>(), &schedule);
        assert_emits_verified_sites(&mixed_definition::<bf16>(), &schedule);
        assert_emits_verified_sites(&scaled_projection_definition(), &schedule);
        assert_emits_verified_sites(&scaled_definition::<0>(), &schedule);

        // Exercise both copy orders with row prefetch, then the compact layout with synchronous row staging.
        let wide = project_rows_definition::<256, 128>();
        assert_emits_verified_sites(&wide, &schedule);
        for limit in [220 * 1024, 200 * 1024] {
            assert_emits_verified_sites(&wide, &KernelSchedule::new().with_maximum_scratch_bytes(limit));
        }
    }

    #[test]
    fn test_protocol_validate() {
        // Both widths advance the first projection. Only the narrower tile advances the second projection
        // between the second update and the reduction.
        for (products, split) in
            [(split_products(project_definition::<128>()), false), (split_products(project_definition::<256>()), true)]
        {
            let protocol = products.protocol.as_ref().unwrap();
            assert!(protocol.publishes_early());
            assert_eq!(protocol.split(), split);

            let [
                updates @ ..,
                Issue::Wait(CopyWait::Previous(Completion::Released)),
                Issue::Reduce,
                Issue::Commit { complete: Completion::Reduced },
            ] = protocol.issues()
            else {
                panic!()
            };
            let updates = match updates {
                [Issue::Project { index: 1, advance: false, .. }, updates @ ..] if split => updates,
                [updates @ .., Issue::Project { index: 1, advance: true, .. }] if !split => updates,
                _ => panic!(),
            };
            assert!(matches!(
                updates,
                [
                    Issue::Wait(CopyWait::Current(Completion::Staged(0))),
                    Issue::Wait(CopyWait::Current(Completion::Transformed)),
                    Issue::Update { slot: 0 },
                    Issue::Project { index: 0, advance: true, .. },
                    Issue::Wait(CopyWait::Current(Completion::Staged(1))),
                    Issue::Wait(CopyWait::Current(Completion::Ready)),
                    Issue::Update { slot: 1 },
                ]
            ));

            assert_eq!(
                protocol.row_steps(),
                [
                    SplitProductStep::StageRows,
                    SplitProductStep::Acquire(Completion::Projected(0)),
                    SplitProductStep::PublishRows,
                    SplitProductStep::Arrive(Completion::Transformed),
                    SplitProductStep::Acquire(Completion::Projected(1)),
                    SplitProductStep::PublishRows,
                    SplitProductStep::Exchange,
                    SplitProductStep::Arrive(Completion::Ready),
                ],
            );
            for bound in [0, i32::MAX as usize] {
                protocol.validate(&products, bound, true).unwrap();
            }

            // Delaying publication also removes the prologue and the lookahead.
            let protocol = Protocol::new(&products, false, None);
            assert!(!protocol.issues().iter().any(|issue| matches!(issue, Issue::Project { advance: true, .. })));
            protocol.validate(&products, i32::MAX as usize, true).unwrap();
        }

        // The boundary also repeats for the remaining width and for block-scaled products.
        for products in [
            split_products(project_definition::<512>()),
            split_products(mixed_definition::<bf16>()),
            split_products(scaled_projection_definition()),
            split_products(scaled_definition::<0>()),
        ] {
            products.protocol.as_ref().unwrap().validate(&products, i32::MAX as usize, true).unwrap();
        }
    }

    #[test]
    fn test_protocol_validate_arrivals() {
        let products = split_products(project_definition::<256>());
        let mut protocol = products.protocol.as_ref().unwrap().clone();
        let first = protocol.projections()[0];
        replace_first_panel(&mut protocol, first.matrix(), first.bytes() - 16);
        assert!(matches!(
            protocol.validate(&products, 1, true),
            Err(Error::Synchronization(SynchronizationError::Copy { instruction, reason }))
                if instruction == products.id && reason == "requires matching transaction bytes from both copy warps",
        ));

        // Remove the contribution of the peer to the barrier that joins both blocks.
        let protocol = products.protocol.as_ref().unwrap();
        let mut graph = protocol.graph(&products, 1);
        let ready = &mut graph.phases[0][0][Completion::Ready.index()];
        ready.arrivals -= 1;
        ready.producers.pop().unwrap();
        let error = graph.validate(protocol, &products, false).unwrap_err();
        let expected = "split-product loop has 1 arrivals on block 0 barrier 13 generation 0, expected 2";
        assert!(matches!(error, Error::Invalid { message } if message == expected));

        // Drop or repeat the commit of the reduction.
        for (commits, arrivals) in [(0, 0), (2, 2)] {
            let mut protocol = products.protocol.as_ref().unwrap().clone();
            let issues = issues_mut(&mut protocol);
            let commit = issues.pop().unwrap();
            issues.extend(std::iter::repeat_n(commit, commits));
            let error = protocol.validate(&products, 1, true).unwrap_err();
            let expected =
                format!("split-product loop has {arrivals} arrivals on block 0 barrier 14 generation 0, expected 1");
            assert!(matches!(error, Error::Invalid { message } if message == expected));
        }
    }

    #[test]
    fn test_protocol_validate_drain() {
        let products = split_products(mixed_definition::<bf16>());

        // With early publication the row warps already acquire the first projection. Otherwise the last copy
        // iteration must drain its notification. Waiting on later commits only guarantees that the data is ready.
        let early = products.protocol.as_ref().unwrap();
        assert_eq!(early.drain(), [Completion::Updated(0), Completion::Updated(1)]);

        let mut delayed = Protocol::new(&products, false, None);
        delayed.validate(&products, i32::MAX as usize, true).unwrap();

        drain_mut(&mut delayed).retain(|&completion| completion != Completion::Projected(0));
        let error = delayed.validate(&products, 1, true).unwrap_err();
        let expected = "split-product loop exits with a pending matrix commit on block 0 barrier 8 generation 0";
        assert!(matches!(error, Error::Invalid { message } if message == expected));

        // No role waits for the first half of a narrow update or for the last updates of a loop without a drain.
        let narrow = split_products(project_definition::<128>());
        let mut extra = narrow.protocol.as_ref().unwrap().clone();
        issues_mut(&mut extra).push(Issue::Commit { complete: Completion::Partial(0) });
        let split = split_products(project_definition::<256>());
        let mut undrained = split.protocol.as_ref().unwrap().clone();
        drain_mut(&mut undrained).clear();
        for (products, protocol) in [(&narrow, extra), (&split, undrained)] {
            let error = protocol.validate(products, 1, true).unwrap_err();
            let expected = "split-product loop exits with a pending matrix commit on block 0 barrier 6 generation 0";
            assert!(matches!(error, Error::Invalid { message } if message == expected));
        }
    }

    #[test]
    fn test_protocol_validate_reuse() {
        let products = split_products(project_definition::<256>());
        let scaled = split_products(scaled_definition::<0>());

        // Both the next reduction and the next scale copy reuse the preceding reduction's tensor columns.
        for schedule in [&products, &scaled] {
            let mut protocol = schedule.protocol.as_ref().unwrap().clone();
            issues_mut(&mut protocol)
                .retain(|issue| !matches!(issue, Issue::Wait(CopyWait::Previous(Completion::Released))));
            let error = protocol.validate(schedule, 2, true).unwrap_err();
            let expected = "split-product loop has unordered `Reduction(0)` and `Matrix` accesses to block 0 tensor \
                 columns `384..448` at generations 0 and 1";
            assert!(matches!(error, Error::Invalid { message } if message == expected));
        }

        // Advancing both projections lets the row warps overwrite the exchange tile unless they also wait
        // for the preceding reduction. Leave the reduction warps' own waits intact.
        let narrow = split_products(project_definition::<128>());
        let protocol = narrow.protocol.as_ref().unwrap();
        let mut graph = protocol.graph(&narrow, 2);
        for block in &mut graph.phases[0] {
            block[Completion::Reduced.index()]
                .waits
                .retain(|&node| !matches!(graph.nodes[node].role, Role::Rows(_)));
        }
        let error = graph.validate(protocol, &narrow, false).unwrap_err();
        let expected = "split-product loop has unordered `Rows(0)` and `Matrix` accesses to block 0 shared bytes \
             `114688..122880` at generations 1 and 0";
        assert!(matches!(error, Error::Invalid { message } if message == expected));

        let mut protocol = products.protocol.as_ref().unwrap().clone();
        issues_mut(&mut protocol).insert(0, Issue::Wait(CopyWait::Current(Completion::Ready)));
        let error = protocol.validate(&products, 1, true).unwrap_err();
        let expected = "split-product loop has a cyclic wait in `Copy(0)` at generation 0";
        assert!(matches!(error, Error::Invalid { message } if message == expected));
    }

    #[test]
    fn test_protocol_validate_wide_rows() {
        let products = split_products(project_rows_definition::<256, 128>());
        let mut protocol = products.protocol.as_ref().unwrap().clone();
        protocol.validate(&products, i32::MAX as usize, true).unwrap();

        // The leader cannot acquire the peer's row inputs on its behalf.
        let mut graph = protocol.graph(&products, 1);
        graph.phases[0][1][Completion::Partial(0).index()].waits.clear();
        let error = graph.validate(&protocol, &products, false).unwrap_err();
        let expected = "split-product loop exits with a pending `Copy(1)` access";
        assert!(matches!(error, Error::Invalid { message } if message == expected));

        // Acquiring the peer exchange does not acquire the local publication, even if the exchange finishes first.
        let mut swapped = protocol.clone();
        let issues = issues_mut(&mut swapped);
        let wait = |signal| {
            issues
                .iter()
                .position(|issue| matches!(issue, Issue::Wait(CopyWait::Current(s)) if *s == signal))
                .unwrap()
        };
        let (local, exchange) = (wait(Completion::Partial(1)), wait(Completion::Ready));
        issues.swap(local, exchange);
        let error = swapped.validate(&products, 1, true).unwrap_err();
        let expected = "split-product loop issues a matrix operation before acquiring `Partial(1)` in generation 0";
        assert!(matches!(error, Error::Invalid { message } if message == expected));

        // Signaling readiness without waiting for the incoming quadrant leaves the peer's copy in flight.
        let mut graph = protocol.graph(&products, 1);
        graph.phases[0][0][Completion::Received.index()].waits.clear();
        let error = graph.validate(&protocol, &products, false).unwrap_err();
        let expected = "split-product loop exits with a pending `Rows(1)` access";
        assert!(matches!(error, Error::Invalid { message } if message == expected));

        let mut graph = protocol.graph(&products, 1);
        graph.phases[0][1][Completion::Received.index()].waits.clear();
        let error = graph.validate(&protocol, &products, false).unwrap_err();
        let expected = "split-product loop exits with a pending `Rows(0)` access";
        assert!(matches!(error, Error::Invalid { message } if message == expected));

        // Publication of the destination does not retire the source. The leader needs the full release both before
        // writing its next outgoing quadrant and before invalidating the last barrier.
        let mut graph = protocol.graph(&products, 2);
        graph.phases[0][0][SOURCE_RELEASED.index()].waits.clear();
        let error = graph.validate(&protocol, &products, false).unwrap_err();
        let Sources::SplitProducts(inputs) = &products.sources else { unreachable!() };
        let source = inputs.layout().transformed(0);
        let expected = format!(
            "split-product loop has unordered `Rows(0)` and `Rows(0)` accesses to block 0 shared bytes \
             `{source:?}` at generations 1 and 0",
        );
        assert!(matches!(error, Error::Invalid { message } if message == expected));

        let mut graph = protocol.graph(&products, 1);
        graph.phases[0][0][SOURCE_RELEASED.index()].waits.clear();
        let error = graph.validate(&protocol, &products, false).unwrap_err();
        let expected = "split-product loop exits with a pending `Rows(0)` access";
        assert!(matches!(error, Error::Invalid { message } if message == expected));

        // The second projection overwrites the preceding reduction. The first iteration has no columns to reclaim.
        issues_mut(&mut protocol)
            .retain(|issue| !matches!(issue, Issue::Wait(CopyWait::Previous(Completion::Released))));
        protocol.validate(&products, 1, true).unwrap();
        let error = protocol.validate(&products, 2, true).unwrap_err();
        let expected = "split-product loop has unordered `Matrix` and `Matrix` accesses to block 0 tensor columns \
             `384..512` at generations 1 and 0";
        assert!(matches!(error, Error::Invalid { message } if message == expected));
    }

    #[test]
    fn test_graph_validate() {
        let products = split_products(project_definition::<128>());
        let mut graph = Graph::new(3, 0..0);

        // The first phase is acquired before the peer sends the second quadrant. The peer can then send a third
        // quadrant before the consumer sees the second one. Parity wraps and the consumer misses its generation.
        for generation in 0..3 {
            let send = graph.step(Role::Rows(1), generation);
            if generation == 1 {
                graph.order(graph.last[Role::Rows(0).index()].unwrap(), send);
            }
            graph.arrive(send, 0, Completion::Received, 1);
            graph.wait(Role::Rows(0), generation, 0, CopyWait::Current(Completion::Received));
        }
        let error = graph.validate(products.protocol.as_ref().unwrap(), &products, false).unwrap_err();
        let expected = "split-product loop reuses block 0 barrier 16 before all waits on generation 1";
        assert!(matches!(error, Error::Invalid { message } if message == expected));
    }

    #[test]
    fn test_graph_validate_access_order() {
        let products = split_products(project_definition::<128>());
        let protocol = products.protocol.as_ref().unwrap();

        // The second panel accumulates into the first even when we record the reservations in reverse order.
        let mut graph = Graph::new(1, 0..0);
        let first = graph.step(Role::Matrix, 0);
        let second = graph.step(Role::Matrix, 0);
        let end = graph.step(Role::Matrix, 0);
        let read = graph.step(Role::Rows(0), 0);
        graph.order(end, read);
        graph.read(read, read, 0, Storage::tensor(PROJECTION_COLUMNS[0], 64));
        graph.accumulate(second, end, 0, Storage::tensor(PROJECTION_COLUMNS[0], 64));
        graph.write(first, end, 0, Storage::tensor(PROJECTION_COLUMNS[0], 64));
        graph.validate(protocol, &products, false).unwrap();

        // Visiting the reader first must also expose a read that precedes its producer.
        let mut graph = Graph::new(1, 0..0);
        let read = graph.step(Role::Rows(0), 0);
        let write = graph.step(Role::Matrix, 0);
        graph.order(read, write);
        graph.read(read, read, 0, Storage::tensor(PROJECTION_COLUMNS[0], 64));
        graph.write(write, write, 0, Storage::tensor(PROJECTION_COLUMNS[0], 64));
        let error = graph.validate(protocol, &products, false).unwrap_err();
        let expected = "split-product loop reads `256..320` in `Rows(0)` before `Matrix` writes generation 0";
        assert!(matches!(error, Error::Invalid { message } if message == expected));
    }
}
