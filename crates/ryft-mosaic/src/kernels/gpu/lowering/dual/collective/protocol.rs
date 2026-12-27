//! Checks the collective schedule before any MLIR construction.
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
//! A logical iteration owns the projection of its own inputs, even when the issuer starts that projection during
//! the preceding iteration. Extending a run by one iteration adds edges only to the last iteration. In particular,
//! inserting the next projection between the updates preserves the existing edge from the first update to the second.
//! Final drains only add sinks. The reachability relation on the last two iterations therefore suffices to check the
//! next extension. The two iterations cover both permutations of the split slots. [`Protocol::validate`] stops only
//! at the bound or when this relation repeats with the same slot permutation.

use std::ops::Range;

use crate::kernels::gpu::Error;
use crate::kernels::gpu::lowering::dual::collective::Protocol;
use crate::kernels::gpu::lowering::dual::scaled::ScaledSources;
use crate::kernels::gpu::lowering::dual::{DualProducts, Sources, TILE_BYTES};
use crate::kernels::gpu::lowering::memory::Reduction;
use crate::kernels::gpu::lowering::scaled::Tile;
use crate::kernels::gpu::lowering::tmem::scale_width;
use crate::kernels::gpu::scheduling::collectives::{CollectiveStep, CopyWait, Issue, Layout, REDUCTION_SLAB};
use crate::kernels::gpu::scheduling::placement::{
    Completion, GROUP_COLUMNS, PROJECTION_COLUMNS, REDUCTION_COLUMN, SIGNALS, SUM_COLUMNS, TENSOR_COLUMNS,
};
use crate::kernels::gpu::synchronization::{MAXIMUM_EVENTS, SynchronizationError};

impl Protocol {
    /// Checks that the roles of both blocks cannot race, deadlock or leave work pending for any trip count of the loop.
    ///
    /// Each exit is checked before it serves as the starting point of the next iteration. Every active barrier advances
    /// exactly once per iteration. No obligation crosses a boundary except a wait on the preceding generation or a
    /// lookahead of one projection. Thus, an equal boundary with equal parity has the same successors and drains.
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

        if !verify {
            return Ok(());
        }

        // A zero trip count issues nothing. Both blocks contribute to the same entry and exit rendezvous, and the
        // stores read the zero-initialized sums. Even then, check the body that emission will put in the loop.
        let mut previous = [None, None];
        let mut work = 0;
        for count in 1..=bound.max(1) {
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

    /// Lists the actions of all roles in both blocks for the first `count` iterations and the final drain.
    fn graph(&self, products: &DualProducts, count: usize) -> Graph {
        let layout = match &products.sources {
            Sources::Collective(inputs) => Some(inputs.layout()),
            Sources::Independent { .. } | Sources::Scaled(_) => None,
        };
        let layout = layout.as_ref();

        let mut graph = Graph::new(count, products.sources.row_offset()..products.bytes() - 8 * SIGNALS);
        if let Some(layout) = layout {
            for rank in 0..2 {
                self.copies(&mut graph, layout, rank);
            }
        }

        self.products(&mut graph, products, layout);
        for rank in 0..2 {
            self.rows(&mut graph, products, layout, rank);
            self.reductions(&mut graph, rank);
        }

        graph
    }

    /// Records each transaction as a pair of asynchronous writes credited to the leader. The two blocks wait on
    /// different copies of the preceding product's completion before overwriting their own input slots.
    fn copies(&self, graph: &mut Graph, layout: &Layout, rank: usize) {
        let role = Role::Copy(rank);
        for generation in 0..graph.count {
            for (update, transfers) in [(false, self.projections()), (true, self.updates())] {
                for transfer in transfers {
                    graph.wait(role, generation, rank, transfer.wait());
                    let start = graph.step(role, generation);
                    let end = graph.completion(start);
                    let index = transfer.index();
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

                    graph.arrive(end, 0, transfer.completion(), usize::from(rank == 0));
                }
            }
        }

        for &signal in self.drain() {
            graph.wait(role, graph.count - 1, rank, CopyWait::Current(signal));
        }
    }

    /// Visits the actual prologue, guarded lookahead and ordinary issues of the elected thread. A tensor commit covers
    /// all earlier issues, including any projection or update that has no separate completion of its own.
    fn products(&self, graph: &mut Graph, products: &DualProducts, layout: Option<&Layout>) {
        let width = products.channels.min(256) / 2;
        let halves = layout.map_or(1, |layout| layout.halves());
        for &issue in self.issues() {
            if let Issue::Project { index, panel, advance: true, complete } = issue {
                self.project(graph, layout.unwrap(), 0, index, panel, complete);
            }
        }

        for generation in 0..graph.count {
            for &issue in self.issues() {
                match issue {
                    Issue::Wait(wait) => graph.wait(Role::Matrix, generation, 0, wait),
                    Issue::Project { index, panel, advance, complete } => {
                        let next = generation + usize::from(advance);
                        if next < graph.count {
                            self.project(graph, layout.unwrap(), next, index, panel, complete);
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
                        } else {
                            Completion::Ready
                        };

                        for half in 0..halves {
                            let start = graph.consume(generation, rows);
                            graph.inputs.push((start, Completion::Staged(slot)));
                            let end = graph.completion(start);
                            let [left, right] = layout.update_inputs(half);
                            for rank in 0..2 {
                                let offset = layout.transformed(i).start + left.start;
                                graph.read(start, end, rank, Storage::shared(offset, left.len()));
                                graph.read(start, end, rank, Storage::shared(input + right.start, right.len()));
                                graph.accumulate(start, end, rank, Storage::tensor(SUM_COLUMNS[i], width));
                            }

                            let signal =
                                if half + 1 < halves { Completion::Partial(slot) } else { Completion::Updated(slot) };

                            graph.commit(generation, signal, 0b11);
                        }
                    }
                    Issue::Reduce => {
                        let layout = layout.unwrap();
                        let start = graph.consume(generation, Completion::Ready);
                        let end = graph.completion(start);
                        for rank in 0..2 {
                            for input in [layout.exchange(), layout.right()] {
                                graph.read(start, end, rank, Storage::shared(input.start, input.len()));
                            }
                            graph.write(start, end, rank, Storage::tensor(REDUCTION_COLUMN, width));
                        }
                    }
                    Issue::Commit { complete } => graph.commit(generation, complete, 0b11),
                }
            }
        }
    }

    /// Records every half separately. The first half may start before the transfer of the second half completes.
    fn project(
        &self,
        graph: &mut Graph,
        layout: &Layout,
        generation: usize,
        index: usize,
        panel: usize,
        complete: Completion,
    ) {
        for half in 0..layout.halves() {
            graph.wait(Role::Matrix, generation, 0, CopyWait::Current(Completion::Load(panel + half, index)));
            let start = graph.step(Role::Matrix, generation);
            let end = graph.completion(start);
            let slot = if self.split() { index ^ (generation % 2) } else { index };
            let input = layout.projection(index, half);
            for rank in 0..2 {
                for base in [layout.fixed(index), layout.changing(slot)] {
                    graph.read(start, end, rank, Storage::shared(base + input.start, input.len()));
                }

                let output = Storage::tensor(PROJECTION_COLUMNS[index], 64);
                if panel + half == 0 {
                    graph.write(start, end, rank, output);
                } else {
                    graph.accumulate(start, end, rank, output);
                }
            }
        }

        graph.commit(generation, complete, 0b11);
    }

    /// A publication ends at a join of all eight warps, after the shared memory fence. A peer copy completes on its
    /// destination's barrier. Each issuer waits for the opposite direction before publishing the local tile.
    fn rows(&self, graph: &mut Graph, products: &DualProducts, layout: Option<&Layout>, rank: usize) {
        let role = Role::Rows(rank);
        let packed = products.sources.scaled();
        let base = layout.map_or(0, |layout| layout.fixed(0));
        for generation in 0..graph.count {
            // With early publication, `Z` and its projection belong to the first of two passes.
            let mut early = self.publishes_early();
            for &step in self.row_steps() {
                if let CollectiveStep::Acquire(signal) = step {
                    graph.wait(role, generation, rank, CopyWait::Current(signal));
                    continue;
                }

                let node = graph.step(role, generation);
                match step {
                    CollectiveStep::PackProjections => {
                        for [_, tile] in packed.unwrap().tiles(true) {
                            graph.write(node, node, rank, Storage::data(base, tile));
                            graph.write(node, node, rank, Storage::scales(base, tile));
                        }
                    }
                    CollectiveStep::StageRows => {
                        if !graph.rows.is_empty() {
                            graph.write(node, node, rank, Storage::shared(graph.rows.start, graph.rows.len()));
                        }
                    }
                    CollectiveStep::PackUpdates => {
                        for [_, tile] in packed.unwrap().tiles(false).take(SUM_COLUMNS.len()) {
                            graph.write(node, node, rank, Storage::data(base, tile));
                            graph.write(node, node, rank, Storage::scales(base, tile));
                        }
                    }
                    CollectiveStep::PublishRows if early => {
                        early = false;
                        let rows = layout.unwrap().transformed(1);
                        graph.read(node, node, rank, Storage::tensor(PROJECTION_COLUMNS[0], 64));
                        graph.write(node, node, rank, Storage::shared(rows.start, rows.len()));
                    }
                    CollectiveStep::PublishRows => {
                        if !graph.rows.is_empty() {
                            graph.read(node, node, rank, Storage::shared(graph.rows.start, graph.rows.len()));
                        }

                        for &column in &PROJECTION_COLUMNS[usize::from(self.publishes_early())..] {
                            graph.read(node, node, rank, Storage::tensor(column, 64));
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
                    CollectiveStep::Exchange => {
                        let layout = layout.unwrap();
                        let peer = 1 - rank;
                        let end = graph.completion(node);
                        let [source, destination] = [peer, rank].map(|rank| layout.quadrant(rank));
                        let offset = layout.transformed(0).start + source.start;
                        graph.read(node, end, rank, Storage::shared(offset, source.len()));
                        let offset = layout.exchange().start + destination.start;
                        graph.write(node, end, peer, Storage::shared(offset, destination.len()));
                        graph.arrive(end, peer, Completion::Received, 1);
                        graph.wait(role, generation, rank, CopyWait::Current(Completion::Received));
                    }
                    CollectiveStep::Arrive(signal) => graph.arrive(node, 0, signal, 1),
                    _ => unreachable!(),
                }
            }
        }
    }

    /// Each pair of slabs shares one bulk group. The source can be reused after its reads finish. The final drain
    /// also waits for the global writes. Releasing the tensor columns only requires the last tensor memory read.
    fn reductions(&self, graph: &mut Graph, rank: usize) {
        let role = Role::Reduction(rank);
        let steps = self.reduction_steps();
        let bytes = Reduction::COLLECTIVE_SHARED_BYTES;
        let offset = graph.rows.start - bytes;
        let mut pending = None;
        let mut writes = Vec::new();
        for generation in 0..graph.count {
            graph.wait(role, generation, rank, CopyWait::Current(Completion::Reduced));
            let mut read = None;
            for &step in steps {
                match step {
                    CollectiveStep::Read(first) => {
                        let columns = 2 * REDUCTION_SLAB[1];
                        let start = graph.step(role, generation);
                        graph.read(start, start, rank, Storage::tensor(REDUCTION_COLUMN + first, columns));
                        read = Some(start);
                    }
                    CollectiveStep::Release => {
                        graph.arrive(read.unwrap(), 0, Completion::Released, 1);
                    }
                    CollectiveStep::Reduce(_) => {
                        let stage = graph.step(role, generation);
                        if let Some(end) = pending {
                            graph.order(end, stage);
                        }

                        graph.write(stage, stage, rank, Storage::shared(offset, bytes));

                        let start = graph.step(role, generation);
                        let end = graph.completion(start);
                        graph.read(start, end, rank, Storage::shared(offset, bytes));
                        pending = Some(end);

                        // A bulk read wait releases the two shared slabs. Global accumulation can still be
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

/// A role advances independently of the other roles. Only one elected thread issues the matrix instructions.
/// All other roles have a separate instance in each block.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum Role {
    /// Warp that copies ordinary matrices to shared memory in the block with the given cluster rank.
    Copy(usize),

    /// Thread in the first block that issues every product and scale copy on behalf of both blocks.
    Matrix,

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

/// Only a product accumulating into the same tensor columns may depend on an earlier product through issue order.
/// Scale copies, overwrites and all accesses by another role require an explicit completion.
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
    /// Number of loop iterations in the prefix, which is at least one whenever the protocol is validated.
    count: usize,

    /// Shared memory bytes of the tiles with one value per row, relative to the pipeline's allocation. The range is
    /// empty if the loop loads no such tiles. The reduction buffers end where it starts, and the completion barriers
    /// start where it ends.
    rows: Range<usize>,

    /// All vertices in the order in which the roles were visited, which implies no dependency.
    nodes: Vec<Node>,

    /// Index in `nodes` of the latest step of each role, at the position that [`Role::index`] returns.
    last: [Option<usize>; 7],

    /// Indices in `nodes` of the asynchronous matrix work that the next commit covers. After a commit, its completed
    /// prefix stands for all earlier work.
    tensor: Vec<usize>,

    /// Barrier phases, indexed by generation, cluster rank of the block and [`Completion::index`].
    phases: Vec<[[Phase; SIGNALS]; 2]>,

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
            last: [None; 7],
            tensor: Vec::new(),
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
        let phase = &mut self.phases[self.nodes[node].generation][rank][signal.index()];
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
        let node = self.step(role, generation);
        self.phases[source][rank][signal.index()].waits.push(node);
    }

    /// Reserves a read through the last consumer.
    fn read(&mut self, start: usize, end: usize, rank: usize, storage: Storage) {
        self.accesses.push(Access { start, end, rank, storage, mode: AccessMode::Read });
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

    /// Resolves each wait and proves that every pair of overlapping accesses with a writer is ordered. No edges are
    /// added for conflicts. In particular, a missing wait cannot turn into a valid schedule by visiting the writer
    /// before the reader.
    fn validate(mut self, protocol: &Protocol, products: &DualProducts, summarize: bool) -> Result<Vec<bool>, Error> {
        let invalid = |reason: String| Error::Invalid { message: format!("collective loop {reason}") };
        for (generation, blocks) in self.phases.iter().enumerate() {
            for (rank, signals) in blocks.iter().enumerate() {
                for (slot, phase) in signals.iter().enumerate() {
                    if phase.producers.is_empty() && phase.waits.is_empty() {
                        continue;
                    }
                    let expected = protocol.arrivals()[slot];
                    let slot = products.placement.slots()[slot];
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

        for (issue, signal) in self.inputs {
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

        let shared = self.rows.end;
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

                // A row or reduction warp must read the current product, even if it could read the old value
                // without a race. Scale copies use the same columns on either side of this lifetime.
                if a.generation == b.generation
                    && first.storage.tensor
                    && first.mode == AccessMode::Read
                    && matches!(self.nodes[first.start].role, Role::Rows(_) | Role::Reduction(_))
                    && matches!(second.mode, AccessMode::Write | AccessMode::Accumulate)
                    && ordered
                {
                    return Err(invalid(format!(
                        "reads `{:?}` in `{:?}` before `{:?}` writes generation {}",
                        first.storage.range, self.nodes[first.start].role, self.nodes[second.start].role, a.generation,
                    )));
                }

                // Successive accumulations in the same matrix stream are ordered at issue. A different role
                // must acquire their completion.
                let accumulation = second.mode == AccessMode::Accumulate
                    && matches!(first.mode, AccessMode::Write | AccessMode::Accumulate)
                    && a.role == Role::Matrix
                    && b.role == Role::Matrix
                    && access.storage.range == other.storage.range
                    && precedes(first.start, second.start);
                if ordered || accumulation {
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
                for slot in 0..SIGNALS {
                    let phase = &pair[0][rank][slot];
                    let next = &pair[1][rank][slot];
                    if !next.producers.is_empty()
                        && (phase.waits.is_empty()
                            || phase
                                .waits
                                .iter()
                                .any(|&wait| next.producers.iter().any(|&producer| !precedes(wait, producer))))
                    {
                        let slot = products.placement.slots()[slot];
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
pub(super) mod tests {
    use std::num::NonZeroUsize;

    use pretty_assertions::assert_eq;

    use ryft_kernels::{KernelDefinition, KernelExtension, KernelSchedule};
    use ryft_mlir::dialects::arith::IntegerComparisonPredicate;
    use ryft_mlir::dialects::nvvm::{
        SharedSpace, SharedSpaceAttributeRef, Tcgen05FenceKind, Tcgen05FenceKindAttributeRef,
    };
    use ryft_mlir::{Attribute, Block, Context, Operation, OperationRef, OperationResultRef, Region, Value, ValueRef};

    use crate::kernels::gpu::lowering::dual::scaled::tests::scaled_definition;
    use crate::kernels::gpu::lowering::dual::tests::{
        mixed_definition, project_definition, scaled_projection_definition, target,
    };
    use crate::kernels::gpu::lowering::{EntrySchedule, Plan};
    use crate::kernels::gpu::scheduling::LoopSchedule;
    use crate::kernels::gpu::scheduling::collectives::COLLECTIVE_THREADS;
    use crate::kernels::gpu::scheduling::collectives::tests::{drain_mut, issues_mut, replace_first_panel};
    use crate::kernels::gpu::tests::{named_operations, operations};
    use crate::kernels::gpu::{Compiler, GpuOperation, Mma, Options};

    use super::*;

    /// One operation of a thread that synchronizes with other threads or starts asynchronous work. A barrier consists
    /// of the rank of its block and its logical index. The instructions of one product count as a single site and so do
    /// consecutive scale copies.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub(crate) enum Site {
        Initialize { barrier: [usize; 2], arrivals: usize },
        Wait { barrier: [usize; 2], parity: usize, cluster: bool },
        Expect { barrier: [usize; 2], bytes: usize },
        Arrive { barrier: [usize; 2] },
        Commit { barrier: [usize; 2], mask: usize },
        Retire { barrier: [usize; 2] },
        Copy { barrier: [usize; 2], destination: usize },
        Exchange { barrier: [usize; 2], destination: [usize; 2], source: usize, bytes: usize },
        CopyScales { source: usize, column: usize },
        Product { inputs: [usize; 2], column: usize },
        Join { index: usize, threads: usize },
        Fence(Tcgen05FenceKind),
        Publish(SharedSpace),
        WaitStores { reads_only: bool },
        Other(String),
    }

    /// Follows one thread through an emitted module. Addresses are relative to the shared allocation of the block and
    /// to the first tensor memory column.
    pub(crate) struct Thread<'o, 'c, 't> {
        pub(crate) rank: usize,
        pub(crate) index: usize,
        pub(crate) barriers: usize,
        pub(crate) slots: Vec<u8>,
        pub(crate) values: Vec<(ValueRef<'o, 'c, 't>, usize)>,
        pub(crate) sites: Vec<Site>,
    }

    impl<'o, 'c, 't> Thread<'o, 'c, 't> {
        /// Bits below the rank of the block in a mapped address, which counts from one.
        const MAPPED: usize = 40;

        /// Computes an integer or an address from the launch arguments. Returns [`None`] if it depends on loaded data.
        fn evaluate(&self, value: ValueRef<'o, 'c, 't>) -> Option<usize> {
            if let Some(&(_, result)) = self.values.iter().rev().find(|(known, _)| *known == value) {
                return Some(result);
            }

            let operation = value.cast::<OperationResultRef>()?.operation().unwrap();
            let input = |index| self.evaluate(operation.operand_value(index).unwrap());
            Some(match operation.name().as_str().unwrap() {
                "arith.constant" => operation.integer_attribute("value").ok()?.signless_value() as usize,
                "arith.index_cast"
                | "arith.index_castui"
                | "arith.extui"
                | "arith.trunci"
                | "llvm.addrspacecast"
                | "llvm.inline_asm"
                | "llvm.inttoptr"
                | "llvm.ptrtoint"
                | "memref.extract_aligned_pointer_as_index" => input(0)?,
                "memref.view" => input(1)?,
                "nvvm.mapa" => input(0)? + ((input(1)? + 1) << Self::MAPPED),

                // Both allocations start at zero. The caller supplies the only other loaded value, the iteration count.
                "memref.load" => 0,
                "arith.addi" => input(0)?.wrapping_add(input(1)?),
                "arith.andi" => input(0)? & input(1)?,
                "arith.divui" => input(0)? / input(1)?,
                "arith.minui" => input(0)?.min(input(1)?),
                "arith.muli" => input(0)?.wrapping_mul(input(1)?),
                "arith.ori" => input(0)? | input(1)?,
                "arith.remui" => input(0)? % input(1)?,
                "arith.select" => input(if input(0)? != 0 { 1 } else { 2 })?,
                "arith.shrui" => input(0)? >> input(1)?,
                "arith.subi" => input(0)?.wrapping_sub(input(1)?),
                "arith.xori" => input(0)? ^ input(1)?,
                "arith.cmpi" => {
                    let (a, b) = (input(0)?, input(1)?);
                    let predicate = operation.integer_attribute("predicate").unwrap().signless_value();
                    usize::from(match predicate {
                        value if value == IntegerComparisonPredicate::Equal as i64 => a == b,
                        value if value == IntegerComparisonPredicate::NotEqual as i64 => a != b,
                        value if value == IntegerComparisonPredicate::UnsignedLessThan as i64 => a < b,
                        value if value == IntegerComparisonPredicate::UnsignedGreaterThanOrEqual as i64 => a >= b,
                        _ => return None,
                    })
                }
                _ => return None,
            })
        }

        /// Splits an address into the rank of its block and the offset there.
        fn locate(&self, value: ValueRef<'o, 'c, 't>) -> [usize; 2] {
            let address = self.evaluate(value).unwrap();
            let block = (address >> Self::MAPPED).checked_sub(1).unwrap_or(self.rank);
            [block, address & ((1 << Self::MAPPED) - 1)]
        }

        /// Finds the logical index of a completion barrier.
        fn barrier(&self, value: ValueRef<'o, 'c, 't>) -> [usize; 2] {
            let [block, address] = self.locate(value);
            let slot = (address - self.barriers) / 8;
            [block, self.slots.iter().position(|&index| usize::from(index) == slot).unwrap()]
        }

        /// Records the sites of `operation` in execution order. If a predicate depends on data, both branches run, so
        /// that no site can hide there.
        pub(crate) fn run(&mut self, operation: OperationRef<'o, 'c, 't>) {
            let operand = |index| operation.operand_value(index).unwrap();
            let value = |thread: &Self, index| thread.evaluate(operand(index)).unwrap();
            let intrinsic = operation.string_attribute("intrin");
            let kind = operation.name();
            let name = match &intrinsic {
                Ok(name) => name.string().as_str().unwrap(),
                Err(_) => kind.as_str().unwrap(),
            };
            match name {
                "scf.if" => {
                    let taken = self.evaluate(operand(0));
                    for (index, skipped) in [(0, Some(false)), (1, Some(true))] {
                        if taken.map(|taken| taken != 0) != skipped {
                            self.run_region(operation, index);
                        }
                    }
                }
                "scf.for" => {
                    let block = operation.region(0).unwrap().blocks().unwrap().next().unwrap().unwrap();
                    let [start, end, step] = [0, 1, 2].map(|index| value(self, index));
                    for iteration in (start..end).step_by(step) {
                        self.values.push((block.argument(0).unwrap().as_ref(), iteration));
                        self.run_region(operation, 0);
                        self.values.pop();
                    }
                }
                "scf.while" => {
                    self.run_region(operation, 0);
                    self.run_region(operation, 1);
                }
                "nvvm.elect.sync" => {
                    self.values
                        .push((operation.result(0).unwrap().as_ref(), usize::from(self.index.is_multiple_of(32))));
                }
                "nvvm.mbarrier.init" => {
                    let barrier = self.barrier(operand(0));
                    self.sites.push(Site::Initialize { barrier, arrivals: value(self, 1) });
                }
                "nvvm.mbarrier.try_wait.parity" => {
                    let barrier = self.barrier(operand(0));
                    self.sites.push(Site::Wait { barrier, parity: value(self, 1), cluster: false });
                }
                "llvm.nvvm.mbarrier.try.wait.parity.scope.cluster.space.cta" => {
                    let barrier = self.barrier(operand(0));
                    self.sites.push(Site::Wait { barrier, parity: value(self, 1), cluster: true });
                }
                "nvvm.mbarrier.arrive.expect_tx" => {
                    let barrier = self.barrier(operand(0));
                    self.sites.push(Site::Expect { barrier, bytes: value(self, 1) });
                }
                "llvm.nvvm.mbarrier.arrive.scope.cluster.space.cluster" => {
                    self.sites.push(Site::Arrive { barrier: self.barrier(operand(0)) });
                }
                "nvvm.mbarrier.inval" => self.sites.push(Site::Retire { barrier: self.barrier(operand(0)) }),
                "nvvm.tcgen05.commit" => {
                    let barrier = self.barrier(operand(0));
                    let mask = if operation.operand_count() == 1 { 1 << self.rank } else { value(self, 1) };
                    self.sites.push(Site::Commit { barrier, mask });
                }
                "nvvm.cp.async.bulk.tensor.shared.cluster.global" => {
                    let [_, destination] = self.locate(operand(0));
                    self.sites.push(Site::Copy { barrier: self.barrier(operand(5)), destination });
                }
                "nvvm.cp.async.bulk.shared.cluster.shared.cta" => {
                    self.sites.push(Site::Exchange {
                        barrier: self.barrier(operand(2)),
                        destination: self.locate(operand(0)),
                        source: value(self, 1),
                        bytes: value(self, 3),
                    });
                }
                "nvvm.tcgen05.cp" => {
                    if !matches!(self.sites.last(), Some(Site::CopyScales { .. })) {
                        let source = (value(self, 1) & 0x3fff) << 4;
                        self.sites.push(Site::CopyScales { source, column: value(self, 0) });
                    }
                }
                name if name.starts_with("llvm.nvvm.tcgen05.mma.shared") => {
                    let column = value(self, 0);
                    if !matches!(self.sites.last(), Some(Site::Product { column: last, .. }) if *last == column) {
                        let inputs = [1, 2].map(|index| (value(self, index) & 0x3fff) << 4);
                        self.sites.push(Site::Product { inputs, column });
                    }
                }
                "llvm.nvvm.barrier.cta.sync.count" => {
                    self.sites.push(Site::Join { index: value(self, 0), threads: value(self, 1) });
                }
                "nvvm.tcgen05.fence" => {
                    let kind = operation.attribute("kind").unwrap().unwrap();
                    let kind = kind.cast::<Tcgen05FenceKindAttributeRef>().unwrap();
                    self.sites.push(Site::Fence(kind.value().unwrap()));
                }
                "nvvm.fence.proxy" => {
                    let space = operation.attribute("space").unwrap().unwrap();
                    let space = space.cast::<SharedSpaceAttributeRef>().unwrap();
                    self.sites.push(Site::Publish(space.value().unwrap()));
                }
                "nvvm.cp.async.bulk.wait_group" => {
                    assert_eq!(operation.integer_attribute("group").unwrap().signless_value(), 0);
                    self.sites.push(Site::WaitStores { reads_only: operation.has_attribute("read") });
                }
                "nvvm.tcgen05.ld" | "nvvm.tcgen05.st" | "nvvm.tcgen05.wait" => {}
                name if ["barrier", "cluster", "cp.async", "fence", "tcgen05"].iter().any(|s| name.contains(s)) => {
                    self.sites.push(Site::Other(name.to_owned()));
                }
                _ => {}
            }
        }

        /// Records the sites of one region of `operation`, which can be absent.
        fn run_region(&mut self, operation: OperationRef<'o, 'c, 't>, index: usize) {
            for block in operation.region(index).unwrap().blocks().unwrap() {
                for operation in block.unwrap().operations().unwrap() {
                    self.run(operation.unwrap());
                }
            }
        }
    }

    /// Lists the sites of one thread from the initialization of the barriers to their retirement. The dependency
    /// graph supplies every action of the two issuing warps. The other warps follow the protocol's steps.
    fn verified_sites(products: &DualProducts, count: usize, rank: usize, thread: usize) -> Vec<Site> {
        let protocol = products.protocol.as_ref().unwrap();
        let placement = &products.placement;
        let layout = match &products.sources {
            Sources::Collective(inputs) => Some(inputs.layout()),
            _ => None,
        };
        let other = |name: &str| Site::Other(name.to_owned());
        let wait = |signal: Completion, generation: usize| Site::Wait {
            barrier: [rank, signal.index()],
            parity: generation % 2,
            cluster: false,
        };
        let [row_join, reduction_join] = placement.joins().map(usize::from);
        let join = |index, threads| Site::Join { index, threads };
        let rendezvous = [other("gpu.barrier"), other("nvvm.cluster.arrive"), other("nvvm.cluster.wait")];

        let mut sites = Vec::new();
        if thread == 0 {
            let initialize = |(signal, &arrivals)| Site::Initialize { barrier: [rank, signal], arrivals };
            sites.extend(protocol.arrivals().iter().enumerate().map(initialize));
            sites.push(other("nvvm.fence.mbarrier.init"));
        }
        if thread < 128 {
            sites.extend([Site::Fence(Tcgen05FenceKind::After), Site::Fence(Tcgen05FenceKind::Before)]);
        }
        sites.push(Site::Publish(SharedSpace::Cta));
        sites.extend(rendezvous.clone());

        if thread < 256 {
            for generation in 0..count {
                for &step in protocol.row_steps() {
                    match step {
                        CollectiveStep::PackProjections if thread < 128 => sites.push(Site::Publish(SharedSpace::Cta)),
                        CollectiveStep::StageRows => sites.push(join(row_join, 256)),
                        CollectiveStep::Acquire(signal) => {
                            sites.extend([wait(signal, generation), Site::Fence(Tcgen05FenceKind::After)]);
                        }
                        CollectiveStep::PublishRows => {
                            let space = if layout.is_some() { SharedSpace::Cta } else { SharedSpace::Cluster };
                            sites.extend([
                                Site::Fence(Tcgen05FenceKind::Before),
                                Site::Publish(space),
                                join(row_join, 256),
                            ]);
                        }
                        CollectiveStep::Exchange if thread == 0 => {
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
                                    source: layout.transformed(0).start + source.start,
                                    bytes,
                                },
                                wait(Completion::Received, generation),
                            ]);
                        }
                        CollectiveStep::Arrive(signal) if thread == 0 => {
                            sites.push(Site::Arrive { barrier: [0, signal.index()] });
                        }
                        _ => {}
                    }
                }
            }
        } else if thread < 384 {
            let issuer = thread == 256;
            for generation in 0..count {
                sites.extend([wait(Completion::Reduced, generation), Site::Fence(Tcgen05FenceKind::After)]);
                for &step in protocol.reduction_steps() {
                    match step {
                        CollectiveStep::Release => {
                            sites.extend([Site::Fence(Tcgen05FenceKind::Before), join(reduction_join, 128)]);
                            if issuer {
                                sites.push(Site::Arrive { barrier: [0, Completion::Released.index()] });
                            }
                        }
                        CollectiveStep::Reduce(_) => {
                            if issuer {
                                sites.push(Site::WaitStores { reads_only: true });
                            }
                            sites.extend([
                                join(reduction_join, 128),
                                Site::Publish(SharedSpace::Cta),
                                join(reduction_join, 128),
                            ]);
                            if issuer {
                                let reduce = other("llvm.nvvm.cp.async.bulk.tensor.reduce.tile.3d");
                                sites.extend([reduce.clone(), reduce, other("nvvm.cp.async.bulk.commit.group")]);
                            }
                        }
                        _ => {}
                    }
                }
            }
            if issuer {
                sites.push(Site::WaitStores { reads_only: false });
            }
            sites.push(join(reduction_join, 128));
        } else if count != 0 {
            let graph = protocol.graph(products, count);
            let copies = thread == 32 * placement.copy_warp();
            for (index, node) in graph.nodes.iter().enumerate() {
                let active = if copies {
                    node.role == Role::Copy(rank)
                } else {
                    node.role == Role::Matrix && rank == 0 && thread == 32 * placement.matrix_warp()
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
                            let cluster = phase.producers.iter().any(|&index| graph.nodes[index].role != Role::Matrix);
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
                        if rank == 0 {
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
                    let accesses = if first.storage.tensor { &accesses[1..] } else { &accesses };
                    debug_assert!(!rest.is_empty());
                    for [left, right, output] in accesses.as_chunks::<3>().0 {
                        sites.push(Site::Product { inputs: [start(left), start(right)], column: column(output) });
                    }
                }
            }
        }

        sites.extend(rendezvous);
        if thread < 256 {
            sites.extend([Site::Fence(Tcgen05FenceKind::After), Site::Fence(Tcgen05FenceKind::Before)]);
        }
        if thread == 0 {
            sites.extend((0..SIGNALS).map(|signal| Site::Retire { barrier: [rank, signal] }));
        }
        sites
    }

    /// Compares every synchronizing operation of each thread role with the sequence that the proof covers.
    #[track_caller]
    fn assert_emits_verified_sites<Extension: KernelExtension + Into<GpuOperation>>(
        definition: &KernelDefinition<Extension>,
        selection: LoopSchedule,
    ) {
        let kernel = definition.verify().unwrap();
        let target = target(COLLECTIVE_THREADS);
        let options = Options::default().with_mma(Mma::Tmem).with_loop_schedule(selection);
        let schedule = KernelSchedule::new();
        let plan = Plan::new(&kernel, &target, &options, &schedule).unwrap();
        let EntrySchedule::Dual(products) = plan.entry else { panic!("expected collective products") };

        let context = Context::new();
        let module = Compiler.module(&context, &kernel, &target, &options, &schedule).unwrap();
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

        // These are all trip counts of the test kernels. Two iterations use both parities and both slot permutations.
        for count in 0..=2 {
            for rank in 0..2 {
                for index in [0, 32, 128, 256, 288, 384, 385, 416, 417] {
                    let mut thread = Thread {
                        rank,
                        index,
                        barriers: products.bytes() - 8 * SIGNALS,
                        slots: products.placement.slots().to_vec(),
                        values: vec![
                            (body.argument(0).unwrap().as_ref(), rank),
                            (body.argument(3).unwrap().as_ref(), index),
                            (limit, count),
                        ],
                        sites: Vec::new(),
                    };
                    for &step in &steps[first..=last] {
                        thread.run(step);
                    }

                    let expected = verified_sites(&products, count, rank, index);
                    assert_eq!(thread.sites, expected, "thread {index} of block {rank} with {count} iterations");
                }
            }
        }
    }

    /// Builds the actual collective so that a mutation changes a site the emitter consumes.
    fn collective<Extension: KernelExtension + Into<GpuOperation>>(
        definition: KernelDefinition<Extension>,
    ) -> Box<DualProducts> {
        let kernel = definition.verify().unwrap();
        let options = Options::default().with_mma(Mma::Tmem).with_loop_schedule(LoopSchedule::Collective);
        let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(2).unwrap());
        let plan = Plan::new(&kernel, &target(COLLECTIVE_THREADS), &options, &schedule).unwrap();
        let EntrySchedule::Dual(products) = plan.entry else { panic!("expected collective products") };
        products
    }

    #[test]
    fn test_protocol_graph_emitted_sites() {
        assert_emits_verified_sites(&project_definition::<128>(), LoopSchedule::Collective);
        assert_emits_verified_sites(&project_definition::<256>(), LoopSchedule::Collective);
        assert_emits_verified_sites(&project_definition::<512>(), LoopSchedule::Collective);
        assert_emits_verified_sites(&mixed_definition(), LoopSchedule::Collective);
        assert_emits_verified_sites(&scaled_projection_definition(), LoopSchedule::Collective);
        assert_emits_verified_sites(&scaled_definition::<0>(), LoopSchedule::Collective);
    }

    #[test]
    fn test_protocol_validate() {
        let products = collective(project_definition::<256>());
        let protocol = products.protocol.as_ref().unwrap();
        assert!(protocol.publishes_early());
        assert!(protocol.split());
        assert!(matches!(
            protocol.issues(),
            [
                Issue::Project { index: 1, advance: false, .. },
                Issue::Wait(CopyWait::Current(Completion::Staged(0))),
                Issue::Wait(CopyWait::Current(Completion::Transformed)),
                Issue::Update { slot: 0 },
                Issue::Project { index: 0, advance: true, .. },
                Issue::Wait(CopyWait::Current(Completion::Staged(1))),
                Issue::Wait(CopyWait::Current(Completion::Ready)),
                Issue::Update { slot: 1 },
                Issue::Wait(CopyWait::Previous(Completion::Released)),
                Issue::Reduce,
                Issue::Commit { complete: Completion::Reduced },
            ]
        ));
        assert_eq!(
            protocol.row_steps(),
            [
                CollectiveStep::StageRows,
                CollectiveStep::Acquire(Completion::Projected(0)),
                CollectiveStep::PublishRows,
                CollectiveStep::Arrive(Completion::Transformed),
                CollectiveStep::Acquire(Completion::Projected(1)),
                CollectiveStep::PublishRows,
                CollectiveStep::Exchange,
                CollectiveStep::Arrive(Completion::Ready),
            ],
        );
        for bound in [0, i32::MAX as usize] {
            protocol.validate(&products, bound, true).unwrap();
        }

        // Delaying publication also removes the prologue and the lookahead.
        let protocol = Protocol::new(&products, false);
        assert!(!protocol.issues().iter().any(|issue| matches!(issue, Issue::Project { advance: true, .. })));
        protocol.validate(&products, i32::MAX as usize, true).unwrap();

        // The boundary also repeats for the other widths and for block-scaled products.
        for products in [
            collective(project_definition::<128>()),
            collective(project_definition::<512>()),
            collective(mixed_definition()),
            collective(scaled_projection_definition()),
            collective(scaled_definition::<0>()),
        ] {
            products.protocol.as_ref().unwrap().validate(&products, i32::MAX as usize, true).unwrap();
        }
    }

    #[test]
    fn test_protocol_validate_arrivals() {
        let products = collective(project_definition::<256>());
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
        let expected = "collective loop has 1 arrivals on block 0 barrier 13 generation 0, expected 2";
        assert!(matches!(error, Error::Invalid { message } if message == expected));

        // Drop or repeat the commit of the reduction.
        for (commits, arrivals) in [(0, 0), (2, 2)] {
            let mut protocol = products.protocol.as_ref().unwrap().clone();
            let issues = issues_mut(&mut protocol);
            let commit = issues.pop().unwrap();
            issues.extend(std::iter::repeat_n(commit, commits));
            let error = protocol.validate(&products, 1, true).unwrap_err();
            let expected =
                format!("collective loop has {arrivals} arrivals on block 0 barrier 14 generation 0, expected 1");
            assert!(matches!(error, Error::Invalid { message } if message == expected));
        }
    }

    #[test]
    fn test_protocol_validate_drain() {
        let products = collective(mixed_definition());

        // With early publication the row warps already acquire the first projection. Otherwise the last copy
        // iteration must drain its notification. Waiting on later commits only guarantees that the data is ready.
        let early = products.protocol.as_ref().unwrap();
        assert_eq!(early.drain(), [Completion::Updated(0), Completion::Updated(1)]);

        let mut delayed = Protocol::new(&products, false);
        delayed.validate(&products, i32::MAX as usize, true).unwrap();

        drain_mut(&mut delayed).retain(|&completion| completion != Completion::Projected(0));
        let error = delayed.validate(&products, 1, true).unwrap_err();
        let expected = "collective loop exits with a pending matrix commit on block 0 barrier 8 generation 0";
        assert!(matches!(error, Error::Invalid { message } if message == expected));

        // No role waits for the first half of a narrow update or for the last updates of a loop without a drain.
        let narrow = collective(project_definition::<128>());
        let mut extra = narrow.protocol.as_ref().unwrap().clone();
        issues_mut(&mut extra).push(Issue::Commit { complete: Completion::Partial(0) });
        let split = collective(project_definition::<256>());
        let mut undrained = split.protocol.as_ref().unwrap().clone();
        drain_mut(&mut undrained).clear();
        for (products, protocol) in [(&narrow, extra), (&split, undrained)] {
            let error = protocol.validate(products, 1, true).unwrap_err();
            let expected = "collective loop exits with a pending matrix commit on block 0 barrier 6 generation 0";
            assert!(matches!(error, Error::Invalid { message } if message == expected));
        }
    }

    #[test]
    fn test_protocol_validate_reuse() {
        let products = collective(project_definition::<256>());
        let scaled = collective(scaled_definition::<0>());

        // Both the next reduction and the next scale copy reuse the preceding reduction's tensor columns.
        for schedule in [&products, &scaled] {
            let mut protocol = schedule.protocol.as_ref().unwrap().clone();
            issues_mut(&mut protocol)
                .retain(|issue| !matches!(issue, Issue::Wait(CopyWait::Previous(Completion::Released))));
            let error = protocol.validate(schedule, 2, true).unwrap_err();
            let expected = "collective loop has unordered `Reduction(0)` and `Matrix` accesses to block 0 tensor \
                 columns `384..448` at generations 0 and 1";
            assert!(matches!(error, Error::Invalid { message } if message == expected));
        }

        // Start the next second projection just before the reduction, after both of its inputs have been released.
        // The projection can then let the row warps overwrite the exchange tile while the reduction still reads it.
        let mut protocol = products.protocol.as_ref().unwrap().clone();
        let issues = issues_mut(&mut protocol);
        issues.remove(0);
        issues.insert(
            issues.len() - 2,
            Issue::Project { index: 1, panel: 0, advance: true, complete: Completion::Projected(1) },
        );
        let error = protocol.validate(&products, 2, true).unwrap_err();
        let expected = "collective loop has unordered `Rows(0)` and `Matrix` accesses to block 0 shared bytes \
             `196608..204800` at generations 1 and 0";
        assert!(matches!(error, Error::Invalid { message } if message == expected));

        let mut protocol = products.protocol.as_ref().unwrap().clone();
        issues_mut(&mut protocol).insert(0, Issue::Wait(CopyWait::Current(Completion::Ready)));
        let error = protocol.validate(&products, 1, true).unwrap_err();
        let expected = "collective loop has a cyclic wait in `Copy(0)` at generation 0";
        assert!(matches!(error, Error::Invalid { message } if message == expected));
    }

    #[test]
    fn test_graph_validate() {
        let products = collective(project_definition::<128>());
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
        let expected = "collective loop reuses block 0 barrier 16 before all waits on generation 1";
        assert!(matches!(error, Error::Invalid { message } if message == expected));
    }

    #[test]
    fn test_graph_validate_access_order() {
        let products = collective(project_definition::<128>());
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
        let expected = "collective loop reads `256..320` in `Rows(0)` before `Matrix` writes generation 0";
        assert!(matches!(error, Error::Invalid { message } if message == expected));
    }
}
