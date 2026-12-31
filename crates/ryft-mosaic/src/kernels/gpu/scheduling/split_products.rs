//! Orders copying, matrix instructions, row computation and reduction for two blocks of a cluster.
//!
//! [`SplitProductProtocol::build`] binds the loop's inputs to one timeline. Both automatic and explicit schedules use
//! it. An explicit schedule can supply the steps of all four roles, including the matrix warp's issue order. The
//! compiler checks the resulting dependencies before [lowering](crate::kernels::gpu::lowering).
//!
//! Each projection produces a tile of rows. The row warps transform these tiles into the left inputs of two updates.
//! The blocks also exchange quadrants of `W` to form the reduction input `Wᵀ`. With 128 rows and 128 channels, the
//! matrix warp can start both projections of the next iteration before the reduction. The row warps can then compute
//! the next `Z` while the reduction reads `Wᵀ`. They wait for that read to finish before reusing the exchange tile.
//!
//! ```text
//!   row warps      publish Z ─── publish W ── exchange ────── publish next Z ──┐
//!                      │                         │                             │
//!                      ▼                         ▼                             ▼
//!   matrix warp    Q += Z S ── next U ────── P += W R ── next V ── D = Wᵀ F ── next Q
//! ```
//!
//! With 256 projection rows, `D` normally reuses the upper half of `V` after the matrix warp reads `W` for `P`.
//! The matrix warp can still start the next `U` after `Q`. It issues the next `V` only after both blocks have read `D`.
//! An explicit [matrix order](MatrixOrder) can instead issue `V` before waiting for the release and then issue `U`.
//! In that case `D` reuses the upper half of `U`. In both orders the row warps acquire both projections before
//! writing the exchange tile, so they need no separate wait for the preceding reduction.
//!
//! If computing `Z` needs both projections, wait for both before either update. If all five products are encoded,
//! the two updates share their scale transfer and commit with the reduction. The copy warp stays idle.
//!
//! # Thread Roles
//!
//! Each block has 448 threads. Its warps run separate loops over the same iterations and synchronize through completion
//! barriers instead of block barriers. The table shows the default placement. The final two warps can exchange
//! roles without changing the row and reduction warps or the participants in any join.
//!
//!   | Threads    | Warps   | Role                                                                                   |
//!   | ---------- | ------- | -------------------------------------------------------------------------------------- |
//!   | 0 to 255   | 0 to 7  | Row warps, which compute `W` and `Z` from `U` and `V` and store `P` and `Q` at the end |
//!   | 256 to 383 | 8 to 11 | Reduction warps, which read `D` and add it to global memory                            |
//!   | 384 to 415 | 12      | Copy warp, whose first thread copies dense matrices to shared memory                   |
//!   | 416 to 447 | 13      | Matrix warp, in which one elected thread of the first block issues every product       |
//!
//! Threads 0 to 127 clear the sums and pack block-scaled matrices. They also stage the tiles with one value per
//! row unless the copy warp prefetches them into alternating slots. With 256 projection rows, the copy warp can
//! prefetch these tiles if both slots fit in shared memory.
//!
//! Thread 0 initializes the barriers and signals the matrix warp except after a peer exchange. Thread 128 sends the
//! outgoing quadrant. With 128 projection rows it also waits for the incoming quadrant and signals the matrix warp.
//! With 256 rows the matrix warps wait for their own incoming quadrants. The second block's matrix warp relays
//! completion to the first block. All eight row warps can work on the next iteration during the exchange. Thread 256
//! issues the reductions in both cases. The copy warp has no work if all products are block-scaled.
//!
//! # Timeline
//!
//! The diagram shows one iteration with dense products whose projections fit in one panel each. The labels on the
//! arrows are completion barriers. The updates run in the opposite order of the sums, so the first one is `Q`.
//!
//! ```text
//!  copy warps           matrix warp             row warps              reduction warps
//!  (both blocks)        (first block)           (both blocks)          (both blocks)
//!
//!  copy `X` and `Y`
//!   └──── `load0` ────▶ issue `U` and `V`
//!                        └──── `projected` ───▶ read `U` and `V`
//!  copy `S` and `R`                             compute `W` and `Z`
//!   └──── `staged` ───▶ wait for both ◀┐        exchange quadrants
//!                                      └─ `ready` ─┘
//!                       issue `Q += Z · S`
//!                       issue `P += W · R`
//!  refill slots ◀─────── `updated` ─┘
//!                       wait for previous `D`
//!                       to be released
//!                       issue `D = Wᵀ · F`
//!                        └──────────────── `reduced` ────────────────▶ read `D`
//!                       allow the next `D` ◀──────── `released` ────────┘
//!                                                                      add `D` to global
//!                                                                      memory
//! ```
//!
//! Several cases change this order:
//!
//!   - If `Z` depends only on `U`, the row warps publish `Z` before they wait for `V`. The `transformed` barrier then
//!     lets the matrix warp issue `Q` without waiting for `W`.
//!   - With early publication and two dense projections of 128 or 256 channels, the matrix warp issues the next `U`
//!     right after `Q` if the copy order permits it. With 128 rows and 128 channels it also issues the next `V`
//!     right after `P`. The row warps then acquire the preceding `reduced` completion before publishing `W` again.
//!   - When `S` and `R` reuse the slots of the projection inputs, the copy warp waits for the projections
//!     before it starts these copies. With `F8E4M3FN` rows or [`WideBuffers::SeparateUpdates`] the updates have
//!     dedicated slots. The copy warp waits only for the corresponding update of the previous iteration.
//!   - A block-scaled projection has no transfer. The row warps pack its changing inputs and signal the matrix warp,
//!     which first waits for `released`, because the scales replace the previous `D` in tensor memory.
//!   - If all products are block-scaled, one commit covers `P`, `Q` and `D`. The row warps wait for it before the next
//!     iteration because the changing matrices and the transformed rows have a single slot.

use std::mem::discriminant;
use std::ops::Range;
use std::sync::Arc;

use ryft_core::{ArrayMemberType, DataType, InstructionId, Typed};

use crate::kernels::gpu::Error;
use crate::kernels::gpu::scheduling::explicit::{RowPublication, Schedule};
use crate::kernels::gpu::scheduling::issues::{MatrixOrder, MatrixStep};
use crate::kernels::gpu::scheduling::placement::{Completion, SIGNALS};
use crate::kernels::gpu::scheduling::program::WarpProgram;
use crate::kernels::gpu::scheduling::work::{WorkLoop, WorkProduct};

/// Threads that publish transformed rows. The first four warps also pack matrices and clear the initial sums.
pub(crate) const ROW_THREADS: Range<usize> = 0..256;

/// Threads that stream the reduction. Only the first thread issues the global stores and waits on the groups.
pub(crate) const REDUCTION_THREADS: Range<usize> = ROW_THREADS.end..ROW_THREADS.end + 128;

/// One of these two warps elects the matrix issuer in the leader block. The first thread of the other
/// warp issues dense copies in both blocks.
pub(crate) const ISSUER_WARPS: Range<usize> = REDUCTION_THREADS.end / 32..REDUCTION_THREADS.end / 32 + 2;

/// A block consists of fourteen warps, including both issuing warps.
pub(crate) const SPLIT_PRODUCT_THREADS: u32 = (ISSUER_WARPS.end * 32) as u32;

/// A pair of reduction warps stages 64 rows of 32 columns. The other pair stages the corresponding columns
/// from the second half of the output. One bulk group transfers one or two such pairs.
pub(crate) const REDUCTION_SLAB: [usize; 2] = [64, 32];

/// Where the row warps synchronize reads of the second projection with packed stores.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum FragmentJoin {
    /// Join after evaluating each fragment.
    AfterEvaluation,

    /// Join immediately after loading each fragment.
    BeforeEvaluation,

    /// Protect the low half with the first publication join and omit the high half join.
    Shared,
}

/// Uses for the shared memory left after placing the invariant matrices and two changing panels of a 256-row
/// projection. Each additional pair of reduction slabs occupies the space of one changing panel.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum WideBuffers {
    /// Keep both updates in separate slots so the next projection can load after its own last reader.
    SeparateUpdates,

    /// Reuse the projection slots for the updates and transfer both pairs of reduction slabs in one group.
    PairedReduction,

    /// Reuse the projection slots and transfer one pair of reduction slabs at a time.
    Compact,
}

/// With 256 projection rows both projections have one panel. The peer uses a spare second-panel barrier to tell the
/// leader when the transfer has finished reading the leader's outgoing quadrant.
pub(crate) const SOURCE_RELEASED: Completion = Completion::Load(1, 0);

/// The first projection of the next visit overlaps the reduction. Both row groups release its upper columns before the
/// issuer can overwrite them. The second panel slot is unused for these projections.
pub(crate) const READERS_DONE: Completion = Completion::Load(1, 1);

/// Whether the issuer explicitly primes both single-panel projections. Slot allocation must precede binding the copy
/// instructions, so the allocator uses the recorded product requests.
pub(crate) fn primes_both(order: &MatrixOrder) -> bool {
    order
        .steps()
        .iter()
        .filter(|step| matches!(step, MatrixStep::Product { advance: true, .. }))
        .count()
        == 2
}

/// Shared memory layout of one block when the updates are dense. Both blocks use the same layout. All fields are in
/// bytes, and offsets are relative to the shared allocation of the pipeline.
///
/// The table lists the regions in memory order. The last two columns give example offsets in KiB for two dense
/// projections, with 256 or 512 channels for `BF16` rows and 512 channels for `F8E4M3FN` rows and projections.
///
///   | Region                                                     | `BF16`           | `F8E4M3FN`  |
///   | ---------------------------------------------------------- | ---------------- | ----------- |
///   | This block's columns of `F`                                | 0                | 0           |
///   | `fixed[1]`                                                 | 32               | 16          |
///   | `changing[0]`                                              | 64               | 48          |
///   | `changing[1]`                                              | 96               | 80          |
///   | `fixed[0]`, or all tiles of a block-scaled projection      | 128              | 112         |
///   | `updates`                                                  | Same as changing | 144 and 160 |
///   | `transformed`, with 64 rows of `W` and then 64 rows of `Z` | 160              | 176         |
///   | Exchange tile with 64 columns of `W`                       | 192              | 192         |
///   | Reduction buffers                                          | 208              | 200         |
///   | Tiles with one value per row, then the barriers            | 224              | 216         |
///
/// Both the dependency proof and the lowering take every range from the functions of this type.
pub(crate) struct Layout {
    /// Offset of the panel slot for each projection's invariant left-hand side input, in program order. If the first
    /// projection is block-scaled, its entry is the base of the packed tiles instead.
    fixed: [usize; 2],

    /// Offset of the panel slot for each projection's changing right-hand side input. The two entries are swapped if
    /// the layout was built with `reverse`. With split tiles, the projections also alternate between them.
    changing: [usize; 2],

    /// Offset of the slot for each update's right-hand side input in issue order, the reverse of sum order. These can
    /// coincide with the `changing` slots for `BF16` rows.
    updates: [usize; 2],

    /// Start of the transformed rows. With 256 rows only the quadrant sent to the peer needs its own slot.
    transformed: usize,

    /// Size of one 64-row panel of each projection input, which is zero for a block-scaled projection.
    panels: [usize; 2],

    /// Size of this block's columns of `F`, which start at offset zero.
    right: usize,

    /// Whether each block computes 128 rows and packs both update inputs in tensor memory.
    wide: bool,

    /// Size of the exchange tile, which contains one quadrant from each block.
    half: usize,

    /// Whether two products consume the two halves of each changing tile, as for `BF16` rows with 256 channels.
    split: bool,
}

impl Layout {
    /// Keeps the changing panels and the reduction input in the first 128 KiB where possible.
    ///
    /// # Parameters
    ///
    ///   - `panels`: Size in bytes of one panel of each projection input, which is zero for an encoded projection.
    ///   - `packed`: Number of bytes reserved for the tiles of an encoded projection.
    ///   - `right`: Size in bytes of this block's columns of the right-hand side input of an update or the reduction.
    ///   - `rows`: Element type of the transformed rows.
    ///   - `split`: Whether two products consume the two halves of each changing tile.
    ///   - `reverse`: Whether the two changing inputs exchange their slots.
    pub(crate) fn new(
        panels: [usize; 2],
        packed: usize,
        right: usize,
        rows: DataType,
        split: bool,
        reverse: bool,
    ) -> Self {
        let [first, second] = panels;
        let mut changing = [right + second, right + second + first];
        let fixed = [changing[1] + second, right];
        let end = fixed[0] + first + packed;
        if reverse {
            debug_assert_eq!(first, second);
            changing.swap(0, 1);
        }
        let (updates, transformed) =
            if rows == DataType::BF16 { (changing, end) } else { ([end, end + right], end + 2 * right) };
        let half = 64 * 128 * (rows.bit_width() / 8);
        Self { fixed, changing, updates, transformed, panels, right, half, split, wide: false }
    }

    /// A 256-row projection doubles the fixed inputs and the right-hand side of the reduction. Each changing
    /// panel still holds 64 rows. When the updates have their own slots, they follow the last fixed input.
    pub(crate) fn wide_rows(buffers: WideBuffers) -> Self {
        let panel = 64 * 128 * 2;
        let changing = [4 * panel, 5 * panel];
        let separate = buffers == WideBuffers::SeparateUpdates;
        Self {
            fixed: [6 * panel, 2 * panel],
            changing,
            updates: if separate { [8 * panel, 9 * panel] } else { changing },
            transformed: if separate { 10 * panel } else { 8 * panel },
            panels: [panel; 2],
            right: 2 * panel,
            half: 2 * panel,
            split: false,
            wide: true,
        }
    }

    /// Returns whether each block computes 128 rows of each projection.
    pub(crate) fn wide(&self) -> bool {
        self.wide
    }

    /// Returns the size in bytes of the invariant panel supplied by each block.
    pub(crate) fn fixed_bytes(&self, projection: usize) -> usize {
        self.panels[projection] * if self.wide { 2 } else { 1 }
    }

    /// The two changing panels occupy the interval before the first fixed panel. A slot can serve
    /// either input when both spans are equal. An encoded input has no such slot.
    pub(crate) fn can_exchange(&self) -> bool {
        let [a, b] = self.changing;
        a.abs_diff(b) == self.fixed[0] - a.max(b)
    }

    /// Returns the byte offset of a projection's left-hand side input.
    /// If the first projection is block-scaled, the first offset is the base of its packed tiles.
    pub(crate) fn fixed(&self, projection: usize) -> usize {
        self.fixed[projection]
    }

    /// Returns the byte offset of a changing right-hand side input. Each slot holds one panel with 64 rows.
    /// With split tiles, the two projections swap slots in every iteration.
    pub(crate) fn changing(&self, slot: usize) -> usize {
        self.changing[slot]
    }

    /// Returns the byte offset of an update's right-hand side input in issue order, the reverse of sum order.
    /// Each slot holds 128 rows of this block's output columns. When the slots are separate from the
    /// [changing inputs' slots](Self::changing), both copies can start before the projections finish.
    pub(crate) fn update(&self, slot: usize) -> usize {
        self.updates[slot]
    }

    /// Returns the number of products that consume one changing tile, which is two for split tiles and one otherwise.
    pub(crate) fn halves(&self) -> usize {
        1 + usize::from(self.split)
    }

    /// Returns the bytes that one product of a projection reads from the slot of either input, relative to the start
    /// of the slot. The copy warp fills the halves of a split tile separately. A projection reads both of them, while
    /// the matching update keeps the half with index `rank` in the block of that rank and replaces the other one.
    pub(crate) fn projection(&self, projection: usize, half: usize) -> Range<usize> {
        let bytes = self.panels[projection] / self.halves();
        half * bytes..(half + 1) * bytes
    }

    /// Returns the bytes that one product of an update reads from its 64 transformed rows and from the slot of its
    /// changing input, each relative to the start of that input.
    pub(crate) fn update_inputs(&self, half: usize) -> [Range<usize>; 2] {
        let right = if self.wide { self.right / 2 } else { self.right };
        [self.half, right].map(|bytes| {
            let bytes = bytes / self.halves();
            half * bytes..(half + 1) * bytes
        })
    }

    /// Returns the bytes of this block's columns of `F`, the right-hand side input of the reduction.
    pub(crate) fn right(&self) -> Range<usize> {
        0..self.right
    }

    /// Returns this block's shared rows of `W` or `Z`, in sum order. With wide rows only the outgoing
    /// quadrant of `W` needs storage here. The local quadrant goes directly into the exchange tile.
    pub(crate) fn transformed(&self, sum: usize) -> Range<usize> {
        if self.wide {
            let end = self.transformed + self.half / 2;
            return if sum == 0 { self.transformed..end } else { end..end };
        }

        let start = self.transformed + sum * self.half;
        start..start + self.half
    }

    /// Returns the bytes of the exchange tile, which holds 64 columns of `W`. The reduction buffers follow it.
    pub(crate) fn exchange(&self) -> Range<usize> {
        let start = self.transformed(1).end;
        start..start + self.half
    }

    /// Returns the bytes of one quadrant with 64 columns, relative to the start of a tile. In the rows of
    /// `W`, `rank` is that of the block that reduces the columns. In the exchange tile, it is that of the block that
    /// computed them.
    pub(crate) fn quadrant(&self, rank: usize) -> Range<usize> {
        let bytes = self.half / 2;
        rank * bytes..(rank + 1) * bytes
    }
}

/// Number of arrivals that complete one phase of each completion barrier.
///
/// Each active barrier advances once per iteration, so the parity of the iteration number selects the phase to wait
/// for. A barrier with two arrivals joins both blocks at the matrix warp. The names refer to logical
/// completions before placement. Barriers 0 to 11 form pairs. The position in a pair is that of a projection for
/// `load0`, `load1` and `projected`, and that of an update in issue order for `staged` and `updated`.
///
/// The table describes projections with 128 rows. A `partial` barrier belongs to an update if tiles are split
/// and to a projection otherwise. Projections with 256 rows reuse both `partial` barriers as described below.
///
///   | Index  | Name          | Arrivals | Completed by                                         | Waiting threads    |
///   | ------ | ------------- | -------- | ---------------------------------------------------- | ------------------ |
///   | 0, 1   | `load0`       | 1        | Copies of the first panel or half in both blocks     | Matrix warp        |
///   | 2, 3   | `load1`       | 1        | Copies of the second panel or half in both blocks    | Matrix warp        |
///   | 4, 5   | `staged`      | 1        | Copies of an update's tile in both blocks            | Matrix warp        |
///   | 6, 7   | `partial`     | 1        | First half of a split update, or first of two panels | Copy warps         |
///   | 8, 9   | `projected`   | 1        | Last panel of a projection                           | Row and copy warps |
///   | 10, 11 | `updated`     | 1        | Last product of an update                            | Copy warps         |
///   | 12     | `transformed` | 2        | Thread 0 of each block after it publishes `Z` early  | Matrix warp        |
///   | 13     | `ready`       | 2        | After exchange, or after both direct stores         | Matrix warp        |
///   | 14     | `reduced`     | 1        | Product `D`                                          | Reduction and rows |
///   | 15     | `released`    | 2        | Thread 256 of each block after the last read of `D`  | Matrix warp        |
///   | 16     | `received`    | 1        | Quadrant of `W` that the peer sends                  | Thread 128 or 256  |
///
/// The matrix warp waits only on the barriers in the first block. For `load0`, `load1` and `staged`, the copy warp of
/// that block contributes the arrival together with the byte count of both blocks. Every product that completes a
/// barrier signals the copies of that barrier in both blocks, so all other waits are local.
///
/// With 256 projection rows, the first `partial` barrier is local to each block. When the copy warp stages the
/// row inputs, the row warps wait on it before reading their slot. Ordinarily the first row thread of each block
/// signals the second `partial` barrier after packing `W`. With row fragments, each row warp signals once after both
/// packed stores and before writing its outgoing quadrant. The matrix warp can then start the second update while the
/// row warps prepare and send the quadrant. The matrix issuer acquires the local `received` and the single arrival on
/// `ready` from the peer. The peer's matrix warp acquires its own `received` before that arrival. It signals
/// [`SOURCE_RELEASED`] separately, so the issuer can start the reduction while the release of the leader's outgoing
/// quadrant is in flight. The leader's row warps wait before overwriting that quadrant and the copy warp drains the
/// final release. With 128 projection rows, thread 128 both sends and waits.
///
/// Block-scaled products use some barriers differently. Commits of scale copies signal only the first block, because no
/// thread of its peer waits for them.
///
///   - With one block-scaled projection, the first `load0` barrier takes two arrivals instead of one. Thread 0 of each
///     block signals it after packing the changing inputs. The first `load1` barrier completes with the copy of that
///     projection's scales to tensor memory. Unless the row warps publish `Z` early, the second `projected` barrier
///     covers both projections and the first one stays unused.
///   - If all products are block-scaled, `transformed` announces the packed changing inputs of the projections. The two
///     `staged` barriers complete with the scale copies of the projections and of the other three products. The second
///     `projected` barrier covers both projections, and `reduced` covers both updates and `D`, so the row warps also
///     wait for `reduced`. The `ready` and `released` barriers keep their meaning, and the others stay unused.
const ARRIVALS: [usize; SIGNALS] = [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 1, 2, 1];

/// Size in bytes of a tile with 128 rows and 128 columns of two-byte `BF16` elements, which is 32 KiB. Each input of an
/// independent product has at most 256 columns and therefore fits in two such tiles. The split-product schedule uses
/// the same size as the limit for one panel of a projection input.
pub(crate) const TILE_BYTES: usize = 128 * 128 * 2;

/// The order of the two copies that stage one panel of a projection. Both copies credit the same completion
/// barrier and write disjoint tiles. Changing their order preserves the wait before the matrix instruction.
///
/// Apply the choice with `Schedule::with_projection_copy_order`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum ProjectionCopyOrder {
    /// Copy the changing right-hand side input before the invariant left-hand side input.
    #[default]
    ChangingFirst,

    /// Copy the invariant left-hand side input first.
    InvariantFirst,
}

impl ProjectionCopyOrder {
    /// Orders the two sources together with their destinations so that neither copy changes its slot.
    pub(crate) fn pair<T>(self, changing: T, invariant: T) -> [T; 2] {
        if self == Self::InvariantFirst { [invariant, changing] } else { [changing, invariant] }
    }
}

/// When the consumer of a shared slot must finish before a new transfer can reuse it.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum CopyWait {
    /// Wait for the previous iteration. The first iteration skips this wait.
    Previous(Completion),

    /// Wait for a product of this iteration.
    Current(Completion),
}

/// One action of a split-product schedule. Each warp executes its own sequence once per iteration. The order between
/// warps comes from waits and arrivals. The two joins delimit the loops and include every thread of both blocks.
///
/// ```text
///   Setup ── Join ──┬── Copy … ── Drain … ───────────────────────────────────────┬── Join ── StoreSum … ── Retire
///                   ├── Issue ───────────────────────────────────────────────────┤
///                   ├── StageRows … PublishRows … Arrive(Ready) … ───────────────┤
///                   └── Acquire(Reduced) ── Read … Reduce … ── DrainReductions ──┘
/// ```
///
/// An encoded projection adds packing before staging. Encoded updates also require the row warps to acquire
/// `Reduced` before the next iteration, in addition to the acquisition by the reduction warps.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum SplitProductStep {
    /// Copy the resident dense matrices once, using the first load barrier before its initialization for the loop.
    StageMatrices,

    /// Pack the invariant inputs of the block-scaled products.
    PackInvariants,

    /// Initialize the completion barriers in each block, after staging any resident matrices.
    InitializeBarriers,

    /// Zero both tensor memory sums, including when the loop has no iterations.
    ClearSums,

    /// Join both blocks before starting the loops or after draining the final transfers.
    Join,

    /// Stage a projection panel (`Load`) or an update input (`Staged`) after its destination becomes available.
    /// The leader counts the bytes delivered by both blocks.
    Copy {
        /// Barrier in the leader block that the copies of both blocks credit. It also identifies the transaction, with
        /// the panel and projection in [`Completion::Load`] or the update in issue order in [`Completion::Staged`].
        complete: Completion,

        /// Completion of the product that last reads the destination slot, which each copy warp acquires before it
        /// overwrites the slot.
        wait: CopyWait,
    },

    /// Acquire a final product completion in each copy warp. An empty loop skips these waits.
    Drain(Completion),

    /// Run the matrix warp's order. An advanced projection starts in the prologue and skips the final advance.
    Issue,

    /// Pack the changing projection inputs before staging the rows.
    PackProjections,

    /// Acquire the inputs with one element per row from the copy warp, or stage them and join all eight row warps.
    StageRows,

    /// Wait for the local copy of a product completion before reading its tensor columns or reusing its inputs.
    /// When the matrix warp advances the second projection, acquiring it also waits for the previous reduction
    /// to finish reading the exchange tile. The first iteration skips that wait.
    Acquire(Completion),

    /// Transform the available projections and publish their rows. With early publication this occurs twice.
    PublishRows,

    /// Signal the matrix issuer after a row publication or after packing the inputs of an encoded projection.
    Arrive(Completion),

    /// Pack the changing inputs of the block-scaled updates before the row warps publish both orientations.
    PackUpdates,

    /// Exchange the off-diagonal quadrants of the transposed reduction input. Wait for the peer before signaling.
    Exchange,

    /// Read 64 tensor columns beginning at the given offset in this block's half of the reduction.
    Read(usize),

    /// Join all four reduction warps after the last read and signal that the tensor columns can be reused.
    Release,

    /// Stage a pair of 32-column slabs, one from each half of the output. The offset is relative to the first
    /// half. With 256 projection rows and enough shared memory, both pairs from a read share a single commit.
    /// Otherwise each pair waits for the preceding transfer to finish reading the shared buffer.
    Reduce(usize),

    /// Wait for all global accumulations issued by this block.
    DrainReductions,

    /// Store the indicated running sum, zero or one. By default both stores follow the final join. Overlapped stores
    /// instead follow the respective final updates in issue order.
    StoreSum(usize),

    /// Invalidate the barriers and release tensor memory after both stores.
    Retire,
}

/// The setup, loops and drain of a split-product schedule. Attach this order with
/// [`Schedule::with_split_product_order`](super::Schedule::with_split_product_order). The [matrix order](MatrixOrder)
/// supplies the operations at [`Issue`](SplitProductStep::Issue) and can be set independently.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct SplitProductOrder {
    /// Digest of the kernel that contains the loop, including its pipeline hints. A schedule rejects an order whose
    /// digest differs from that of its own kernel.
    source: [u8; 32],

    /// Loop instruction in the verified program, before any reordering by the schedule.
    instruction: InstructionId,

    /// Between 1 and 64 actions with valid completion indices, grouped by role. Only admission checks that they cover
    /// the setup, all four roles, the final drain and the stores.
    steps: Arc<[SplitProductStep]>,
}

impl SplitProductOrder {
    /// Records the [steps](SplitProductStep) of one loop. Start from the [library order](Self::from_products)
    /// or specify all steps directly. The order can change which matrices are staged first, the order of the
    /// transactions, the two slab pairs of a read and the final stores. Dense projections let the row warps
    /// [stage their inputs](SplitProductStep::StageRows) just before or after acquiring their first projection.
    ///
    /// # Errors
    ///
    /// Rejects an empty order, more than 64 steps or an invalid completion index. Admission checks that every
    /// role covers its assigned work and that each copy waits for the reader of its slot. By default, it also
    /// verifies the dependencies across roles and iterations.
    pub fn new(step: &WorkLoop<'_>, steps: &[SplitProductStep]) -> Result<Self, Error> {
        if !(1..=64).contains(&steps.len()) {
            return Err(step.invalid("a split-product order requires between 1 and 64 steps"));
        }
        for &action in steps {
            match action {
                SplitProductStep::Copy { complete, wait: CopyWait::Previous(signal) | CopyWait::Current(signal) } => {
                    complete.validate_index()?;
                    signal.validate_index()?;
                }
                SplitProductStep::Drain(signal)
                | SplitProductStep::Acquire(signal)
                | SplitProductStep::Arrive(signal) => {
                    signal.validate_index()?;
                }
                SplitProductStep::StageMatrices
                | SplitProductStep::PackInvariants
                | SplitProductStep::InitializeBarriers
                | SplitProductStep::ClearSums
                | SplitProductStep::Join
                | SplitProductStep::Issue
                | SplitProductStep::PackProjections
                | SplitProductStep::StageRows
                | SplitProductStep::PublishRows
                | SplitProductStep::PackUpdates
                | SplitProductStep::Exchange
                | SplitProductStep::Read(_)
                | SplitProductStep::Release
                | SplitProductStep::Reduce(_)
                | SplitProductStep::DrainReductions
                | SplitProductStep::StoreSum(_)
                | SplitProductStep::Retire => {}
            }
        }

        Ok(Self { source: *step.work().source_hash(), instruction: step.instruction(), steps: steps.into() })
    }

    /// Builds the library timeline from the five products of `step`. Supply the projections and updates in
    /// the same order as for [`MatrixOrder::from_products`]. Each dense projection uses at most two panels.
    /// Block-scaled products instead share a packing step and transfer their scales as a group. The timeline follows
    /// the publication selected by `schedule`. Attach it to the same schedule with
    /// [`Schedule::with_split_product_order`].
    ///
    /// For 256 projection rows, attach the matrix order first to determine which inputs have independent slots.
    ///
    /// # Errors
    ///
    /// Rejects a schedule that is not a split-product schedule of `step`, a missing or ambiguous reduction, an
    /// unsupported output shape or products that do not partition the loop body. Admission checks the proposed grouping
    /// and publication against the actual inputs.
    pub fn from_products(
        schedule: &Schedule,
        step: &WorkLoop<'_>,
        projections: [&WorkProduct<'_>; 2],
        updates: [&WorkProduct<'_>; 2],
    ) -> Result<Self, Error> {
        Self::new(step, Self::program(schedule, step, projections, updates)?.steps())
    }

    /// Builds the initial warp program from the selected products and their verified dependencies.
    pub(super) fn program(
        schedule: &Schedule,
        step: &WorkLoop<'_>,
        projections: [&WorkProduct<'_>; 2],
        updates: [&WorkProduct<'_>; 2],
    ) -> Result<WarpProgram, Error> {
        let choices = schedule.split_product_settings(step)?;
        let publication = choices.publication();
        let body = step.body();
        let reduction = body.only_reduction()?.layout_product()?;
        let products = [projections[0], projections[1], updates[0], updates[1], &reduction];
        if body.products().count() != products.len() || body.products().any(|product| !products.contains(&&product)) {
            return Err(step.invalid("a split-product order requires all five products of the selected loop"));
        }

        let (channels, panels, wide) = dimensions(step, projections, &reduction)?;
        let wide = wide.then(|| {
            if choices.matrix_order().is_some_and(primes_both) {
                WideBuffers::SeparateUpdates
            } else {
                WideBuffers::Compact
            }
        });

        let input = reduction.lhs();
        let rows = if input.scale().is_some() { None } else { Some(input.r#type().as_array_type()?.data_type()) };
        let mut steps = timeline(channels, panels, rows, publication == RowPublication::Early, wide);
        if choices.overlapped_stores() {
            let end = steps.len();
            steps.swap(end - 3, end - 2);
        }
        Ok(WarpProgram::library(steps))
    }

    /// Returns the actions grouped by role, including the setup and final drain.
    pub fn steps(&self) -> &[SplitProductStep] {
        &self.steps
    }

    /// Returns the digest of the verified definition and its loop hints.
    pub(super) fn source_hash(&self) -> &[u8; 32] {
        &self.source
    }

    /// Returns the instruction that binds the loop state.
    pub(super) fn instruction(&self) -> InstructionId {
        self.instruction
    }
}

/// Determines the split-product output width, projection panel counts and row layout for both public order builders.
pub(super) fn dimensions(
    step: &WorkLoop<'_>,
    projections: [&WorkProduct<'_>; 2],
    reduction: &WorkProduct<'_>,
) -> Result<(usize, [usize; 2], bool), Error> {
    let output = reduction.output();
    let shape = output.r#type().as_array_type()?.static_dimensions();
    let Some([128, channels @ (128 | 256 | 512)]) = shape.as_deref() else {
        return Err(step.invalid("requires a reduction of 128 rows and 128, 256 or 512 channels"));
    };

    // Each block supplies 64 rows of a dense panel, up to 32 KiB. Encoded products transfer their scales
    // as a group and have no dense panels.
    let mut wide = false;
    let mut panels = [0; 2];
    for (i, product) in projections.iter().enumerate() {
        wide |= matches!(product.output().r#type().as_array_type()?.static_dimensions().as_deref(), Some([256, _]));
        let input = product.lhs();
        if input.scale().is_none() {
            let data_type = input.r#type().as_array_type()?.data_type();
            panels[i] = channels.div_ceil(panel_width(*channels, data_type));
        }
    }
    if panels[0] != 0 && panels[1] == 0 {
        return Err(step.invalid("a single encoded projection must come first"));
    }

    Ok((*channels, panels, wide))
}

/// One action of the elected matrix issuer. An advanced projection has a separate first issue and repeats only while
/// there is another iteration. Each commit covers the entire prefix of products issued by this thread and signals the
/// barriers of both blocks.
#[derive(Copy, Clone)]
pub(crate) enum Issue {
    /// Wait on the first block's copy of a barrier before issuing any later product.
    Wait(CopyWait),

    /// Wait for the copies of one dense projection panel, issue its product and commit the result. With split tiles,
    /// the panel has one product per half and a single commit covers both.
    Project {
        /// Position of the projection in program order, which is zero or one.
        index: usize,

        /// Panel of the contraction, starting at zero. A later panel accumulates into the output of the first one.
        panel: usize,

        /// Whether the product belongs to the next iteration. Its first instance then precedes the loop, and the last
        /// iteration skips it.
        advance: bool,

        /// Barrier that the commit signals, which is [`Completion::Projected`] for the last panel of the projection and
        /// [`Completion::Partial`] for an earlier one.
        complete: Completion,
    },

    /// Copy the scales of a group of block-scaled products to tensor memory, wait for them and then issue the group. A
    /// later commit covers the products.
    Encoded {
        /// Whether the group consists of the block-scaled projections. Otherwise it consists of both updates and the
        /// reduction.
        project: bool,

        /// Barrier that completes with the scale copies. The issuer waits for it before it issues the products.
        copied: Completion,
    },

    /// Issue one dense update and commit the result. With split tiles, each half has its own product and commit.
    Update {
        /// Position of the update in issue order. It accumulates into the running sum with index `1 - slot`.
        slot: usize,
    },

    /// Issue the dense reduction product. The next [`Issue::Commit`] covers it.
    Reduce,

    /// Commit all products that this thread has issued so far.
    Commit {
        /// Barrier that both blocks observe once those products have finished.
        complete: Completion,
    },
}

/// A matrix view supplied by the loop. The copy warp reads the changing projection inputs and both updates.
/// It also reads the invariant inputs when the contraction spans two panels.
pub(crate) enum MatrixSource {
    /// Invariant left-hand side input of the projection with this index in program order.
    Fixed(usize),

    /// Changing right-hand side input of the projection with this index in program order.
    Changing(usize),

    /// Right-hand side input of the update with this index in sum order, the reverse of issue order.
    Update(usize),
}

/// One transaction initiated by both copy warps. The leader expects `bytes` across both blocks. Each block issues a
/// copy of `matrix`, plus the matching left-hand side input if the contraction spans two panels.
#[derive(Copy, Clone)]
pub(crate) struct Transfer<Matrix> {
    /// Destination slot before any swap between iterations. For a projection, this is its index in program order. For
    /// an update, it is the position in issue order, or in sum order if the updates share split tiles.
    index: usize,

    /// Panel or half of a projection input that this transaction delivers, starting at zero. It is zero for an update.
    panel: usize,

    /// Source of the changing input's tile, with the shape that one block copies.
    matrix: Matrix,

    /// Source of the matching invariant panel, or [`None`] if that input is resident or the transfer is for an update.
    fixed: Option<Matrix>,

    /// Completion of the last reader of the destination, which each copy warp acquires before starting its copies.
    wait: CopyWait,

    /// Barrier in the leader block that both blocks' copies credit. It identifies the transaction within an iteration.
    complete: Completion,

    /// Number of bytes that the leader expects from both blocks, including those of `fixed`.
    bytes: usize,
}

impl<Matrix: Copy> Transfer<Matrix> {
    /// Returns the slot of the projection or update before any swap between iterations.
    pub(crate) fn index(&self) -> usize {
        self.index
    }

    /// Returns the panel within the changing input, starting at zero.
    pub(crate) fn panel(&self) -> usize {
        self.panel
    }

    /// Returns the source of this block's changing tile.
    pub(crate) fn matrix(&self) -> Matrix {
        self.matrix
    }

    /// Returns the matching invariant panel if the projection streams both inputs.
    pub(crate) fn fixed(&self) -> Option<Matrix> {
        self.fixed
    }

    /// Returns the wait that protects the destination from premature reuse.
    pub(crate) fn wait(&self) -> CopyWait {
        self.wait
    }

    /// Returns the barrier credited by both blocks' copies.
    pub(crate) fn completion(&self) -> Completion {
        self.complete
    }

    /// Returns the total transaction size across both blocks.
    pub(crate) fn bytes(&self) -> usize {
        self.bytes
    }
}

/// Row operations that share a predicate or a register computation are emitted together. Each constituent
/// step still has its own synchronization site in the dependency proof.
pub(crate) enum RowAction {
    /// Stage the inputs with one element per row, then join all eight row warps.
    Stage {
        /// Whether to pack the changing inputs of the block-scaled projections before the same join.
        pack: bool,
    },

    /// Wait for the local copy of a product completion.
    Acquire(Completion),

    /// Pack the changing inputs of the block-scaled updates.
    PackUpdates,

    /// Transform the projections and publish the resulting rows.
    Publish {
        /// Whether to publish `Z` and signal [`Completion::Transformed`] before waiting for the second projection and
        /// publishing `W`. Otherwise, a single publication covers both results.
        early: bool,
    },

    /// Signal the matrix issuer once per block.
    Arrive {
        /// Barrier in the leader block that receives one arrival from each block.
        signal: Completion,

        /// Whether to exchange quadrants of the transposed reduction input with the peer before signaling.
        exchange: bool,
    },
}

/// A transfer in the copy warp's issue stream. The first visit can additionally stage a resident input on a completion
/// freed by a joint transaction.
pub(crate) enum CopyAction<'a, Matrix> {
    /// Stage a changing input for a projection.
    Projection(&'a Transfer<Matrix>),

    /// Stage a changing input for an update.
    Update(&'a Transfer<Matrix>),

    /// Stage the resident reduction input on the first visit and signal the indicated completion.
    Reduction(Completion),
}

/// Order of the four roles. The row warps publish one or two results and the reduction warps stream the last product.
/// The other two roles have a variable number of transfers, issues and waits. The verifier and the emitter both consume
/// these sequences, including the guarded sites in the prologue and drain.
#[cfg_attr(test, derive(Clone))]
pub(crate) struct SplitProductProtocol<Matrix> {
    /// Number of arrivals that complete one phase of each barrier, indexed by [`Completion::index`]. The placement of
    /// the barriers does not affect this order.
    arrivals: [usize; SIGNALS],

    /// Transfers of the dense projection panels in copy order. Block-scaled projections have none.
    projections: Vec<Transfer<Matrix>>,

    /// Order of the two copies within each panel, indexed by projection in program order. An entry has an effect only
    /// if the projection streams both of its inputs.
    copy_order: [ProjectionCopyOrder; 2],

    /// Transfers of the dense update inputs in copy order, which is empty if the updates are block-scaled.
    updates: Vec<Transfer<Matrix>>,

    /// Whether the first matrix visit initializes both zero sums.
    initialize_with_updates: bool,

    /// Whether each publication join releases its own local row copy.
    row_releases: bool,

    /// Input indices of the first and second row publications when they have independent transfers.
    row_copies: Option<[usize; 2]>,

    /// Whether the first transaction of each projection includes its resident panel.
    first_copy: [bool; 2],

    /// Update slot delivered by each projection's transaction, if any.
    joint: [Option<usize>; 2],

    /// A freed update barrier used for the reduction input on the first visit only.
    reduction_copy: Option<Completion>,

    /// Completions that the copy warps acquire after the last iteration, before the barriers are invalidated.
    drain: Vec<Completion>,

    /// Actions of the matrix issuer in one iteration, in issue order.
    issues: Vec<Issue>,

    /// Complete timeline, with the setup followed by the actions of each role, the final stores and the retirement.
    program: WarpProgram,

    /// An explicit order fixes both stores even if it matches the library order.
    explicit_stores: bool,

    /// Whether the stores can start before the reduction finishes draining.
    overlapped_stores: bool,

    /// Whether an explicit order changed a step other than a copy. The schedule description then lists the roles.
    custom_roles: bool,

    /// Barrier that announces the packed inputs of the block-scaled projections, or [`None`] if both are dense.
    packed: Option<Completion>,

    /// Whether the issuer replaces the upper columns of the following projection with the current reduction.
    reader_handoff: bool,

    /// Columns per thread in one fragment when the row warps publish the second pack independently.
    fragment_columns: Option<usize>,

    /// Where the second projection's readers join before publication.
    fragment_join: FragmentJoin,

    /// Whether the first projection's readers signal individually by warp before the cross-group join.
    release_by_warp: bool,

    /// Whether the row warps publish `Z` before they acquire the second projection.
    early: bool,

    /// Whether the projections and updates share changing tiles that are split into halves. The projections then swap
    /// slots in every iteration.
    split: bool,
}

impl<Matrix> SplitProductProtocol<Matrix> {
    /// Schedules one cluster. A zero panel count denotes a block-scaled projection. With two such projections
    /// the updates also use block scales and there is no dense row type. `bind` resolves a selected matrix panel
    /// to its source and the number of bytes in one block. Neither the verifier nor the emitter reorders it.
    pub(crate) fn build(
        channels: usize,
        panels: [usize; 2],
        rows: Option<DataType>,
        early: bool,
        wide: Option<WideBuffers>,
        order: Option<&SplitProductOrder>,
        mut bind: impl FnMut(MatrixSource, [usize; 2]) -> (Matrix, usize),
    ) -> Self {
        let split = rows == Some(DataType::BF16) && channels == 256;
        let steps = timeline(channels, panels, rows, early, wide);
        let mut arrivals = ARRIVALS;
        if wide.is_some() {
            arrivals[Completion::Partial(1).index()] = 2;
            arrivals[Completion::Ready.index()] = 1;
        }

        let packed = match panels {
            [0, 0] => Some(Completion::Transformed),
            [0, _] => {
                arrivals[Completion::Load(0, 0).index()] = 2;
                Some(Completion::Load(0, 0))
            }
            _ => None,
        };

        let mut projections = Vec::new();
        let mut updates = Vec::new();
        let mut drain = Vec::new();
        for &step in &steps {
            match step {
                SplitProductStep::Copy { complete: Completion::Load(panel, index), wait } => {
                    let columns = if split { 128 } else { channels / panels[index] };
                    let shape = [64, columns];
                    let (matrix, bytes) = bind(MatrixSource::Changing(index), shape);
                    let fixed = (panels[index] == 2).then(|| bind(MatrixSource::Fixed(index), shape));
                    projections.push(Transfer {
                        index,
                        panel,
                        matrix,
                        bytes: 2 * (bytes + fixed.as_ref().map_or(0, |&(_, size)| size)),
                        fixed: fixed.map(|(matrix, _)| matrix),
                        wait,
                        complete: Completion::Load(panel, index),
                    });
                }
                SplitProductStep::Copy { complete: Completion::Staged(slot), wait } => {
                    let shape = if split { [64, 128] } else { [128, channels.min(256) / 2] };
                    let (matrix, bytes) = bind(MatrixSource::Update(1 - slot), shape);
                    updates.push(Transfer {
                        index: if split { 1 - slot } else { slot },
                        panel: 0,
                        matrix,
                        fixed: None,
                        wait,
                        complete: Completion::Staged(slot),
                        bytes: 2 * bytes,
                    });
                }
                SplitProductStep::Drain(signal) => drain.push(signal),
                _ => {}
            }
        }

        Self {
            arrivals,
            projections,
            copy_order: [ProjectionCopyOrder::default(); 2],
            updates,
            drain,
            initialize_with_updates: false,
            row_releases: false,
            row_copies: None,
            first_copy: [false; 2],
            joint: [None; 2],
            reduction_copy: None,
            issues: issues(channels, panels, early, wide.is_some(), order),
            program: WarpProgram::library(steps),
            explicit_stores: false,
            overlapped_stores: false,
            custom_roles: false,
            reader_handoff: false,
            fragment_columns: None,
            fragment_join: FragmentJoin::AfterEvaluation,
            release_by_warp: false,
            packed,
            early,
            split,
        }
    }

    /// Returns the setup, up to and including the rendezvous that makes the inputs visible to the cluster.
    pub(crate) fn setup(&self) -> &[SplitProductStep] {
        self.program.setup()
    }

    /// Returns the repeated actions of the row warps.
    pub(crate) fn row_steps(&self) -> &[SplitProductStep] {
        self.program.rows()
    }

    /// Whether an update precedes any projection in the same visit.
    pub(crate) fn interleaved(&self) -> bool {
        self.program.copies()[..self.projections.len()]
            .iter()
            .any(|action| matches!(action, SplitProductStep::Copy { complete: Completion::Staged(_), .. }))
    }

    /// Resolve the logical copy stream once for both the dependency proof and native emission. The reduction's resident
    /// input follows the last projection on the first visit.
    pub(crate) fn copy_actions(&self) -> impl Iterator<Item = CopyAction<'_, Matrix>> {
        let mut projections = self.projections.iter();
        let mut updates = self.updates.iter();
        self.program.copies().iter().flat_map(move |action| {
            let mut extra = None;
            let transfer = match action {
                SplitProductStep::Copy { complete: Completion::Load(..), .. } => {
                    let transfer = projections.next().unwrap();
                    if projections.len() == 0 {
                        extra = self.reduction_copy().map(CopyAction::Reduction);
                    }
                    Some(CopyAction::Projection(transfer))
                }
                SplitProductStep::Copy { complete: Completion::Staged(slot), .. } => {
                    let transfer = updates.next().unwrap();
                    // A joint transaction issues with its projection and has no second launch.
                    (self.update_completion(*slot) == transfer.complete).then_some(CopyAction::Update(transfer))
                }
                _ => unreachable!(),
            };
            transfer.into_iter().chain(extra)
        })
    }

    /// Groups adjacent steps that share an instruction sequence. Packing and staging use one join. An early
    /// publication keeps the intermediate values live across the wait for the second projection. An exchange
    /// defers the arrival until the incoming quadrant is ready.
    pub(crate) fn row_actions(&self) -> impl Iterator<Item = RowAction> {
        let mut steps = self.row_steps();
        std::iter::from_fn(move || {
            let (action, rest) = match steps {
                [] => return None,
                [SplitProductStep::PackProjections, SplitProductStep::StageRows, rest @ ..] => {
                    (RowAction::Stage { pack: true }, rest)
                }
                [SplitProductStep::StageRows, rest @ ..] => (RowAction::Stage { pack: false }, rest),
                [SplitProductStep::Acquire(signal), rest @ ..] => (RowAction::Acquire(*signal), rest),
                [SplitProductStep::PackUpdates, rest @ ..] => (RowAction::PackUpdates, rest),
                [
                    SplitProductStep::PublishRows,
                    SplitProductStep::Arrive(Completion::Transformed),
                    SplitProductStep::Acquire(Completion::Projected(1)),
                    SplitProductStep::PublishRows,
                    rest @ ..,
                ] => (RowAction::Publish { early: true }, rest),
                [SplitProductStep::PublishRows, rest @ ..] => (RowAction::Publish { early: false }, rest),
                [SplitProductStep::Exchange, SplitProductStep::Arrive(signal), rest @ ..] => {
                    (RowAction::Arrive { signal: *signal, exchange: true }, rest)
                }
                [SplitProductStep::Arrive(signal), rest @ ..] => {
                    (RowAction::Arrive { signal: *signal, exchange: false }, rest)
                }
                _ => unreachable!(),
            };
            steps = rest;
            Some(action)
        })
    }

    /// Returns the tensor reads and slab transfers between the acquisition of the result and the final drain.
    pub(crate) fn reduction_steps(&self) -> &[SplitProductStep] {
        self.program.reductions()
    }

    /// Stages the sums in update issue order, respecting any previously bound store order.
    pub(crate) fn enable_overlapped_stores(&mut self) -> Result<(), &'static str> {
        if self.stores() != [1, 0] {
            if self.explicit_stores {
                return Err("overlapped stores require sums in update issue order [1, 0]");
            }
            self.program.swap_stores();
        }
        self.overlapped_stores = true;
        Ok(())
    }

    /// Whether each sum can be staged after its last update while the reduction drains.
    pub(crate) fn overlapped_stores(&self) -> bool {
        self.overlapped_stores
    }

    /// Returns the running sums in store order. Both writes precede retirement.
    pub(crate) fn stores(&self) -> [usize; 2] {
        let [.., SplitProductStep::StoreSum(first), SplitProductStep::StoreSum(second), SplitProductStep::Retire] =
            self.program.steps()
        else {
            unreachable!()
        };
        [*first, *second]
    }

    /// Returns the arrival counts in logical barrier order, before placement.
    pub(crate) fn arrivals(&self) -> &[usize; SIGNALS] {
        &self.arrivals
    }

    /// Returns the projection panels in copy order.
    pub(crate) fn projections(&self) -> &[Transfer<Matrix>] {
        &self.projections
    }

    /// Coalesces whole panels after the logical matrix and copy orders are known. A joint update is acquired with its
    /// projection, including in the prologue. Its old completion can then be reserved for a different transaction for
    /// the lifetime of the loop.
    pub(crate) fn configure_copies(
        &mut self,
        first: [bool; 2],
        joint: [Option<usize>; 2],
        reduction: bool,
    ) -> Result<(), &'static str> {
        if !self.reader_handoff
            || self.projections.len() != 2
            || self.updates.len() != 2
            || self.projections.iter().any(|transfer| transfer.fixed.is_some())
            || !(0..2).all(|i| {
                self.issues
                    .iter()
                    .any(|issue| matches!(issue, Issue::Project { index, advance: true, .. } if *index == i))
            })
        {
            return Err("copy transactions require two advancing projections with independent single-panel inputs");
        }
        if joint[0].is_some() && joint[0] == joint[1] {
            return Err("each update can belong to only one projection transaction");
        }
        for slot in joint.into_iter().flatten() {
            let position = self.projections.len() + slot;
            if !matches!(self.program.copies().get(position),
                Some(SplitProductStep::Copy { complete: Completion::Staged(i), .. }) if *i == slot)
            {
                return Err("a joint update moves with its projection and cannot be scheduled independently");
            }
            if self.updates.get(slot).is_none_or(|transfer| transfer.index != slot)
                || !self
                    .issues
                    .iter()
                    .any(|&issue| matches!(issue, Issue::Wait(CopyWait::Current(Completion::Staged(i))) if i == slot))
            {
                return Err("a joint transaction requires a separately staged update and its acquisition");
            }
        }
        if reduction {
            let slot = joint.into_iter().flatten().next().ok_or(
                "staging the reduction input on the first visit requires a joint copy to free a completion barrier",
            )?;
            self.reduction_copy = Some(Completion::Staged(slot));
        }
        self.first_copy = first;
        self.joint = joint;
        self.issues.retain(|issue| {
            !matches!(issue, Issue::Wait(CopyWait::Current(Completion::Staged(slot))) if joint.contains(&Some(*slot)))
        });
        Ok(())
    }

    /// Enables first-visit initialization after admission checks both updates.
    pub(crate) fn configure_initialization(&mut self) {
        self.initialize_with_updates = true;
    }

    /// Whether the first visit overwrites both sums instead of adding to cleared destinations.
    pub(crate) fn initialize_with_updates(&self) -> bool {
        self.initialize_with_updates
    }

    /// Uses separate local completions for the row loads in first-consumer order.
    pub(crate) fn configure_rows(&mut self, indices: [usize; 2]) {
        self.row_copies = Some(indices);
    }

    /// Returns the indices into the row input list, in first-consumer order.
    pub(crate) fn row_copies(&self) -> Option<[usize; 2]> {
        self.row_copies
    }

    /// Gives each independent row copy a separate release from its publication join.
    pub(crate) fn enable_row_releases(&mut self) -> Result<(), &'static str> {
        if self.row_copies.is_none() {
            return Err("row releases require independent row copies");
        }
        self.row_releases = true;
        Ok(())
    }

    /// Whether each row copy waits for its own local release.
    pub(crate) fn row_releases(&self) -> bool {
        self.row_releases
    }

    /// The optional second local transaction and two releases follow the user-placed barriers.
    pub(crate) fn signal_count(&self) -> usize {
        SIGNALS + usize::from(self.row_copies.is_some()) + 2 * usize::from(self.row_releases())
    }

    /// Whether the copy warp issues the fixed input of this projection on its first visit.
    pub(crate) fn first_copy(&self, index: usize) -> bool {
        self.first_copy[index]
    }

    /// Returns the update that shares this projection's transfer and completion, if any.
    pub(crate) fn joint_update(&self, index: usize) -> Option<&Transfer<Matrix>> {
        self.joint[index].map(|slot| &self.updates[slot])
    }

    /// Returns the physical completion acquired before reading the update input.
    pub(crate) fn update_completion(&self, slot: usize) -> Completion {
        self.joint
            .iter()
            .position(|&update| update == Some(slot))
            .map_or(Completion::Staged(slot), |index| Completion::Load(0, index))
    }

    /// Returns the dedicated completion of the first visit's reduction input, if requested.
    pub(crate) fn reduction_copy(&self) -> Option<Completion> {
        self.reduction_copy
    }

    /// Returns the order of the two input copies within a streamed panel.
    pub(crate) fn copy_order(&self, projection: usize) -> ProjectionCopyOrder {
        self.copy_order[projection]
    }

    /// Returns the update inputs in copy order.
    pub(crate) fn updates(&self) -> &[Transfer<Matrix>] {
        &self.updates
    }

    /// Returns the completions the copy warps must acquire before retiring their barriers.
    pub(crate) fn drain(&self) -> &[Completion] {
        &self.drain
    }

    /// Returns one iteration of the matrix warp, including any advance into the next iteration.
    pub(crate) fn issues(&self) -> &[Issue] {
        &self.issues
    }

    /// Returns the projection that shares tensor columns with `D` for 256 rows. If the matrix warp issues `V`
    /// before both blocks release the preceding `D`, only `U` can share those columns. The dependency proof then
    /// checks that the wait precedes `U`.
    pub(crate) fn reduction_projection(&self) -> usize {
        if self.reader_handoff {
            return 0;
        }
        let second_before_release = self
            .issues
            .iter()
            .take_while(|issue| !matches!(issue, Issue::Wait(CopyWait::Previous(Completion::Released))))
            .any(|issue| matches!(issue, Issue::Project { index: 1, .. }));
        if second_before_release { 0 } else { 1 }
    }

    /// Both projections can advance when all four inputs have independent slots. The first projection then publishes
    /// its packed result into its lower half and releases the upper half.
    pub(crate) fn advance_both(&mut self) {
        self.reader_handoff = true;
        self.arrivals[READERS_DONE.index()] = 2;
        for issue in &mut self.issues {
            if let Issue::Project { advance, .. } = issue {
                *advance = true;
            }
        }
    }

    /// Whether advancing both full-height projections requires a cross-group join before each pack.
    pub(crate) fn reader_handoff(&self) -> bool {
        self.reader_handoff
    }

    /// Publishes the second pack once per row warp of both blocks. The exchange still joins all row warps.
    pub(crate) fn set_row_fragments(
        &mut self,
        columns: usize,
        row_warps: usize,
        release_by_warp: bool,
        fragment_join: FragmentJoin,
    ) {
        self.fragment_columns = Some(columns);
        self.fragment_join = fragment_join;
        self.arrivals[Completion::Partial(1).index()] = 2 * row_warps;
        self.release_by_warp = release_by_warp;
        if release_by_warp {
            self.arrivals[READERS_DONE.index()] = 2 * row_warps;
        }
    }

    /// Whether each row warp releases its first projection reads before the cross-group join.
    pub(crate) fn release_by_warp(&self) -> bool {
        self.release_by_warp
    }

    /// Returns the number of columns per thread in each fragment, if the rows use staged publication.
    pub(crate) fn fragment_columns(&self) -> Option<usize> {
        self.fragment_columns
    }

    /// Returns the join that protects the second projection's readers.
    pub(crate) fn fragment_join(&self) -> FragmentJoin {
        self.fragment_join
    }

    /// Returns the signal that publishes the packed projection inputs, if any.
    pub(crate) fn packed(&self) -> Option<Completion> {
        self.packed
    }

    /// Whether the row warps publish `Z` before acquiring the second projection.
    pub(crate) fn publishes_early(&self) -> bool {
        self.early
    }

    /// When the next `V` precedes the reduction, acquiring `V` alone cannot release the exchange tile.
    pub(crate) fn advances_second_projection(&self) -> bool {
        self.issues.iter().any(|issue| matches!(issue, Issue::Project { index: 1, advance: true, .. }))
    }

    /// Whether the projections swap slots between iterations to share their split tiles with the updates.
    pub(crate) fn split(&self) -> bool {
        self.split
    }

    /// Checks the roles against the bound tiles before the dependency proof. The staging barrier is shared
    /// with the loop, so it must be idle when the leader initializes it. A read keeps two pairs of slabs live
    /// in registers. Both pairs must be reduced before the next read overwrites those registers.
    pub(crate) fn order_roles(&mut self, order: &SplitProductOrder) -> Result<(), &'static str> {
        let steps = order.steps();
        if steps.len() != self.program.steps().len() {
            return Err("a split-product order must cover setup, all four roles, the drain and both stores");
        }

        let setup = &steps[..self.setup().len() - 1];
        let matrices = setup.iter().position(|&step| step == SplitProductStep::StageMatrices);
        let initialize = setup.iter().position(|&step| step == SplitProductStep::InitializeBarriers);
        if let (Some(matrices), Some(initialize)) = (matrices, initialize)
            && matrices > initialize
        {
            return Err("the resident matrix copies must precede barrier initialization");
        }

        let mut copies = Vec::new();
        for (i, (&expected, &action)) in self.program.steps().iter().zip(steps).enumerate() {
            match (expected, action) {
                (
                    SplitProductStep::StageMatrices
                    | SplitProductStep::PackInvariants
                    | SplitProductStep::InitializeBarriers
                    | SplitProductStep::ClearSums,
                    _,
                ) => {
                    if !setup.contains(&expected) {
                        return Err("each required split-product setup step must occur exactly once before the join");
                    }
                }
                (SplitProductStep::Copy { complete: original, .. }, SplitProductStep::Copy { complete, .. }) => {
                    if self.split && discriminant(&original) != discriminant(&complete) {
                        return Err("split input halves require all projections before the updates");
                    }
                    if !self.program.steps().contains(&action) {
                        return Err("each copy must wait for the reader of its destination slot");
                    }
                    copies.push(complete);
                    continue;
                }
                (SplitProductStep::Drain(_), SplitProductStep::Drain(signal)) => {
                    if !self.drain.contains(&signal) || steps[..i].contains(&action) {
                        return Err("the copy drain must acquire each final completion exactly once");
                    }
                }
                (SplitProductStep::StageRows, SplitProductStep::Acquire(_))
                    if self.packed.is_none() && self.program.steps()[i + 1] == action && steps[i + 1] == expected =>
                {
                    // Dense projections use no row inputs. Acquiring the first result can precede staging those
                    // inputs, provided that all eight warps still join before publishing any transformed rows.
                }
                (SplitProductStep::Acquire(_), SplitProductStep::StageRows)
                    if self.packed.is_none() && self.program.steps()[i - 1] == action && steps[i - 1] == expected => {}
                (SplitProductStep::Reduce(_), SplitProductStep::Reduce(_)) if expected != action => {
                    let other =
                        if matches!(self.program.steps()[i - 1], SplitProductStep::Reduce(_)) { i - 1 } else { i + 1 };
                    if steps[other] != expected || self.program.steps()[other] != action {
                        return Err("each read must supply both slab pairs exactly once");
                    }
                }
                (SplitProductStep::StoreSum(_), SplitProductStep::StoreSum(_)) if expected != action => {
                    if !steps.contains(&expected) {
                        return Err("a split-product order must store each running sum exactly once");
                    }
                }
                _ if expected != action => {
                    return Err("the split-product steps do not match the required role boundaries and handoffs");
                }
                _ => {}
            }
            self.custom_roles |= expected != action;
        }

        self.order_copies(&copies)?;
        self.drain.sort_by_key(|&signal| steps.iter().position(|s| *s == SplitProductStep::Drain(signal)));
        self.explicit_stores = true;
        self.program.replace_steps(steps);

        Ok(())
    }

    /// Resolves logical products to the slots selected by the input layout. The copy protocol determines the
    /// available panels and their completion barriers. An author may reorder them or forgo lookahead. Verification
    /// subsequently checks whether the new order is safe for the other three roles.
    ///
    /// Encoded products share scale storage and a single copy commit. They must occur as a contiguous group in
    /// the order of their physical tiles. In a mixed projection only the first product belongs to this group.
    pub(crate) fn order_matrices(
        &mut self,
        order: &MatrixOrder,
        projections: [InstructionId; 2],
        updates: [InstructionId; 2],
        reduction: InstructionId,
    ) -> Result<(), (InstructionId, &'static str)> {
        let mut remaining = std::mem::take(&mut self.issues);
        let mut steps = order.steps().iter().copied();
        while let Some(step) = steps.next() {
            let matches = |issue: &Issue| match (*issue, step) {
                (Issue::Wait(CopyWait::Current(signal)), MatrixStep::Wait(requested))
                | (Issue::Wait(CopyWait::Previous(signal)), MatrixStep::WaitPrevious(requested))
                | (Issue::Commit { complete: signal }, MatrixStep::Commit(requested)) => signal == requested,
                (
                    Issue::Project { index, panel, advance, .. },
                    MatrixStep::Product { instruction, panel: requested, advance: ahead },
                ) => projections[index] == instruction && panel == requested && (!ahead || advance),
                (issue, MatrixStep::Product { instruction, panel: 0, advance: false }) => match issue {
                    Issue::Encoded { project: true, .. } => projections[0] == instruction,
                    Issue::Encoded { project: false, .. } => updates[0] == instruction,
                    Issue::Update { slot } => updates[1 - slot] == instruction,
                    Issue::Reduce => reduction == instruction,
                    _ => false,
                },
                _ => false,
            };

            let Some(position) = remaining.iter().position(matches) else {
                return Err(match step {
                    MatrixStep::Product { instruction, advance: true, .. } => {
                        (instruction, "cannot advance this product into the next iteration")
                    }
                    MatrixStep::Product { instruction, .. } => (instruction, "requires an available panel"),
                    _ => (order.instruction(), "requires a wait or commit owned by the matrix issuer"),
                });
            };

            let mut issue = remaining.swap_remove(position);
            match &mut issue {
                Issue::Project { index, panel, advance, .. } => {
                    // A later panel accumulates into the output of the first one.
                    let mut panels = remaining.iter().filter_map(|issue| match issue {
                        Issue::Project { index: projection, panel, .. } if projection == index => Some(*panel),
                        _ => None,
                    });
                    if panels.any(|pending| pending < *panel) {
                        return Err((projections[*index], "requires the earlier panel of the same projection first"));
                    }

                    *advance = matches!(step, MatrixStep::Product { advance: true, .. });
                }
                Issue::Encoded { project, .. } => {
                    let group = if *project {
                        if self.projections.is_empty() { &[projections[1]][..] } else { &[][..] }
                    } else {
                        &[updates[1], reduction][..]
                    };
                    for &instruction in group {
                        if steps.next() != Some(MatrixStep::Product { instruction, panel: 0, advance: false }) {
                            return Err((
                                instruction,
                                "requires contiguous products sharing an encoded scale transfer",
                            ));
                        }
                    }
                }
                Issue::Commit { complete } => {
                    let prior = self.issues.last();
                    let grouped = match complete {
                        Completion::Reduced => {
                            matches!(prior, Some(Issue::Reduce | Issue::Encoded { project: false, .. }))
                        }
                        Completion::Projected(_) => matches!(prior, Some(Issue::Encoded { project: true, .. })),
                        _ => false,
                    };
                    if !grouped {
                        return Err((order.instruction(), "requires a commit immediately after its product group"));
                    }
                }
                Issue::Wait(_) | Issue::Update { .. } | Issue::Reduce => {}
            }
            self.issues.push(issue);
        }

        if !remaining.is_empty() {
            return Err((order.instruction(), "the matrix order omits a required panel, wait or commit"));
        }

        Ok(())
    }

    /// Moves complete transactions so that all waits remain attached to their original slots. The logical
    /// completion identifies a unique transaction. The phase verifier checks the resulting order.
    fn order_copies(&mut self, order: &[Completion]) -> Result<(), &'static str> {
        if order.is_empty() {
            return Ok(());
        }

        if order.len() != self.projections.len() + self.updates.len()
            || !self.projections.iter().chain(&self.updates).all(|copy| order.contains(&copy.complete))
        {
            return Err("the copy order must contain every projection and update transaction exactly once");
        }

        for copies in [&mut self.projections, &mut self.updates] {
            copies.sort_unstable_by_key(|copy| order.iter().position(|&signal| copy.complete == signal).unwrap());
        }

        Ok(())
    }

    /// Resolves a pair of copies within one completion group. Both inputs of a streamed panel stay live through
    /// the same matrix instruction. A resident or encoded input does not participate in that transaction.
    pub(crate) fn order_projection_copies(
        &mut self,
        orders: &[(InstructionId, ProjectionCopyOrder)],
        projections: [InstructionId; 2],
    ) -> Result<(), (InstructionId, &'static str)> {
        for &(id, order) in orders {
            let Some(index) = projections.iter().position(|&projection| projection == id) else {
                return Err((id, "a projection copy order requires a projection"));
            };

            if !self.projections.iter().any(|transfer| transfer.index == index && transfer.fixed.is_some()) {
                return Err((id, "a projection copy order requires two inputs staged together in each panel"));
            }

            self.copy_order[index] = order;
        }

        Ok(())
    }

    /// Describes the physical issue order. The report and tuning key include every wait, panel and lookahead.
    pub(crate) fn order(&self) -> String {
        let publication = if self.early { "publish early" } else { "publish together" };
        let mut order = publication.to_owned();
        if self.overlapped_stores() {
            order.push_str(", overlapped stores [1, 0] after final updates");
        }

        if self.initialize_with_updates {
            order.push_str(", initialize both sums with their first updates");
        }

        if let Some(columns) = self.fragment_columns {
            order.push_str(&format!(", {columns}-column row fragments, one arrival per row warp"));
            if self.release_by_warp {
                order.push_str(", first projection read release per warp");
            }

            match self.fragment_join {
                FragmentJoin::AfterEvaluation => {}
                FragmentJoin::BeforeEvaluation => {
                    order.push_str(", second projection joins before fragment evaluation")
                }
                FragmentJoin::Shared => order.push_str(", shared fragment join"),
            }
        }

        for i in 0..2 {
            if self.first_copy(i) {
                order.push_str(&format!(", projection {i} includes its invariant on the first visit"));
            }

            if let Some(slot) = self.joint[i] {
                order.push_str(&format!(", projection {i} includes update slot {slot}"));
            }
        }

        if let Some(signal) = self.reduction_copy {
            order.push_str(&format!(", first reduction input on {signal:?}"));
        }

        if let Some([early, late]) = self.row_copies {
            order.push_str(&format!(", independent row copies [{early}, {late}]"));
        }

        if self.row_releases() {
            order.push_str(", independent row releases");
        }

        if self.custom_roles {
            order.push_str(&format!(
                ", setup {:?}, rows {:?}, reduction {:?}, stores {:?}, drain {:?}",
                self.setup(),
                self.row_steps(),
                self.reduction_steps(),
                self.stores(),
                self.drain()
            ));
        }

        let projections = self
            .projections
            .iter()
            .map(|copy| if self.split { (copy.index, copy.panel) } else { (copy.panel, copy.index) });
        if !projections.is_sorted() || !self.updates.is_sorted_by_key(|copy| copy.index) || self.interleaved() {
            for step in self.program.copies() {
                if let SplitProductStep::Copy { complete, .. } = step {
                    order.push_str(&format!(", copy {complete:?}"));
                }
            }
        }

        for transfer in &self.projections {
            if transfer.panel == 0 && transfer.fixed.is_some() {
                let index = transfer.index;
                let [first, second] = self.copy_order[index].pair("changing", "invariant");
                order.push_str(&format!(", projection {index} copies {first} then {second}"));
            }
        }

        for &issue in &self.issues {
            let step = match issue {
                Issue::Wait(CopyWait::Previous(signal)) => format!("wait for prior {signal:?}"),
                Issue::Wait(CopyWait::Current(signal)) => format!("wait for {signal:?}"),
                Issue::Project { index, panel, advance, .. } => {
                    let iteration = if advance { "next " } else { "" };
                    format!("{iteration}projection {index} panel {panel}")
                }
                Issue::Encoded { project: true, .. } => "encoded projections".into(),
                Issue::Encoded { project: false, .. } => "encoded updates and reduction".into(),
                Issue::Update { slot } => format!("update {}", 1 - slot),
                Issue::Reduce => "reduction".into(),
                Issue::Commit { complete, .. } => format!("commit {complete:?}"),
            };

            order.push_str(", ");
            order.push_str(&step);
        }

        order
    }
}

/// Caps a dense panel at one shared tile. Each block supplies 64 rows of the contraction.
pub(crate) fn panel_width(channels: usize, data_type: DataType) -> usize {
    channels.min(TILE_BYTES * 8 / 64 / data_type.bit_width())
}

/// Orders the transfers of one iteration and the waits after the final iteration. The copy warps stage the
/// changing inputs of both projections before the updates. With two panels they also stage the invariant inputs,
/// because only one panel fits at a time. A projection with no dense panels uses the row warps instead.
fn transfers(panels: [usize; 2], split: bool, separate: bool, early: bool, mut issue: impl FnMut(SplitProductStep)) {
    if panels == [0, 0] {
        return;
    }

    if split {
        // Two updates release their halves separately. The next projection of the same tile reuses both halves in the
        // order in which its update consumes them.
        for index in 0..2 {
            let previous = [Completion::Partial(index), Completion::Updated(index)];
            for (panel, signal) in previous.into_iter().enumerate() {
                issue(SplitProductStep::Copy {
                    complete: Completion::Load(panel, index),
                    wait: CopyWait::Previous(signal),
                });
            }
        }

        for index in 0..2 {
            issue(SplitProductStep::Copy {
                complete: Completion::Staged(1 - index),
                wait: CopyWait::Current(Completion::Projected(index)),
            });
        }

        issue(SplitProductStep::Drain(Completion::Partial(0)));
        issue(SplitProductStep::Drain(Completion::Partial(1)));
    } else {
        for panel in 0..2 {
            for (index, &count) in panels.iter().enumerate() {
                if panel >= count {
                    continue;
                }

                let wait = if panel == 0 {
                    CopyWait::Previous(if separate { Completion::Projected(index) } else { Completion::Updated(index) })
                } else {
                    CopyWait::Current(Completion::Partial(index))
                };

                issue(SplitProductStep::Copy { complete: Completion::Load(panel, index), wait });
            }
        }

        for slot in 0..2 {
            let wait = if separate {
                CopyWait::Previous(Completion::Updated(slot))
            } else {
                CopyWait::Current(Completion::Projected(slot))
            };

            issue(SplitProductStep::Copy { complete: Completion::Staged(slot), wait });
        }

        // A separate update slot lets the copy warp defer acquisition of the first projection until the next
        // iteration. Without an early reader that leaves its final notification outstanding. The second commit
        // covers both products but cannot establish delivery of the first notification.
        if separate && !early && panels[0] != 0 {
            issue(SplitProductStep::Drain(Completion::Projected(0)));
        }
    }

    issue(SplitProductStep::Drain(Completion::Updated(0)));
    issue(SplitProductStep::Drain(Completion::Updated(1)));
}

/// Builds one iteration of the elected issuer. A zero panel count denotes a projection whose data and scales
/// the row warps supply. Other projections consume one or two panels from the copy warp. With two panels the
/// first commit releases the shared slot before the second transfer reuses it.
pub(crate) fn issues(
    channels: usize,
    panels: [usize; 2],
    early: bool,
    wide: bool,
    order: Option<&SplitProductOrder>,
) -> Vec<Issue> {
    let mut issues = Vec::with_capacity(16);
    let mixed = panels[0] == 0 && panels[1] != 0;

    // Projection scales reuse the preceding reduction's columns. Both blocks must release them before any copy.
    if panels[0] == 0 {
        let (packed, copied, complete) = if mixed {
            (Completion::Load(0, 0), Completion::Load(1, 0), Completion::Projected(0))
        } else {
            (Completion::Transformed, Completion::Staged(0), Completion::Projected(1))
        };

        issues.push(Issue::Wait(CopyWait::Previous(Completion::Released)));
        issues.push(Issue::Wait(CopyWait::Current(packed)));
        issues.push(Issue::Encoded { project: true, copied });

        // With no early reader, the ordinary projection's commit covers both products.
        if early || !mixed {
            issues.push(Issue::Commit { complete });
        }
    }

    if panels[1] == 0 {
        issues.push(Issue::Wait(CopyWait::Current(Completion::Ready)));
        issues.push(Issue::Encoded { project: false, copied: Completion::Staged(1) });
    } else {
        // With 128 channels each update releases a whole input slot. If the copy warp waits for the second
        // update before loading either input, starting the next projection after the first update would deadlock.
        let first_copy = order.and_then(|order| {
            order.steps().iter().find_map(|step| match step {
                SplitProductStep::Copy { wait, .. } => Some(*wait),
                _ => None,
            })
        });
        let waits_for_second = first_copy == Some(CopyWait::Previous(Completion::Updated(1)));
        let first = early && !mixed && (channels == 256 || channels == 128 && !waits_for_second);
        let advance = [first, first && channels == 128 && !wide];

        // With 256 rows, the default order lets the second projection reuse the preceding reduction's tensor columns.
        // Waiting here lets the copy warp refill its input while the reduction is in flight.
        if wide {
            issues.push(Issue::Wait(CopyWait::Previous(Completion::Released)));
        }

        // The row warps can start on the first result alone or wait for the second commit to acquire both.
        for pass in (0..channels.div_ceil(256)).rev() {
            for (index, &panels) in panels.iter().enumerate().skip(usize::from(mixed)) {
                if pass < panels && !advance[index] {
                    let complete = if pass == 0 { Completion::Projected(index) } else { Completion::Partial(index) };
                    issues.push(Issue::Project { index, panel: panels - pass - 1, advance: false, complete });
                }
            }
        }

        if !early {
            issues.push(Issue::Wait(CopyWait::Current(Completion::Ready)));
        }
        for (slot, advance) in advance.into_iter().enumerate() {
            issues.push(Issue::Wait(CopyWait::Current(Completion::Staged(slot))));
            if early {
                let second = if wide { Completion::Partial(1) } else { Completion::Ready };
                issues.push(Issue::Wait(CopyWait::Current([Completion::Transformed, second][slot])));
            }
            issues.push(Issue::Update { slot });
            if advance {
                issues.push(Issue::Project {
                    index: slot,
                    panel: 0,
                    advance: true,
                    complete: Completion::Projected(slot),
                });
            }
        }

        if wide {
            issues.push(Issue::Wait(CopyWait::Current(Completion::Ready)));
        } else if !mixed {
            issues.push(Issue::Wait(CopyWait::Previous(Completion::Released)));
        }
        issues.push(Issue::Reduce);
    }

    issues.push(Issue::Commit { complete: Completion::Reduced });
    issues
}

/// Builds one iteration of each role between the two cluster rendezvous. Only the setup and final stores
/// run even if the loop is empty. The matrix warp expands `Issue` independently of the other three roles.
fn timeline(
    channels: usize,
    panels: [usize; 2],
    rows: Option<DataType>,
    early: bool,
    wide: Option<WideBuffers>,
) -> Vec<SplitProductStep> {
    let mut steps = Vec::with_capacity(40);

    if rows.is_some() {
        steps.push(SplitProductStep::StageMatrices);
    }

    if panels[0] == 0 {
        steps.push(SplitProductStep::PackInvariants);
    }

    steps.extend([SplitProductStep::InitializeBarriers, SplitProductStep::ClearSums, SplitProductStep::Join]);

    let split = rows == Some(DataType::BF16) && channels == 256;
    let separate = rows == Some(DataType::F8E4M3FN) || wide == Some(WideBuffers::SeparateUpdates);

    transfers(panels, split, separate, early, |step| steps.push(step));
    steps.push(SplitProductStep::Issue);

    if panels[0] == 0 {
        steps.push(SplitProductStep::PackProjections);
    }

    steps.push(SplitProductStep::StageRows);

    if panels[0] == 0 {
        steps.push(SplitProductStep::Arrive(if panels[1] == 0 {
            Completion::Transformed
        } else {
            Completion::Load(0, 0)
        }));
    }

    if early {
        steps.extend([
            SplitProductStep::Acquire(Completion::Projected(0)),
            SplitProductStep::PublishRows,
            SplitProductStep::Arrive(Completion::Transformed),
        ]);
    }

    // For dense updates the exchange precedes Ready. With encoded updates the row warps write both destinations,
    // including their separate scale groups.
    steps.push(SplitProductStep::Acquire(Completion::Projected(1)));

    if rows.is_none() {
        steps.push(SplitProductStep::PackUpdates);
    }

    steps.push(SplitProductStep::PublishRows);
    if wide.is_some() {
        // The second update reads the local packed rows. Only the reduction needs the peer's quadrant.
        // A single-panel projection leaves its partial completion available for the local publication.
        steps.push(SplitProductStep::Arrive(Completion::Partial(1)));
    }

    if rows.is_some() {
        steps.push(SplitProductStep::Exchange);
    }

    steps.push(SplitProductStep::Arrive(Completion::Ready));

    // The changing matrices and both orientations of the block-scaled rows share a single slot. Their last consumer
    // is the streamed reduction.
    if rows.is_none() {
        steps.push(SplitProductStep::Acquire(Completion::Reduced));
    }

    // Release the tensor columns immediately after the last read. The shared slabs become available after the
    // bulk reads finish. The global writes can still be pending until the drain.
    let width = channels.min(256) / 2;
    let slab = REDUCTION_SLAB[1];
    steps.push(SplitProductStep::Acquire(Completion::Reduced));
    for first in (0..width).step_by(2 * slab) {
        steps.push(SplitProductStep::Read(first));
        if first + 2 * slab == width {
            steps.push(SplitProductStep::Release);
        }
        steps.extend([SplitProductStep::Reduce(first), SplitProductStep::Reduce(first + slab)]);
    }

    steps.extend([
        SplitProductStep::DrainReductions,
        SplitProductStep::Join,
        SplitProductStep::StoreSum(0),
        SplitProductStep::StoreSum(1),
        SplitProductStep::Retire,
    ]);

    steps
}

#[cfg(test)]
pub(crate) mod tests {
    use crate::kernels::gpu::scheduling::placement::Completion;
    use crate::kernels::gpu::scheduling::work::LoopWork;
    use crate::kernels::gpu::tests::projection_definition;

    use super::*;

    // The lowering tests damage one part of an otherwise complete schedule to exercise the verifier.
    pub(crate) fn replace_first_panel<Matrix>(
        protocol: &mut SplitProductProtocol<Matrix>,
        matrix: Matrix,
        bytes: usize,
    ) {
        let transfer = &mut protocol.projections[0];
        transfer.matrix = matrix;
        transfer.bytes = bytes;
    }

    pub(crate) fn issues_mut<Matrix>(protocol: &mut SplitProductProtocol<Matrix>) -> &mut Vec<Issue> {
        &mut protocol.issues
    }

    pub(crate) fn drain_mut<Matrix>(protocol: &mut SplitProductProtocol<Matrix>) -> &mut Vec<Completion> {
        &mut protocol.drain
    }

    #[test]
    fn test_enable_row_releases() {
        let mut protocol =
            SplitProductProtocol::build(128, [1, 1], Some(DataType::BF16), true, None, None, |_, _| ((), 0));
        assert_eq!(protocol.enable_row_releases(), Err("row releases require independent row copies"));
        assert_eq!(protocol.signal_count(), SIGNALS);
        protocol.configure_rows([1, 0]);
        assert!(!protocol.row_releases());
        assert_eq!(protocol.signal_count(), SIGNALS + 1);
        assert!(!protocol.order().contains("independent row releases"));
        for _ in 0..2 {
            protocol.enable_row_releases().unwrap();
            assert!(protocol.row_releases());
            assert_eq!(protocol.signal_count(), SIGNALS + 3);
            assert!(protocol.order().contains("independent row releases"));
        }
    }

    #[test]
    fn test_enable_overlapped_stores() {
        let definition = projection_definition::<1, 32, 1>(32, 32);
        let work = LoopWork::new(&definition.verify().unwrap()).unwrap();
        let step = work.entry().only_loop().unwrap();
        let build = || SplitProductProtocol::build(128, [1, 1], Some(DataType::BF16), true, None, None, |_, _| ((), 0));
        let mut protocol = build();
        let ordinary = SplitProductOrder::new(&step, protocol.program.steps()).unwrap();
        assert_eq!(protocol.stores(), [0, 1]);
        assert!(!protocol.overlapped_stores());
        assert!(!protocol.order().contains("overlapped stores"));
        protocol.enable_overlapped_stores().unwrap();
        assert_eq!(protocol.stores(), [1, 0]);
        assert!(protocol.overlapped_stores());
        assert!(protocol.order().contains("overlapped stores [1, 0]"));

        let mut explicit = build();
        explicit.order_roles(&ordinary).unwrap();
        assert_eq!(
            explicit.enable_overlapped_stores(),
            Err("overlapped stores require sums in update issue order [1, 0]")
        );
        assert_eq!(explicit.stores(), [0, 1]);
        assert!(!explicit.overlapped_stores());

        let mut compatible = build();
        compatible.order_roles(&SplitProductOrder::new(&step, protocol.program.steps()).unwrap()).unwrap();
        compatible.enable_overlapped_stores().unwrap();
        assert_eq!(compatible.stores(), [1, 0]);
        assert!(compatible.overlapped_stores());
    }

    #[test]
    fn test_split_product_order_new() {
        let definition = projection_definition::<1, 32, 1>(32, 32);
        let work = LoopWork::new(&definition.verify().unwrap()).unwrap();
        let step = work.entry().only_loop().unwrap();
        SplitProductOrder::new(&step, &[SplitProductStep::Join; 64]).unwrap();
        for steps in [&[][..], &[SplitProductStep::Join; 65]] {
            let Err(Error::Instruction { location, source }) = SplitProductOrder::new(&step, steps) else { panic!() };
            assert_eq!(location.instruction(), step.instruction());
            assert!(matches!(
                *source,
                Error::Invalid { message } if message == "a split-product order requires between 1 and 64 steps",
            ));
        }

        let invalid = Completion::Staged(2);
        for action in [
            SplitProductStep::Copy { complete: invalid, wait: CopyWait::Previous(Completion::Reduced) },
            SplitProductStep::Copy { complete: Completion::Staged(0), wait: CopyWait::Current(invalid) },
            SplitProductStep::Drain(invalid),
            SplitProductStep::Acquire(invalid),
            SplitProductStep::Arrive(invalid),
        ] {
            let result = SplitProductOrder::new(&step, &[SplitProductStep::Join, action]);
            assert!(matches!(
                result,
                Err(Error::Invalid { message }) if message == "completion `Staged(2)` requires indices in `0..2`",
            ));
        }
    }
}
