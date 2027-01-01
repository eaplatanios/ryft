//! Places the synchronization objects and tensor memory views of a split-product schedule.
//!
//! A [warp join](WarpJoin) synchronizes a fixed group of threads by hardware index. A [completion](Completion) signals
//! the end of asynchronous work through an eight-byte object in shared memory. Each block uses the same layout so that
//! a peer can address its copy of a completion barrier at the same offset.
//!
//! [`SplitProductPlacement`] records the resolved locations. The tensor memory allocation has 512 columns per block.
//! The layout below divides the columns into four groups of 128 for projections with 128 rows. The two projections
//! share one group. Scale transfers follow the group whose storage they reuse. With twice as many rows each projection
//! needs its own group. The reduction then reuses the upper half of a projection after its last reader. Select that
//! layout with [`SplitProductPlacement::sharing_reduction`].
//!
//! ```text
//! column  0               128             256          320          384             512
//!         ┌───────────────┬───────────────┬────────────┬────────────┬───────────────┐
//!         │     sum 0     │     sum 1     │ projection │ projection │   reduction   │
//!         │               │               │     0      │     1      │               │
//!         └───────────────┴───────────────┴────────────┴────────────┴───────────────┘
//! ```

use std::array;
use std::fmt::Debug;

use crate::kernels::gpu::Error;
use crate::kernels::gpu::scheduling::split_products::ISSUER_WARPS;

/// Width of each independently placeable group of tensor columns.
pub(crate) const GROUP_COLUMNS: usize = 128;

/// First logical tensor memory column of each running sum in the split-product schedule, in sum order. A sum has at
/// most 256 output columns per cluster. Each block holds 64 of its rows and stacks the two halves of the output columns
/// in tensor memory rows 0 to 63 and 64 to 127, so the sum occupies at most 128 columns.
pub(crate) const SUM_COLUMNS: [usize; 2] = [0, 128];

/// First logical tensor memory column of each projection in the split-product schedule. A projection has 128 output
/// columns and occupies 64 tensor memory columns, stacked like a sum. After the transformed rows are in shared memory,
/// the scales of block-scaled updates and of a block-scaled reduction can reuse both ranges.
pub(crate) const PROJECTION_COLUMNS: [usize; 2] = [256, 320];

/// First logical tensor memory column of the product added to global memory. It occupies at most
/// 128 columns, stacked like a sum. After both blocks have read the product, the scales of block-scaled projections can
/// reuse the range.
pub(crate) const REDUCTION_COLUMN: usize = 384;

/// A full projection uses all 128 rows and all columns of one group. Together the two projections occupy the groups
/// otherwise used by both half projections and the reduction.
pub(crate) const FULL_PROJECTION_COLUMNS: [usize; 2] = [PROJECTION_COLUMNS[0], REDUCTION_COLUMN];

/// Number of tensor memory columns that each block allocates in both schedules, which is all of them.
pub(crate) const TENSOR_COLUMNS: usize = 512;

/// Number of completion barriers in each block. They occupy the last `8 * SIGNALS` bytes of the shared allocation of
/// the pipeline. Every split-product schedule reserves all of them even if its products use fewer.
pub(crate) const SIGNALS: usize = 17;

/// Byte offset from the aligned start of one block's shared memory allocation. Use a [`SplitProductOffset`] to select a
/// slot within the allocation of a split-product schedule.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct SharedOffset(
    /// Requested byte displacement from the aligned base.
    usize,
);

impl SharedOffset {
    /// Requests an exact offset. Admission checks alignment, capacity and overlap with other live allocations.
    pub fn new(bytes: usize) -> Self {
        Self(bytes)
    }

    /// Returns the requested byte offset.
    pub fn bytes(self) -> usize {
        self.0
    }
}

/// Byte offset from the start of a split-product schedule's shared allocation in each block. The compiler chooses where
/// that allocation starts, and `product_placement` in the compiler report lists the slots relative to it.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct SplitProductOffset(
    /// Requested byte displacement within the split-product allocation.
    usize,
);

impl SplitProductOffset {
    /// Requests an exact offset. Admission checks that a projection slot of the right size starts there.
    pub fn new(bytes: usize) -> Self {
        Self(bytes)
    }

    /// Returns the requested byte offset.
    pub fn bytes(self) -> usize {
        self.0
    }
}

/// Group of warps that must reach a named barrier together.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum WarpJoin {
    /// The eight warps that publish transformed rows.
    Rows,

    /// The four warps that read and store the reduction.
    Reduction,
}

/// A hardware barrier index in `1..16`. Index zero belongs to the whole block.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct JoinIndex(
    /// Validated hardware index of the named barrier.
    u8,
);

impl JoinIndex {
    /// Selects the hardware index of a [warp join](WarpJoin).
    ///
    /// # Errors
    ///
    /// Returns [`Error::Invalid`] if `index` is zero or at least 16.
    pub fn new(index: usize) -> Result<Self, Error> {
        if !(1..16).contains(&index) {
            return Err(Error::Invalid { message: format!("warp join index {index} is outside `1..16`") });
        }

        Ok(Self(index as u8))
    }

    /// Returns the hardware barrier index.
    pub fn index(self) -> usize {
        self.0 as usize
    }
}

/// A completion barrier in each block. A transaction addresses the leader's copy, a multicast commit addresses both
/// copies and a peer transfer addresses the other copy. The projections use program order and the updates use issue
/// order, which is the reverse of sum order. All panel and product indices must be zero or one.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum Completion {
    /// Copies for a panel or half, indexed by panel and then projection.
    Load(usize, usize),

    /// Staging of an update's input, or a group of scale copies for block-scaled products.
    Staged(usize),

    /// First half of a split update or first panel of a projection. With 256 projection rows, the
    /// second slot instead signals that both blocks have packed their local inputs for the second update.
    Partial(usize),

    /// Last panel of a projection.
    Projected(usize),

    /// Last product of an update.
    Updated(usize),

    /// Early publication of the second transformed input, or of the packed projection inputs.
    Transformed,

    /// Publication of all transformed rows.
    Ready,

    /// Completion of the reduction product.
    Reduced,

    /// Last read of the reduction product.
    Released,

    /// Receipt of the quadrant sent by the peer.
    Received,
}

impl Completion {
    /// Returns the logical index used for arrival counts and waits. Only the address depends on the placement.
    pub(crate) fn index(self) -> usize {
        match self {
            Self::Load(panel, i) => 2 * panel + i,
            Self::Staged(i) => 4 + i,
            Self::Partial(i) => 6 + i,
            Self::Projected(i) => 8 + i,
            Self::Updated(i) => 10 + i,
            Self::Transformed => 12,
            Self::Ready => 13,
            Self::Reduced => 14,
            Self::Released => 15,
            Self::Received => 16,
        }
    }

    /// Checks each index before flattening it. For example, `Load(0, 2)` would alias `Load(1, 0)`.
    pub(super) fn validate_index(self) -> Result<usize, Error> {
        let valid = match self {
            Self::Load(panel, i) => panel < 2 && i < 2,
            Self::Staged(i) | Self::Partial(i) | Self::Projected(i) | Self::Updated(i) => i < 2,
            Self::Transformed | Self::Ready | Self::Reduced | Self::Released | Self::Received => true,
        };
        if !valid {
            return Err(Error::Invalid { message: format!("completion `{self:?}` requires indices in `0..2`") });
        }

        Ok(self.index())
    }
}

/// Byte offset from the start of the 136-byte barrier region at the end of each block's shared allocation.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct BarrierOffset(
    /// Index of the eight-byte slot within the barrier region.
    u8,
);

impl BarrierOffset {
    /// Selects one of the 17 eight-byte slots in the barrier region.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Invalid`] if `bytes` is misaligned or outside the region.
    pub fn new(bytes: usize) -> Result<Self, Error> {
        if !bytes.is_multiple_of(8) || bytes >= SIGNALS * 8 {
            return Err(Error::Invalid {
                message: format!("completion barrier offset {bytes} must be a multiple of 8 in `0..136`"),
            });
        }

        Ok(Self((bytes / 8) as u8))
    }

    /// Returns the offset in bytes within the barrier region.
    pub fn bytes(self) -> usize {
        self.0 as usize * 8
    }
}

/// A product's view of the split-product schedule's tensor memory allocation.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum TensorView {
    /// A running sum in sum order, starting at zero.
    Sum(usize),

    /// A projection in program order, starting at zero.
    Projection(usize),

    /// The product added to global memory.
    Reduction,
}

impl TensorView {
    /// Returns the view's index and its first column in the logical allocation.
    fn location(self, shared_projection: Option<usize>) -> Result<(usize, usize), Error> {
        let projections = if shared_projection.is_some() { FULL_PROJECTION_COLUMNS } else { PROJECTION_COLUMNS };
        match self {
            Self::Sum(i) => SUM_COLUMNS.get(i).map(|&column| (i, column)),
            Self::Projection(i) => projections.get(i).map(|&column| (2 + i, column)),
            Self::Reduction => {
                Some((4, shared_projection.map_or(REDUCTION_COLUMN, |i| projections[i] + GROUP_COLUMNS / 2)))
            }
        }
        .ok_or_else(|| Error::Invalid { message: format!("tensor view `{self:?}` requires an index in `0..2`") })
    }
}

/// Starting column relative to the base of the 512-column tensor memory allocation.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct TensorColumn(
    /// Index of the first column relative to the tensor memory base.
    usize,
);

impl TensorColumn {
    /// Selects a starting column. [`SplitProductPins::tensor`] and
    /// [`WholeProductBlocks::update_at`](super::WholeProductBlocks::update_at) check the alignment of each view.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Invalid`] if `column` falls outside the allocation.
    pub fn new(column: usize) -> Result<Self, Error> {
        if column >= TENSOR_COLUMNS {
            return Err(Error::Invalid { message: format!("tensor memory column {column} is outside `0..512`") });
        }

        Ok(Self(column))
    }

    /// Returns the column number in the allocation.
    pub fn column(self) -> usize {
        self.0
    }
}

/// Physical locations shared by both blocks of a split-product schedule. The default uses warp joins 1 and 2 and
/// assigns the completion barriers consecutive slots in declaration order. The placement retains which locations the
/// caller required, independently of pin order. Only the resolved locations affect native code.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct SplitProductPlacement {
    /// Warp that elects the matrix issuer, which is 12 or 13, or [`None`] if the caller did not choose one. In that
    /// case, warp 13 elects it.
    matrix_warp: Option<u8>,

    /// Hardware barrier index in `1..16` of each [`WarpJoin`], in declaration order. The two indices are distinct.
    joins: [u8; 2],

    /// Physical eight-byte slot in the barrier region of each completion, indexed by [`Completion::index`]. The entries
    /// are a permutation of `0..SIGNALS`.
    slots: [u8; SIGNALS],

    /// Projection whose upper half the reduction reuses, or `None` for separate reduction storage.
    shared_projection: Option<usize>,

    /// Physical group of 128 tensor memory columns that holds each logical group. The entries are a permutation.
    groups: [u8; TENSOR_COLUMNS / GROUP_COLUMNS],

    // Keep the constraints in the configuration key even when they agree with the default placement.
    /// Whether the caller required the location of each [`WarpJoin`], in declaration order.
    pinned_joins: [bool; 2],

    /// Whether the caller required the slot of each completion, indexed by [`Completion::index`].
    pinned_slots: [bool; SIGNALS],

    /// Whether the caller pinned each [`TensorView`], with the two sums first, then the two projections and the
    /// reduction. Pinning one view leaves the entry of another view in its group unset.
    pinned_views: [bool; 5],
}

impl Default for SplitProductPlacement {
    fn default() -> Self {
        Self {
            matrix_warp: None,
            joins: [1, 2],
            slots: array::from_fn(|i| i as u8),
            shared_projection: None,
            groups: array::from_fn(|i| i as u8),
            pinned_joins: [false; 2],
            pinned_slots: [false; SIGNALS],
            pinned_views: [false; 5],
        }
    }
}

impl SplitProductPlacement {
    /// Reserves the locations selected by `build`, then assigns the remaining resources. Any unpinned resource keeps
    /// its default location if free. Pass the result to [`Schedule::split_products`](super::Schedule::split_products).
    ///
    /// ```rust
    /// # use ryft_mosaic::kernels::gpu::Error;
    /// # use ryft_mosaic::kernels::gpu::scheduling::{
    /// #     BarrierOffset, SplitProductPlacement, Completion, JoinIndex, WarpJoin,
    /// # };
    /// # fn main() -> Result<(), Error> {
    /// let placement = SplitProductPlacement::new(|pins| {
    ///     pins.join(WarpJoin::Rows, JoinIndex::new(2)?)?;
    ///     pins.barrier(Completion::Ready, BarrierOffset::new(0)?)
    /// })?;
    /// assert_eq!(placement.join(WarpJoin::Reduction).index(), 1);
    /// assert_eq!(placement.barrier(Completion::Ready)?.bytes(), 0);
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// # Errors
    ///
    /// Propagates errors from `build`, including conflicting pins and unsupported tensor views.
    pub fn new(build: impl FnOnce(&mut SplitProductPins) -> Result<(), Error>) -> Result<Self, Error> {
        Self::allocate(None, build)
    }

    /// Places two full projections in separate groups of 128 columns. The reduction reuses the upper 64 columns of
    /// `projection`. Pinning either view fixes both. Unpinned groups keep their default locations when available.
    /// Admission requires 256 projection rows and verifies that the matrix order and all tensor memory readers permit
    /// this reuse.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Invalid`] if `projection` is outside `0..2`. Propagates errors from `build`.
    pub fn sharing_reduction(
        projection: usize,
        build: impl FnOnce(&mut SplitProductPins) -> Result<(), Error>,
    ) -> Result<Self, Error> {
        if projection >= FULL_PROJECTION_COLUMNS.len() {
            return Err(Error::Invalid {
                message: format!("reduction requires a projection in `0..2`, got {projection}"),
            });
        }
        Self::allocate(Some(projection), build)
    }

    /// Applies the requested pins and places the remaining buffers around any shared projection.
    fn allocate(
        shared_projection: Option<usize>,
        build: impl FnOnce(&mut SplitProductPins) -> Result<(), Error>,
    ) -> Result<Self, Error> {
        let mut pins = SplitProductPins {
            shared_projection,
            matrix_warp: None,
            joins: [None; 16],
            barriers: [None; SIGNALS],
            groups: [None; 4],
            views: [false; 5],
        };

        build(&mut pins)?;

        let joins = resolve(&pins.joins, 1, |join| join as usize);
        let slots = resolve(&pins.barriers, 0, Completion::index);
        Ok(Self {
            matrix_warp: pins.matrix_warp,
            joins,
            slots,
            shared_projection,
            groups: resolve(&pins.groups, 0, |view| view.location(shared_projection).unwrap().1 / GROUP_COLUMNS),
            pinned_joins: joins.map(|index| pins.joins[index as usize].is_some()),
            pinned_slots: slots.map(|index| pins.barriers[index as usize].is_some()),
            pinned_views: pins.views,
        })
    }

    /// Returns the warp that elects one matrix issuer in the first block. The default is warp 13.
    pub fn matrix_warp(&self) -> usize {
        self.matrix_warp.map_or(ISSUER_WARPS.end - 1, usize::from)
    }

    /// Returns the warp whose first thread issues dense transfers. It stays idle for fully scaled products.
    pub fn copy_warp(&self) -> usize {
        if self.matrix_warp() == ISSUER_WARPS.start { ISSUER_WARPS.end - 1 } else { ISSUER_WARPS.start }
    }

    /// Returns the hardware index of the named join.
    pub fn join(&self, join: WarpJoin) -> JoinIndex {
        JoinIndex(self.joins[join as usize])
    }

    /// Returns the location of `completion` in the barrier region of either block.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Invalid`] for an invalid panel or product index.
    pub fn barrier(&self, completion: Completion) -> Result<BarrierOffset, Error> {
        Ok(BarrierOffset(self.slots[completion.validate_index()?]))
    }

    /// Returns the first physical column of a product in each block.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Invalid`] for a sum or projection index outside `0..2`.
    pub fn tensor(&self, view: TensorView) -> Result<TensorColumn, Error> {
        Ok(TensorColumn(self.column(view.location(self.shared_projection)?.1)))
    }

    /// Returns the projection requested to share its upper half with the reduction.
    pub(crate) fn shared_projection(&self) -> Option<usize> {
        self.shared_projection
    }

    /// Returns whether the caller fixed any tensor column.
    pub(crate) fn has_tensor_pins(&self) -> bool {
        self.pinned_views.contains(&true)
    }

    /// An explicit warp assignment must preserve both issuer roles if the caller pinned them.
    pub(crate) fn has_issuer_pin(&self) -> bool {
        self.matrix_warp.is_some()
    }

    /// Maps a logical tensor column to its physical group, preserving offsets inside that group. The split-product
    /// schedule protocol checks that every access stays in one group, including all reads of packed scales.
    pub(crate) fn column(&self, logical: usize) -> usize {
        usize::from(self.groups[logical / GROUP_COLUMNS]) * GROUP_COLUMNS + logical % GROUP_COLUMNS
    }

    /// Returns the hardware indices in row and reduction order.
    pub(crate) fn joins(&self) -> &[u8; 2] {
        &self.joins
    }

    /// Returns the physical slot of each logical completion barrier.
    pub(crate) fn slots(&self) -> &[u8; SIGNALS] {
        &self.slots
    }
}

/// Exact locations requested while building a [`SplitProductPlacement`]. Each call reserves one location in both
/// blocks.
pub struct SplitProductPins {
    /// Requested warp for the matrix issuer, which is 12 or 13, or [`None`] until the caller chooses one.
    matrix_warp: Option<u8>,

    /// Join reserved at each hardware barrier index. Index zero belongs to the whole block and is never reserved.
    joins: [Option<WarpJoin>; 16],

    /// Completion reserved at each eight-byte slot of the barrier region.
    barriers: [Option<Completion>; SIGNALS],

    /// Projection whose upper half the reduction reuses, if any.
    shared_projection: Option<usize>,

    /// Product reserved at each physical group of 128 tensor memory columns. A shared group has one representative so
    /// that requests for either view reserve the same group.
    groups: [Option<TensorView>; TENSOR_COLUMNS / GROUP_COLUMNS],

    /// Whether each view was pinned explicitly, with the two sums first, then the two projections and the reduction.
    /// This detects a repeated pin of a projection, which `groups` cannot distinguish from a pin of the other one.
    views: [bool; 5],
}

impl SplitProductPins {
    /// Chooses which of warps 12 and 13 issues the products. The other warp issues dense copies. The row and
    /// reduction warps keep their positions because each reads a specific set of tensor memory rows.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Invalid`] for any other warp or a second assignment.
    pub fn matrix_warp(&mut self, index: usize) -> Result<(), Error> {
        if !ISSUER_WARPS.contains(&index) {
            return Err(Error::Invalid { message: format!("the matrix warp must be 12 or 13, got {index}") });
        }
        if let Some(previous) = self.matrix_warp {
            return Err(Error::Invalid { message: format!("warp {previous} already issues the products") });
        }

        self.matrix_warp = Some(index as u8);
        Ok(())
    }

    /// Pins a group of warps to a named barrier.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Invalid`] if the group or the index is already reserved.
    pub fn join(&mut self, join: WarpJoin, index: JoinIndex) -> Result<(), Error> {
        reserve(&mut self.joins, join, index.index(), |i| format!("warp join index {i}"))
    }

    /// Pins a completion barrier to an offset within the final 136 bytes of shared memory.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Invalid`] for an invalid index, a duplicate completion or an occupied slot.
    pub fn barrier(&mut self, completion: Completion, offset: BarrierOffset) -> Result<(), Error> {
        completion.validate_index()?;
        reserve(&mut self.barriers, completion, offset.0 as usize, |i| {
            format!("completion barrier bytes {}..{}", 8 * i, 8 * (i + 1))
        })
    }

    /// Pins a product within its block's tensor allocation. Each sum occupies an aligned group of 128 columns. With
    /// [`SplitProductPlacement::new`] the projections occupy consecutive halves of a third group and the reduction uses
    /// a fourth group. With [`SplitProductPlacement::sharing_reduction`] both projections are aligned and the reduction
    /// starts 64 columns after the selected projection. Pinning either member of a shared group fixes both locations.
    /// Any scales that reuse a group move with it.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Invalid`] for an unknown or repeated product, a misaligned starting column or a conflicting
    /// reservation of the same group.
    pub fn tensor(&mut self, view: TensorView, column: TensorColumn) -> Result<(), Error> {
        let (index, logical) = view.location(self.shared_projection)?;
        let offset = logical % GROUP_COLUMNS;
        if column.column() % GROUP_COLUMNS != offset {
            return Err(Error::Invalid {
                message: format!(
                    "tensor view `{view:?}` requires offset {offset} in a group of 128 columns, got {}",
                    column.column()
                ),
            });
        }

        if self.views[index] {
            return Err(Error::Invalid { message: format!("tensor view `{view:?}` is already pinned") });
        }

        let slot = column.column() / GROUP_COLUMNS;
        let group = match (self.shared_projection, view) {
            (None, TensorView::Projection(_)) => TensorView::Projection(0),
            (Some(index), TensorView::Reduction) => TensorView::Projection(index),
            _ => view,
        };
        if self.groups[slot] != Some(group) {
            reserve(&mut self.groups, group, slot, |slot| {
                format!("tensor columns {}..{}", slot * GROUP_COLUMNS, (slot + 1) * GROUP_COLUMNS)
            })?;
        }

        self.views[index] = true;

        Ok(())
    }
}

/// Checks both sides of a reservation before changing the builder.
fn reserve<T: Copy + Debug + Eq>(
    slots: &mut [Option<T>],
    resource: T,
    index: usize,
    location: impl Fn(usize) -> String,
) -> Result<(), Error> {
    if let Some(other) = slots[index] {
        return Err(Error::Invalid {
            message: format!("cannot pin `{:?}` to {}, already reserved by `{:?}`", resource, location(index), other),
        });
    }

    if let Some(previous) = slots.iter().position(|slot| *slot == Some(resource)) {
        return Err(Error::Invalid {
            message: format!("cannot pin `{:?}` to {}, already at {}", resource, location(index), location(previous)),
        });
    }

    slots[index] = Some(resource);

    Ok(())
}

/// Inverts the reservations into a table indexed by logical resource. Displaced resources take the remaining locations
/// in order. There is always space because the checked pins are distinct.
fn resolve<T: Copy, const N: usize>(pins: &[Option<T>], first: usize, index: impl Fn(T) -> usize) -> [u8; N] {
    let mut locations = [None; N];
    for (slot, &pin) in pins.iter().enumerate() {
        if let Some(resource) = pin {
            locations[index(resource)] = Some(slot as u8);
        }
    }

    for (i, location) in locations.iter_mut().enumerate() {
        if pins[first + i].is_none() {
            location.get_or_insert((first + i) as u8);
        }
    }

    let mut free = (first..pins.len()).map(|i| i as u8).filter(|i| !locations.contains(&Some(*i)));
    locations.map(|location| location.unwrap_or_else(|| free.next().expect("one location per resource")))
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use super::*;

    #[test]
    fn test_join_index_new() {
        assert_eq!(JoinIndex::new(15).unwrap().index(), 15);
        for i in [0, 16] {
            assert!(matches!(
                JoinIndex::new(i),
                Err(Error::Invalid { message }) if message == format!("warp join index {i} is outside `1..16`"),
            ));
        }
    }

    #[test]
    fn test_barrier_offset_new() {
        assert_eq!(BarrierOffset::new(128).unwrap().bytes(), 128);
        for bytes in [4, 136, usize::MAX] {
            assert!(matches!(
                BarrierOffset::new(bytes),
                Err(Error::Invalid { message })
                    if message == format!("completion barrier offset {bytes} must be a multiple of 8 in `0..136`"),
            ));
        }
    }

    #[test]
    fn test_tensor_column_new() {
        assert_eq!(TensorColumn::new(511).unwrap().column(), 511);
        assert!(matches!(
            TensorColumn::new(512),
            Err(Error::Invalid { message }) if message == "tensor memory column 512 is outside `0..512`",
        ));
    }

    #[test]
    fn test_split_product_placement_new() {
        let original = SplitProductPlacement::default();
        assert_eq!(SplitProductPlacement::new(|_| Ok(())).unwrap(), original);
        assert_eq!(*original.joins(), [1, 2]);
        assert_eq!(*original.slots(), [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]);

        // The last barrier displaces the first, which must also skip the slot reserved by the second panel.
        let placement = SplitProductPlacement::new(|pins| {
            pins.join(WarpJoin::Reduction, JoinIndex::new(1)?)?;
            pins.barrier(Completion::Received, BarrierOffset::new(0)?)?;
            pins.barrier(Completion::Load(1, 0), BarrierOffset::new(128)?)
        })
        .unwrap();
        assert_eq!(placement.join(WarpJoin::Rows).index(), 2);
        assert_eq!(placement.join(WarpJoin::Reduction).index(), 1);
        assert_eq!(placement.barrier(Completion::Load(0, 0)).unwrap().bytes(), 16);
        assert_eq!(*placement.slots(), [2, 1, 16, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 0]);

        // Explicit requests for the remaining locations leave the resolved schedule unchanged.
        let explicit = SplitProductPlacement::new(|pins| {
            pins.barrier(Completion::Load(0, 0), BarrierOffset::new(16)?)?;
            pins.barrier(Completion::Load(1, 0), BarrierOffset::new(128)?)?;
            pins.barrier(Completion::Received, BarrierOffset::new(0)?)?;
            pins.join(WarpJoin::Rows, JoinIndex::new(2)?)?;
            pins.join(WarpJoin::Reduction, JoinIndex::new(1)?)
        })
        .unwrap();
        assert_eq!(explicit.slots(), placement.slots());
        assert_eq!(explicit.joins(), placement.joins());
        assert_ne!(explicit, placement);
    }

    #[test]
    fn test_split_product_placement_sharing_reduction() {
        for index in 0..2 {
            let placement = SplitProductPlacement::sharing_reduction(index, |_| Ok(())).unwrap();
            let projection = placement.tensor(TensorView::Projection(index)).unwrap();
            let reduction = placement.tensor(TensorView::Reduction).unwrap();
            assert_eq!(reduction.column(), projection.column() + 64);
            assert_eq!(placement.shared_projection(), Some(index));
        }
        assert!(SplitProductPlacement::sharing_reduction(2, |_| Ok(())).is_err());
    }

    #[test]
    fn test_split_product_pins_matrix_warp() {
        let placement = SplitProductPlacement::new(|pins| pins.matrix_warp(12)).unwrap();
        assert_eq!(placement.matrix_warp(), 12);
        assert_eq!(placement.copy_warp(), 13);

        for index in [11, 14] {
            let result = SplitProductPlacement::new(|pins| pins.matrix_warp(index));
            assert!(matches!(
                result,
                Err(Error::Invalid { message }) if message == format!("the matrix warp must be 12 or 13, got {index}"),
            ));
        }
        let result = SplitProductPlacement::new(|pins| {
            pins.matrix_warp(13)?;
            pins.matrix_warp(12)
        });
        assert!(matches!(
            result,
            Err(Error::Invalid { message }) if message == "warp 13 already issues the products",
        ));
    }

    #[test]
    fn test_split_product_pins_join() {
        let conflict = SplitProductPlacement::new(|pins| {
            pins.join(WarpJoin::Rows, JoinIndex::new(7)?)?;
            pins.join(WarpJoin::Reduction, JoinIndex::new(7)?)
        });
        assert!(matches!(
            conflict,
            Err(Error::Invalid { message })
                if message == "cannot pin `Reduction` to warp join index 7, already reserved by `Rows`",
        ));
    }

    #[test]
    fn test_split_product_pins_barrier() {
        let conflict = SplitProductPlacement::new(|pins| {
            pins.barrier(Completion::Ready, BarrierOffset::new(8)?)?;
            pins.barrier(Completion::Reduced, BarrierOffset::new(8)?)
        });
        assert!(matches!(
            conflict,
            Err(Error::Invalid { message })
                if message == "cannot pin `Reduced` to completion barrier bytes 8..16, already reserved by `Ready`",
        ));

        let duplicate = SplitProductPlacement::new(|pins| {
            pins.barrier(Completion::Ready, BarrierOffset::new(0)?)?;
            pins.barrier(Completion::Ready, BarrierOffset::new(8)?)
        });
        assert!(matches!(
            duplicate,
            Err(Error::Invalid { message })
                if message == "cannot pin `Ready` to completion barrier bytes 8..16, already at completion barrier \
                               bytes 0..8",
        ));

        // A bad index must fail before flattening, even when the resulting slot would fit.
        for completion in [Completion::Load(0, 2), Completion::Load(usize::MAX, 1), Completion::Updated(2)] {
            let result = SplitProductPlacement::new(|pins| pins.barrier(completion, BarrierOffset::new(0)?));
            assert!(matches!(
                result,
                Err(Error::Invalid { message })
                    if message == format!("completion `{completion:?}` requires indices in `0..2`"),
            ));
        }
    }

    #[test]
    fn test_split_product_pins_shared_reduction() {
        // Pin the reduction first. Only its projection moves with it. The other projection and the displaced sum can
        // both be placed independently.
        let pins = [
            (TensorView::Reduction, 192),
            (TensorView::Projection(0), 128),
            (TensorView::Projection(1), 0),
            (TensorView::Sum(0), 384),
            (TensorView::Sum(1), 256),
        ];
        let place = |pins: &[(TensorView, usize)]| {
            SplitProductPlacement::sharing_reduction(0, |builder| {
                for &(view, column) in pins {
                    builder.tensor(view, TensorColumn::new(column)?)?;
                }
                Ok(())
            })
        };
        let placement = place(&pins).unwrap();
        let mut reversed = pins;
        reversed.reverse();
        assert_eq!(placement, place(&reversed).unwrap());
        for (view, column) in pins {
            assert_eq!(placement.tensor(view).unwrap().column(), column);
        }

        let partial = place(&pins[..1]).unwrap();
        assert_eq!(partial.tensor(TensorView::Projection(0)).unwrap().column(), 128);
        assert_eq!(partial.tensor(TensorView::Projection(1)).unwrap().column(), 384);
        assert_eq!(partial.tensor(TensorView::Sum(1)).unwrap().column(), 256);
        let second = SplitProductPlacement::sharing_reduction(1, |builder| {
            builder.tensor(TensorView::Projection(1), TensorColumn::new(0)?)
        })
        .unwrap();
        assert_eq!(second.tensor(TensorView::Reduction).unwrap().column(), 64);
        assert_eq!(second.tensor(TensorView::Projection(0)).unwrap().column(), 256);
        assert_ne!(second, partial);

        for bad in [
            &[(TensorView::Reduction, 192), (TensorView::Projection(0), 256)][..],
            &[(TensorView::Projection(0), 128), (TensorView::Projection(1), 128)],
            &[(TensorView::Projection(1), 128), (TensorView::Sum(0), 128)],
            &[(TensorView::Reduction, 64), (TensorView::Reduction, 64)],
            &[(TensorView::Projection(1), 320)],
            &[(TensorView::Reduction, 128)],
            &[(TensorView::Projection(usize::MAX), 128)],
        ] {
            assert!(matches!(place(bad), Err(Error::Invalid { .. })), "{bad:?}");
        }
        assert!(matches!(SplitProductPlacement::sharing_reduction(2, |_| Ok(())), Err(Error::Invalid { .. })));
    }

    #[test]
    fn test_split_product_pins_tensor() {
        let placement = SplitProductPlacement::new(|pins| {
            pins.tensor(TensorView::Sum(0), TensorColumn::new(0)?)?;
            pins.tensor(TensorView::Sum(1), TensorColumn::new(128)?)?;
            pins.tensor(TensorView::Projection(0), TensorColumn::new(256)?)?;
            pins.tensor(TensorView::Projection(1), TensorColumn::new(320)?)?;
            pins.tensor(TensorView::Reduction, TensorColumn::new(384)?)
        });
        assert_eq!(placement.unwrap().pinned_views, [true; 5]);

        // Move both projections by pinning only the second one. The displaced sum takes their old group.
        let moved =
            SplitProductPlacement::new(|pins| pins.tensor(TensorView::Projection(1), TensorColumn::new(64)?)).unwrap();
        assert_eq!(moved.tensor(TensorView::Projection(0)).unwrap().column(), 0);
        assert_eq!(moved.tensor(TensorView::Sum(0)).unwrap().column(), 256);
        assert_eq!(moved.tensor(TensorView::Reduction).unwrap().column(), 384);

        let conflict = SplitProductPlacement::new(|pins| {
            pins.tensor(TensorView::Reduction, TensorColumn::new(128)?)?;
            pins.tensor(TensorView::Sum(0), TensorColumn::new(128)?)
        });
        assert!(matches!(
            conflict,
            Err(Error::Invalid { message })
                if message == "cannot pin `Sum(0)` to tensor columns 128..256, already reserved by `Reduction`",
        ));

        let duplicate = SplitProductPlacement::new(|pins| {
            pins.tensor(TensorView::Sum(1), TensorColumn::new(128)?)?;
            pins.tensor(TensorView::Sum(1), TensorColumn::new(128)?)
        });
        assert!(matches!(
            duplicate,
            Err(Error::Invalid { message })
                if message == "tensor view `Sum(1)` is already pinned",
        ));
        assert!(matches!(
            SplitProductPlacement::new(|pins| pins.tensor(TensorView::Projection(2), TensorColumn::new(320)?)),
            Err(Error::Invalid { message })
                if message == "tensor view `Projection(2)` requires an index in `0..2`",
        ));
        assert!(matches!(
            SplitProductPlacement::new(|pins| pins.tensor(TensorView::Reduction, TensorColumn::new(320)?)),
            Err(Error::Invalid { message })
                if message == "tensor view `Reduction` requires offset 0 in a group of 128 columns, got 320",
        ));
    }
}
