//! Physical ownership of work within one block. A layout describes assignments independently of the implementation of
//! each role. Planning checks which roles the selected program can use.

use std::fmt::Debug;
use std::iter::once;
use std::ops::Range;

use crate::kernels::gpu::scheduling::explicit::OrdinaryChoices;
use crate::kernels::gpu::synchronization::ProductBarrier;
use crate::kernels::gpu::{Error, Target};

/// Work assigned to contiguous, complete warps by a [`WarpLayout`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum WarpRole {
    /// Compute rows from the projected tiles.
    Rows,

    /// Rescale accumulated rows between projections.
    Correction,

    /// Read partial products and reduce them into the destination.
    Reduction,

    /// Issue matrix instructions and their commits.
    Matrix,

    /// Stage matrix inputs. When the schedule requests a grid claim immediately after input issue, the same participant
    /// also issues that claim.
    Copy,

    /// Publish completed output tiles.
    Store,

    /// Forward completion between the two blocks of a cluster.
    Relay,

    /// Complete a partially occupied warpgroup without issuing another operation.
    ///
    /// These warps still participate in block setup. A trailing range can exit after its register transfer when the
    /// other roles own every remaining operation of a single grid visit.
    Reserve,

    /// Compute explicitly assigned rows of an ordinary schedule, identified by a caller-chosen number.
    Work(usize),
}

/// Disjoint warp ranges and optional register budgets for one block.
///
/// Use [`Options::with_warp_layout`](super::super::Options::with_warp_layout) to request the layout. The selected
/// implementation checks role counts, participants and supported combinations. A layout can also describe independent
/// computations assigned with [`WarpRoles`](super::WarpRoles).
///
/// ```rust
/// # use ryft_mosaic::kernels::gpu::Error;
/// # use ryft_mosaic::kernels::gpu::scheduling::{WarpLayout, WarpRole};
/// # fn layout() -> Result<(), Error> {
/// let layout = WarpLayout::new(|roles| {
///     roles.assign(WarpRole::Work(0), 2..4)?;
///     roles.assign(WarpRole::Work(1), 0..2)
/// })?;
/// assert_eq!(layout.threads_per_block(), 128);
/// assert_eq!(layout.threads(WarpRole::Work(0)), Some(64..128));
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct WarpLayout<Role = WarpRole> {
    /// In physical order, so the same layout has the same key regardless of assignment order.
    ranges: Vec<(Role, Range<usize>)>,

    /// Entry allocation and each group's request, in physical order.
    limits: Option<RegisterLimits>,
}

impl<Role: Copy + Debug + Eq> WarpLayout<Role> {
    /// Assigns every warp in a block exactly once. Physical order determines the launch dimensions.
    ///
    /// # Errors
    ///
    /// Propagates assignment errors and rejects gaps, empty blocks or an incomplete register allocation.
    pub fn new(build: impl FnOnce(&mut WarpAssignments<Role>) -> Result<(), Error>) -> Result<Self, Error> {
        let mut assignments = WarpAssignments { layout: Self { ranges: Vec::new(), limits: None } };
        build(&mut assignments)?;
        let mut layout = assignments.layout;
        layout.ranges.sort_by_key(|(_, range)| range.start);
        let mut next = 0;
        for (role, range) in &layout.ranges {
            if next != range.start {
                return Err(Error::Invalid {
                    message: format!("unassigned warps {next}..{} before {role:?}", range.start),
                });
            }
            next = range.end;
        }
        if next == 0 {
            return Err(Error::Invalid { message: "a warp layout needs at least one role".into() });
        }
        if let Some(limits) = &layout.limits {
            let covered = limits.requests.len() * if limits.per_warp { 1 } else { 4 };
            if covered != next {
                return Err(Error::Invalid {
                    message: format!("register limits cover {covered} warps but the layout uses {next}"),
                });
            }
        }
        Ok(layout)
    }

    /// Returns the physical warp indices of this role or `None` if it was not assigned.
    pub fn warps(&self, role: Role) -> Option<Range<usize>> {
        self.ranges.iter().find(|(owner, _)| *owner == role).map(|(_, range)| range.clone())
    }

    /// Returns the physical thread indices of this role.
    pub fn threads(&self, role: Role) -> Option<Range<usize>> {
        self.warps(role).map(|range| range.start * 32..range.end * 32)
    }

    /// Returns the thread count required by the complete layout, including all issuers.
    pub fn threads_per_block(&self) -> usize {
        self.ranges.last().unwrap().1.end * 32
    }

    /// Returns limits in physical order, one per warpgroup unless [`Self::has_per_warp_limits`] is true.
    pub fn register_limits(&self) -> Option<&[u16]> {
        self.limits.as_ref().map(|limits| limits.requests.as_slice())
    }

    /// Whether the caller explicitly opted into experimental per-warp register requests.
    pub fn has_per_warp_limits(&self) -> bool {
        self.limits.as_ref().is_some_and(|limits| limits.per_warp)
    }

    /// Returns the required initial registers per thread if redistribution was requested.
    pub fn initial_registers(&self) -> Option<u16> {
        self.limits.as_ref().map(|limits| limits.initial)
    }

    /// Maps application labels to supported work, preserving physical warp indices and register budgets. Adjacent
    /// ranges bound to the same task form one contiguous range, in physical order.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Invalid`] for disjoint ranges of one task or reserve warps that do not complete one partially
    /// occupied warpgroup. The selected schedule checks its own participant requirements.
    pub fn bind(self, mut task: impl FnMut(Role) -> WarpRole) -> Result<WarpLayout, Error> {
        let mut ranges: Vec<(WarpRole, Range<usize>)> = Vec::with_capacity(self.ranges.len());
        for (label, range) in self.ranges {
            let role = task(label);
            if let Some((last, prior)) = ranges.last_mut()
                && role == *last
            {
                prior.end = range.end;
            } else if ranges.iter().any(|(existing, _)| *existing == role) {
                return Err(Error::Invalid {
                    message: format!("assignment {label:?} at {range:?} splits {role:?} into disjoint ranges"),
                });
            } else {
                ranges.push((role, range));
            }
        }

        let layout = WarpLayout { ranges, limits: self.limits };
        layout.validate_reserve()?;
        Ok(layout)
    }
}

impl WarpLayout {
    /// Checks a closed set of roles and the exact number of warps needed for each role.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Invalid`] for any unsupported, missing or incorrectly sized role.
    pub fn validate_roles(&self, required: &[(WarpRole, usize)]) -> Result<(), Error> {
        for &(role, count) in required {
            let warps = self.warps(role);
            if warps.as_ref().map(Range::len) != Some(count) {
                return Err(Error::Invalid { message: format!("{role:?} requires {count} warps, got {warps:?}") });
            }
        }
        for (role, range) in &self.ranges {
            if !required.iter().any(|(expected, _)| expected == role) {
                return Err(Error::Invalid {
                    message: format!("this schedule has no {role:?} role for warps {range:?}"),
                });
            }
        }
        Ok(())
    }

    /// Returns the roles and their warp ranges in physical order.
    pub(crate) fn assignments(&self) -> impl Iterator<Item = (WarpRole, Range<usize>)> + '_ {
        self.ranges.iter().cloned()
    }

    /// Returns an assignment suitable for [`WarpRoles::assign`](super::WarpRoles::assign).
    ///
    /// # Errors
    ///
    /// Returns [`Error::Invalid`] if no such work range was assigned.
    pub fn work(&self, index: usize) -> Result<Range<u32>, Error> {
        self.warps(WarpRole::Work(index))
            .map(|range| range.start as u32..range.end as u32)
            .ok_or_else(|| Error::Invalid { message: format!("no warps assigned to Work({index})") })
    }

    /// Match the layout to the actual assignments of the ordinary row schedule in both directions.
    pub(crate) fn validate_rows(&self, choices: &OrdinaryChoices) -> Result<(), Error> {
        if choices.register_limits().is_some() || choices.copy_warp() {
            return Err(Error::Invalid {
                message: "a work layout cannot override a dedicated copy warp or existing register limits".into(),
            });
        }
        let rows = choices.rows();
        let consumed = |range: &Range<usize>| range.start as u32..range.end as u32;
        for (role, range) in &self.ranges {
            if !rows.values().any(|row| *row.warps() == consumed(range)) {
                return Err(Error::Invalid { message: format!("{role:?} has no computation on warps {range:?}") });
            }
        }
        for row in rows.values() {
            if !self.ranges.iter().any(|(_, range)| *row.warps() == consumed(range)) {
                return Err(Error::Invalid { message: format!("warps {:?} have no matching work role", row.warps()) });
            }
        }
        Ok(())
    }

    /// Checks the reserve and the requirements for register redistribution on this target.
    pub(crate) fn validate_target(&self, target: &Target, empty: bool) -> Result<(), Error> {
        self.validate_reserve()?;
        if self.limits.is_some() {
            if empty {
                return Err(Error::Invalid { message: "register limits require a non-empty grid".into() });
            }
            target.validate_register_redistribution()?;
        }
        Ok(())
    }

    /// Checks that reserved warps complete one partially occupied warpgroup.
    fn validate_reserve(&self) -> Result<(), Error> {
        let next = self.threads_per_block() / 32;
        if let Some(reserve) = self.warps(WarpRole::Reserve)
            && (!next.is_multiple_of(4) || reserve.len() >= 4 || reserve.start / 4 != (reserve.end - 1) / 4)
        {
            return Err(Error::Invalid {
                message: format!("reserve warps {reserve:?} must complete one partially occupied warpgroup"),
            });
        }
        Ok(())
    }
}

/// Assignments made during [`WarpLayout::new`]. A completed layout cannot be modified.
pub struct WarpAssignments<Role = WarpRole> {
    /// Partial layout, validated after the author finishes assigning roles.
    layout: WarpLayout<Role>,
}

impl<Role: Copy + Debug + Eq> WarpAssignments<Role> {
    /// Assigns one role to a non-empty range of physical warp indices, starting at zero.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Invalid`] for an empty range, more than 32 warps, a duplicate role or overlapping work.
    pub fn assign(&mut self, role: Role, warps: Range<usize>) -> Result<(), Error> {
        if warps.is_empty() || warps.end > 32 {
            return Err(Error::Invalid {
                message: format!("{role:?} needs a non-empty range of warps within `0..32`, got {warps:?}"),
            });
        }
        for (other, range) in &self.layout.ranges {
            if role == *other || warps.start < range.end && range.start < warps.end {
                return Err(Error::Invalid {
                    message: format!("warp assignment {role:?} {warps:?} conflicts with {other:?} {range:?}"),
                });
            }
        }
        self.layout.ranges.push((role, warps));
        Ok(())
    }

    /// Assigns one or more whole warpgroups, each consisting of four consecutive warps. For example, group 1 covers
    /// warps 4 through 7.
    ///
    /// # Errors
    ///
    /// Rejects empty ranges and indices outside the block limit of eight groups. The same conflict checks as in
    /// [`Self::assign`] apply when mixing warps and warpgroups.
    pub fn assign_warpgroups(&mut self, role: Role, groups: Range<usize>) -> Result<(), Error> {
        if groups.is_empty() || groups.end > 8 {
            return Err(Error::Invalid {
                message: format!("{role:?} needs a non-empty range of warpgroups within `0..8`, got {groups:?}"),
            });
        }
        self.assign(role, 4 * groups.start..4 * groups.end)
    }

    /// Redistributes registers once, before the role loops. Each element sets one limit per thread across four
    /// consecutive warps. The required initial allocation is the average of the limits. A block can complete shared
    /// setup at that initial allocation before the warpgroups separate.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Invalid`] for a second request, fewer than two or more than eight groups, limits outside 24
    /// through 256, or limits and averages that are not multiples of eight. The block must use at most 65,536
    /// registers. A uniform allocation needs no redistribution.
    ///
    /// # Safety
    ///
    /// Before launching, check the initial allocation of the assembled kernel against
    /// [`WarpLayout::initial_registers`]. An incorrect allocation can make a
    /// [setmaxnreg](https://docs.nvidia.com/cuda/parallel-thread-execution/#miscellaneous-instructions-setmaxnreg)
    /// change in the wrong direction or block indefinitely. A launch bound alone does not prove the allocation.
    pub unsafe fn registers(&mut self, limits: impl AsRef<[u16]>) -> Result<(), Error> {
        if self.layout.limits.is_some() {
            return Err(Error::Invalid { message: "warpgroup register limits are already assigned".into() });
        }
        let limits = limits.as_ref();
        if !(2..=8).contains(&limits.len()) || limits.iter().any(|n| !(24..=256).contains(n) || !n.is_multiple_of(8)) {
            return Err(Error::Invalid {
                message: format!("expected 2 to 8 warpgroup limits in multiples of 8 within 24..=256, got {limits:?}"),
            });
        }
        let total = limits.iter().copied().sum::<u16>();
        if !total.is_multiple_of(8 * limits.len() as u16) || limits.iter().all(|&n| n == limits[0]) {
            return Err(Error::Invalid {
                message: format!("warpgroup limits must differ and average a multiple of 8, got {limits:?}"),
            });
        }
        if total > 512 {
            return Err(Error::Invalid {
                message: format!(
                    "warpgroup limits need {} registers per block, maximum is 65536",
                    u32::from(total) * 128
                ),
            });
        }
        self.layout.limits =
            Some(RegisterLimits { initial: total / limits.len() as u16, requests: limits.to_vec(), per_warp: false });
        Ok(())
    }

    /// Requests a register limit per physical warp for an experiment. Execution starts at `initial` registers per
    /// thread. The assigned limits may leave registers unclaimed. Use [`Self::registers`] for warpgroup-uniform
    /// redistribution.
    ///
    /// # Errors
    ///
    /// Rejects duplicate requests, partial or missing warpgroups, limits outside 24 through 256 or off the
    /// eight-register grid, and allocations exceeding the block or initial budget.
    ///
    /// # Safety
    ///
    /// [PTX](https://docs.nvidia.com/cuda/parallel-thread-execution/#miscellaneous-instructions-setmaxnreg) requires
    /// all warps of a warpgroup to execute the same `setmaxnreg` instruction. A non-uniform group violates that
    /// requirement. Its behavior is undefined and non-portable, even through this unsafe interface. Restrict such
    /// requests to isolated experiments that can tolerate a hung kernel or invalid results. Inspect the assembled
    /// instructions and check the actual entry allocation against `initial` before executing. Never rely on the
    /// requested limits as evidence of allocation.
    pub unsafe fn experimental_warp_registers(&mut self, initial: u16, limits: impl AsRef<[u16]>) -> Result<(), Error> {
        let requests = limits.as_ref();
        if self.layout.limits.is_some() {
            return Err(Error::Invalid { message: "a register request is already assigned".into() });
        }
        if !(8..=32).contains(&requests.len()) || !requests.len().is_multiple_of(4) {
            return Err(Error::Invalid {
                message: format!("expected one limit per warp in 2 to 8 full groups, got {} limits", requests.len()),
            });
        }
        if once(&initial).chain(requests).any(|n| !(24..=256).contains(n) || !n.is_multiple_of(8)) {
            return Err(Error::Invalid {
                message: format!("expected multiples of 8 within 24..=256, got initial {initial}, limits {requests:?}"),
            });
        }
        let capacity = usize::from(initial) * requests.len();
        let total = requests.iter().copied().map(usize::from).sum::<usize>();
        if capacity * 32 > 65536 || total > capacity || requests.iter().all(|&n| n == initial) {
            return Err(Error::Invalid {
                message: format!(
                    "redistribution needs a change within the initial allocation and 65536 \
                     registers per block, got {} initially and {} requested",
                    capacity * 32,
                    total * 32
                ),
            });
        }
        self.layout.limits = Some(RegisterLimits { initial, requests: requests.to_vec(), per_warp: true });
        Ok(())
    }
}

/// Initial allocation and requested register limits for one block.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct RegisterLimits {
    /// Required launch allocation in registers per thread.
    initial: u16,

    /// Requested limits in physical warpgroup or warp order.
    requests: Vec<u16>,

    /// Whether the caller explicitly requested experimental per-warp redistribution.
    per_warp: bool,
}

/// Storage of the running sum of a native product, which determines who issues the product.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum AccumulatorStorage {
    /// The block owns the sum of a `tcgen05` product. One thread issues the product for the whole block, and the
    /// computation warps store the initial sum and load the result.
    TensorMemory,

    /// The computation threads own the sum of a WGMMA or `mma.sync` product in their registers. They must therefore
    /// issue the product themselves, as a complete warpgroup or as independent warps.
    Registers,
}

/// Threads of one block that compute, issue native products, own their sums and copy tiles.
///
/// `Plan::product_roles` derives the roles of a block from its launch. The predicates of emission and the checks of who
/// may access, issue, wait and copy read these roles. A single-block product pipeline also derives the roles that its
/// placement requires, and its synchronization checks compare the two. They check the arrival counts independently.
///
/// The paired warp-layout schedule and the two-block schedules assign their warps and arrivals in their own layouts,
/// which they replay themselves. Only their matrix and copy warps appear here. The store warpgroup of a deferred store
/// and the number of matrix warp threads that execute a product are not recorded either.
///
///   | Block                                | Computation | Products           | Ring Copies |
///   | ------------------------------------ | ----------- | ------------------ | ----------- |
///   | `tcgen05`, 128 threads               | 0 to 127    | Thread 0           | 96 to 127   |
///   | `tcgen05`, 256 with a deferred store | 0 to 127    | Thread 0           | 96 to 127   |
///   | `tcgen05`, 192 threads               | 0 to 127    | Thread 128         | 160 to 191  |
///   | `tcgen05`, 320 with paired rows      | 0 to 127    | Thread 256         | 288 to 319  |
///   | Register sums, `n` threads           | All         | All                | Last warp   |
///   | Register sums with a copy warp       | 0 to `n-33` | Computation        | Last warp   |
///
/// The roles say nothing about descriptors, native instructions or the way in which a product reports its completion.
/// These belong to the lowering of each matrix family.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ProductRoles {
    /// Number of threads in the block.
    threads: u32,

    /// Owner of the running sums.
    accumulator: AccumulatorStorage,

    /// Threads that compute array elements and access the sums. With paired rows, this is the first of the two groups.
    computation: Range<u32>,

    /// Threads of all row groups that share the copies and the matrix warp.
    rows: Range<u32>,

    /// Thread that issues the products of sums in tensor memory. Products of sums in registers do not use it.
    tensor_issuer: u32,

    /// Whether the warp of [`Self::tensor_issuer`] only issues products.
    matrix_warp: bool,

    /// Warp that issues the copies of a product ring.
    copies: Range<u32>,

    /// Whether [`Self::copies`] also issues every other asynchronous copy of the block.
    copy_warp: bool,
}

impl ProductRoles {
    /// Describes a block whose computation warps also issue the products and the copies.
    pub(crate) fn shared(accumulator: AccumulatorStorage, threads: u32) -> Self {
        Self {
            threads,
            accumulator,
            computation: 0..threads,
            rows: 0..threads,
            tensor_issuer: 0,
            matrix_warp: false,
            copies: threads.saturating_sub(32)..threads,
            copy_warp: false,
        }
    }

    /// Describes a block with `rows` computation threads followed by the warps that serve them. Sums in tensor memory
    /// need a matrix warp and a copy warp. With 256 rows, they also have a second row group outside
    /// [`Self::computation`]. Sums in registers only need the copy warp, and every row thread computes and issues.
    pub(crate) fn separate(accumulator: AccumulatorStorage, rows: u32) -> Self {
        let (computation, tensor_issuer, copies) = match accumulator {
            AccumulatorStorage::TensorMemory => (0..rows.min(128), rows, rows + 32..rows + 64),
            AccumulatorStorage::Registers => (0..rows, 0, rows..rows + 32),
        };
        Self {
            threads: copies.end,
            accumulator,
            computation,
            rows: 0..rows,
            tensor_issuer,
            matrix_warp: accumulator == AccumulatorStorage::TensorMemory,
            copies,
            copy_warp: true,
        }
    }

    /// Dedicates the last warp to asynchronous copies without removing its threads from the computation. The row
    /// assignments of the kernel decide whether that warp also computes.
    pub(crate) fn with_copy_warp(mut self) -> Self {
        self.copy_warp = true;
        self
    }

    /// Adds a warpgroup that only stores the output of the preceding program.
    pub(crate) fn with_store_warpgroup(mut self) -> Self {
        self.threads += 128;
        self
    }

    /// Moves the matrix warp and the copy warp to the ranges in `layout`, if it assigns them. A schedule with a layout
    /// assigns its computation itself.
    pub(crate) fn with_layout(mut self, layout: &WarpLayout) -> Self {
        let threads = |role| layout.threads(role).map(|range| range.start as u32..range.end as u32);
        if let Some(matrix) = threads(WarpRole::Matrix) {
            self.tensor_issuer = matrix.start;
        }
        if let Some(copies) = threads(WarpRole::Copy) {
            self.copies = copies;
            self.copy_warp = true;
        }
        self
    }

    /// Returns the number of threads in the block.
    pub(crate) fn threads(&self) -> u32 {
        self.threads
    }

    /// Returns the owner of the running sums.
    pub(crate) fn accumulator(&self) -> AccumulatorStorage {
        self.accumulator
    }

    /// Returns the threads that compute array elements, store the initial sums and load the results.
    pub(crate) fn computation(&self) -> Range<u32> {
        self.computation.clone()
    }

    /// Returns whether some threads of the block take no part in the computation.
    pub(crate) fn limits_computation(&self) -> bool {
        self.computation.len() < self.threads as usize
    }

    /// Returns whether a separate warp issues the products.
    pub(crate) fn has_matrix_warp(&self) -> bool {
        self.matrix_warp
    }

    /// Returns the threads that must issue a product together. They also commit it and wait for its completion.
    pub(crate) fn issuers(&self) -> Range<u32> {
        match self.accumulator {
            AccumulatorStorage::TensorMemory => self.tensor_issuer..self.tensor_issuer + 1,
            AccumulatorStorage::Registers => self.computation(),
        }
    }

    /// Returns the warp that issues the copies of a product ring.
    pub(crate) fn copies(&self) -> Range<u32> {
        self.copies.clone()
    }

    /// Returns the threads that issue an ordinary asynchronous copy with `count` producers. These are the last ones of
    /// the block unless some of its threads take no part in the computation or one warp issues all copies.
    pub(crate) fn copy_threads(&self, count: u32) -> Range<u32> {
        if self.copy_warp || self.limits_computation() { self.copies() } else { self.threads - count..self.threads }
    }

    /// Returns the thread that owns the transaction barriers of a copy pipeline and issues its bulk copies. This is
    /// thread zero in a block without a copy warp.
    pub(crate) fn copy_issuer(&self) -> u32 {
        if self.copy_warp { self.copies.start } else { 0 }
    }

    /// Returns the number of arrivals that complete one phase of `barrier`. The bytes of asynchronous copies count
    /// separately.
    ///
    /// All row warps publish the initial sums, and each row group publishes its own rows. The tensor cores signal the
    /// completion of a product once for the whole block. Products with sums in registers complete in each warp.
    pub(crate) fn arrivals(&self, barrier: ProductBarrier) -> usize {
        match (barrier, self.accumulator) {
            (ProductBarrier::Initial, _) => self.rows.len() / 32,
            (ProductBarrier::Rows, _)
            | (ProductBarrier::Projection | ProductBarrier::Release, AccumulatorStorage::Registers) => {
                self.computation.len() / 32
            }
            (ProductBarrier::Input, _)
            | (ProductBarrier::Projection | ProductBarrier::Release, AccumulatorStorage::TensorMemory) => 1,
        }
    }
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use super::ProductBarrier::{Initial, Input, Projection, Release, Rows};
    use super::*;

    /// Requests different budgets for two complete warpgroups.
    fn redistributed_layout() -> WarpLayout {
        WarpLayout::new(|roles| {
            roles.assign(WarpRole::Rows, 0..8)?;
            // SAFETY: These tests never launch the requested layout.
            unsafe { roles.registers([144, 112]) }
        })
        .unwrap()
    }

    #[test]
    fn test_warp_layout_new() {
        let assignments = [
            (WarpRole::Rows, 0..8),
            (WarpRole::Correction, 8..12),
            (WarpRole::Matrix, 12..13),
            (WarpRole::Store, 13..14),
            (WarpRole::Copy, 14..15),
            (WarpRole::Reserve, 15..16),
        ];
        let order = |reverse| {
            WarpLayout::new(|roles| {
                for i in 0..assignments.len() {
                    let (role, range) = assignments[if reverse { assignments.len() - i - 1 } else { i }].clone();
                    roles.assign(role, range)?;
                }
                // SAFETY: No kernel is launched by a layout test.
                unsafe { roles.registers([192, 192, 72, 56]) }
            })
            .unwrap()
        };
        let forward = order(false);
        assert_eq!(forward, order(true));
        assert!(WarpLayout::<WarpRole>::new(|_| Ok(())).is_err());
    }

    #[test]
    fn test_warp_layout_warps() {
        let layout = WarpLayout::new(|roles| roles.assign(WarpRole::Rows, 0..3)).unwrap();
        assert_eq!(layout.warps(WarpRole::Rows), Some(0..3));
        assert_eq!(layout.warps(WarpRole::Relay), None);
    }

    #[test]
    fn test_warp_layout_threads() {
        let layout = WarpLayout::new(|roles| {
            roles.assign(WarpRole::Rows, 0..3)?;
            roles.assign(WarpRole::Copy, 3..4)
        })
        .unwrap();
        assert_eq!(layout.threads(WarpRole::Rows), Some(0..96));
        assert_eq!(layout.threads(WarpRole::Copy), Some(96..128));
        assert_eq!(layout.threads(WarpRole::Relay), None);
    }

    #[test]
    fn test_warp_layout_threads_per_block() {
        let layout = WarpLayout::new(|roles| roles.assign(WarpRole::Rows, 0..5)).unwrap();
        assert_eq!(layout.threads_per_block(), 160);
    }

    #[test]
    fn test_warp_layout_register_limits() {
        let fixed = WarpLayout::new(|roles| roles.assign(WarpRole::Rows, 0..8)).unwrap();
        assert_eq!(fixed.register_limits(), None);
        assert_eq!(redistributed_layout().register_limits(), Some([144, 112].as_slice()));
    }

    #[test]
    fn test_warp_layout_has_per_warp_limits() {
        assert!(!redistributed_layout().has_per_warp_limits());
        let layout = WarpLayout::new(|roles| {
            roles.assign(WarpRole::Rows, 0..8)?;
            // SAFETY: This test only inspects the request.
            unsafe { roles.experimental_warp_registers(128, [144, 144, 144, 144, 112, 112, 112, 112]) }
        })
        .unwrap();
        assert!(layout.has_per_warp_limits());
    }

    #[test]
    fn test_warp_layout_initial_registers() {
        let fixed = WarpLayout::new(|roles| roles.assign(WarpRole::Rows, 0..8)).unwrap();
        assert_eq!(fixed.initial_registers(), None);
        assert_eq!(redistributed_layout().initial_registers(), Some(128));
    }

    #[test]
    fn test_warp_layout_bind() -> Result<(), Error> {
        /// Two input transformations share a group and a third role writes the result.
        #[derive(Copy, Clone, Debug, PartialEq, Eq)]
        enum Transform {
            /// Transform the left input in the first two warps.
            Left,

            /// Transform the right input in the rest of the first warpgroup.
            Right,

            /// Store the result from the second warpgroup.
            Write,
        }

        let layout = WarpLayout::new(|roles| {
            roles.assign(Transform::Right, 2..4)?;
            roles.assign_warpgroups(Transform::Write, 1..2)?;
            roles.assign(Transform::Left, 0..2)?;
            // SAFETY: This test examines placement without launching a kernel.
            unsafe { roles.registers([144, 112]) }
        })?;
        assert_eq!(layout.threads(Transform::Right), Some(64..128));
        let plan = layout.clone().bind(|role| match role {
            Transform::Left | Transform::Right => WarpRole::Work(0),
            Transform::Write => WarpRole::Work(1),
        })?;
        assert_eq!(plan.work(0)?, 0..4);
        assert_eq!(plan.work(1)?, 4..8);
        assert_eq!(plan.threads_per_block(), 256);
        assert_eq!(plan.initial_registers(), Some(128));
        assert_eq!(plan.register_limits(), Some([144, 112].as_slice()));
        assert!(layout.clone().bind(|_| WarpRole::Reserve).is_err());
        assert!(
            layout
                .bind(|role| match role {
                    Transform::Left | Transform::Write => WarpRole::Work(0),
                    Transform::Right => WarpRole::Work(1),
                })
                .is_err()
        );
        Ok(())
    }

    #[test]
    fn test_warp_layout_validate_roles() {
        let layout = WarpLayout::new(|roles| {
            roles.assign(WarpRole::Rows, 0..8)?;
            roles.assign(WarpRole::Copy, 8..9)
        })
        .unwrap();
        layout.validate_roles(&[(WarpRole::Copy, 1), (WarpRole::Rows, 8)]).unwrap();
        assert!(layout.validate_roles(&[(WarpRole::Rows, 8)]).is_err());
        assert!(layout.validate_roles(&[(WarpRole::Rows, 4), (WarpRole::Copy, 1)]).is_err());
        assert!(layout.validate_roles(&[(WarpRole::Rows, 8), (WarpRole::Relay, 1)]).is_err());
    }

    #[test]
    fn test_warp_layout_work() {
        let layout = WarpLayout::new(|roles| roles.assign(WarpRole::Work(2), 0..3)).unwrap();
        assert_eq!(layout.work(2).unwrap(), 0..3);
        assert!(layout.work(0).is_err());
    }

    #[test]
    fn test_warp_layout_validate_target() {
        let split = WarpLayout::new(|roles| {
            roles.assign_warpgroups(WarpRole::Reduction, 0..1)?;
            roles.assign_warpgroups(WarpRole::Rows, 1..3)?;
            roles.assign(WarpRole::Matrix, 12..13)?;
            roles.assign(WarpRole::Copy, 13..14)?;
            roles.assign(WarpRole::Relay, 14..15)?;
            roles.assign(WarpRole::Reserve, 15..16)?;
            // SAFETY: No kernel is launched by a layout test.
            unsafe { roles.registers([136, 136, 136, 104]) }
        })
        .unwrap();
        assert_eq!(split.initial_registers(), Some(128));
        assert_eq!(split.threads(WarpRole::Rows), Some(128..384));
        assert_eq!(split.threads(WarpRole::Relay), Some(448..480));
        let target = Target::new(10, 0).unwrap();
        assert!(split.validate_target(&target, false).is_ok());
        assert!(split.validate_target(&target, true).is_err());
        assert!(split.validate_target(&target.with_ptx_version(7, 8), false).is_err());
        assert!(split.validate_target(&Target::new(9, 1).unwrap(), false).is_err());
    }

    #[test]
    fn test_warp_layout_validate_reserve() {
        for reserve in [3..5, 4..8, 6..7] {
            assert!(
                WarpLayout::new(|roles| {
                    roles.assign(WarpRole::Rows, 0..reserve.start)?;
                    roles.assign(WarpRole::Reserve, reserve)
                })
                .unwrap()
                .validate_reserve()
                .is_err()
            );
        }
    }

    #[test]
    fn test_warp_assignments_assign() {
        for (role, range) in [
            (WarpRole::Copy, 2..3),
            (WarpRole::Rows, 1..3),
            (WarpRole::Rows, 3..4),
            (WarpRole::Rows, 2..2),
            (WarpRole::Rows, 2..33),
        ] {
            assert!(
                WarpLayout::new(|roles| {
                    roles.assign(WarpRole::Copy, 0..2)?;
                    roles.assign(role, range)
                })
                .is_err()
            );
        }
    }

    #[test]
    fn test_warp_assignments_assign_warpgroups() {
        let layout = WarpLayout::new(|roles| roles.assign_warpgroups(WarpRole::Rows, 0..2)).unwrap();
        assert_eq!(layout.warps(WarpRole::Rows), Some(0..8));
        for groups in [0..0, 0..9, 0..usize::MAX] {
            assert!(WarpLayout::new(|roles| roles.assign_warpgroups(WarpRole::Work(0), groups)).is_err());
        }
        assert!(
            WarpLayout::new(|roles| {
                roles.assign_warpgroups(WarpRole::Rows, 0..2)?;
                roles.assign(WarpRole::Copy, 7..8)
            })
            .is_err()
        );
    }

    #[test]
    fn test_warp_assignments_registers() {
        for limits in [
            vec![16, 240],
            vec![8, 264],
            vec![25, 231],
            vec![24, 240],
            vec![128],
            vec![128, 128],
            vec![192, 96, 96],
            vec![240, 240, 240, 208],
        ] {
            let layout = WarpLayout::new(|roles| {
                roles.assign(WarpRole::Work(0), 0..8)?;
                // SAFETY: The test checks only admission.
                unsafe { roles.registers(&limits) }
            });
            assert!(layout.is_err(), "{limits:?}");
        }
        assert!(
            WarpLayout::new(|roles| {
                roles.assign(WarpRole::Work(0), 0..8)?;
                // SAFETY: The test checks only admission.
                unsafe {
                    roles.registers([192, 64])?;
                    roles.registers([64, 192])
                }
            })
            .is_err()
        );
    }

    #[test]
    fn test_warp_assignments_experimental_warp_registers() {
        let layout = |initial, limits: &[u16]| {
            WarpLayout::new(|roles| {
                roles.assign(WarpRole::Work(0), 0..12)?;
                // SAFETY: Only the request is constructed. No kernel is launched.
                unsafe { roles.experimental_warp_registers(initial, limits) }
            })
        };
        let mut requests = [104; 12];
        requests[..8].fill(136);
        requests[11] = 32;
        let plan = layout(128, &requests).unwrap();
        assert!(plan.has_per_warp_limits());
        assert_eq!(plan.register_limits(), Some(requests.as_slice()));
        assert_eq!(plan.initial_registers(), Some(128));
        assert!(layout(120, &requests[..10]).is_err());
        assert!(layout(128, &[96; 16]).is_err());
        assert!(layout(127, &requests).is_err());
        assert!(layout(192, &requests).is_err());
        assert!(layout(104, &requests).is_err());
        requests[11] = 25;
        assert!(layout(128, &requests).is_err());
    }

    #[test]
    fn test_product_roles_tensor_memory() {
        let arrivals =
            |roles: &ProductRoles| [Initial, Input, Projection, Rows, Release].map(|barrier| roles.arrivals(barrier));

        // The computation warps of an ordinary block also issue the products and the copies.
        let shared = ProductRoles::shared(AccumulatorStorage::TensorMemory, 128);
        assert_eq!((shared.threads(), shared.computation()), (128, 0..128));
        assert_eq!((shared.issuers(), shared.copies(), shared.copy_issuer()), (0..1, 96..128, 0));
        assert!(!shared.limits_computation() && !shared.has_matrix_warp());

        assert_eq!((shared.copy_threads(64), shared.copy_threads(128)), (64..128, 0..128));

        let copy_warp = shared.clone().with_copy_warp();
        assert_eq!((copy_warp.copies(), copy_warp.copy_issuer()), (96..128, 96));
        assert_eq!(copy_warp.copy_threads(64), 96..128);
        assert!(!copy_warp.limits_computation());

        // The warpgroup of a deferred store takes no part in the products or their copies.
        let deferred = shared.with_store_warpgroup();
        assert_eq!((deferred.threads(), deferred.computation()), (256, 0..128));
        assert_eq!((deferred.issuers(), deferred.copies(), deferred.copy_issuer()), (0..1, 96..128, 0));
        assert_eq!((deferred.copy_threads(64), deferred.copy_threads(256)), (96..128, 96..128));
        assert!(deferred.limits_computation() && !deferred.has_matrix_warp());

        let specialized = ProductRoles::separate(AccumulatorStorage::TensorMemory, 128);
        assert_eq!((specialized.threads(), specialized.computation()), (192, 0..128));
        assert_eq!((specialized.issuers(), specialized.copies()), (128..129, 160..192));
        assert_eq!(specialized.copy_issuer(), 160);
        assert!(specialized.has_matrix_warp());
        assert_eq!(arrivals(&specialized), [4, 1, 1, 4, 1]);

        // Both row groups publish the initial sums, but each one publishes its own rows.
        let paired = ProductRoles::separate(AccumulatorStorage::TensorMemory, 256);
        assert_eq!((paired.threads(), paired.computation()), (320, 0..128));
        assert_eq!((paired.issuers(), paired.copies()), (256..257, 288..320));
        assert_eq!(arrivals(&paired), [8, 1, 1, 4, 1]);
    }

    #[test]
    fn test_product_roles_registers() {
        // A warpgroup or independent warps hold the sums, so they issue the products and release the inputs themselves.
        for rows in [32, 64, 128, 160, 256] {
            let roles = ProductRoles::separate(AccumulatorStorage::Registers, rows);
            let warps = rows as usize / 32;
            assert_eq!((roles.threads(), roles.computation(), roles.issuers()), (rows + 32, 0..rows, 0..rows));
            assert_eq!((roles.copies(), roles.copy_issuer()), (rows..rows + 32, rows));
            assert!(roles.limits_computation() && !roles.has_matrix_warp());
            assert_eq!(
                [Initial, Input, Projection, Rows, Release].map(|barrier| roles.arrivals(barrier)),
                [warps, 1, warps, warps, warps],
            );
        }

        let shared = ProductRoles::shared(AccumulatorStorage::Registers, 128);
        assert_eq!((shared.issuers(), shared.copies(), shared.copy_issuer()), (0..128, 96..128, 0));
    }

    #[test]
    fn test_product_roles_with_layout() {
        let layout = WarpLayout::new(|roles| {
            roles.assign(WarpRole::Rows, 0..4)?;
            roles.assign(WarpRole::Copy, 4..5)?;
            roles.assign(WarpRole::Matrix, 5..6)
        })
        .unwrap();
        let roles = ProductRoles::separate(AccumulatorStorage::TensorMemory, 128).with_layout(&layout);
        assert_eq!((roles.computation(), roles.issuers()), (0..128, 160..161));
        assert_eq!((roles.copies(), roles.copy_issuer()), (128..160, 128));
        assert!(roles.has_matrix_warp());

        // The roles of a schedule that assigns its computation itself still name the warps that serve it.
        let roles = ProductRoles::shared(AccumulatorStorage::TensorMemory, 192).with_layout(&layout);
        assert_eq!((roles.computation(), roles.issuers(), roles.copies()), (0..192, 160..161, 128..160));
        assert_eq!(roles.copy_issuer(), 128);
        assert!(!roles.has_matrix_warp());
    }
}
