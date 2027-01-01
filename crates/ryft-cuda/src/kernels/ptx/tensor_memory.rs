//! Tensor memory as typed ranges of columns, which [`TensorMemory`] describes.

use std::array::from_fn;
use std::fmt::{Debug, Formatter};
use std::marker::PhantomData;
use std::ops::Range;

use crate::kernels::ptx::builder::KernelBuilder;
use crate::kernels::ptx::instructions::conversions::ConversionOperation;
use crate::kernels::ptx::instructions::registers::SpecialRegister;
use crate::kernels::ptx::instructions::tensor_cores::{TensorAccess, TensorCoreGroup, TensorCoreOperation};
use crate::kernels::ptx::instructions::transaction_barriers::TransactionBarrier;
use crate::kernels::ptx::instructions::{Operand, Operation};
use crate::kernels::ptx::types::{Element, ElementType, HalfPrecision, Pair, RegisterClass, Shared};
use crate::kernels::ptx::values::{IntoValue, Pointer, Value};

/// Number of columns in the tensor memory of a block.
pub(crate) const TENSOR_MEMORY_COLUMNS: u32 = 512;

/// Number of columns that one step of a product reads from a left-hand side input in tensor memory.
pub(super) const STEP_COLUMNS: u32 = 8;

/// Tensor memory of a block. Create it with [`KernelBuilder::tensor_memory`] before the roles separate.
///
/// The memory has 128 rows and 512 columns of 32-bit words, and a kernel allocates all of them.
///
/// ```text
///                column 0          128          256                                 511
///               ┌─────────────────┬────────────┬──────────────────────────────────────┐
/// warp 4n + 0   │ rows 0..32      │            │                                      │
///               ├┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┤            │                                      │
/// warp 4n + 1   │ rows 32..64     │            │                                      │
///               ├┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┤ `columns`  │                                      │
/// warp 4n + 2   │ rows 64..96     │ (128..256) │                                      │
///               ├┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┤            │                                      │
/// warp 4n + 3   │ rows 96..128    │            │                                      │
///               └─────────────────┴────────────┴──────────────────────────────────────┘
/// ```
///
/// [`Self::columns`] names a range of columns together with the type of its elements. The resulting [`TensorColumns`]
/// is a description that lives on the host, so it costs no instruction and several roles can share it. Each warp
/// reaches only the 32 rows that its position in its warpgroup determines. Loads and stores select them automatically,
/// so thread `t` of a block accesses row `t % 128` with [`TensorColumns::load`] and [`TensorColumns::store`].
///
/// # Lifetime
///
/// One warp allocates the memory and later releases it. Other roles join a named barrier behind the allocation before
/// they access columns, and arrive at a named barrier before the release once their accesses have finished.
/// Both barriers have to be outside loops, because the verifier counts their arrivals.
///
/// ```
/// # use ryft_cuda::kernels::ptx::{
/// #     BF16, Error, KernelSignature, Pair, Program, Rounding, Target, TensorCoreGroup, TensorFence, WarpLayout,
/// # };
///
/// #[derive(Copy, Clone, Debug, PartialEq, Eq)]
/// enum Role {
///     Compute,
///     Matrix,
/// }
///
/// # fn main() -> Result<(), Error> {
/// let layout = WarpLayout::new().with_role(0..4, Role::Compute).with_role(4..5, Role::Matrix);
/// let program = Program::trace(&KernelSignature::new("example"), &layout, |k| {
///     let memory = k.tensor_memory(TensorCoreGroup::Block);
///     let scores = memory.columns::<f32>(0..128);
///     let weights = scores.reuse::<Pair<BF16>>(0..64);
///     let phase = k.named_barrier([Role::Compute, Role::Matrix]);
///
///     k.on(Role::Compute, || {
///         phase.join();
///         k.tensor_fence(TensorFence::AfterSynchronization);
///         let row = scores.load::<32>(0);
///         weights.store(0, [row[0].round_pair(row[1], Rounding::NearestEven)]);
///         k.wait_for_tensor_loads();
///         k.wait_for_tensor_stores();
///         k.tensor_fence(TensorFence::BeforeSynchronization);
///         phase.arrive();
///     });
///
///     k.on(Role::Matrix, || {
///         memory.allocate();
///         phase.join();
///         memory.relinquish_permit();
///         phase.join();
///         memory.release();
///     });
///     Ok(())
/// })?;
/// program.verify(Target::Sm100a)?;
/// # Ok(())
/// # }
/// ```
///
/// Loads, stores and products are asynchronous, so issuing one does not mean that it has finished.
///
/// | Instruction              | Finished Behind                            |
/// | ------------------------ | ------------------------------------------ |
/// | [`TensorColumns::load`]  | [`KernelBuilder::wait_for_tensor_loads`]   |
/// | [`TensorColumns::store`] | [`KernelBuilder::wait_for_tensor_stores`]  |
/// | [`MatrixProduct::issue`] | a wait for the barrier of [`Self::commit`] |
///
/// A [`KernelBuilder::tensor_fence`] on each side of a synchronization orders these instructions with it, as in the
/// program above. A commit already contains the fence before its arrival.
///
/// The verifier rejects the following mistakes.
///
///   - An access before the allocation, or a load or store that can still run during the release.
///   - A load or store in the role that issued a product, without a wait for its commit.
///   - A release that can come before a product has finished, because neither a wait of the same role for its commit
///     nor a named barrier behind the commit precedes it.
///   - A product that uses columns while a load or store of the same role can still access them.
///   - A product that nothing commits, and a store for which nothing waits.
///   - Several threads that issue a product or a commit, or several warps of a block that allocate or release.
///   - Overlapping ranges, unless [`TensorColumns::subrange`] or [`TensorColumns::reuse`] derives one from the other.
///   - A missing [`KernelBuilder::tensor_fence`] between a wait and a later access that depends on it, or between a
///     finished load or store and an arrival on which another role with tensor memory relies. The same holds for
///     warps of one role that share rows. [`NamedBarrier::arrive_unfenced`] is the exception for an arrival.
///
/// Authors remain responsible for the order in which different roles use the same columns, and for the following rules.
///
///   - A role that reads the result of a product of another role has to wait for its commit. See [`Self::commit`].
///   - A named barrier behind a commit does not wait for the products. If a release relies on it, in the role that
///     issued them or in another role, some role has to wait for the commit before it arrives there.
///   - If a device value selects the slot of a commit or of a wait, such as the current one of a ring, the verifier
///     does not know which generation it names. The wait then counts for commits to every slot.
///   - A role that overwrites columns has to know that all others have finished with them.
///   - Warps at the same position in different warpgroups share 32 rows. Even in one role, nothing orders their
///     accesses.
///
/// The verifier checks the fences around a synchronization, but not whether it is the right one. It accepts the
/// following mistakes:
///
///   - A wait for the wrong barrier, slot or generation, or a role that never arrives if others arrive in its place.
///   - A load or store without its wait or fence in front of an arrival at a role that does not use tensor memory and
///     passes the arrival on, and an arrival of such a role without a fence.
///   - An arrival of threads that announces a product of their role without a wait for its commit and a fence.
///   - A commit that announces a load or store of its role without the wait or the fence.
///   - An arrival of one warp for several, without a join of these warps behind their fences.
///   - A product of a [`TensorCoreGroup::BlockPair`] that changes columns which the same role still accesses in the
///     other block.
///
/// # Pairs of Blocks
///
/// Products of a [`TensorCoreGroup::BlockPair`] use the same columns in both blocks. A result with 256 rows has its
/// first 128 rows in the block with the even rank and the others in its peer.
/// [`MatrixProduct::result_position`] describes every case.
///
/// [`MatrixProduct::issue`]: crate::kernels::ptx::MatrixProduct::issue
/// [`MatrixProduct::result_position`]: crate::kernels::ptx::MatrixProduct::result_position
/// [`NamedBarrier::arrive_unfenced`]: crate::kernels::ptx::NamedBarrier::arrive_unfenced
// TODO(eaplatanios): Rubin GPUs (i.e., `sm_107a`) also have tensor memory. Check its extents and the positions of
//  results on a device before adding their target.
#[derive(Copy, Clone)]
pub struct TensorMemory<'k> {
    /// Builder that records the instructions.
    kernel: KernelBuilder<'k>,

    /// Blocks that allocate together and that products cover.
    group: TensorCoreGroup,

    /// Word in shared memory that receives the address of the allocation.
    cell: Pointer<'k, Shared, u32>,

    /// Address of the first row and column.
    base: Value<'k, u32>,
}

impl<'k> TensorMemory<'k> {
    /// Allocates all columns. Exactly one warp of each block of the group calls this function once, outside loops.
    /// It waits while another block on the same processor occupies the memory.
    ///
    /// The calling warp can access the columns at once. Other roles join a named barrier after this call.
    #[track_caller]
    pub fn allocate(self) {
        let cell = self.cell.memory("tcgen05.alloc", 4, 4);
        self.kernel.record(Operation::TensorCore(TensorCoreOperation::Allocate(self.group)), vec![cell]);
    }

    /// Gives up the right of the block to allocate, which lets the next block on the same processor proceed as soon as
    /// the columns are free. The warp that allocates them calls this function afterward.
    #[track_caller]
    pub fn relinquish_permit(self) {
        let operation = TensorCoreOperation::RelinquishPermit(self.group);
        self.kernel.record(Operation::TensorCore(operation), vec![]);
    }

    /// Returns the columns. The warp that allocated them calls this function after joining a named barrier at which
    /// all other roles arrive once their last access has finished.
    ///
    /// The products of a pair of blocks access both of them, so neither may release its columns before the other one
    /// has finished. The verifier does not check that the two blocks synchronize.
    #[track_caller]
    pub fn release(self) {
        let operation = TensorCoreOperation::Release(self.group);
        let address = self.cell.load();
        self.kernel.record(Operation::TensorCore(operation), vec![address.operand()]);
    }

    /// Returns the blocks that allocate together and that products cover.
    pub fn group(self) -> TensorCoreGroup {
        self.group
    }

    /// Returns a range of columns whose words hold elements of type `T`.
    ///
    /// Tensor cores read pairs of `F16` or `BF16` elements from tensor memory, so half as many columns of type
    /// [`Pair`] hold them. Results have one `f32` element for each column.
    #[track_caller]
    pub fn columns<T: Element>(self, range: Range<u32>) -> TensorColumns<'k, T> {
        if range.is_empty() || range.end > TENSOR_MEMORY_COLUMNS {
            let Range { start, end } = range;
            let message = format!("columns {start}..{end} are not a range of the {TENSOR_MEMORY_COLUMNS} columns");
            self.kernel.fail("columns", message);
        }

        if T::TYPE.size_bytes() != 4 {
            let message = format!("each column holds 32 bits, but `{}` elements have another size", T::TYPE);
            self.kernel.fail("columns", message);
        }

        let claim = TensorClaim { start: range.start, end: range.end, r#type: T::TYPE };
        let range = TensorRange { claim, start: range.start, end: range.end };
        TensorColumns { memory: self, range, selection: None, marker: PhantomData }
    }

    /// Arrives once at a transaction barrier when all earlier products of the executing thread have finished.
    ///
    /// The thread that issued the products must call this function under the same [`KernelBuilder::elect`] predicate,
    /// because the arrival covers only its own products. The barrier can reside in any block of the cluster.
    /// See [`TransactionBarrier::in_cluster_block`].
    ///
    /// This function does not wait. A role that uses the result has to wait for `barrier` itself.
    ///
    /// ```text
    ///   matrix role                      compute role
    ///   ───────────                      ────────────
    ///   product.issue(result, ...)
    ///   memory.commit(finished)   ────▶  finished.wait(...)
    ///                                    k.tensor_fence(TensorFence::AfterSynchronization)
    ///                                    result.load::<32>(0)
    /// ```
    ///
    /// A named barrier behind the commit does not replace the wait, because the matrix role reaches it before the
    /// product has finished. The verifier rejects the kernel above without the wait, because no role waits for
    /// `finished` then. It accepts the kernel if only another role waits, although the load can then read incomplete
    /// results.
    #[track_caller]
    pub fn commit(self, barrier: TransactionBarrier<'k>) {
        let (operation, inputs) = TensorCoreOperation::commit(self.group, barrier, None);
        self.kernel.record(Operation::TensorCore(operation), inputs);
    }

    /// Arrives like [`Self::commit`], but at the same barrier of several blocks. Bit `i` of `blocks` selects the block
    /// with rank `i`. The kernel needs a cluster of at least two blocks, even if the mask selects only the executing
    /// block.
    ///
    /// The arrival writes to shared memory of the other blocks. None of them may end before it has happened, which a
    /// wait of each block for its own barrier ensures.
    #[track_caller]
    pub fn commit_to_blocks(self, barrier: TransactionBarrier<'k>, blocks: impl IntoValue<'k, u16>) {
        if self.kernel.blocks_per_cluster() == 1 {
            let message = "a commit to selected blocks needs a cluster of at least two blocks";
            self.kernel.fail("commit_to_blocks", message.to_string());
        }

        let blocks = blocks.into_value(self.kernel).operand();
        let (operation, inputs) = TensorCoreOperation::commit(self.group, barrier, Some(blocks));
        self.kernel.record(Operation::TensorCore(operation), inputs);
    }

    /// Returns the address of the first row and column.
    pub(super) fn base(self) -> Value<'k, u32> {
        self.base
    }
}

impl Debug for TensorMemory<'_> {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        formatter.debug_struct("TensorMemory").field("group", &self.group).finish_non_exhaustive()
    }
}

/// Range of tensor memory columns whose words hold elements of type `T`.
///
/// The handle covers all 128 rows of the block. All columns that its functions accept are relative to its first column.
pub struct TensorColumns<'k, T> {
    /// Memory that contains the columns.
    memory: TensorMemory<'k>,

    /// Columns with their origin.
    range: TensorRange,

    /// Ranges among which a device value selects, or [`None`] if the columns are known while tracing.
    selection: Option<TensorSelection<'k>>,

    /// Element type.
    marker: PhantomData<T>,
}

impl<'k, T> TensorColumns<'k, T> {
    /// Returns the range at position `index` of `candidates`, such as the columns of a pipeline stage that several
    /// warps divide among themselves. All threads of a warp must agree on the index.
    ///
    /// The candidates must have the same length and constant distances in increasing order. The verifier assumes that
    /// each access touches all of them. Loads and stores accept the result, but products need columns that are known
    /// while tracing.
    ///
    /// The index must be less than the number of candidates. Nothing checks this for a device value, and a larger one
    /// accesses columns behind the last candidate.
    #[track_caller]
    pub fn select<const N: usize>(candidates: [Self; N], index: impl IntoValue<'k, u32>) -> Self {
        const { assert!(N > 0, "a selection needs at least one range") };
        let first = candidates[0];
        let kernel = first.memory.kernel;
        let index = index.into_value(kernel);
        if let Operand::Constant { bits, .. } = index.operand() {
            let candidate = candidates.get(bits as usize).copied();
            if candidate.is_none() {
                kernel.fail("select", format!("there is no range {bits} among {N} ranges"));
            }

            return candidate.unwrap_or(first);
        }

        let distance = candidates.get(1).map_or(0, |second| second.range.start.saturating_sub(first.range.start));
        let expected = |position: usize| first.range.shifted(position as u32 * distance);
        let matches = |(position, candidate): (usize, &Self)| {
            candidate.selection.is_none() && candidate.range == expected(position)
        };

        if (N > 1 && distance == 0) || !candidates.iter().enumerate().all(matches) {
            let message = "the ranges need the same contents and length at constant increasing distances".to_string();
            kernel.fail("select", message);
        }

        let selection = TensorSelection { candidates: N as u32, distance, offset: index * distance };
        Self { selection: Some(selection), ..first }
    }

    /// Returns the columns. For a selected range, these are the columns of the first candidate.
    pub fn columns(self) -> Range<u32> {
        self.range.columns()
    }

    /// Returns the memory that contains the columns.
    pub(super) fn memory(self) -> TensorMemory<'k> {
        self.memory
    }

    /// Returns the columns with their origin.
    pub(super) fn range(self) -> TensorRange {
        self.range
    }

    /// Returns whether a device value selects the columns.
    pub(super) fn is_selected(self) -> bool {
        self.selection.is_some()
    }

    /// Returns part of the columns, which keeps its contents.
    #[track_caller]
    pub fn subrange(self, range: Range<u32>) -> Self {
        self.part("subrange", range)
    }

    /// Returns part of the columns for new contents of type `U`.
    ///
    /// The two handles name the same memory, so writing through one destroys what the other describes. The verifier
    /// accepts the overlap only because this function states it. It checks that products do not overlap with loads and
    /// stores of the same role that can still be running, and the hardware executes the loads and stores of one warp
    /// in order. The order of different warps remains the responsibility of the author. That includes warps of one
    /// role at the same position in different warpgroups, because they share rows.
    #[track_caller]
    pub fn reuse<U: Element>(self, range: Range<u32>) -> TensorColumns<'k, U> {
        let columns = self.memory.columns::<U>(self.part("reuse", range).columns());
        let range = TensorRange { claim: self.range.claim, ..columns.range };
        TensorColumns { range, selection: self.selection, ..columns }
    }

    /// Returns the columns `range` of this range for `instruction`.
    #[track_caller]
    fn part(self, instruction: &str, range: Range<u32>) -> Self {
        let columns = self.range.columns();
        if range.is_empty() || range.end > columns.len() as u32 {
            let Range { start, end } = range;
            let message = format!("columns {}..{} are not part of a range of {} columns", start, end, columns.len());
            self.memory.kernel.fail(instruction, message);
            return self;
        }

        let (start, end) = (columns.start + range.start, columns.start + range.end);
        Self { range: TensorRange { start, end, ..self.range }, ..self }
    }
}

impl<'k, T: Element> TensorColumns<'k, T> {
    /// Loads `N` consecutive columns of the row that belongs to the executing thread, starting at `column`.
    /// All threads of the warp must call this function together, and `N` must be a power of two up to 128.
    #[track_caller]
    pub fn load<const N: usize>(self, column: u32) -> [Value<'k, T>; N] {
        let kernel = self.memory.kernel;
        let (access, address) = self.access("tcgen05.ld", column, N as u32);
        let operation = TensorCoreOperation::Load(access);
        let registers = kernel.record(Operation::TensorCore(operation), vec![address.operand()]);
        from_fn(|index| Value::from_operand(kernel, Operand::Register(registers[index])))
    }

    /// Stores `N` consecutive columns of the row that belongs to the executing thread, starting at `column`.
    /// All threads of the warp must call this function together, and `N` must be a power of two up to 128.
    #[track_caller]
    pub fn store<const N: usize>(self, column: u32, values: [Value<'k, T>; N]) {
        let (access, address) = self.access("tcgen05.st", column, N as u32);
        let mut inputs = vec![address.operand()];
        inputs.extend(values.map(Value::operand));
        self.memory.kernel.record(Operation::TensorCore(TensorCoreOperation::Store(access)), inputs);
    }

    /// Returns the access to `length` columns from `column` on, and the address of column 0 in the first row that
    /// belongs to the executing warp. If a device value selects the columns, the address also contains their distance
    /// from the first candidate.
    #[track_caller]
    fn access(self, instruction: &str, column: u32, length: u32) -> (TensorAccess, Value<'k, u32>) {
        let range = self.part(instruction, column..column.saturating_add(length)).range;

        // Hardware lets each warp access the 32 rows that its position in its warpgroup selects. The upper half of an
        // address holds the row.
        let rows = (self.memory.kernel.special(SpecialRegister::WarpIndex) & 3) << 21;
        match self.selection {
            Some(TensorSelection { candidates, distance, offset }) => {
                (TensorAccess::new(range, candidates, distance), rows + offset)
            }
            None => (TensorAccess::new(range, 1, 0), rows),
        }
    }
}

impl<T: HalfPrecision> TensorColumns<'_, Pair<T>> {
    /// Returns the eight columns with elements `16 * index..16 * (index + 1)` of each row, which one
    /// [`MatrixProduct`](crate::kernels::ptx::MatrixProduct) contracts.
    #[track_caller]
    pub fn step(self, index: u32) -> Self {
        let start = index.saturating_mul(STEP_COLUMNS);
        self.subrange(start..start.saturating_add(STEP_COLUMNS))
    }
}

impl<T> Copy for TensorColumns<'_, T> {}

impl<T> Clone for TensorColumns<'_, T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Debug for TensorColumns<'_, T> {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        formatter.debug_tuple("TensorColumns").field(&self.range.columns()).finish()
    }
}

/// Ranges at constant distances among which a device value selects.
#[derive(Copy, Clone)]
struct TensorSelection<'k> {
    /// Number of ranges.
    candidates: u32,

    /// Distance between the first columns of successive ranges.
    distance: u32,

    /// Distance from the first range to the selected one.
    offset: Value<'k, u32>,
}

/// Columns and element type with which [`TensorMemory::columns`] created a range.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
struct TensorClaim {
    /// First column.
    start: u32,

    /// End of the columns.
    end: u32,

    /// Type of the elements.
    r#type: ElementType,
}

/// Columns that an instruction accesses, together with their origin.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct TensorRange {
    /// Origin from which [`TensorColumns::subrange`] and [`TensorColumns::reuse`] derived the columns, directly or in
    /// several steps. Ranges that overlap must have the same one.
    claim: TensorClaim,

    /// First column.
    start: u32,

    /// End of the columns.
    end: u32,
}

impl TensorRange {
    /// Returns the first column.
    pub(crate) const fn start(self) -> u32 {
        self.start
    }

    /// Returns the columns.
    pub(crate) const fn columns(self) -> Range<u32> {
        self.start..self.end
    }

    /// Returns the range at the same position of a claim that starts `columns` columns later.
    pub(crate) const fn shifted(self, columns: u32) -> Self {
        let Self { claim: TensorClaim { start, end, r#type }, .. } = self;
        let claim = TensorClaim { start: start + columns, end: end + columns, r#type };
        Self { claim, start: self.start + columns, end: self.end + columns }
    }

    /// Returns whether the two ranges share a column.
    pub(crate) const fn overlaps(self, other: Self) -> bool {
        self.start < other.end && other.start < self.end
    }

    /// Returns whether both ranges have the same origin.
    pub(crate) fn is_related(self, other: Self) -> bool {
        self.claim == other.claim
    }
}

impl<'k> KernelBuilder<'k> {
    /// Describes the tensor memory of the block for products that cover `group`. A kernel calls this function once.
    ///
    /// This function only reserves a word of shared memory for the address of the allocation, which
    /// [`TensorMemory::allocate`] creates. The address is known to be zero, because all 512 columns fit only at column
    /// 0. Roles can therefore access columns without reading it.
    #[track_caller]
    pub fn tensor_memory(self, group: TensorCoreGroup) -> TensorMemory<'k> {
        if self.declare_tensor_memory() {
            self.fail("tensor_memory", "the kernel already has a handle for its tensor memory".to_string());
        }

        if group == TensorCoreGroup::BlockPair && !self.blocks_per_cluster().is_multiple_of(2) {
            let message = "a pair of blocks needs a cluster with an even number of blocks";
            self.fail("tensor_memory", message.to_string());
        }

        // Products need the address in a register. Moving it there already here keeps the move out of the branches
        // that contain them.
        let operation = ConversionOperation::Move(RegisterClass::Bits32);
        let base = self.record_value(Operation::Conversion(operation), vec![self.value(0u32).operand()]);
        TensorMemory { kernel: self, group, cell: self.shared(1, 4), base }
    }
}

#[cfg(test)]
mod tests {
    use indoc::indoc;
    use pretty_assertions::assert_eq;

    use crate::kernels::ptx::tests::{Device, error};
    use crate::kernels::ptx::{BF16, Cursor, Error, KernelSignature, Program, Target, TensorFence, WarpLayout};

    use super::*;

    /// Roles of the device tests.
    #[derive(Copy, Clone, Debug, PartialEq, Eq)]
    enum Role {
        /// Four warps that together access all rows.
        Compute,

        /// Warp that allocates.
        Memory,
    }

    /// Traces `body` for one warp and returns the PTX statements of the kernel.
    fn emit(body: impl for<'k> FnOnce(KernelBuilder<'k>)) -> String {
        let program = Program::trace(&KernelSignature::new("test"), &WarpLayout::uniform(1), |k| {
            body(k);
            Ok(())
        });
        let ptx = program.unwrap().verify(Target::Sm100a).unwrap().emit(None).unwrap();
        let (_, statements) = ptx.text().rsplit_once(">;\n\n").unwrap();
        statements.to_string()
    }

    /// Traces `body` with the tensor memory and returns the message of the first mistake.
    fn memory_error(body: impl for<'k> FnOnce(TensorMemory<'k>)) -> String {
        let program = Program::trace(&KernelSignature::new("test"), &WarpLayout::uniform(1), |k| {
            body(k.tensor_memory(TensorCoreGroup::Block));
            Ok(())
        });
        error(program).2
    }

    #[test]
    fn test_tensor_memory_allocate() {
        assert_eq!(
            emit(|k| {
                let memory = k.tensor_memory(TensorCoreGroup::Block);
                memory.allocate();
                memory.columns::<f32>(8..16).store(4, [k.value(1.0)]);
                k.wait_for_tensor_stores();
                memory.release();
            }),
            indoc! {"
                    tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [ryft_shared], 512;
                    mov.u32 %r1, %tid.x;
                    shr.u32 %r1, %r1, 5;
                    and.b32 %r2, %r1, 3;
                    shl.b32 %r3, %r2, 21;
                    mov.b32 %r4, 0f3f800000;
                    tcgen05.st.sync.aligned.32x32b.x1.b32 [%r3+12], {%r4};
                    tcgen05.wait::st.sync.aligned;
                    ld.shared.b32 %r5, [ryft_shared];
                    tcgen05.dealloc.cta_group::1.sync.aligned.b32 %r5, 512;
                    ret;
                }
                "},
        );
    }

    #[test]
    fn test_tensor_memory_relinquish_permit() {
        // Both blocks of a pair take part.
        let layout = WarpLayout::uniform(1).with_blocks_per_cluster(2);
        let program = Program::trace(&KernelSignature::new("test"), &layout, |k| {
            let memory = k.tensor_memory(TensorCoreGroup::BlockPair);
            memory.allocate();
            memory.relinquish_permit();
            memory.release();
            Ok(())
        });
        let ptx = program.unwrap().verify(Target::Sm100a).unwrap().emit(None).unwrap();
        assert_eq!(
            ptx.text().rsplit_once(">;\n\n").unwrap().1,
            indoc! {"
                tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [ryft_shared], 512;
                tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;
                ld.shared.b32 %r1, [ryft_shared];
                tcgen05.dealloc.cta_group::2.sync.aligned.b32 %r1, 512;
                ret;
            }
            "},
        );
    }

    #[test]
    fn test_tensor_memory_commit() {
        assert_eq!(
            emit(|k| {
                let memory = k.tensor_memory(TensorCoreGroup::Block);
                let barrier = k.transaction_barrier(1);
                k.initialize_transaction_barriers();
                k.when(k.elect(), || memory.commit(barrier));
                let _ = barrier.wait(Cursor::new(k));
            }),
            indoc! {"
                    mov.u32 %r1, %tid.x;
                    setp.eq.u32 %p1, %r1, 0;
                    @%p1 mbarrier.init.shared.b64 [ryft_shared+8], 1;
                    fence.mbarrier_init.release.cluster;
                    bar.sync 0, 32;
                    elect.sync _|%p2, -1;
                    @%p2 tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [ryft_shared+8];
                $L1:
                    .pragma \"nounroll\";
                    mbarrier.try_wait.parity.shared.b64 %p3, [ryft_shared+8], 0, 10000000;
                    @!%p3 bra.uni $L1;
                $L2:
                    ret;
                }
                "},
        );
    }

    #[test]
    fn test_tensor_memory_commit_to_blocks() {
        let trace = |blocks, mask: u16| {
            let layout = WarpLayout::uniform(1).with_blocks_per_cluster(blocks);
            Program::trace(&KernelSignature::new("test"), &layout, |k| {
                let memory = k.tensor_memory(TensorCoreGroup::Block);
                let barrier = k.transaction_barrier(blocks);
                k.initialize_transaction_barriers();
                k.when(k.elect(), || memory.commit_to_blocks(barrier, mask));
                let _ = barrier.wait(Cursor::new(k));
                Ok(())
            })
        };
        let ptx = trace(2, 3).unwrap().verify(Target::Sm100a).unwrap().emit(None).unwrap();
        assert_eq!(
            ptx.text().rsplit_once(">;\n\n").unwrap().1,
            indoc! {"
                mov.u32 %r1, %tid.x;
                setp.eq.u32 %p1, %r1, 0;
                @%p1 mbarrier.init.shared.b64 [ryft_shared+8], 2;
                fence.mbarrier_init.release.cluster;
                barrier.cluster.arrive.release;
                barrier.cluster.wait.acquire;
                elect.sync _|%p2, -1;
                @!%p2 bra $L2;
                mov.b16 %rs1, 3;
                tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [ryft_shared+8], %rs1;
            $L2:
            $L3:
                .pragma \"nounroll\";
                mbarrier.try_wait.parity.shared.b64 %p3, [ryft_shared+8], 0, 10000000;
                @!%p3 bra.uni $L3;
            $L4:
                ret;
            }
            "},
        );

        // The hardware faults if the mask names a block outside the cluster, or if there is no cluster.
        assert_eq!(error(trace(2, 4)).2, "the mask 0b100 does not select blocks of a cluster with 2 blocks");
        assert_eq!(error(trace(1, 1)).2, "a commit to selected blocks needs a cluster of at least two blocks");
    }

    #[test]
    fn test_tensor_memory_columns() {
        assert_eq!(
            memory_error(|memory| {
                memory.columns::<f32>(504..513);
            }),
            "columns 504..513 are not a range of the 512 columns",
        );
        assert_eq!(
            memory_error(|memory| {
                memory.columns::<f32>(8..8);
            }),
            "columns 8..8 are not a range of the 512 columns",
        );
        assert_eq!(
            memory_error(|memory| {
                memory.columns::<u64>(0..8);
            }),
            "each column holds 32 bits, but `u64` elements have another size",
        );
    }

    #[test]
    fn test_tensor_columns_select() {
        assert_eq!(
            emit(|k| {
                let memory = k.tensor_memory(TensorCoreGroup::Block);
                memory.allocate();
                let stages = [0, 128].map(|start| memory.columns::<f32>(start..start + 128));
                let columns = TensorColumns::select(stages, k.special(SpecialRegister::ClusterBlockCount));
                let values = columns.load::<2>(32);
                columns.reuse::<f32>(64..128).store(16, values);
                k.wait_for_tensor_loads();
                k.wait_for_tensor_stores();
                memory.release();
            }),
            indoc! {"
                    tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [ryft_shared], 512;
                    mov.u32 %r1, %cluster_nctarank;
                    mul.lo.u32 %r2, %r1, 128;
                    mov.u32 %r3, %tid.x;
                    shr.u32 %r3, %r3, 5;
                    and.b32 %r4, %r3, 3;
                    shl.b32 %r5, %r4, 21;
                    add.u32 %r6, %r5, %r2;
                    tcgen05.ld.sync.aligned.32x32b.x2.b32 {%r7, %r8}, [%r6+32];
                    tcgen05.st.sync.aligned.32x32b.x2.b32 [%r6+80], {%r7, %r8};
                    tcgen05.wait::ld.sync.aligned;
                    tcgen05.wait::st.sync.aligned;
                    ld.shared.b32 %r9, [ryft_shared];
                    tcgen05.dealloc.cta_group::1.sync.aligned.b32 %r9, 512;
                    ret;
                }
                "},
        );

        // A constant index returns the range itself. The error names the line of the author.
        let mut line = 0;
        let program = Program::trace(&KernelSignature::new("test"), &WarpLayout::uniform(1), |k| {
            let memory = k.tensor_memory(TensorCoreGroup::Block);
            let stages = [0, 32].map(|start| memory.columns::<f32>(start..start + 32));
            assert_eq!(TensorColumns::select(stages, 1u32).columns(), 32..64);
            line = line!() + 1;
            TensorColumns::select(stages, 2u32);
            Ok(())
        });
        assert!(matches!(
            program,
            Err(Error::InvalidInstruction { location, message, .. })
                if location.line() == line && message == "there is no range 2 among 2 ranges",
        ));
        for ranges in [[0..32, 0..32], [32..64, 0..32], [0..32, 32..48]] {
            assert_eq!(
                memory_error(|memory| {
                    let index = memory.kernel.special(SpecialRegister::ClusterBlockCount);
                    TensorColumns::select(ranges.map(|range| memory.columns::<f32>(range)), index);
                }),
                "the ranges need the same contents and length at constant increasing distances",
            );
        }
    }

    #[test]
    fn test_tensor_columns_subrange() {
        assert_eq!(
            memory_error(|memory| {
                let columns = memory.columns::<f32>(32..64).subrange(8..16);
                assert_eq!(columns.columns(), 40..48);
                columns.subrange(4..9);
            }),
            "columns 4..9 are not part of a range of 8 columns",
        );
    }

    #[test]
    fn test_tensor_columns_reuse() {
        assert_eq!(
            memory_error(|memory| {
                let columns = memory.columns::<f32>(32..64);
                let first = columns.reuse::<Pair<BF16>>(8..24);
                let second = first.reuse::<u32>(0..4);
                assert_eq!(second.columns(), 40..44);
                assert!(second.range().is_related(columns.range()));
                assert!(!memory.columns::<f32>(40..44).range().is_related(columns.range()));
                columns.reuse::<u32>(0..33);
            }),
            "columns 0..33 are not part of a range of 32 columns",
        );
    }

    #[test]
    fn test_tensor_columns_load() {
        assert_eq!(
            memory_error(|memory| {
                memory.columns::<f32>(0..16).load::<16>(1);
            }),
            "columns 1..17 are not part of a range of 16 columns",
        );
        assert_eq!(
            memory_error(|memory| {
                memory.columns::<f32>(0..16).load::<3>(0);
            }),
            "an access moves a power of two of up to 128 columns for each thread, got 3",
        );
    }

    #[test]
    fn test_tensor_columns_step() {
        assert_eq!(
            memory_error(|memory| {
                let columns = memory.columns::<Pair<BF16>>(32..64);
                assert_eq!(columns.step(3).columns(), 56..64);
                columns.step(4);
            }),
            "columns 32..40 are not part of a range of 32 columns",
        );
    }

    #[test]
    fn test_tensor_range_shifted() {
        let claim = TensorClaim { start: 0, end: 64, r#type: ElementType::F32 };
        let range = TensorRange { claim, start: 8, end: 16 };
        let shifted = range.shifted(64);
        assert_eq!(shifted.start(), 72);
        assert_eq!(shifted.columns(), 72..80);

        // The origin moves along, so shifted ranges are related only to ranges with the same shift.
        assert!(!shifted.is_related(range));
        assert!(shifted.is_related(TensorRange { claim, start: 0, end: 8 }.shifted(64)));
    }

    #[test]
    fn test_tensor_range_overlaps() {
        let claim = TensorClaim { start: 0, end: 64, r#type: ElementType::F32 };
        let range = |start, end| TensorRange { claim, start, end };
        assert!(range(0, 16).overlaps(range(15, 32)));
        assert!(range(0, 64).overlaps(range(8, 16)));
        assert!(!range(0, 16).overlaps(range(16, 32)));
        assert!(!range(16, 32).overlaps(range(0, 16)));
    }

    #[test]
    fn test_kernel_builder_tensor_memory() {
        assert_eq!(
            memory_error(|memory| {
                memory.kernel.tensor_memory(TensorCoreGroup::Block);
            }),
            "the kernel already has a handle for its tensor memory",
        );
        assert_eq!(
            memory_error(|memory| {
                memory.kernel.tensor_memory(TensorCoreGroup::BlockPair);
            }),
            "the kernel already has a handle for its tensor memory",
        );
        let program = Program::trace(&KernelSignature::new("test"), &WarpLayout::uniform(1), |k| {
            k.tensor_memory(TensorCoreGroup::BlockPair);
            Ok(())
        });
        assert_eq!(error(program).2, "a pair of blocks needs a cluster with an even number of blocks");
    }

    #[test]
    #[ignore = "requires a B200 and ptxas"]
    fn test_tensor_columns_load_gpu() {
        let device = Device::new();
        let mut signature = KernelSignature::new("round_trip");
        let index = signature.scalar::<u32>("index");
        let input = signature.pointer::<u32>("input", 16);
        let output = signature.pointer::<u32>("output", 16);
        let layout = WarpLayout::new().with_role(0..4, Role::Compute).with_role(4..5, Role::Memory);
        let program = Program::trace(&signature, &layout, |k| {
            let memory = k.tensor_memory(TensorCoreGroup::Block);
            let start = k.named_barrier([Role::Compute, Role::Memory]);
            let end = k.named_barrier([Role::Compute, Role::Memory]);
            k.on(Role::Compute, || {
                // Both stages receive the inputs of their thread, and the load reads one that the device selects.
                start.join();
                k.tensor_fence(TensorFence::AfterSynchronization);
                let stages = [40, 500].map(|first| memory.columns::<u32>(first..first + 8));
                let thread = k.special(SpecialRegister::ThreadIndex);
                for (stage, columns) in stages.into_iter().enumerate() {
                    let values = k.parameter(input).offset(thread * 8 + 4 * stage as u32);
                    columns.store(4, values.load_vector::<4>());
                }
                k.wait_for_tensor_stores();

                let values = TensorColumns::select(stages, k.parameter(index)).load::<4>(4);
                k.parameter(output).offset(thread * 4).store_vector(values);
                k.wait_for_tensor_loads();
                k.tensor_fence(TensorFence::BeforeSynchronization);
                end.join();
            });
            k.on(Role::Memory, || {
                memory.allocate();
                start.join();
                end.join();
                memory.release();
            });
            Ok(())
        });

        let program = program.unwrap();
        let words = (0..1024).collect::<Vec<u32>>();
        let input = device.upload(&words);
        for stage in 0..2u32 {
            let output = device.upload(&[0u32; 512]);
            device.launch(program.clone(), [1, 1, 1], vec![stage.into(), input.into(), output.into()]);
            let expected = words.chunks(4).skip(stage as usize).step_by(2).flatten().copied().collect::<Vec<_>>();
            assert_eq!(device.download::<u32>(output, 512), expected);
        }
    }
}
