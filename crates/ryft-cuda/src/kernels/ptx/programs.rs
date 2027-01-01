//! Traced programs and their structured control flow.

use std::collections::HashSet;
use std::fmt::Debug;
use std::panic::Location;

use crate::kernels::ptx::builder::KernelBuilder;
use crate::kernels::ptx::errors::Error;
use crate::kernels::ptx::instructions::{Instruction, Operand, Register};
use crate::kernels::ptx::roles::{Assignments, WarpLayout};
use crate::kernels::ptx::signatures::KernelSignature;
use crate::kernels::ptx::targets::Target;
use crate::kernels::ptx::transactions::SharedObjects;
use crate::kernels::ptx::verification::VerifiedProgram;

/// Sequence of statements that executes in order and the values that it produces.
#[derive(Clone, Debug, Default)]
pub(super) struct Region {
    /// Statements in execution order.
    statements: Vec<Statement>,

    /// Values that the enclosing statement assigns to its outputs or to the state of the next iteration.
    results: Vec<Operand>,
}

impl Region {
    /// Creates a region.
    pub(super) fn new(statements: Vec<Statement>, results: Vec<Operand>) -> Self {
        Self { statements, results }
    }

    /// Returns the statements in execution order.
    pub(super) fn statements(&self) -> &[Statement] {
        &self.statements
    }

    /// Returns the values that the region produces.
    pub(super) fn results(&self) -> &[Operand] {
        &self.results
    }

    /// Returns whether control never reaches the end of this region.
    pub(super) fn is_terminated(&self) -> bool {
        self.statements.last().is_some_and(|statement| statement.kind.is_terminator())
    }

    /// Removes empty branches and pure instructions whose outputs nobody reads. Returns whether anything changed.
    fn remove_unused(&mut self, used: &HashSet<Register>) -> bool {
        let count = self.statements.len();
        self.statements.retain(|statement| match &statement.kind {
            StatementKind::Instruction(instruction) => {
                !instruction.operation().family().effects().is_empty()
                    || instruction.outputs().iter().any(|register| used.contains(register))
            }

            StatementKind::When { regions, outputs, .. } => {
                // An empty branch without results decides nothing.
                !outputs.is_empty() || regions.iter().any(|region| !region.statements.is_empty())
            }
            _ => true,
        });

        let mut changed = self.statements.len() != count;
        for statement in &mut self.statements {
            for region in statement.kind.regions_mut() {
                changed |= region.remove_unused(used);
            }
        }

        changed
    }

    /// Adds every register that a result of this region or a statement from position `first` on reads.
    pub(super) fn collect_used(&self, first: usize, used: &mut HashSet<Register>) {
        used.extend(self.results.iter().filter_map(|operand| operand.register()));
        for statement in &self.statements[first..] {
            used.extend(statement.kind.inputs().iter().filter_map(|operand| operand.register()));
            for region in statement.kind.regions() {
                region.collect_used(0, used);
            }
        }
    }
}

/// Instruction or control flow construct with its origin.
#[derive(Clone, Debug)]
pub(super) struct Statement {
    /// Position in the order of recording, which identifies the statement in the source map.
    identifier: u32,

    /// Rust call that recorded the statement.
    location: &'static Location<'static>,

    /// Work that the statement performs.
    kind: StatementKind,
}

impl Statement {
    /// Creates a statement.
    pub(super) fn new(identifier: u32, location: &'static Location<'static>, kind: StatementKind) -> Self {
        Self { identifier, location, kind }
    }

    /// Returns the position in the order of recording.
    pub(super) fn identifier(&self) -> u32 {
        self.identifier
    }

    /// Returns the Rust call that recorded the statement.
    pub(super) fn location(&self) -> &'static Location<'static> {
        self.location
    }

    /// Returns the work that the statement performs.
    pub(super) fn kind(&self) -> &StatementKind {
        &self.kind
    }

    /// Returns the work that the statement performs for modification while recording.
    pub(super) fn kind_mut(&mut self) -> &mut StatementKind {
        &mut self.kind
    }
}

/// Work of a statement.
#[derive(Clone, Debug)]
pub(super) enum StatementKind {
    /// Single instruction.
    Instruction(Instruction),

    /// Device branch.
    When {
        /// Predicate that selects the region.
        predicate: Operand,

        /// Regions for a predicate that holds and for one that does not.
        regions: [Region; 2],

        /// Registers that receive the results of the executed region.
        outputs: Vec<Register>,
    },

    /// Device loop, which continues behind the loop only through [`Self::Exit`].
    Repeat {
        /// Number that the exits of this loop name.
        index: u32,

        /// State of the first iteration.
        initial: Vec<Operand>,

        /// Registers that hold the state during an iteration.
        state: Vec<Register>,

        /// Body, whose results are the state of the next iteration.
        body: Region,

        /// Registers that receive the values of the exit that ended the loop.
        outputs: Vec<Register>,
    },

    /// Departure from an enclosing loop.
    Exit {
        /// Number of the loop to leave.
        repeat: u32,

        /// Condition of the departure, or [`None`] to leave always.
        predicate: Option<Operand>,

        /// Values for the outputs of the loop.
        values: Vec<Operand>,
    },

    /// Division of the block into roles.
    Dispatch {
        /// Index of the executing warp.
        warp: Operand,

        /// Program of each role in the order of the layout, or [`None`] while a role has no program.
        roles: Vec<Option<Region>>,
    },

    /// End of the kernel for the executing threads.
    Retire,
}

impl StatementKind {
    /// Returns the operands that this statement reads outside its regions.
    pub(super) fn inputs(&self) -> Vec<Operand> {
        match self {
            Self::Instruction(instruction) => instruction.inputs().to_vec(),
            Self::When { predicate, .. } => vec![*predicate],
            Self::Repeat { initial, .. } => initial.clone(),
            Self::Exit { predicate, values, .. } => predicate.iter().chain(values).copied().collect(),
            Self::Dispatch { warp, .. } => vec![*warp],
            Self::Retire => vec![],
        }
    }

    /// Returns the registers that this statement defines for the statements behind it.
    pub(super) fn outputs(&self) -> &[Register] {
        match self {
            Self::Instruction(instruction) => instruction.outputs(),
            Self::When { outputs, .. } | Self::Repeat { outputs, .. } => outputs,
            Self::Exit { .. } | Self::Dispatch { .. } | Self::Retire => &[],
        }
    }

    /// Returns the regions of this statement in the order of emission.
    pub(super) fn regions(&self) -> Vec<&Region> {
        match self {
            Self::When { regions, .. } => regions.iter().collect(),
            Self::Repeat { body, .. } => vec![body],
            Self::Dispatch { roles, .. } => roles.iter().flatten().collect(),
            Self::Instruction(_) | Self::Exit { .. } | Self::Retire => vec![],
        }
    }

    /// Returns the name of this statement in diagnostics.
    pub(super) fn name(&self) -> String {
        match self {
            Self::Instruction(instruction) => instruction.operation().family().mnemonic(),
            Self::When { .. } => "when".to_string(),
            Self::Repeat { .. } => "repeat".to_string(),
            Self::Exit { .. } => "exit".to_string(),
            Self::Dispatch { .. } => "on".to_string(),
            Self::Retire => "retire".to_string(),
        }
    }

    /// Returns whether control never continues after this statement.
    pub(super) fn is_terminator(&self) -> bool {
        match self {
            Self::Exit { predicate: None, .. } | Self::Retire => true,
            Self::When { regions, .. } => regions.iter().all(Region::is_terminated),
            Self::Dispatch { roles, .. } => {
                !roles.is_empty() && roles.iter().all(|role| role.as_ref().is_none_or(Region::is_terminated))
            }
            Self::Instruction(_) | Self::Repeat { .. } | Self::Exit { .. } => false,
        }
    }

    /// Returns the regions of this statement for modification.
    fn regions_mut(&mut self) -> Vec<&mut Region> {
        match self {
            Self::When { regions, .. } => regions.iter_mut().collect(),
            Self::Repeat { body, .. } => vec![body],
            Self::Dispatch { roles, .. } => roles.iter_mut().flatten().collect(),
            Self::Instruction(_) | Self::Exit { .. } | Self::Retire => vec![],
        }
    }
}

/// Size and alignment of a memory segment that holds consecutive allocations.
#[derive(Copy, Clone, Debug)]
pub(super) struct Segment {
    /// End of the last allocation.
    bytes: u32,

    /// Largest alignment of any allocation.
    alignment: u32,
}

impl Segment {
    /// Creates an empty segment.
    pub(super) const fn new() -> Self {
        Self { bytes: 0, alignment: 1 }
    }

    /// Reserves `bytes` bytes at the next multiple of `alignment` and returns their offset, or [`None`] if the segment
    /// would exceed `limit`.
    pub(super) fn allocate(&mut self, bytes: u32, alignment: u32, limit: u32) -> Option<u32> {
        let offset = self.bytes.checked_next_multiple_of(alignment)?;
        let end = offset.checked_add(bytes).filter(|end| *end <= limit)?;
        *self = Self { bytes: end, alignment: self.alignment.max(alignment) };
        Some(offset)
    }

    /// Returns the size of the segment in bytes.
    pub(super) fn bytes(self) -> u32 {
        self.bytes
    }

    /// Returns the largest alignment of any allocation.
    pub(super) fn alignment(self) -> u32 {
        self.alignment
    }
}

/// Function that created a named barrier, which determines who arrives at it.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum BarrierKind {
    /// [`KernelBuilder::named_barrier`]. All warps of each role arrive.
    Named,

    /// [`KernelBuilder::paired_barriers`]. One warp of each role arrives.
    Paired,

    /// [`KernelBuilder::block_barrier`]. All warps of the block that have not retired arrive.
    Block,
}

impl BarrierKind {
    /// Returns the name of the function in diagnostics.
    pub(super) const fn name(self) -> &'static str {
        match self {
            Self::Named => "named_barrier",
            Self::Paired => "paired_barriers",
            Self::Block => "block_barrier",
        }
    }
}

/// Roles that share a named barrier.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct BarrierDeclaration {
    /// Positions of the participating roles in the layout, in increasing order.
    roles: Vec<usize>,

    /// Function that created the barrier.
    kind: BarrierKind,

    /// Rust call that created the barrier.
    location: &'static Location<'static>,
}

impl BarrierDeclaration {
    /// Creates a declaration.
    pub(super) fn new(roles: Vec<usize>, kind: BarrierKind, location: &'static Location<'static>) -> Self {
        Self { roles, kind, location }
    }

    /// Returns the positions of the participating roles in the layout.
    pub(super) fn roles(&self) -> &[usize] {
        &self.roles
    }

    /// Returns the function that created the barrier.
    pub(super) fn kind(&self) -> BarrierKind {
        self.kind
    }

    /// Returns whether one warp of each role arrives instead of all its warps.
    pub(super) fn is_paired(&self) -> bool {
        self.kind == BarrierKind::Paired
    }

    /// Returns the Rust call that created the barrier.
    pub(super) fn location(&self) -> &'static Location<'static> {
        self.location
    }
}

/// Traced kernel. The program contains the instructions of every role, the memory that they share and the layout of
/// the block. It has no tie to a trace or a device, so it can be kept, verified and emitted repeatedly.
#[derive(Clone, Debug)]
pub struct Program {
    /// Exported name and parameters.
    signature: KernelSignature,

    /// Roles and launch resources.
    assignments: Assignments,

    /// Dynamic shared memory of each block.
    shared: Segment,

    /// Private memory of each thread.
    local: Segment,

    /// Named barriers in the order of their hardware indices.
    barriers: Vec<BarrierDeclaration>,

    /// Transaction barriers and allocations in shared memory.
    shared_objects: SharedObjects,

    /// Statements that all warps execute, including the divisions into roles.
    body: Region,
}

impl Program {
    /// Records the program that `body` describes.
    ///
    /// The closure runs once on the host. Host control flow therefore specializes the program (e.g., a `for` loop
    /// unrolls), while [`KernelBuilder::when`], [`KernelBuilder::repeat`] and [`KernelBuilder::on`] record device
    /// control flow. The builder merges equal pure instructions, and this function drops pure instructions without
    /// readers. Everything else keeps the order in which `body` recorded it.
    ///
    /// # Errors
    ///
    /// Returns the first error from the signature, the layout, `body` itself or a call that recorded an invalid
    /// instruction. The latter names the Rust source line of the call.
    pub fn trace<R: Copy + Debug + PartialEq>(
        signature: &KernelSignature,
        layout: &WarpLayout<R>,
        body: impl for<'k> FnOnce(KernelBuilder<'k>) -> Result<(), Error>,
    ) -> Result<Self, Error> {
        signature.validate()?;
        let assignments = layout.validate()?;
        KernelBuilder::trace(signature.clone(), assignments, body)
    }

    /// Creates a program from the parts that a builder recorded and removes unused pure instructions.
    pub(super) fn new(
        signature: KernelSignature,
        assignments: Assignments,
        [shared, local]: [Segment; 2],
        barriers: Vec<BarrierDeclaration>,
        shared_objects: SharedObjects,
        mut body: Region,
    ) -> Self {
        loop {
            let mut used = HashSet::new();
            body.collect_used(0, &mut used);
            if !body.remove_unused(&used) {
                break;
            }
        }

        Self { signature, assignments, shared, local, barriers, shared_objects, body }
    }

    /// Returns the exported name and parameters.
    pub fn signature(&self) -> &KernelSignature {
        &self.signature
    }

    /// Checks the complete program for a target. Only the result can be emitted.
    ///
    /// The checks cover definitions that reach every use, the presence of a program for each role, loops without an
    /// exit and joins. All warps of a role must agree on whether they reach a join, and every participant of a barrier
    /// must have one. [`TransactionBarrier`](super::TransactionBarrier), [`TensorTiles`](super::TensorTiles) and
    /// [`TensorMemory`](super::TensorMemory) list the checks of transaction barriers, bulk copies and tensor memory.
    /// The [limits](super#limits) of the language name what no check covers.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInstruction`] with the role, instruction and source line of the first violation. Returns
    /// [`Error::InvalidLayout`] if the program needs more shared memory than `target` has, or register requests that it
    /// does not support.
    pub fn verify(self, target: Target) -> Result<VerifiedProgram, Error> {
        VerifiedProgram::new(self, target)
    }

    /// Returns the roles and launch resources.
    pub(super) fn assignments(&self) -> &Assignments {
        &self.assignments
    }

    /// Returns the dynamic shared memory of each block.
    pub(super) fn shared(&self) -> Segment {
        self.shared
    }

    /// Returns the private memory of each thread.
    pub(super) fn local(&self) -> Segment {
        self.local
    }

    /// Returns the named barriers in the order of their hardware indices.
    pub(super) fn barriers(&self) -> &[BarrierDeclaration] {
        &self.barriers
    }

    /// Returns the transaction barriers and allocations in shared memory.
    pub(super) fn shared_objects(&self) -> &SharedObjects {
        &self.shared_objects
    }

    /// Returns the statements that all warps execute.
    pub(super) fn body(&self) -> &Region {
        &self.body
    }
}

#[cfg(test)]
mod tests {
    use indoc::indoc;
    use pretty_assertions::assert_eq;

    use crate::kernels::ptx::tests::{Device, instructions};
    use crate::kernels::ptx::types::RegisterClass;
    use crate::kernels::ptx::{
        BF16, Cursor, MatrixOrder, MatrixProduct, SharedMatrix, SharedMatrixLayout, SpecialRegister, TensorCoreGroup,
        TensorFence,
    };
    use crate::{CudaKernelArgument, CudaTensorMapSwizzle};

    use super::*;

    /// Rows and columns of the results of [`product_program`].
    const EXTENT: u32 = 128;

    /// Number of `BF16` elements in both operands of a product of [`product_program`].
    const OPERAND_ELEMENTS: u32 = 2 * EXTENT * 16;

    /// Roles of [`product_program`].
    #[derive(Copy, Clone, Debug, PartialEq, Eq)]
    enum Role {
        /// Warps that move results from tensor memory to global memory.
        Store,

        /// Warp that owns the tensor memory and issues the products.
        Matrix,

        /// Warp that copies operands into shared memory.
        Load,
    }

    /// Step that is missing from [`product_program`] or wrong, in the order of the program.
    #[derive(Copy, Clone, Debug, PartialEq, Eq)]
    enum Mistake {
        /// The first wait of the load role expects a release that never comes.
        RefillInWrongPhase,

        /// The load role overwrites operands without a wait for their release.
        RefillWithoutWait,

        /// The load role copies operands without an arrival at their barrier.
        RefillWithoutArrival,

        /// The arrival expects half of the bytes that the copy transfers.
        RefillWithWrongBytes,

        /// The matrix role announces the tensor memory before it allocates it.
        AllocationAfterJoin,

        /// The matrix role overwrites a result without a wait for its release.
        ProductWithoutReleasedResult,

        /// The matrix role reads operands without a wait for their copy.
        ProductWithoutOperands,

        /// The waits are not ordered with the product.
        ProductWithoutFence,

        /// The matrix role releases the operands before it issues the product that reads them.
        ProductAfterRelease,

        /// The matrix role does not release the operands.
        ProductWithoutRelease,

        /// The matrix role does not report the end of the product.
        ProductWithoutCommit,

        /// The matrix role returns the tensor memory before the store role has finished.
        DeallocationBeforeJoin,

        /// The matrix role returns the tensor memory without joining the store role.
        DeallocationWithoutJoin,

        /// The store role returns the tensor memory in place of the matrix role.
        DeallocationInWrongRole,

        /// The store role uses tensor memory without joining the matrix role behind the allocation.
        ResultWithoutAllocation,

        /// The store role loads a result without a wait for the product.
        ResultWithoutWait,

        /// The wait is not ordered with the load of the result.
        ResultWithoutFence,

        /// The store role releases a result before it loads it.
        ResultAfterRelease,

        /// The store role releases a result while its loads can still run.
        ResultWithoutCompletion,

        /// The loads of the result are not ordered with its release.
        ReleaseWithoutFence,

        /// The store role does not release results.
        ResultWithoutRelease,

        /// The store role overwrites its buffer while the previous copy can still read it.
        BufferWithoutWait,

        /// Only the thread that waits for the previous copy knows that it has finished.
        BufferWithoutJoin,

        /// The stores to the buffer are not ordered with the copy hardware.
        OutputWithoutFence,

        /// The copy starts while other threads can still store to the buffer.
        OutputWithoutJoin,

        /// The store role can end while the last copy still reads the buffer.
        OutputWithWrongWindow,

        /// The store role does not tell the matrix role that it has finished.
        EndWithoutArrival,

        /// The store role executes one more round than the others.
        EndInWrongRound,
    }

    /// Returns a program in which three roles compute one product in each round and write the first column of its
    /// result to global memory. `mistake` changes one of its steps.
    fn product_program(mistake: Option<Mistake>) -> Result<Program, Error> {
        let mut signature = KernelSignature::new("products");
        let operands = signature.pointer::<BF16>("operands", 16);
        let results = signature.pointer::<f32>("results", 16);
        let rounds = signature.scalar::<u32>("rounds");

        // `on` executes a step only for one mistake, and `unless` omits it for one mistake.
        let is = |other| mistake == Some(other);
        let on = |other, step: &dyn Fn()| is(other).then(step).unwrap_or_default();
        let unless = |other, step: &dyn Fn()| (!is(other)).then(step).unwrap_or_default();

        let layout = WarpLayout::new()
            .with_role(0..4, Role::Store)
            .with_role(4..5, Role::Matrix)
            .with_role(5..6, Role::Load);
        Program::trace(&signature, &layout, |k| {
            let rounds = k.parameter(rounds);
            let operand_layout =
                SharedMatrixLayout::new(MatrixOrder::Contracted, CudaTensorMapSwizzle::None, EXTENT, 16);
            let slot = k.shared::<BF16>(OPERAND_ELEMENTS, 16);
            let buffer = k.shared::<f32>(EXTENT, 16);
            let memory = k.tensor_memory(TensorCoreGroup::Block);
            let result = memory.columns::<f32>(0..EXTENT);

            let allocated = k.named_barrier([Role::Matrix, Role::Store]);
            let finished = k.named_barrier([Role::Matrix, Role::Store]);
            let stored = k.named_barrier([Role::Store]);

            let slot_empty = k.transaction_barrier(1);
            let slot_full = k.transaction_barrier(1).with_release(slot_empty);
            let result_empty = k.transaction_barrier(EXTENT);
            let result_full = k.transaction_barrier(1).with_release(result_empty);
            k.initialize_transaction_barriers();

            k.on(Role::Load, || {
                let leader = k.elect();
                let source = k.parameter(operands);
                let bytes = if is(Mistake::RefillWithWrongBytes) { OPERAND_ELEMENTS } else { 2 * OPERAND_ELEMENTS };
                let empty = if is(Mistake::RefillInWrongPhase) { Cursor::new(k) } else { Cursor::released(k) };
                k.repeat((k.value(0u32), empty), |iteration, (round, empty)| {
                    iteration.exit_when(round.equal(rounds), (round, empty));
                    unless(Mistake::RefillWithoutWait, &|| _ = slot_empty.wait(empty));
                    k.when(leader, || {
                        unless(Mistake::RefillWithoutArrival, &|| slot_full.arrive_expecting(bytes));
                        slot.load_bulk(source.offset(round * OPERAND_ELEMENTS), OPERAND_ELEMENTS, slot_full);
                    });
                    (round + 1, empty.next())
                });
            });

            k.on(Role::Matrix, || {
                unless(Mistake::AllocationAfterJoin, &|| memory.allocate());
                allocated.join();
                on(Mistake::AllocationAfterJoin, &|| memory.allocate());

                let leader = k.elect();
                let left = SharedMatrix::new(slot, operand_layout);
                let right = SharedMatrix::new(slot.offset(OPERAND_ELEMENTS / 2), operand_layout);
                let cursors = (Cursor::new(k), Cursor::released(k));
                k.repeat((k.value(0u32), cursors), |iteration, (round, (full, empty))| {
                    iteration.exit_when(round.equal(rounds), (round, (full, empty)));
                    unless(Mistake::ProductWithoutReleasedResult, &|| _ = result_empty.wait(empty));
                    unless(Mistake::ProductWithoutOperands, &|| _ = slot_full.wait(full));
                    unless(Mistake::ProductWithoutFence, &|| k.tensor_fence(TensorFence::AfterSynchronization));
                    k.when(leader, || {
                        on(Mistake::ProductAfterRelease, &|| memory.commit(slot_empty));
                        let product = MatrixProduct::new(TensorCoreGroup::Block, EXTENT, EXTENT);
                        product.issue(result, left, right, k.predicate(false));
                        if !is(Mistake::ProductAfterRelease) {
                            unless(Mistake::ProductWithoutRelease, &|| memory.commit(slot_empty));
                        }
                        unless(Mistake::ProductWithoutCommit, &|| memory.commit(result_full));
                    });
                    (round + 1, (full.next(), empty.next()))
                });

                on(Mistake::DeallocationBeforeJoin, &|| memory.release());
                unless(Mistake::DeallocationWithoutJoin, &|| finished.join());
                if !is(Mistake::DeallocationBeforeJoin) {
                    unless(Mistake::DeallocationInWrongRole, &|| memory.release());
                }
            });

            k.on(Role::Store, || {
                unless(Mistake::ResultWithoutAllocation, &|| allocated.join());

                let leader = k.special(SpecialRegister::WarpIndex).equal(0) & k.elect();
                let element = buffer.offset(k.special(SpecialRegister::ThreadIndex));
                let target = k.parameter(results);
                let rounds = if is(Mistake::EndInWrongRound) { rounds + 1 } else { rounds };
                k.repeat((k.value(0u32), Cursor::new(k)), |iteration, (round, full)| {
                    iteration.exit_when(round.equal(rounds), (round, full));
                    unless(Mistake::ResultWithoutWait, &|| _ = result_full.wait(full));
                    unless(Mistake::ResultWithoutFence, &|| k.tensor_fence(TensorFence::AfterSynchronization));
                    on(Mistake::ResultAfterRelease, &|| result_empty.arrive());
                    let [value] = result.load(0);
                    unless(Mistake::ResultWithoutCompletion, &|| k.wait_for_tensor_loads());
                    unless(Mistake::ReleaseWithoutFence, &|| k.tensor_fence(TensorFence::BeforeSynchronization));
                    if !is(Mistake::ResultAfterRelease) {
                        unless(Mistake::ResultWithoutRelease, &|| result_empty.arrive());
                    }

                    unless(Mistake::BufferWithoutWait, &|| k.when(leader, || k.wait_for_bulk_reads(0)));
                    unless(Mistake::BufferWithoutJoin, &|| stored.join());
                    element.store(value);
                    unless(Mistake::OutputWithoutFence, &|| k.proxy_fence());
                    unless(Mistake::OutputWithoutJoin, &|| stored.join());
                    k.when(leader, || {
                        buffer.store_bulk(target.offset(round * EXTENT), EXTENT);
                        k.commit_bulk_group();
                    });
                    (round + 1, full.next())
                });

                let remaining = if is(Mistake::OutputWithWrongWindow) { 1 } else { 0 };
                k.when(leader, || k.wait_for_bulk_writes(remaining));
                unless(Mistake::EndWithoutArrival, &|| finished.arrive());
                on(Mistake::DeallocationInWrongRole, &|| memory.release());
            });
            Ok(())
        })
    }

    /// Returns a region that only leaves the innermost loop, on all paths if `predicate` is [`None`].
    fn exit_region(predicate: Option<Operand>) -> Region {
        let kind = StatementKind::Exit { repeat: 0, predicate, values: vec![] };
        Region::new(vec![Statement::new(0, Location::caller(), kind)], vec![])
    }

    #[test]
    fn test_region_is_terminated() {
        assert!(!Region::default().is_terminated());
        assert!(!exit_region(Some(Operand::Boolean(true))).is_terminated());
        assert!(exit_region(None).is_terminated());
    }

    #[test]
    fn test_region_collect_used() {
        let [first, second, third] = [1, 2, 3].map(|index| Register::new(index, RegisterClass::Bits32));
        let predicate = Register::new(4, RegisterClass::Predicate);
        let branch = StatementKind::When {
            predicate: Operand::Predicate { register: predicate, negated: true },
            regions: [Region::new(vec![], vec![Operand::Register(second)]), Region::default()],
            outputs: vec![third],
        };
        let statements = vec![Statement::new(0, Location::caller(), branch)];
        let region = Region::new(statements, vec![Operand::Register(first), Operand::Boolean(true)]);

        // Definitions are no uses, and statements before `first` do not count.
        let mut used = HashSet::new();
        region.collect_used(0, &mut used);
        assert_eq!(used, HashSet::from([first, second, predicate]));

        let mut used = HashSet::new();
        region.collect_used(1, &mut used);
        assert_eq!(used, HashSet::from([first]));
    }

    #[test]
    fn test_statement_kind_is_terminator() {
        let (open, terminated) = (Region::default(), exit_region(None));
        let when = |regions| StatementKind::When { predicate: Operand::Boolean(true), regions, outputs: vec![] };
        let dispatch = |roles| StatementKind::Dispatch { warp: Operand::Boolean(true), roles };
        assert!(StatementKind::Retire.is_terminator());
        assert!(when([terminated.clone(), terminated.clone()]).is_terminator());
        assert!(!when([terminated.clone(), open.clone()]).is_terminator());

        // Roles without a program do not continue behind the statement.
        assert!(dispatch(vec![Some(terminated.clone()), None]).is_terminator());
        assert!(!dispatch(vec![Some(terminated), Some(open)]).is_terminator());
        assert!(!dispatch(vec![]).is_terminator());
    }

    #[test]
    fn test_segment_allocate() {
        let mut segment = Segment::new();
        assert_eq!(segment.allocate(6, 2, 64), Some(0));
        assert_eq!(segment.allocate(4, 16, 64), Some(16));
        assert_eq!(segment.allocate(48, 4, 64), None);
        assert_eq!((segment.bytes(), segment.alignment()), (20, 16));
    }

    #[test]
    fn test_program_trace() {
        let (signature, layout) = (KernelSignature::new("test"), WarpLayout::uniform(1));
        let program = Program::trace(&signature, &layout, |_| Ok(())).unwrap();
        assert_eq!(program.signature().name(), "test");

        // Invalid signatures and layouts fail before the closure runs.
        let trace = |name: &str, warps| {
            let program = Program::trace(&KernelSignature::new(name), &WarpLayout::uniform(warps), |_| unreachable!());
            program.unwrap_err().to_string()
        };
        assert_eq!(trace("ryft", 1), "kernel `ryft` has a name that is reserved for generated symbols");
        assert_eq!(trace("test", 33), "a block needs between 1 and 32 warps, got 33");
    }

    #[test]
    fn test_program_new() {
        // Unused pure instructions disappear with everything that only they read. Loads and joins stay.
        let ptx = instructions(|k, data, _| {
            let value = data.load();
            let unused = (value + 1) * 2;
            let _ = k.when_else(unused.equal(0), || unused + 1, || unused + 2);
            k.warp_barrier();
        });
        assert_eq!(
            ptx,
            indoc! {"
                ld.param.b64 %rd1, [test_data];
                ld.global.b32 %r1, [%rd1];
                add.u32 %r2, %r1, 1;
                mul.lo.u32 %r3, %r2, 2;
                setp.eq.u32 %p1, %r3, 0;
                @!%p1 bra.uni $L1;
                add.u32 %r4, %r3, 1;
                mov.b32 %r5, %r4;
                bra.uni $L2;
                $L1:
                add.u32 %r6, %r3, 2;
                mov.b32 %r5, %r6;
                $L2:
                bar.warp.sync -1;
            "},
        );
    }

    #[test]
    fn test_program_verify() {
        let verify = |mistake| match product_program(mistake).and_then(|program| program.verify(Target::Sm100a)) {
            Ok(_) => None,
            Err(Error::InvalidInstruction { instruction, role, message, .. }) => {
                // Lines of this file change, so the messages must not depend on them.
                let parts = message.split('`').map(|part| if part.starts_with(file!()) { "<line>" } else { part });
                Some((instruction, role.unwrap_or_default(), parts.collect::<Vec<_>>().join("`")))
            }
            Err(error) => panic!("{error}"),
        };
        assert_eq!(verify(None), None);

        let refilled = "a role can fill a slot again before its release, so consumers can be overtaken. Wait for each \
                        release in the loop that fills the slots, or promise the order with `assume_ordered`";
        let endless = "the wait never ends because no thread arrives at the transaction barrier";
        let unread = "no role waits for this transaction barrier, so nothing can rely on the arrival at `<line>`. \
                      Call `wait` before using what the arrival announces";
        let unordered = |access: &str| {
            format!(
                "no fence orders this {access} behind the wait at `<line>`. Call \
                 `tensor_fence(TensorFence::AfterSynchronization)` with all threads of the warp directly behind the \
                 wait",
            )
        };
        for (mistake, instruction, role, message) in [
            (
                Mistake::RefillInWrongPhase,
                "mbarrier.try_wait",
                "Load",
                "the wait never ends because the arrivals for it follow waits that depend on it. The first wait for a \
                 free slot starts with `Cursor::released`",
            ),
            (Mistake::RefillWithoutWait, "transaction_barrier", "", refilled),
            (Mistake::RefillWithoutArrival, "mbarrier.try_wait", "Matrix", endless),
            (
                Mistake::RefillWithWrongBytes,
                "transaction_barrier",
                "",
                "arrivals expect 4096 bytes, but copies transfer 8192 bytes",
            ),
            (
                Mistake::AllocationAfterJoin,
                "tcgen05.ld.sync.aligned.32x32b.x1.b32",
                "Store",
                "the columns can be accessed before role `Matrix` has allocated them, so join a named barrier at which \
                 `Matrix` arrives outside loops after the allocation",
            ),
            (Mistake::ProductWithoutReleasedResult, "transaction_barrier", "", refilled),
            (Mistake::ProductWithoutOperands, "transaction_barrier", "", unread),
            (Mistake::ProductWithoutFence, "tcgen05.mma.cta_group::1.kind::f16", "Matrix", &unordered("product")),
            (Mistake::ProductWithoutRelease, "mbarrier.try_wait", "Load", endless),
            (Mistake::ProductWithoutCommit, "mbarrier.try_wait", "Store", endless),
            (
                Mistake::DeallocationBeforeJoin,
                "tcgen05.mma.cta_group::1.kind::f16",
                "Matrix",
                "nothing waits for the commit of this product before the columns are used again or released, so wait \
                 for its transaction barrier",
            ),
            (
                Mistake::DeallocationWithoutJoin,
                "named_barrier",
                "Matrix",
                "role `Matrix` participates in barrier 1 but never arrives in its program",
            ),
            (
                Mistake::DeallocationInWrongRole,
                "tcgen05.dealloc.cta_group::1.sync.aligned.b32",
                "Store",
                "the executing warp has not allocated the tensor memory that it releases",
            ),
            (
                Mistake::ResultWithoutAllocation,
                "named_barrier",
                "Store",
                "role `Store` participates in barrier 0 but never arrives in its program",
            ),
            (Mistake::ResultWithoutWait, "transaction_barrier", "", unread),
            (Mistake::ResultWithoutFence, "tcgen05.ld.sync.aligned.32x32b.x1.b32", "Store", &unordered("load")),
            (
                Mistake::ResultWithoutCompletion,
                "tcgen05.ld.sync.aligned.32x32b.x1.b32",
                "Store",
                "nothing waits for this load before the columns are used again or released, so call \
                 `wait_for_tensor_loads`",
            ),
            (
                Mistake::ReleaseWithoutFence,
                "mbarrier.arrive.shared.b64",
                "Store",
                "role `Matrix` relies on this arrival and uses tensor memory, but no fence orders it behind the load \
                 at `<line>`. Call `tensor_fence(TensorFence::BeforeSynchronization)` with all threads of the warp \
                 first",
            ),
            (Mistake::ResultWithoutRelease, "mbarrier.try_wait", "Matrix", endless),
            (
                Mistake::BufferWithoutWait,
                "st.shared.b32",
                "Store",
                "the bulk copy at `<line>` may still read this shared memory in the next iteration, so commit it and \
                 call `wait_for_bulk_reads` in the loop",
            ),
            (
                Mistake::OutputWithoutFence,
                "cp.async.bulk.global.shared::cta.bulk_group",
                "Store",
                "asynchronous hardware does not see ordinary stores to this shared memory before the storing threads \
                 call `proxy_fence`",
            ),
            (
                Mistake::OutputWithoutJoin,
                "cp.async.bulk.global.shared::cta.bulk_group",
                "Store",
                "other threads may not have finished their stores to this shared memory, so join all warps of the role \
                 after the `proxy_fence`",
            ),
            (
                Mistake::OutputWithWrongWindow,
                "cp.async.bulk",
                "Store",
                "the thread can end before this copy has finished, so call `wait_for_bulk_writes(0)`",
            ),
            (
                Mistake::EndWithoutArrival,
                "named_barrier",
                "Store",
                "role `Store` participates in barrier 1 but never arrives in its program",
            ),
        ] {
            let expected = (instruction.to_string(), role.to_string(), message.to_string());
            assert_eq!(verify(Some(mistake)), Some(expected), "{mistake:?}");
        }

        // The module documentation lists these mistakes among the duties of the author. A new check moves them into
        // the table above.
        for mistake in [
            Mistake::ProductAfterRelease,
            Mistake::ResultAfterRelease,
            Mistake::BufferWithoutJoin,
            Mistake::EndInWrongRound,
        ] {
            assert_eq!(verify(Some(mistake)), None, "{mistake:?}");
        }
    }

    #[test]
    #[ignore = "requires a B200 and ptxas"]
    fn test_program_verify_gpu() {
        // The complete program is correct. Element `i` of round `r` is the sum of 16 products of `r + 1` and `1`.
        let device = Device::new();
        let rounds = 3;
        let operands = (0..rounds * OPERAND_ELEMENTS).map(|index| {
            let is_left = index % OPERAND_ELEMENTS < OPERAND_ELEMENTS / 2;
            let value = if is_left { (index / OPERAND_ELEMENTS + 1) as f32 } else { 1.0 };
            (value.to_bits() >> 16) as u16
        });
        let operands = device.upload(&operands.collect::<Vec<_>>());
        let results = device.upload(&vec![0f32; (rounds * EXTENT) as usize]);
        let arguments = vec![operands.into(), results.into(), CudaKernelArgument::from(rounds)];
        device.launch(product_program(None).unwrap(), [1, 1, 1], arguments);

        let expected = (0..rounds * EXTENT).map(|index| 16.0 * (index / EXTENT + 1) as f32).collect::<Vec<_>>();
        assert_eq!(device.download::<f32>(results, expected.len()), expected);
    }
}
