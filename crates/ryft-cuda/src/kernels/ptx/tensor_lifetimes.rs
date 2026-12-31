//! Checks of how a program uses tensor memory.
//!
//! The walk follows each role through the common code and its own programs and keeps facts that hold on every path.
//!
//!   - Whether the role holds the tensor memory.
//!   - Which loads, stores and products can still access columns. Issuing an instruction does not finish it. Loads and
//!     stores finish behind a wait of their warp, and products behind a wait for the barrier of their commit.
//!   - How often the role has arrived at each named barrier and waited for it. These numbers order accesses of one
//!     role with the allocation and the release in another one.
//!
//! Loads, stores and products carry the predicates of the branches around them. Several instructions under the same
//! predicate therefore follow each other as if one branch contained all of them.
//!
//! The named barriers in this comparison need a known number of arrivals, so a barrier inside a loop cannot publish
//! the allocation. A wait for a transaction barrier counts only in the role that commits, because it does not name the
//! arrivals that it observes. Whether another role waits before it reads a result is therefore outside these checks.
//! So are the threads and blocks that execute each instruction, which the
//! [checks of transactions](super::transactions) follow.

use std::collections::BTreeMap;
use std::collections::btree_map::Entry;
use std::mem::take;

use crate::kernels::ptx::errors::Error;
use crate::kernels::ptx::instructions::synchronization::SynchronizationOperation;
use crate::kernels::ptx::instructions::tensor_cores::TensorCoreOperation;
use crate::kernels::ptx::instructions::{Effect, Instruction, Operand, Operation, Register};
use crate::kernels::ptx::programs::{Program, Region, Statement, StatementKind};
use crate::kernels::ptx::tensor_memory::TensorRange;
use crate::kernels::ptx::transactions::TransactionEffect;

/// Checks the use of tensor memory in all roles of `program`, whose control flow the caller has verified.
pub(super) fn verify_tensor_memory(program: &Program) -> Result<(), Error> {
    let mut facts = Facts { program, allocation: None, roles: vec![] };
    for role in 0..program.assignments().roles().len() {
        let mut walk = Walk { facts: &mut facts, role, loops: vec![], history: RoleHistory::default() };
        let arrivals = vec![Arrivals::default(); program.barriers().len()];
        let state = State { arrivals, ..State::default() };
        if let Some(state) = walk.verify_region(program.body(), &[], state)? {
            walk.verify_end(&state)?;
        }

        let history = walk.history;
        facts.roles.push(history);
    }

    facts.verify_roles()
}

/// Way in which an instruction accesses columns.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum AccessKind {
    /// Load into registers.
    Load,

    /// Store from registers.
    Store,

    /// Input of a product.
    ProductInput,

    /// Result of a product.
    ProductResult {
        /// Part of the descriptor that holds the number of rows and columns.
        shape: u32,
    },
}

/// Access of an instruction to a range of columns.
#[derive(Copy, Clone)]
struct Access<'o> {
    /// Instruction.
    statement: &'o Statement,

    /// Accessed columns.
    range: TensorRange,

    /// Direction and mechanism.
    kind: AccessKind,
}

impl Access<'_> {
    /// Returns whether a later access must wait until this one has finished. `other` is the later access.
    fn conflicts(self, other: Self) -> bool {
        let writes = |access: Self| matches!(access.kind, AccessKind::Store | AccessKind::ProductResult { .. });
        if !self.range.overlaps(other.range) || !(writes(self) || writes(other)) {
            return false;
        }

        // The loads and stores of a warp happen in order. Tensor cores also let the products of a thread read their
        // inputs before later products write, and accumulate in order if the products have the same result and shape.
        match (self.kind, other.kind) {
            (AccessKind::Load | AccessKind::Store, AccessKind::Load | AccessKind::Store) => false,
            (AccessKind::ProductInput, AccessKind::ProductResult { .. }) => false,
            (AccessKind::ProductResult { .. }, AccessKind::ProductResult { .. }) => {
                (self.range, self.kind) != (other.range, other.kind)
            }
            _ => true,
        }
    }
}

/// Declaration of a transaction barrier, and its slot among the barriers of the declaration if it is a constant.
type CommitBarrier = (u32, Option<u64>);

/// Access that can still be in progress.
#[derive(Clone)]
struct PendingAccess<'o> {
    /// Access.
    access: Access<'o>,

    /// Predicates under which the access happens. A path on which one of them does not hold has no such access.
    guards: Vec<Operand>,

    /// Commits that cover the access on every path. Only products have them. Each entry maps a transaction barrier to
    /// the arrivals of the role before the commit.
    commits: BTreeMap<CommitBarrier, Vec<Arrivals>>,
}

impl PendingAccess<'_> {
    /// Returns whether a later access must wait until this one has finished.
    fn conflicts(&self, other: Access<'_>) -> bool {
        // A later product can rely on another role that has waited for the commit and then prepared the columns.
        // That role reports back at a transaction barrier, so the walk does not see the order.
        let is_product = matches!(other.kind, AccessKind::ProductInput | AccessKind::ProductResult { .. });
        !(is_product && !self.commits.is_empty()) && self.access.conflicts(other)
    }

    /// Adds the facts about the same access on another path. Only facts that hold on both paths remain.
    fn merge(&mut self, other: Self) {
        self.guards.retain(|guard| other.guards.contains(guard));
        self.commits.retain(|barrier, arrivals| match other.commits.get(barrier) {
            Some(others) => {
                merge_arrivals(arrivals, others);
                true
            }
            None => false,
        });
    }
}

/// Accesses by the identifier of their statement and their position in it.
type PendingAccesses<'o> = BTreeMap<(u32, usize), PendingAccess<'o>>;

/// Arrivals of a role at one named barrier along the paths to a position.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct Arrivals {
    /// Number of arrivals on every path.
    least: u32,

    /// Largest number of arrivals on any path, or [`None`] if a loop repeats them.
    most: Option<u32>,

    /// Number of openings for which every path has waited.
    completed: u32,
}

impl Default for Arrivals {
    fn default() -> Self {
        Self { least: 0, most: Some(0), completed: 0 }
    }
}

/// Adds the arrivals along other paths to those at the same barriers in `arrivals`.
fn merge_arrivals(arrivals: &mut [Arrivals], others: &[Arrivals]) {
    for (first, second) in arrivals.iter_mut().zip(others) {
        first.least = first.least.min(second.least);
        first.most = first.most.zip(second.most).map(|(first, second)| first.max(second));
        first.completed = first.completed.min(second.completed);
    }
}

/// Ownership of the tensor memory by a role.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
enum Ownership {
    /// The role has not allocated the memory.
    #[default]
    None,

    /// The role has allocated the memory and not released it.
    Held,

    /// The role has released the memory.
    Released,
}

/// Facts at a position of a role.
#[derive(Clone, Default)]
struct State<'o> {
    /// Ownership of the tensor memory.
    ownership: Ownership,

    /// Loads without a later wait.
    loads: PendingAccesses<'o>,

    /// Stores without a later wait.
    stores: PendingAccesses<'o>,

    /// Products without a later commit.
    products: PendingAccesses<'o>,

    /// Products with a commit but without a later wait for its barrier.
    committed: PendingAccesses<'o>,

    /// Arrivals at each named barrier.
    arrivals: Vec<Arrivals>,
}

impl<'o> State<'o> {
    /// Returns all accesses that can still be in progress.
    fn pending(&self) -> impl Iterator<Item = &PendingAccess<'o>> {
        [&self.loads, &self.stores, &self.products, &self.committed].into_iter().flat_map(BTreeMap::values)
    }

    /// Returns the accesses that can still be in progress in groups with the same way to complete them.
    fn pending_mut(&mut self) -> [&mut PendingAccesses<'o>; 4] {
        [&mut self.loads, &mut self.stores, &mut self.products, &mut self.committed]
    }

    /// Restricts the facts to paths on which a predicate holds.
    fn assume(&mut self, predicate: Operand) {
        let Some(opposite) = complement(predicate) else { return };
        for accesses in self.pending_mut() {
            accesses.retain(|_, pending| !pending.guards.contains(&opposite));
        }
    }

    /// Forgets guards that name a register, because the register is about to receive another value.
    fn redefine(&mut self, registers: &[Register]) {
        for pending in self.pending_mut().into_iter().flat_map(BTreeMap::values_mut) {
            pending
                .guards
                .retain(|guard| !guard.register().is_some_and(|register| registers.contains(&register)));
        }
    }

    /// Adds the accesses of another path.
    fn merge_pending(&mut self, other: &mut Self) {
        for (accesses, others) in self.pending_mut().into_iter().zip(other.pending_mut()) {
            for (key, other) in take(others) {
                match accesses.entry(key) {
                    Entry::Occupied(mut entry) => entry.get_mut().merge(other),
                    Entry::Vacant(entry) => {
                        entry.insert(other);
                    }
                }
            }
        }
    }

    /// Returns whether the walk of a loop body can stop because another iteration starts with the same facts.
    fn is_same(&self, other: &Self) -> bool {
        let accesses = |state: &Self| {
            [&state.loads, &state.stores, &state.products, &state.committed].map(|accesses| {
                accesses
                    .iter()
                    .map(|(key, pending)| (*key, pending.guards.clone(), pending.commits.clone()))
                    .collect::<Vec<_>>()
            })
        };

        self.arrivals == other.arrivals && accesses(self) == accesses(other)
    }
}

/// Returns the complement of a predicate, or [`None`] if the predicate is an immediate.
fn complement(predicate: Operand) -> Option<Operand> {
    match predicate {
        Operand::Predicate { register, negated } => Some(Operand::Predicate { register, negated: !negated }),
        _ => None,
    }
}

/// Allocation of the tensor memory.
struct Allocation<'o> {
    /// Role that allocates and releases.
    role: usize,

    /// Instruction.
    statement: &'o Statement,

    /// Arrivals of the role before the allocation.
    arrivals: Vec<Arrivals>,

    /// Arrivals of the role before each release.
    releases: Vec<Vec<Arrivals>>,
}

/// Access with its position among the named barriers.
struct AccessRecord<'o> {
    /// Access.
    access: Access<'o>,

    /// Arrivals of the role before the access.
    issued: Vec<Arrivals>,

    /// Arrivals of the role before the wait or commit that completes the access. If several of them can do so, this
    /// combines their arrivals. It is [`None`] while the walk has not found one.
    completed: Option<Vec<Arrivals>>,
}

/// Uses of tensor memory by one role that the checks across roles need.
#[derive(Default)]
struct RoleHistory<'o> {
    /// All accesses by the identifier of their statement and their position in it.
    accesses: BTreeMap<(u32, usize), AccessRecord<'o>>,

    /// Load for which nothing waits before the role ends.
    unfinished: Option<PendingAccess<'o>>,
}

impl RoleHistory<'_> {
    /// Records that the accesses in `keys` have finished at a position with the given arrivals.
    fn complete<'a>(&mut self, keys: impl IntoIterator<Item = &'a (u32, usize)>, arrivals: &[Arrivals]) {
        for key in keys {
            let completed = &mut self.accesses.get_mut(key).unwrap().completed;
            merge_arrivals(completed.get_or_insert_with(|| arrivals.to_vec()), arrivals);
        }
    }
}

/// Facts about the complete program.
struct Facts<'o> {
    /// Program to check.
    program: &'o Program,

    /// Allocation of the tensor memory.
    allocation: Option<Allocation<'o>>,

    /// Uses of each checked role.
    roles: Vec<RoleHistory<'o>>,
}

impl Facts<'_> {
    /// Creates an error about a statement of a role.
    fn error(&self, role: usize, statement: &Statement, message: impl Into<String>) -> Error {
        Error::InvalidInstruction {
            instruction: statement.kind().name(),
            role: Some(self.program.assignments().roles()[role].name().to_string()),
            location: statement.location(),
            message: message.into(),
        }
    }

    /// Creates an error about an access that nothing completes before the program relies on it.
    fn incomplete(&self, role: usize, pending: &PendingAccess<'_>) -> Error {
        let message = match pending.access.kind {
            AccessKind::Load => {
                "nothing waits for this load before the columns are used again or released, so call \
                 `wait_for_tensor_loads`"
            }
            AccessKind::Store => {
                "nothing waits for this store before the columns are used again or the role ends, so call \
                 `wait_for_tensor_stores`"
            }
            AccessKind::ProductInput | AccessKind::ProductResult { .. } if !pending.commits.is_empty() => {
                "nothing waits for the commit of this product before the columns are used again or released, so wait \
                 for its transaction barrier"
            }
            AccessKind::ProductInput | AccessKind::ProductResult { .. } => {
                "nothing commits this product before its columns are used again or the role ends, so call `commit`"
            }
        };

        self.error(role, pending.access.statement, message)
    }

    /// Checks the relations between accesses of different roles.
    fn verify_roles(&self) -> Result<(), Error> {
        for (role, history) in self.roles.iter().enumerate() {
            history.accesses.values().try_for_each(|record| self.verify_lifetime(role, record))?;

            // The release of the own role has already checked its loads.
            if let Some(load) = &history.unfinished
                && self.allocation.as_ref().is_some_and(|allocation| allocation.role != role)
            {
                return Err(self.incomplete(role, load));
            }
        }

        // Many instructions access the same columns, so compare each distinct range once.
        let mut ranges = Vec::<TensorRange>::new();
        for (role, history) in self.roles.iter().enumerate() {
            for AccessRecord { access: Access { statement, range, .. }, .. } in history.accesses.values() {
                if ranges.contains(range) {
                    continue;
                }

                if let Some(other) = ranges.iter().find(|other| other.overlaps(*range) && !other.is_related(*range)) {
                    let (columns, other) = (range.columns(), other.columns());
                    let message = format!(
                        "columns {}..{} overlap columns {}..{} of another range, so derive one from the other with \
                         `subrange`, or with `reuse` if the contents change",
                        columns.start, columns.end, other.start, other.end,
                    );

                    return Err(self.error(role, statement, message));
                }

                ranges.push(*range);
            }
        }

        Ok(())
    }

    /// Checks that a role accesses the tensor memory only while it is allocated.
    fn verify_lifetime(&self, role: usize, record: &AccessRecord<'_>) -> Result<(), Error> {
        let AccessRecord { access, issued, completed } = record;
        let Some(allocation) = &self.allocation else {
            return Err(self.error(role, access.statement, "no warp allocates the tensor memory"));
        };

        // The walk has already checked the order of the instructions of one role.
        if allocation.role == role {
            return Ok(());
        }

        // The n-th opening of a barrier follows the n-th arrival of every participant. If all arrivals up to then come
        // before an event in one role and a wait for the opening comes before an event in the other, the events have
        // an order.
        let is_ordered = |before: &[Arrivals], after: &[Arrivals]| {
            before.iter().zip(after).enumerate().any(|(index, (before, after))| {
                let barrier = &self.program.barriers()[index];

                // A paired barrier orders only one warp of each role.
                !barrier.is_paired()
                    && [role, allocation.role].iter().all(|role| barrier.roles().contains(role))
                    && before.most.is_some_and(|most| after.completed > most)
            })
        };

        let owner = self.program.assignments().roles()[allocation.role].name();
        if !is_ordered(&allocation.arrivals, issued) {
            let message = format!(
                "the columns can be accessed before role `{owner}` has allocated them, so join a named barrier at \
                 which `{owner}` arrives outside loops after the allocation",
            );

            return Err(self.error(role, access.statement, message));
        }

        let completed = completed.as_ref().unwrap_or(issued);
        if !allocation.releases.iter().all(|release| is_ordered(completed, release)) {
            let message = format!(
                "role `{owner}` can release the columns before this access has finished, so wait for the access and \
                 then arrive outside loops at a named barrier that `{owner}` joins before the release",
            );

            return Err(self.error(role, access.statement, message));
        }

        Ok(())
    }
}

/// Loop whose body is being checked.
struct OpenLoop<'o> {
    /// Number that exits name.
    index: u32,

    /// Facts that hold at every exit so far, or [`None`] before the first one.
    exit: Option<State<'o>>,
}

/// Walk over the program of one role.
struct Walk<'w, 'o> {
    /// Facts about the complete program.
    facts: &'w mut Facts<'o>,

    /// Position of the role in the layout.
    role: usize,

    /// Enclosing loops from the outermost to the innermost.
    loops: Vec<OpenLoop<'o>>,

    /// Uses of tensor memory for the checks across roles.
    history: RoleHistory<'o>,
}

impl<'o> Walk<'_, 'o> {
    /// Checks a region, whose enclosing branches establish the predicates in `guards`. Returns the facts at its end,
    /// or [`None`] if no path reaches it.
    fn verify_region(
        &mut self,
        region: &'o Region,
        guards: &[Operand],
        mut state: State<'o>,
    ) -> Result<Option<State<'o>>, Error> {
        for statement in region.statements() {
            match self.verify_statement(statement, guards, state)? {
                Some(next) => state = next,
                None => return Ok(None),
            }
        }

        Ok(Some(state))
    }

    /// Checks a statement and returns the facts behind it, or [`None`] if no path continues there.
    fn verify_statement(
        &mut self,
        statement: &'o Statement,
        guards: &[Operand],
        mut state: State<'o>,
    ) -> Result<Option<State<'o>>, Error> {
        match statement.kind() {
            StatementKind::Instruction(instruction) => {
                self.verify_instruction(statement, instruction, guards, &mut state)?;
                Ok(Some(state))
            }
            StatementKind::When { predicate, regions: [accepted, rejected], outputs } => {
                let mut states = Vec::new();
                for (region, guard) in [(accepted, Some(*predicate)), (rejected, complement(*predicate))] {
                    let guards = guards.iter().copied().chain(guard).collect::<Vec<_>>();
                    let mut state = state.clone();
                    if let Some(guard) = guard {
                        state.assume(guard);
                    }

                    states.extend(self.verify_region(region, &guards, state)?);
                }

                let mut state = match <[State<'_>; 2]>::try_from(states) {
                    Ok([first, second]) => self.merge(statement, first, second)?,
                    Err(mut states) => {
                        let Some(state) = states.pop() else { return Ok(None) };
                        state
                    }
                };

                state.redefine(outputs);
                Ok(Some(state))
            }
            StatementKind::Repeat { index, state: registers, body, outputs, .. } => {
                // Facts only weaken from one walk of the body to the next, so this ends.
                let exit = loop {
                    state.redefine(registers);
                    self.loops.push(OpenLoop { index: *index, exit: None });
                    let next = self.verify_region(body, guards, state.clone())?;
                    let OpenLoop { exit, .. } = self.loops.pop().unwrap();

                    let mut merged = match next {
                        Some(next) => self.merge(statement, state.clone(), next)?,
                        None => state.clone(),
                    };

                    for (arrivals, before) in merged.arrivals.iter_mut().zip(&state.arrivals) {
                        if arrivals.most != before.most {
                            arrivals.most = None;
                        }
                    }

                    if merged.is_same(&state) {
                        break exit;
                    }

                    state = merged;
                };

                Ok(exit.map(|mut state| {
                    state.redefine(outputs);
                    state
                }))
            }
            StatementKind::Exit { repeat, predicate, .. } => {
                let position = self.loops.iter().position(|open| open.index == *repeat).unwrap();
                let mut departing = state.clone();
                if let Some(predicate) = predicate {
                    departing.assume(*predicate);
                }

                if let Some(exit) = self.loops[position].exit.take() {
                    departing = self.merge(statement, exit, departing)?;
                }

                self.loops[position].exit = Some(departing);

                let Some(predicate) = predicate else { return Ok(None) };
                if let Some(remaining) = complement(*predicate) {
                    state.assume(remaining);
                }

                Ok(Some(state))
            }
            StatementKind::Dispatch { roles, .. } => match &roles[self.role] {
                Some(region) => self.verify_region(region, guards, state),
                None => Ok(Some(state)),
            },
            StatementKind::Retire => {
                self.verify_end(&state)?;
                Ok(None)
            }
        }
    }

    /// Checks an instruction and updates the facts.
    fn verify_instruction(
        &mut self,
        statement: &'o Statement,
        instruction: &'o Instruction,
        guards: &[Operand],
        state: &mut State<'o>,
    ) -> Result<(), Error> {
        state.redefine(instruction.outputs());

        match instruction.operation() {
            Operation::Synchronization(operation) => {
                let waits = matches!(operation, SynchronizationOperation::JoinBarrier(_));
                let barriers =
                    instruction.operation().family().effects().into_iter().filter_map(|effect| match effect {
                        Effect::JoinBarrier(barrier) => Some(barrier as usize),
                        _ => None,
                    });
                let barriers = barriers.collect::<Vec<_>>();
                for barrier in &barriers {
                    let arrivals = &mut state.arrivals[*barrier];
                    arrivals.most = arrivals.most.map(|most| most + 1);

                    // A selected barrier is only one of several candidates.
                    if barriers.len() == 1 {
                        arrivals.least += 1;
                        if waits {
                            arrivals.completed = arrivals.least;
                        }
                    }
                }

                Ok(())
            }
            Operation::TensorCore(operation) => {
                self.verify_tensor_core(statement, *operation, instruction.inputs(), guards, state)
            }
            operation => {
                for effect in operation.family().effects() {
                    if let Effect::Transaction(TransactionEffect::TryWait(barrier)) = effect {
                        // A slot that a device value selects can be any of them, such as the current one of a ring.
                        let slot = barrier.slot(instruction.inputs());
                        let covers = |(index, other): &CommitBarrier| {
                            *index == barrier.index() && (slot.is_none() || other.is_none() || slot == *other)
                        };

                        state.committed.retain(|_, product| !product.commits.keys().any(covers));
                    }
                }

                Ok(())
            }
        }
    }

    /// Checks an instruction that uses tensor memory or tensor cores and updates the facts.
    fn verify_tensor_core(
        &mut self,
        statement: &'o Statement,
        operation: TensorCoreOperation,
        inputs: &[Operand],
        guards: &[Operand],
        state: &mut State<'o>,
    ) -> Result<(), Error> {
        match operation {
            TensorCoreOperation::Allocate(_) => {
                if self.facts.allocation.is_some() {
                    return Err(self.error(statement, "another call already allocates the tensor memory"));
                }

                if !self.loops.is_empty() {
                    return Err(self.error(statement, "a loop can repeat this allocation"));
                }

                if let Some(AccessRecord { access, .. }) = self.history.accesses.values().next() {
                    return Err(self.error(access.statement, "the columns are accessed before their allocation"));
                }

                state.ownership = Ownership::Held;
                let (role, arrivals) = (self.role, state.arrivals.clone());
                self.facts.allocation = Some(Allocation { role, statement, arrivals, releases: vec![] });
            }
            TensorCoreOperation::Release(_) => {
                match state.ownership {
                    Ownership::Held => state.ownership = Ownership::Released,
                    Ownership::Released => {
                        return Err(self.error(statement, "the tensor memory has already been released"));
                    }
                    Ownership::None => {
                        let message = "the executing warp has not allocated the tensor memory that it releases";
                        return Err(self.error(statement, message));
                    }
                }

                // Another role can wait for a commit in place of this one and report it at a named barrier.
                let is_reported = |commit: &Vec<Arrivals>| {
                    let mut barriers = commit.iter().zip(&state.arrivals);
                    barriers.any(|(before, after)| before.most.is_some_and(|most| after.completed > most))
                };

                if let Some(pending) = state.pending().find(|pending| !pending.commits.values().any(is_reported)) {
                    return Err(self.facts.incomplete(self.role, pending));
                }

                self.facts.allocation.as_mut().unwrap().releases.push(state.arrivals.clone());
            }
            TensorCoreOperation::RelinquishPermit(_) => {
                if state.ownership == Ownership::None {
                    let message = "the block cannot give up its permit to allocate before the executing warp has \
                                   allocated the tensor memory";
                    return Err(self.error(statement, message));
                }
            }
            TensorCoreOperation::Load(access) => {
                let accesses = access.ranges().map(|range| (range, AccessKind::Load));
                let pending = self.verify_accesses(statement, accesses, guards, state)?;
                state.loads.extend(pending);
            }
            TensorCoreOperation::Store(access) => {
                let accesses = access.ranges().map(|range| (range, AccessKind::Store));
                let pending = self.verify_accesses(statement, accesses, guards, state)?;
                state.stores.extend(pending);
            }
            TensorCoreOperation::WaitForLoads => {
                self.history.complete(state.loads.keys(), &state.arrivals);
                state.loads.clear();
            }
            TensorCoreOperation::WaitForStores => {
                self.history.complete(state.stores.keys(), &state.arrivals);
                state.stores.clear();
            }
            TensorCoreOperation::Multiply(product) => {
                let left = product.left().map(|range| (range, AccessKind::ProductInput));
                let result = (product.result(), AccessKind::ProductResult { shape: product.shape() });
                let pending = self.verify_accesses(statement, left.into_iter().chain([result]), guards, state)?;
                state.products.extend(pending);
            }
            TensorCoreOperation::Commit { barrier, .. } => {
                // A role that reads the results waits for the barrier, so the release in another role relies on the
                // arrivals behind the commit.
                self.history.complete(state.products.keys(), &state.arrivals);
                state.committed.append(&mut state.products);
                for product in state.committed.values_mut() {
                    product.commits.insert((barrier.index(), barrier.slot(inputs)), state.arrivals.clone());
                }
            }
            TensorCoreOperation::Fence(_) => {}
        }

        Ok(())
    }

    /// Checks the accesses of one instruction against the lifetime of the allocation and against earlier accesses that
    /// can still be in progress. Returns them as accesses in progress.
    fn verify_accesses(
        &mut self,
        statement: &'o Statement,
        accesses: impl Iterator<Item = (TensorRange, AccessKind)>,
        guards: &[Operand],
        state: &State<'o>,
    ) -> Result<PendingAccesses<'o>, Error> {
        if state.ownership == Ownership::Released {
            return Err(self.error(statement, "the columns are accessed after their release"));
        }

        let mut result = PendingAccesses::new();
        for (index, (range, kind)) in accesses.enumerate() {
            let access = Access { statement, range, kind };
            if let Some(pending) = state.pending().find(|pending| pending.conflicts(access)) {
                return Err(self.facts.incomplete(self.role, pending));
            }

            // Later walks of a loop body have weaker facts, so the last ones hold for all iterations. A wait at the
            // start of the body can complete the access of the previous iteration, so keep what it has recorded.
            let key = (statement.identifier(), index);
            let issued = state.arrivals.clone();
            let completed = self.history.accesses.remove(&key).and_then(|record| record.completed);
            self.history.accesses.insert(key, AccessRecord { access, issued, completed });
            result.insert(key, PendingAccess { access, guards: guards.to_vec(), commits: BTreeMap::new() });
        }

        Ok(result)
    }

    /// Checks the facts at the end of the role.
    fn verify_end(&mut self, state: &State<'o>) -> Result<(), Error> {
        if let Some(pending) = state.stores.values().chain(state.products.values()).next() {
            return Err(self.facts.incomplete(self.role, pending));
        }

        if let Some(pending) = state.loads.values().next() {
            self.history.unfinished = Some(pending.clone());
        }

        if state.ownership == Ownership::Held {
            let statement = self.facts.allocation.as_ref().unwrap().statement;
            return Err(self.error(statement, "the tensor memory is not released before the role ends"));
        }

        Ok(())
    }

    /// Combines the facts of two paths that meet at a statement.
    fn merge(&self, statement: &Statement, mut first: State<'o>, mut second: State<'o>) -> Result<State<'o>, Error> {
        if first.ownership != second.ownership {
            let message = "the tensor memory is allocated on only one of the paths that meet here";
            return Err(self.error(statement, message));
        }

        first.merge_pending(&mut second);
        merge_arrivals(&mut first.arrivals, &second.arrivals);
        Ok(first)
    }

    /// Creates an error about a statement of the role.
    fn error(&self, statement: &Statement, message: impl Into<String>) -> Error {
        self.facts.error(self.role, statement, message)
    }
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use crate::CudaTensorMapSwizzle;
    use crate::kernels::ptx::{
        BF16, Cursor, KernelBuilder, KernelSignature, MatrixOrder, MatrixProduct, NamedBarrier, Pair, SharedMatrix,
        SharedMatrixLayout, SpecialRegister, Target, TensorColumns, TensorCoreGroup, TensorMemory, TransactionBarrier,
        TransactionBarriers, WarpLayout,
    };

    use super::*;

    /// Roles of the test kernels.
    #[derive(Copy, Clone, Debug, PartialEq, Eq)]
    enum Role {
        /// Four warps that load and store.
        Compute,

        /// Warp that allocates and multiplies.
        Matrix,
    }

    /// Handles that the test kernels share.
    #[derive(Copy, Clone)]
    struct Kernel<'k> {
        /// Builder.
        builder: KernelBuilder<'k>,

        /// Tensor memory.
        memory: TensorMemory<'k>,

        /// Barrier that opens after the allocation.
        start: NamedBarrier<'k>,

        /// Barrier that opens before the release.
        end: NamedBarrier<'k>,

        /// Destination of commits.
        committed: TransactionBarrier<'k>,

        /// Destinations of two commits that finish separately.
        separate: TransactionBarriers<'k, 2>,

        /// Right-hand side input of all products.
        right: SharedMatrix<'k, BF16>,
    }

    impl<'k> Kernel<'k> {
        /// Issues a product into the first 64 columns with the given columns as the left-hand side input.
        fn multiply(self, left: TensorColumns<'k, Pair<BF16>>) {
            let product = MatrixProduct::new(TensorCoreGroup::Block, 64, 64);
            product.issue(self.memory.columns(0..64), left, self.right, self.builder.predicate(false));
        }
    }

    /// Message for a load that nothing completes.
    const LOAD: &str =
        "nothing waits for this load before the columns are used again or released, so call `wait_for_tensor_loads`";

    /// Message for a store that nothing completes.
    const STORE: &str = "nothing waits for this store before the columns are used again or the role ends, so call \
                         `wait_for_tensor_stores`";

    /// Verifies a kernel whose roles execute `compute` and `matrix` and returns the message of the error.
    fn verify(compute: impl for<'k> FnOnce(Kernel<'k>), matrix: impl for<'k> FnOnce(Kernel<'k>)) -> Result<(), String> {
        let layout = WarpLayout::new().with_role(0..4, Role::Compute).with_role(4..5, Role::Matrix);
        let program = Program::trace(&KernelSignature::new("test"), &layout, |builder| {
            let layout = SharedMatrixLayout::new(MatrixOrder::Outer, CudaTensorMapSwizzle::Bytes128, 64, 16);
            let kernel = Kernel {
                builder,
                memory: builder.tensor_memory(TensorCoreGroup::Block),
                start: builder.named_barrier([Role::Compute, Role::Matrix]),
                end: builder.named_barrier([Role::Compute, Role::Matrix]),
                committed: builder.transaction_barrier(1).assume_ordered(),
                separate: builder.transaction_barriers(1).assume_ordered(),
                right: SharedMatrix::new(builder.shared(1_024, 1_024), layout),
            };
            builder.initialize_transaction_barriers();
            builder.on(Role::Compute, || compute(kernel));
            builder.on(Role::Matrix, || matrix(kernel));
            Ok(())
        });
        match program.unwrap().verify(Target::Sm100a) {
            Ok(_) => Ok(()),
            Err(Error::InvalidInstruction { message, .. }) => Err(message),
            Err(error) => Err(error.to_string()),
        }
    }

    /// Verifies a kernel whose compute warps only join the barriers.
    fn verify_matrix(matrix: impl for<'k> FnOnce(Kernel<'k>)) -> Result<(), String> {
        verify(idle, matrix)
    }

    /// Verifies a kernel whose matrix warp holds the allocation between the two barriers.
    fn verify_compute(compute: impl for<'k> FnOnce(Kernel<'k>)) -> Result<(), String> {
        verify(compute, |kernel| hold(kernel, |_| {}))
    }

    /// Joins both barriers.
    fn idle(kernel: Kernel<'_>) {
        kernel.start.join();
        kernel.end.join();
    }

    /// Allocates, executes `body` between the two barriers and releases.
    fn hold<'k>(kernel: Kernel<'k>, body: impl FnOnce(Kernel<'k>)) {
        kernel.memory.allocate();
        kernel.start.join();
        body(kernel);
        kernel.end.join();
        kernel.memory.release();
    }

    /// Creates the expected error.
    fn error(message: &str) -> Result<(), String> {
        Err(message.to_string())
    }

    #[test]
    fn test_verify_tensor_memory() {
        // Two roles exchange columns in a loop, and predicates guard single instructions.
        let result = verify(
            |kernel| {
                let k = kernel.builder;
                let left = kernel.memory.columns::<Pair<BF16>>(64..128);
                kernel.start.join();
                k.repeat((k.value(0u32), Cursor::new(k)), |iteration, (index, committed)| {
                    iteration.exit_when(index.equal(4u32), (index, committed));
                    let committed = kernel.committed.wait(committed);
                    let [value] = kernel.memory.columns::<f32>(0..64).load::<1>(3);
                    left.store(0, [value.reinterpret()]);
                    k.wait_for_tensor_loads();
                    k.wait_for_tensor_stores();
                    (index + 1u32, committed)
                });
                kernel.end.arrive();
            },
            |kernel| {
                hold(kernel, |kernel| {
                    let k = kernel.builder;
                    let left = kernel.memory.columns::<Pair<BF16>>(64..128);
                    k.repeat(k.value(0u32), |iteration, index| {
                        let leader = k.elect();
                        k.when(leader, || kernel.multiply(left.step(0)));
                        k.when(leader, || kernel.multiply(left.step(1)));
                        k.when(leader, || kernel.memory.commit(kernel.committed));
                        iteration.exit_when(index.equal(3u32), index);
                        index + 1u32
                    });
                    kernel.memory.relinquish_permit();
                });
            },
        );
        assert_eq!(result, Ok(()));
    }

    #[test]
    fn test_verify_tensor_memory_allocation() {
        assert_eq!(
            verify_matrix(|kernel| {
                kernel.memory.allocate();
                kernel.memory.allocate();
                idle(kernel);
            }),
            error("another call already allocates the tensor memory"),
        );
        assert_eq!(
            verify_matrix(|kernel| {
                kernel.builder.repeat((), |iteration, ()| {
                    kernel.memory.allocate();
                    kernel.memory.release();
                    iteration.exit_when(kernel.builder.special(SpecialRegister::ClusterBlockCount).equal(1u32), ());
                });
                idle(kernel);
            }),
            error("a loop can repeat this allocation"),
        );
        assert_eq!(
            verify_matrix(|kernel| {
                let k = kernel.builder;
                k.when(k.special(SpecialRegister::ClusterBlockCount).equal(1u32), || kernel.memory.allocate());
                idle(kernel);
            }),
            error("the tensor memory is allocated on only one of the paths that meet here"),
        );
        assert_eq!(
            verify_matrix(|kernel| {
                kernel.memory.relinquish_permit();
                hold(kernel, |_| {});
            }),
            error(
                "the block cannot give up its permit to allocate before the executing warp has allocated the tensor \
                 memory",
            ),
        );
    }

    #[test]
    fn test_verify_tensor_memory_release() {
        assert_eq!(
            verify_matrix(|kernel| {
                kernel.memory.allocate();
                idle(kernel);
            }),
            error("the tensor memory is not released before the role ends"),
        );
        assert_eq!(
            verify_matrix(|kernel| {
                hold(kernel, |_| {});
                kernel.memory.release();
            }),
            error("the tensor memory has already been released"),
        );
        assert_eq!(
            verify_matrix(|kernel| {
                kernel.memory.release();
                idle(kernel);
            }),
            error("the executing warp has not allocated the tensor memory that it releases"),
        );
    }

    #[test]
    fn test_verify_tensor_memory_lifetime() {
        assert_eq!(
            verify_matrix(|kernel| {
                hold(kernel, |_| {});
                kernel.memory.columns::<f32>(0..64).load::<1>(0);
            }),
            error("the columns are accessed after their release"),
        );
        assert_eq!(
            verify_matrix(|kernel| {
                kernel.memory.columns::<f32>(0..64).load::<1>(0);
                hold(kernel, |_| {});
            }),
            error("the columns are accessed before their allocation"),
        );
        let early = "the columns can be accessed before role `Matrix` has allocated them, so join a named barrier at \
                     which `Matrix` arrives outside loops after the allocation";
        assert_eq!(
            verify_compute(|kernel| {
                kernel.memory.columns::<f32>(0..64).load::<1>(0);
                idle(kernel);
            }),
            error(early),
        );
        assert_eq!(
            verify(
                |kernel| {
                    kernel.start.join();
                    kernel.memory.columns::<f32>(0..64).load::<1>(0);
                    kernel.end.join();
                },
                idle,
            ),
            error("no warp allocates the tensor memory"),
        );
        assert_eq!(
            verify(
                |kernel| {
                    kernel.start.join();
                    kernel.memory.columns::<u32>(8..16).load::<1>(0);
                    kernel.builder.wait_for_tensor_loads();
                    kernel.end.join();
                },
                |kernel| {
                    hold(kernel, |kernel| {
                        kernel.memory.columns::<f32>(0..64).load::<16>(0);
                        kernel.builder.wait_for_tensor_loads();
                    });
                },
            ),
            error(
                "columns 0..16 overlap columns 8..9 of another range, so derive one from the other with `subrange`, or \
                 with `reuse` if the contents change",
            ),
        );
    }

    #[test]
    fn test_verify_tensor_memory_completion() {
        // The release needs the wait of an access in another role before the arrival, not only the access.
        let late = "role `Matrix` can release the columns before this access has finished, so wait for the access and \
                    then arrive outside loops at a named barrier that `Matrix` joins before the release";
        assert_eq!(
            verify_compute(|kernel| {
                kernel.start.join();
                kernel.memory.columns::<f32>(0..64).load::<1>(0);
                kernel.end.arrive();
                kernel.builder.wait_for_tensor_loads();
            }),
            error(late),
        );
        assert_eq!(
            verify_compute(|kernel| {
                kernel.start.join();
                kernel.memory.columns::<f32>(0..64).store(0, [kernel.builder.value(1.0)]);
                kernel.end.arrive();
                kernel.builder.wait_for_tensor_stores();
            }),
            error(late),
        );
        assert_eq!(
            verify_compute(|kernel| {
                kernel.start.join();
                kernel.memory.columns::<f32>(0..64).load::<1>(0);
                kernel.end.join();
            }),
            error(LOAD),
        );

        // The wait at the start of an iteration covers only the previous one, so the last access needs another wait.
        let repeat = |kernel: Kernel<'_>, completes: bool| {
            let k = kernel.builder;
            kernel.start.join();
            k.repeat(k.value(0u32), |iteration, index| {
                k.wait_for_tensor_loads();
                kernel.memory.columns::<f32>(0..64).load::<1>(0);
                iteration.exit_when(index.equal(3u32), index);
                index + 1u32
            });
            if completes {
                k.wait_for_tensor_loads();
            }
            kernel.end.arrive();
        };
        assert_eq!(verify_compute(|kernel| repeat(kernel, true)), Ok(()));
        assert_eq!(verify_compute(|kernel| repeat(kernel, false)), error(LOAD));
    }

    #[test]
    fn test_verify_tensor_memory_pending_accesses() {
        // Loads and stores of a warp have an order, but products and the release need a wait.
        assert_eq!(
            verify_matrix(|kernel| {
                hold(kernel, |kernel| {
                    let columns = kernel.memory.columns::<f32>(0..64);
                    let values = columns.load::<1>(0);
                    columns.store(0, values);
                    kernel.builder.wait_for_tensor_loads();
                    kernel.builder.wait_for_tensor_stores();
                });
            }),
            Ok(()),
        );
        assert_eq!(
            verify_matrix(|kernel| {
                hold(kernel, |kernel| {
                    let k = kernel.builder;
                    k.repeat(k.value(0u32), |iteration, index| {
                        k.when(k.elect(), || {
                            kernel.multiply(kernel.memory.columns(64..72));
                            kernel.memory.commit(kernel.committed);
                        });
                        let _ = kernel.committed.wait(Cursor::new(k));
                        kernel.memory.columns::<f32>(0..64).load::<1>(0);
                        iteration.exit_when(index.equal(3u32), index);
                        index + 1u32
                    });
                    k.wait_for_tensor_loads();
                });
            }),
            error(LOAD),
        );
        assert_eq!(
            verify_matrix(|kernel| {
                hold(kernel, |kernel| {
                    kernel.memory.columns::<f32>(0..64).load::<1>(0);
                });
            }),
            error(LOAD),
        );
        assert_eq!(
            verify_matrix(|kernel| {
                hold(kernel, |kernel| {
                    let left = kernel.memory.columns::<Pair<BF16>>(64..72);
                    left.store(0, [kernel.builder.value(1.0f32).reinterpret()]);
                    kernel.builder.when(kernel.builder.elect(), || {
                        kernel.multiply(left);
                        kernel.memory.commit(kernel.committed);
                    });
                });
            }),
            error(STORE),
        );
        assert_eq!(
            verify_compute(|kernel| {
                kernel.start.join();
                kernel.memory.columns::<f32>(0..64).store(0, [kernel.builder.value(1.0)]);
                kernel.end.join();
            }),
            error(STORE),
        );
    }

    #[test]
    fn test_verify_tensor_memory_products() {
        // A commit does not wait, so a load or the release in the same role needs a wait for its barrier.
        let commit = "nothing waits for the commit of this product before the columns are used again or released, so \
                      wait for its transaction barrier";
        let multiply = |kernel: Kernel<'_>| {
            kernel.builder.when(kernel.builder.elect(), || {
                kernel.multiply(kernel.memory.columns(64..72));
                kernel.memory.commit(kernel.committed);
            });
        };
        let load = |kernel: Kernel<'_>| {
            kernel.memory.columns::<f32>(0..64).load::<1>(0);
            kernel.builder.wait_for_tensor_loads();
        };
        assert_eq!(
            verify_matrix(|kernel| {
                hold(kernel, |kernel| {
                    multiply(kernel);
                    let _ = kernel.committed.wait(Cursor::new(kernel.builder));
                    load(kernel);
                });
            }),
            Ok(()),
        );
        assert_eq!(
            verify_matrix(|kernel| {
                hold(kernel, |kernel| {
                    multiply(kernel);
                    load(kernel);
                });
            }),
            error(commit),
        );
        assert_eq!(
            verify_matrix(|kernel| {
                kernel.memory.allocate();
                idle(kernel);
                multiply(kernel);
                kernel.memory.release();
            }),
            error(commit),
        );

        // Each of two barriers from one declaration reports only the products before its own commit. The second commit
        // also covers the first product.
        let separate = |kernel: Kernel<'_>, waits: &[u32], late_waits: &[u32]| {
            let k = kernel.builder;
            let leader = k.elect();
            for slot in 0..2u32 {
                k.when(leader, || {
                    kernel.multiply(kernel.memory.columns(64..72));
                    kernel.memory.commit(kernel.separate.at(slot));
                });
            }
            let wait = |slots: &[u32]| {
                for slot in slots {
                    let _ = kernel.separate.at(*slot).wait(Cursor::new(k));
                }
            };
            wait(waits);
            load(kernel);
            wait(late_waits);
        };
        for (waits, late_waits, result) in
            [(&[0, 1][..], &[][..], Ok(())), (&[1], &[0], Ok(())), (&[0], &[1], error(commit))]
        {
            assert_eq!(verify_matrix(|kernel| hold(kernel, |kernel| separate(kernel, waits, late_waits))), result);
        }

        // Without a commit, neither the columns nor the end of the role are safe.
        let product =
            "nothing commits this product before its columns are used again or the role ends, so call `commit`";
        assert_eq!(
            verify_matrix(|kernel| {
                hold(kernel, |kernel| {
                    let k = kernel.builder;
                    k.when(k.elect(), || kernel.multiply(kernel.memory.columns(64..72)));
                    load(kernel);
                });
            }),
            error(product),
        );

        // A commit under another predicate can miss the product.
        assert_eq!(
            verify_matrix(|kernel| {
                hold(kernel, |kernel| {
                    let k = kernel.builder;
                    k.when(k.elect(), || kernel.multiply(kernel.memory.columns(64..72)));
                    k.when(k.elect(), || kernel.memory.commit(kernel.committed));
                });
            }),
            error(product),
        );

        // Products with the same result accumulate in order only if they have the same shape.
        assert_eq!(
            verify_matrix(|kernel| {
                hold(kernel, |kernel| {
                    let k = kernel.builder;
                    k.when(k.elect(), || {
                        let left = kernel.memory.columns(64..72);
                        kernel.multiply(left);
                        MatrixProduct::new(TensorCoreGroup::Block, 128, 64).issue(
                            kernel.memory.columns(0..64),
                            left,
                            kernel.right,
                            k.predicate(false),
                        );
                        kernel.memory.commit(kernel.committed);
                    });
                });
            }),
            error(product),
        );
    }
}
