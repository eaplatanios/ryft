//! Checks of how a program uses tensor memory.
//!
//! The walk follows each role through the common code and its own programs and keeps facts that hold on every path.
//!
//!   - Whether the role holds the tensor memory.
//!   - Which loads, stores and products can still access columns. Issuing an instruction does not finish it. Loads and
//!     stores finish behind a wait of their warp, and products behind a wait for the barrier of their commit.
//!   - How often the role has arrived at each named barrier and waited for it. These numbers order accesses of one
//!     role with the allocation and the release in another one.
//!   - Which finished loads and stores have no fence between their wait and the next arrival, and which waits have none
//!     behind them.
//!
//! Loads, stores and products carry the predicates of the branches around them. Several instructions under the same
//! predicate therefore follow each other as if one branch contained all of them.
//!
//! The named barriers in this comparison need a known number of arrivals, so a barrier inside a loop cannot publish
//! the allocation. A wait for a transaction barrier counts only in the role that commits, because it does not name the
//! arrivals that it observes. Whether another role waits before it reads a result is therefore outside these checks.
//! So are the threads and blocks that execute each instruction, which the
//! [checks of transactions](super::transactions) follow.
//!
//! An arrival needs a fence only if somebody behind the barrier depends on the columns, and only the walks of all roles
//! show who that is. The walk therefore records each arrival, access and wait without a fence, and
//! [`Facts::verify_arrivals`] and [`Facts::verify_waits`] decide afterward which of them are errors.

use std::cmp::Reverse;
use std::collections::btree_map::Entry;
use std::collections::{BTreeMap, HashSet};
use std::mem::take;

use crate::kernels::ptx::errors::Error;
use crate::kernels::ptx::instructions::clusters::ClusterOperation;
use crate::kernels::ptx::instructions::synchronization::SynchronizationOperation;
use crate::kernels::ptx::instructions::tensor_cores::{TensorCoreOperation, TensorFence};
use crate::kernels::ptx::instructions::transaction_barriers::TransactionBarrierOperation;
use crate::kernels::ptx::instructions::warps::WarpOperation;
use crate::kernels::ptx::instructions::{Effect, Instruction, Operand, Operation, Register};
use crate::kernels::ptx::programs::{Program, Region, Statement, StatementKind};
use crate::kernels::ptx::roles::WARPGROUP_WARPS;
use crate::kernels::ptx::tensor_memory::TensorRange;
use crate::kernels::ptx::transactions::TransactionEffect;

/// Checks the use of tensor memory in all roles of `program`, whose control flow the caller has verified.
/// `uniform_branches` contains the branches on which all threads of a warp agree.
pub(super) fn verify_tensor_memory(program: &Program, uniform_branches: &HashSet<u32>) -> Result<(), Error> {
    let mut facts = Facts { program, uniform_branches, allocation: None, roles: vec![] };
    for role in 0..program.assignments().roles().len() {
        let mut walk = Walk { facts: &mut facts, role, loops: vec![], narrow: false, history: RoleHistory::default() };
        let arrivals = vec![Arrivals::default(); program.barriers().len()];
        let state = State { arrivals, ..State::default() };
        if let Some(state) = walk.verify_region(program.body(), &[], state)? {
            walk.verify_end(&state)?;
        }

        let history = walk.history;
        facts.roles.push(history);
    }

    facts.verify_roles()?;

    for role in 0..facts.roles.len() {
        facts.verify_arrivals(role)?;
        facts.verify_waits(role)?;
    }

    Ok(())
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

impl AccessKind {
    /// Returns whether the instruction is a load or a store, which all threads of a warp execute together.
    fn is_transfer(self) -> bool {
        matches!(self, Self::Load | Self::Store)
    }

    /// Returns the name of the instruction in messages.
    fn name(self) -> &'static str {
        match self {
            Self::Load => "load",
            Self::Store => "store",
            Self::ProductInput | Self::ProductResult { .. } => "product",
        }
    }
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
    /// Returns whether both accesses reach the same columns and one of them writes, so that their order matters.
    fn interferes(self, other: Self) -> bool {
        let writes = |access: Self| matches!(access.kind, AccessKind::Store | AccessKind::ProductResult { .. });
        self.range.overlaps(other.range) && (writes(self) || writes(other))
    }

    /// Returns whether a later access must wait until this one has finished. `other` is the later access.
    fn conflicts(self, other: Self) -> bool {
        if !self.interferes(other) {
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

/// Access that can still be in progress, or that has finished but does not precede the next arrival yet.
#[derive(Clone)]
struct PendingAccess<'o> {
    /// Access.
    access: Access<'o>,

    /// Predicates under which the access happens. A path on which one of them does not hold has no such access.
    guards: Vec<Operand>,

    /// Commits that cover the access on every path. Only products have them. Each entry maps a transaction barrier to
    /// the arrivals of the role before the commit.
    commits: BTreeMap<CommitBarrier, Vec<Arrivals>>,

    /// Whether every path has a fence behind the wait that finished the access.
    fenced: bool,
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
        self.fenced &= other.fenced;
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

/// Accesses that the walk follows.
type PendingAccesses<'o> = BTreeMap<AccessKey, PendingAccess<'o>>;

/// Identifier of a statement and the position of an access in it.
type AccessKey = (u32, usize);

/// Adds the accesses along another path to `accesses`.
fn merge_accesses<'o>(accesses: &mut PendingAccesses<'o>, others: PendingAccesses<'o>) {
    for (key, other) in others {
        match accesses.entry(key) {
            Entry::Occupied(mut entry) => entry.get_mut().merge(other),
            Entry::Vacant(entry) => {
                entry.insert(other);
            }
        }
    }
}

/// Wait or join without a later fence of all threads.
#[derive(Clone)]
struct PendingWait<'o> {
    /// Instruction.
    statement: &'o Statement,

    /// Barriers that the instruction can name.
    barriers: Vec<Barrier>,

    /// Predicates under which the wait happens. A path on which one of them does not hold has no such wait.
    guards: Vec<Operand>,

    /// Whether the executing thread has a fence behind the wait, which is enough for its products.
    fenced: bool,

    /// Whether only some threads of the warp have waited.
    elected: bool,

    /// Whether all threads of the warp know that the wait is over, because they waited or joined behind it.
    announced: bool,
}

/// Barrier at which roles meet. All slots and generations of a transaction barrier count as one barrier.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
enum Barrier {
    /// Named barrier with this index.
    Named(u32),

    /// Declaration of transaction barriers with this index.
    Transaction(u32),

    /// Barrier of all blocks in the cluster.
    Cluster,
}

/// Part of an instruction in the synchronization of roles.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum Synchronization {
    /// Arrival of threads.
    Arrive {
        /// Whether the author accepts that no fence orders earlier accesses before the arrival.
        unfenced: bool,
    },

    /// Arrival that follows the products of the executing thread and contains the fence between the two.
    Commit,

    /// Wait for the arrivals of others.
    Wait,

    /// Arrival that also waits.
    Join,
}

impl Synchronization {
    /// Returns the part of an instruction and the barriers that it can name, or [`None`] for all other instructions.
    fn new(instruction: &Instruction) -> Option<(Self, Vec<Barrier>)> {
        let part = match instruction.operation() {
            Operation::Synchronization(SynchronizationOperation::JoinBarrier(_)) => Self::Join,
            Operation::Synchronization(SynchronizationOperation::ArriveAtBarrier { unfenced, .. })
            | Operation::TransactionBarrier(TransactionBarrierOperation::Arrive { unfenced, .. }) => {
                Self::Arrive { unfenced: *unfenced }
            }
            Operation::TransactionBarrier(TransactionBarrierOperation::TryWait(_)) => Self::Wait,
            Operation::TensorCore(TensorCoreOperation::Commit { .. }) => Self::Commit,
            Operation::Cluster(ClusterOperation::Arrive) => {
                return Some((Self::Arrive { unfenced: false }, vec![Barrier::Cluster]));
            }
            Operation::Cluster(ClusterOperation::Wait) => return Some((Self::Wait, vec![Barrier::Cluster])),
            _ => return None,
        };

        let effects = instruction.operation().family().effects().into_iter();
        let barriers = effects.filter_map(|effect| match effect {
            Effect::JoinBarrier(index) => Some(Barrier::Named(index)),
            Effect::Transaction(TransactionEffect::Arrive { barrier, .. } | TransactionEffect::TryWait(barrier)) => {
                Some(Barrier::Transaction(barrier.index()))
            }
            _ => None,
        });

        Some((part, barriers.collect()))
    }
}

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

    /// Loads and stores behind their wait that no arrival can announce yet. They need a fence and, if a single thread
    /// arrives for the warp, a join of the warp behind it.
    finished: PendingAccesses<'o>,

    /// Waits and joins without a later fence of all threads, by the identifier of their statement.
    waits: BTreeMap<u32, PendingWait<'o>>,

    /// Arrivals at each named barrier.
    arrivals: Vec<Arrivals>,
}

impl<'o> State<'o> {
    /// Returns all accesses that can still be in progress.
    fn pending(&self) -> impl Iterator<Item = &PendingAccess<'o>> {
        [&self.loads, &self.stores, &self.products, &self.committed].into_iter().flat_map(BTreeMap::values)
    }

    /// Returns all accesses that the walk follows, in groups with the same next step.
    fn accesses_mut(&mut self) -> [&mut PendingAccesses<'o>; 5] {
        [&mut self.loads, &mut self.stores, &mut self.products, &mut self.committed, &mut self.finished]
    }

    /// Updates the facts behind a join of the warp, which tells each thread what the others have done.
    fn join(&mut self) {
        self.finished.retain(|_, access| !access.fenced);
        self.waits.values_mut().for_each(|wait| wait.announced = true);
    }

    /// Restricts the facts to paths on which a predicate holds.
    fn assume(&mut self, predicate: Operand) {
        let Some(opposite) = complement(predicate) else { return };
        for accesses in self.accesses_mut() {
            accesses.retain(|_, pending| !pending.guards.contains(&opposite));
        }

        self.waits.retain(|_, wait| !wait.guards.contains(&opposite));
    }

    /// Forgets guards that name a register, because the register is about to receive another value.
    fn redefine(&mut self, registers: &[Register]) {
        let is_valid = |guard: &Operand| !guard.register().is_some_and(|register| registers.contains(&register));
        for pending in self.accesses_mut().into_iter().flat_map(BTreeMap::values_mut) {
            pending.guards.retain(is_valid);
        }

        for wait in self.waits.values_mut() {
            wait.guards.retain(is_valid);
        }
    }

    /// Adds the accesses and waits of another path.
    fn merge_pending(&mut self, other: &mut Self) {
        for (accesses, others) in self.accesses_mut().into_iter().zip(other.accesses_mut()) {
            merge_accesses(accesses, take(others));
        }

        for (key, other) in take(&mut other.waits) {
            match self.waits.entry(key) {
                Entry::Occupied(mut entry) => {
                    let wait = entry.get_mut();
                    wait.fenced &= other.fenced;
                    wait.announced &= other.announced;
                    wait.guards.retain(|guard| other.guards.contains(guard));
                }
                Entry::Vacant(entry) => {
                    entry.insert(other);
                }
            }
        }
    }

    /// Returns whether the walk of a loop body can stop because another iteration starts with the same facts.
    fn is_same(&self, other: &Self) -> bool {
        let accesses = |state: &Self| {
            [&state.loads, &state.stores, &state.products, &state.committed, &state.finished].map(|accesses| {
                accesses
                    .iter()
                    .map(|(key, pending)| (*key, pending.guards.clone(), pending.commits.clone(), pending.fenced))
                    .collect::<Vec<_>>()
            })
        };

        let waits = |state: &Self| {
            let waits = state.waits.iter();
            waits
                .map(|(key, wait)| (*key, wait.guards.clone(), wait.fenced, wait.announced))
                .collect::<Vec<_>>()
        };

        self.arrivals == other.arrivals && waits(self) == waits(other) && accesses(self) == accesses(other)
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

    /// Arrivals of the role before the wait or commit that completes the access. If several of them can do so,
    /// this combines their arrivals. It is [`None`] while the walk has not found one.
    completed: Option<Vec<Arrivals>>,
}

/// Step that is missing between a load or store and an arrival.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum MissingStep {
    /// Wait of the warp for the access.
    Completion,

    /// Fence of all threads of the warp behind that wait.
    Fence,

    /// Join of the warp behind the fence, because only some of its threads arrive.
    Join,
}

/// Arrival that does not follow an earlier load or store of the same role.
struct EarlyArrival<'o> {
    /// Arrival or join.
    statement: &'o Statement,

    /// Barriers that the instruction can name.
    barriers: Vec<Barrier>,

    /// Whether the author accepts a missing fence.
    unfenced: bool,

    /// Load or store.
    access: Access<'o>,

    /// First missing step.
    missing: MissingStep,
}

/// Uses of tensor memory by one role that the checks across roles need.
#[derive(Default)]
struct RoleHistory<'o> {
    /// All accesses by the identifier of their statement and their position in it.
    accesses: BTreeMap<AccessKey, AccessRecord<'o>>,

    /// Load for which nothing waits before the role ends.
    unfinished: Option<PendingAccess<'o>>,

    /// Barriers at which threads of the role arrive.
    arrivals: HashSet<Barrier>,

    /// Barriers at which products of the role arrive.
    commits: HashSet<Barrier>,

    /// Barriers for which the role waits.
    waits: HashSet<Barrier>,

    /// Arrivals without a step that orders them behind an access, by the identifiers of both.
    early_arrivals: BTreeMap<(u32, AccessKey), EarlyArrival<'o>>,

    /// Accesses without a fence behind an earlier wait, by the identifiers of both. The latest wait comes first, and
    /// the flag puts waits of the previous iteration of a loop behind the others.
    early_accesses: BTreeMap<(AccessKey, bool, Reverse<u32>), (Access<'o>, PendingWait<'o>)>,
}

impl RoleHistory<'_> {
    /// Records that the accesses in `keys` have finished at a position with the given arrivals.
    fn complete<'a>(&mut self, keys: impl IntoIterator<Item = &'a AccessKey>, arrivals: &[Arrivals]) {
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

    /// Branches on which all threads of a warp agree.
    uniform_branches: &'o HashSet<u32>,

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

    /// Checks that the arrivals of a role follow its loads and stores if somebody behind the barrier depends on them.
    fn verify_arrivals(&self, role: usize) -> Result<(), Error> {
        for early in self.roles[role].early_arrivals.values() {
            let EarlyArrival { statement, barriers, unfenced, access, missing } = early;
            let dependent = barriers.iter().find_map(|barrier| {
                // Without the fence, the access still has to finish before others use its columns.
                let relies = |other: &usize| {
                    self.roles[*other].waits.contains(barrier) && (!unfenced || self.interferes(*other, *access))
                };
                if let Some(other) = self.others(role).find(relies) {
                    let name = self.program.assignments().roles()[other].name();
                    return Some(format!("role `{name}` relies on this arrival and uses tensor memory"));
                }

                let warps = "other warps of the role rely on this arrival and use the same columns";
                (relies(&role) && self.is_shared(role, *barrier, *access)).then(|| warps.to_string())
            });

            let Some(dependent) = dependent else { continue };
            let (name, location) = (access.kind.name(), access.statement.location());
            let fence = "`tensor_fence(TensorFence::BeforeSynchronization)`";
            let problem = match missing {
                MissingStep::Completion => {
                    let wait = if access.kind == AccessKind::Load { "loads" } else { "stores" };
                    let fence = if *unfenced { String::new() } else { format!(" and {fence}") };
                    format!("the {name} at `{location}` can still run. Call `wait_for_tensor_{wait}`{fence} first")
                }
                MissingStep::Fence => {
                    format!(
                        "no fence orders it behind the {name} at `{location}`. Call {fence} with all threads of the \
                         warp first",
                    )
                }
                MissingStep::Join => {
                    format!(
                        "the arriving thread does not know that the others have passed the fence behind the {name} at \
                         `{location}`. Call `warp_barrier` between the fence and the arrival",
                    )
                }
            };

            return Err(self.error(role, statement, format!("{dependent}, but {problem}")));
        }

        Ok(())
    }

    /// Checks that a fence orders the accesses of a role behind each wait on which they can depend. A product can
    /// depend on all of them, because it also reads shared memory asynchronously.
    fn verify_waits(&self, role: usize) -> Result<(), Error> {
        let history = &self.roles[role];
        for (access, PendingWait { statement, barriers, elected, .. }) in history.early_accesses.values() {
            let depends = |barrier: &Barrier| {
                let arrives = |role: usize| self.roles[role].arrivals.contains(barrier);
                let commits = |role: usize| self.roles[role].commits.contains(barrier);
                let mut products = history.accesses.values().filter(|other| !other.access.kind.is_transfer());
                self.others(role).any(|other| arrives(other) || commits(other))
                    || arrives(role) && self.is_shared(role, *barrier, *access)
                    || commits(role) && products.any(|product| product.access.interferes(*access))
            };

            if !access.kind.is_transfer() || barriers.iter().any(depends) {
                let (name, location) = (access.kind.name(), statement.location());
                let wait = if matches!(barriers[..], [Barrier::Named(_), ..]) { "join" } else { "wait" };
                let place = if *elected && access.kind.is_transfer() {
                    "behind a `warp_barrier` that follows the wait".to_string()
                } else {
                    format!("directly behind the {wait}")
                };
                let message = format!(
                    "no fence orders this {name} behind the {wait} at `{location}`. Call \
                     `tensor_fence(TensorFence::AfterSynchronization)` with all threads of the warp {place}",
                );

                return Err(self.error(role, access.statement, message));
            }
        }

        Ok(())
    }

    /// Returns all other roles that use tensor memory, including the one that allocates and releases it.
    fn others(&self, role: usize) -> impl Iterator<Item = usize> {
        let is_owner = |role| self.allocation.as_ref().is_some_and(|allocation| allocation.role == role);
        let roles = self.roles.iter().enumerate();
        let users = roles.filter(move |(other, history)| !history.accesses.is_empty() || is_owner(*other));
        users.map(|(other, _)| other).filter(move |other| *other != role)
    }

    /// Returns whether a role has an access whose order with `access` matters.
    fn interferes(&self, role: usize, access: Access<'_>) -> bool {
        self.roles[role].accesses.values().any(|other| other.access.interferes(access))
    }

    /// Returns whether warps of a role that share rows meet at a barrier and the order of `access` with their accesses
    /// matters.
    fn is_shared(&self, role: usize, barrier: Barrier, access: Access<'_>) -> bool {
        // Warps share rows if they have the same position in different warpgroups, so four consecutive ones never do.
        // Only one warp of each role takes part in a paired barrier.
        let is_paired = matches!(barrier, Barrier::Named(index) if self.program.barriers()[index as usize].is_paired());
        let warps = self.program.assignments().roles()[role].warps().len();
        warps > WARPGROUP_WARPS as usize && !is_paired && self.interferes(role, access)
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

    /// Whether an enclosing branch separates the threads of a warp, so that only some of them get here.
    narrow: bool,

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
                let narrow = self.narrow;
                self.narrow |= !self.facts.uniform_branches.contains(&statement.identifier());

                let mut states = Vec::new();
                for (region, guard) in [(accepted, Some(*predicate)), (rejected, complement(*predicate))] {
                    let guards = guards.iter().copied().chain(guard).collect::<Vec<_>>();
                    let mut state = state.clone();
                    if let Some(guard) = guard {
                        state.assume(guard);
                    }

                    states.extend(self.verify_region(region, &guards, state)?);
                }

                self.narrow = narrow;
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
        self.verify_synchronization(statement, instruction, guards, state);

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

    /// Records the arrivals of an instruction that no fence orders behind earlier accesses, and updates the facts about
    /// fences.
    fn verify_synchronization(
        &mut self,
        statement: &'o Statement,
        instruction: &'o Instruction,
        guards: &[Operand],
        state: &mut State<'o>,
    ) {
        if matches!(instruction.operation(), Operation::Warp(WarpOperation::Barrier)) {
            state.join();
        }

        let Some((part, barriers)) = Synchronization::new(instruction) else { return };
        let (arrives, unfenced) = match part {
            Synchronization::Arrive { unfenced } => (true, unfenced),
            Synchronization::Join => (true, false),
            Synchronization::Commit | Synchronization::Wait => (false, false),
        };

        if arrives {
            self.history.arrivals.extend(&barriers);

            let running = state.loads.iter().chain(&state.stores).map(|entry| (entry, MissingStep::Completion));
            let finished = state.finished.iter().filter_map(|entry| match entry.1.fenced {
                _ if unfenced => None,
                false => Some((entry, MissingStep::Fence)),
                true => self.narrow.then_some((entry, MissingStep::Join)),
            });

            for ((key, PendingAccess { access, .. }), missing) in running.chain(finished) {
                let barriers = barriers.clone();
                let arrival = EarlyArrival { statement, barriers, unfenced, access: *access, missing };
                self.history.early_arrivals.entry((statement.identifier(), *key)).or_insert(arrival);
            }
        }

        match part {
            Synchronization::Arrive { .. } => {}
            Synchronization::Commit => self.history.commits.extend(&barriers),
            Synchronization::Wait | Synchronization::Join => {
                if part == Synchronization::Join {
                    state.join();
                }

                self.history.waits.extend(&barriers);
                let (guards, elected) = (guards.to_vec(), self.narrow);
                let wait = PendingWait { statement, barriers, guards, fenced: false, elected, announced: !elected };
                state.waits.insert(statement.identifier(), wait);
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
                merge_accesses(&mut state.finished, take(&mut state.loads));
            }
            TensorCoreOperation::WaitForStores => {
                self.history.complete(state.stores.keys(), &state.arrivals);
                merge_accesses(&mut state.finished, take(&mut state.stores));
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
            TensorCoreOperation::Fence(TensorFence::BeforeSynchronization) => {
                // All threads of a warp load and store together, so a fence of some of them does not cover an access.
                if !self.narrow {
                    state.finished.values_mut().for_each(|access| access.fenced = true);
                }
            }
            TensorCoreOperation::Fence(TensorFence::AfterSynchronization) => {
                // If the other threads do not know whether the wait is over, the fence only orders the products of the
                // thread that has waited. Behind a branch, the path without the fence restores the other waits.
                state.waits.retain(|_, wait| !wait.announced);
                state.waits.values_mut().for_each(|wait| wait.fenced = true);
            }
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

            let waits = state.waits.iter().filter(|(_, wait)| kind.is_transfer() || !wait.fenced);
            let waits = waits.map(|(identifier, wait)| {
                let is_previous = *identifier > statement.identifier();
                ((key, is_previous, Reverse(*identifier)), (access, wait.clone()))
            });
            self.history.early_accesses.extend(waits);

            let (guards, commits) = (guards.to_vec(), BTreeMap::new());
            result.insert(key, PendingAccess { access, guards, commits, fenced: false });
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
        /// Warps that load and store.
        Compute,

        /// Warp that allocates and multiplies.
        Matrix,

        /// Warp that does not use tensor memory.
        Copy,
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

        /// Barrier at which one thread of each compute warp arrives.
        loaded: TransactionBarrier<'k>,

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

        /// Issues a product from one thread and commits it.
        fn multiply_and_commit(self) {
            self.builder.when(self.builder.elect(), || {
                self.multiply(self.memory.columns(64..72));
                self.memory.commit(self.committed);
            });
        }

        /// Loads one of the columns that [`Self::multiply`] writes.
        fn load(self) {
            self.memory.columns::<f32>(0..64).load::<1>(0);
        }

        /// Stores to the column that [`Self::load`] reads.
        fn store(self) {
            self.memory.columns::<f32>(0..64).store(0, [self.builder.value(1.0)]);
        }

        /// Orders finished accesses before the next arrival.
        fn fence_before(self) {
            self.builder.tensor_fence(TensorFence::BeforeSynchronization);
        }

        /// Orders the next accesses behind the previous wait.
        fn fence_after(self) {
            self.builder.tensor_fence(TensorFence::AfterSynchronization);
        }
    }

    /// Part of the program of a role.
    type Step = fn(Kernel<'_>);

    /// Message for a load that nothing completes.
    const LOAD: &str =
        "nothing waits for this load before the columns are used again or released, so call `wait_for_tensor_loads`";

    /// Message for a store that nothing completes.
    const STORE: &str = "nothing waits for this store before the columns are used again or the role ends, so call \
                         `wait_for_tensor_stores`";

    /// Verifies a kernel in clusters of `blocks` blocks whose roles execute the three functions. Returns the message of
    /// the error with `<line>` in place of the lines of this file.
    fn verify_roles(
        [warps, blocks]: [u32; 2],
        compute: impl for<'k> FnOnce(Kernel<'k>),
        matrix: impl for<'k> FnOnce(Kernel<'k>),
        copy: impl for<'k> FnOnce(Kernel<'k>),
    ) -> Result<(), String> {
        let layout = WarpLayout::new()
            .with_role(0..warps, Role::Compute)
            .with_role(warps..warps + 1, Role::Matrix)
            .with_role(warps + 1..warps + 2, Role::Copy)
            .with_blocks_per_cluster(blocks);
        let program = Program::trace(&KernelSignature::new("test"), &layout, |builder| {
            let layout = SharedMatrixLayout::new(MatrixOrder::Outer, CudaTensorMapSwizzle::Bytes128, 64, 16);
            let kernel = Kernel {
                builder,
                memory: builder.tensor_memory(TensorCoreGroup::Block),
                start: builder.named_barrier([Role::Compute, Role::Matrix]),
                end: builder.named_barrier([Role::Compute, Role::Matrix]),
                loaded: builder.transaction_barrier(warps).assume_ordered(),
                committed: builder.transaction_barrier(1).assume_ordered(),
                separate: builder.transaction_barriers(1).assume_ordered(),
                right: SharedMatrix::new(builder.shared(1_024, 1_024), layout),
            };
            builder.initialize_transaction_barriers();
            builder.on(Role::Compute, || compute(kernel));
            builder.on(Role::Matrix, || matrix(kernel));
            builder.on(Role::Copy, || copy(kernel));
            Ok(())
        });

        match program.unwrap().verify(Target::Sm100a) {
            Ok(_) => Ok(()),
            Err(Error::InvalidInstruction { message, .. }) => {
                let parts = message.split('`').map(|part| if part.starts_with(file!()) { "<line>" } else { part });
                Err(parts.collect::<Vec<_>>().join("`"))
            }
            Err(error) => Err(error.to_string()),
        }
    }

    /// Verifies a kernel whose roles execute `compute` and `matrix`.
    fn verify(compute: impl for<'k> FnOnce(Kernel<'k>), matrix: impl for<'k> FnOnce(Kernel<'k>)) -> Result<(), String> {
        verify_roles([4, 1], compute, matrix, |_| {})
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
        kernel.fence_after();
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
                    kernel.fence_after();
                    let [value] = kernel.memory.columns::<f32>(0..64).load::<1>(3);
                    left.store(0, [value.reinterpret()]);
                    k.wait_for_tensor_loads();
                    k.wait_for_tensor_stores();
                    kernel.fence_before();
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
            kernel.fence_after();
            k.repeat(k.value(0u32), |iteration, index| {
                k.wait_for_tensor_loads();
                kernel.memory.columns::<f32>(0..64).load::<1>(0);
                iteration.exit_when(index.equal(3u32), index);
                index + 1u32
            });
            if completes {
                k.wait_for_tensor_loads();
            }
            kernel.fence_before();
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
        let load = |kernel: Kernel<'_>| {
            kernel.fence_after();
            kernel.load();
            kernel.builder.wait_for_tensor_loads();
        };
        assert_eq!(
            verify_matrix(|kernel| {
                hold(kernel, |kernel| {
                    kernel.multiply_and_commit();
                    let _ = kernel.committed.wait(Cursor::new(kernel.builder));
                    load(kernel);
                });
            }),
            Ok(()),
        );
        assert_eq!(
            verify_matrix(|kernel| {
                hold(kernel, |kernel| {
                    kernel.multiply_and_commit();
                    load(kernel);
                });
            }),
            error(commit),
        );
        assert_eq!(
            verify_matrix(|kernel| {
                kernel.memory.allocate();
                idle(kernel);
                kernel.multiply_and_commit();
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

    #[test]
    fn test_verify_tensor_memory_arrivals() {
        let dependent = "role `Matrix` relies on this arrival and uses tensor memory";
        let fence = "`tensor_fence(TensorFence::BeforeSynchronization)`";
        let running = format!(
            "{dependent}, but the load at `<line>` can still run. Call `wait_for_tensor_loads` and {fence} first",
        );
        let unfenced = |access: &str| {
            error(&format!(
                "{dependent}, but no fence orders it behind the {access} at `<line>`. Call {fence} with all threads of \
                 the warp first",
            ))
        };
        let unjoined = format!(
            "{dependent}, but the arriving thread does not know that the others have passed the fence behind the load \
             at `<line>`. Call `warp_barrier` between the fence and the arrival",
        );

        // Another role relies on the wait and the fence in this order, and one thread cannot call it for its warp.
        let load: Step = |kernel| kernel.load();
        let store: Step = |kernel| kernel.store();
        let fence: Step = |kernel| kernel.fence_before();
        let join: Step = |kernel| kernel.builder.warp_barrier();
        let narrow_fence: Step = |kernel| kernel.builder.when(kernel.builder.elect(), || kernel.fence_before());
        let finish: Step = |kernel| {
            kernel.builder.wait_for_tensor_loads();
            kernel.builder.wait_for_tensor_stores();
        };
        let warp_fence: Step = |kernel| {
            let is_first = kernel.builder.special(SpecialRegister::WarpIndex).equal(0);
            kernel.builder.when(is_first, || kernel.fence_before());
        };
        let block_load: Step = |kernel| {
            let is_first = kernel.builder.special(SpecialRegister::ClusterBlockRank).equal(0);
            kernel.builder.when(is_first, || {
                kernel.load();
                kernel.builder.wait_for_tensor_loads();
                kernel.fence_before();
            });
        };
        for (steps, expected) in [
            (&[load, store, finish, fence][..], Ok(())),
            (&[block_load], Ok(())),
            (&[load, finish], unfenced("load")),
            (&[store, finish], unfenced("store")),
            (&[load, fence, finish], unfenced("load")),
            (&[load, finish, narrow_fence], unfenced("load")),
            (&[load, finish, warp_fence], unfenced("load")),
        ] {
            let result = verify_compute(|kernel| {
                kernel.start.join();
                kernel.fence_after();
                steps.iter().for_each(|step| step(kernel));
                kernel.end.arrive();
            });
            assert_eq!(result, expected);
        }

        // An elected thread also has to know that the others have passed the fence, for example from a barrier of the
        // role. An arrival without the fence excuses no later one.
        let arrive: Step = |kernel| kernel.builder.when(kernel.builder.elect(), || kernel.loaded.arrive());
        let join_role: Step = |kernel| kernel.builder.named_barrier([Role::Compute]).join();
        let arrive_unfenced: Step =
            |kernel| kernel.builder.when(kernel.builder.elect(), || kernel.loaded.arrive_unfenced());
        for (steps, expected) in [
            (&[load, finish, fence, join, arrive][..], Ok(())),
            (&[load, finish, fence, join_role, arrive], Ok(())),
            (&[load, arrive, finish, fence], Err(running)),
            (&[load, finish, fence, arrive], Err(unjoined.clone())),
            (&[load, finish, join, fence, arrive], Err(unjoined)),
            (&[load, finish, arrive_unfenced, fence], Ok(())),
            (&[load, finish, arrive_unfenced], unfenced("load")),
        ] {
            let result = verify(
                |kernel| {
                    kernel.start.join();
                    kernel.fence_after();
                    steps.iter().for_each(|step| step(kernel));
                    kernel.end.arrive();
                },
                |kernel| hold(kernel, |kernel| _ = kernel.loaded.wait(Cursor::new(kernel.builder))),
            );
            assert_eq!(result, expected);
        }

        // An arrival without the fence can precede the end of a load only if nobody behind it changes the columns.
        let announce = |steps: &[Step], multiplies: bool| {
            verify(
                |kernel| {
                    kernel.start.join();
                    kernel.fence_after();
                    steps.iter().for_each(|step| step(kernel));
                    kernel.end.arrive();
                },
                |kernel| {
                    hold(kernel, |kernel| {
                        let _ = kernel.loaded.wait(Cursor::new(kernel.builder));
                        if multiplies {
                            kernel.fence_after();
                            kernel.multiply_and_commit();
                            let _ = kernel.committed.wait(Cursor::new(kernel.builder));
                        }
                    });
                },
            )
        };
        assert_eq!(announce(&[load, finish, arrive_unfenced, fence], true), Ok(()));
        assert_eq!(announce(&[load, finish, arrive, fence], true), unfenced("load"));
        assert_eq!(announce(&[load, arrive_unfenced, finish, fence], false), Ok(()));
        assert_eq!(
            announce(&[load, arrive_unfenced, finish, fence], true),
            Err(format!("{dependent}, but the load at `<line>` can still run. Call `wait_for_tensor_loads` first")),
        );

        // The arrival at the start of an iteration follows the load at the end of the previous one.
        let repeat = |fenced: bool| {
            verify(
                |kernel| {
                    let k = kernel.builder;
                    kernel.start.join();
                    kernel.fence_after();
                    k.repeat(k.value(0u32), |iteration, index| {
                        k.warp_barrier();
                        arrive(kernel);
                        kernel.load();
                        k.wait_for_tensor_loads();
                        if fenced {
                            kernel.fence_before();
                        }
                        iteration.exit_when(index.equal(3u32), index);
                        index + 1u32
                    });
                    kernel.fence_before();
                    kernel.end.arrive();
                },
                |kernel| hold(kernel, |kernel| _ = kernel.loaded.wait(Cursor::new(kernel.builder))),
            )
        };
        assert_eq!(repeat(true), Ok(()));
        assert_eq!(repeat(false), unfenced("load"));

        // Nobody can use the columns behind the barrier of the cluster, at which all roles meet, without the fence.
        let cross = |fenced: bool| {
            verify_roles(
                [4, 2],
                |kernel| {
                    kernel.start.join();
                    kernel.fence_after();
                    kernel.load();
                    kernel.builder.wait_for_tensor_loads();
                    if fenced {
                        kernel.fence_before();
                    }
                    kernel.builder.arrive_at_cluster_barrier();
                    kernel.fence_before();
                    kernel.end.arrive();
                },
                |kernel| hold(kernel, |_| {}),
                |_| {},
            )
        };
        assert_eq!(cross(true), Ok(()));
        assert_eq!(cross(false), unfenced("load"));
    }

    #[test]
    fn test_verify_tensor_memory_waits() {
        let unordered = |access: &str, wait: &str| {
            error(&format!(
                "no fence orders this {access} behind the {wait} at `<line>`. Call \
                 `tensor_fence(TensorFence::AfterSynchronization)` with all threads of the warp directly behind the \
                 {wait}",
            ))
        };

        // Loads depend on the arrivals and commits of every role that uses tensor memory, but not on those of others.
        let load = |kernel: Kernel<'_>| {
            kernel.load();
            kernel.builder.wait_for_tensor_loads();
            kernel.fence_before();
            kernel.end.join();
        };
        assert_eq!(
            verify_compute(|kernel| {
                kernel.start.join();
                load(kernel);
            }),
            unordered("load", "join"),
        );
        assert_eq!(
            verify(
                |kernel| {
                    kernel.start.join();
                    kernel.fence_after();
                    let _ = kernel.committed.wait(Cursor::new(kernel.builder));
                    load(kernel);
                },
                |kernel| hold(kernel, Kernel::multiply_and_commit),
            ),
            unordered("load", "wait"),
        );
        assert_eq!(
            verify_matrix(|kernel| {
                hold(kernel, |kernel| {
                    kernel.multiply_and_commit();
                    let _ = kernel.committed.wait(Cursor::new(kernel.builder));
                    kernel.load();
                    kernel.builder.wait_for_tensor_loads();
                });
            }),
            unordered("load", "wait"),
        );

        // If one thread waits for its warp, the others only know that the wait is over behind a join. Their fence has
        // to follow it, and that of the waiting thread does not order their loads.
        let fence: Step = |kernel| kernel.fence_after();
        let join: Step = |kernel| kernel.builder.warp_barrier();
        let join_role: Step = |kernel| kernel.builder.named_barrier([Role::Compute]).join();
        let join_first: Step = |kernel| {
            let is_first = kernel.builder.special(SpecialRegister::WarpIndex).equal(0);
            kernel.builder.when(is_first, || kernel.builder.warp_barrier());
        };
        let unannounced = error(
            "no fence orders this load behind the wait at `<line>`. Call \
             `tensor_fence(TensorFence::AfterSynchronization)` with all threads of the warp behind a `warp_barrier` \
             that follows the wait",
        );
        for (elected_steps, steps, expected) in [
            (&[][..], &[join, fence][..], Ok(())),
            (&[], &[join_role, fence], Ok(())),
            (&[], &[fence], unannounced.clone()),
            (&[], &[fence, join], unannounced.clone()),
            (&[], &[join_first, fence], unannounced.clone()),
            (&[fence], &[join], unannounced),
        ] {
            let result = verify(
                |kernel| {
                    let k = kernel.builder;
                    kernel.start.join();
                    kernel.fence_after();
                    k.when(k.elect(), || {
                        let _ = kernel.committed.wait(Cursor::new(k));
                        elected_steps.iter().for_each(|step: &Step| step(kernel));
                    });
                    steps.iter().for_each(|step| step(kernel));
                    load(kernel);
                },
                |kernel| hold(kernel, Kernel::multiply_and_commit),
            );
            assert_eq!(result, expected);
        }

        let copy = |kernel: Kernel<'_>| kernel.builder.when(kernel.builder.elect(), || kernel.separate.at(0).arrive());
        assert_eq!(
            verify_roles(
                [4, 1],
                |kernel| {
                    kernel.start.join();
                    kernel.fence_after();
                    let _ = kernel.separate.at(0).wait(Cursor::new(kernel.builder));
                    load(kernel);
                },
                |kernel| hold(kernel, |_| {}),
                copy,
            ),
            Ok(()),
        );

        // A product also reads shared memory, so it needs the fence behind every wait. One thread can call it in the
        // branch of the product, but not in an earlier one.
        let multiply = |prepare: Step, prepare_thread: Step| {
            verify_roles(
                [4, 1],
                idle,
                |kernel| {
                    hold(kernel, |kernel| {
                        let k = kernel.builder;
                        let _ = kernel.separate.at(0).wait(Cursor::new(k));
                        prepare(kernel);
                        k.when(k.elect(), || {
                            prepare_thread(kernel);
                            kernel.multiply(kernel.memory.columns(64..72));
                            kernel.memory.commit(kernel.committed);
                        });
                        let _ = kernel.committed.wait(Cursor::new(k));
                    });
                },
                copy,
            )
        };
        assert_eq!(multiply(|_| {}, |_| {}), unordered("product", "wait"));
        assert_eq!(multiply(|kernel| kernel.fence_after(), |_| {}), Ok(()));
        assert_eq!(multiply(|_| {}, |kernel| kernel.fence_after()), Ok(()));
        let fence_thread = |kernel: Kernel<'_>| kernel.builder.when(kernel.builder.elect(), || kernel.fence_after());
        assert_eq!(multiply(fence_thread, |_| {}), unordered("product", "wait"));

        // A fence in front of a loop does not order a product behind the wait of the previous iteration.
        assert_eq!(
            verify_matrix(|kernel| {
                hold(kernel, |kernel| {
                    let k = kernel.builder;
                    k.repeat((k.value(0u32), Cursor::new(k)), |iteration, (index, cursor)| {
                        kernel.multiply_and_commit();
                        let cursor = kernel.committed.wait(cursor);
                        iteration.exit_when(index.equal(3u32), (index, cursor));
                        (index + 1u32, cursor)
                    });
                });
            }),
            unordered("product", "wait"),
        );

        // All roles also wait for the initialization of the transaction barriers.
        assert_eq!(
            verify_matrix(|kernel| {
                kernel.memory.allocate();
                kernel.multiply_and_commit();
                let _ = kernel.committed.wait(Cursor::new(kernel.builder));
                idle(kernel);
                kernel.memory.release();
            }),
            unordered("product", "join"),
        );
    }

    #[test]
    fn test_verify_tensor_memory_warps() {
        // Warps at the same position in different warpgroups share rows, so they need both fences if they use the same
        // columns in turn.
        let exchange = |warps: u32, fences: [bool; 2], first: u32, paired: bool| {
            let compute = |kernel: Kernel<'_>| {
                let k = kernel.builder;
                let barrier = match paired {
                    true => k.paired_barriers([Role::Compute]).round(0),
                    false => k.named_barrier([Role::Compute]),
                };
                kernel.start.join();
                kernel.fence_after();
                kernel.load();
                k.wait_for_tensor_loads();
                if fences[0] {
                    kernel.fence_before();
                }
                barrier.join();
                if fences[1] {
                    kernel.fence_after();
                }
                kernel.memory.columns::<f32>(first..first + 64).store(0, [k.value(1.0)]);
                k.wait_for_tensor_stores();
                kernel.fence_before();
                kernel.end.arrive();
            };
            verify_roles([warps, 1], compute, |kernel| hold(kernel, |_| {}), |_| {})
        };
        assert_eq!(exchange(8, [true; 2], 0, false), Ok(()));
        assert_eq!(
            exchange(8, [false, true], 0, false),
            error(
                "other warps of the role rely on this arrival and use the same columns, but no fence orders it behind \
                 the load at `<line>`. Call `tensor_fence(TensorFence::BeforeSynchronization)` with all threads of the \
                 warp first",
            ),
        );
        assert_eq!(
            exchange(8, [true, false], 0, false),
            error(
                "no fence orders this store behind the join at `<line>`. Call \
                 `tensor_fence(TensorFence::AfterSynchronization)` with all threads of the warp directly behind the \
                 join",
            ),
        );

        // Loads from other columns need no order, and neither do warps that never meet or never share rows.
        assert_eq!(exchange(8, [false, true], 64, false), Ok(()));
        assert_eq!(exchange(8, [false; 2], 0, true), Ok(()));
        assert_eq!(exchange(4, [false; 2], 0, false), Ok(()));
    }
}
