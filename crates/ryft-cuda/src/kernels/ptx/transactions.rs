//! Checks of transaction barriers, asynchronous copies and clusters.
//!
//! The checks walk once through the program of each warp in each block of a cluster. Such a walk knows constants, the
//! index of the warp, the rank of its block, which predicates hold in a single thread and which allocations pointers
//! name. It follows only the known side of a branch and otherwise both, and it stops where the warp leaves a loop or
//! ends the kernel. For every loop it counts the waits, arrivals and bytes of one iteration. If copies or stores are
//! unfinished at the end of an iteration, then it follows the loop once more to see what they meet in the next one.
//!
//! [`TransactionBarrier`](super::TransactionBarrier), [`TensorTiles`](super::TensorTiles) and
//! [`TensorMemory`](super::TensorMemory) list the rules, what the checks cannot see and what they reject needlessly.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::mem::{replace, take};
use std::panic::Location;

use crate::kernels::ptx::errors::Error;
use crate::kernels::ptx::instructions::arithmetic::ArithmeticOperation;
use crate::kernels::ptx::instructions::bits::BitOperation;
use crate::kernels::ptx::instructions::comparisons::{ComparisonOperation, Relation};
use crate::kernels::ptx::instructions::conversions::ConversionOperation;
use crate::kernels::ptx::instructions::memory::MemoryOperation;
use crate::kernels::ptx::instructions::registers::SpecialRegister;
use crate::kernels::ptx::instructions::synchronization::SynchronizationOperation;
use crate::kernels::ptx::instructions::tensor_cores::TensorCoreGroup;
use crate::kernels::ptx::instructions::transaction_barriers::TransactionBarrierOperation;
use crate::kernels::ptx::instructions::warps::WarpOperation;
use crate::kernels::ptx::instructions::{
    AddressBase, Effect, InputKind, Instruction, Operand, Operation, Register, Symbol,
};
use crate::kernels::ptx::programs::{Program, Region, Statement, StatementKind};
use crate::kernels::ptx::roles::WARP_THREADS;
use crate::kernels::ptx::types::{AddressSpace, ElementType, RegisterClass};

/// Largest number of arrivals or bytes that one generation of a transaction barrier can expect.
pub(crate) const MAXIMUM_TRANSACTION_COUNT: u32 = (1 << 20) - 1;

/// Blocks whose copy of a transaction barrier an instruction names.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum BarrierBlocks {
    /// The executing block.
    Own,

    /// The block whose rank is an input.
    Rank,

    /// The blocks whose bits are set in an input.
    Mask,

    /// All blocks of the cluster.
    All,
}

/// Transaction barrier that an instruction uses, with the position of its operands.
///
/// The operands are a memory operand, the slot among the barriers of the declaration and, depending on the blocks, a
/// rank or a mask. Only the memory operand and the mask appear in the PTX. The others are for the checks.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct BarrierReference {
    /// Position of the declaration in the order of creation.
    index: u32,

    /// Position of the memory operand among the inputs of the instruction.
    position: usize,

    /// Blocks whose barriers the instruction names.
    blocks: BarrierBlocks,
}

impl BarrierReference {
    /// Creates a reference whose operands start at `position`.
    pub(crate) const fn new(index: u32, position: usize, blocks: BarrierBlocks) -> Self {
        Self { index, position, blocks }
    }

    /// Returns the position of the declaration in the order of creation.
    pub(super) const fn index(self) -> u32 {
        self.index
    }

    /// Returns the slot among the barriers of the declaration, or [`None`] if a device value selects it. `inputs` are
    /// the operands of the instruction.
    pub(super) fn slot(self, inputs: &[Operand]) -> Option<u64> {
        match inputs[self.position + 1] {
            Operand::Constant { bits, .. } => Some(bits),
            _ => None,
        }
    }

    /// Returns the blocks whose barriers the instruction names.
    pub(crate) const fn blocks(self) -> BarrierBlocks {
        self.blocks
    }

    /// Returns the address space of the memory operand.
    pub(crate) const fn space(self) -> AddressSpace {
        match self.blocks {
            BarrierBlocks::Rank => AddressSpace::ClusterShared,
            BarrierBlocks::Own | BarrierBlocks::Mask | BarrierBlocks::All => AddressSpace::Shared,
        }
    }

    /// Returns the form of the operands.
    pub(super) fn inputs(self) -> Vec<InputKind> {
        let value = InputKind::Value(RegisterClass::Bits32);
        let blocks = match self.blocks {
            BarrierBlocks::Own | BarrierBlocks::All => None,
            BarrierBlocks::Rank => Some(value),
            BarrierBlocks::Mask => Some(InputKind::Register(RegisterClass::Bits16)),
        };

        [InputKind::Memory(self.space()), value].into_iter().chain(blocks).collect()
    }
}

/// Interaction of an instruction with transaction barriers, asynchronous hardware or a cluster.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum TransactionEffect {
    /// Contributes one arrival of each executing thread to a generation.
    Arrive {
        /// Barrier that receives the arrival.
        barrier: BarrierReference,

        /// Additional bytes for which the generation waits.
        bytes: u32,
    },

    /// Contributes the bytes of an asynchronous copy to a generation.
    Complete {
        /// Barrier that receives the bytes.
        barrier: BarrierReference,

        /// Number of bytes.
        bytes: u32,
    },

    /// Tests whether the generation with the parity in the operand behind those of the barrier has completed.
    TryWait(BarrierReference),

    /// Reads shared memory asynchronously, as bulk copies and tensor cores do.
    ReadShared {
        /// Position of the memory operand.
        input: usize,

        /// Number of bytes.
        bytes: u32,

        /// Whether the read belongs to the open bulk group of the thread.
        grouped: bool,
    },

    /// Writes shared memory asynchronously.
    WriteShared {
        /// Position of the memory operand.
        input: usize,

        /// Number of bytes.
        bytes: u32,
    },

    /// Orders ordinary accesses before asynchronous ones.
    ProxyFence,

    /// Closes the open bulk group.
    CommitGroup,

    /// Waits until at most this many bulk groups are unfinished.
    WaitForGroups(u32),

    /// Controls the tensor cores of all blocks in a group from one thread of one of them.
    ControlTensorCores(TensorCoreGroup),

    /// Changes the ownership of tensor memory with one warp in every block of a group.
    ManageTensorMemory(TensorCoreGroup),
}

/// How a program selects one of several barriers that it declared together.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum BarrierSelection {
    /// Successive generations use the barriers in turn.
    Rotating,

    /// Each barrier has its own generations.
    Separate,
}

/// Transaction barriers that a program declared together.
#[derive(Clone, Debug)]
pub(super) struct TransactionBarrierDeclaration {
    /// Number of barriers.
    slots: u32,

    /// Number of arrivals that complete a generation.
    arrivals: u32,

    /// Offset of the first barrier in shared memory.
    offset: u32,

    /// Barriers at which consumers release a generation.
    releases: Vec<u32>,

    /// Whether the author promises that no generation is overtaken.
    ordered: bool,

    /// How the program selects a barrier, or [`None`] if it has not done so.
    selection: Option<BarrierSelection>,

    /// Rust call that declared the barriers.
    location: &'static Location<'static>,
}

impl TransactionBarrierDeclaration {
    /// Creates an error about the barriers.
    fn error(&self, message: String) -> Error {
        let instruction = "transaction_barrier".to_string();
        Error::InvalidInstruction { instruction, role: None, location: self.location, message }
    }
}

/// Transaction barriers and allocations in the shared memory of a block.
#[derive(Clone, Debug, Default)]
pub(super) struct SharedObjects {
    /// Transaction barriers in the order of creation.
    barriers: Vec<TransactionBarrierDeclaration>,

    /// Offsets at which the allocations start and end, in increasing order.
    allocations: Vec<(u32, u32)>,

    /// Whether the program has initialized its barriers.
    initialized: bool,
}

impl SharedObjects {
    /// Records an allocation behind all others.
    pub(super) fn allocate(&mut self, offset: u32, bytes: u32) {
        self.allocations.push((offset, offset + bytes));
    }

    /// Declares barriers in the latest allocation and returns the index of the declaration. The error says that it
    /// comes too late.
    pub(super) fn declare(
        &mut self,
        slots: u32,
        arrivals: u32,
        location: &'static Location<'static>,
    ) -> Result<u32, String> {
        let offset = self.allocations.last().map_or(0, |(start, _)| *start);
        self.barriers.push(TransactionBarrierDeclaration {
            slots,
            arrivals,
            offset,
            releases: vec![],
            ordered: false,
            selection: None,
            location,
        });

        if self.initialized {
            return Err("the transaction barrier is declared behind `initialize_transaction_barriers`".to_string());
        }

        Ok(self.barriers.len() as u32 - 1)
    }

    /// Remembers that the program initializes its barriers, and returns the arrivals and the shared memory offset of
    /// each of them. The error says that it already did so.
    pub(super) fn initialize(&mut self) -> Result<Vec<(u32, u32)>, String> {
        if replace(&mut self.initialized, true) {
            return Err("the transaction barriers are initialized more than once".to_string());
        }

        let slots = |barrier: &TransactionBarrierDeclaration| {
            let (offset, arrivals) = (barrier.offset, barrier.arrivals);
            (0..barrier.slots).map(move |slot| (arrivals, offset + 8 * slot))
        };

        Ok(self.barriers.iter().flat_map(slots).collect())
    }

    /// Checks that the program can use its barriers.
    pub(super) fn validate_use(&self) -> Result<(), String> {
        if self.initialized {
            return Ok(());
        }

        Err("the transaction barrier is used before `initialize_transaction_barriers`".to_string())
    }

    /// Declares that consumers of the declaration `barrier` arrive at the declaration `release`. The error says that
    /// both are the same.
    pub(super) fn declare_release(&mut self, barrier: u32, release: u32) -> Result<(), String> {
        if barrier == release {
            return Err("a transaction barrier cannot be its own release".to_string());
        }

        self.barriers[barrier as usize].releases.push(release);
        Ok(())
    }

    /// Remembers the promise that no generation is overtaken.
    pub(super) fn assume_ordered(&mut self, barrier: u32) {
        self.barriers[barrier as usize].ordered = true;
    }

    /// Remembers how the program selects a barrier. The error describes a conflict with an earlier selection.
    pub(super) fn select(&mut self, barrier: u32, selection: BarrierSelection) -> Result<(), String> {
        let declaration = &mut self.barriers[barrier as usize];
        if declaration.slots > 1 && *declaration.selection.get_or_insert(selection) != selection {
            return Err("the same transaction barriers are used both in turn and separately".to_string());
        }

        Ok(())
    }

    /// Returns whether consumers arrive at a declaration to release generations of another one.
    fn is_release(&self, barrier: u32) -> bool {
        self.barriers.iter().any(|other| other.releases.contains(&barrier))
    }

    /// Returns the barrier of the declaration `release` that releases generations of `element`.
    fn release(&self, release: u32, element: Element) -> Element {
        let separate = self.barriers[release as usize].selection == Some(BarrierSelection::Separate);
        Element { declaration: release, index: if separate { element.index } else { 0 } }
    }

    /// Returns the index of the allocation that contains the byte at `offset`.
    fn allocation(&self, offset: u64) -> Option<u32> {
        let index = self.allocations.partition_point(|(start, _)| u64::from(*start) <= offset).checked_sub(1)?;
        (offset < u64::from(self.allocations[index].1)).then_some(index as u32)
    }
}

/// Checks the transactions of a program. `uniform_branches` contains the statements with branches on which all threads
/// of a warp agree.
pub(super) fn verify_transactions(program: &Program, uniform_branches: &HashSet<u32>) -> Result<(), Error> {
    if !contains_transactions(program.body()) {
        return Ok(());
    }

    let mut report = Report::default();
    for rank in 0..program.assignments().blocks_per_cluster() {
        for (role, assignment) in program.assignments().roles().iter().enumerate() {
            for warp in assignment.warps() {
                let member = Member { rank, warp };
                let mut evaluation = Evaluation { program, member, role, facts: HashMap::new(), exits: HashMap::new() };
                evaluation.evaluate_region(program.body());
                let Evaluation { facts, .. } = evaluation;

                let mut walk = Walk {
                    program,
                    uniform_branches,
                    report: &mut report,
                    member,
                    role,
                    companions: program.assignments().threads() / WARP_THREADS,
                    facts,
                    initial: HashMap::new(),
                    conditional: false,
                    selection: Selection::All,
                    missing: false,
                    loops: vec![],
                    uses: Uses::new(),
                    progress: Progress::default(),
                };

                walk.verify()?;
            }
        }
    }

    report.verify(program)
}

/// Returns whether a region contains an instruction with a [`TransactionEffect`].
fn contains_transactions(region: &Region) -> bool {
    region.statements().iter().any(|statement| match statement.kind() {
        StatementKind::Instruction(instruction) => instruction
            .operation()
            .family()
            .effects()
            .iter()
            .any(|effect| matches!(effect, Effect::Transaction(_))),
        kind => kind.regions().into_iter().any(contains_transactions),
    })
}

/// Warp of a block in the cluster.
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct Member {
    /// Rank of the block.
    rank: u32,

    /// Index of the warp in the block.
    warp: u32,
}

/// What a walk knows about a register. Registers without a fact are unknown.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum Fact {
    /// The register holds this number in all threads.
    Number(u64),

    /// The register holds this number plus the index of the thread in its warp.
    Thread(u64),

    /// The register holds a number between these two, which can depend on the thread.
    Range(u64, u64),

    /// The register holds an address in shared memory.
    Shared {
        /// Smallest offset in shared memory that the address can have.
        offset: u64,

        /// Largest distance of the address from this offset, or [`None`] if it is unknown.
        distance: Option<u64>,
    },

    /// The register holds an address in the shared memory of the block with this rank.
    Block(u64),

    /// The predicate holds in at most one thread.
    Single,
}

impl Fact {
    /// Returns the number that all threads agree on.
    const fn number(self) -> Option<u64> {
        match self {
            Self::Number(value) => Some(value),
            Self::Thread(_) | Self::Range(..) | Self::Shared { .. } | Self::Block(_) | Self::Single => None,
        }
    }

    /// Returns the smallest and the largest number that a thread can hold.
    const fn range(self) -> Option<(u64, u64)> {
        match self {
            Self::Number(value) => Some((value, value)),
            Self::Thread(start) => Some((start, start + WARP_THREADS as u64 - 1)),
            Self::Range(first, last) => Some((first, last)),
            Self::Shared { .. } | Self::Block(_) | Self::Single => None,
        }
    }
}

/// Returns what is known about the only output of an instruction for one warp.
fn evaluate(instruction: &Instruction, inputs: &[Option<Fact>], member: Member, blocks: u32) -> Option<Fact> {
    let number = |index: usize| inputs[index].and_then(Fact::number);
    let combine = |function: fn(u64, u64) -> u64| {
        let mask = match instruction.outputs()[0].class() {
            RegisterClass::Bits64 => u64::MAX,
            _ => u64::from(u32::MAX),
        };

        Some(Fact::Number(function(number(0)?, number(1)?) & mask))
    };

    match instruction.operation() {
        Operation::Arithmetic(ArithmeticOperation::Add(r#type, _)) if r#type.is_integer() => {
            match (inputs[0], inputs[1]) {
                (Some(Fact::Shared { offset, distance }), other) | (other, Some(Fact::Shared { offset, distance })) => {
                    let range = other.and_then(Fact::range);
                    let offset = (offset + range.map_or(0, |(first, _)| first)) & u64::from(u32::MAX);
                    let distance = distance.zip(range).map(|(distance, (first, last))| distance + last - first);
                    Some(Fact::Shared { offset, distance })
                }
                (Some(Fact::Block(rank)), _) | (_, Some(Fact::Block(rank))) => Some(Fact::Block(rank)),
                (Some(Fact::Thread(start)), Some(Fact::Number(value)))
                | (Some(Fact::Number(value)), Some(Fact::Thread(start))) => {
                    // The sum must not wrap around in any thread.
                    let start = start.checked_add(value)?;
                    let fits = start + u64::from(WARP_THREADS) - 1 <= u64::from(u32::MAX);
                    fits.then_some(Fact::Thread(start))
                }
                (Some(Fact::Number(_)), Some(Fact::Number(_))) => combine(u64::wrapping_add),
                (first, second) => {
                    let ((first, last), (other_first, other_last)) = (first?.range()?, second?.range()?);
                    let last = last + other_last;
                    (last <= u64::from(u32::MAX)).then_some(Fact::Range(first + other_first, last))
                }
            }
        }
        Operation::Arithmetic(ArithmeticOperation::Subtract(r#type, _)) if r#type.is_integer() => {
            match (inputs[0], number(1)) {
                (Some(Fact::Thread(start)), Some(value)) => start.checked_sub(value).map(Fact::Thread),
                _ => combine(u64::wrapping_sub),
            }
        }
        Operation::Arithmetic(ArithmeticOperation::Multiply(r#type, _)) if r#type.is_integer() => {
            combine(u64::wrapping_mul).or_else(|| scale(inputs[0]?, number(1)?))
        }
        Operation::Arithmetic(ArithmeticOperation::MultiplyWide(ElementType::U32)) => combine(u64::wrapping_mul),
        Operation::Arithmetic(ArithmeticOperation::Divide(ElementType::U32)) => divide(inputs[0]?, number(1)?, false),
        Operation::Arithmetic(ArithmeticOperation::Remainder(ElementType::U32)) => divide(inputs[0]?, number(1)?, true),
        Operation::Bit(BitOperation::And(RegisterClass::Predicate)) => match (inputs[0], inputs[1]) {
            (Some(Fact::Number(0)), _) | (_, Some(Fact::Number(0))) => Some(Fact::Number(0)),
            (Some(Fact::Single), _) | (_, Some(Fact::Single)) => Some(Fact::Single),
            _ => combine(|left, right| left & right),
        },
        Operation::Bit(BitOperation::And(_)) => match (inputs[0], number(1)) {
            (Some(value @ Fact::Thread(_)), Some(mask)) if (mask + 1).is_power_of_two() => {
                divide(value, mask + 1, true)
            }
            _ => combine(|left, right| left & right),
        },
        Operation::Bit(BitOperation::Or(_)) => combine(|left, right| left | right),
        Operation::Bit(BitOperation::Xor(_)) => combine(|left, right| left ^ right),
        Operation::Bit(BitOperation::Not(RegisterClass::Predicate)) => Some(Fact::Number(1 - number(0)?)),
        Operation::Bit(BitOperation::ShiftLeft(RegisterClass::Bits32)) => {
            combine(|left, right| left.checked_shl(right as u32).unwrap_or(0))
                .or_else(|| scale(inputs[0]?, 1u64.checked_shl(number(1)? as u32)?))
        }
        Operation::Bit(BitOperation::ShiftRight(ElementType::U32)) => {
            divide(inputs[0]?, 1u64.checked_shl(number(1)? as u32)?, false)
        }
        Operation::Comparison(ComparisonOperation::Compare(relation, ElementType::U32)) => {
            let right = number(1)?;
            let holds = |left: u64| match relation {
                Relation::Equal => left == right,
                Relation::NotEqual => left != right,
                Relation::LessThan => left < right,
                Relation::LessThanOrEqual => left <= right,
                Relation::GreaterThan => left > right,
                Relation::GreaterThanOrEqual => left >= right,
            };

            match inputs[0]? {
                Fact::Number(left) => Some(Fact::Number(u64::from(holds(left)))),
                Fact::Thread(start) => {
                    match (start..start + u64::from(WARP_THREADS)).filter(|left| holds(*left)).count() as u32 {
                        0 => Some(Fact::Number(0)),
                        1 => Some(Fact::Single),
                        WARP_THREADS => Some(Fact::Number(1)),
                        _ => None,
                    }
                }
                Fact::Range(..) | Fact::Shared { .. } | Fact::Block(_) | Fact::Single => None,
            }
        }
        Operation::Comparison(ComparisonOperation::Select(_)) => match number(2)? {
            0 => inputs[1],
            _ => inputs[0],
        },
        Operation::Conversion(ConversionOperation::Move(_)) => inputs[0],
        Operation::Memory(MemoryOperation::AddressOf(AddressSpace::Shared)) => {
            Some(Fact::Shared { offset: 0, distance: Some(0) })
        }
        Operation::Memory(MemoryOperation::ClusterAddress) => number(1).map(Fact::Block),
        Operation::Register(SpecialRegister::ThreadIndex) => Some(Fact::Thread(u64::from(member.warp * WARP_THREADS))),
        Operation::Register(SpecialRegister::WarpThreadIndex) => Some(Fact::Thread(0)),
        Operation::Register(SpecialRegister::WarpIndex) => Some(Fact::Number(u64::from(member.warp))),
        Operation::Register(SpecialRegister::ClusterBlockRank) => Some(Fact::Number(u64::from(member.rank))),
        Operation::Register(SpecialRegister::ClusterBlockCount) => Some(Fact::Number(u64::from(blocks))),
        Operation::Warp(WarpOperation::Elect) => Some(Fact::Single),
        _ => None,
    }
}

/// Returns the product of a number with a factor if it cannot wrap around in any thread.
fn scale(value: Fact, factor: u64) -> Option<Fact> {
    let (first, last) = value.range()?;
    let last = last.checked_mul(factor).filter(|last| *last <= u64::from(u32::MAX))?;
    Some(Fact::Range(first * factor, last))
}

/// Returns the quotient or remainder of a number if all threads of the warp agree on the quotient.
fn divide(value: Fact, divisor: u64, remainder: bool) -> Option<Fact> {
    let result = |value: u64| if remainder { value % divisor } else { value / divisor };
    match value {
        Fact::Number(value) if divisor > 0 => Some(Fact::Number(result(value))),
        Fact::Thread(start) if divisor > 0 && start / divisor == (start + u64::from(WARP_THREADS) - 1) / divisor => {
            Some(if remainder { Fact::Thread(result(start)) } else { Fact::Number(result(start)) })
        }
        _ => None,
    }
}

/// Derivation of facts about the registers of a program for one warp. A register has a single definition, so its fact
/// holds wherever the register has a value.
struct Evaluation<'o> {
    /// Program that defines the registers.
    program: &'o Program,

    /// Warp that the facts concern.
    member: Member,

    /// Position of the role of the warp.
    role: usize,

    /// Facts so far.
    facts: HashMap<Register, Fact>,

    /// Facts about the values that leave each loop, joined over its exits.
    exits: HashMap<u32, Vec<Option<Fact>>>,
}

impl Evaluation<'_> {
    /// Derives facts about the registers that a region defines.
    fn evaluate_region(&mut self, region: &Region) {
        for statement in region.statements() {
            match statement.kind() {
                StatementKind::Instruction(instruction) => {
                    let blocks = self.program.assignments().blocks_per_cluster();
                    let inputs = self.facts(instruction.inputs());
                    if let [output] = instruction.outputs() {
                        self.define(*output, evaluate(instruction, &inputs, self.member, blocks));
                    }
                }
                StatementKind::When { predicate, regions: [accepted, rejected], outputs } => {
                    // The walk also follows only the known side.
                    let results = match find_fact(&self.facts, *predicate).and_then(Fact::number) {
                        Some(value) => {
                            let region = if value == 0 { rejected } else { accepted };
                            self.evaluate_region(region);
                            self.facts(region.results())
                        }
                        None => {
                            self.evaluate_region(accepted);
                            self.evaluate_region(rejected);
                            self.join(&self.facts(accepted.results()), &self.facts(rejected.results()))
                        }
                    };

                    self.define_all(outputs, results);
                }
                StatementKind::Repeat { index, initial, state, body, outputs } => {
                    // Assume that the first iteration is typical until a later one contradicts. Facts only weaken, so
                    // this ends.
                    let mut current = self.facts(initial);
                    current = self.join(&current, &current);
                    loop {
                        self.exits.remove(index);
                        self.define_all(state, current.clone());
                        self.evaluate_region(body);

                        let next = self.join(&current, &self.facts(body.results()));
                        if next == current {
                            break;
                        }

                        current = next;
                    }

                    if let Some(results) = self.exits.remove(index) {
                        self.define_all(outputs, results);
                    }
                }
                StatementKind::Exit { repeat, values, .. } => {
                    let values = self.facts(values);
                    let known = self.exits.get(repeat).unwrap_or(&values);
                    let joined = self.join(known, &values);
                    self.exits.insert(*repeat, joined);
                }
                StatementKind::Dispatch { roles, .. } => {
                    if let Some(region) = &roles[self.role] {
                        self.evaluate_region(region);
                    }
                }
                StatementKind::Retire => {}
            }
        }
    }

    /// Returns what is known about operands.
    fn facts(&self, operands: &[Operand]) -> Vec<Option<Fact>> {
        operands.iter().map(|operand| find_fact(&self.facts, *operand)).collect()
    }

    /// Returns the facts that hold for values from either of two paths. Only addresses in the same allocation keep one.
    fn join(&self, first: &[Option<Fact>], second: &[Option<Fact>]) -> Vec<Option<Fact>> {
        let objects = self.program.shared_objects();
        let join = |facts: (&Option<Fact>, &Option<Fact>)| match facts {
            (Some(first @ Fact::Shared { offset, .. }), Some(second @ Fact::Shared { offset: other, .. })) => {
                let allocation = objects.allocation(*offset)?;
                let joined = if first == second { *first } else { Fact::Shared { offset: *offset, distance: None } };
                (objects.allocation(*other) == Some(allocation)).then_some(joined)
            }
            _ => None,
        };

        first.iter().zip(second).map(join).collect()
    }

    /// Replaces the facts about several registers.
    fn define_all(&mut self, registers: &[Register], facts: Vec<Option<Fact>>) {
        registers.iter().zip(facts).for_each(|(register, fact)| self.define(*register, fact));
    }

    /// Replaces the fact about a register.
    fn define(&mut self, register: Register, fact: Option<Fact>) {
        match fact {
            Some(fact) => self.facts.insert(register, fact),
            None => self.facts.remove(&register),
        };
    }
}

/// Returns what is known about an operand.
fn find_fact(facts: &HashMap<Register, Fact>, operand: Operand) -> Option<Fact> {
    match operand {
        Operand::Register(register) | Operand::Predicate { register, negated: false } => facts.get(&register).copied(),
        Operand::Predicate { register, negated: true } => Some(Fact::Number(1 - facts.get(&register)?.number()?)),
        Operand::Boolean(value) => Some(Fact::Number(u64::from(value))),
        Operand::Constant { bits, .. } => Some(Fact::Number(bits)),
        Operand::Symbol(_) | Operand::Address { .. } => None,
    }
}

/// Threads of the warp that execute a statement.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
enum Selection {
    /// All threads.
    All,

    /// The thread in which a predicate holds.
    One(Operand),

    /// An unknown part of the warp.
    Some,
}

/// Barriers that generations use in turn, or a single barrier with its own generations.
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct Element {
    /// Position of the declaration.
    declaration: u32,

    /// Position of the barrier in the declaration, or zero if generations use the barriers in turn.
    index: u32,
}

/// Uses of a transaction barrier in one iteration of a loop.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
struct Use {
    /// Number of waits.
    waits: u32,

    /// Number of statements that arrive.
    arrivals: u32,

    /// Bytes that arrivals expect.
    expected: u64,

    /// Bytes that copies transfer.
    transferred: u64,
}

impl Use {
    /// Adds other uses.
    fn add(&mut self, other: Self) {
        self.waits += other.waits;
        self.arrivals += other.arrivals;
        self.expected += other.expected;
        self.transferred += other.transferred;
    }
}

/// Uses by loop, barrier and rank of the block that contains the barrier. The loop is [`None`] outside all loops.
type Uses = BTreeMap<(Option<u32>, Element, u32), Use>;

/// Adds the uses in `other` to `uses`.
fn add_uses(uses: &mut Uses, other: Uses) {
    for (key, other) in other {
        uses.entry(key).or_default().add(other);
    }
}

/// Bulk copy to global memory that may still read its source.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct PendingCopy {
    /// Thread that issued the copy.
    selection: Selection,

    /// Memory operand of the source.
    source: Operand,

    /// Number of bytes.
    bytes: u32,

    /// Number of groups that the thread has committed after the one with this copy, or [`None`] before its commit.
    age: Option<u32>,

    /// Number of the outermost loop that has started another iteration since the copy and changes the address in
    /// `source`, or [`None`] if the register still has the same value.
    changed: Option<u32>,

    /// Rust call that issued the copy.
    location: &'static Location<'static>,
}

/// Progress of ordinary stores toward visibility for asynchronous hardware.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct PendingStore {
    /// Threads that stored.
    selection: Selection,

    /// Whether they have executed a proxy fence since then.
    fenced: bool,
}

/// What a warp has waited for and what it has left unfinished.
#[derive(Clone, Debug, Default)]
struct Progress {
    /// Slot and parity operands of the waits so far.
    waits: HashSet<(Element, Operand, Operand)>,

    /// Barriers whose first generation has completed on every path to this point, with the threads that waited for it.
    completed: HashSet<(Element, Selection)>,

    /// Ordinary stores by allocation that asynchronous hardware may not see yet.
    stores: BTreeMap<u32, PendingStore>,

    /// Copies to global memory that may still read their source.
    copies: Vec<PendingCopy>,
}

impl Progress {
    /// Records an ordinary store or adds one from an alternative.
    fn add_store(&mut self, allocation: u32, store: PendingStore) {
        let known = self.stores.entry(allocation).or_insert(store);
        let selection = if known.selection == store.selection { store.selection } else { Selection::Some };
        *known = PendingStore { selection, fenced: known.fenced && store.fenced };
    }

    /// Adds everything that an alternative has waited for or left unfinished.
    fn add(&mut self, other: Self) {
        self.waits.extend(other.waits);
        self.completed.retain(|entry| other.completed.contains(entry));
        other.stores.into_iter().for_each(|(allocation, store)| self.add_store(allocation, store));

        for copy in other.copies {
            if !self.copies.contains(&copy) {
                self.copies.push(copy);
            }
        }
    }
}

/// Enclosing loop.
struct OpenLoop {
    /// Number that exits name.
    repeat: u32,

    /// Number of the loop for counts of uses, or [`None`] if it only waits for a transaction barrier.
    index: Option<u32>,

    /// Registers defined inside the loop so far, without state registers that never change.
    registers: HashSet<Register>,

    /// Whether the loop waits for bulk copies.
    waits: bool,

    /// Whether the walk has already followed one iteration.
    repeated: bool,

    /// Progress at the exits so far, or [`None`] if the warp has not reached one.
    exit: Option<Progress>,
}

/// Walk through the program of one warp.
struct Walk<'o> {
    /// Program to check.
    program: &'o Program,

    /// Branches on which all threads of a warp agree.
    uniform_branches: &'o HashSet<u32>,

    /// Findings about all warps.
    report: &'o mut Report,

    /// Warp that the walk follows.
    member: Member,

    /// Position of the role of the warp.
    role: usize,

    /// Number of warps in a block that execute the current statement.
    companions: u32,

    /// Known contents of registers.
    facts: HashMap<Register, Fact>,

    /// Contents of the state registers of loops in the first iteration.
    initial: HashMap<Register, Operand>,

    /// Whether the first iterations of the enclosing loops may skip the current statement.
    conditional: bool,

    /// Threads that execute the current statement.
    selection: Selection,

    /// Whether some threads of the warp may have ended the kernel while others continue.
    missing: bool,

    /// Enclosing loops from the outermost to the innermost.
    loops: Vec<OpenLoop>,

    /// Uses of transaction barriers so far.
    uses: Uses,

    /// Waits, stores and copies so far.
    progress: Progress,
}

impl Walk<'_> {
    /// Follows the warp from the start of the kernel to its end.
    fn verify(&mut self) -> Result<(), Error> {
        if self.walk_region(self.program.body())? {
            self.finish()?;
        }

        self.report.uses.insert(self.member, take(&mut self.uses));
        Ok(())
    }

    /// Follows the statements of a region. Returns whether the warp reaches its end.
    fn walk_region(&mut self, region: &Region) -> Result<bool, Error> {
        for statement in region.statements() {
            if !self.walk_statement(statement)? {
                return Ok(false);
            }
        }

        Ok(true)
    }

    /// Follows one statement. Returns whether the warp continues behind it.
    fn walk_statement(&mut self, statement: &Statement) -> Result<bool, Error> {
        if let StatementKind::When { outputs, .. } | StatementKind::Repeat { outputs, .. } = statement.kind()
            && let Some(open) = self.loops.last_mut()
        {
            open.registers.extend(outputs);
        }

        match statement.kind() {
            StatementKind::Instruction(instruction) => {
                self.apply_instruction(statement, instruction)?;
                Ok(true)
            }
            StatementKind::When { predicate, regions, .. } => self.walk_when(statement, *predicate, regions),
            StatementKind::Repeat { index, initial, state, body, .. } => {
                self.initial.extend(state.iter().copied().zip(initial.iter().copied()));
                self.walk_repeat(*index, state, body)
            }
            StatementKind::Exit { repeat, predicate, .. } => {
                let leaves = match predicate {
                    Some(predicate) => self.fact(*predicate).and_then(Fact::number).map(|value| value != 0),
                    None => Some(true),
                };

                if leaves != Some(false) {
                    let progress = self.progress.clone();
                    let open = self.loops.iter_mut().find(|open| open.repeat == *repeat).unwrap();
                    match &mut open.exit {
                        Some(exit) => exit.add(progress),
                        None => open.exit = Some(progress),
                    }
                }

                Ok(leaves != Some(true))
            }
            StatementKind::Dispatch { roles, .. } => {
                let Some(region) = &roles[self.role] else {
                    return Ok(true);
                };

                let warps = self.program.assignments().roles()[self.role].warps().len() as u32;
                let companions = replace(&mut self.companions, warps);
                let continues = self.walk_region(region)?;
                self.companions = companions;
                Ok(continues)
            }
            StatementKind::Retire => {
                self.finish()?;
                self.missing |= self.selection != Selection::All;
                Ok(false)
            }
        }
    }

    /// Follows the sides of a branch that threads of the warp can take. Returns whether the warp continues behind it.
    fn walk_when(&mut self, statement: &Statement, predicate: Operand, regions: &[Region; 2]) -> Result<bool, Error> {
        let fact = self.fact(predicate);
        if let Some(Fact::Number(value)) = fact {
            return self.walk_region(&regions[usize::from(value == 0)]);
        }

        let selection = self.selection;
        let uniform = matches!(selection, Selection::One(_)) || self.uniform_branches.contains(&statement.identifier());
        let sides = match (uniform, fact) {
            (true, _) => [selection; 2],
            (false, Some(Fact::Single)) if selection == Selection::All => [Selection::One(predicate), Selection::Some],
            (false, _) => [Selection::Some; 2],
        };

        // A thread that a predicate from outside the loops selects takes the same side in every iteration.
        let varies = |open: &OpenLoop| predicate.register().is_some_and(|register| open.registers.contains(&register));
        let conditional = self.conditional;
        self.conditional |= uniform || self.loops.iter().any(varies);

        let uses = take(&mut self.uses);
        let progress = self.progress.clone();
        self.selection = sides[0];
        let accepted = self.walk_region(&regions[0])?;
        let first = take(&mut self.uses);

        // If all threads agree, then only one side runs, and the other one starts from the same point.
        // Otherwise, different threads run both sides.
        let alternative = uniform.then(|| replace(&mut self.progress, progress));
        self.selection = sides[1];
        let rejected = self.walk_region(&regions[1])?;

        // A side that leaves a loop or ends the kernel does not reach the code behind the branch.
        match alternative {
            Some(alternative) if accepted && rejected => self.progress.add(alternative),
            Some(alternative) if accepted => self.progress = alternative,
            _ => {}
        }

        let second = replace(&mut self.uses, uses);
        self.conditional = conditional;
        self.selection = self.remaining(selection);

        // Alternatives that do the same count once.
        if !uniform || first != second {
            add_uses(&mut self.uses, second);
        }

        add_uses(&mut self.uses, first);
        Ok(accepted || rejected)
    }

    /// Follows a loop. Returns whether the warp continues behind it.
    fn walk_repeat(&mut self, index: u32, state: &[Register], body: &Region) -> Result<bool, Error> {
        // The loop of a wait starts with the test of a barrier. It belongs to the surrounding iteration.
        let is_wait = body.statements().first().is_some_and(|first| match first.kind() {
            StatementKind::Instruction(instruction) => matches!(
                instruction.operation(),
                Operation::TransactionBarrier(TransactionBarrierOperation::TryWait(_)),
            ),
            _ => false,
        });

        // A state register that every iteration passes on unchanged is as constant as one from outside the loop.
        let changes = |(register, next): &(&Register, &Operand)| next.register() != Some(**register);
        let registers = state.iter().zip(body.results()).filter(changes).map(|(register, _)| *register).collect();

        // Threads that leave a loop early are missing in later iterations, also in front of the exit. Those that wait
        // for a barrier all do the same.
        let selection = self.selection;
        if !is_wait && selection == Selection::All && self.divides(index, body, true) {
            self.selection = Selection::Some;
        }

        self.loops.push(OpenLoop {
            repeat: index,
            index: (!is_wait).then_some(index),
            registers,
            waits: false,
            repeated: false,
            exit: None,
        });

        let waits = self.progress.waits.clone();
        let repeats = self.walk_region(body)?;

        // The next iteration starts with what this one has left unfinished. Its waits name other generations, and its
        // uses of barriers are already counted. Whatever a third iteration could meet, the second one meets as well.
        if repeats && !(self.progress.copies.is_empty() && self.progress.stores.is_empty()) {
            let open = self.loops.last_mut().unwrap();
            open.repeated = true;
            for copy in &mut self.progress.copies {
                if let Operand::Address { base: AddressBase::Register(register), .. } = copy.source
                    && open.registers.contains(&register)
                {
                    copy.changed = Some(index);
                }
            }

            self.progress.waits = waits;
            let uses = self.uses.clone();
            self.walk_region(body)?;
            self.uses = uses;
        }

        self.selection = self.remaining(selection);
        let open = self.loops.pop().unwrap();
        if let Some(outer) = self.loops.last_mut() {
            outer.registers.extend(open.registers);
        }

        // The last iteration ends at an exit.
        let Some(exit) = open.exit else {
            return Ok(false);
        };

        self.progress = exit;
        Ok(true)
    }

    /// Returns whether threads that enter the loop with number `repeat` together can separate because some of them
    /// leave it in another iteration or end the kernel. `region` is a part of the loop, and `together` says whether
    /// they reach it together.
    fn divides(&self, repeat: u32, region: &Region, together: bool) -> bool {
        region.statements().iter().any(|statement| {
            let agrees = self.uniform_branches.contains(&statement.identifier());
            match statement.kind() {
                StatementKind::Exit { repeat: target, .. } => {
                    // Enclosing loops have smaller numbers, and an exit from one of them also leaves this one.
                    *target <= repeat && !(together && agrees)
                }
                StatementKind::Retire => !together,
                StatementKind::When { regions, .. } => {
                    regions.iter().any(|region| self.divides(repeat, region, together && agrees))
                }
                StatementKind::Repeat { index, body, .. } => {
                    let together = together && !self.divides(*index, body, true);
                    self.divides(repeat, body, together)
                }
                StatementKind::Instruction(_) | StatementKind::Dispatch { .. } => false,
            }
        })
    }

    /// Returns the threads that execute the statements behind a branch or loop if `selection` entered it.
    fn remaining(&self, selection: Selection) -> Selection {
        if self.missing { Selection::Some } else { selection }
    }

    /// Applies one instruction.
    fn apply_instruction(&mut self, statement: &Statement, instruction: &Instruction) -> Result<(), Error> {
        if let Operation::Memory(MemoryOperation::ClusterAddress) = instruction.operation()
            && let Some(rank) = self.fact(instruction.inputs()[1]).and_then(Fact::number)
        {
            self.validate_rank(statement, rank)?;
        }

        for effect in instruction.operation().family().effects() {
            match effect {
                Effect::Write(AddressSpace::Shared) => {
                    let memory = instruction.inputs().iter().find(|input| matches!(input, Operand::Address { .. }));
                    if let Some(memory) = memory {
                        self.apply_write(statement, *memory, 1)?;
                        if let Some(allocation) = self.allocation(*memory) {
                            let store = PendingStore { selection: self.selection, fenced: false };
                            self.progress.add_store(allocation, store);
                        }
                    }
                }
                Effect::JoinBarrier(index) => {
                    let arrives = matches!(
                        instruction.operation(),
                        Operation::Synchronization(SynchronizationOperation::ArriveAtBarrier { .. }),
                    );

                    let paired = self.program.barriers()[index as usize].is_paired() && self.companions > 1;
                    if !arrives && !paired {
                        self.progress.stores.retain(|_, store| !store.fenced);
                    }
                }
                Effect::JoinWarp if self.companions == 1 => self.progress.stores.retain(|_, store| !store.fenced),
                Effect::Transaction(effect) => self.apply_effect(statement, instruction, effect)?,
                _ => {}
            }
        }

        if let Some(open) = self.loops.last_mut() {
            open.registers.extend(instruction.outputs());
        }

        Ok(())
    }

    /// Applies the interaction of an instruction with barriers or asynchronous hardware.
    fn apply_effect(
        &mut self,
        statement: &Statement,
        instruction: &Instruction,
        effect: TransactionEffect,
    ) -> Result<(), Error> {
        let inputs = instruction.inputs();
        match effect {
            TransactionEffect::Arrive { barrier, bytes } => {
                if bytes > 0 {
                    self.require_one_thread(statement, "expect the bytes")?;
                }

                let threads = match self.selection {
                    Selection::All => WARP_THREADS,
                    Selection::One(_) => 1,
                    Selection::Some => {
                        let message = "the number of arriving threads is unknown, so arrive with all threads of the \
                                       warp or with one that `elect` selects";
                        return Err(self.error(statement, message.to_string()));
                    }
                };

                let element = self.element(statement, barrier, inputs)?;
                let mut completed = self.progress.completed.clone();
                completed.retain(|(_, selection)| *selection == Selection::All || *selection == self.selection);
                let completed = completed.into_iter().map(|(element, _)| element).collect::<BTreeSet<_>>();

                for target in self.targets(statement, barrier, inputs)? {
                    let preceding = self.report.preceding.entry((element, target, self.member));
                    preceding.or_insert_with(|| completed.clone()).retain(|element| completed.contains(element));

                    let entry = Use { arrivals: 1, expected: u64::from(bytes), ..Use::default() };
                    self.record_use(element, target, entry);
                    let origin = (threads, statement.location());
                    let (known, _) = *self.report.threads.entry((element, target, self.member)).or_insert(origin);
                    if known != threads {
                        let message = format!(
                            "the number of arriving threads of the warp is {threads} here but {known} elsewhere, and \
                             every generation needs the same arrivals",
                        );

                        return Err(self.error(statement, message));
                    }
                }
            }
            TransactionEffect::Complete { barrier, bytes } => {
                self.require_one_thread(statement, "issue the copy")?;
                let element = self.element(statement, barrier, inputs)?;
                let targets = self.targets(statement, barrier, inputs)?;

                // The operands are the destination and the barrier.
                let receives = |input: &Operand| match input {
                    Operand::Address { base: AddressBase::Register(register), .. } => match self.facts.get(register) {
                        Some(Fact::Block(rank)) => targets.contains(&(*rank as u32)),
                        _ => true,
                    },
                    _ => true,
                };

                if !inputs.iter().all(receives) {
                    let message =
                        "the bytes arrive in another block than the one whose transaction barrier counts them";
                    return Err(self.error(statement, message.to_string()));
                }

                for target in targets {
                    self.record_use(element, target, Use { transferred: u64::from(bytes), ..Use::default() });
                }
            }
            TransactionEffect::TryWait(barrier) => {
                if self.selection == Selection::Some {
                    let message = "either all threads of the warp or a single one must wait for a transaction barrier";
                    return Err(self.error(statement, message.to_string()));
                }

                let element = self.element(statement, barrier, inputs)?;
                self.validate_cursor(statement, element, inputs[barrier.position + 1], inputs[inputs.len() - 1])?;
                self.record_use(element, self.member.rank, Use { waits: 1, ..Use::default() });
                self.apply_first_wait(statement, element, inputs[inputs.len() - 1]);
                let origin = (self.role, statement.location());
                self.report.waits.entry((element, self.member)).or_insert(origin);
            }
            TransactionEffect::ReadShared { input, bytes, grouped } => {
                let allocation = self.allocation(inputs[input]);
                let store = allocation.and_then(|allocation| self.progress.stores.get(&allocation));
                if let Some(store) = store
                    && !(store.fenced && store.selection == self.selection)
                {
                    let message = if store.fenced {
                        "other threads may not have finished their stores to this shared memory, so join all warps of \
                         the role after the `proxy_fence`"
                    } else {
                        "asynchronous hardware does not see ordinary stores to this shared memory before the storing \
                         threads call `proxy_fence`"
                    };

                    return Err(self.error(statement, message.to_string()));
                }

                if grouped {
                    self.require_one_thread(statement, "issue the copy")?;
                    self.progress.copies.push(PendingCopy {
                        selection: self.selection,
                        source: inputs[input],
                        bytes,
                        age: None,
                        changed: None,
                        location: statement.location(),
                    });
                }
            }
            TransactionEffect::WriteShared { input, bytes } => self.apply_write(statement, inputs[input], bytes)?,
            TransactionEffect::ProxyFence => {
                let selection = self.selection;
                let stores = self.progress.stores.values_mut();
                stores
                    .filter(|store| selection == Selection::All || store.selection == selection)
                    .for_each(|store| store.fenced = true);
            }
            TransactionEffect::CommitGroup => {
                self.validate_bulk_thread(statement, |copy| copy.age.is_none())?;
                let copies = self.progress.copies.iter_mut();
                copies.for_each(|copy| copy.age = Some(copy.age.map_or(0, |age| age + 1)));
            }
            TransactionEffect::WaitForGroups(remaining) => {
                self.validate_bulk_thread(statement, |_| true)?;
                self.progress.copies.retain(|copy| copy.age.is_none_or(|age| age < remaining));
                self.loops.iter_mut().for_each(|open| open.waits = true);
            }
            TransactionEffect::ControlTensorCores(group) => {
                self.require_one_thread(statement, "control the tensor cores")?;
                self.record_group(statement, group, true)?;
            }
            TransactionEffect::ManageTensorMemory(group) => self.record_group(statement, group, false)?,
        }

        Ok(())
    }

    /// Records that the block executes a statement for `group`, in which one block or every block has to do so.
    fn record_group(&mut self, statement: &Statement, group: TensorCoreGroup, single: bool) -> Result<(), Error> {
        if self.companions != 1 {
            let message = "one warp of a block executes this instruction, so call this function in the program of a \
                           role with one warp";
            return Err(self.error(statement, message.to_string()));
        }

        if group == TensorCoreGroup::BlockPair {
            let (role, name, location) = (self.role, statement.kind().name(), statement.location());
            let empty = PairStatement { single, ranks: BTreeSet::new(), role, name, location };
            let known = self.report.pairs.entry(statement.identifier()).or_insert(empty);
            known.ranks.insert(self.member.rank);
        }

        Ok(())
    }

    /// Applies a write of `bytes` bytes to shared memory.
    fn apply_write(&self, statement: &Statement, memory: Operand, bytes: u32) -> Result<(), Error> {
        let Some(copy) = self.progress.copies.iter().find(|copy| self.can_overlap(memory, bytes, copy)) else {
            return Ok(());
        };

        // Conflicts within one iteration end the walk before it repeats a loop.
        let (when, place) = match self.loops.iter().any(|open| open.repeated) {
            true => (" in the next iteration", "in the loop"),
            false => ("", "first"),
        };

        let message = format!(
            "the bulk copy at `{}` may still read this shared memory{}, so commit it and call `wait_for_bulk_reads` \
             {}",
            copy.location, when, place,
        );

        Err(self.error(statement, message))
    }

    /// Checks that the warp leaves no copy unfinished.
    fn finish(&self) -> Result<(), Error> {
        let Some(copy) = self.progress.copies.first() else {
            return Ok(());
        };

        let message = if copy.age.is_some() {
            "the thread can end before this copy has finished, so call `wait_for_bulk_writes(0)`"
        } else {
            "no `commit_bulk_group` follows this copy, so no wait can cover it"
        };

        Err(self.error_at("cp.async.bulk", copy.location, message.to_string()))
    }

    /// Adds uses of a barrier in the block with rank `target` to the current iteration.
    fn record_use(&mut self, element: Element, target: u32, entry: Use) {
        let index = self.loops.iter().rev().find_map(|open| open.index);
        self.uses.entry((index, element, target)).or_default().add(entry);
    }

    /// Applies what the parity `phase` says about a wait in the first iteration of all enclosing loops. The parity of
    /// the first generation is zero, so a wait for it needs a completed generation. A wait for the other parity
    /// returns at once if no generation has completed.
    fn apply_first_wait(&mut self, statement: &Statement, element: Element, mut phase: Operand) {
        while let Some(initial) = phase.register().and_then(|register| self.initial.get(&register)) {
            phase = *initial;
        }

        // The warp comes back to a nested loop, so an exit in front of the wait can skip it the first time. A warp
        // that leaves the outermost loop there never reaches the arrivals behind the wait either.
        let conditional = self.conditional || self.loops.iter().skip(1).any(|open| open.exit.is_some());
        let Some(phase) = self.fact(phase).and_then(Fact::number).filter(|_| !conditional) else {
            return;
        };

        if phase == 0 {
            self.progress.completed.insert((element, self.selection));
            return;
        }

        // A barrier that announces free slots lets its first users pass. Without a release, the later checks explain
        // what is missing.
        let objects = self.program.shared_objects();
        let declaration = &objects.barriers[element.declaration as usize];
        let is_release = objects.is_release(element.declaration);
        let has_completed = self.progress.completed.iter().any(|(completed, _)| *completed == element);
        if declaration.releases.is_empty() || declaration.ordered || is_release || has_completed {
            return;
        }

        let message = "the first wait returns before anything has arrived. Start with `Cursor::new`, or promise the \
                       order with `assume_ordered` if the role needs nothing the first time";
        self.report.early.push((element, self.member.rank, self.error(statement, message.to_string())));
    }

    /// Checks that a wait names another generation than all earlier ones.
    fn validate_cursor(
        &mut self,
        statement: &Statement,
        element: Element,
        slot: Operand,
        phase: Operand,
    ) -> Result<(), Error> {
        // The loop that repeats the test is not an iteration of the program.
        let position = self.loops.iter().rposition(|open| open.index.is_some());
        if let Some(position) = position {
            let varies = phase
                .register()
                .is_some_and(|phase| self.loops[position..].iter().any(|open| open.registers.contains(&phase)));
            if !varies {
                let message = "every iteration waits for the same generation, so carry the cursor in the state of the \
                               loop and continue with the one that the wait returns";
                return Err(self.error(statement, message.to_string()));
            }
        }

        if !self.progress.waits.insert((element, slot, phase)) {
            let message = "an earlier wait used the same cursor, so continue with the cursor that it returned";
            return Err(self.error(statement, message.to_string()));
        }

        Ok(())
    }

    /// Checks that the executing thread issued the copies that `covers` selects.
    fn validate_bulk_thread(&self, statement: &Statement, covers: impl Fn(&PendingCopy) -> bool) -> Result<(), Error> {
        let mut copies = self.progress.copies.iter().filter(|copy| covers(copy));
        match copies.find(|copy| self.selection != Selection::All && self.selection != copy.selection) {
            Some(copy) => {
                let message = format!(
                    "bulk groups belong to a thread, but the copy at `{}` was issued under another predicate",
                    copy.location,
                );

                Err(self.error(statement, message))
            }
            None => Ok(()),
        }
    }

    /// Checks that at most one thread executes a statement that serves to `action`.
    fn require_one_thread(&self, statement: &Statement, action: &str) -> Result<(), Error> {
        if matches!(self.selection, Selection::One(_)) {
            return Ok(());
        }

        let message = format!("several threads would {action}, so select one with `elect` and `when`");
        Err(self.error(statement, message))
    }

    /// Returns the barrier that an instruction names.
    fn element(&self, statement: &Statement, barrier: BarrierReference, inputs: &[Operand]) -> Result<Element, Error> {
        let declaration = &self.program.shared_objects().barriers[barrier.index as usize];
        if declaration.selection != Some(BarrierSelection::Separate) {
            return Ok(Element { declaration: barrier.index, index: 0 });
        }

        match self.fact(inputs[barrier.position + 1]).and_then(Fact::number) {
            Some(index) if index < u64::from(declaration.slots) => {
                Ok(Element { declaration: barrier.index, index: index as u32 })
            }
            Some(index) => {
                let message = format!("there is no transaction barrier {} among {}", index, declaration.slots);
                Err(self.error(statement, message))
            }
            None => {
                let message = "the index of the transaction barrier must be a constant or follow from \
                               `SpecialRegister::WarpIndex`";
                Err(self.error(statement, message.to_string()))
            }
        }
    }

    /// Returns the ranks of the blocks whose barriers an instruction names.
    fn targets(&self, statement: &Statement, barrier: BarrierReference, inputs: &[Operand]) -> Result<Vec<u32>, Error> {
        let blocks = self.program.assignments().blocks_per_cluster();
        let number = || {
            let message = "the rank or mask of other blocks must be a constant or follow from \
                           `SpecialRegister::ClusterBlockRank`";
            let number = self.fact(inputs[barrier.position + 2]).and_then(Fact::number);
            number.ok_or_else(|| self.error(statement, message.to_string()))
        };

        match barrier.blocks {
            BarrierBlocks::Own => Ok(vec![self.member.rank]),
            BarrierBlocks::All => Ok((0..blocks).collect()),
            BarrierBlocks::Rank => {
                let rank = number()?;
                self.validate_rank(statement, rank)?;
                Ok(vec![rank as u32])
            }
            BarrierBlocks::Mask => {
                let mask = number()?;
                if mask == 0 || mask >> blocks != 0 {
                    let message =
                        format!("the mask {mask:#b} does not select blocks of a cluster with {blocks} blocks");
                    return Err(self.error(statement, message));
                }

                Ok((0..blocks).filter(|rank| mask >> rank & 1 == 1).collect())
            }
        }
    }

    /// Checks the rank of a block.
    fn validate_rank(&self, statement: &Statement, rank: u64) -> Result<(), Error> {
        let blocks = self.program.assignments().blocks_per_cluster();
        if rank < u64::from(blocks) {
            return Ok(());
        }

        let message = format!("there is no block {rank} in a cluster with {blocks} blocks");
        Err(self.error(statement, message))
    }

    /// Returns what is known about an operand.
    fn fact(&self, operand: Operand) -> Option<Fact> {
        find_fact(&self.facts, operand)
    }

    /// Returns whether `bytes` bytes at a memory operand can overlap the source of a copy. Operands about which
    /// nothing is known do not count.
    fn can_overlap(&self, memory: Operand, bytes: u32, copy: &PendingCopy) -> bool {
        // The unknown part of an address is the same for operands with the same base.
        if let (Operand::Address { base, offset }, Operand::Address { base: copy_base, offset: copy_offset }) =
            (memory, copy.source)
            && base == copy_base
            && copy.changed.is_none()
        {
            return offset < copy_offset + i64::from(copy.bytes) && copy_offset < offset + i64::from(bytes);
        }

        let (Some((offset, distance)), Some((copy_offset, copy_distance))) =
            (self.shared_address(memory), self.shared_address(copy.source))
        else {
            return false;
        };

        match (distance, copy_distance) {
            (Some(distance), Some(copy_distance)) => {
                offset < copy_offset + copy_distance + u64::from(copy.bytes)
                    && copy_offset < offset + distance + u64::from(bytes)
            }
            _ => {
                // A loop that limits the number of copies can use another part of the allocation in each iteration.
                let is_ring = |open: &OpenLoop| copy.changed == Some(open.repeat) && open.waits;
                let objects = self.program.shared_objects();
                let allocation = objects.allocation(offset);
                allocation.is_some() && allocation == objects.allocation(copy_offset) && !self.loops.iter().any(is_ring)
            }
        }
    }

    /// Returns the allocation in shared memory that a memory operand names, if it is known.
    fn allocation(&self, memory: Operand) -> Option<u32> {
        let (offset, _) = self.shared_address(memory)?;
        self.program.shared_objects().allocation(offset)
    }

    /// Returns the smallest offset in shared memory that a memory operand can name and the largest distance from it,
    /// if they are known.
    fn shared_address(&self, memory: Operand) -> Option<(u64, Option<u64>)> {
        let Operand::Address { base, offset } = memory else {
            return None;
        };

        let (start, distance) = match base {
            AddressBase::Symbol(Symbol::SharedMemory) => (0, Some(0)),
            AddressBase::Symbol(_) => return None,
            AddressBase::Register(register) => match self.facts.get(&register)? {
                Fact::Shared { offset, distance } => (*offset, *distance),
                Fact::Number(_) | Fact::Thread(_) | Fact::Range(..) | Fact::Block(_) | Fact::Single => return None,
            },
        };

        Some((start.checked_add_signed(offset)?, distance))
    }

    /// Creates an error about a statement.
    fn error(&self, statement: &Statement, message: String) -> Error {
        self.error_at(&statement.kind().name(), statement.location(), message)
    }

    /// Creates an error about an instruction of the role.
    fn error_at(&self, instruction: &str, location: &'static Location<'static>, message: String) -> Error {
        let role = Some(self.program.assignments().roles()[self.role].name().to_string());
        Error::InvalidInstruction { instruction: instruction.to_string(), role, location, message }
    }
}

/// Statement that one or both blocks of a pair have to execute.
struct PairStatement {
    /// Whether one block executes the statement for both.
    single: bool,

    /// Ranks of the blocks that execute the statement.
    ranks: BTreeSet<u32>,

    /// Role that contains the statement.
    role: usize,

    /// Name of the instruction.
    name: String,

    /// Rust call that recorded the instruction.
    location: &'static Location<'static>,
}

/// Findings about single warps that only make sense together.
#[derive(Default)]
struct Report {
    /// Number of threads with which each warp arrives at each barrier in each block, with the first Rust call.
    threads: BTreeMap<(Element, u32, Member), (u32, &'static Location<'static>)>,

    /// Role and Rust call of the first wait of each warp for each barrier.
    waits: BTreeMap<(Element, Member), (usize, &'static Location<'static>)>,

    /// Barriers whose first generation completes before a warp first arrives at a barrier in a block.
    preceding: BTreeMap<(Element, u32, Member), BTreeSet<Element>>,

    /// First waits that return at once, by barrier and block, with the error to report unless this is intended.
    early: Vec<(Element, u32, Error)>,

    /// Uses of transaction barriers by each warp.
    uses: BTreeMap<Member, Uses>,

    /// Statements for pairs of blocks by their identifier.
    pairs: BTreeMap<u32, PairStatement>,
}

impl Report {
    /// Checks the contributions of all warps together.
    fn verify(mut self, program: &Program) -> Result<(), Error> {
        self.verify_pairs(program)?;
        self.verify_arrivals(program)?;

        // In a feedback loop, the producer waits until the state from before the loop has been released. A consumer
        // that waited for the producer the first time would block it.
        let objects = program.shared_objects();
        for (element, rank, error) in take(&mut self.early) {
            let releases = &objects.barriers[element.declaration as usize].releases;
            let is_feedback = self.preceding.iter().any(|((barrier, target, _), elements)| {
                (*barrier, *target) == (element, rank)
                    && releases.iter().any(|release| elements.contains(&objects.release(*release, element)))
            });

            if !is_feedback {
                return Err(error);
            }
        }

        self.verify_start(program)?;
        self.verify_bytes(program)?;

        for (index, declaration) in program.shared_objects().barriers.iter().enumerate() {
            if declaration.ordered {
                continue;
            }

            let elements = match declaration.selection {
                Some(BarrierSelection::Separate) => declaration.slots,
                _ => 1,
            };

            for position in 0..elements {
                let element = Element { declaration: index as u32, index: position };
                if !declaration.releases.is_empty() {
                    self.verify_consumers(program, declaration, element)?;
                    self.verify_producers(program, declaration, element)?;
                } else if !program.shared_objects().is_release(index as u32) {
                    self.verify_single_use(declaration, element, elements)?;
                }
            }
        }

        self.verify_waits(program)
    }

    /// Checks that the right blocks of each pair execute the statements for pairs.
    fn verify_pairs(&self, program: &Program) -> Result<(), Error> {
        for PairStatement { single, ranks, role, name, location } in self.pairs.values() {
            let mut partners = ranks.iter().map(|rank| ranks.contains(&(rank ^ 1)));
            let message = match single {
                true if partners.any(|partner| partner) => {
                    "one block of a pair executes this instruction for both, so guard it with a comparison of \
                     `SpecialRegister::ClusterBlockRank`"
                }
                false if !partners.all(|partner| partner) => {
                    "both blocks of a pair execute this instruction together, but the rank of a block guards it"
                }
                _ => continue,
            };

            return Err(Error::InvalidInstruction {
                instruction: name.clone(),
                role: Some(program.assignments().roles()[*role].name().to_string()),
                location,
                message: message.to_string(),
            });
        }

        Ok(())
    }

    /// Checks that the declared number of threads arrives in every block and that no wait lacks arrivals.
    fn verify_arrivals(&self, program: &Program) -> Result<(), Error> {
        let mut arrivals = BTreeMap::<(Element, u32), BTreeMap<usize, u32>>::new();
        let roles = program.assignments().roles();
        for ((element, target, member), (threads, _)) in &self.threads {
            let role = roles.iter().position(|role| role.warps().contains(&member.warp)).unwrap();
            *arrivals.entry((*element, *target)).or_default().entry(role).or_default() += threads;
        }

        for ((element, target), contributions) in &arrivals {
            let declaration = &program.shared_objects().barriers[element.declaration as usize];
            let total = contributions.values().sum::<u32>();
            if total != declaration.arrivals {
                let contributions = contributions
                    .iter()
                    .map(|(role, threads)| format!("{} from role `{}`", threads, roles[*role].name()))
                    .collect::<Vec<_>>();
                let message = format!(
                    "the declared number of arrivals per generation is {}, but the actual number{} is {} ({})",
                    declaration.arrivals,
                    describe_location(program, declaration, *element, *target),
                    total,
                    contributions.join(", "),
                );

                return Err(declaration.error(message));
            }
        }

        for ((element, member), (role, location)) in &self.waits {
            if !arrivals.contains_key(&(*element, member.rank)) {
                return Err(Error::InvalidInstruction {
                    instruction: "mbarrier.try_wait".to_string(),
                    role: Some(roles[*role].name().to_string()),
                    location,
                    message: "the wait never ends because no thread arrives at the transaction barrier".to_string(),
                });
            }
        }

        Ok(())
    }

    /// Checks that the first generation of each barrier can complete. All declared arrivals are necessary for that.
    fn verify_start(&self, program: &Program) -> Result<(), Error> {
        // Begin with the barriers whose arrivals follow no wait, and add those whose arrivals only wait for known ones.
        let mut completed = BTreeSet::<(Element, u32)>::new();
        let blocked = loop {
            let needs = |member: Member, elements: &BTreeSet<Element>| {
                elements.iter().copied().find(|element| !completed.contains(&(*element, member.rank)))
            };

            let blocked = self
                .preceding
                .iter()
                .filter_map(|((element, target, member), elements)| {
                    Some(((*element, *target), (needs(*member, elements)?, *member)))
                })
                .collect::<BTreeMap<_, _>>();
            let barriers = self.preceding.keys().map(|(element, target, _)| (*element, *target));
            let next = barriers.filter(|barrier| !blocked.contains_key(barrier)).collect::<BTreeSet<_>>();
            if next == completed {
                break blocked;
            }

            completed = next;
        };

        // The mistake is most likely at a wait for a free slot.
        let is_release = |(element, _): &&(Element, Member)| program.shared_objects().is_release(element.declaration);
        let Some(wait) = blocked.values().find(is_release).or(blocked.values().next()) else {
            return Ok(());
        };

        let (role, location) = self.waits[wait];
        let message = "the wait never ends because the arrivals for it follow waits that depend on it. The first wait \
                       for a free slot starts with `Cursor::released`";
        Err(Error::InvalidInstruction {
            instruction: "mbarrier.try_wait".to_string(),
            role: Some(program.assignments().roles()[role].name().to_string()),
            location,
            message: message.to_string(),
        })
    }

    /// Checks that a role waits for each barrier at which threads arrive. The wait can be in any block of the cluster.
    fn verify_waits(&self, program: &Program) -> Result<(), Error> {
        let awaited = self.waits.keys().map(|(element, _)| *element).collect::<BTreeSet<_>>();
        match self.threads.iter().find(|((element, _, _), _)| !awaited.contains(element)) {
            Some(((element, _, _), (_, location))) => {
                let declaration = &program.shared_objects().barriers[element.declaration as usize];
                let index = match declaration.selection {
                    Some(BarrierSelection::Separate) => format!(" with index {}", element.index),
                    _ => String::new(),
                };

                let message = format!(
                    "no role waits for this transaction barrier{index}, so nothing can rely on the arrival at \
                     `{location}`. Call `wait` before using what the arrival announces",
                );

                Err(declaration.error(message))
            }
            None => Ok(()),
        }
    }

    /// Checks that copies transfer the expected bytes.
    fn verify_bytes(&self, program: &Program) -> Result<(), Error> {
        let mut all = Uses::new();
        self.uses.values().for_each(|uses| add_uses(&mut all, uses.clone()));
        let mut totals = BTreeMap::<(Element, u32), Use>::new();

        for ((_, element, target), entry) in &all {
            totals.entry((*element, *target)).or_default().add(*entry);
        }

        // Bytes can be expected in another loop than the one with the copies, so only the sum shows a mistake.
        for ((element, target), total) in totals {
            if total.expected != total.transferred {
                let declaration = &program.shared_objects().barriers[element.declaration as usize];
                let message = format!(
                    "arrivals expect {} bytes, but copies transfer {} bytes{}",
                    total.expected,
                    total.transferred,
                    describe_location(program, declaration, element, target),
                );

                return Err(declaration.error(message));
            }
        }

        Ok(())
    }

    /// Checks that every warp that waits for a barrier releases each generation.
    fn verify_consumers(
        &self,
        program: &Program,
        declaration: &TransactionBarrierDeclaration,
        element: Element,
    ) -> Result<(), Error> {
        for (member, uses) in &self.uses {
            let Some((role, location)) = self.waits.get(&(element, *member)) else {
                continue;
            };

            let releases = declaration.releases.iter().any(|release| {
                let release = program.shared_objects().release(*release, element);
                uses.iter().filter(|((_, other, _), entry)| *other == element && entry.waits > 0).all(
                    |((index, _, _), entry)| {
                        let arrivals =
                            uses.iter().filter(|((other, barrier, _), _)| other == index && *barrier == release);
                        arrivals.map(|(_, entry)| entry.arrivals).max().unwrap_or(0) == entry.waits
                    },
                )
            });

            if !releases {
                let message = "the role does not arrive at a release as often as it waits for this transaction \
                               barrier, so a producer could overtake it. Release every generation in the loop that \
                               waits for it, or promise the order with `assume_ordered`";
                return Err(Error::InvalidInstruction {
                    instruction: "mbarrier.try_wait".to_string(),
                    role: Some(program.assignments().roles()[*role].name().to_string()),
                    location,
                    message: message.to_string(),
                });
            }
        }

        Ok(())
    }

    /// Checks that some warp without which no generation completes waits for the releases, and that the other
    /// contributing warps cannot run ahead of it because they wait for the releases or for the generation itself.
    fn verify_producers(
        &self,
        program: &Program,
        declaration: &TransactionBarrierDeclaration,
        element: Element,
    ) -> Result<(), Error> {
        for target in 0..program.assignments().blocks_per_cluster() {
            let contributions = |uses: &Uses| {
                let entries = uses.iter().filter(|((_, other, rank), _)| *other == element && *rank == target);
                let counts = entries
                    .map(|((index, _, _), entry)| (*index, entry.arrivals.max(u32::from(entry.transferred > 0))));
                counts.filter(|(_, count)| *count > 0).collect::<Vec<_>>()
            };

            if self.uses.values().all(|uses| contributions(uses).is_empty()) {
                continue;
            }

            for release in &declaration.releases {
                let release = program.shared_objects().release(*release, element);
                let waits = |uses: &Uses, index: Option<u32>, barrier: Element| {
                    let entries = uses.iter().filter(|((other, known, rank), _)| {
                        *other == index && *known == barrier && (barrier == release || *rank == target)
                    });

                    entries.map(|(_, entry)| entry.waits).sum::<u32>()
                };

                let follows = |uses: &Uses, barrier: Element| {
                    contributions(uses).into_iter().all(|(index, count)| match index {
                        Some(_) => waits(uses, index, barrier) >= count,
                        None => waits(uses, None, barrier) + declaration.slots >= count,
                    })
                };

                let mut producers = self.uses.values().filter(|uses| !contributions(uses).is_empty());
                let ordered = producers.clone().any(|uses| follows(uses, release))
                    && producers.all(|uses| follows(uses, release) || follows(uses, element));
                if !ordered {
                    let message = "a role can fill a slot again before its release, so consumers can be overtaken. \
                                   Wait for each release in the loop that fills the slots, or promise the order with \
                                   `assume_ordered`";
                    return Err(declaration.error(message.to_string()));
                }
            }
        }

        Ok(())
    }

    /// Checks that no warp arrives at a barrier without a release more often than it has slots.
    fn verify_single_use(
        &self,
        declaration: &TransactionBarrierDeclaration,
        element: Element,
        elements: u32,
    ) -> Result<(), Error> {
        let slots = if elements > 1 { 1 } else { declaration.slots };
        for uses in self.uses.values() {
            let mut entries = uses.iter().filter(|((_, other, _), _)| *other == element);
            if entries.any(|((index, _, _), entry)| entry.arrivals > if index.is_some() { 0 } else { slots }) {
                let message = "the transaction barrier is used repeatedly, so name the barrier at which its consumers \
                               release a generation with `with_release`, or promise the order with `assume_ordered`";
                return Err(declaration.error(message.to_string()));
            }
        }

        Ok(())
    }
}

/// Describes which of several barriers in which of several blocks an error concerns.
fn describe_location(
    program: &Program,
    declaration: &TransactionBarrierDeclaration,
    element: Element,
    target: u32,
) -> String {
    let mut description = String::new();
    if declaration.selection == Some(BarrierSelection::Separate) {
        description += &format!(" at index {}", element.index);
    }

    if program.assignments().blocks_per_cluster() > 1 {
        description += &format!(" in block {target} of the cluster");
    }

    description
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use crate::kernels::ptx::instructions::registers::Axis;
    use crate::kernels::ptx::instructions::transaction_barriers::{Cursor, TransactionBarrier};
    use crate::kernels::ptx::tests::{Sink, error, trace, trace_error};
    use crate::kernels::ptx::types::{Global, Shared};
    use crate::kernels::ptx::values::Pointer;
    use crate::kernels::ptx::{KernelBuilder, KernelSignature, Predicate, Target, WarpLayout};

    use super::*;

    /// Returns the message with which the verifier rejects a program of four equal warps.
    fn message(body: impl for<'k> FnOnce(KernelBuilder<'k>, Pointer<'k, Global, u32>, Sink<'k>)) -> String {
        trace_error(body).1
    }

    /// Returns the message with which the verifier rejects a program for pairs of blocks with one warp each.
    fn cluster_message(body: impl for<'k> FnOnce(KernelBuilder<'k>, TransactionBarrier<'k>)) -> String {
        let layout = WarpLayout::uniform(1).with_blocks_per_cluster(2);
        let program = Program::trace(&KernelSignature::new("cluster"), &layout, |k| {
            let barrier = k.transaction_barrier(1);
            k.initialize_transaction_barriers();
            body(k, barrier);
            Ok(())
        });
        error(program).2
    }

    /// Declares and initializes a transaction barrier.
    fn initialized(k: KernelBuilder<'_>, arrivals: u32) -> TransactionBarrier<'_> {
        let barrier = k.transaction_barrier(arrivals);
        k.initialize_transaction_barriers();
        barrier
    }

    /// Roles of [`exchange_program`].
    #[derive(Copy, Clone, Debug, PartialEq, Eq)]
    enum Role {
        /// Warp that fills a slot.
        Produce,

        /// Warp that reads it.
        Consume,
    }

    /// Steps of [`exchange_program`] that a test can omit.
    #[derive(Copy, Clone, Debug)]
    struct Exchange {
        /// Whether the barrier names its release.
        declares_release: bool,

        /// Whether the author promises the order.
        assumes_order: bool,

        /// Whether the producer waits for the release.
        producer_waits: bool,

        /// Whether the consumer releases in the loop that waits, or once at the end.
        releases_in_loop: bool,
    }

    impl Exchange {
        /// Exchange with all steps.
        const COMPLETE: Self =
            Self { declares_release: true, assumes_order: false, producer_waits: true, releases_in_loop: true };
    }

    /// Returns a program in which two warps take turns. The consumer waits for two barriers with the same release.
    fn exchange_program(exchange: Exchange) -> Result<Program, Error> {
        let mut signature = KernelSignature::new("exchange");
        let rounds = signature.scalar::<u32>("rounds");
        let layout = WarpLayout::new().with_role(0..1, Role::Produce).with_role(1..2, Role::Consume);
        Program::trace(&signature, &layout, |k| {
            let rounds = k.parameter(rounds);
            let empty = k.transaction_barrier(32);
            let full = [32; 2].map(|arrivals| k.transaction_barrier(arrivals));
            if exchange.declares_release {
                full.iter().for_each(|full| {
                    full.with_release(empty);
                });
            }
            if exchange.assumes_order {
                full.iter().chain([&empty]).for_each(|barrier| {
                    barrier.assume_ordered();
                });
            }
            k.initialize_transaction_barriers();

            k.on(Role::Produce, || {
                k.repeat((k.value(0u32), Cursor::released(k)), |iteration, (round, free)| {
                    let free = if exchange.producer_waits { empty.wait(free) } else { free };
                    full.iter().for_each(|full| full.arrive());
                    iteration.exit_when(round.equal(rounds), (round, free));
                    (round + 1, free)
                });
            });

            k.on(Role::Consume, || {
                k.repeat((k.value(0u32), Cursor::new(k)), |iteration, (round, ready)| {
                    let [ready, _] = full.map(|full| full.wait(ready));
                    if exchange.releases_in_loop {
                        empty.arrive();
                    }
                    iteration.exit_when(round.equal(rounds), (round, ready));
                    (round + 1, ready)
                });
                if !exchange.releases_in_loop {
                    empty.arrive();
                }
            });
            Ok(())
        })
    }

    /// Step of an iteration of [`copy_loop`]. Parts of the buffer have a number.
    #[derive(Copy, Clone, Debug)]
    enum Step {
        /// Fill a part of the buffer.
        Store(u32),

        /// Copy a part to global memory.
        Copy(u32),

        /// Commit the copies.
        Commit,

        /// Wait for all copies but the ones of the latest groups.
        Wait(u32),

        /// Wait for all copies in every second iteration.
        WaitSometimes,
    }

    /// Returns a program in which one thread repeats `steps`. If `rotates` holds, then the parts trade places in every
    /// iteration.
    fn copy_loop(rotates: bool, steps: &[Step]) -> Result<Program, Error> {
        trace(|k, data, _| {
            let buffer = k.shared::<u32>(8, 16);
            k.when(k.elect(), || {
                k.repeat(k.value(0u32), |iteration, round| {
                    let part = |index: u32| match rotates {
                        true => buffer.offset(((round + index) & 1) * 4).assume_aligned(16),
                        false => buffer.offset(index * 4),
                    };
                    for step in steps {
                        match step {
                            Step::Store(index) => {
                                part(*index).store_vector([round; 4]);
                                k.proxy_fence();
                            }
                            Step::Copy(index) => part(*index).store_bulk(data, 4),
                            Step::Commit => k.commit_bulk_group(),
                            Step::Wait(remaining) => k.wait_for_bulk_reads(*remaining),
                            Step::WaitSometimes => k.when((round & 1).equal(0), || k.wait_for_bulk_reads(0)),
                        }
                    }
                    iteration.exit_when(round.equal(7), round);
                    round + 1
                });
                k.wait_for_bulk_writes(0);
            });
        })
    }

    /// Writes one number of each thread to shared memory.
    fn fill(k: KernelBuilder<'_>) -> Pointer<'_, Shared, u32> {
        let buffer = k.shared::<u32>(128, 16);
        buffer.offset(k.special(SpecialRegister::ThreadIndex)).store(1);
        buffer
    }

    #[test]
    fn test_barrier_reference_slot() {
        let reference = BarrierReference::new(0, 1, BarrierBlocks::Own);
        let word = RegisterClass::Bits32;
        let slot = Operand::Constant { r#type: ElementType::U32, bits: 3 };
        let register = Operand::Register(Register::new(1, word));

        // The slot follows the memory operand, which `position` locates.
        assert_eq!(reference.slot(&[register, register, slot]), Some(3));
        assert_eq!(reference.slot(&[slot, slot, register]), None);
    }

    #[test]
    fn test_barrier_reference_inputs() {
        let inputs = |blocks| BarrierReference::new(0, 0, blocks).inputs();
        let word = InputKind::Value(RegisterClass::Bits32);
        let shared = InputKind::Memory(AddressSpace::Shared);
        assert_eq!(inputs(BarrierBlocks::Own), [shared, word]);
        assert_eq!(inputs(BarrierBlocks::All), [shared, word]);
        assert_eq!(inputs(BarrierBlocks::Mask), [shared, word, InputKind::Register(RegisterClass::Bits16)]);
        assert_eq!(inputs(BarrierBlocks::Rank), [InputKind::Memory(AddressSpace::ClusterShared), word, word]);
    }

    #[test]
    fn test_shared_objects_initialize() {
        let mut objects = SharedObjects::default();
        let message = "the transaction barrier is used before `initialize_transaction_barriers`";
        assert_eq!(objects.validate_use(), Err(message.to_string()));

        // Each declaration takes the latest allocation.
        objects.allocate(0, 8);
        assert_eq!(objects.declare(1, 4, Location::caller()), Ok(0));
        objects.allocate(16, 16);
        assert_eq!(objects.declare(2, 1, Location::caller()), Ok(1));
        assert_eq!(objects.initialize(), Ok(vec![(4, 0), (1, 16), (1, 24)]));
        assert_eq!(objects.validate_use(), Ok(()));

        let message = "the transaction barriers are initialized more than once";
        assert_eq!(objects.initialize(), Err(message.to_string()));
        let message = "the transaction barrier is declared behind `initialize_transaction_barriers`";
        assert_eq!(objects.declare(1, 1, Location::caller()), Err(message.to_string()));
    }

    #[test]
    fn test_shared_objects_declare_release() {
        let mut objects = SharedObjects::default();
        for _ in 0..2 {
            objects.declare(1, 1, Location::caller()).unwrap();
        }
        assert_eq!(objects.declare_release(0, 1), Ok(()));
        assert!(objects.is_release(1));
        assert!(!objects.is_release(0));

        let message = "a transaction barrier cannot be its own release";
        assert_eq!(objects.declare_release(0, 0), Err(message.to_string()));
    }

    #[test]
    fn test_shared_objects_select() {
        let mut objects = SharedObjects::default();
        for slots in [2, 1] {
            objects.declare(slots, 1, Location::caller()).unwrap();
        }
        assert_eq!(objects.select(0, BarrierSelection::Rotating), Ok(()));
        assert_eq!(objects.select(0, BarrierSelection::Rotating), Ok(()));
        let message = "the same transaction barriers are used both in turn and separately";
        assert_eq!(objects.select(0, BarrierSelection::Separate), Err(message.to_string()));

        // A single barrier supports both.
        assert_eq!(objects.select(1, BarrierSelection::Rotating), Ok(()));
        assert_eq!(objects.select(1, BarrierSelection::Separate), Ok(()));
    }

    #[test]
    fn test_evaluate() {
        // All of these numbers are the parity of the warp index, so 64 threads arrive at each barrier.
        let program = trace(|k, _, _| {
            let barriers = k.transaction_barriers::<2>(64).assume_ordered();
            k.initialize_transaction_barriers();

            let warp = k.special(SpecialRegister::WarpIndex);
            let thread = k.special(SpecialRegister::ThreadIndex);
            let odd = warp & 1;
            for index in [
                odd,
                warp % 2,
                (thread >> 5) & 1,
                thread / 32 - (warp / 2) * 2,
                (((warp << 1) ^ 2) % 4 / 2) ^ 1,
                odd.not_equal(0).select(1u32, 0),
                (thread % 64).greater_than_or_equal(32).select(1u32, 0),
            ] {
                barriers.at(index).arrive();
            }
            for index in 0..2u32 {
                let _ = barriers.at(index).wait(Cursor::new(k));
            }
        });
        assert!(program.unwrap().verify(Target::Sm100a).is_ok());

        // The sum wraps around in the first warp, so nothing is known about it.
        assert_eq!(
            message(|k, _, _| {
                let barrier = initialized(k, 1);
                let position = k.special(SpecialRegister::ThreadIndex) + 32u32.wrapping_neg();
                k.when(position.equal(0), || barrier.arrive());
            }),
            "the number of arriving threads is unknown, so arrive with all threads of the warp or with one that \
             `elect` selects",
        );
    }

    #[test]
    fn test_verify_transactions() {
        let is_valid = |exchange| exchange_program(exchange).unwrap().verify(Target::Sm100a).is_ok();
        assert!(is_valid(Exchange::COMPLETE));

        // A promise replaces the release.
        let promised = Exchange { declares_release: false, assumes_order: true, ..Exchange::COMPLETE };
        assert!(is_valid(promised));

        // Only one side of a branch on which all threads agree runs, so both sides can wait with the same cursor.
        let program = trace(|k, data, _| {
            let barrier = initialized(k, 128);
            let cursor = Cursor::new(k);
            barrier.arrive();
            let is_zero = data.load().equal(0).any();
            let _ = k.when_else(is_zero, || barrier.wait(cursor), || barrier.wait(cursor));
        });
        assert!(program.unwrap().verify(Target::Sm100a).is_ok());

        // A thread that runs a loop on its own can leave it at any time. Behind a loop, the warp is complete again.
        let program = trace(|k, data, _| {
            let (buffer, barrier) = (k.shared::<u32>(4, 16), initialized(k, 128));
            let thread = k.special(SpecialRegister::WarpThreadIndex);
            k.when(k.elect(), || {
                k.repeat(k.value(0u32), |iteration, round| {
                    buffer.store_bulk(data, 4);
                    k.commit_bulk_group();
                    k.wait_for_bulk_reads(0);
                    iteration.exit_when(round.equal(thread), round);
                    round + 1
                });
            });
            k.repeat(k.value(0u32), |iteration, round| {
                iteration.exit_when(round.equal(thread), round);
                round + 1
            });
            barrier.arrive();
            let _ = barrier.wait(Cursor::new(k));
        });
        assert!(program.unwrap().verify(Target::Sm100a).is_ok());

        // Threads can fill one half of an allocation while a copy reads the other half.
        let program = trace(|k, data, _| {
            let buffer = k.shared::<u32>(256, 16);
            let (leader, thread) = (k.elect(), k.special(SpecialRegister::ThreadIndex));
            for half in 0..2 {
                buffer.offset(thread).offset(half * 128).store(thread);
                k.proxy_fence();
                k.block_barrier().join();
                k.when(leader, || buffer.offset(half * 128).store_bulk(data, 128));
                k.commit_bulk_group();
            }
            k.wait_for_bulk_reads(0);
        });
        assert!(program.unwrap().verify(Target::Sm100a).is_ok());

        // A loop can use one buffer, two parts of it in turn or a ring of buffers.
        for (rotates, steps) in [
            (false, &[Step::Store(0), Step::Copy(0), Step::Commit, Step::Wait(0)][..]),
            (false, &[Step::Wait(0), Step::Store(0), Step::Copy(0), Step::Commit]),
            (
                false,
                &[
                    Step::Wait(1),
                    Step::Store(0),
                    Step::Copy(0),
                    Step::Commit,
                    Step::Wait(1),
                    Step::Store(1),
                    Step::Copy(1),
                    Step::Commit,
                ],
            ),
            (true, &[Step::Wait(1), Step::Store(0), Step::Copy(0), Step::Commit]),
        ] {
            assert!(copy_loop(rotates, steps).unwrap().verify(Target::Sm100a).is_ok(), "{steps:?}");
        }

        // The first wait can come in a later iteration than the first arrival.
        let program = trace(|k, _, _| {
            let barrier = k.transaction_barrier(128).assume_ordered();
            k.initialize_transaction_barriers();
            k.repeat((k.value(0u32), Cursor::new(k)), |iteration, (round, ready)| {
                let next = k.when_else(round.greater_than(0), || barrier.wait(ready), || ready);
                barrier.arrive();
                iteration.exit_when(round.equal(3), (round, next));
                (round + 1, next)
            });
        });
        assert!(program.unwrap().verify(Target::Sm100a).is_ok());

        // A consumer that follows one iteration behind its producer skips the wait that would return early.
        for form in ["branch", "thread", "loop"] {
            let layout = WarpLayout::new().with_role(0..1, Role::Produce).with_role(1..2, Role::Consume);
            let program = Program::trace(&KernelSignature::new("late"), &layout, |k| {
                let empty = k.transaction_barrier(1);
                let full = k.transaction_barrier(32).with_release(empty);
                k.initialize_transaction_barriers();
                k.on(Role::Produce, || {
                    k.repeat((k.value(0u32), Cursor::released(k)), |iteration, (round, free)| {
                        let next = empty.wait(free);
                        full.arrive();
                        iteration.exit_when(round.equal(3), (round, next));
                        (round + 1, next)
                    });
                });
                k.on(Role::Consume, || {
                    let leader = k.elect();
                    k.repeat((k.value(0u32), Cursor::released(k)), |iteration, (round, ready)| {
                        let follows = round.greater_than(0);
                        let consume = |ready| {
                            let next = full.wait(ready);
                            k.when(leader, || empty.arrive());
                            next
                        };
                        match form {
                            "branch" => k.when(follows, || {
                                let _ = consume(ready);
                            }),
                            "thread" => k.when(leader & follows, || {
                                let _ = full.wait(ready);
                                empty.arrive();
                            }),
                            _ => {
                                k.repeat((round.minimum(1), ready), |iteration, (remaining, ready)| {
                                    iteration.exit_when(remaining.equal(0), (remaining, ready));
                                    (remaining - 1, consume(ready))
                                });
                            }
                        }
                        iteration.exit_when(round.equal(4), (round, ready));
                        (round + 1, ready.next())
                    });
                });
                Ok(())
            });
            assert!(program.unwrap().verify(Target::Sm100a).is_ok(), "{form}");
        }

        // The last iteration can have its own wait, copy or end of the kernel.
        let program = trace(|k, _, _| {
            let barrier = k.transaction_barrier(128).assume_ordered();
            k.initialize_transaction_barriers();
            k.repeat((k.value(0u32), Cursor::new(k)), |iteration, (round, ready)| {
                k.when(round.equal(3), || {
                    barrier.arrive();
                    iteration.exit((round, barrier.wait(ready)));
                });
                barrier.arrive();
                (round + 1, barrier.wait(ready))
            });
        });
        assert!(program.unwrap().verify(Target::Sm100a).is_ok());
        let program = trace(|k, data, _| {
            let buffer = k.shared::<u32>(4, 16);
            k.when(k.elect(), || {
                k.repeat(k.value(0u32), |iteration, round| {
                    k.when(round.equal(3), || {
                        buffer.store_bulk(data, 4);
                        k.commit_bulk_group();
                        iteration.exit(round);
                    });
                    buffer.store(round);
                    k.proxy_fence();
                    round + 1
                });
                k.wait_for_bulk_writes(0);
            });
        });
        assert!(program.unwrap().verify(Target::Sm100a).is_ok());
        let program = trace(|k, data, _| {
            let buffer = k.shared::<u32>(4, 16);
            k.when(data.load().equal(0).any(), || {
                buffer.store(1);
                k.retire();
            });
            k.when(k.elect(), || {
                buffer.store_bulk(data, 4);
                k.commit_bulk_group();
                k.wait_for_bulk_writes(0);
            });
        });
        assert!(program.unwrap().verify(Target::Sm100a).is_ok());
    }

    #[test]
    fn test_verify_transactions_arrivals() {
        assert_eq!(
            message(|k, _, _| initialized(k, 4).arrive()),
            "the declared number of arrivals per generation is 4, but the actual number is 128 (128 from role `()`)",
        );
        assert_eq!(
            message(|k, _, _| {
                let barriers = k.transaction_barriers::<2>(64);
                k.initialize_transaction_barriers();
                barriers.at(k.special(SpecialRegister::WarpIndex).equal(0).select(0u32, 1)).arrive();
            }),
            "the declared number of arrivals per generation is 64, but the actual number at index 0 is 32 (32 from \
             role `()`)",
        );
        assert_eq!(
            message(|k, _, _| {
                let barrier = initialized(k, 128);
                barrier.arrive();
                k.when(k.elect(), || barrier.arrive());
            }),
            "the number of arriving threads of the warp is 1 here but 32 elsewhere, and every generation needs the \
             same arrivals",
        );
        assert_eq!(
            message(|k, _, _| {
                let _ = initialized(k, 128).wait(Cursor::new(k));
            }),
            "the wait never ends because no thread arrives at the transaction barrier",
        );
        assert_eq!(
            message(|k, data, _| {
                let barriers = k.transaction_barriers::<2>(128);
                k.initialize_transaction_barriers();
                barriers.at(data.load()).arrive();
            }),
            "the index of the transaction barrier must be a constant or follow from `SpecialRegister::WarpIndex`",
        );
        assert_eq!(
            message(|k, _, _| {
                let barriers = k.transaction_barriers::<2>(128);
                k.initialize_transaction_barriers();
                barriers.at(k.special(SpecialRegister::WarpIndex)).arrive();
            }),
            "there is no transaction barrier 2 among 2",
        );

        // Threads that have left a loop or ended the kernel do not arrive.
        let unknown = "the number of arriving threads is unknown, so arrive with all threads of the warp or with one \
                       that `elect` selects";
        assert_eq!(
            message(|k, _, _| {
                let barrier = initialized(k, 64);
                k.when(k.special(SpecialRegister::WarpThreadIndex).less_than(16), || barrier.arrive());
            }),
            unknown,
        );
        assert_eq!(
            message(|k, _, _| {
                let (barrier, thread) = (initialized(k, 128), k.special(SpecialRegister::WarpThreadIndex));
                k.repeat(k.value(0u32), |iteration, round| {
                    k.when(thread.equal(round), || iteration.exit(round));
                    barrier.arrive();
                    round + 1
                });
            }),
            unknown,
        );
        assert_eq!(
            message(|k, data, _| {
                let (barrier, thread) = (initialized(k, 128), k.special(SpecialRegister::WarpThreadIndex));
                let is_zero = data.load().equal(0).any();
                k.repeat(k.value(0u32), |iteration, round| {
                    barrier.arrive();
                    k.when(is_zero, || iteration.exit_when(thread.equal(round), round));
                    round + 1
                });
            }),
            unknown,
        );
        assert_eq!(
            message(|k, _, _| {
                let (barrier, thread) = (initialized(k, 128), k.special(SpecialRegister::WarpThreadIndex));
                k.repeat(k.value(0u32), |outer, round| {
                    k.repeat(k.value(0u32), |inner, step| {
                        outer.exit_when(thread.equal(round), round);
                        inner.exit_when(step.equal(1), step);
                        step + 1
                    });
                    barrier.arrive();
                    round + 1
                });
            }),
            unknown,
        );
        assert_eq!(
            message(|k, _, _| {
                let barrier = initialized(k, 128);
                k.when(k.special(SpecialRegister::WarpThreadIndex).less_than(7), || k.retire());
                barrier.arrive();
            }),
            unknown,
        );
        assert_eq!(
            message(|k, _, _| {
                let (barrier, leader) = (initialized(k, 4), k.elect());
                k.when(leader, || k.retire());
                k.when(leader, || barrier.arrive());
            }),
            unknown,
        );

        // The same holds for complete warps.
        assert_eq!(
            message(|k, _, _| {
                let (barrier, warp) = (initialized(k, 128), k.special(SpecialRegister::WarpIndex));
                k.repeat(k.value(0u32), |iteration, round| {
                    k.when(warp.equal(0), || iteration.exit(round));
                    barrier.arrive();
                    iteration.exit_when(round.equal(3), round);
                    round + 1
                });
            }),
            "the declared number of arrivals per generation is 128, but the actual number is 96 (96 from role `()`)",
        );
        let layout = WarpLayout::new().with_role(0..1, Role::Produce).with_role(1..2, Role::Consume);
        let program = Program::trace(&KernelSignature::new("retirement"), &layout, |k| {
            let barrier = initialized(k, 64);
            k.on(Role::Produce, || k.retire());
            k.on(Role::Consume, || {});
            barrier.arrive();
            Ok(())
        });
        assert_eq!(
            error(program).2,
            "the declared number of arrivals per generation is 64, but the actual number is 32 (32 from role \
             `Consume`)",
        );
    }

    #[test]
    fn test_verify_transactions_waits() {
        assert_eq!(
            message(|k, _, _| {
                let barrier = initialized(k, 128);
                barrier.arrive();
                k.when(k.special(SpecialRegister::WarpThreadIndex).less_than(16), || {
                    let _ = barrier.wait(Cursor::new(k));
                });
            }),
            "either all threads of the warp or a single one must wait for a transaction barrier",
        );
        assert_eq!(
            message(|k, _, _| {
                let barrier = initialized(k, 128);
                for _ in 0..2 {
                    barrier.arrive();
                    let _ = barrier.wait(Cursor::new(k));
                }
            }),
            "an earlier wait used the same cursor, so continue with the cursor that it returned",
        );

        // Neither a cursor from outside the loop nor one that the state passes on unchanged makes progress.
        for carried in [false, true] {
            assert_eq!(
                message(|k, _, _| {
                    let barrier = initialized(k, 128);
                    let first = Cursor::new(k);
                    k.repeat((k.value(0u32), first), |iteration, (round, cursor)| {
                        barrier.arrive();
                        let _ = barrier.wait(if carried { cursor } else { first });
                        iteration.exit_when(round.equal(3), (round, cursor));
                        (round + 1, cursor)
                    });
                }),
                "every iteration waits for the same generation, so carry the cursor in the state of the loop and \
                 continue with the one that the wait returns",
            );
        }

        // The first waits must match the first generation. A warp can block itself or wait for one that waits for it.
        // If both roles start with the other cursor, the consumer uses the state from before the loop, which is valid.
        let endless = "the wait never ends because the arrivals for it follow waits that depend on it. The first wait \
                       for a free slot starts with `Cursor::released`";
        assert_eq!(
            message(|k, _, _| {
                let barrier = initialized(k, 128);
                let _ = barrier.wait(Cursor::new(k));
                barrier.arrive();
            }),
            endless,
        );
        let pipeline = |blocks: bool, passes: bool, promises: bool| {
            let layout = WarpLayout::new().with_role(0..1, Role::Produce).with_role(1..2, Role::Consume);
            Program::trace(&KernelSignature::new("pipeline"), &layout, |k| {
                let empty = k.transaction_barriers::<2>(32);
                let full = k.transaction_barriers::<2>(1).with_release(empty);
                let full = if promises { full.assume_ordered() } else { full };
                k.initialize_transaction_barriers();
                let cursor = |released: bool| if released { Cursor::released(k) } else { Cursor::new(k) };

                k.on(Role::Produce, || {
                    let leader = k.elect();
                    k.repeat((k.value(0u32), cursor(!blocks)), |iteration, (round, free)| {
                        let next = empty.wait(free);
                        k.when(leader, || full.slot(free).arrive());
                        iteration.exit_when(round.equal(3), (round, next));
                        (round + 1, next)
                    });
                });
                k.on(Role::Consume, || {
                    k.repeat((k.value(0u32), cursor(passes)), |iteration, (round, ready)| {
                        let next = full.wait(ready);
                        empty.slot(ready).arrive();
                        iteration.exit_when(round.equal(3), (round, next));
                        (round + 1, next)
                    });
                });
                Ok(())
            })
        };
        for (blocks, passes, promises) in [(false, false, false), (true, true, false), (false, true, true)] {
            assert!(pipeline(blocks, passes, promises).unwrap().verify(Target::Sm100a).is_ok());
        }
        let (_, role, message_of_producer) = error(pipeline(true, false, false));
        assert_eq!((role.as_deref(), message_of_producer.as_str()), (Some("Produce"), endless));
        let (_, role, message_of_consumer) = error(pipeline(false, true, false));
        let early = "the first wait returns before anything has arrived. Start with `Cursor::new`, or promise the \
                     order with `assume_ordered` if the role needs nothing the first time";
        assert_eq!((role.as_deref(), message_of_consumer.as_str()), (Some("Consume"), early));

        // A promised order does not replace the wait. Slots of a ring share their waits, but separate barriers do not.
        let unread = |index: &str, message: String| {
            let start =
                format!("no role waits for this transaction barrier{index}, so nothing can rely on the arrival at `");
            assert!(message.starts_with(&start) && message.contains(file!()), "{message}");
            assert!(message.ends_with("`. Call `wait` before using what the arrival announces"), "{message}");
        };
        let exchange =
            Exchange { declares_release: false, assumes_order: true, producer_waits: false, releases_in_loop: true };
        unread("", error(exchange_program(exchange)).2);
        unread(
            " with index 1",
            message(|k, _, _| {
                let barriers = k.transaction_barriers::<2>(128);
                k.initialize_transaction_barriers();
                barriers.at(0u32).arrive();
                barriers.at(1u32).arrive();
                let _ = barriers.at(0u32).wait(Cursor::new(k));
            }),
        );
    }

    #[test]
    fn test_verify_transactions_bytes() {
        let load = |expected: u32, transferred: u32| {
            message(move |k, data, _| {
                let (buffer, barrier) = (k.shared::<u32>(64, 16), initialized(k, 1));
                k.when(k.special(SpecialRegister::ThreadIndex).equal(0), || {
                    barrier.arrive_expecting(expected);
                    buffer.load_bulk(data, transferred, barrier);
                });
            })
        };
        assert_eq!(load(256, 32), "arrivals expect 256 bytes, but copies transfer 128 bytes");

        assert_eq!(
            message(|k, _, _| initialized(k, 128).arrive_expecting(16)),
            "several threads would expect the bytes, so select one with `elect` and `when`",
        );
        assert_eq!(
            message(|k, data, _| {
                let (buffer, barrier) = (k.shared::<u32>(64, 16), initialized(k, 1));
                buffer.load_bulk(data, 64, barrier);
            }),
            "several threads would issue the copy, so select one with `elect` and `when`",
        );
    }

    #[test]
    fn test_verify_transactions_order() {
        let message = |exchange| error(exchange_program(exchange)).2;
        assert_eq!(
            message(Exchange { declares_release: false, ..Exchange::COMPLETE }),
            "the transaction barrier is used repeatedly, so name the barrier at which its consumers release a \
             generation with `with_release`, or promise the order with `assume_ordered`",
        );
        assert_eq!(
            message(Exchange { producer_waits: false, ..Exchange::COMPLETE }),
            "a role can fill a slot again before its release, so consumers can be overtaken. Wait for each release in \
             the loop that fills the slots, or promise the order with `assume_ordered`",
        );

        let release_error = error(exchange_program(Exchange { releases_in_loop: false, ..Exchange::COMPLETE }));
        let expected = "the role does not arrive at a release as often as it waits for this transaction barrier, so a \
                        producer could overtake it. Release every generation in the loop that waits for it, or promise \
                        the order with `assume_ordered`";
        let role = Some("Consume".to_string());
        assert_eq!(release_error, ("mbarrier.try_wait".to_string(), role, expected.to_string()));

        // Four warps fill the slot, and only the first one waits for its release. The others can run ahead unless they
        // wait for the generation that needs the first one.
        let program = |others_wait: bool| {
            trace(|k, _, _| {
                let empty = k.transaction_barrier(128);
                let full = k.transaction_barrier(128).with_release(empty);
                k.initialize_transaction_barriers();

                let is_first = k.special(SpecialRegister::WarpIndex).equal(0);
                let state = (k.value(0u32), Cursor::released(k), Cursor::new(k));
                k.repeat(state, |iteration, (round, free, ready)| {
                    k.when(is_first, || {
                        let _ = empty.wait(free);
                    });
                    full.arrive();
                    if others_wait {
                        k.when(!is_first, || {
                            let _ = full.wait(ready);
                        });
                    }
                    empty.arrive();

                    let state = (round + 1, free.next(), ready.next());
                    iteration.exit_when(round.equal(3), state);
                    state
                });
            })
        };
        assert!(program(true).unwrap().verify(Target::Sm100a).is_ok());
        assert!(error(program(false)).2.starts_with("a role can fill a slot again before its release"));
    }

    #[test]
    fn test_verify_transactions_proxy_fences() {
        assert_eq!(
            message(|k, data, _| {
                let buffer = fill(k);
                k.block_barrier().join();
                k.when(k.elect(), || buffer.store_bulk(data, 128));
            }),
            "asynchronous hardware does not see ordinary stores to this shared memory before the storing threads call \
             `proxy_fence`",
        );
        assert_eq!(
            message(|k, data, _| {
                let buffer = fill(k);
                k.proxy_fence();
                k.when(k.elect(), || buffer.store_bulk(data, 128));
            }),
            "other threads may not have finished their stores to this shared memory, so join all warps of the role \
             after the `proxy_fence`",
        );

        // A transaction barrier at which only one thread arrives does not join the others.
        assert_eq!(
            cluster_message(|k, barrier| {
                // Selecting a thread also joins the warp, so it comes before the stores.
                let leader = k.elect();
                let buffer = fill(k);
                k.proxy_fence();
                k.when(leader, || {
                    barrier.arrive();
                    let _ = barrier.wait(Cursor::new(k));
                    buffer.send_bulk(buffer.in_cluster_block(0), 32, barrier.in_cluster_block(0));
                });
            }),
            "other threads may not have finished their stores to this shared memory, so join all warps of the role \
             after the `proxy_fence`",
        );

        // Stores through pointers from a branch and from the state of a loop count as well.
        assert_eq!(
            message(|k, data, _| {
                let buffer = k.shared::<u32>(64, 16);
                let half = k.when_else(data.load().equal(0), || buffer, || buffer.offset(32));
                let (_, end) = k.repeat((k.value(0u32), half), |iteration, (round, next)| {
                    iteration.exit_when(round.equal(7), (round, next));
                    (round + 1, next.offset(4))
                });
                end.store(1);
                k.block_barrier().join();
                k.when(k.elect(), || buffer.store_bulk(data, 64));
            }),
            "asynchronous hardware does not see ordinary stores to this shared memory before the storing threads call \
             `proxy_fence`",
        );

        // So do stores of the previous iteration.
        assert_eq!(
            message(|k, data, _| {
                let buffer = k.shared::<u32>(4, 16);
                k.when(k.elect(), || {
                    k.repeat(k.value(0u32), |iteration, round| {
                        buffer.store_bulk(data, 4);
                        k.commit_bulk_group();
                        k.wait_for_bulk_writes(0);
                        iteration.exit_when(round.equal(3), round);
                        buffer.store(round);
                        round + 1
                    });
                });
            }),
            "asynchronous hardware does not see ordinary stores to this shared memory before the storing threads call \
             `proxy_fence`",
        );

        // The rank of the block decides which of two allocations a pointer names.
        let exchange = |fences: bool, joins: bool| {
            let layout = WarpLayout::uniform(1).with_blocks_per_cluster(2);
            Program::trace(&KernelSignature::new("exchange"), &layout, |k| {
                let (kept, outgoing) = (k.shared::<u32>(64, 16), k.shared::<u32>(32, 16));
                let received = initialized(k, 1);
                let (leader, thread) = (k.elect(), k.special(SpecialRegister::WarpThreadIndex));
                let rank = k.special(SpecialRegister::ClusterBlockRank);
                for half in 0..2 {
                    let target = k.when_else(rank.equal(half), || kept.offset(half * 32), || outgoing);
                    target.offset(thread).store(half);
                }
                if fences {
                    k.proxy_fence();
                }
                if joins {
                    k.warp_barrier();
                }

                k.when(leader, || {
                    let peer = rank ^ 1;
                    let barrier = received.in_cluster_block(peer);
                    barrier.arrive_expecting(128);
                    outgoing.send_bulk(kept.in_cluster_block(peer).offset(rank * 32), 32, barrier);
                });
                let _ = received.wait(Cursor::new(k));
                Ok(())
            })
        };
        assert!(exchange(true, true).unwrap().verify(Target::Sm100a).is_ok());
        assert_eq!(
            error(exchange(false, true)).2,
            "asynchronous hardware does not see ordinary stores to this shared memory before the storing threads call \
             `proxy_fence`",
        );
        assert_eq!(
            error(exchange(true, false)).2,
            "other threads may not have finished their stores to this shared memory, so join all warps of the role \
             after the `proxy_fence`",
        );
    }

    #[test]
    fn test_verify_transactions_bulk_groups() {
        assert_eq!(
            message(|k, data, _| k.when(k.elect(), || k.shared::<u32>(4, 16).store_bulk(data, 4))),
            "no `commit_bulk_group` follows this copy, so no wait can cover it",
        );
        assert_eq!(
            message(|k, data, _| {
                k.when(k.elect(), || {
                    k.shared::<u32>(4, 16).store_bulk(data, 4);
                    k.commit_bulk_group();
                    k.wait_for_bulk_reads(1);
                });
            }),
            "the thread can end before this copy has finished, so call `wait_for_bulk_writes(0)`",
        );

        // The wait must cover both sides of a branch.
        assert_eq!(
            message(|k, data, _| {
                k.when(k.elect(), || {
                    k.shared::<u32>(4, 16).store_bulk(data, 4);
                    k.commit_bulk_group();
                    k.when(data.load().equal(0), || k.wait_for_bulk_reads(0));
                });
            }),
            "the thread can end before this copy has finished, so call `wait_for_bulk_writes(0)`",
        );

        // The store can use the pointer of the copy or another one into the same allocation, or it can follow a loop
        // that the thread leaves before the wait.
        let overwritten = [
            message(|k, data, _| {
                let buffer = k.shared::<u32>(4, 16);
                k.when(k.elect(), || {
                    buffer.store_bulk(data, 4);
                    k.commit_bulk_group();
                    buffer.store(1);
                });
            }),
            message(|k, data, _| {
                let (buffer, thread) = (k.shared::<u32>(32, 16), k.special(SpecialRegister::WarpThreadIndex));
                k.when(k.elect(), || {
                    buffer.store_bulk(data, 32);
                    k.commit_bulk_group();
                    buffer.offset(thread).store(1);
                });
            }),
            message(|k, data, _| {
                let buffer = k.shared::<u32>(32, 16);
                k.when(k.elect(), || {
                    buffer.store_bulk(data, 4);
                    k.commit_bulk_group();
                    buffer.offset(data.load()).store(1);
                });
            }),
            message(|k, data, _| {
                let buffer = k.shared::<u32>(4, 16);
                k.when(k.elect(), || {
                    k.repeat(k.value(0u32), |iteration, round| {
                        buffer.store_bulk(data, 4);
                        k.commit_bulk_group();
                        iteration.exit_when(round.equal(3), round);
                        k.wait_for_bulk_reads(0);
                        round + 1
                    });
                    buffer.store(1);
                });
            }),
        ];
        for message in overwritten {
            assert!(message.starts_with("the bulk copy at `") && message.contains(file!()), "{message}");
            assert!(
                message.ends_with(
                    "` may still read this shared memory, so commit it and call `wait_for_bulk_reads` first"
                ),
                "{message}",
            );
        }

        // The store can also belong to the next iteration. A wait helps only if it follows the commit, covers the
        // copy, precedes the store and runs in every iteration.
        let end = "` may still read this shared memory in the next iteration, so commit it and call \
                   `wait_for_bulk_reads` in the loop";
        for (rotates, steps) in [
            (false, &[Step::Store(0), Step::Wait(0), Step::Copy(0), Step::Commit][..]),
            (false, &[Step::Store(0), Step::Copy(0), Step::Wait(0), Step::Commit]),
            (false, &[Step::Store(0), Step::Copy(0), Step::Commit, Step::Wait(1)]),
            (false, &[Step::Store(0), Step::Copy(0), Step::Commit, Step::WaitSometimes]),
            (false, &[Step::WaitSometimes, Step::Store(0), Step::Copy(0), Step::Commit]),
            (false, &[Step::Wait(1), Step::Store(0), Step::Copy(0), Step::Store(1), Step::Copy(1), Step::Commit]),
            (true, &[Step::Store(0), Step::Copy(0), Step::Commit]),
        ] {
            let message = error(copy_loop(rotates, steps)).2;
            assert!(message.starts_with("the bulk copy at `") && message.ends_with(end), "{steps:?}: {message}");
        }

        // The loop can also carry the pointer.
        for distance in [0, 4] {
            let overwritten = message(|k, data, _| {
                let buffer = k.shared::<u32>(16, 16);
                k.when(k.elect(), || {
                    k.repeat((k.value(0u32), buffer), |iteration, (round, next)| {
                        next.store(round);
                        k.proxy_fence();
                        next.assume_aligned(16).store_bulk(data, 4);
                        k.commit_bulk_group();
                        iteration.exit_when(round.equal(3), (round, next));
                        (round + 1, next.offset(distance))
                    });
                    k.wait_for_bulk_reads(0);
                });
            });
            assert!(overwritten.ends_with(end), "{overwritten}");
        }

        let other_thread = message(|k, data, _| {
            k.when(k.elect(), || k.shared::<u32>(4, 16).store_bulk(data, 4));
            k.when(k.special(SpecialRegister::WarpThreadIndex).equal(1), || k.commit_bulk_group());
        });
        assert!(other_thread.starts_with("bulk groups belong to a thread, but the copy at `"));
        assert!(other_thread.ends_with("` was issued under another predicate"));
    }

    #[test]
    fn test_verify_transactions_clusters() {
        assert_eq!(
            cluster_message(|k, barrier| k.when(k.elect(), || barrier.in_cluster_block(2).arrive())),
            "there is no block 2 in a cluster with 2 blocks",
        );
        assert_eq!(
            cluster_message(|k, barrier| {
                let rank = k.special(SpecialRegister::BlockIndex(Axis::X)) & 1;
                k.when(k.elect(), || barrier.in_cluster_block(rank).arrive());
            }),
            "the rank or mask of other blocks must be a constant or follow from `SpecialRegister::ClusterBlockRank`",
        );
        assert_eq!(
            cluster_message(|k, barrier| {
                let rank = k.special(SpecialRegister::ClusterBlockRank);
                k.when(k.elect() & rank.equal(0), || barrier.arrive());
                k.when(k.elect(), || barrier.in_cluster_block(0).arrive());
            }),
            "the declared number of arrivals per generation is 1, but the actual number in block 0 of the cluster is 2 \
             (2 from role `()`)",
        );
        assert_eq!(
            cluster_message(|k, barrier| {
                let (buffer, rank) = (k.shared::<u32>(32, 16), k.special(SpecialRegister::ClusterBlockRank));
                k.when(k.elect(), || {
                    buffer.send_bulk(buffer.in_cluster_block(rank), 32, barrier.in_cluster_block(rank ^ 1));
                });
            }),
            "the bytes arrive in another block than the one whose transaction barrier counts them",
        );
    }

    #[test]
    fn test_verify_transactions_tensor_cores() {
        // One thread of the only warp issues products and commits.
        let several = "several threads would control the tensor cores, so select one with `elect` and `when`";
        let commit = |guard: fn(KernelBuilder<'_>) -> Predicate<'_>| {
            let program = Program::trace(&KernelSignature::new("test"), &WarpLayout::uniform(1), |k| {
                let (memory, barrier) = (k.tensor_memory(TensorCoreGroup::Block), initialized(k, 1));
                k.when(guard(k), || memory.commit(barrier));
                let _ = barrier.wait(Cursor::new(k));
                Ok(())
            });
            program.unwrap().verify(Target::Sm100a).map(|_| ()).map_err(|error| error.to_string())
        };
        assert_eq!(commit(|k| k.elect()), Ok(()));
        assert!(commit(|k| k.predicate(true)).unwrap_err().ends_with(several));
        assert!(commit(|k| !k.elect()).unwrap_err().ends_with(several));

        let shared = "one warp of a block executes this instruction, so call this function in the program of a role \
                      with one warp";
        assert_eq!(
            message(|k, _, _| {
                let (memory, barrier) = (k.tensor_memory(TensorCoreGroup::Block), initialized(k, 4));
                k.when(k.elect(), || memory.commit(barrier));
            }),
            shared,
        );
        assert_eq!(
            message(|k, _, _| {
                let memory = k.tensor_memory(TensorCoreGroup::Block);
                memory.allocate();
                memory.release();
            }),
            shared,
        );

        // One block commits for a pair, but both of them give up the permit.
        assert_eq!(
            cluster_message(|k, barrier| {
                let memory = k.tensor_memory(TensorCoreGroup::BlockPair);
                k.when(k.elect(), || memory.commit(barrier));
            }),
            "one block of a pair executes this instruction for both, so guard it with a comparison of \
             `SpecialRegister::ClusterBlockRank`",
        );
        assert_eq!(
            cluster_message(|k, _| {
                let memory = k.tensor_memory(TensorCoreGroup::BlockPair);
                memory.allocate();
                k.when(k.special(SpecialRegister::ClusterBlockRank).equal(0), || memory.relinquish_permit());
                memory.release();
            }),
            "both blocks of a pair execute this instruction together, but the rank of a block guards it",
        );
    }
}
