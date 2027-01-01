//! Checks of the complete program that will be emitted.
//!
//! The verifier walks the structured program once in execution order and repeats loop bodies until its facts are
//! stable. It tracks which registers have a value on every path and how far their values can differ between threads
//! (i.e., their variation). Control that depends on a value has the variation of that value. Instructions that make
//! threads wait for each other are legal only where all participants follow the same path.

use std::collections::{HashMap, HashSet};
use std::mem::replace;
use std::panic::Location;

use crate::kernels::ptx::emission::{Ptx, PtxVersion};
use crate::kernels::ptx::errors::Error;
use crate::kernels::ptx::instructions::{Effect, InputKind, Instruction, Operand, Register, Variation};
use crate::kernels::ptx::invariant_loads::verify_invariant_loads;
use crate::kernels::ptx::programs::{BarrierKind, Program, Region, Statement, StatementKind};
use crate::kernels::ptx::signatures::KernelSignature;
use crate::kernels::ptx::targets::{Capability, Target};
use crate::kernels::ptx::tensor_lifetimes::verify_tensor_memory;
use crate::kernels::ptx::transactions::verify_transactions;

/// Resources that a launch of a program must provide for each block.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResourceReport {
    /// Number of threads.
    threads: u32,

    /// Number of blocks that launch together.
    blocks_per_cluster: u32,

    /// Number of registers of each thread at launch, or [`None`] if the assembler chooses it.
    initial_registers: Option<u32>,

    /// Number of registers of each thread in each warpgroup after its request, or no elements without requests.
    warpgroup_registers: Vec<u32>,

    /// Dynamic shared memory in bytes.
    shared_bytes: u32,

    /// Private memory that the program allocates for each thread, in bytes. The assembler can add more for spills.
    local_bytes: u32,

    /// Number of named barriers.
    named_barriers: u32,
}

impl ResourceReport {
    /// Returns the number of threads in a block.
    pub fn threads(&self) -> u32 {
        self.threads
    }

    /// Returns the number of blocks that launch together.
    pub fn blocks_per_cluster(&self) -> u32 {
        self.blocks_per_cluster
    }

    /// Returns the number of registers of each thread at launch, or [`None`] if the assembler chooses it.
    pub fn initial_registers(&self) -> Option<u32> {
        self.initial_registers
    }

    /// Returns the requested number of registers of each thread in each warpgroup, or no elements without requests.
    pub fn warpgroup_registers(&self) -> &[u32] {
        &self.warpgroup_registers
    }

    /// Returns the dynamic shared memory of a block in bytes.
    pub fn shared_bytes(&self) -> u32 {
        self.shared_bytes
    }

    /// Returns the private memory that the program allocates for each thread, in bytes.
    pub fn local_bytes(&self) -> u32 {
        self.local_bytes
    }

    /// Returns the number of named barriers.
    pub fn named_barriers(&self) -> u32 {
        self.named_barriers
    }
}

/// Program that passed all checks for one target. Create it with [`Program::verify`].
#[derive(Clone, Debug)]
pub struct VerifiedProgram {
    /// Checked program.
    program: Program,

    /// Architecture whose rules the program satisfies.
    target: Target,

    /// Branches on which all threads of a warp agree.
    uniform_branches: HashSet<u32>,

    /// Instruction with the newest PTX requirement and that requirement, or [`None`] if no instruction needs a newer
    /// version than the target.
    requirement: Option<(PtxVersion, String)>,
}

impl VerifiedProgram {
    /// Checks `program` for `target`.
    pub(super) fn new(program: Program, target: Target) -> Result<Self, Error> {
        let roles = program.assignments().roles().len();
        let mut verifier = Verifier {
            program: &program,
            target,
            variations: HashMap::new(),
            uniform_branches: HashSet::new(),
            requirement: None,
            role: None,
            dispatched: false,
            live: vec![true; roles],
            departed: Variation::Block,
            retires: false,
            loops: vec![],
            arrivals: HashMap::new(),
        };

        verifier.verify_layout()?;
        verifier.verify_region(program.body(), Variation::Block)?;
        verifier.verify_barriers()?;
        if !verifier.dispatched && !program.assignments().warpgroup_registers().is_empty() {
            let message = "the layout requests registers for warpgroups, but no role has a program".to_string();
            return Err(Error::InvalidLayout { message });
        }

        let Verifier { uniform_branches, requirement, .. } = verifier;
        verify_invariant_loads(&program)?;
        verify_tensor_memory(&program, &uniform_branches)?;
        verify_transactions(&program, &uniform_branches)?;
        Ok(Self { target, uniform_branches, requirement, program })
    }

    /// Returns the exported name and parameters.
    pub fn signature(&self) -> &KernelSignature {
        self.program.signature()
    }

    /// Returns the architecture whose rules the program satisfies.
    pub fn target(&self) -> Target {
        self.target
    }

    /// Returns the resources that a launch must provide.
    pub fn resources(&self) -> ResourceReport {
        let assignments = self.program.assignments();
        ResourceReport {
            threads: assignments.threads(),
            blocks_per_cluster: assignments.blocks_per_cluster(),
            initial_registers: assignments.initial_registers(),
            warpgroup_registers: assignments.warpgroup_registers().to_vec(),
            shared_bytes: self.program.shared().bytes(),
            local_bytes: self.program.local().bytes(),
            named_barriers: self.program.barriers().len() as u32,
        }
    }

    /// Returns the first PTX version that accepts the target and every instruction.
    pub fn ptx_version(&self) -> PtxVersion {
        self.requirement.as_ref().map_or(self.target.ptx_version(), |(version, _)| *version)
    }

    /// Emits the program as a PTX module. The default version is [`Self::ptx_version`], which lets the oldest possible
    /// assembler accept the module.
    ///
    /// # Errors
    ///
    /// Returns [`Error::UnsupportedVersion`] if `version` is older than the target or an instruction requires.
    pub fn emit(&self, version: Option<PtxVersion>) -> Result<Ptx, Error> {
        let version = version.unwrap_or(self.ptx_version());
        self.validate_version(version, &format!("PTX {version} is too old"))?;
        Ok(Ptx::new(self, version))
    }

    /// Checks that the target and every instruction exist in a PTX version. The error starts with `context`.
    pub(super) fn validate_version(&self, version: PtxVersion, context: &str) -> Result<(), Error> {
        if version >= self.ptx_version() {
            return Ok(());
        }

        let reason = match &self.requirement {
            Some((required, instruction)) => format!("{instruction} needs PTX {required}"),
            None => format!("target `{}` needs PTX {}", self.target, self.target.ptx_version()),
        };

        Err(Error::UnsupportedVersion { message: format!("{context} because {reason}") })
    }

    /// Returns the checked program.
    pub(super) fn program(&self) -> &Program {
        &self.program
    }

    /// Returns whether all threads of a warp take the same side of the branch that the statement records.
    pub(super) fn is_uniform(&self, statement: u32) -> bool {
        self.uniform_branches.contains(&statement)
    }
}

/// Facts about a loop whose body is being checked.
struct LoopFacts {
    /// Number that exits name.
    index: u32,

    /// Variation of the decision to leave the loop so far.
    departed: Variation,

    /// Variation of each value that leaves the loop, or [`None`] before the first exit.
    outputs: Option<Vec<Variation>>,
}

/// Facts that hold at the current position of a walk over a program.
struct Verifier<'o> {
    /// Program to check.
    program: &'o Program,

    /// Architecture whose rules the program must satisfy.
    target: Target,

    /// Variation of every register that has a value at this position.
    variations: HashMap<Register, Variation>,

    /// Branches on which all threads of a warp agree.
    uniform_branches: HashSet<u32>,

    /// Newest PTX requirement beyond that of the target so far, with a description of its instruction.
    requirement: Option<(PtxVersion, String)>,

    /// Position of the role whose program is being checked.
    role: Option<usize>,

    /// Whether an earlier statement divided the block into roles.
    dispatched: bool,

    /// Whether the warps of each role still execute the kernel.
    live: Vec<bool>,

    /// Variation of the decision of some threads to end the kernel before this position.
    departed: Variation,

    /// Whether some path of the current role ends the kernel.
    retires: bool,

    /// Enclosing loops from the outermost to the innermost.
    loops: Vec<LoopFacts>,

    /// First arrival of each role at each barrier with its PTX name, except where all participants arrive together.
    arrivals: HashMap<(usize, usize), (String, &'static Location<'static>)>,
}

impl Verifier<'_> {
    /// Checks that the target provides the resources that the layout and the allocations need.
    fn verify_layout(&self) -> Result<(), Error> {
        let bytes = self.program.shared().bytes();
        let limit = self.target.maximum_shared_bytes();
        if bytes > limit {
            let message =
                format!("a block needs {} bytes of shared memory, but `{}` has only {}", bytes, self.target, limit);
            return Err(Error::InvalidLayout { message });
        }

        let capability = Capability::RegisterRequests;
        if !self.program.assignments().warpgroup_registers().is_empty() && !self.target.supports(capability) {
            let message = format!("the layout needs {}, which `{}` does not have", capability, self.target);
            return Err(Error::InvalidLayout { message });
        }

        Ok(())
    }

    /// Checks the statements of a region that threads reach under a decision with variation `control`. Registers that
    /// the region defines have no value behind it.
    fn verify_region(&mut self, region: &Region, control: Variation) -> Result<Vec<Variation>, Error> {
        let mut defined = Vec::new();
        for statement in region.statements() {
            self.verify_statement(statement, control, &mut defined)?;
        }

        let results = region.results().iter().map(|operand| self.variation(*operand)).collect::<Option<Vec<_>>>();
        for register in defined {
            self.variations.remove(&register);
        }

        // The builder creates results from handles of the region, so only a leaked handle can be undefined.
        results.ok_or_else(|| {
            let statement = region.statements().last().or(self.program.body().statements().last()).unwrap();
            self.error(statement, "a result uses a value from a branch, loop or role that has ended".to_string())
        })
    }

    /// Checks one statement and appends the registers that it defines to `defined`.
    fn verify_statement(
        &mut self,
        statement: &Statement,
        control: Variation,
        defined: &mut Vec<Register>,
    ) -> Result<(), Error> {
        let mut inputs = Vec::new();
        for operand in statement.kind().inputs() {
            inputs.push(self.variation(operand).ok_or_else(|| {
                let message = "an operand comes from a branch, loop or role that has ended".to_string();
                self.error(statement, message)
            })?);
        }

        let mut define = |verifier: &mut Self, register: Register, variation: Variation| {
            verifier.variations.insert(register, variation);
            defined.push(register);
        };

        match statement.kind() {
            StatementKind::Instruction(instruction) => {
                self.verify_instruction(statement, instruction, &inputs, control)?;
                let variation = instruction.operation().family().variation(&inputs);
                for register in instruction.outputs() {
                    define(self, *register, variation);
                }
            }
            StatementKind::When { regions, outputs, .. } => {
                self.record_branch(statement, inputs[0]);
                let inner = control.max(inputs[0]);
                let accepted = self.verify_region(&regions[0], inner)?;
                let rejected = self.verify_region(&regions[1], inner)?;

                let results = accepted.into_iter().zip(rejected);
                for (register, (accepted, rejected)) in outputs.iter().zip(results) {
                    define(self, *register, accepted.max(rejected).max(inputs[0]));
                }
            }
            StatementKind::Repeat { index, state, body, outputs, .. } => {
                let mut current = inputs;
                let mut departed = Variation::Block;

                // Variations only grow and have three levels, so the iteration ends quickly.
                let facts = loop {
                    let retired = (self.departed, self.retires);
                    self.variations.extend(state.iter().copied().zip(current.iter().copied()));
                    self.loops.push(LoopFacts { index: *index, departed, outputs: None });
                    let next = self.verify_region(body, control)?;
                    let facts = self.loops.pop().unwrap();

                    let joined =
                        current.iter().zip(&next).map(|(current, next)| *current.max(next)).collect::<Vec<_>>();
                    if joined == current && facts.departed == departed && (self.departed, self.retires) == retired {
                        break facts;
                    }

                    (current, departed) = (joined, facts.departed);
                };

                for register in state {
                    self.variations.remove(register);
                }

                let Some(results) = facts.outputs else {
                    return Err(self.error(statement, "the loop has no exit".to_string()));
                };

                // Threads that leave in different iterations hold values of different iterations.
                for (register, variation) in outputs.iter().zip(results) {
                    define(self, *register, variation.max(facts.departed));
                }
            }
            StatementKind::Exit { repeat, predicate, .. } => {
                let Some(position) = self.loops.iter().position(|open| open.index == *repeat) else {
                    return Err(self.error(statement, "the exit is outside its loop".to_string()));
                };

                let (condition, values) = match predicate {
                    Some(_) => (inputs[0], &inputs[1..]),
                    None => (Variation::Block, &inputs[..]),
                };

                self.record_branch(statement, condition);

                let decision = self.control(control).max(condition);
                for open in &mut self.loops[position..] {
                    open.departed = open.departed.max(decision);
                }

                let outputs = self.loops[position].outputs.get_or_insert_with(|| values.to_vec());
                for (output, value) in outputs.iter_mut().zip(values) {
                    *output = (*output).max(*value);
                }
            }
            StatementKind::Dispatch { roles, .. } => self.verify_dispatch(statement, roles)?,
            StatementKind::Retire => {
                self.departed = self.control(control);
                self.retires = true;
            }
        }

        Ok(())
    }

    /// Checks the program of every role.
    fn verify_dispatch(&mut self, statement: &Statement, roles: &[Option<Region>]) -> Result<(), Error> {
        let before = self.departed;
        let requests = !self.program.assignments().warpgroup_registers().is_empty();
        if !replace(&mut self.dispatched, true) && requests && before != Variation::Block {
            let message = "every warp must take part in the register requests of the layout, but some can have retired";
            return Err(self.error(statement, message.to_string()));
        }

        let mut after = before;
        for (position, region) in roles.iter().enumerate() {
            if !self.live[position] {
                continue;
            }

            let Some(region) = region else {
                let name = self.program.assignments().roles()[position].name();
                let message = format!(
                    "role `{name}` has no program in this group of `on` calls, and statements between `on` calls start \
                     a new group",
                );

                return Err(self.error(statement, message));
            };

            self.role = Some(position);
            self.departed = before;
            self.retires = false;
            self.verify_region(region, Variation::Block)?;
            self.role = None;
            self.live[position] = !region.is_terminated();

            // Even if a role agrees on its conditional retirement, the other roles do not know about it.
            if self.live[position] && self.retires {
                after = after.max(self.departed).max(Variation::Warp);
            }
        }

        self.departed = after;
        Ok(())
    }

    /// Checks one instruction, its joins and its PTX version.
    fn verify_instruction(
        &mut self,
        statement: &Statement,
        instruction: &Instruction,
        inputs: &[Variation],
        control: Variation,
    ) -> Result<(), Error> {
        let family = instruction.operation().family();
        if let Some(capability) = family.capability()
            && !self.target.supports(capability)
        {
            let message = format!("the instruction needs {}, which `{}` does not have", capability, self.target);
            return Err(self.error(statement, message));
        }

        for (kind, variation) in family.inputs().iter().zip(inputs) {
            if let InputKind::Uniform(_, description) = kind
                && *variation == Variation::Thread
            {
                return Err(self.error(statement, format!("{description} can differ between the threads of a warp")));
            }
        }

        let version = family.version();
        if version > self.requirement.as_ref().map_or(self.target.ptx_version(), |(version, _)| *version) {
            let description = format!("`{}` at `{}`", family.mnemonic(), statement.location());
            self.requirement = Some((version, description));
        }

        let decision = self.decision(control);
        let control = self.control(control);
        for effect in family.effects() {
            match effect {
                Effect::JoinWarp | Effect::JoinBarrier(_) if control == Variation::Thread => {
                    let message = "some threads of the warp can be missing because an enclosing condition, an earlier \
                                   exit or a retirement depends on the thread";
                    return Err(self.error(statement, message.to_string()));
                }
                Effect::JoinBarrier(_) if control == Variation::Warp => {
                    let message = "some warps can be missing because an enclosing condition, an earlier exit or a \
                                   retirement depends on the warp";
                    return Err(self.error(statement, message.to_string()));
                }
                Effect::JoinBarrier(index) => {
                    let selection = inputs.iter().copied().max().unwrap_or(Variation::Block);
                    self.verify_arrival(statement, index as usize, selection, decision)?;
                }
                _ => {}
            }
        }

        Ok(())
    }

    /// Checks that the executing roles participate in a barrier and records their arrivals. `selection` is the
    /// variation of the register that names the barrier, and `decision` is the variation of the decision to arrive.
    fn verify_arrival(
        &mut self,
        statement: &Statement,
        index: usize,
        selection: Variation,
        decision: Variation,
    ) -> Result<(), Error> {
        let roles = self.program.assignments().roles();
        let barrier = self.program.barriers().get(index);
        let participants = barrier.map_or(&[][..], |barrier| barrier.roles());
        let arriving = match self.role {
            Some(role) => vec![role],
            None => (0..roles.len()).filter(|role| self.live[*role]).collect(),
        };

        // The warps of one role can agree on a decision that the other participants do not know about.
        if self.role.is_some_and(|role| participants.iter().any(|participant| *participant != role)) {
            if decision != Variation::Block {
                let message = "the other roles of the barrier cannot know whether this one arrives because an \
                               enclosing condition, an earlier exit or a retirement depends on the warp";
                return Err(self.error(statement, message.to_string()));
            }

            if self.retires {
                let message = "the other roles of the barrier cannot know whether this one arrives because it can have \
                               retired";
                return Err(self.error(statement, message.to_string()));
            }
        }

        for role in &arriving {
            if !participants.contains(role) {
                let message = format!("role `{}` does not participate in barrier {}", roles[*role].name(), index);
                return Err(self.error(statement, message));
            }

            let paired = barrier.is_some_and(|barrier| barrier.is_paired());
            if !paired && selection != Variation::Block && roles[*role].warps().len() > 1 {
                let message = "the warps of a role can select different barriers, but each barrier needs all of them";
                return Err(self.error(statement, message.to_string()));
            }
        }

        // An arrival of all participants matches itself, so it says nothing about arrivals in the program of one role.
        if participants.iter().all(|role| arriving.contains(role)) {
            return Ok(());
        }

        for role in arriving {
            let arrival = || (statement.kind().name(), statement.location());
            self.arrivals.entry((index, role)).or_insert_with(arrival);
        }

        Ok(())
    }

    /// Checks that every participant of a barrier arrives in its program if another one does. Arrivals of all
    /// participants together add the same number for each role, so they cannot replace the missing one.
    fn verify_barriers(&self) -> Result<(), Error> {
        for (index, barrier) in self.program.barriers().iter().enumerate() {
            let arrivals = barrier.roles().iter().map(|role| (*role, self.arrivals.get(&(index, *role))));
            let missing = arrivals.clone().find(|(_, arrival)| arrival.is_none());
            let present = arrivals.clone().find_map(|(role, arrival)| Some((role, arrival?)));
            let (Some((missing, _)), Some((arriving, (instruction, location)))) = (missing, present) else {
                continue;
            };

            let name = |role: usize| self.program.assignments().roles()[role].name().to_string();
            let missing = name(missing);

            // Several calls share the barrier of the block, so only the arrival tells the author where the mistake is.
            return Err(match barrier.kind() {
                BarrierKind::Block => Error::InvalidInstruction {
                    instruction: instruction.clone(),
                    role: Some(name(arriving)),
                    location,
                    message: format!(
                        "the barrier of the block also waits for role `{missing}`, which never arrives in its \
                         program, so use a `named_barrier` of the roles that arrive",
                    ),
                },
                BarrierKind::Named | BarrierKind::Paired => Error::InvalidInstruction {
                    instruction: barrier.kind().name().to_string(),
                    role: Some(missing.clone()),
                    location: barrier.location(),
                    message: format!(
                        "role `{missing}` participates in barrier {index} but never arrives in its program",
                    ),
                },
            });
        }

        Ok(())
    }

    /// Returns the variation of the decision to reach the current position, given that of the enclosing branches.
    fn decision(&self, branches: Variation) -> Variation {
        let loops = self.loops.iter().map(|open| open.departed).max().unwrap_or(Variation::Block);
        branches.max(loops).max(self.departed)
    }

    /// Returns the same variation as [`Self::decision`] among the threads that execute the current program. A role
    /// with a single warp has no variation between warps.
    fn control(&self, branches: Variation) -> Variation {
        let control = self.decision(branches);
        let single = self.role.is_some_and(|role| self.program.assignments().roles()[role].warps().len() == 1);
        if single && control == Variation::Warp { Variation::Block } else { control }
    }

    /// Returns the variation of an operand, or [`None`] if its register has no value at this position.
    fn variation(&self, operand: Operand) -> Option<Variation> {
        match operand.register() {
            Some(register) => self.variations.get(&register).copied(),
            None => Some(Variation::Block),
        }
    }

    /// Remembers whether all threads of a warp take the same side of a branch.
    fn record_branch(&mut self, statement: &Statement, variation: Variation) {
        if variation <= Variation::Warp {
            self.uniform_branches.insert(statement.identifier());
        } else {
            self.uniform_branches.remove(&statement.identifier());
        }
    }

    /// Creates an error about a statement of the current role.
    fn error(&self, statement: &Statement, message: String) -> Error {
        Error::InvalidInstruction {
            instruction: statement.kind().name(),
            role: self.role.map(|role| self.program.assignments().roles()[role].name().to_string()),
            location: statement.location(),
            message,
        }
    }
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use crate::kernels::ptx::instructions::registers::SpecialRegister;
    use crate::kernels::ptx::tests::{error, instructions, trace, trace_error};
    use crate::kernels::ptx::{
        KernelBuilder, NamedBarrier, TensorCoreGroup, TensorTiles, TransactionBarrier, WarpLayout, WarpReduction,
    };

    use super::*;

    #[test]
    fn test_verified_program_resources() {
        let layout = WarpLayout::new()
            .with_role(0..4, 'a')
            .with_role(4..8, 'b')
            .with_blocks_per_cluster(2)
            .with_initial_registers(64)
            .with_warpgroup_registers([88, 40]);
        let program = Program::trace(&KernelSignature::new("test"), &layout, |k| {
            k.shared::<u32>(3, 4);
            k.local::<u32>(5, 4);
            k.named_barrier(['a', 'b']);
            k.on('a', || {});
            k.on('b', || {});
            Ok(())
        });
        let program = program.unwrap().verify(Target::Sm100a).unwrap();
        assert_eq!(
            program.resources(),
            ResourceReport {
                threads: 256,
                blocks_per_cluster: 2,
                initial_registers: Some(64),
                warpgroup_registers: vec![88, 40],
                shared_bytes: 12,
                local_bytes: 20,
                named_barriers: 1,
            },
        );
        assert_eq!(program.ptx_version(), PtxVersion::MINIMUM);
        assert_eq!(
            program.emit(Some(PtxVersion::new(8, 5))).unwrap_err().to_string(),
            "PTX 8.5 is too old because target `sm_100a` needs PTX 8.6",
        );
    }

    #[test]
    fn test_verified_program_emit() {
        let program = trace(|_, _, _| {}).unwrap().verify(Target::Sm121).unwrap();
        assert_eq!(program.ptx_version(), PtxVersion::new(8, 8));
        assert!(program.emit(None).unwrap().text().starts_with(".version 8.8\n.target sm_121\n"));
        assert_eq!(
            program.emit(Some(PtxVersion::new(8, 6))).unwrap_err().to_string(),
            "PTX 8.6 is too old because target `sm_121` needs PTX 8.8",
        );
    }

    #[test]
    fn test_verifier_verify_layout() {
        // The kernel uses the shared memory of the smaller target exactly.
        let verify = |bytes: u32, target: Target| {
            let program = trace(|k, _, _| {
                k.shared::<u32>(bytes / 4, 4);
            });
            program.unwrap().verify(target).map(|_| ())
        };
        assert!(verify(101_376, Target::Sm121).is_ok());
        assert!(verify(101_380, Target::Sm100a).is_ok());
        assert_eq!(
            verify(101_380, Target::Sm121).unwrap_err().to_string(),
            "a block needs 101380 bytes of shared memory, but `sm_121` has only 101376",
        );

        let layout = WarpLayout::new().with_role(0..4, ()).with_initial_registers(64).with_warpgroup_registers([48]);
        let program = Program::trace(&KernelSignature::new("test"), &layout, |k| {
            k.on((), || {});
            Ok(())
        });
        assert_eq!(
            program.unwrap().verify(Target::Sm121).unwrap_err().to_string(),
            "the layout needs register requests of warpgroups, which `sm_121` does not have",
        );
    }

    #[test]
    fn test_verifier_verify_region() {
        // Handles can leave a branch through host variables, but their registers have no value there.
        let error = trace_error(|k, data, _| {
            let mut leaked = None;
            k.when(data.load().equal(0), || leaked = Some(data.load()));
            data.store(leaked.unwrap());
        });
        assert_eq!(
            error,
            ("st.global.b32".to_string(), "an operand comes from a branch, loop or role that has ended".to_string(),),
        );

        let error = trace_error(|k, data, sink| {
            let mut leaked = None;
            k.when(data.load().equal(0), || leaked = Some(data.load()));
            sink.keep(k.when_else(data.load().equal(1), || leaked.unwrap(), || k.value(0)));
        });
        assert_eq!(error.1, "a result uses a value from a branch, loop or role that has ended");
    }

    #[test]
    fn test_verifier_verify_statement() {
        assert_eq!(
            trace_error(|k, _, _| k.repeat((), |_, ()| {})),
            ("repeat".to_string(), "the loop has no exit".to_string()),
        );
        assert_eq!(
            trace_error(|k, _, _| {
                let mut leaked = None;
                k.repeat((), |iteration, ()| {
                    leaked = Some(iteration);
                    iteration.exit(());
                });
                leaked.unwrap().exit(());
            }),
            ("exit".to_string(), "the exit is outside its loop".to_string()),
        );
    }

    #[test]
    fn test_verifier_verify_instruction() {
        let threads = "some threads of the warp can be missing because an enclosing condition, an earlier exit or a \
                       retirement depends on the thread";
        let warps = "some warps can be missing because an enclosing condition, an earlier exit or a retirement \
                     depends on the warp";

        /// Returns the message of the error in a program that joins a warp or a barrier of the block.
        fn error(body: impl for<'k> FnOnce(KernelBuilder<'k>, NamedBarrier<'k>)) -> String {
            trace_error(|k, _, _| body(k, k.named_barrier([()]))).1
        }
        let thread = SpecialRegister::ThreadIndex;
        let warp = SpecialRegister::WarpIndex;

        // Conditions
        assert_eq!(error(|k, _| k.when(k.special(thread).equal(0), || k.warp_barrier())), threads);
        assert_eq!(error(|k, barrier| k.when(k.special(thread).equal(0), || barrier.join())), threads);
        assert_eq!(error(|k, barrier| k.when(k.special(warp).equal(0), || barrier.join())), warps);

        // Loops that threads or warps leave at different times
        assert_eq!(
            error(|k, _| {
                k.repeat(k.value(0u32), |iteration, index| {
                    iteration.exit_when(index.equal(k.special(thread)), index);
                    k.warp_barrier();
                    index + 1
                });
            }),
            threads,
        );
        assert_eq!(
            error(|k, barrier| {
                k.repeat(k.value(0u32), |iteration, index| {
                    // The join of the second iteration can miss the warps that left in the first one.
                    barrier.join();
                    iteration.exit_when(index.equal(k.special(warp)), index);
                    index + 1
                });
            }),
            warps,
        );

        // Retirement
        assert_eq!(
            error(|k, barrier| {
                k.when(k.special(warp).equal(0), || k.retire());
                barrier.join();
            }),
            warps,
        );

        // Joins of a warp are legal when complete warps are missing.
        instructions(|k, _, _| k.when(k.special(warp).equal(0), || k.warp_barrier()));
    }

    #[test]
    fn test_verifier_verify_instruction_capabilities() {
        /// Returns the message of the error for a cluster of two blocks on a GPU without optional capabilities.
        fn capability_error(
            body: impl for<'k> FnOnce(KernelBuilder<'k>, TransactionBarrier<'k>, TensorTiles<'k, f32, 1>),
        ) -> String {
            let mut signature = KernelSignature::new("test");
            let map = signature.tensor_map("map");
            let program = Program::trace(&signature, &WarpLayout::uniform(1).with_blocks_per_cluster(2), |k| {
                let barrier = k.transaction_barrier(1);
                k.initialize_transaction_barriers();
                body(k, barrier, k.parameter(map).tiles([4]));
                Ok(())
            });
            match program.unwrap().verify(Target::Sm121) {
                Err(Error::InvalidInstruction { message, .. }) => message,
                result => panic!("expected an invalid instruction, got {:?}", result.map(|_| ())),
            }
        }

        let missing = |name: &str| format!("the instruction needs {name}, which `sm_121` does not have");
        assert_eq!(
            capability_error(|k, barrier, _| k.request_cluster(k.shared(2, 16), barrier)),
            missing("claims for all blocks of a cluster"),
        );
        assert_eq!(
            capability_error(|k, _, _| {
                let _ = k.value(1f32).reduce(WarpReduction::Maximum);
            }),
            missing("warp reductions of `f32` values"),
        );
        assert_eq!(
            capability_error(|k, barrier, tiles| tiles.load_multicast([k.value(0)], k.shared(4, 128), barrier, 3)),
            missing("copies to several blocks"),
        );
        assert_eq!(
            capability_error(|k, barrier, tiles| tiles.load(
                [k.value(0)],
                k.shared(4, 128),
                barrier.in_cluster_block(0)
            )),
            missing("tensor memory"),
        );
        assert_eq!(
            capability_error(|k, _, _| k.tensor_memory(TensorCoreGroup::Block).allocate()),
            missing("tensor memory"),
        );
    }

    #[test]
    fn test_verifier_verify_dispatch() {
        /// Verifies a program with requests for registers and two roles that fill one warpgroup each.
        fn layout_error(body: impl for<'k> FnOnce(KernelBuilder<'k>)) -> Error {
            let layout = WarpLayout::new()
                .with_role(0..4, 'a')
                .with_role(4..8, 'b')
                .with_initial_registers(64)
                .with_warpgroup_registers([88, 40]);
            let program = Program::trace(&KernelSignature::new("test"), &layout, |k| {
                body(k);
                Ok(())
            });
            program.unwrap().verify(Target::Sm100a).unwrap_err()
        }

        // Every warp takes part in the requests, which the first division of the block emits.
        for register in [SpecialRegister::WarpIndex, SpecialRegister::ThreadIndex] {
            let program = Err(layout_error(|k| {
                k.when(k.special(register).equal(0), || k.retire());
                k.on('a', || {});
                k.on('b', || {});
            }));
            assert_eq!(
                error(program),
                (
                    "on".to_string(),
                    None,
                    "every warp must take part in the register requests of the layout, but some can have retired"
                        .to_string(),
                ),
            );
        }
        assert_eq!(
            layout_error(|k| k.warp_barrier()).to_string(),
            "the layout requests registers for warpgroups, but no role has a program",
        );
    }

    #[test]
    fn test_verifier_verify_arrival() {
        /// Returns the error of a program in which the single warp of role `'a'` runs `body` and the one of role `'b'`
        /// joins the same barrier once.
        fn role_error(
            body: impl for<'k> FnOnce(KernelBuilder<'k>, NamedBarrier<'k>),
        ) -> (String, Option<String>, String) {
            let layout = WarpLayout::new().with_role(0..1, 'a').with_role(1..2, 'b');
            error(Program::trace(&KernelSignature::new("test"), &layout, |k| {
                let barrier = k.named_barrier(['a', 'b']);
                k.on('a', || body(k, barrier));
                k.on('b', || barrier.join());
                Ok(())
            }))
        }

        // All threads of the only warp agree on what they load, but the other role does not know the value.
        let role = Some("'a'".to_string());
        let decision = "the other roles of the barrier cannot know whether this one arrives because an enclosing \
                        condition, an earlier exit or a retirement depends on the warp";
        assert_eq!(
            role_error(|k, barrier| {
                let value = k.shared::<u32>(1, 4).load();
                k.when(value.equal(0), || barrier.join());
            }),
            ("bar.sync".to_string(), role.clone(), decision.to_string()),
        );
        assert_eq!(
            role_error(|k, barrier| {
                k.repeat((), |iteration, ()| {
                    iteration.exit_when(k.shared::<u32>(1, 4).load().equal(0), ());
                    barrier.arrive();
                });
            }),
            ("bar.arrive".to_string(), role.clone(), decision.to_string()),
        );

        // The block agrees on the retirement, but only the program of this role contains it.
        let retired = "the other roles of the barrier cannot know whether this one arrives because it can have retired";
        assert_eq!(
            role_error(|k, barrier| {
                k.when(k.special(SpecialRegister::ClusterBlockRank).equal(0), || k.retire());
                barrier.join();
            }),
            ("bar.sync".to_string(), role.clone(), retired.to_string()),
        );
        assert_eq!(
            role_error(|k, barrier| {
                k.repeat(k.value(0u32), |iteration, index| {
                    barrier.join();
                    iteration.exit_when(index.equal(4), index);
                    k.when(k.special(SpecialRegister::ClusterBlockRank).equal(index), || k.retire());
                    index + 1
                });
            }),
            ("bar.sync".to_string(), role, retired.to_string()),
        );

        // A barrier of the role alone only needs the agreement of its warp.
        let layout = WarpLayout::new().with_role(0..1, 'a').with_role(1..2, 'b');
        let program = Program::trace(&KernelSignature::new("test"), &layout, |k| {
            let barrier = k.named_barrier(['a']);
            k.on('a', || k.when(k.shared::<u32>(1, 4).load().equal(0), || barrier.join()));
            k.on('b', || {});
            Ok(())
        });
        assert!(program.unwrap().verify(Target::Sm100a).is_ok());
    }

    #[test]
    fn test_verifier_verify_barriers() {
        let layout = WarpLayout::new().with_role(0..1, 'a').with_role(1..2, 'b');
        let trace = |body: fn(KernelBuilder<'_>)| {
            error(Program::trace(&KernelSignature::new("test"), &layout, |k| {
                body(k);
                Ok(())
            }))
        };
        assert_eq!(
            trace(|k| {
                let barrier = k.named_barrier(['a', 'b']);
                k.on('a', || barrier.join());
                k.on('b', || {});
            }),
            (
                "named_barrier".to_string(),
                Some("'b'".to_string()),
                "role `'b'` participates in barrier 0 but never arrives in its program".to_string(),
            ),
        );

        // The initialization and the first join count for both roles, so they do not replace a missing arrival.
        let block = |arriving: char, missing: char| {
            let message = format!(
                "the barrier of the block also waits for role `{missing:?}`, which never arrives in its program, so \
                 use a `named_barrier` of the roles that arrive",
            );
            ("bar.sync".to_string(), Some(format!("{arriving:?}")), message)
        };
        assert_eq!(
            trace(|k| {
                k.initialize_transaction_barriers();
                k.on('a', || k.block_barrier().join());
                k.on('b', || {});
            }),
            block('a', 'b'),
        );
        assert_eq!(
            trace(|k| {
                let barrier = k.named_barrier(['a', 'b']);
                barrier.join();
                k.on('a', || {});
                k.on('b', || barrier.join());
            }),
            (
                "named_barrier".to_string(),
                Some("'a'".to_string()),
                "role `'a'` participates in barrier 0 but never arrives in its program".to_string(),
            ),
        );

        // This handle still counts the role that has retired.
        assert_eq!(
            trace(|k| {
                let barrier = k.block_barrier();
                barrier.join();
                k.on('a', || k.retire());
                k.on('b', || {});
                barrier.join();
            }),
            block('b', 'a'),
        );
        assert_eq!(
            trace(|k| {
                let barrier = k.named_barrier(['a']);
                k.on('a', || {});
                k.on('b', || barrier.arrive());
            }),
            (
                "bar.arrive".to_string(),
                Some("'b'".to_string()),
                "role `'b'` does not participate in barrier 0".to_string(),
            ),
        );

        // All warps can meet before, inside and after the roles. An arrival can also precede the retirement of a role
        // and match the join of the remaining one.
        let programs: [fn(KernelBuilder<'_>); 2] = [
            |k| {
                k.initialize_transaction_barriers();
                k.on('a', || k.block_barrier().join());
                k.on('b', || k.block_barrier().join());
                k.block_barrier().join();
            },
            |k| {
                let barrier = k.block_barrier();
                barrier.join();
                k.on('a', || {
                    barrier.arrive();
                    k.retire();
                });
                k.on('b', || {});
                barrier.join();
            },
        ];
        for body in programs {
            let program = Program::trace(&KernelSignature::new("test"), &layout, |k| {
                body(k);
                Ok(())
            });
            assert!(program.unwrap().verify(Target::Sm100a).is_ok());
        }
    }
}
