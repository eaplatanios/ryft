//! Deterministic PTX emission with a source map.
//!
//! The emitter prints statements in program order and never reorders or combines them. It chooses only the names of
//! registers and labels, the placement of the moves that implement carried state, and the form of each branch.
//! The same program therefore always produces the same bytes.

use std::collections::{HashMap, HashSet};
use std::fmt::{Display, Formatter};
use std::mem::replace;
use std::ops::Range;
use std::panic::Location;
use std::str::FromStr;

use crate::kernels::ptx::errors::Error;
use crate::kernels::ptx::instructions::{AddressBase, Operand, Register, Symbol};
use crate::kernels::ptx::programs::{Program, Region, Statement, StatementKind};
use crate::kernels::ptx::signatures::ParameterType;
use crate::kernels::ptx::types::{ElementType, RegisterClass};
use crate::kernels::ptx::verification::VerifiedProgram;

/// Version of the PTX instruction set (e.g., `9.4`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PtxVersion {
    /// Major version.
    major: u32,

    /// Minor version.
    minor: u32,
}

impl PtxVersion {
    /// Oldest version that any [`Target`](crate::kernels::ptx::Target) supports.
    pub const MINIMUM: Self = Self::new(8, 6);

    /// Creates a version from its two components.
    pub const fn new(major: u32, minor: u32) -> Self {
        Self { major, minor }
    }
}

impl Display for PtxVersion {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "{}.{}", self.major, self.minor)
    }
}

impl FromStr for PtxVersion {
    type Err = Error;

    fn from_str(value: &str) -> Result<Self, Error> {
        value
            .split_once('.')
            .and_then(|(major, minor)| Some(Self::new(major.parse().ok()?, minor.parse().ok()?)))
            .ok_or_else(|| Error::UnsupportedVersion {
                message: format!("invalid PTX version `{value}`; expected `<major>.<minor>`"),
            })
    }
}

/// PTX of a verified program together with the origin of its lines.
#[derive(Clone, Debug)]
pub struct Ptx {
    /// Module text.
    text: String,

    /// Origins in the order of the text.
    origins: Vec<PtxOrigin>,

    /// Version that the module declares.
    version: PtxVersion,
}

impl Ptx {
    /// Emits a program for the given version, which the caller has checked against the instructions.
    pub(super) fn new(program: &VerifiedProgram, version: PtxVersion) -> Self {
        Emitter::new(program).emit(version)
    }

    /// Returns the module text.
    pub fn text(&self) -> &str {
        &self.text
    }

    /// Returns the version that the module declares.
    pub fn version(&self) -> PtxVersion {
        self.version
    }

    /// Returns the origins of the lines in the order of the text. A statement appears more than once if its lines are
    /// not adjacent, as for the head and the end of a loop.
    pub fn origins(&self) -> &[PtxOrigin] {
        &self.origins
    }

    /// Returns the origin of a one-based line, or [`None`] for a declaration, a label or an empty line.
    pub fn origin(&self, line: usize) -> Option<&PtxOrigin> {
        self.origins.iter().find(|origin| origin.lines.contains(&line))
    }
}

/// Lines of PTX that one recorded statement produced.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PtxOrigin {
    /// One-based lines, with an exclusive end.
    lines: Range<usize>,

    /// Position of the statement in the order of recording.
    instruction: u32,

    /// Rust call that recorded the statement.
    location: &'static Location<'static>,
}

impl PtxOrigin {
    /// Returns the one-based lines, with an exclusive end.
    pub fn lines(&self) -> Range<usize> {
        self.lines.clone()
    }

    /// Returns the position of the statement in the order of recording.
    pub fn instruction(&self) -> u32 {
        self.instruction
    }

    /// Returns the Rust call that recorded the statement.
    pub fn location(&self) -> &'static Location<'static> {
        self.location
    }
}

/// Loop whose body is being printed.
struct OpenLoop<'o> {
    /// Number that exits name.
    index: u32,

    /// Label behind the loop.
    exit: String,

    /// Registers that receive the values of an exit.
    outputs: &'o [Register],
}

/// Text of one module while its body is being printed.
struct Emitter<'o> {
    /// Program to print.
    verified: &'o VerifiedProgram,

    /// Lines of the kernel body with the statement that produced each.
    lines: Vec<(String, Option<&'o Statement>)>,

    /// Names of the registers that have been printed. An output of a branch can have the name of another register, see
    /// [`Self::share_registers`].
    names: HashMap<Register, String>,

    /// Number of names in each class, in the order of [`RegisterClass::ALL`].
    counts: [u32; RegisterClass::ALL.len()],

    /// Number of labels so far.
    labels: u32,

    /// Enclosing loops from the outermost to the innermost.
    loops: Vec<OpenLoop<'o>>,

    /// Whether the registers of the warpgroups have been requested.
    requested_registers: bool,
}

impl<'o> Emitter<'o> {
    /// Creates an emitter.
    fn new(verified: &'o VerifiedProgram) -> Self {
        Self {
            verified,
            lines: vec![],
            names: HashMap::new(),
            counts: [0; RegisterClass::ALL.len()],
            labels: 0,
            loops: vec![],
            requested_registers: false,
        }
    }

    /// Prints the module.
    fn emit(mut self, version: PtxVersion) -> Ptx {
        let verified = self.verified;
        let program = verified.program();
        self.print_region(program.body(), None);

        // PTX requires an instruction after a label.
        if !program.body().is_terminated() || self.lines.last().is_none_or(|(line, _)| line.ends_with(':')) {
            self.push("ret", None);
        }

        let mut text = format!(".version {}\n.target {}\n.address_size 64\n", version, verified.target());
        self.print_declarations(program, &mut text);

        for (class, count) in RegisterClass::ALL.into_iter().zip(self.counts) {
            if count > 0 {
                text += &format!("    .reg .{} {}<{}>;\n", class.name(), class.prefix(), count + 1);
            }
        }

        if program.local().bytes() > 0 {
            let segment = program.local();
            text += &format!("    .local .align {} .b8 ryft_local[{}];\n", segment.alignment(), segment.bytes());
        }
        text.push('\n');

        let mut origins: Vec<PtxOrigin> = Vec::new();
        let first = text.lines().count() + 1;
        for (index, (line, statement)) in self.lines.into_iter().enumerate() {
            text += &line;
            text.push('\n');

            let Some(statement) = statement else {
                continue;
            };

            let line = first + index;
            match origins.last_mut() {
                Some(origin) if origin.instruction == statement.identifier() && origin.lines.end == line => {
                    origin.lines.end += 1;
                }
                _ => origins.push(PtxOrigin {
                    lines: line..line + 1,
                    instruction: statement.identifier(),
                    location: statement.location(),
                }),
            }
        }
        text += "}\n";

        Ptx { text, origins, version }
    }

    /// Prints the memory of the module and the head of the kernel up to its opening brace.
    fn print_declarations(&self, program: &Program, text: &mut String) {
        let (signature, assignments) = (program.signature(), program.assignments());
        text.push('\n');
        if program.shared().bytes() > 0 {
            *text += &format!(".extern .shared .align {} .b8 ryft_shared[];\n\n", program.shared().alignment());
        }

        let parameters = (0..signature.parameters().len() as u32)
            .map(|index| {
                let name = self.symbol(Symbol::Parameter(index));
                match signature.parameters()[index as usize].r#type() {
                    ParameterType::Pointer { alignment } => {
                        format!("\n    .param .u64 .ptr .global .align {alignment} {name}")
                    }
                    ParameterType::Scalar(ElementType::F16 | ElementType::BF16) => format!("\n    .param .b16 {name}"),
                    ParameterType::Scalar(r#type) => format!("\n    .param .{type} {name}"),
                    ParameterType::TensorMap => format!("\n    .param .align 64 .b8 {name}[128]"),
                }
            })
            .collect::<Vec<_>>();
        *text += &format!(".visible .entry {}({}\n)\n", signature.name(), parameters.join(","));
        *text += &format!(".reqntid {}, 1, 1\n", assignments.threads());

        if assignments.blocks_per_cluster() > 1 {
            *text += &format!(".reqnctapercluster {}, 1, 1\n", assignments.blocks_per_cluster());
        }

        if let Some(registers) = assignments.initial_registers() {
            *text += &format!(".maxnreg {registers}\n");
        }

        *text += "{\n";
    }

    /// Prints the statements of a region.
    ///
    /// `next_state` contains the state registers if the region is the body of a loop. The function then also prints
    /// the moves to the next iteration and the branch back to `next_state.1`.
    fn print_region(&mut self, region: &'o Region, next_state: Option<(&'o [Register], &str, &'o Statement)>) {
        let statements = region.statements();
        let Some((state, body, owner)) = next_state else {
            self.print_statements(region, statements.len());
            return;
        };

        // A conditional exit at the end of the body becomes the condition of the branch back, unless the moves to the
        // next iteration overwrite its predicate.
        if let Some((last, others)) = statements.split_last()
            && let StatementKind::Exit { repeat, predicate: Some(predicate), values } = last.kind()
            && self.loops.last().is_some_and(|open| open.index == *repeat)
            && !predicate.register().is_some_and(|register| state.contains(&register))
        {
            self.print_statements(region, others.len());
            let outputs = self.loops.last().unwrap().outputs;
            self.print_moves(outputs, values, last);
            self.print_moves(state, region.results(), owner);
            self.print_branch(Some((*predicate, true)), body, last);
            return;
        }

        self.print_statements(region, statements.len());
        if !region.is_terminated() {
            self.print_moves(state, region.results(), owner);
            self.print_branch(None, body, owner);
        }
    }

    /// Prints the first `count` statements of a region.
    fn print_statements(&mut self, region: &'o Region, count: usize) {
        for (position, statement) in region.statements()[..count].iter().enumerate() {
            if let StatementKind::When { regions, outputs, .. } = statement.kind() {
                self.share_registers(region, position, regions, outputs);
            }
            self.print_statement(statement);
        }
    }

    /// Chooses the registers for the outputs of the branch at `position` in a region. If one side passes on a value
    /// that nothing reads afterwards, then the output keeps the register of that value. That side needs no move, and
    /// the other one overwrites the value at its end. With separate registers, `ptxas` can keep all of these moves.
    fn share_registers(&mut self, region: &Region, position: usize, sides: &[Region; 2], outputs: &[Register]) {
        if outputs.is_empty() {
            return;
        }

        // If a loop repeats this region, then only values from the region itself are computed again.
        let mut used = HashSet::new();
        region.collect_used(position + 1, &mut used);
        let preceding = region.statements()[..position].iter().flat_map(|statement| statement.kind().outputs());
        let mut free = preceding.copied().filter(|register| !used.contains(register)).collect::<HashSet<_>>();

        for (index, output) in outputs.iter().enumerate() {
            let value = sides.iter().rev().find_map(|side| match side.results().get(index) {
                Some(Operand::Register(register)) => free.take(register),
                _ => None,
            });

            if let Some(value) = value {
                let name = self.register(value);
                self.names.insert(*output, name);
            }
        }
    }

    /// Prints one statement.
    fn print_statement(&mut self, statement: &'o Statement) {
        match statement.kind() {
            StatementKind::Instruction(_) => self.print_instruction(statement, None),
            StatementKind::When { predicate, regions: [accepted, rejected], outputs } => {
                // A single instruction needs no branch. Joins keep one because they must never carry a guard.
                if let [inner] = accepted.statements()
                    && let StatementKind::Instruction(instruction) = inner.kind()
                    && instruction.operation().family().effects().iter().all(|effect| !effect.is_join())
                    && !instruction.operation().family().is_multiline()
                    && rejected.statements().is_empty()
                    && outputs.is_empty()
                {
                    self.print_instruction(inner, Some(*predicate));
                    return;
                }

                let otherwise = self.label();
                let end = self.label();
                let has_moves =
                    outputs.iter().zip(rejected.results()).any(|(output, value)| !self.holds(*output, *value));
                let has_otherwise = has_moves || !rejected.statements().is_empty();
                self.print_branch(Some((*predicate, true)), if has_otherwise { &otherwise } else { &end }, statement);

                for (region, last) in [(accepted, !has_otherwise), (rejected, true)] {
                    self.print_region(region, None);
                    if !region.is_terminated() {
                        self.print_moves(outputs, region.results(), statement);
                        if !last {
                            self.print_branch(None, &end, statement);
                        }
                    }

                    if !last {
                        self.print_label(&otherwise);
                    }
                }
                self.print_label(&end);
            }
            StatementKind::Repeat { index, initial, state, body, outputs } => {
                self.print_moves(state, initial, statement);

                let start = self.label();
                let exit = self.label();
                self.print_label(&start);
                self.push(".pragma \"nounroll\"", None);

                self.loops.push(OpenLoop { index: *index, exit: exit.clone(), outputs });
                self.print_region(body, Some((state, &start, statement)));
                self.loops.pop();
                self.print_label(&exit);
            }
            StatementKind::Exit { repeat, predicate, values } => {
                // The verifier has checked that an enclosing loop has this number.
                let open = self.loops.iter().find(|open| open.index == *repeat).unwrap();
                let (exit, outputs) = (open.exit.clone(), open.outputs);

                // Only code behind the loop reads the outputs, so threads that stay can overwrite them.
                self.print_moves(outputs, values, statement);
                self.print_branch(predicate.map(|predicate| (predicate, false)), &exit, statement);
            }
            StatementKind::Dispatch { warp, roles } => self.print_dispatch(statement, *warp, roles),
            StatementKind::Retire => self.push("ret", Some(statement)),
        }
    }

    /// Prints an instruction, optionally guarded by a predicate.
    fn print_instruction(&mut self, statement: &'o Statement, guard: Option<Operand>) {
        let StatementKind::Instruction(instruction) = statement.kind() else {
            return;
        };

        let guard = guard.map(|guard| self.guard(guard, false)).unwrap_or_default();
        let inputs = instruction.inputs().iter().map(|operand| self.operand(*operand)).collect::<Vec<_>>();
        let outputs = instruction.outputs().iter().map(|register| self.register(*register)).collect::<Vec<_>>();
        let text = instruction.operation().family().print(&inputs, &outputs);
        self.push(&format!("{guard}{text}"), Some(statement));
    }

    /// Prints the division of the block into roles.
    fn print_dispatch(&mut self, statement: &'o Statement, warp: Operand, roles: &'o [Option<Region>]) {
        let assignments = self.verified.program().assignments();
        let warp = self.operand(warp);
        let end = self.label();
        let groups = assignments.groups();
        let request = !replace(&mut self.requested_registers, true);

        for (group_index, group) in groups.iter().enumerate() {
            let next_group = self.label();
            let last_group = group_index + 1 == groups.len();
            if !last_group {
                self.print_warp_test(&warp, assignments.roles()[group.end - 1].warps().end, &next_group, statement);
            }

            // Every warp of a warpgroup executes the same request, so it precedes the separation into roles.
            if request
                && let Some(registers) = assignments.group_registers(group)
                && let Some(initial) = assignments.initial_registers()
                && registers != initial
            {
                let direction = if registers > initial { "inc" } else { "dec" };
                self.push(&format!("setmaxnreg.{direction}.sync.aligned.u32 {registers}"), Some(statement));
            }

            // A retired role has no program, and none of its warps arrive here.
            let present = group.clone().filter(|role| roles[*role].is_some()).collect::<Vec<_>>();
            for (index, role) in present.iter().enumerate() {
                let next_role = self.label();
                let last_role = index + 1 == present.len();
                if !last_role {
                    self.print_warp_test(&warp, assignments.roles()[*role].warps().end, &next_role, statement);
                }

                let region = roles[*role].as_ref().unwrap();
                self.print_region(region, None);
                if !region.is_terminated() && !(last_group && last_role) {
                    self.print_branch(None, &end, statement);
                }

                if !last_role {
                    self.print_label(&next_role);
                }
            }

            if !last_group {
                self.print_label(&next_group);
            }
        }
        self.print_label(&end);
    }

    /// Prints a branch to `label` for warps with an index of at least `end`.
    fn print_warp_test(&mut self, warp: &str, end: u32, label: &str, statement: &'o Statement) {
        let predicate = self.name(RegisterClass::Predicate);
        self.push(&format!("setp.ge.u32 {predicate}, {warp}, {end}"), Some(statement));
        self.push(&format!("@{predicate} bra.uni {label}"), Some(statement));
    }

    /// Prints a branch. A guard consists of a predicate and whether to branch if it does not hold.
    fn print_branch(&mut self, guard: Option<(Operand, bool)>, label: &str, statement: &'o Statement) {
        let uniform = guard.is_none() || self.verified.is_uniform(statement.identifier());
        let guard = guard.map(|(predicate, negated)| self.guard(predicate, negated)).unwrap_or_default();
        self.push(&format!("{}bra{} {}", guard, if uniform { ".uni" } else { "" }, label), Some(statement));
    }

    /// Prints moves that take effect at the same time.
    fn print_moves(&mut self, targets: &[Register], sources: &[Operand], statement: &'o Statement) {
        // Two registers can have one name, so the names decide which moves depend on each other.
        let mut moves = Vec::with_capacity(targets.len());
        for (target, source) in targets.iter().zip(sources) {
            if !self.holds(*target, *source) {
                let text = self.move_text(*target, *source);
                let source = source.register().map(|register| self.register(register));
                moves.push((self.register(*target), source, target.class(), text));
            }
        }

        while !moves.is_empty() {
            // A move can happen once no other pending move reads its target.
            let ready = (0..moves.len()).find(|index| {
                let target = Some(&moves[*index].0);
                moves
                    .iter()
                    .enumerate()
                    .all(|(other, (_, source, ..))| other == *index || source.as_ref() != target)
            });

            let index = ready.unwrap_or_else(|| {
                // The pending moves form cycles. Keep the old value of one target in a new register for its readers.
                let (target, _, class, _) = moves[0].clone();
                let copy = self.name(class);
                self.push(&format!("mov.{} {}, {}", class.name(), copy, target), Some(statement));

                for (_, source, _, text) in &mut moves {
                    if source.as_ref() == Some(&target) {
                        *source = None;
                        let (head, _) = text.split_once(", ").unwrap();
                        *text = format!("{head}, {copy}");
                    }
                }
                0
            });

            let (.., text) = moves.remove(index);
            self.push(&text, Some(statement));
        }
    }

    /// Returns whether a register already holds the value of an operand because both have one name.
    fn holds(&self, target: Register, source: Operand) -> bool {
        let (Operand::Register(register) | Operand::Predicate { register, negated: false }) = source else {
            return false;
        };

        register == target || self.names.get(&target).is_some_and(|name| self.names.get(&register) == Some(name))
    }

    /// Returns the instruction that moves an operand into a register.
    fn move_text(&mut self, target: Register, source: Operand) -> String {
        let name = self.register(target);
        match source {
            Operand::Predicate { register, negated: true } => format!("not.pred {}, {}", name, self.register(register)),
            source => format!("mov.{} {}, {}", target.class().name(), name, self.operand(source)),
        }
    }

    /// Appends an instruction, which can consist of several lines without the last semicolon.
    fn push(&mut self, text: &str, statement: Option<&'o Statement>) {
        self.lines.extend(format!("{text};").lines().map(|line| (format!("    {line}"), statement)));
    }

    /// Appends a label.
    fn print_label(&mut self, label: &str) {
        self.lines.push((format!("{label}:"), None));
    }

    /// Returns a new label.
    fn label(&mut self) -> String {
        self.labels += 1;
        format!("$L{}", self.labels)
    }

    /// Returns a new register name.
    fn name(&mut self, class: RegisterClass) -> String {
        let count = &mut self.counts[class as usize];
        *count += 1;
        format!("{}{}", class.prefix(), count)
    }

    /// Returns the name of a register, which receives the next free number on first use.
    fn register(&mut self, register: Register) -> String {
        if let Some(name) = self.names.get(&register) {
            return name.clone();
        }
        let name = self.name(register.class());
        self.names.insert(register, name.clone());
        name
    }

    /// Returns the prefix that guards an instruction with a predicate or its complement.
    fn guard(&mut self, predicate: Operand, negated: bool) -> String {
        match predicate {
            Operand::Predicate { register, negated: complement } => {
                format!("@{}{} ", if negated != complement { "!" } else { "" }, self.register(register))
            }
            _ => String::new(),
        }
    }

    /// Returns the text of an operand.
    fn operand(&mut self, operand: Operand) -> String {
        match operand {
            Operand::Register(register) | Operand::Predicate { register, .. } => self.register(register),
            Operand::Boolean(value) => u8::from(value).to_string(),
            Operand::Constant { r#type, bits } => match r#type {
                ElementType::U16 | ElementType::U32 | ElementType::U64 => bits.to_string(),
                ElementType::I32 => (bits as u32 as i32).to_string(),
                ElementType::I64 => (bits as i64).to_string(),
                ElementType::F32 => format!("0f{bits:08x}"),
                ElementType::F64 => format!("0d{bits:016x}"),
                ElementType::F16
                | ElementType::BF16
                | ElementType::F16Pair
                | ElementType::BF16Pair
                | ElementType::F32Pair => format!("{bits:#x}"),
            },
            Operand::Symbol(symbol) => self.symbol(symbol),
            Operand::Address { base, offset } => {
                let base = match base {
                    AddressBase::Register(register) => self.register(register),
                    AddressBase::Symbol(symbol) => self.symbol(symbol),
                };

                if offset == 0 { format!("[{base}]") } else { format!("[{base}+{offset}]") }
            }
        }
    }

    /// Returns the name of a symbol.
    fn symbol(&self, symbol: Symbol) -> String {
        match symbol {
            Symbol::SharedMemory => "ryft_shared".to_string(),
            Symbol::Parameter(index) => {
                let signature = self.verified.program().signature();
                format!("{}_{}", signature.name(), signature.parameters()[index as usize].name())
            }
            Symbol::LocalMemory => "ryft_local".to_string(),
        }
    }
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use crate::kernels::ptx::Target;
    use crate::kernels::ptx::tests::trace;

    use super::*;

    #[test]
    fn test_ptx_version_from_str() {
        assert_eq!("9.4".parse::<PtxVersion>().unwrap(), PtxVersion::new(9, 4));
        assert!(PtxVersion::new(8, 10) > PtxVersion::new(8, 8));
        assert_eq!(PtxVersion::new(8, 10).to_string(), "8.10");
        assert_eq!(
            "9".parse::<PtxVersion>().unwrap_err().to_string(),
            "invalid PTX version `9`; expected `<major>.<minor>`",
        );
    }

    #[test]
    fn test_ptx_origin() {
        let program = trace(|_, data, _| data.store(1)).unwrap();
        let ptx = program.verify(Target::Sm100a).unwrap().emit(None).unwrap();
        let line = |text: &str| ptx.text().lines().position(|line| line.contains(text)).unwrap() + 1;

        let store = ptx.origin(line("st.global")).unwrap();
        assert_eq!(store.lines(), line("st.global")..line("st.global") + 1);
        assert_eq!(store.location().file(), file!());
        assert!(ptx.origin(line("ld.param")).unwrap().instruction() < store.instruction());
        assert_eq!(ptx.origin(line(".version")), None);
        assert_eq!(ptx.origins().len(), 2);
    }
}
