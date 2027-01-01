//! Check that a program writes no parameter from which it loads with
//! [`Pointer::load_invariant`](super::Pointer::load_invariant).
//!
//! The check follows the address of each parameter through arithmetic, branches, loops and roles, without regard to the
//! order of the instructions. A register whose value can depend on several parameters counts as an address in all of
//! them. The check does not see that two parameters point to the same memory, nor what tensor maps and other kernels
//! write.

use std::collections::{BTreeSet, HashMap};
use std::panic::Location;

use crate::kernels::ptx::errors::Error;
use crate::kernels::ptx::instructions::memory::MemoryOperation;
use crate::kernels::ptx::instructions::{Effect, InputKind, Operand, Operation, Register, Symbol};
use crate::kernels::ptx::programs::{Program, Region, StatementKind};
use crate::kernels::ptx::types::AddressSpace;

/// Checks the stores and atomic additions of all roles of `program`, whose control flow the caller has verified.
pub(super) fn verify_invariant_loads(program: &Program) -> Result<(), Error> {
    // Loops pass addresses to earlier statements, so the walk repeats until it finds no new address.
    let mut addresses = Addresses::default();
    while addresses.collect(program.body()) {}

    let mut invariant = HashMap::new();
    addresses.collect_invariant(program.body(), &mut invariant);
    if invariant.is_empty() { Ok(()) } else { addresses.verify_writes(program, None, program.body(), &invariant) }
}

/// Parameters on whose address each register can depend.
#[derive(Default)]
struct Addresses {
    /// Indices of the parameters for each register that holds an address.
    parameters: HashMap<Register, BTreeSet<u32>>,

    /// Registers that receive the values of each loop at its exits.
    outputs: HashMap<u32, Vec<Register>>,
}

impl Addresses {
    /// Adds the addresses that the statements of a region compute. Returns whether there was a new one.
    fn collect(&mut self, region: &Region) -> bool {
        let mut changed = false;
        for statement in region.statements() {
            // The results of a loop leave it through exits inside of its body.
            if let StatementKind::Repeat { index, initial, state, outputs, .. } = statement.kind() {
                self.outputs.insert(*index, outputs.clone());
                changed |= self.assign(state, initial);
            }

            for region in statement.kind().regions() {
                changed |= self.collect(region);
            }

            match statement.kind() {
                StatementKind::Instruction(instruction) => {
                    // Memory operands contribute what they contain, which is no address of a parameter.
                    let kinds = instruction.operation().family().inputs();
                    let inputs = kinds.iter().zip(instruction.inputs());
                    let values = inputs.filter(|(kind, _)| !matches!(kind, InputKind::Memory(_)));
                    let parameters = values.flat_map(|(_, input)| self.parameters(*input)).collect::<BTreeSet<_>>();
                    for output in instruction.outputs() {
                        changed |= self.extend(*output, &parameters);
                    }
                }
                StatementKind::When { regions, outputs, .. } => {
                    for region in regions {
                        changed |= self.assign(outputs, region.results());
                    }
                }
                StatementKind::Repeat { state, body, .. } => changed |= self.assign(state, body.results()),
                StatementKind::Exit { repeat, values, .. } => {
                    let outputs = self.outputs.get(repeat).cloned().unwrap_or_default();
                    changed |= self.assign(&outputs, values);
                }
                StatementKind::Dispatch { .. } | StatementKind::Retire => {}
            }
        }

        changed
    }

    /// Adds the parameters of each value to the register that receives it. Returns whether there was a new one.
    fn assign(&mut self, registers: &[Register], values: &[Operand]) -> bool {
        registers.iter().zip(values).fold(false, |changed, (register, value)| {
            let parameters = self.parameters(*value);
            self.extend(*register, &parameters) || changed
        })
    }

    /// Adds parameters to a register. Returns whether one of them is new.
    fn extend(&mut self, register: Register, parameters: &BTreeSet<u32>) -> bool {
        let known = self.parameters.entry(register).or_default();
        let count = known.len();
        known.extend(parameters);
        known.len() != count
    }

    /// Returns the parameters on whose address an operand can depend.
    fn parameters(&self, operand: Operand) -> BTreeSet<u32> {
        match operand {
            Operand::Symbol(Symbol::Parameter(index)) => BTreeSet::from([index]),
            operand => {
                operand.register().and_then(|register| self.parameters.get(&register)).cloned().unwrap_or_default()
            }
        }
    }

    /// Collects the parameters of all invariant loads in a region, each with the location of the first one.
    fn collect_invariant(&self, region: &Region, invariant: &mut HashMap<u32, &'static Location<'static>>) {
        for statement in region.statements() {
            if let StatementKind::Instruction(instruction) = statement.kind()
                && let Operation::Memory(MemoryOperation::LoadInvariant(_)) = instruction.operation()
            {
                for parameter in self.parameters(instruction.inputs()[0]) {
                    invariant.entry(parameter).or_insert(statement.location());
                }
            }

            for region in statement.kind().regions() {
                self.collect_invariant(region, invariant);
            }
        }
    }

    /// Checks that no statement of a region writes to a parameter in `invariant`.
    fn verify_writes(
        &self,
        program: &Program,
        role: Option<usize>,
        region: &Region,
        invariant: &HashMap<u32, &'static Location<'static>>,
    ) -> Result<(), Error> {
        for statement in region.statements() {
            if let StatementKind::Instruction(instruction) = statement.kind()
                && let family = instruction.operation().family()
                && family.effects().contains(&Effect::Write(AddressSpace::Global))
            {
                let inputs = family.inputs().into_iter().zip(instruction.inputs());
                let targets = inputs.filter(|(kind, _)| *kind == InputKind::Memory(AddressSpace::Global));
                let parameters = targets.flat_map(|(_, target)| self.parameters(*target));
                for parameter in parameters {
                    if let Some(location) = invariant.get(&parameter) {
                        let name = program.signature().parameters()[parameter as usize].name();
                        return Err(Error::InvalidInstruction {
                            instruction: statement.kind().name(),
                            role: role.map(|role| program.assignments().roles()[role].name().to_string()),
                            location: statement.location(),
                            message: format!(
                                "the write can change parameter `{name}`, which `load_invariant` at `{location}` \
                                 expects to stay the same",
                            ),
                        });
                    }
                }
            }

            if let StatementKind::Dispatch { roles, .. } = statement.kind() {
                for (role, region) in roles.iter().enumerate() {
                    if let Some(region) = region {
                        self.verify_writes(program, Some(role), region, invariant)?;
                    }
                }
            } else {
                for region in statement.kind().regions() {
                    self.verify_writes(program, role, region, invariant)?;
                }
            }
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use crate::kernels::ptx::tests::{error, instructions, trace_error};
    use crate::kernels::ptx::{Global, KernelBuilder, KernelSignature, Pointer, Program, Target, WarpLayout};

    #[test]
    fn test_verify_invariant_loads() {
        /// Returns the instruction and the start of the message for a program that loads from `data` and then runs
        /// `body`.
        fn write_error(body: impl for<'k> FnOnce(KernelBuilder<'k>, Pointer<'k, Global, u32>)) -> (String, String) {
            let (instruction, message) = trace_error(|k, data, sink| {
                sink.keep(data.load_invariant());
                body(k, data);
            });
            let (message, _) = message.split_once(" at `").unwrap();
            (instruction, message.to_string())
        }
        let store = |instruction: &str| {
            let message = "the write can change parameter `data`, which `load_invariant`";
            (instruction.to_string(), message.to_string())
        };

        // Another element of the same parameter
        assert_eq!(write_error(|_, data| data.offset(8).store(1)), store("st.global.b32"));
        assert_eq!(write_error(|_, data| data.cast::<f32>().atomic_add(1.0)), store("red.global.add.f32"),);
        assert_eq!(
            write_error(|k, data| {
                k.shared::<f32>(4, 16).add_bulk(data.cast::<f32>(), 4);
                k.commit_bulk_group();
                k.wait_for_bulk_writes(0);
            }),
            store("cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32"),
        );

        // An address from a branch and the advancing address of a loop
        assert_eq!(
            write_error(|k, data| {
                let target = k.when_else(data.load().equal(0), || data.offset(data.load()), || data);
                target.store(1);
            }),
            store("st.global.b32"),
        );
        assert_eq!(
            write_error(|k, data| {
                let target = k.repeat(data, |iteration, target| {
                    iteration.exit_when(target.load().equal(0), target);
                    target.offset(target.load())
                });
                target.store(1);
            }),
            store("st.global.b32"),
        );

        // Programs without writes or without invariant loads are fine.
        instructions(|_, data, sink| sink.keep(data.offset(data.load_invariant()).load_invariant()));
        instructions(|_, data, _| data.store(data.load()));
    }

    #[test]
    fn test_verify_invariant_loads_in_loop() {
        let mut signature = KernelSignature::new("test");
        let (data, other) = (signature.pointer::<u32>("data", 4), signature.pointer::<u32>("other", 4));
        let trace = |body: for<'k> fn(KernelBuilder<'k>, Pointer<'k, Global, u32>, Pointer<'k, Global, u32>)| {
            Program::trace(&signature, &WarpLayout::<()>::uniform(4), |k| {
                body(k, k.parameter(data), k.parameter(other));
                Ok(())
            })
        };

        // The pointers change places, so the second one only leads to `data` after an iteration.
        let program = trace(|k, data, other| {
            let count = data.load_invariant();
            let (_, target, _) = k.repeat((data, other, count), |iteration, (first, second, remaining)| {
                iteration.exit_when(remaining.equal(0), (first, second, remaining));
                (second, first, remaining - 1)
            });
            target.store(1);
        });
        assert_eq!(error(program).0, "st.global.b32");

        // The loaded value selects an element of another parameter, which is no write to `data`.
        let program = trace(|_, data, other| other.offset(data.load_invariant()).store(1));
        program.unwrap().verify(Target::Sm100a).unwrap();
    }

    #[test]
    fn test_verify_invariant_loads_in_role() {
        let mut signature = KernelSignature::new("test");
        let data = signature.pointer::<u32>("data", 4);
        let program = Program::trace(&signature, &WarpLayout::new().with_role(0..1, 'a').with_role(1..2, 'b'), |k| {
            let data = k.parameter(data);
            k.on('a', || k.when(data.load_invariant().equal(0), || k.retire()));
            k.on('b', || data.store(1));
            Ok(())
        });
        let (instruction, role, _) = error(program);
        assert_eq!((instruction.as_str(), role.as_deref()), ("st.global.b32", Some("'b'")));
    }
}
