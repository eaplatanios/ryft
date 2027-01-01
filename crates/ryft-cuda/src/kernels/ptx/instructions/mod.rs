//! Typed instructions, grouped into families.
//!
//! An [`Instruction`] combines an [`Operation`] with operands in a uniform representation, so analyses that only follow
//! registers never look inside an operation. Each variant of [`Operation`] is one family in its own file. The file
//! contains everything that is specific to the family.
//!
//!   - A type that derives equality and hashing and describes the mnemonic with its modifiers.
//!   - Its [`InstructionFamily`] implementation with the operands, legality, effects, requirements and printer.
//!   - The functions that authors call on builders, values, pointers and predicates.
//!   - Tests of the exact PTX.
//!
//! Adding a family takes such a file, one variant of [`Operation`] and one arm of [`Operation::family`].

use crate::kernels::ptx::emission::PtxVersion;
use crate::kernels::ptx::instructions::arithmetic::ArithmeticOperation;
use crate::kernels::ptx::instructions::bits::BitOperation;
use crate::kernels::ptx::instructions::bulk_copies::BulkCopyOperation;
use crate::kernels::ptx::instructions::clusters::ClusterOperation;
use crate::kernels::ptx::instructions::comparisons::ComparisonOperation;
use crate::kernels::ptx::instructions::conversions::ConversionOperation;
use crate::kernels::ptx::instructions::memory::MemoryOperation;
use crate::kernels::ptx::instructions::register_products::RegisterProductOperation;
use crate::kernels::ptx::instructions::registers::SpecialRegister;
use crate::kernels::ptx::instructions::synchronization::SynchronizationOperation;
use crate::kernels::ptx::instructions::tensor_cores::TensorCoreOperation;
use crate::kernels::ptx::instructions::transaction_barriers::TransactionBarrierOperation;
use crate::kernels::ptx::instructions::warps::WarpOperation;
use crate::kernels::ptx::targets::Capability;
use crate::kernels::ptx::transactions::TransactionEffect;
use crate::kernels::ptx::types::{AddressSpace, ElementType, RegisterClass};

pub mod arithmetic;
pub mod bits;
pub mod bulk_copies;
pub mod clusters;
pub mod comparisons;
pub mod conversions;
pub mod memory;
pub mod register_products;
pub mod registers;
pub mod synchronization;
pub mod tensor_cores;
pub mod transaction_barriers;
pub mod warps;

/// Virtual register that exactly one statement defines.
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(super) struct Register {
    /// Position in the order of definition, which is unique within a program.
    index: u32,

    /// Class that determines the size and the declaration.
    class: RegisterClass,
}

impl Register {
    /// Creates the register at `index` in the order of definition.
    pub(super) const fn new(index: u32, class: RegisterClass) -> Self {
        Self { index, class }
    }

    /// Returns the class of this register.
    pub(super) const fn class(self) -> RegisterClass {
        self.class
    }
}

/// Module-level or kernel-level name whose address an instruction can use.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(super) enum Symbol {
    /// Start of the dynamic shared memory of the block.
    SharedMemory,

    /// Kernel parameter at an index of the signature.
    Parameter(u32),

    /// Start of the private memory of a thread.
    LocalMemory,
}

/// Base of a memory operand.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(super) enum AddressBase {
    /// Address in a register.
    Register(Register),

    /// Address of a symbol.
    Symbol(Symbol),
}

/// Input of an instruction.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(super) enum Operand {
    /// Contents of a register that is not a predicate.
    Register(Register),

    /// Contents of a predicate register or their complement.
    Predicate {
        /// Predicate register.
        register: Register,

        /// Whether to use the complement.
        negated: bool,
    },

    /// Boolean immediate.
    Boolean(bool),

    /// Immediate with the encoding of an element type in its low bits.
    Constant {
        /// Element type of the immediate.
        r#type: ElementType,

        /// Encoding, with zeros above the size of the type.
        bits: u64,
    },

    /// Address of a symbol as a value.
    Symbol(Symbol),

    /// Memory at a base address plus a constant number of bytes.
    Address {
        /// Base address.
        base: AddressBase,

        /// Signed distance from the base in bytes.
        offset: i64,
    },
}

impl Operand {
    /// Returns the register that this operand reads, if any.
    pub(super) const fn register(self) -> Option<Register> {
        match self {
            Self::Register(register)
            | Self::Predicate { register, .. }
            | Self::Address { base: AddressBase::Register(register), .. } => Some(register),
            Self::Boolean(_) | Self::Constant { .. } | Self::Symbol(_) | Self::Address { .. } => None,
        }
    }

    /// Returns the register class of this value, or [`None`] for a memory operand or the address of a symbol.
    pub(super) const fn class(self) -> Option<RegisterClass> {
        match self {
            Self::Register(register) => Some(register.class()),
            Self::Predicate { .. } | Self::Boolean(_) => Some(RegisterClass::Predicate),
            Self::Constant { r#type, .. } => Some(r#type.register_class()),
            Self::Symbol(_) | Self::Address { .. } => None,
        }
    }
}

/// How much the values that different threads hold in one register can differ. Wider variation orders last.
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(super) enum Variation {
    /// All threads of the block agree.
    Block,

    /// The threads of each warp agree.
    Warp,

    /// Each thread can hold its own value.
    Thread,
}

/// Interaction of an instruction with other threads or with memory. Instructions without effects are pure. The builder
/// may merge equal pure instructions and remove unused ones.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(super) enum Effect {
    /// Reads memory that other instructions can write.
    Read(AddressSpace),

    /// Writes memory.
    Write(AddressSpace),

    /// Orders the memory accesses of the executing thread.
    Fence,

    /// Requires all threads of the executing warp to arrive together.
    JoinWarp,

    /// Contributes the executing warp to the named barrier with this index.
    JoinBarrier(u32),

    /// Interacts with transaction barriers, asynchronous hardware or other blocks of the cluster.
    Transaction(TransactionEffect),

    /// Depends on or changes the state of the executing thread in another way, such as reading a clock or sleeping.
    Volatile,
}

impl Effect {
    /// Returns whether threads wait for each other, which they can only do on the same path of control.
    pub(super) const fn is_join(self) -> bool {
        matches!(self, Self::JoinWarp | Self::JoinBarrier(_))
    }
}

/// Form that an operation accepts for one of its inputs.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(super) enum InputKind {
    /// Register of the class or an immediate of its size.
    Value(RegisterClass),

    /// Register of the class. The builder first moves an immediate or the complement of a predicate into a register.
    Register(RegisterClass),

    /// Register of the class or an immediate of its size on which all threads of a warp must agree. The text describes
    /// the input in the error for threads that can differ.
    Uniform(RegisterClass, &'static str),

    /// Memory operand in the address space.
    Memory(AddressSpace),

    /// Address of a symbol.
    Symbol,
}

impl InputKind {
    /// Checks that `operand` has this form.
    fn validate(self, operand: Operand) -> Result<(), String> {
        let actual = match operand {
            Operand::Address { base, .. } => {
                let class = match base {
                    AddressBase::Register(register) => Some(register.class()),
                    AddressBase::Symbol(_) => None,
                };
                match self {
                    Self::Memory(space) if class.is_none_or(|class| class == space.address_type().register_class()) => {
                        return Ok(());
                    }
                    _ => "a memory operand".to_string(),
                }
            }
            Operand::Symbol(_) if self == Self::Symbol => return Ok(()),
            Operand::Symbol(_) => "a symbol".to_string(),
            operand => {
                let immediate = matches!(
                    operand,
                    Operand::Boolean(_) | Operand::Constant { .. } | Operand::Predicate { negated: true, .. },
                );
                match (self, operand.class()) {
                    (Self::Value(expected) | Self::Uniform(expected, _), Some(class)) if class == expected => {
                        return Ok(());
                    }
                    (Self::Register(expected), Some(class)) if class == expected && !immediate => return Ok(()),
                    (_, class) => class.map_or_else(String::new, |class| format!("a `{}` value", class.name())),
                }
            }
        };

        let expected = match self {
            Self::Value(class) | Self::Uniform(class, _) => format!("a `{}` value", class.name()),
            Self::Register(class) => format!("a `{}` register", class.name()),
            Self::Memory(space) => format!("a `{}` memory operand", space.name()),
            Self::Symbol => "a symbol".to_string(),
        };

        Err(format!("expected {expected}, got {actual}"))
    }
}

/// Behavior that each instruction family implements for its operations.
pub(super) trait InstructionFamily {
    /// Returns the form of each input.
    fn inputs(&self) -> Vec<InputKind>;

    /// Returns the class of each register that the operation defines.
    fn outputs(&self) -> Vec<RegisterClass>;

    /// Checks restrictions on the modifiers. The error describes the violated expectation.
    fn validate(&self) -> Result<(), String> {
        Ok(())
    }

    /// Returns the effects of the operation. The default is a pure operation.
    fn effects(&self) -> Vec<Effect> {
        vec![]
    }

    /// Returns the variation of the outputs, given the variation of each input. The default suits operations that
    /// compute the same function in each thread.
    fn variation(&self, inputs: &[Variation]) -> Variation {
        inputs.iter().copied().max().unwrap_or(Variation::Block)
    }

    /// Returns the hardware feature that the operation needs, or [`None`] if every target has it.
    fn capability(&self) -> Option<Capability> {
        None
    }

    /// Returns the first PTX version that accepts the operation on the supported targets.
    fn version(&self) -> PtxVersion {
        PtxVersion::MINIMUM
    }

    /// Returns whether the operation prints more than one PTX instruction, so a single guard cannot cover it.
    fn is_multiline(&self) -> bool {
        false
    }

    /// Returns the mnemonic with its modifiers, which also identifies the operation in diagnostics.
    fn mnemonic(&self) -> String;

    /// Prints the instruction without its semicolon. The default lists the outputs and then the inputs.
    fn print(&self, inputs: &[String], outputs: &[String]) -> String {
        let operands = outputs.iter().chain(inputs).map(String::as_str).collect::<Vec<_>>();
        if operands.is_empty() { self.mnemonic() } else { format!("{} {}", self.mnemonic(), operands.join(", ")) }
    }
}

/// Operation of an instruction, with one variant per family.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(super) enum Operation {
    /// Integer and floating-point arithmetic.
    Arithmetic(ArithmeticOperation),

    /// Logic, shifts and bit fields.
    Bit(BitOperation),

    /// Asynchronous copies between global and shared memory.
    BulkCopy(BulkCopyOperation),

    /// Synchronization and distribution of clusters.
    Cluster(ClusterOperation),

    /// Comparisons and selection.
    Comparison(ComparisonOperation),

    /// Moves, packing and conversions between element types.
    Conversion(ConversionOperation),

    /// Loads, stores and addresses.
    Memory(MemoryOperation),

    /// Special registers.
    Register(SpecialRegister),

    /// Matrix instructions on the registers of a warp.
    RegisterProduct(RegisterProductOperation),

    /// Named barriers, fences and waiting.
    Synchronization(SynchronizationOperation),

    /// Tensor memory and matrix products.
    TensorCore(TensorCoreOperation),

    /// Transaction barriers.
    TransactionBarrier(TransactionBarrierOperation),

    /// Communication within a warp.
    Warp(WarpOperation),
}

impl Operation {
    /// Returns the behavior of this operation.
    pub(super) fn family(&self) -> &dyn InstructionFamily {
        match self {
            Self::Arithmetic(operation) => operation,
            Self::Bit(operation) => operation,
            Self::BulkCopy(operation) => operation,
            Self::Cluster(operation) => operation,
            Self::Comparison(operation) => operation,
            Self::Conversion(operation) => operation,
            Self::Memory(operation) => operation,
            Self::Register(operation) => operation,
            Self::RegisterProduct(operation) => operation,
            Self::Synchronization(operation) => operation,
            Self::TensorCore(operation) => operation,
            Self::TransactionBarrier(operation) => operation,
            Self::Warp(operation) => operation,
        }
    }
}

/// One instruction with its operands.
#[derive(Clone, Debug)]
pub(super) struct Instruction {
    /// Operation to perform.
    operation: Operation,

    /// Values and memory operands that the operation reads, in the order that its family defines.
    inputs: Vec<Operand>,

    /// Registers that the operation defines.
    outputs: Vec<Register>,
}

impl Instruction {
    /// Creates an instruction. The verifier checks the operands.
    pub(super) fn new(operation: Operation, inputs: Vec<Operand>, outputs: Vec<Register>) -> Self {
        Self { operation, inputs, outputs }
    }

    /// Returns the operation.
    pub(super) fn operation(&self) -> &Operation {
        &self.operation
    }

    /// Returns the inputs in the order that the family defines.
    pub(super) fn inputs(&self) -> &[Operand] {
        &self.inputs
    }

    /// Returns the registers that this instruction defines.
    pub(super) fn outputs(&self) -> &[Register] {
        &self.outputs
    }

    /// Checks the modifiers and operands against the rules of the family.
    pub(super) fn validate(&self) -> Result<(), String> {
        let family = self.operation.family();
        family.validate()?;

        let kinds = family.inputs();
        if self.inputs.len() != kinds.len() {
            return Err(format!("expected {} inputs, got {}", kinds.len(), self.inputs.len()));
        }

        for (index, (operand, kind)) in self.inputs.iter().zip(kinds).enumerate() {
            kind.validate(*operand).map_err(|message| format!("input {index}: {message}"))?;
        }

        let classes = self.outputs.iter().map(|register| register.class()).collect::<Vec<_>>();
        if classes != family.outputs() {
            return Err("the output registers do not match the operation".to_string());
        }

        Ok(())
    }
}

/// Threads that observe the order of a [`fence`](crate::kernels::ptx::KernelBuilder::fence).
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum MemoryScope {
    /// Threads of the same block.
    Block,

    /// Threads of the same cluster.
    Cluster,

    /// All threads on the device.
    Device,
}

impl MemoryScope {
    /// Returns the PTX modifier without the leading period.
    pub(super) const fn name(self) -> &'static str {
        match self {
            Self::Block => "cta",
            Self::Cluster => "cluster",
            Self::Device => "gpu",
        }
    }
}

/// Order of the memory accesses around a [`fence`](crate::kernels::ptx::KernelBuilder::fence).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum MemoryOrder {
    /// Later accesses stay after the fence.
    Acquire,

    /// Earlier accesses stay before the fence.
    Release,

    /// Both [`Self::Acquire`] and [`Self::Release`].
    AcquireRelease,
}

impl MemoryOrder {
    /// Returns the PTX modifier without the leading period.
    pub(super) const fn name(self) -> &'static str {
        match self {
            Self::Acquire => "acquire",
            Self::Release => "release",
            Self::AcquireRelease => "acq_rel",
        }
    }
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use crate::kernels::ptx::types::Rounding;

    use super::*;

    /// Register of 32 bits.
    const WORD: Register = Register::new(1, RegisterClass::Bits32);

    /// Register of 64 bits.
    const ADDRESS: Register = Register::new(2, RegisterClass::Bits64);

    /// Predicate register.
    const PREDICATE: Register = Register::new(3, RegisterClass::Predicate);

    /// Immediate of 32 bits.
    const IMMEDIATE: Operand = Operand::Constant { r#type: ElementType::U32, bits: 7 };

    /// Operation with two 32-bit inputs and one 32-bit output.
    const ADDITION: Operation = Operation::Arithmetic(ArithmeticOperation::Add(ElementType::U32, None));

    #[test]
    fn test_operand_register() {
        assert_eq!(Operand::Register(WORD).register(), Some(WORD));
        assert_eq!(Operand::Predicate { register: PREDICATE, negated: true }.register(), Some(PREDICATE));
        assert_eq!(Operand::Address { base: AddressBase::Register(ADDRESS), offset: 8 }.register(), Some(ADDRESS));
        assert_eq!(Operand::Address { base: AddressBase::Symbol(Symbol::SharedMemory), offset: 8 }.register(), None);
        assert_eq!(Operand::Boolean(true).register(), None);
        assert_eq!(IMMEDIATE.register(), None);
        assert_eq!(Operand::Symbol(Symbol::Parameter(0)).register(), None);
    }

    #[test]
    fn test_operand_class() {
        assert_eq!(Operand::Register(ADDRESS).class(), Some(RegisterClass::Bits64));
        assert_eq!(Operand::Predicate { register: PREDICATE, negated: false }.class(), Some(RegisterClass::Predicate));
        assert_eq!(Operand::Boolean(false).class(), Some(RegisterClass::Predicate));
        assert_eq!(IMMEDIATE.class(), Some(RegisterClass::Bits32));

        // Memory operands and symbols are no values.
        assert_eq!(Operand::Address { base: AddressBase::Register(ADDRESS), offset: 0 }.class(), None);
        assert_eq!(Operand::Symbol(Symbol::LocalMemory).class(), None);
    }

    #[test]
    fn test_effect_is_join() {
        assert!(Effect::JoinWarp.is_join());
        assert!(Effect::JoinBarrier(2).is_join());
        assert!(!Effect::Fence.is_join());
        assert!(!Effect::Write(AddressSpace::Shared).is_join());
        assert!(!Effect::Volatile.is_join());
    }

    #[test]
    fn test_input_kind_validate() {
        let word = RegisterClass::Bits32;
        let complement = Operand::Predicate { register: PREDICATE, negated: true };
        let global = Operand::Address { base: AddressBase::Register(ADDRESS), offset: 4 };
        let symbol = Operand::Symbol(Symbol::SharedMemory);

        // Values accept immediates, but registers do not.
        assert_eq!(InputKind::Value(word).validate(Operand::Register(WORD)), Ok(()));
        assert_eq!(InputKind::Value(word).validate(IMMEDIATE), Ok(()));
        assert_eq!(InputKind::Uniform(word, "the index").validate(IMMEDIATE), Ok(()));
        assert_eq!(InputKind::Register(word).validate(Operand::Register(WORD)), Ok(()));
        assert_eq!(
            InputKind::Register(word).validate(IMMEDIATE),
            Err("expected a `b32` register, got a `b32` value".to_string()),
        );
        assert_eq!(InputKind::Value(RegisterClass::Predicate).validate(complement), Ok(()));
        assert_eq!(
            InputKind::Register(RegisterClass::Predicate).validate(complement),
            Err("expected a `pred` register, got a `pred` value".to_string()),
        );
        assert_eq!(
            InputKind::Uniform(word, "the index").validate(Operand::Register(ADDRESS)),
            Err("expected a `b32` value, got a `b64` value".to_string()),
        );

        // The base address needs the size of an address in the space of the operand.
        assert_eq!(InputKind::Memory(AddressSpace::Global).validate(global), Ok(()));
        assert_eq!(
            InputKind::Memory(AddressSpace::Shared).validate(global),
            Err("expected a `shared` memory operand, got a memory operand".to_string()),
        );
        assert_eq!(
            InputKind::Memory(AddressSpace::Shared)
                .validate(Operand::Address { base: AddressBase::Symbol(Symbol::SharedMemory), offset: 0 }),
            Ok(()),
        );

        assert_eq!(InputKind::Symbol.validate(symbol), Ok(()));
        assert_eq!(InputKind::Value(word).validate(symbol), Err("expected a `b32` value, got a symbol".to_string()),);
        assert_eq!(InputKind::Symbol.validate(IMMEDIATE), Err("expected a symbol, got a `b32` value".to_string()));
    }

    #[test]
    fn test_instruction_family_defaults() {
        let family = ADDITION.family();
        assert_eq!(family.effects(), []);
        assert_eq!(family.version(), PtxVersion::MINIMUM);
        assert!(!family.is_multiline());

        // Results differ as much as the inputs do.
        assert_eq!(family.variation(&[Variation::Block, Variation::Warp]), Variation::Warp);
        assert_eq!(family.variation(&[Variation::Thread, Variation::Block]), Variation::Thread);
        assert_eq!(family.variation(&[]), Variation::Block);

        let (inputs, outputs) = (["%r1".to_string(), "7".to_string()], ["%r2".to_string()]);
        assert_eq!(family.print(&inputs, &outputs), "add.u32 %r2, %r1, 7");
        assert_eq!(family.print(&[], &[]), "add.u32");
    }

    #[test]
    fn test_instruction_validate() {
        let instruction = |inputs: &[Operand], outputs: &[Register]| {
            Instruction::new(ADDITION, inputs.to_vec(), outputs.to_vec()).validate()
        };
        let word = Operand::Register(WORD);
        assert_eq!(instruction(&[word, IMMEDIATE], &[WORD]), Ok(()));
        assert_eq!(instruction(&[word], &[WORD]), Err("expected 2 inputs, got 1".to_string()));
        assert_eq!(
            instruction(&[word, Operand::Register(ADDRESS)], &[WORD]),
            Err("input 1: expected a `b32` value, got a `b64` value".to_string()),
        );
        for outputs in [&[][..], &[ADDRESS]] {
            let message = "the output registers do not match the operation".to_string();
            assert_eq!(instruction(&[word, IMMEDIATE], outputs), Err(message));
        }

        // The modifiers of the family are checked before the operands.
        let operation = ArithmeticOperation::Add(ElementType::BF16, Some(Rounding::Up));
        assert_eq!(
            Instruction::new(Operation::Arithmetic(operation), vec![], vec![]).validate(),
            Err("`bf16` values only round to the nearest even value".to_string()),
        );
    }

    #[test]
    fn test_memory_scope_name() {
        assert_eq!(MemoryScope::Block.name(), "cta");
        assert_eq!(MemoryScope::Cluster.name(), "cluster");
        assert_eq!(MemoryScope::Device.name(), "gpu");
    }

    #[test]
    fn test_memory_order_name() {
        assert_eq!(MemoryOrder::Acquire.name(), "acquire");
        assert_eq!(MemoryOrder::Release.name(), "release");
        assert_eq!(MemoryOrder::AcquireRelease.name(), "acq_rel");
    }
}
