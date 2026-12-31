//! Recording of instructions, memory allocations and structured control flow.

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::fmt::{Debug, Formatter};
use std::marker::PhantomData;
use std::ops::Range;
use std::panic::Location;

use crate::kernels::ptx::errors::Error;
use crate::kernels::ptx::instructions::arithmetic::ArithmeticOperation;
use crate::kernels::ptx::instructions::bits::BitOperation;
use crate::kernels::ptx::instructions::conversions::ConversionOperation;
use crate::kernels::ptx::instructions::registers::SpecialRegister;
use crate::kernels::ptx::instructions::synchronization::{NamedBarrier, PairedBarriers};
use crate::kernels::ptx::instructions::{AddressBase, InputKind, Instruction, Operand, Operation, Register, Symbol};
use crate::kernels::ptx::programs::{
    BarrierDeclaration, BarrierKind, Program, Region, Segment, Statement, StatementKind,
};
use crate::kernels::ptx::roles::{Assignments, WARP_THREADS};
use crate::kernels::ptx::signatures::{KernelParameter, KernelSignature, ParameterType};
use crate::kernels::ptx::targets::Target;
use crate::kernels::ptx::transactions::SharedObjects;
use crate::kernels::ptx::types::{Element, Local, RegisterClass, Shared};
use crate::kernels::ptx::values::{AnyValue, Carried, Pointer, Predicate, Value};

/// Largest dynamic shared memory of a block on any target, in bytes. The verifier checks the limit of the actual one.
const MAXIMUM_SHARED_BYTES: u32 = Target::Sm100a.maximum_shared_bytes();

/// Largest alignment of an allocation in shared memory in bytes. A B200 places the dynamic shared memory of a block at
/// address 1,024, whatever alignment the module declares.
const MAXIMUM_SHARED_ALIGNMENT: u32 = 1_024;

/// Largest private memory of a thread that a kernel can allocate, in bytes.
const MAXIMUM_LOCAL_BYTES: u32 = 512 << 10;

/// Number of named barriers that the hardware provides for each block.
const MAXIMUM_NAMED_BARRIERS: usize = 16;

/// Handle that records the program of a kernel.
///
/// The handle is `Copy`, so closures and helper functions can use it freely. The lifetime `'k` is unique to one call
/// of [`Program::trace`]. Handles of different traces have different types, and none can outlive its trace.
/// This example does not compile because `predicate` belongs to the outer trace:
///
/// ```compile_fail
/// # use ryft_cuda::kernels::ptx::{Error, KernelSignature, Program, WarpLayout};
/// # fn main() -> Result<(), Error> {
/// # let (signature, layout) = (KernelSignature::new("test"), WarpLayout::uniform(1));
/// Program::trace(&signature, &layout, |outer| {
///     let predicate = outer.elect();
///     Program::trace(&signature, &layout, |inner| {
///         inner.repeat((), |iteration, ()| iteration.exit_when(predicate, ()));
///         Ok(())
///     })?;
///     Ok(())
/// })?;
/// # Ok(())
/// # }
/// ```
///
/// Functions of this type and of the values that it creates never fail directly. The builder keeps the first mistake
/// together with the source line of the call, and [`Program::trace`] returns it.
#[derive(Copy, Clone)]
pub struct KernelBuilder<'k> {
    /// Recorded program and open regions.
    state: &'k RefCell<KernelBuilderState>,

    /// Makes the lifetime invariant so that it identifies one trace.
    brand: PhantomData<Cell<&'k ()>>,
}

impl<'k> KernelBuilder<'k> {
    /// Runs `body` with a new builder and returns the program that it recorded.
    pub(super) fn trace(
        signature: KernelSignature,
        assignments: Assignments,
        body: impl for<'t> FnOnce(KernelBuilder<'t>) -> Result<(), Error>,
    ) -> Result<Program, Error> {
        let state = RefCell::new(KernelBuilderState {
            retired: vec![false; assignments.roles().len()],
            signature,
            assignments,
            registers: 0,
            statements: 0,
            trailing_zeros: HashMap::new(),
            loops: vec![],
            scopes: vec![Scope::default()],
            role: None,
            shared: Segment::new(),
            local: Segment::new(),
            barriers: vec![],
            shared_objects: SharedObjects::default(),
            tensor_memory: false,
            error: None,
        });

        let result = body(KernelBuilder { state: &state, brand: PhantomData });

        // An error that `body` reports can be a consequence of an earlier invalid call.
        let mut state = state.into_inner();
        if let Some(error) = state.error {
            return Err(error);
        }
        result?;

        let body = Region::new(state.scopes.remove(0).statements, vec![]);
        let segments = [state.shared, state.local];
        let KernelBuilderState { signature, assignments, barriers, shared_objects, .. } = state;
        Ok(Program::new(signature, assignments, segments, barriers, shared_objects, body))
    }

    /// Returns a host number as a device value. Most functions accept host numbers directly. Use this function where a
    /// [`Value`] is required, such as in the initial state of a loop.
    pub fn value<T: Element>(self, value: T) -> Value<'k, T> {
        Value::from_operand(self, Operand::Constant { r#type: T::TYPE, bits: value.to_bits() })
    }

    /// Returns a host Boolean as a predicate.
    pub fn predicate(self, value: bool) -> Predicate<'k> {
        Predicate::from_operand(self, Operand::Boolean(value))
    }

    /// Returns the device value of a parameter that the signature declared.
    #[track_caller]
    pub fn parameter<P: KernelParameter>(self, parameter: P) -> P::Value<'k> {
        parameter.read(self)
    }

    /// Reserves `count` elements in the shared memory of the block at an address that is a multiple of `alignment`
    /// bytes, which can be at most 1,024. All warps see the same allocation, and its contents are undefined until a
    /// thread writes them.
    #[track_caller]
    pub fn shared<T: Element>(self, count: u32, alignment: u32) -> Pointer<'k, Shared, T> {
        if alignment > MAXIMUM_SHARED_ALIGNMENT {
            let message = format!("the alignment {alignment} exceeds {MAXIMUM_SHARED_ALIGNMENT} bytes");
            self.fail("shared", message);
        }

        let (offset, bytes) =
            self.allocate::<T>("shared", count, alignment, MAXIMUM_SHARED_BYTES, |state| &mut state.shared);
        self.state.borrow_mut().shared_objects.allocate(offset, bytes);
        Pointer::from_allocation(self, AddressBase::Symbol(Symbol::SharedMemory), offset, bytes, alignment)
    }

    /// Reserves `count` elements in the private memory of each thread. Private memory resides in device memory behind
    /// the caches, so prefer values in registers.
    #[track_caller]
    pub fn local<T: Element>(self, count: u32, alignment: u32) -> Pointer<'k, Local, T> {
        let (offset, bytes) =
            self.allocate::<T>("local", count, alignment, MAXIMUM_LOCAL_BYTES, |state| &mut state.local);
        Pointer::from_allocation(self, AddressBase::Symbol(Symbol::LocalMemory), offset, bytes, alignment)
    }

    /// Returns a barrier that opens when every warp of the given roles has arrived. The hardware provides 16 barriers
    /// for each block. Roles match those of the layout by their [`Debug`] text.
    #[track_caller]
    pub fn named_barrier<R: Debug>(self, roles: impl IntoIterator<Item = R>) -> NamedBarrier<'k> {
        let positions = self.role_positions("named_barrier", roles);
        self.barrier(positions, BarrierKind::Named)
    }

    /// Returns barriers that each join one warp of every given role, for data that passes between single warps.
    ///
    /// The largest role determines the number of barriers, and the number of warps of every role must divide it.
    /// For example, roles with eight and four warps share eight barriers. The first role uses each barrier in one
    /// warp, and each warp of the second role uses two of them, one in each [round](PairedBarriers::round):
    ///
    /// ```text
    ///   barrier             0  1  2  3  4  5  6  7
    ///   warp of 8           0  1  2  3  4  5  6  7
    ///   warp of 4           0  1  2  3  0  1  2  3
    ///                       └ round 0 ┘└ round 1 ┘
    /// ```
    ///
    /// Roles match those of the layout by their [`Debug`] text.
    #[track_caller]
    pub fn paired_barriers<R: Debug>(self, roles: impl IntoIterator<Item = R>) -> PairedBarriers<'k> {
        let positions = self.role_positions("paired_barriers", roles);
        let warps = |position: &usize| self.state.borrow().assignments.roles()[*position].warps().len() as u32;
        let count = positions.iter().map(warps).max().unwrap_or(0);
        if let Some(position) = positions.iter().find(|position| !count.is_multiple_of(warps(position))) {
            let name = self.state.borrow().assignments.roles()[*position].name().to_string();
            let message =
                format!("the {} warps of role `{}` do not divide the {} barriers", warps(position), name, count);
            self.fail("paired_barriers", message);
        }

        let index = self.state.borrow().barriers.len();
        if index + count as usize > MAXIMUM_NAMED_BARRIERS {
            let message = format!("{count} more barriers exceed the {MAXIMUM_NAMED_BARRIERS} barriers of a block");
            self.fail("paired_barriers", message);
        }

        let threads = WARP_THREADS * positions.len() as u32;
        let declaration = BarrierDeclaration::new(positions, BarrierKind::Paired, Location::caller());
        self.state.borrow_mut().barriers.extend(vec![declaration; count as usize]);
        PairedBarriers::new(self, index as u32, count, threads)
    }

    /// Returns a barrier for all warps of the block that have not retired. Calls with the same live roles return the
    /// same barrier, which is never one of [`Self::named_barrier`].
    ///
    /// In the program of a role, the barrier still waits for all other roles, so each of them has to arrive equally
    /// often. The verifier rejects a role that never arrives, but it does not compare how often the others do. Use
    /// [`Self::named_barrier`] with a single role to join only the warps of that role.
    #[track_caller]
    pub fn block_barrier(self) -> NamedBarrier<'k> {
        let positions = {
            let state = self.state.borrow();
            (0..state.retired.len()).filter(|position| !state.retired[*position]).collect::<Vec<_>>()
        };

        // The author can already have arrived at an own barrier of the same roles.
        let is_match =
            |barrier: &BarrierDeclaration| barrier.kind() == BarrierKind::Block && barrier.roles() == positions;
        let existing = self.state.borrow().barriers.iter().position(is_match);
        match existing {
            Some(index) => NamedBarrier::new(self, index as u32, self.threads(&positions)),
            None => self.barrier(positions, BarrierKind::Block),
        }
    }

    /// Records the program of one role. The warps of the role execute `body`, while the other warps continue with
    /// their own programs.
    ///
    /// Consecutive calls form one division of the block, which needs a program for each role that has not retired.
    /// Afterwards the remaining warps continue together. Statements before the first call run on all warps, so put
    /// addresses and parameters there that several roles need. A statement between two calls ends the division.
    /// Roles match those of the layout by their [`Debug`] text.
    #[track_caller]
    pub fn on<R: Debug, T>(self, role: R, body: impl FnOnce() -> T) -> T {
        let position = self.role_position(&role);
        if self.is_nested() {
            self.fail("on", format!("role `{role:?}` starts inside another role or a branch"));
        }

        match position {
            None => self.fail("on", format!("role `{role:?}` is not part of the layout")),
            Some(position) if self.state.borrow().retired[position] => {
                self.fail("on", format!("role `{role:?}` has retired"));
            }
            Some(_) => {}
        }

        // Consecutive calls extend the same statement. Another program of the same role starts a new division.
        let position = position.unwrap_or(0);
        let extends = matches!(
            self.state.borrow().scopes[0].statements.last().map(Statement::kind),
            Some(StatementKind::Dispatch { roles, .. }) if roles[position].is_none(),
        );

        if !extends {
            let warp = self.special(SpecialRegister::WarpIndex).operand();
            let roles = vec![None; self.state.borrow().assignments.roles().len()];
            self.push(StatementKind::Dispatch { warp, roles });
        }

        self.state.borrow_mut().role = Some(position);
        self.open();
        let result = body();
        let region = self.close(vec![]);

        let mut state = self.state.borrow_mut();
        state.role = None;
        state.retired[position] = region.is_terminated();
        if let Some(StatementKind::Dispatch { roles, .. }) =
            state.scopes[0].statements.last_mut().map(Statement::kind_mut)
        {
            roles[position] = Some(region);
        }
        result
    }

    /// Executes `body` in the threads for which `predicate` holds. A predicate that is known while tracing records
    /// either all of `body` or nothing.
    ///
    /// Some instructions must run under the same predicate as earlier ones, for example
    /// [`TensorMemory::commit`](crate::kernels::ptx::TensorMemory::commit) and the products before it. The verifier
    /// compares the predicates of all enclosing branches, so nested calls are fine. A combined predicate such as
    /// `first & second` counts as another one, even if the same threads pass it.
    #[track_caller]
    pub fn when(self, predicate: Predicate<'k>, body: impl FnOnce()) {
        self.when_else(predicate, body, || {});
    }

    /// Executes `accepted` in the threads for which `predicate` holds and `rejected` in the others. Returns the state
    /// that the executed side produced. A predicate that is known while tracing records only one side.
    ///
    /// Everything in the state that is known while tracing, such as a host number in a structure, must be equal on
    /// both sides. The result takes it from `rejected`.
    #[track_caller]
    pub fn when_else<S: Carried<'k>>(
        self,
        predicate: Predicate<'k>,
        accepted: impl FnOnce() -> S,
        rejected: impl FnOnce() -> S,
    ) -> S {
        let predicate = match predicate.operand() {
            Operand::Boolean(true) => return accepted(),
            Operand::Boolean(false) => return rejected(),
            predicate => predicate,
        };

        self.open();
        let (_, first) = collect(accepted());
        let first_region = self.close(operands(&first));

        self.open();
        let (state, second) = collect(rejected());
        let second_region = self.close(operands(&second));

        self.validate_state("when_else", &second, &classes(&first));
        let outputs = self.registers(&second);
        let regions = [first_region, second_region];
        self.push(StatementKind::When { predicate, regions, outputs: outputs.clone() });
        replace(state, &outputs)
    }

    /// Repeats `body` until an exit and returns the state of that exit.
    ///
    /// Each iteration receives the state that the previous one returned, and the first one receives `initial`.
    /// The [`Iteration`] argument leaves the loop. Every loop needs at least one exit, even if [`Self::retire`] ends
    /// it. The assembler does not unroll the loop. Unroll with a host loop inside `body` where it helps.
    ///
    /// ```
    /// # use ryft_cuda::kernels::ptx::{Error, KernelSignature, Program, WarpLayout};
    /// # fn main() -> Result<(), Error> {
    /// # let mut signature = KernelSignature::new("sum");
    /// # let array = signature.pointer::<f32>("array", 4);
    /// # Program::trace(&signature, &WarpLayout::uniform(1), |k| {
    /// # let array = k.parameter(array);
    /// // Add the first 100 elements of `array`.
    /// let (_, sum) = k.repeat((k.value(0u32), k.value(0f32)), |iteration, (index, sum)| {
    ///     iteration.exit_when(index.equal(100), (index, sum));
    ///     (index + 1, sum + array.offset(index).load())
    /// });
    /// # let _ = sum;
    /// # Ok(())
    /// # })?;
    /// # Ok(())
    /// # }
    /// ```
    #[track_caller]
    pub fn repeat<S: Carried<'k>>(self, initial: S, body: impl FnOnce(Iteration<'k, S>, S) -> S) -> S {
        let (initial_state, initial) = collect(initial);
        let state = self.registers(&initial);
        let outputs = self.registers(&initial);

        let index = self.declare_loop(&initial);

        self.open();
        let iteration = Iteration { kernel: self, index, marker: PhantomData };
        let (next_state, next) = collect(body(iteration, replace(initial_state, &state)));
        self.validate_state("repeat", &next, &classes(&initial));
        let body = self.close(operands(&next));

        let initial = operands(&initial);
        self.push(StatementKind::Repeat { index, initial, state, body, outputs: outputs.clone() });
        replace(next_state, &outputs)
    }

    /// Repeats an operation until its predicate holds. Unlike a closure, this function lets errors name the call of the
    /// author.
    #[track_caller]
    pub(super) fn repeat_until(self, operation: Operation, inputs: Vec<Operand>) {
        let index = self.declare_loop(&[]);

        self.open();
        let predicate = self.record_predicate(operation, inputs).operand();
        self.push(StatementKind::Exit { repeat: index, predicate: Some(predicate), values: vec![] });
        let body = self.close(vec![]);
        self.push(StatementKind::Repeat { index, initial: vec![], state: vec![], body, outputs: vec![] });
    }

    /// Ends the kernel for the executing threads. Joins of the block or of named barriers afterwards must exclude the
    /// role. As at the end of the program, PTX does not promise that bulk copies still finish.
    /// Call [`Self::wait_for_bulk_writes`] first if they store results.
    #[track_caller]
    pub fn retire(self) {
        self.push(StatementKind::Retire);
    }

    /// Records an instruction and returns the registers that it defines. If the instruction is pure and an enclosing
    /// region already contains an equal one, then this function returns the registers of that instruction instead.
    #[track_caller]
    pub(super) fn record(self, operation: Operation, inputs: Vec<Operand>) -> Vec<Register> {
        let family = operation.family();
        let mut inputs = inputs;
        for (operand, kind) in inputs.iter_mut().zip(family.inputs()) {
            let needs_register = match operand {
                Operand::Constant { .. } | Operand::Boolean(_) => matches!(kind, InputKind::Register(_)),
                Operand::Predicate { negated, .. } => *negated,
                _ => false,
            };

            if needs_register {
                *operand = self.materialize(*operand);
            }
        }

        let pure = family.effects().is_empty();
        let key = (operation, inputs);
        if pure && let Some(outputs) = self.state.borrow().scopes.iter().rev().find_map(|scope| scope.known.get(&key)) {
            return outputs.clone();
        }

        let (operation, inputs) = key.clone();
        let outputs = {
            let mut state = self.state.borrow_mut();
            let outputs = operation.family().outputs();
            let outputs = outputs.into_iter().map(|class| state.register(class)).collect::<Vec<_>>();
            if let [output] = outputs[..] {
                let zeros = state.result_trailing_zeros(&operation, &inputs);
                state.trailing_zeros.insert(output, zeros);
            }
            outputs
        };

        let instruction = Instruction::new(operation, inputs, outputs.clone());
        if let Err(message) = instruction.validate() {
            self.fail(&instruction.operation().family().mnemonic(), message);
        }

        self.push(StatementKind::Instruction(instruction));
        if pure {
            self.state.borrow_mut().scope().known.insert(key, outputs.clone());
        }
        outputs
    }

    /// Records an instruction with a single result and returns its register.
    #[track_caller]
    pub(super) fn record_register(self, operation: Operation, inputs: Vec<Operand>) -> Register {
        self.record(operation, inputs)[0]
    }

    /// Records an instruction whose single result is an element of type `T`.
    #[track_caller]
    pub(super) fn record_value<T: Element>(self, operation: Operation, inputs: Vec<Operand>) -> Value<'k, T> {
        Value::from_operand(self, Operand::Register(self.record_register(operation, inputs)))
    }

    /// Records an instruction whose single result is a predicate.
    #[track_caller]
    pub(super) fn record_predicate(self, operation: Operation, inputs: Vec<Operand>) -> Predicate<'k> {
        let register = self.record_register(operation, inputs);
        Predicate::from_operand(self, Operand::Predicate { register, negated: false })
    }

    /// Returns how many of the lowest bits of an integer register are known to be zero, up to 31.
    pub(super) fn trailing_zeros(self, register: Register) -> u32 {
        self.state.borrow().trailing_zeros.get(&register).copied().unwrap_or_default()
    }

    /// Keeps an error about `instruction` at the source line of the caller unless an earlier one exists.
    #[track_caller]
    pub(super) fn fail(self, instruction: &str, message: String) {
        let location = Location::caller();
        let mut state = self.state.borrow_mut();
        if state.error.is_none() {
            let role = state.role.map(|role| state.assignments.roles()[role].name().to_string());
            let instruction = instruction.to_string();
            state.error = Some(Error::InvalidInstruction { instruction, role, location, message });
        }
    }

    /// Returns the type of the parameter at `index`, or [`None`] if the signature has fewer parameters.
    pub(super) fn parameter_type(self, index: u32) -> Option<ParameterType> {
        self.state.borrow().signature.parameters().get(index as usize).map(|parameter| parameter.r#type())
    }

    /// Returns the number of blocks in each cluster.
    pub(super) fn blocks_per_cluster(self) -> u32 {
        self.state.borrow().assignments.blocks_per_cluster()
    }

    /// Returns whether a branch, a loop or the program of a role is being recorded.
    pub(super) fn is_nested(self) -> bool {
        self.state.borrow().scopes.len() > 1
    }

    /// Calls `update` with the transaction barriers of the program and returns its result. An error is kept and gives
    /// the default value.
    #[track_caller]
    pub(super) fn update_transaction_barriers<T: Default>(
        self,
        update: impl FnOnce(&mut SharedObjects) -> Result<T, String>,
    ) -> T {
        let result = update(&mut self.state.borrow_mut().shared_objects);
        match result {
            Ok(value) => value,
            Err(message) => {
                self.fail("transaction_barrier", message);
                T::default()
            }
        }
    }

    /// Remembers that the program uses tensor memory and returns whether it already did.
    pub(super) fn declare_tensor_memory(self) -> bool {
        let declared = &mut self.state.borrow_mut().tensor_memory;
        let already_declared = *declared;
        *declared = true;
        already_declared
    }

    /// Moves an immediate or the complement of a predicate into a register.
    #[track_caller]
    fn materialize(self, operand: Operand) -> Operand {
        match operand {
            Operand::Predicate { register, negated: true } => {
                let input = Operand::Predicate { register, negated: false };
                let operation = Operation::Bit(BitOperation::Not(RegisterClass::Predicate));
                let register = self.record_register(operation, vec![input]);
                Operand::Predicate { register, negated: false }
            }
            Operand::Boolean(_) => {
                let operation = Operation::Conversion(ConversionOperation::Move(RegisterClass::Predicate));
                let register = self.record_register(operation, vec![operand]);
                Operand::Predicate { register, negated: false }
            }
            Operand::Constant { r#type, .. } => {
                let operation = Operation::Conversion(ConversionOperation::Move(r#type.register_class()));
                Operand::Register(self.record_register(operation, vec![operand]))
            }
            operand => operand,
        }
    }

    /// Appends a statement to the innermost open region.
    #[track_caller]
    fn push(self, kind: StatementKind) {
        let location = Location::caller();
        let terminated = {
            let mut state = self.state.borrow_mut();
            let live = state.retired.contains(&false);
            state.scope().statements.last().is_some_and(|statement| match statement.kind() {
                StatementKind::Dispatch { .. } => {
                    // Another role can still lack its program, which the verifier reports.
                    !live
                }
                kind => kind.is_terminator(),
            })
        };

        if terminated {
            self.fail(&kind.name(), "no thread reaches this statement".to_string());
        }

        let mut state = self.state.borrow_mut();
        let identifier = state.statements;
        state.statements += 1;
        state.scope().statements.push(Statement::new(identifier, location, kind));
    }

    /// Opens a nested region.
    fn open(self) {
        self.state.borrow_mut().scopes.push(Scope::default());
    }

    /// Closes the innermost region, which produces `results`.
    fn close(self, results: Vec<Operand>) -> Region {
        let scope = self.state.borrow_mut().scopes.pop().unwrap();
        Region::new(scope.statements, results)
    }

    /// Declares a loop whose state has the register classes of `initial` and returns its number.
    fn declare_loop(self, initial: &[AnyValue<'k>]) -> u32 {
        let loops = &mut self.state.borrow_mut().loops;
        loops.push(classes(initial));
        loops.len() as u32 - 1
    }

    /// Returns new registers that can hold a state.
    fn registers(self, state: &[AnyValue<'k>]) -> Vec<Register> {
        let mut builder = self.state.borrow_mut();
        state.iter().map(|value| builder.register(value.class())).collect()
    }

    /// Checks that a state has the `expected` register classes. They can differ only through a [`Carried`]
    /// implementation that visits a varying number of values.
    #[track_caller]
    fn validate_state(self, instruction: &str, state: &[AnyValue<'k>], expected: &[RegisterClass]) {
        if classes(state) != expected {
            self.fail(instruction, "the carried states have different numbers or types of values".to_string());
        }
    }

    /// Reserves `count` elements in the segment that `segment` selects. Returns the offset and size in bytes.
    #[track_caller]
    fn allocate<T: Element>(
        self,
        name: &str,
        count: u32,
        alignment: u32,
        limit: u32,
        segment: impl FnOnce(&mut KernelBuilderState) -> &mut Segment,
    ) -> (u32, u32) {
        if !alignment.is_power_of_two() || alignment < T::TYPE.size_bytes() {
            let message = format!("the alignment {} is not a power of two that suits `{}`", alignment, T::TYPE);
            self.fail(name, message);
            return (0, 0);
        }

        let mut state = self.state.borrow_mut();
        let segment = segment(&mut state);
        let used = segment.bytes();
        let allocation = count
            .checked_mul(T::TYPE.size_bytes())
            .filter(|bytes| *bytes > 0)
            .and_then(|bytes| Some((segment.allocate(bytes, alignment, limit)?, bytes)));

        // Recording an error borrows the state again.
        drop(state);

        if allocation.is_none() {
            let message = format!(
                "{} elements of `{}` do not fit into {} bytes, of which {} are in use",
                count,
                T::TYPE,
                limit,
                used,
            );

            self.fail(name, message);
        }
        allocation.unwrap_or_default()
    }

    /// Declares a barrier for all warps of the roles at the given positions.
    #[track_caller]
    fn barrier(self, positions: Vec<usize>, kind: BarrierKind) -> NamedBarrier<'k> {
        let threads = self.threads(&positions);
        let index = self.state.borrow().barriers.len();
        if index == MAXIMUM_NAMED_BARRIERS {
            self.fail(kind.name(), format!("the block already uses all {MAXIMUM_NAMED_BARRIERS} barriers"));
        }
        self.state.borrow_mut().barriers.push(BarrierDeclaration::new(positions, kind, Location::caller()));
        NamedBarrier::new(self, index as u32, threads)
    }

    /// Returns the number of threads in the roles at the given positions.
    fn threads(self, positions: &[usize]) -> u32 {
        let state = self.state.borrow();
        positions.iter().map(|position| state.assignments.roles()[*position].threads()).sum()
    }

    /// Returns the position of the role in the layout with the same [`Debug`] text.
    fn role_position<R: Debug>(self, role: &R) -> Option<usize> {
        let name = format!("{role:?}");
        self.state.borrow().assignments.roles().iter().position(|assignment| assignment.name() == name)
    }

    /// Returns the distinct positions of `roles` in the layout, in increasing order. Mistakes name `instruction`.
    #[track_caller]
    fn role_positions<R: Debug>(self, instruction: &str, roles: impl IntoIterator<Item = R>) -> Vec<usize> {
        let mut positions = Vec::new();
        for role in roles {
            match self.role_position(&role) {
                Some(position) => positions.push(position),
                None => self.fail(instruction, format!("role `{role:?}` is not part of the layout")),
            }
        }
        positions.sort_unstable();
        positions.dedup();
        positions
    }

    /// Returns the position and the warps of the role whose program is being recorded.
    pub(super) fn role(self) -> Option<(usize, Range<u32>)> {
        let state = self.state.borrow();
        state.role.map(|position| (position, state.assignments.roles()[position].warps()))
    }

    /// Returns whether a role participates in the named barrier with the given hardware index.
    pub(super) fn participates(self, role: usize, barrier: u32) -> bool {
        let state = self.state.borrow();
        state.barriers.get(barrier as usize).is_some_and(|barrier| barrier.roles().contains(&role))
    }
}

impl Debug for KernelBuilder<'_> {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        formatter.debug_struct("KernelBuilder").finish_non_exhaustive()
    }
}

/// Running iteration of [`KernelBuilder::repeat`], which can leave the loop. Branches and loops inside the body can
/// leave it as well.
pub struct Iteration<'k, S> {
    /// Builder that records the exits.
    kernel: KernelBuilder<'k>,

    /// Number of the loop.
    index: u32,

    /// State that an exit produces.
    marker: PhantomData<fn(S)>,
}

impl<'k, S: Carried<'k>> Iteration<'k, S> {
    /// Leaves the loop with `state` in the threads for which `predicate` holds.
    #[track_caller]
    pub fn exit_when(self, predicate: Predicate<'k>, state: S) {
        match predicate.operand() {
            Operand::Boolean(true) => self.exit(state),
            Operand::Boolean(false) => {}
            predicate => self.leave(Some(predicate), state),
        }
    }

    /// Leaves the loop with `state`.
    #[track_caller]
    pub fn exit(self, state: S) {
        self.leave(None, state);
    }

    /// Records an exit.
    #[track_caller]
    fn leave(self, predicate: Option<Operand>, state: S) {
        let (_, state) = collect(state);
        let expected = self.kernel.state.borrow().loops[self.index as usize].clone();
        self.kernel.validate_state("exit", &state, &expected);
        self.kernel.push(StatementKind::Exit { repeat: self.index, predicate, values: operands(&state) });
    }
}

impl<S> Copy for Iteration<'_, S> {}

impl<S> Clone for Iteration<'_, S> {
    fn clone(&self) -> Self {
        *self
    }
}

/// Mutable state of a trace.
struct KernelBuilderState {
    /// Exported name and parameters.
    signature: KernelSignature,

    /// Roles and launch resources.
    assignments: Assignments,

    /// Number of registers created so far.
    registers: u32,

    /// Number of statements recorded so far.
    statements: u32,

    /// Number of the lowest bits that are known to be zero in the results of instructions.
    trailing_zeros: HashMap<Register, u32>,

    /// Register classes of the state of each loop in the order of recording.
    loops: Vec<Vec<RegisterClass>>,

    /// Open regions from the outermost to the innermost.
    scopes: Vec<Scope>,

    /// Position of the role whose program is being recorded.
    role: Option<usize>,

    /// Whether the program of each role ended the kernel for its warps.
    retired: Vec<bool>,

    /// Dynamic shared memory.
    shared: Segment,

    /// Private memory.
    local: Segment,

    /// Named barriers in the order of their hardware indices.
    barriers: Vec<BarrierDeclaration>,

    /// Transaction barriers and allocations in shared memory.
    shared_objects: SharedObjects,

    /// Whether the program has a handle for its tensor memory.
    tensor_memory: bool,

    /// First mistake of the author.
    error: Option<Error>,
}

impl KernelBuilderState {
    /// Creates a register.
    fn register(&mut self, class: RegisterClass) -> Register {
        self.registers += 1;
        Register::new(self.registers - 1, class)
    }

    /// Returns how many of the lowest bits are known to be zero in the integer result of an instruction, up to 31.
    ///
    /// Pointers derive their alignment from this number, so an index that is a product with a constant needs no
    /// promise of the author. The rule looks at one instruction. State of loops and branches counts as unknown.
    fn result_trailing_zeros(&self, operation: &Operation, inputs: &[Operand]) -> u32 {
        let zeros = |index: usize| match inputs[index] {
            Operand::Register(register) => self.trailing_zeros.get(&register).copied().unwrap_or_default(),
            Operand::Constant { bits, .. } => bits.trailing_zeros(),
            _ => 0,
        };

        let zeros = match operation {
            Operation::Arithmetic(operation) => match operation {
                ArithmeticOperation::Multiply(r#type, _) | ArithmeticOperation::MultiplyWide(r#type)
                    if r#type.is_integer() =>
                {
                    zeros(0) + zeros(1)
                }
                ArithmeticOperation::MultiplyAdd(r#type, _) if r#type.is_integer() => {
                    (zeros(0) + zeros(1)).min(zeros(2))
                }
                ArithmeticOperation::Add(r#type, _)
                | ArithmeticOperation::Subtract(r#type, _)
                | ArithmeticOperation::Minimum(r#type)
                | ArithmeticOperation::Maximum(r#type)
                    if r#type.is_integer() =>
                {
                    zeros(0).min(zeros(1))
                }
                _ => 0,
            },
            Operation::Bit(BitOperation::ShiftLeft(_)) => match inputs[1] {
                Operand::Constant { bits, .. } => zeros(0).saturating_add(bits as u32),
                _ => zeros(0),
            },
            _ => 0,
        };

        zeros.min(31)
    }

    /// Returns the innermost open region.
    fn scope(&mut self) -> &mut Scope {
        self.scopes.last_mut().unwrap()
    }
}

/// Open region.
#[derive(Default)]
struct Scope {
    /// Statements recorded so far.
    statements: Vec<Statement>,

    /// Outputs of the pure instructions in this region.
    known: HashMap<(Operation, Vec<Operand>), Vec<Register>>,
}

/// Returns a state with every value reduced to a single operand, together with those operands.
#[track_caller]
fn collect<'k, S: Carried<'k>>(state: S) -> (S, Vec<AnyValue<'k>>) {
    let mut values = Vec::new();
    let state = state.map_values(&mut |value| {
        values.push(value);
        value
    });

    (state, values)
}

/// Returns a state whose values are the given registers. A value without a register of its class stays as it is, which
/// only happens after a reported mismatch.
#[track_caller]
fn replace<'k, S: Carried<'k>>(state: S, registers: &[Register]) -> S {
    let mut registers = registers.iter();
    state.map_values(&mut |value| match registers.next() {
        Some(register) if register.class() == value.class() => {
            AnyValue::new(Operand::Register(*register), value.class())
        }
        _ => value,
    })
}

/// Returns the operands of a collected state.
fn operands(state: &[AnyValue<'_>]) -> Vec<Operand> {
    state.iter().map(|value| value.operand()).collect()
}

/// Returns the register classes of a collected state.
fn classes(state: &[AnyValue<'_>]) -> Vec<RegisterClass> {
    state.iter().map(|value| value.class()).collect()
}

#[cfg(test)]
mod tests {
    use indoc::indoc;
    use pretty_assertions::assert_eq;

    use crate::kernels::ptx::tests::{error, instructions, program_instructions, trace_error};
    use crate::kernels::ptx::{Axis, MemoryOrder, MemoryScope, Target, WarpLayout};

    use super::*;

    /// State with a number of values that its type does not fix.
    struct Values<'k>(Vec<Value<'k, u32>>);

    impl<'k> Carried<'k> for Values<'k> {
        fn map_values(self, map: &mut dyn FnMut(AnyValue<'k>) -> AnyValue<'k>) -> Self {
            Self(self.0.into_iter().map(|value| value.map_values(map)).collect())
        }
    }

    #[test]
    fn test_kernel_builder_trace() {
        // The first mistake wins over its consequences and over an error of the closure.
        let result = Program::trace(&KernelSignature::new("test"), &WarpLayout::uniform(1), |k| {
            k.shared::<u32>(0, 4);
            k.shared::<u32>(1, 3);
            Err(Error::InvalidLayout { message: "consequence".to_string() })
        });
        assert_eq!(error(result).2, "0 elements of `u32` do not fit into 232448 bytes, of which 0 are in use",);

        let result = Program::trace(&KernelSignature::new("test"), &WarpLayout::uniform(1), |_| {
            Err(Error::InvalidLayout { message: "unsuitable shape".to_string() })
        });
        assert_eq!(result.unwrap_err().to_string(), "unsuitable shape");
    }

    #[test]
    fn test_kernel_builder_shared() {
        let error = |body: fn(KernelBuilder<'_>)| trace_error(|k, _, _| body(k));
        assert_eq!(
            error(|k| {
                k.shared::<u32>(1, 2);
            }),
            ("shared".to_string(), "the alignment 2 is not a power of two that suits `u32`".to_string()),
        );
        assert_eq!(
            error(|k| {
                k.shared::<u32>(1024, 2048);
            }),
            ("shared".to_string(), "the alignment 2048 exceeds 1024 bytes".to_string()),
        );
        assert_eq!(
            error(|k| {
                k.shared::<u32>(1000, 4);
                k.shared::<f64>(30_000, 8);
            }),
            (
                "shared".to_string(),
                "30000 elements of `f64` do not fit into 232448 bytes, of which 4000 are in use".to_string(),
            ),
        );
        assert_eq!(
            error(|k| {
                k.local::<f64>(1 << 20, 8);
            })
            .0,
            "local",
        );

        // The error names the call of the author.
        let mut line = 0;
        let program = Program::trace(&KernelSignature::new("test"), &WarpLayout::uniform(1), |k| {
            line = line!() + 1;
            k.shared::<u32>(0, 4);
            Ok(())
        });
        match program {
            Err(Error::InvalidInstruction { location, .. }) => assert_eq!(location.line(), line),
            result => panic!("expected an invalid instruction, got {:?}", result.map(|_| ())),
        }
    }

    #[test]
    fn test_kernel_builder_named_barrier() {
        assert_eq!(
            trace_error(|k, _, _| {
                k.named_barrier(["Load"]);
            }),
            ("named_barrier".to_string(), "role `\"Load\"` is not part of the layout".to_string()),
        );
        assert_eq!(
            trace_error(|k, _, _| {
                for _ in 0..17 {
                    k.named_barrier([()]);
                }
            })
            .1,
            "the block already uses all 16 barriers",
        );
    }

    #[test]
    fn test_kernel_builder_paired_barriers() {
        let error = |warps: u32| {
            let layout = WarpLayout::new().with_role(0..4, 'a').with_role(4..4 + warps, 'b');
            error(Program::trace(&KernelSignature::new("test"), &layout, |k| {
                k.paired_barriers(['a', 'b']);
                Ok(())
            }))
            .2
        };
        assert_eq!(error(6), "the 4 warps of role `'a'` do not divide the 6 barriers");
        assert_eq!(error(20), "20 more barriers exceed the 16 barriers of a block");
    }

    #[test]
    fn test_kernel_builder_block_barrier() {
        // Without the retired role, the block needs another barrier with fewer threads.
        let layout = WarpLayout::new().with_role(0..1, 'a').with_role(1..4, 'b');
        let program = Program::trace(&KernelSignature::new("test"), &layout, |k| {
            assert_eq!(k.block_barrier().threads(), 128);
            k.block_barrier().join();
            k.block_barrier().join();
            k.on('a', || k.retire());
            k.on('b', || {});
            assert_eq!(k.block_barrier().threads(), 96);
            k.block_barrier().join();
            Ok(())
        });
        assert_eq!(program.unwrap().verify(Target::Sm100a).unwrap().resources().named_barriers(), 2);

        // The single warp of `'a'` has already arrived at the barrier of the author when it joins the one of the block.
        let layout = WarpLayout::new().with_role(0..1, 'a').with_role(1..2, 'b');
        let program = Program::trace(&KernelSignature::new("test"), &layout, |k| {
            let full = k.named_barrier(['a', 'b']);
            k.on('a', || {
                full.arrive();
                k.block_barrier().join();
            });
            k.on('b', || {
                full.join();
                k.block_barrier().join();
            });
            Ok(())
        });
        assert_eq!(
            program_instructions(program),
            indoc! {"
                mov.u32 %r1, %tid.x;
                shr.u32 %r1, %r1, 5;
                setp.ge.u32 %p1, %r1, 1;
                @%p1 bra.uni $L3;
                bar.arrive 0, 64;
                bar.sync 1, 64;
                bra.uni $L1;
                $L3:
                bar.sync 0, 64;
                bar.sync 1, 64;
                $L1:
            "},
        );
    }

    #[test]
    fn test_kernel_builder_on() {
        /// Traces a program with the roles `'a'` and `'b'`.
        fn trace(body: impl for<'k> FnOnce(KernelBuilder<'k>)) -> Result<Program, Error> {
            let layout = WarpLayout::new()
                .with_role(0..4, 'a')
                .with_role(4..6, 'b')
                .with_role(6..8, 'c')
                .with_initial_registers(128)
                .with_warpgroup_registers([192, 64]);
            Program::trace(&KernelSignature::new("test"), &layout, |k| {
                body(k);
                Ok(())
            })
        }

        // The requests precede the roles of each warpgroup, and only the first division contains them.
        let program = trace(|k| {
            k.on('a', || k.fence(MemoryOrder::Acquire, MemoryScope::Block));
            k.on('b', || k.fence(MemoryOrder::Release, MemoryScope::Block));
            k.on('c', || k.retire());
            k.on('b', || k.fence(MemoryOrder::Release, MemoryScope::Device));
            k.on('a', || k.fence(MemoryOrder::Acquire, MemoryScope::Device));
        });
        let ptx = program.unwrap().verify(Target::Sm100a).unwrap().emit(None).unwrap();
        assert_eq!(
            ptx.text(),
            indoc! {"
                .version 8.6
                .target sm_100a
                .address_size 64

                .visible .entry test(
                )
                .reqntid 256, 1, 1
                .maxnreg 128
                {
                    .reg .pred %p<4>;
                    .reg .b32 %r<2>;

                    mov.u32 %r1, %tid.x;
                    shr.u32 %r1, %r1, 5;
                    setp.ge.u32 %p1, %r1, 4;
                    @%p1 bra.uni $L2;
                    setmaxnreg.inc.sync.aligned.u32 192;
                    fence.acquire.cta;
                    bra.uni $L1;
                $L2:
                    setmaxnreg.dec.sync.aligned.u32 64;
                    setp.ge.u32 %p2, %r1, 6;
                    @%p2 bra.uni $L5;
                    fence.release.cta;
                    bra.uni $L1;
                $L5:
                    ret;
                $L1:
                    setp.ge.u32 %p3, %r1, 4;
                    @%p3 bra.uni $L8;
                    fence.acquire.gpu;
                    bra.uni $L7;
                $L8:
                    fence.release.gpu;
                $L7:
                    ret;
                }
            "},
        );

        let error = |body: fn(KernelBuilder<'_>)| {
            let (instruction, _, message) = error(trace(body));
            assert_eq!(instruction, "on");
            message
        };
        assert_eq!(error(|k| k.on('d', || {})), "role `'d'` is not part of the layout");
        assert_eq!(error(|k| k.on('a', || k.on('b', || {}))), "role `'b'` starts inside another role or a branch");
        assert_eq!(
            error(|k| {
                k.on('a', || k.retire());
                k.on('a', || {});
            }),
            "role `'a'` has retired",
        );
        assert_eq!(
            error(|k| {
                k.on('a', || {});
                k.on('b', || {});
            }),
            "role `'c'` has no program in this group of `on` calls, and statements between `on` calls start a new \
             group",
        );
    }

    #[test]
    fn test_kernel_builder_when() {
        let ptx = instructions(|k, data, _| {
            let [a, b] = data.load_vector();
            let predicate = a.less_than(b);

            // A single instruction carries the guard. Joins and longer bodies need a branch.
            k.when(predicate, || data.store(1));
            k.when(predicate, || {
                data.store(2);
                data.offset(1).store(3);
            });
            k.when(k.special(SpecialRegister::BlockIndex(Axis::X)).equal(0), || k.warp_barrier());

            // Known predicates select a side while tracing.
            k.when(k.predicate(true), || data.store(4));
            k.when(k.predicate(false), || data.store(5));

            // A branch without effects leaves no trace.
            k.when(predicate, || {});
            k.when(predicate, || {
                let _ = a + b;
            });
        });
        assert_eq!(
            ptx,
            indoc! {"
                ld.param.b64 %rd1, [test_data];
                ld.global.v2.b32 {%r1, %r2}, [%rd1];
                setp.lt.u32 %p1, %r1, %r2;
                @%p1 st.global.b32 [%rd1], 1;
                @!%p1 bra.uni $L2;
                st.global.b32 [%rd1], 2;
                st.global.b32 [%rd1+4], 3;
                $L2:
                mov.u32 %r3, %ctaid.x;
                setp.eq.u32 %p2, %r3, 0;
                @!%p2 bra.uni $L4;
                bar.warp.sync -1;
                $L4:
                st.global.b32 [%rd1], 4;
            "},
        );
    }

    #[test]
    fn test_kernel_builder_when_divergent() {
        // Threads of one warp can take different sides, so the branch must not claim that they agree.
        let ptx = instructions(|k, data, _| {
            k.when(k.special(SpecialRegister::WarpThreadIndex).less_than(8), || {
                data.store(1);
                data.offset(1).store(2);
            });
        });
        assert_eq!(
            ptx,
            indoc! {"
                ld.param.b64 %rd1, [test_data];
                mov.u32 %r1, %laneid;
                setp.lt.u32 %p1, %r1, 8;
                @!%p1 bra $L2;
                st.global.b32 [%rd1], 1;
                st.global.b32 [%rd1+4], 2;
                $L2:
            "},
        );
    }

    #[test]
    fn test_kernel_builder_when_else() {
        let ptx = instructions(|k, data, sink| {
            let [a, b] = data.load_vector();
            let state = k.when_else(a.less_than(b), || (a + b, k.value(1u32)), || (a, b));
            sink.keep(state);
        });
        assert_eq!(
            ptx,
            indoc! {"
                ld.param.b64 %rd2, [test_data];
                ld.global.v2.b32 {%r1, %r2}, [%rd2];
                setp.lt.u32 %p1, %r1, %r2;
                @!%p1 bra.uni $L2;
                add.u32 %r3, %r1, %r2;
                mov.b32 %r1, %r3;
                mov.b32 %r2, 1;
                $L2:
            "},
        );

        assert_eq!(
            trace_error(|k, data, _| {
                let value = data.load();
                k.when_else(value.equal(0), || Values(vec![value]), || Values(vec![value; 2]));
            }),
            ("when_else".to_string(), "the carried states have different numbers or types of values".to_string()),
        );

        // The result claims only what both sides know, which is the alignment of the element type.
        instructions(|k, data, _| {
            let pointer = k.when_else(data.load().equal(0), || data.offset(1), || data);
            assert_eq!((data.offset(1).alignment(), data.alignment(), pointer.alignment()), (4, 32, 4));
        });
        for exchange in [false, true] {
            let error = trace_error(|k, data, _| {
                let sides = [data.cast::<u16>().offset(1).cast::<u32>(), data];
                let [accepted, rejected] = if exchange { [sides[1], sides[0]] } else { sides };
                k.when_else(data.load().equal(0), || accepted, || rejected).store(1);
            });
            let message = "a pointer in the state of a loop or branch needs an address that is a multiple of 4 bytes, \
                           but only 2 is known";
            assert_eq!(error, ("pointer".to_string(), message.to_string()));
        }
    }

    #[test]
    fn test_kernel_builder_when_else_shared_registers() {
        // The first output keeps the register of `a`. The code behind the branch reads `b`, so the other one cannot.
        let ptx = instructions(|k, data, sink| {
            let [a, b] = data.load_vector();
            let state = k.when_else(a.less_than(b), || (a, b), || (a + b, a * b));
            sink.keep((state, b + 1));
        });
        assert_eq!(
            ptx,
            indoc! {"
                ld.param.b64 %rd2, [test_data];
                ld.global.v2.b32 {%r1, %r2}, [%rd2];
                setp.lt.u32 %p1, %r1, %r2;
                @!%p1 bra.uni $L1;
                mov.b32 %r3, %r2;
                bra.uni $L2;
                $L1:
                add.u32 %r4, %r1, %r2;
                mul.lo.u32 %r5, %r1, %r2;
                mov.b32 %r1, %r4;
                mov.b32 %r3, %r5;
                $L2:
                add.u32 %r6, %r2, 1;
            "},
        );

        // Both sides pass on both values, so one of them exchanges two registers through a copy. A value gives its
        // register to one output only.
        let ptx = instructions(|k, data, sink| {
            let [a, b] = data.load_vector();
            sink.keep(k.when_else(a.less_than(b), || (b, a, a), || (a, b, b)));
        });
        assert_eq!(
            ptx,
            indoc! {"
                ld.param.b64 %rd2, [test_data];
                ld.global.v2.b32 {%r1, %r2}, [%rd2];
                setp.lt.u32 %p1, %r1, %r2;
                @!%p1 bra.uni $L1;
                mov.b32 %r3, %r1;
                mov.b32 %r4, %r1;
                mov.b32 %r1, %r2;
                mov.b32 %r2, %r4;
                bra.uni $L2;
                $L1:
                mov.b32 %r3, %r2;
                $L2:
            "},
        );

        // Every iteration reads `a` again, so nothing in the loop may overwrite it.
        let ptx = instructions(|k, data, sink| {
            let a = data.load();
            let count = k.repeat(k.value(0u32), |iteration, count| {
                let next = count + 1;
                data.store(k.when_else(next.less_than(3), || a + next, || a));
                iteration.exit_when(next.equal(9), next);
                next
            });
            sink.keep(count);
        });
        assert_eq!(
            ptx,
            indoc! {"
                ld.param.b64 %rd2, [test_data];
                ld.global.b32 %r1, [%rd2];
                mov.b32 %r2, 0;
                $L1:
                .pragma \"nounroll\";
                add.u32 %r3, %r2, 1;
                setp.lt.u32 %p1, %r3, 3;
                @!%p1 bra.uni $L3;
                add.u32 %r4, %r1, %r3;
                mov.b32 %r5, %r4;
                bra.uni $L4;
                $L3:
                mov.b32 %r5, %r1;
                $L4:
                st.global.b32 [%rd2], %r5;
                setp.eq.u32 %p2, %r3, 9;
                mov.b32 %r6, %r3;
                mov.b32 %r2, %r3;
                @!%p2 bra.uni $L1;
                $L2:
            "},
        );
    }

    #[test]
    fn test_kernel_builder_repeat() {
        let ptx = instructions(|k, data, sink| {
            let count = data.load();

            // The exit at the end of the body becomes the branch back.
            let sum = k.repeat((k.value(0u32), k.value(0u32)), |iteration, (index, sum)| {
                let next = (index + 1, sum + data.offset(index).load());
                iteration.exit_when(next.0.equal(count), next);
                next
            });
            sink.keep(sum);
        });
        assert_eq!(
            ptx,
            indoc! {"
                ld.param.b64 %rd2, [test_data];
                ld.global.b32 %r1, [%rd2];
                mov.b32 %r2, 0;
                mov.b32 %r3, 0;
                $L1:
                .pragma \"nounroll\";
                add.u32 %r4, %r2, 1;
                mul.wide.u32 %rd3, %r2, 4;
                add.u64 %rd4, %rd2, %rd3;
                ld.global.b32 %r5, [%rd4];
                add.u32 %r6, %r3, %r5;
                setp.eq.u32 %p1, %r4, %r1;
                mov.b32 %r7, %r4;
                mov.b32 %r8, %r6;
                mov.b32 %r2, %r4;
                mov.b32 %r3, %r6;
                @!%p1 bra.uni $L1;
                $L2:
            "},
        );
    }

    #[test]
    fn test_kernel_builder_repeat_swap() {
        let ptx = instructions(|k, data, sink| {
            // Both values change at the same time, so one of them needs a copy.
            let [a, b] = data.load_vector();
            let state = k.repeat((a, b, k.value(0u32)), |iteration, (a, b, index)| {
                iteration.exit_when(index.equal(9), (a, b, index));
                data.store(a);
                (b, a, index + 1)
            });
            sink.keep(state);
        });
        assert_eq!(
            ptx,
            indoc! {"
                ld.param.b64 %rd2, [test_data];
                ld.global.v2.b32 {%r1, %r2}, [%rd2];
                mov.b32 %r3, %r1;
                mov.b32 %r4, %r2;
                mov.b32 %r5, 0;
                $L1:
                .pragma \"nounroll\";
                setp.eq.u32 %p1, %r5, 9;
                mov.b32 %r6, %r3;
                mov.b32 %r7, %r4;
                mov.b32 %r8, %r5;
                @%p1 bra.uni $L2;
                st.global.b32 [%rd2], %r3;
                add.u32 %r9, %r5, 1;
                mov.b32 %r5, %r9;
                mov.b32 %r10, %r3;
                mov.b32 %r3, %r4;
                mov.b32 %r4, %r10;
                bra.uni $L1;
                $L2:
            "},
        );
    }

    #[test]
    fn test_kernel_builder_retire() {
        let ptx = instructions(|k, data, _| {
            k.when(data.load().equal(0), || k.retire());
            data.store(1);
        });
        assert_eq!(
            ptx,
            indoc! {"
                ld.param.b64 %rd1, [test_data];
                ld.global.b32 %r1, [%rd1];
                setp.eq.u32 %p1, %r1, 0;
                @!%p1 bra.uni $L2;
                ret;
                $L2:
                st.global.b32 [%rd1], 1;
            "},
        );
        assert_eq!(
            trace_error(|k, data, _| {
                k.retire();
                data.store(1);
            }),
            ("st.global.b32".to_string(), "no thread reaches this statement".to_string()),
        );
    }

    #[test]
    fn test_kernel_builder_record() {
        let ptx = instructions(|k, data, sink| {
            let value = data.load();
            let product = value * 3;
            k.when(value.equal(0), || {
                // The branch reuses the product of the enclosing region.
                data.store(value * 3);
                data.store(value * 5);
            });

            // A result of a branch is not available behind it.
            sink.keep((product, value * 5));
        });
        assert_eq!(
            ptx,
            indoc! {"
                ld.param.b64 %rd2, [test_data];
                ld.global.b32 %r1, [%rd2];
                mul.lo.u32 %r2, %r1, 3;
                setp.eq.u32 %p1, %r1, 0;
                @!%p1 bra.uni $L2;
                st.global.b32 [%rd2], %r2;
                mul.lo.u32 %r3, %r1, 5;
                st.global.b32 [%rd2], %r3;
                $L2:
                mul.lo.u32 %r4, %r1, 5;
            "},
        );
    }

    #[test]
    fn test_iteration_exit() {
        // The state of an exit has the types of the initial one. They can only vary in a structure of the author.
        assert_eq!(
            trace_error(|k, data, _| {
                let value = data.load();
                k.repeat(Values(vec![value]), |iteration, state| {
                    iteration.exit(Values(vec![value; 2]));
                    state
                });
            }),
            ("exit".to_string(), "the carried states have different numbers or types of values".to_string()),
        );

        // An inner loop can leave the outer one.
        let ptx = instructions(|k, data, sink| {
            let result = k.repeat(k.value(0u32), |outer, index| {
                k.repeat((), |inner, ()| {
                    outer.exit_when(data.load().equal(1), index);
                    inner.exit(());
                });
                index + 1
            });
            sink.keep(result);
        });
        assert_eq!(
            ptx,
            indoc! {"
                ld.param.b64 %rd2, [test_data];
                mov.b32 %r1, 0;
                $L1:
                .pragma \"nounroll\";
                $L3:
                .pragma \"nounroll\";
                ld.global.b32 %r2, [%rd2];
                setp.eq.u32 %p1, %r2, 1;
                mov.b32 %r3, %r1;
                @%p1 bra.uni $L2;
                bra.uni $L4;
                $L4:
                add.u32 %r4, %r1, 1;
                mov.b32 %r1, %r4;
                bra.uni $L1;
                $L2:
            "},
        );
    }
}
