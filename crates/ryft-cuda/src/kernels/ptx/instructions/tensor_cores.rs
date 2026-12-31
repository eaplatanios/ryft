//! Tensor memory and matrix products of the fifth generation of tensor cores.
//!
//! Tensor memory is separate from all other memory of a block. A warp allocates columns of it, warps move rows between
//! it and their registers, and tensor cores read and write it while they multiply matrices. Authors use these
//! instructions through [`TensorMemory`](crate::kernels::ptx::TensorMemory),
//! [`TensorColumns`](crate::kernels::ptx::TensorColumns) and [`MatrixProduct`](crate::kernels::ptx::MatrixProduct),
//! which know which columns an instruction accesses. The operations record those columns, so the verifier can follow
//! the lifetime of an allocation.

use std::iter::{once, repeat_n};

use crate::kernels::ptx::builder::KernelBuilder;
use crate::kernels::ptx::instructions::transaction_barriers::TransactionBarrier;
use crate::kernels::ptx::instructions::{Effect, InputKind, InstructionFamily, Operand, Operation, Variation};
use crate::kernels::ptx::targets::Capability;
use crate::kernels::ptx::tensor_memory::{TENSOR_MEMORY_COLUMNS, TensorRange};
use crate::kernels::ptx::transactions::{BarrierBlocks, BarrierReference, TransactionEffect};
use crate::kernels::ptx::types::{AddressSpace, RegisterClass};

/// Largest number of registers that one instruction moves between a thread and tensor memory.
const MAXIMUM_REGISTERS: usize = 128;

/// Blocks whose tensor memory a matrix product covers. All tensor core instructions of a kernel need the same group.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum TensorCoreGroup {
    /// Block that executes the instruction.
    Block,

    /// Two blocks of a cluster whose ranks differ only in the lowest bit. One of them issues the products of both.
    /// Both allocate and release tensor memory together.
    ///
    /// Every block needs a peer, so the clusters of the kernel must have an even number of blocks.
    BlockPair,
}

impl TensorCoreGroup {
    /// Returns the number of blocks.
    pub const fn blocks(self) -> u32 {
        match self {
            Self::Block => 1,
            Self::BlockPair => 2,
        }
    }

    /// Returns the PTX modifier without the leading period.
    const fn name(self) -> &'static str {
        match self {
            Self::Block => "cta_group::1",
            Self::BlockPair => "cta_group::2",
        }
    }
}

/// Side of a thread synchronization on which [`KernelBuilder::tensor_fence`] orders tensor core instructions.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum TensorFence {
    /// Orders earlier accesses of the executing thread before a following arrival or join.
    BeforeSynchronization,

    /// Orders later accesses of the executing thread after a preceding wait or join.
    AfterSynchronization,
}

/// Movement of one row for each thread between tensor memory and registers (i.e., `.32x32b`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct TensorAccess {
    /// Columns of the first or only range, with one register of each thread for each of them.
    range: TensorRange,

    /// Number of ranges among which the address selects.
    candidates: u32,

    /// Distance between the first columns of successive candidates.
    distance: u32,
}

impl TensorAccess {
    /// Creates an access to `range` or to one of `candidates` ranges at multiples of `distance` columns from it.
    pub(crate) const fn new(range: TensorRange, candidates: u32, distance: u32) -> Self {
        Self { range, candidates, distance }
    }

    /// Returns all columns that the instruction can access.
    pub(crate) fn ranges(self) -> impl Iterator<Item = TensorRange> {
        (0..self.candidates).map(move |index| self.range.shifted(index * self.distance))
    }

    /// Returns the number of registers of each thread.
    fn registers(self) -> usize {
        self.range.columns().len()
    }

    /// Returns the PTX instruction for a load or a store.
    fn mnemonic(self, name: &str) -> String {
        format!("tcgen05.{}.sync.aligned.32x32b.x{}.b32", name, self.registers())
    }
}

/// Memory from which a product reads its left-hand side input.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum ProductInput {
    /// Shared memory with the size of the complete matrix in bytes.
    Shared(u32),

    /// Columns of tensor memory.
    Tensor(TensorRange),
}

/// Matrix product with the memory that it accesses.
///
/// Its inputs are the address of the tensor memory, the left-hand side input, the descriptor of the right-hand side
/// input and the predicate that selects accumulation. The memory operands of the matrices in shared memory follow, the
/// right-hand side one first. They do not appear in the PTX, but tell the verifier what the descriptors describe.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct ProductOperation {
    /// Blocks that the product covers.
    group: TensorCoreGroup,

    /// Instruction descriptor.
    descriptor: u32,

    /// Columns of the result.
    result: TensorRange,

    /// Location of the left-hand side input.
    left: ProductInput,

    /// Size of the right-hand side input in shared memory in bytes.
    right_bytes: u32,
}

impl ProductOperation {
    /// Creates a product.
    pub(crate) const fn new(
        group: TensorCoreGroup,
        descriptor: u32,
        result: TensorRange,
        left: ProductInput,
        right_bytes: u32,
    ) -> Self {
        Self { group, descriptor, result, left, right_bytes }
    }

    /// Returns the columns of the result.
    pub(crate) const fn result(self) -> TensorRange {
        self.result
    }

    /// Returns the part of the descriptor that holds the number of rows and columns. Products are ordered only with
    /// products of the same shape.
    pub(crate) const fn shape(self) -> u32 {
        self.descriptor >> 17
    }

    /// Returns the columns of the left-hand side input, or [`None`] if it resides in shared memory.
    pub(crate) const fn left(self) -> Option<TensorRange> {
        match self.left {
            ProductInput::Shared(_) => None,
            ProductInput::Tensor(range) => Some(range),
        }
    }
}

/// Use of tensor memory or tensor cores.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum TensorCoreOperation {
    /// Reservation of all columns, which stores their address in shared memory.
    Allocate(TensorCoreGroup),

    /// Return of all columns.
    Release(TensorCoreGroup),

    /// End of the right of the block to allocate, which lets the next block on the same processor allocate.
    RelinquishPermit(TensorCoreGroup),

    /// Collective load of one warp.
    Load(TensorAccess),

    /// Collective store of one warp.
    Store(TensorAccess),

    /// Wait until earlier loads of the executing warp have finished.
    WaitForLoads,

    /// Wait until earlier stores of the executing warp have finished.
    WaitForStores,

    /// Matrix product that one thread issues.
    Multiply(ProductOperation),

    /// Arrival at a transaction barrier once all earlier products of the executing thread have finished.
    Commit {
        /// Blocks that the products cover.
        group: TensorCoreGroup,

        /// Barrier that receives the arrival, possibly in several blocks.
        barrier: BarrierReference,
    },

    /// Ordering of tensor core instructions around the synchronization of threads.
    Fence(TensorFence),
}

impl TensorCoreOperation {
    /// Creates a [`Self::Commit`] with its operands. `blocks` is a mask of the blocks whose barriers receive the
    /// arrival, or [`None`] for the block that `barrier` names.
    #[track_caller]
    pub(crate) fn commit(
        group: TensorCoreGroup,
        barrier: TransactionBarrier<'_>,
        blocks: Option<Operand>,
    ) -> (Self, Vec<Operand>) {
        let (barrier, inputs) = match blocks {
            Some(blocks) => barrier.multicast_reference(0, blocks),
            None => barrier.reference(0),
        };

        (Self::Commit { group, barrier }, inputs)
    }
}

impl InstructionFamily for TensorCoreOperation {
    fn inputs(&self) -> Vec<InputKind> {
        let address = InputKind::Register(RegisterClass::Bits32);
        let common_address = InputKind::Uniform(RegisterClass::Bits32, "the address in tensor memory");
        match self {
            Self::Allocate(_) => vec![InputKind::Memory(AddressSpace::Shared)],
            Self::Release(_) | Self::Load(_) => vec![common_address],
            Self::Store(access) => {
                let mut inputs = vec![common_address];
                inputs.extend(repeat_n(address, access.registers()));
                inputs
            }
            Self::RelinquishPermit(_) | Self::WaitForLoads | Self::WaitForStores | Self::Fence(_) => vec![],
            Self::Multiply(product) => {
                let descriptor = InputKind::Register(RegisterClass::Bits64);
                let memory = InputKind::Memory(AddressSpace::Shared);
                let accumulate = InputKind::Value(RegisterClass::Predicate);
                match product.left {
                    ProductInput::Shared(_) => vec![address, descriptor, descriptor, accumulate, memory, memory],
                    ProductInput::Tensor(_) => vec![address, address, descriptor, accumulate, memory],
                }
            }
            Self::Commit { barrier, .. } => barrier.inputs(),
        }
    }

    fn outputs(&self) -> Vec<RegisterClass> {
        match self {
            Self::Load(access) => vec![RegisterClass::Bits32; access.registers()],
            _ => vec![],
        }
    }

    fn validate(&self) -> Result<(), String> {
        match self {
            Self::Load(access) | Self::Store(access)
                if access.registers() > MAXIMUM_REGISTERS || !access.registers().is_power_of_two() =>
            {
                Err(format!(
                    "an access moves a power of two of up to {} columns for each thread, got {}",
                    MAXIMUM_REGISTERS,
                    access.registers(),
                ))
            }
            _ => Ok(()),
        }
    }

    fn effects(&self) -> Vec<Effect> {
        match self {
            Self::Allocate(group) => {
                let manages = Effect::Transaction(TransactionEffect::ManageTensorMemory(*group));
                vec![Effect::JoinWarp, Effect::Write(AddressSpace::Shared), manages]
            }
            Self::Release(group) | Self::RelinquishPermit(group) => {
                vec![Effect::JoinWarp, Effect::Transaction(TransactionEffect::ManageTensorMemory(*group))]
            }
            Self::Load(_) | Self::Store(_) | Self::WaitForLoads | Self::WaitForStores => vec![Effect::JoinWarp],
            Self::Multiply(product) => {
                let left_bytes = match product.left {
                    ProductInput::Shared(bytes) => Some(bytes),
                    ProductInput::Tensor(_) => None,
                };

                let reads = once(product.right_bytes).chain(left_bytes).enumerate().map(|(index, bytes)| {
                    Effect::Transaction(TransactionEffect::ReadShared { input: 4 + index, bytes, grouped: false })
                });

                let controls = Effect::Transaction(TransactionEffect::ControlTensorCores(product.group));
                once(controls).chain(reads).collect()
            }
            Self::Commit { group, barrier } => vec![
                Effect::Transaction(TransactionEffect::ControlTensorCores(*group)),
                Effect::Transaction(TransactionEffect::Arrive { barrier: *barrier, bytes: 0 }),
                Effect::Fence,
            ],
            Self::Fence(_) => vec![Effect::Fence],
        }
    }

    fn variation(&self, _inputs: &[Variation]) -> Variation {
        Variation::Thread
    }

    fn capability(&self) -> Option<Capability> {
        Some(Capability::TensorMemory)
    }

    fn mnemonic(&self) -> String {
        match self {
            Self::Allocate(group) => format!("tcgen05.alloc.{}.sync.aligned.shared::cta.b32", group.name()),
            Self::Release(group) => format!("tcgen05.dealloc.{}.sync.aligned.b32", group.name()),
            Self::RelinquishPermit(group) => {
                format!("tcgen05.relinquish_alloc_permit.{}.sync.aligned", group.name())
            }
            Self::Load(access) => access.mnemonic("ld"),
            Self::Store(access) => access.mnemonic("st"),
            Self::WaitForLoads => "tcgen05.wait::ld.sync.aligned".to_string(),
            Self::WaitForStores => "tcgen05.wait::st.sync.aligned".to_string(),
            Self::Multiply(product) => format!("tcgen05.mma.{}.kind::f16", product.group.name()),
            Self::Commit { group, barrier } => {
                let multicast = if barrier.blocks() == BarrierBlocks::Mask { ".multicast::cluster" } else { "" };
                format!("tcgen05.commit.{}.mbarrier::arrive::one.shared::cluster{}.b64", group.name(), multicast)
            }
            Self::Fence(TensorFence::BeforeSynchronization) => "tcgen05.fence::before_thread_sync".to_string(),
            Self::Fence(TensorFence::AfterSynchronization) => "tcgen05.fence::after_thread_sync".to_string(),
        }
    }

    fn print(&self, inputs: &[String], outputs: &[String]) -> String {
        let mnemonic = self.mnemonic();
        match self {
            Self::Allocate(_) | Self::Release(_) => format!("{} {}, {}", mnemonic, inputs[0], TENSOR_MEMORY_COLUMNS),
            Self::Load(access) => {
                format!("{} {{{}}}, {}", mnemonic, outputs.join(", "), print_address(&inputs[0], access.range.start()))
            }
            Self::Store(access) => {
                format!(
                    "{} {}, {{{}}}",
                    mnemonic,
                    print_address(&inputs[0], access.range.start()),
                    inputs[1..].join(", "),
                )
            }
            Self::RelinquishPermit(_) | Self::WaitForLoads | Self::WaitForStores | Self::Fence(_) => mnemonic,
            Self::Multiply(product) => {
                let ProductOperation { descriptor, result, left, .. } = product;
                let result = print_address(&inputs[0], result.start());
                let left = match left {
                    ProductInput::Shared(_) => inputs[1].clone(),
                    ProductInput::Tensor(range) => print_address(&inputs[1], range.start()),
                };

                format!("{} {}, {}, {}, {:#010x}, {}", mnemonic, result, left, inputs[2], descriptor, inputs[3])
            }
            Self::Commit { barrier, .. } if barrier.blocks() == BarrierBlocks::Mask => {
                format!("{} {}, {}", mnemonic, inputs[0], inputs[inputs.len() - 1])
            }
            Self::Commit { .. } => format!("{} {}", mnemonic, inputs[0]),
        }
    }
}

impl KernelBuilder<'_> {
    /// Waits until the earlier tensor memory loads of the executing warp have finished.
    ///
    /// Instructions that use the loaded values wait on their own. Call this function before another warp or a matrix
    /// product overwrites the loaded columns. The arrival that tells another warp to do so also needs a
    /// [`TensorFence::BeforeSynchronization`] behind this wait.
    #[track_caller]
    pub fn wait_for_tensor_loads(self) {
        self.record(Operation::TensorCore(TensorCoreOperation::WaitForLoads), vec![]);
    }

    /// Waits until the earlier tensor memory stores of the executing warp have finished. Call this function before the
    /// arrival that tells another warp to use the stored columns, with a [`TensorFence::BeforeSynchronization`]
    /// between the two.
    #[track_caller]
    pub fn wait_for_tensor_stores(self) {
        self.record(Operation::TensorCore(TensorCoreOperation::WaitForStores), vec![]);
    }

    /// Orders the tensor core instructions of the executing thread with a synchronization, such as an arrival or a
    /// wait at a transaction barrier or a named barrier. A handover of columns has a fence on both sides.
    ///
    /// ```text
    ///   Warp that Stores or Loads                               Thread that Relies on it
    ///   ─────────────────────────                               ────────────────────────
    ///   k.wait_for_tensor_stores()
    ///   k.tensor_fence(TensorFence::BeforeSynchronization)
    ///   full.arrive()                                    ────▶  full.wait(...)
    ///                                                           k.tensor_fence(TensorFence::AfterSynchronization)
    ///                                                           product.issue(...)
    /// ```
    ///
    /// A [`TensorMemory::commit`](crate::kernels::ptx::TensorMemory::commit) needs no fence before it. The fence
    /// behind the wait for its barrier is necessary even in the thread that has issued the product, because loads,
    /// stores and products are asynchronous.
    ///
    /// Call the function with all threads of the warp, because they load and store together. If one elected thread
    /// arrives for its warp, a [`KernelBuilder::warp_barrier`] follows the first fence before the arrival. If one waits
    /// for its warp, the second fence follows the `warp_barrier` behind the wait. Only the fence for a product can also
    /// stand in front of it in the branch of the thread that issues it.
    ///
    /// The verifier reports a missing fence if another role that uses tensor memory takes part in the synchronization,
    /// or if warps of the same role that share rows do so and use the same columns. A product needs the fence behind
    /// every wait, because it also reads shared memory asynchronously.
    /// [`TensorMemory`](crate::kernels::ptx::TensorMemory) lists the mistakes that the verifier accepts.
    ///
    /// A kernel without the fences can return correct results in every test, but the PTX specification does not say
    /// that this order is guaranteed. [`TransactionBarrier::arrive_unfenced`] and the function of the same name for
    /// named barriers omit the first fence on purpose.
    #[track_caller]
    pub fn tensor_fence(self, fence: TensorFence) {
        self.record(Operation::TensorCore(TensorCoreOperation::Fence(fence)), vec![]);
    }
}

/// Prints a memory operand at a distance from the address in a register.
fn print_address(base: &str, offset: u32) -> String {
    if offset == 0 { format!("[{base}]") } else { format!("[{base}+{offset}]") }
}

#[cfg(test)]
mod tests {
    use std::slice::from_ref;

    use indoc::indoc;
    use pretty_assertions::assert_eq;

    use crate::kernels::ptx::tests::error;
    use crate::kernels::ptx::{KernelSignature, Program, Target, WarpLayout};

    use super::*;

    #[test]
    fn test_tensor_core_group_blocks() {
        assert_eq!(TensorCoreGroup::Block.blocks(), 1);
        assert_eq!(TensorCoreGroup::BlockPair.blocks(), 2);
    }

    #[test]
    fn test_tensor_access_ranges() {
        let program = Program::trace(&KernelSignature::new("test"), &WarpLayout::uniform(1), |k| {
            let range = k.tensor_memory(TensorCoreGroup::Block).columns::<f32>(8..16).range();
            let columns = |candidates| {
                TensorAccess::new(range, candidates, 32).ranges().map(TensorRange::columns).collect::<Vec<_>>()
            };
            assert_eq!(columns(1), from_ref(&(8..16)));
            assert_eq!(columns(3), [8..16, 40..48, 72..80]);
            Ok(())
        });
        assert!(program.is_ok());
    }

    #[test]
    fn test_kernel_builder_tensor_fence() {
        let program = Program::trace(&KernelSignature::new("test"), &WarpLayout::uniform(1), |k| {
            k.wait_for_tensor_loads();
            k.wait_for_tensor_stores();
            k.tensor_fence(TensorFence::BeforeSynchronization);
            k.tensor_fence(TensorFence::AfterSynchronization);
            Ok(())
        });
        let ptx = program.unwrap().verify(Target::Sm100a).unwrap().emit(None).unwrap();
        assert_eq!(
            ptx.text().split_once("{\n\n").unwrap().1,
            indoc! {"
                tcgen05.wait::ld.sync.aligned;
                tcgen05.wait::st.sync.aligned;
                tcgen05.fence::before_thread_sync;
                tcgen05.fence::after_thread_sync;
                ret;
            }
            "}
        );
    }

    #[test]
    fn test_kernel_builder_wait_for_tensor_loads() {
        // The threads of a warp wait together.
        let program = Program::trace(&KernelSignature::new("test"), &WarpLayout::uniform(1), |k| {
            k.when(k.elect(), || k.wait_for_tensor_loads());
            Ok(())
        });
        let (instruction, _, message) = error(program);
        assert_eq!(instruction, "tcgen05.wait::ld.sync.aligned");
        assert_eq!(
            message,
            "some threads of the warp can be missing because an enclosing condition, an earlier exit or a retirement \
             depends on the thread",
        );
    }
}
