//! Write CUDA kernels in Rust, at the level of PTX instructions.
//!
//! A portable kernel says what to compute and leaves the schedule to a compiler. A PTX kernel is the opposite.
//! Ordinary Rust code decides which warps do what, where values live and when threads wait, and the emitted PTX keeps
//! that order. This suits kernels that must overlap copies, matrix products and scalar work by hand. The author still
//! gets typed values, whole-program checks and errors that name the Rust line at fault.
//!
//! This module generates PTX and does not load PTX files. A [`CudaKernelArtifact`](crate::CudaKernelArtifact) carries
//! an existing file to the launcher, and `PtxKernel` of the `cutile` feature binds one to a portable definition.
//!
//! ```text
//!   KernelSignature ──┐                                    Target
//!   (parameters)      │   host closure                       ▼
//!                     ├──▶ Program::trace ──▶ Program ──▶ Program::verify ──▶ VerifiedProgram
//!   WarpLayout ───────┘   KernelBuilder                   checks the program    │         │
//!   (roles, registers)    records values,             deterministic text,       │         │ Assembler (`ptxas`)
//!                         roles, branches,            Rust line of each PTX line│         │
//!                         loops and joins                                       ▼         ▼
//!                                                                              Ptx  AssembledKernel
//!                                                                                         │
//!   CudaKernelLauncher, CudaKernelGraph ◀──────────── CudaKernelArtifact ◀────────────────┘
//! ```
//!
//! Everything up to [`Ptx`] works without a GPU, a driver or a CUDA toolkit.
//!
//! # Host and device
//!
//! The closure of [`Program::trace`] runs once, on the host. Its `if` and `for` specialize the program, so a host loop
//! unrolls and a host constant becomes an immediate. [`KernelBuilder::when`], [`KernelBuilder::repeat`] and
//! [`KernelBuilder::on`] record control flow of the device instead. [`Value`], [`Predicate`] and [`Pointer`] are small
//! handles of device registers, and their operators record instructions.
//!
//! # Roles
//!
//! A [`WarpLayout`] divides the warps of a block into roles of a type that the author defines. Each role runs its own
//! program, and roles meet at a [`NamedBarrier`]. In the following block, one warp loads chunks of an array into
//! shared memory while two warps process them:
//!
//! ```text
//!   warp 0      Load       ── load chunk 0 ──┐full        ┌── load chunk 1 ──┐full
//!                                            │       empty│                  │
//!   warps 1, 2  Compute    ──────────────────┴── read ────┴── compute ───────┴── read ── ...
//! ```
//!
//! The verifier rejects joins that only some warps of a role reach, barriers at which a participant never arrives,
//! programs without code for a role, values that do not reach their uses, accesses with an unknown alignment and
//! constant offsets outside an allocation. It does not compare how often or in which order different roles join,
//! so in the example above the author ensures that both roles process the same number of chunks.
//!
//! # Targets and matrix products
//!
//! [`Target::for_device`] returns the target of a GPU, and [`Program::verify`] checks a program for one target. Tensor
//! cores multiply matrices in two ways:
//!
//! |           | [`MatrixProduct`]                           | [`RegisterMatrix`]                      |
//! | --------- | ------------------------------------------- | --------------------------------------- |
//! | Inputs    | Shared memory or tensor memory              | Registers of a warp                     |
//! | Result    | Tensor memory                               | Registers of the same warp              |
//! | Execution | On its own, while the threads do other work | As an ordinary instruction of the warp  |
//! | End       | A [`TransactionBarrier`] reports it         | The next instruction can use the result |
//! | Targets   | [`Target::Sm100a`]                          | All                                     |
//!
//! Use [`MatrixProduct`] where the target has it, because it keeps the threads and their registers free. A kernel for
//! several targets takes the target as an ordinary Rust value and chooses with `match`. It is traced once for each
//! target. The documentation of both types contains an example.
//!
//! A [`RegisterMatrix`] takes many registers. [`WarpLayout::with_initial_registers`] provides them on every target.
//!
//! [`Target::Sm121`] has no [`TensorMemory`] and therefore no [`MatrixProduct`]. It also has no
//! [`WarpLayout::with_warpgroup_registers`], no [`TensorTiles::load_multicast`], no tiles that report to the barrier of
//! another block, no [`KernelBuilder::request_cluster`] in clusters of several blocks and no [`Value::reduce`] for `f32`
//! values. The verifier names the feature that is missing.
//!
//! # Example
//!
//! This kernel adds the elements that one warp loads from device memory to a running sum in the threads of another:
//!
//! ```
//! # use ryft_cuda::kernels::ptx::{
//! #     Error, KernelSignature, Program, SpecialRegister, Target, WarpLayout,
//! # };
//!
//! #[derive(Copy, Clone, Debug, PartialEq, Eq)]
//! enum Role {
//!     Load,
//!     Sum,
//! }
//!
//! # fn main() -> Result<(), Error> {
//! let mut signature = KernelSignature::new("column_sums");
//! let matrix = signature.pointer::<f32>("matrix", 4);
//! let sums = signature.pointer::<f32>("sums", 4);
//! let rows = signature.scalar::<u32>("rows");
//!
//! let layout = WarpLayout::new().with_role(0..1, Role::Load).with_role(1..2, Role::Sum);
//! let program = Program::trace(&signature, &layout, |k| {
//!     let rows = k.parameter(rows);
//!     let column = k.special(SpecialRegister::WarpThreadIndex);
//!     let row_buffer = k.shared::<f32>(32, 4).offset(column);
//!     let full = k.named_barrier([Role::Load, Role::Sum]);
//!     let empty = k.named_barrier([Role::Load, Role::Sum]);
//!
//!     k.on(Role::Load, || {
//!         let matrix = k.parameter(matrix).offset(column);
//!         k.repeat(k.value(0u32), |iteration, row| {
//!             iteration.exit_when(row.equal(rows), row);
//!             row_buffer.store(matrix.offset(row * 32).load());
//!             full.join();
//!             empty.join();
//!             row + 1
//!         });
//!     });
//!
//!     k.on(Role::Sum, || {
//!         let (_, sum) = k.repeat((k.value(0u32), k.value(0f32)), |iteration, (row, sum)| {
//!             iteration.exit_when(row.equal(rows), (row, sum));
//!             full.join();
//!             let element = row_buffer.load();
//!             empty.join();
//!             (row + 1, sum + element)
//!         });
//!         k.parameter(sums).offset(column).store(sum);
//!     });
//!     Ok(())
//! })?;
//!
//! let ptx = program.verify(Target::Sm100a)?.emit(None)?;
//! assert!(ptx.text().contains("bar.sync 0, 64;"));
//! # Ok(())
//! # }
//! ```
//!
//! [`Assembler::assemble`] turns the verified program into an [`AssembledKernel`]. Its [`AssembledKernel::artifact`]
//! is what [`CudaKernelLauncher`](crate::CudaKernelLauncher) launches with arguments in the order of the signature.
//! Standalone programs can use [`Device`] to create a CUDA context and pass its [stream](Device::stream) and
//! [allocations](Device::allocate) in a [`CudaKernelLaunch`](crate::CudaKernelLaunch). Frameworks can supply
//! their own stream and allocations in the current context. With the `kernels` feature, the `attention` module
//! lowers portable kernels for grouped-query attention to these PTX programs.
//!
//! # Rejected schedules
//!
//! An error names the Rust line, the instruction and the role. The summing role of this kernel reads the buffer
//! without joining the barrier behind the stores, so the loading role would wait forever:
//!
//! ```
//! # use ryft_cuda::kernels::ptx::{
//! #     Error, KernelSignature, Program, SpecialRegister, Target, WarpLayout,
//! # };
//! # #[derive(Copy, Clone, Debug, PartialEq, Eq)]
//! # enum Role {
//! #     Load,
//! #     Sum,
//! # }
//! # fn main() -> Result<(), Error> {
//! let layout = WarpLayout::new().with_role(0..1, Role::Load).with_role(1..2, Role::Sum);
//! let program = Program::trace(&KernelSignature::new("rejected"), &layout, |k| {
//!     let buffer = k.shared::<u32>(32, 4).offset(k.special(SpecialRegister::WarpThreadIndex));
//!     let full = k.named_barrier([Role::Load, Role::Sum]);
//!     k.on(Role::Load, || {
//!         buffer.store(1);
//!         full.join();
//!     });
//!     k.on(Role::Sum, || {
//!         let _ = buffer.load();
//!     });
//!     Ok(())
//! })?;
//!
//! let Err(Error::InvalidInstruction { role, location, message, .. }) = program.verify(Target::Sm100a) else {
//!     panic!("the program must be rejected");
//! };
//! assert_eq!(role.as_deref(), Some("Sum"));
//! assert_eq!(message, "role `Sum` participates in barrier 0 but never arrives in its program");
//! println!("{location}"); // Line of the call to `named_barrier`.
//! # Ok(())
//! # }
//! ```
//!
//! # Inspection and tuning
//!
//! The same closure and layout always produce the same PTX, so a comparison of two texts shows what a change did.
//!
//! | Question                                                  | Answer                                                             |
//! | --------------------------------------------------------- | ------------------------------------------------------------------ |
//! | Which instructions does the kernel request?               | [`Ptx::text`]                                                      |
//! | Which Rust line recorded a line of PTX?                   | [`Ptx::origin`], which errors of `ptxas` in [`Assembler`] also use |
//! | What does a launch have to provide?                       | [`VerifiedProgram::resources`]                                     |
//! | How many registers and spills does the machine code have? | [`AssembledKernel::usage`] and its log                             |
//! | What did `ptxas` do with the order?                       | `cuobjdump -sass` on the [bytes](crate::CudaKernelArtifact::bytes) |
//!
//! If a kernel is slower than expected, change one of the following at a time and measure the complete kernel.
//!
//!   1. Spills. Give the threads more registers with [`WarpLayout::with_initial_registers`] or
//!      [`WarpLayout::with_warpgroup_registers`], or keep fewer values alive at once.
//!   2. Slots. A role that waits for data has too few copies in flight, so add slots to its [`TransactionBarriers`] or
//!      make each slot smaller.
//!   3. Roles. Move warps to the role for which the others wait, or let a copy replace loads and stores of threads.
//!   4. Order. Issue loads early, place waits directly before the first use and release a slot right after the last.
//!      `ptxas` still moves instructions, so check the machine code and not only the PTX.
//!
//! # Control and safety
//!
//! ```text
//!   Program::trace, verify, emit    runs in this process and only computes
//!   Assembler::assemble             starts `ptxas` as a separate process and reads its cubin as plain data
//!   CudaKernelLauncher::launch      passes the cubin to the driver, and the GPU runs it
//! ```
//!
//! This module has no unsafe function. A verified program can still write outside its arrays or never end, so the
//! duties begin where the driver takes over. [`CudaKernelLauncher::launch`](crate::CudaKernelLauncher::launch) and
//! [`CudaKernelGraph::capture`](crate::CudaKernelGraph::capture) are unsafe and state them. An [`AssembledKernel`]
//! fulfills those for the image and the ABI. The caller remains responsible for the arguments, which must cover every
//! access of the kernel until it has finished, for the stream and its context, and for the list at the end of the next
//! section. With [`Assembler::with_cache`], the caller also vouches for everybody who can write to the directory.
//!
//! # Limits
//!
//! Tracing, verification or printing fails for a program that exceeds one of these limits.
//!
//! | Area                   | Supported                                                                                            |
//! | ---------------------- | ---------------------------------------------------------------------------------------------------- |
//! | Targets                | [`Target::Sm100a`] and [`Target::Sm121`]                                                             |
//! | PTX versions           | 8.6, or 8.8 for [`Target::Sm121`], vectors of 32 bytes and [`Value::maximum_of_three`]               |
//! | Warps                  | 1 to 32 in each block, and 24 to 248 registers for each thread at launch in multiples of 8           |
//! | Warpgroups             | 24 to 256 registers for each thread after a request, in multiples of 8                               |
//! | Clusters               | 1 to 8 blocks along the x axis                                                                       |
//! | Shared memory          | 232,448 bytes for each block, or 101,376 on [`Target::Sm121`], with alignments up to 1,024 bytes     |
//! | Private memory         | 512 KiB for each thread                                                                              |
//! | Vectors                | 1, 2 or 4 elements of up to 16 bytes in total, and in global memory also 8 x 32 bits and 4 x 64 bits |
//! | Barriers               | 16 named barriers, and up to 1,048,575 arrivals and bytes for each [`TransactionBarrier`]            |
//! | Tiles                  | 1 to 5 dimensions and a multiple of 16 bytes, at a multiple of 128 bytes in shared memory            |
//! | Additions by copies    | `u32`, `u64`, `i32`, [`F16`], [`BF16`], `f32` and `f64`                                              |
//! | Atomic additions       | `f32` values in global memory with [`Pointer::atomic_add`]                                           |
//! | Copies between blocks  | [`TensorTiles::load`] needs a cluster of two blocks to report to the other one                       |
//! | Commits                | [`TensorMemory::commit_to_blocks`] needs a cluster of at least two blocks                            |
//! | Tensor memory          | 512 columns of 32 bits and 128 rows, of which an access moves a power of two up to 128 columns       |
//! | Matrix products        | [`F16`] or [`BF16`] inputs, `f32` results and the extents that [`MatrixProduct::new`] lists          |
//! | Products on registers  | The same types, and extents of a [`RegisterMatrix`] that are multiples of 16                         |
//! | Products of two blocks | [`TensorCoreGroup::BlockPair`] needs clusters with an even number of blocks                          |
//!
//! The verifier cannot see everything. The author ensures the following, and the linked types and functions state the
//! details.
//!
//!   - Addresses are valid. Device indices stay inside their arrays, inside the barriers of [`NamedBarrier::select`]
//!     and inside the cluster of [`Pointer::in_cluster_block`], and [`Pointer::assume_aligned`] claims no more than is
//!     true.
//!   - Data is ready. No thread reads memory that nothing has written, and loads and stores of different threads do
//!     not race. The verifier does not compare the addresses of different threads.
//!     NVIDIA's `compute-sanitizer --tool racecheck` reports threads that store to the same shared memory without an
//!     order. It also reports a false race if a warp joins and one elected thread then arrives at a
//!     [`TransactionBarrier`].
//!   - Roles and blocks meet equally often and in the same order, so that none waits for another one that waits for
//!     it. A warp does not [arrive](NamedBarrier::arrive) again before the barrier has opened. The verifier does not
//!     count iterations, because exits depend on values of the device. Launches with few and many iterations and a
//!     time limit find waits that never end.
//!   - Every role waits for what it uses and releases each generation behind its last use, as [`TransactionBarrier`]
//!     describes. The verifier does not know which memory a barrier announces, because roles can pass it on through
//!     others. Launches with delays in front of the last use and exact expected results can find an early release.
//!   - Memory stays unchanged while a [copy](TensorTiles) or a [product](MatrixProduct::issue) can still read it, and
//!     [`KernelBuilder::proxy_fence`] precedes the synchronization between the roles that hand it over. The verifier
//!     reports many missing calls of [`KernelBuilder::tensor_fence`]. [`TensorMemory`] lists the cases that it accepts
//!     and the other duties for its columns.
//!   - Values behind [`Pointer::load_invariant`] do not change during the launch. The verifier rejects stores and
//!     atomic additions through the same parameter, even to other elements, and finds no other write.
//!   - A cluster makes no further [request](KernelBuilder::request_cluster) once a claim has not succeeded.
//!   - A block does not end before it has received all copies and arrivals from the other blocks of its cluster.
//!     A thread whose copies store results ends with [`KernelBuilder::wait_for_bulk_writes`], because
//!     [`KernelBuilder::wait_for_bulk_reads`] returns before the results are complete.
//!   - The host passes what the kernel assumes. The extents and the element type of [`TensorTiles`] and the swizzle
//!     of a [`SharedMatrixLayout`] match the tensor map, and the blocks of a cluster fit on the GPU together.

mod assembler;
mod builder;
mod device;
mod emission;
mod errors;
mod instructions;
mod invariant_loads;
mod matrix_products;
mod pipelines;
mod programs;
mod register_matrices;
mod roles;
mod signatures;
mod targets;
mod tensor_lifetimes;
mod tensor_memory;
mod transactions;
mod types;
mod values;
mod verification;

#[cfg(feature = "kernels")]
pub mod attention;

#[cfg(feature = "kernels")]
mod portable;

pub use assembler::{AssembledKernel, AssembledUsage, Assembler, AssemblerIdentity};
pub use builder::{Iteration, KernelBuilder};
pub use device::{Device, DeviceError};
pub use emission::{Ptx, PtxOrigin, PtxVersion};
pub use errors::Error;
pub use instructions::bulk_copies::TensorTiles;
pub use instructions::clusters::ClusterClaim;
pub use instructions::registers::{Axis, SpecialRegister};
pub use instructions::synchronization::{NamedBarrier, PairedBarriers};
pub use instructions::tensor_cores::{TensorCoreGroup, TensorFence};
pub use instructions::transaction_barriers::{Cursor, TransactionBarrier, TransactionBarriers};
pub use instructions::warps::{ShuffleMode, WarpReduction};
pub use instructions::{MemoryOrder, MemoryScope};
pub use matrix_products::{LeftMatrix, MatrixOrder, MatrixProduct, SharedMatrix, SharedMatrixLayout};
pub use pipelines::Pipeline;
pub use programs::Program;
pub use register_matrices::{ProductSide, RegisterMatrix, RegisterPosition, RegisterRows};
pub use roles::WarpLayout;
pub use signatures::{
    KernelParameter, KernelSignature, PointerParameter, ScalarParameter, TensorMap, TensorMapParameter,
};
pub use targets::Target;
pub use tensor_memory::{TensorColumns, TensorMemory};
pub use types::{
    AddressSpace, BF16, ClusterShared, Element, ElementType, F16, Float, Global, HalfPrecision, Integer, Local,
    Numeric, Ordered, Pair, Pairable, Rounding, Shared, Space, Subnormals, WritableSpace,
};
pub use values::{AnyValue, Carried, Coordinate, IntoOffset, IntoValue, Pointer, Predicate, Value};
pub use verification::{ResourceReport, VerifiedProgram};

#[cfg(feature = "kernels")]
pub use portable::{Elementwise, ElementwiseArithmetic, ElementwiseSource, ElementwiseWidth};

#[cfg(feature = "kernels")]
use ryft_macros::sources_sha256;

/// Hexadecimal SHA-256 digest of the production Rust tokens of this module, from the extraction of formulas to the
/// emitted PTX and the call of the assembler. It includes `launches.rs` of this crate, which defines the order of the
/// bytes in a swizzled tile. Comments and whitespace do not change it.
///
/// A [`KernelCompiler`](ryft_kernels::KernelCompiler) that lowers definitions to a [`Program`] includes this digest,
/// the one of its schedules and [`KERNEL_ANALYSIS_SHA256`](ryft_kernels::KERNEL_ANALYSIS_SHA256) in its configuration
/// key. The key then changes whenever the same definition could get another image on the same host. Two hosts can
/// differ in the last place of the exponential of a constant, because Rust does not specify the precision of
/// [`f32::exp2`].
#[cfg(feature = "kernels")]
pub const PTX_LANGUAGE_SHA256: &str = sources_sha256!(
    rust,
    include_str!("../../launches.rs"),
    include_str!("mod.rs"),
    include_str!("assembler.rs"),
    include_str!("builder.rs"),
    include_str!("emission.rs"),
    include_str!("errors.rs"),
    include_str!("instructions/mod.rs"),
    include_str!("instructions/arithmetic.rs"),
    include_str!("instructions/bits.rs"),
    include_str!("instructions/bulk_copies.rs"),
    include_str!("instructions/clusters.rs"),
    include_str!("instructions/comparisons.rs"),
    include_str!("instructions/conversions.rs"),
    include_str!("instructions/memory.rs"),
    include_str!("instructions/register_products.rs"),
    include_str!("instructions/registers.rs"),
    include_str!("instructions/synchronization.rs"),
    include_str!("instructions/tensor_cores.rs"),
    include_str!("instructions/transaction_barriers.rs"),
    include_str!("instructions/warps.rs"),
    include_str!("invariant_loads.rs"),
    include_str!("matrix_products.rs"),
    include_str!("pipelines.rs"),
    include_str!("portable.rs"),
    include_str!("programs.rs"),
    include_str!("register_matrices.rs"),
    include_str!("roles.rs"),
    include_str!("signatures.rs"),
    include_str!("targets.rs"),
    include_str!("tensor_lifetimes.rs"),
    include_str!("tensor_memory.rs"),
    include_str!("transactions.rs"),
    include_str!("types.rs"),
    include_str!("values.rs"),
    include_str!("verification.rs"),
);

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;
    use std::thread::panicking;

    use indoc::indoc;
    use pretty_assertions::assert_eq;

    use crate::launchers::tests::TestContext;
    use crate::{
        CudaComputeCapability, CudaDevicePointer, CudaKernelArgument, CudaKernelLaunch, CudaKernelLauncher, CudaVersion,
    };

    use super::instructions::Operation;
    use super::instructions::memory::MemoryOperation;
    use super::types::RegisterClass;
    use super::*;

    /// Memory that keeps the values of a test program alive.
    #[derive(Copy, Clone)]
    pub(super) struct Sink<'k> {
        /// Builder that records the stores.
        kernel: KernelBuilder<'k>,

        /// Pointer that nothing else uses.
        pointer: Pointer<'k, Global, u32>,
    }

    impl<'k> Sink<'k> {
        /// Stores every value of `state`. A predicate guards a store of a constant.
        pub(super) fn keep(self, state: impl Carried<'k>) {
            state.map_values(&mut |value| {
                if value.class() == RegisterClass::Predicate {
                    self.kernel.when(Predicate::from_operand(self.kernel, value.operand()), || self.pointer.store(1));
                } else {
                    let operation =
                        MemoryOperation::Store { space: AddressSpace::Global, class: value.class(), count: 1 };
                    let inputs = vec![self.pointer.memory("st", 4, 4), value.operand()];
                    self.kernel.record(Operation::Memory(operation), inputs);
                }
                value
            });
        }
    }

    /// Keeps each executing thread busy for about `cycles` cycles.
    pub(super) fn delay<'k>(k: KernelBuilder<'k>, cycles: impl IntoValue<'k, u32>) {
        let (start, cycles) = (k.special(SpecialRegister::Clock), cycles.into_value(k));
        k.repeat((), |iteration, ()| {
            iteration.exit_when((k.special(SpecialRegister::Clock) - start).greater_than_or_equal(cycles), ());
        });
    }

    /// Traces a program with four warps and two global pointers, which are 32-byte aligned.
    pub(super) fn trace(
        body: impl for<'k> FnOnce(KernelBuilder<'k>, Pointer<'k, Global, u32>, Sink<'k>),
    ) -> Result<Program, Error> {
        let mut signature = KernelSignature::new("test");
        let data = signature.pointer::<u32>("data", 32);
        let sink = signature.pointer::<u32>("sink", 32);
        Program::trace(&signature, &WarpLayout::uniform(4), |k| {
            let sink = Sink { kernel: k, pointer: k.parameter(sink) };
            body(k, k.parameter(data), sink);
            Ok(())
        })
    }

    /// Returns the instructions of [`trace`] without indentation, the final return and everything that uses the sink.
    /// The address of the data is in `%rd2` if the program uses the sink and in `%rd1` otherwise.
    pub(super) fn instructions(
        body: impl for<'k> FnOnce(KernelBuilder<'k>, Pointer<'k, Global, u32>, Sink<'k>),
    ) -> String {
        let instructions = program_instructions(trace(body));
        let mut lines = instructions.lines().collect::<Vec<_>>();
        if lines.contains(&"ld.param.b64 %rd1, [test_sink];") {
            lines.retain(|line| !line.contains("[test_sink]") && !line.contains("[%rd1]"));
        }
        lines.iter().map(|line| format!("{line}\n")).collect()
    }

    /// Returns the instructions of a program without indentation and the final return.
    pub(super) fn program_instructions(program: Result<Program, Error>) -> String {
        let program = program.and_then(|program| program.verify(Target::Sm100a));
        let ptx = program.unwrap_or_else(|error| panic!("{error}")).emit(None).unwrap();
        let (_, body) = ptx.text().split_once("\n{\n").unwrap();

        let mut lines = body.lines().map(str::trim_start).collect::<Vec<_>>();
        assert_eq!(lines.split_off(lines.len() - 2), ["ret;", "}"]);
        lines.retain(|line| !line.is_empty() && !line.starts_with(".reg"));
        lines.iter().map(|line| format!("{line}\n")).collect()
    }

    /// Returns the instruction, role and message of the error that tracing or verifying a program reports.
    pub(super) fn error(result: Result<Program, Error>) -> (String, Option<String>, String) {
        match result.and_then(|program| program.verify(Target::Sm100a)) {
            Err(Error::InvalidInstruction { instruction, role, message, .. }) => (instruction, role, message),
            result => panic!("expected an invalid instruction, got {:?}", result.map(|_| ())),
        }
    }

    /// Returns the instruction and message of the error that [`trace`] or its verification reports.
    pub(super) fn trace_error(
        body: impl for<'k> FnOnce(KernelBuilder<'k>, Pointer<'k, Global, u32>, Sink<'k>),
    ) -> (String, String) {
        let (instruction, _, message) = error(trace(body));
        (instruction, message)
    }

    /// Small integer that depends on both indices.
    pub(super) fn element(row: u32, column: u32, seed: u32) -> i32 {
        let hash = (row * 31 + column * 17 + row * column * 7 + seed).wrapping_mul(2_654_435_761);
        (hash >> 16) as i32 % 7 - 3
    }

    /// Converts a small integer to the encoding of a half precision type.
    pub(super) fn encode<T: HalfPrecision>(value: i32) -> u16 {
        let bits = (value as f32).to_bits();
        match T::TYPE {
            ElementType::BF16 => (bits >> 16) as u16,
            _ if value == 0 => 0,
            _ => ((bits >> 16 & 0x8000) | (((bits & 0x7fff_ffff) - (112 << 23)) >> 13)) as u16,
        }
    }

    /// CUDA device with memory that lives until the end of a test.
    ///
    /// Device tests need a `ptxas` that [`Assembler::from_env`] finds and a B200, unless they name another device.
    pub(super) struct Device {
        /// Launcher, which shuts down before the context is destroyed.
        launcher: CudaKernelLauncher,

        /// Context that owns all memory of the test.
        context: TestContext,
    }

    impl Device {
        /// Creates a context on the first visible device.
        pub(super) fn new() -> Self {
            let context = TestContext::new().expect("a CUDA device is required");
            Self { launcher: CudaKernelLauncher::new(CudaVersion::CUDA_12_0).unwrap(), context }
        }

        /// Returns the target for the device.
        pub(super) fn target(&self) -> Target {
            let capability = self.context.capability();
            let capability = CudaComputeCapability::new(capability / 10, capability % 10).unwrap();
            Target::for_device(capability).expect("the device has a target")
        }

        /// Returns the launcher, which encodes tensor maps.
        pub(super) fn launcher(&self) -> &CudaKernelLauncher {
            &self.launcher
        }

        /// Copies `values` into new device memory.
        pub(super) fn upload<T: Copy>(&self, values: &[T]) -> CudaDevicePointer<'_> {
            self.context.allocate(values)
        }

        /// Copies the first `count` elements of device memory after all launches have finished.
        pub(super) fn download<T: Copy + Default>(&self, pointer: CudaDevicePointer<'_>, count: usize) -> Vec<T> {
            self.context.read_vec(pointer, count)
        }

        /// Verifies, assembles and launches a program and waits until it has finished. The arguments must match the
        /// memory that the program accesses.
        pub(super) fn launch(
            &self,
            program: Program,
            grid: [u32; 3],
            arguments: Vec<CudaKernelArgument<'_>>,
        ) -> AssembledKernel {
            let program = program.verify(self.target()).unwrap();
            let kernel = Assembler::from_env().assemble(&program, grid).unwrap_or_else(|error| panic!("{error}"));

            // SAFETY: The caller supplies memory for every access, and it stays allocated until the fixture is dropped.
            unsafe {
                let launch = CudaKernelLaunch::new(self.context.stream(), arguments);
                assert_eq!(self.launcher.launch(kernel.artifact(), &launch), Ok(()));
            }
            self.context.synchronize();
            kernel
        }
    }

    impl Drop for Device {
        fn drop(&mut self) {
            if !panicking() {
                // SAFETY: Every launch has finished, and no graph uses the loaded functions.
                assert_eq!(unsafe { self.launcher.shutdown() }, Ok(()));
            }
        }
    }

    /// Roles of [`pipeline_program`].
    #[derive(Copy, Clone, Debug, PartialEq, Eq)]
    enum Role {
        /// Warp that copies chunks into shared memory.
        Load,

        /// Warps that transform each chunk.
        Compute,
    }

    /// Returns a program in which one warp feeds chunks of 128 elements to two warps, which write `2^x + sum`, where
    /// `sum` is the running sum of the elements that the thread has seen.
    fn pipeline_program() -> Result<Program, Error> {
        let mut signature = KernelSignature::new("transform");
        let input = signature.pointer::<f32>("input", 16);
        let output = signature.pointer::<f32>("output", 16);
        let chunks = signature.scalar::<u32>("chunks");

        let layout = WarpLayout::new().with_role(0..1, Role::Load).with_role(1..3, Role::Compute);
        Program::trace(&signature, &layout, |k| {
            let first = k.special(SpecialRegister::BlockIndex(Axis::X)) * k.parameter(chunks) * 128;
            let (input, output) = (k.parameter(input).offset(first), k.parameter(output).offset(first));
            let chunks = k.parameter(chunks);

            let buffer = k.shared::<f32>(128, 16);
            let full = k.named_barrier([Role::Load, Role::Compute]);
            let empty = k.named_barrier([Role::Load, Role::Compute]);

            k.on(Role::Load, || {
                let thread = k.special(SpecialRegister::WarpThreadIndex);
                let slot = buffer.offset(thread * 4);
                k.repeat(k.value(0u32), |iteration, chunk| {
                    let source = input.offset(chunk * 128 + thread * 4);
                    slot.store_vector::<4>(source.load_vector());
                    full.join();
                    empty.join();

                    let next = chunk + 1;
                    iteration.exit_when(next.equal(chunks), next);
                    next
                });
            });

            k.on(Role::Compute, || {
                let thread = k.special(SpecialRegister::ThreadIndex) - 32;
                let slot = buffer.offset(thread * 2);
                k.repeat((k.value(0u32), k.value(0f32)), |iteration, (chunk, sum)| {
                    full.join();
                    let values = slot.load_vector::<2>();
                    empty.join();

                    let sum = sum + values[0] + values[1];
                    let results = values.map(|value| value.exp2(Subnormals::Flush) + sum);
                    output.offset(chunk * 128 + thread * 2).store_vector(results);

                    let next = chunk + 1;
                    iteration.exit_when(next.equal(chunks), (next, sum));
                    (next, sum)
                });
            });

            Ok(())
        })
    }

    #[test]
    fn test_program_emit() {
        let ptx = pipeline_program().unwrap().verify(Target::Sm100a).unwrap().emit(None).unwrap();
        assert_eq!(
            ptx.text(),
            indoc! {"
                .version 8.6
                .target sm_100a
                .address_size 64

                .extern .shared .align 16 .b8 ryft_shared[];

                .visible .entry transform(
                    .param .u64 .ptr .global .align 16 transform_input,
                    .param .u64 .ptr .global .align 16 transform_output,
                    .param .u32 transform_chunks
                )
                .reqntid 96, 1, 1
                {
                    .reg .pred %p<4>;
                    .reg .b32 %r<41>;
                    .reg .b64 %rd<10>;

                    mov.u32 %r1, %ctaid.x;
                    ld.param.b32 %r2, [transform_chunks];
                    mul.lo.u32 %r3, %r1, %r2;
                    mul.lo.u32 %r4, %r3, 128;
                    ld.param.b64 %rd1, [transform_input];
                    mul.wide.u32 %rd2, %r4, 4;
                    add.u64 %rd3, %rd1, %rd2;
                    ld.param.b64 %rd4, [transform_output];
                    add.u64 %rd5, %rd4, %rd2;
                    mov.u32 %r5, %tid.x;
                    shr.u32 %r5, %r5, 5;
                    setp.ge.u32 %p1, %r5, 1;
                    @%p1 bra.uni $L3;
                    mov.u32 %r6, %laneid;
                    mul.lo.u32 %r7, %r6, 4;
                    mul.lo.u32 %r8, %r7, 4;
                    mov.b32 %r9, ryft_shared;
                    add.u32 %r10, %r9, %r8;
                    mov.b32 %r11, 0;
                $L4:
                    .pragma \"nounroll\";
                    mul.lo.u32 %r12, %r11, 128;
                    add.u32 %r13, %r12, %r7;
                    mul.wide.u32 %rd6, %r13, 4;
                    add.u64 %rd7, %rd3, %rd6;
                    ld.global.v4.b32 {%r14, %r15, %r16, %r17}, [%rd7];
                    st.shared.v4.b32 [%r10], {%r14, %r15, %r16, %r17};
                    bar.sync 0, 96;
                    bar.sync 1, 96;
                    add.u32 %r18, %r11, 1;
                    setp.eq.u32 %p2, %r18, %r2;
                    mov.b32 %r19, %r18;
                    mov.b32 %r11, %r18;
                    @!%p2 bra.uni $L4;
                $L5:
                    bra.uni $L1;
                $L3:
                    mov.u32 %r20, %tid.x;
                    sub.u32 %r21, %r20, 32;
                    mul.lo.u32 %r22, %r21, 2;
                    mul.lo.u32 %r23, %r22, 4;
                    mov.b32 %r24, ryft_shared;
                    add.u32 %r25, %r24, %r23;
                    mov.b32 %r26, 0;
                    mov.b32 %r27, 0f00000000;
                $L7:
                    .pragma \"nounroll\";
                    bar.sync 0, 96;
                    ld.shared.v2.b32 {%r28, %r29}, [%r25];
                    bar.sync 1, 96;
                    add.f32 %r30, %r27, %r28;
                    add.f32 %r31, %r30, %r29;
                    ex2.approx.ftz.f32 %r32, %r28;
                    add.f32 %r33, %r32, %r31;
                    ex2.approx.ftz.f32 %r34, %r29;
                    add.f32 %r35, %r34, %r31;
                    mul.lo.u32 %r36, %r26, 128;
                    add.u32 %r37, %r36, %r22;
                    mul.wide.u32 %rd8, %r37, 4;
                    add.u64 %rd9, %rd5, %rd8;
                    st.global.v2.b32 [%rd9], {%r33, %r35};
                    add.u32 %r38, %r26, 1;
                    setp.eq.u32 %p3, %r38, %r2;
                    mov.b32 %r39, %r38;
                    mov.b32 %r40, %r31;
                    mov.b32 %r26, %r38;
                    mov.b32 %r27, %r31;
                    @!%p3 bra.uni $L7;
                $L8:
                $L1:
                    ret;
                }
            "},
        );
    }

    #[test]
    #[ignore = "requires a B200 and ptxas"]
    fn test_program_gpu() {
        let device = Device::new();
        let (blocks, chunks) = (3usize, 5usize);
        let input = (0..blocks * chunks * 128).map(|index| (index % 97) as f32 / 16.0 - 3.0).collect::<Vec<_>>();
        let source = device.upload(&input);
        let destination = device.upload(&vec![0f32; input.len()]);
        let arguments = vec![source.into(), destination.into(), CudaKernelArgument::from(chunks as u32)];
        let kernel = device.launch(pipeline_program().unwrap(), [blocks as u32, 1, 1], arguments);
        assert_eq!(kernel.usage().barriers(), 2);
        assert_eq!(kernel.usage().spill_store_bytes(), 0);

        // Every thread processes the same two positions of each chunk.
        let output = device.download::<f32>(destination, input.len());
        for block in 0..blocks {
            for pair in 0..64 {
                let mut sum = 0.0;
                for chunk in 0..chunks {
                    let position = (block * chunks + chunk) * 128 + pair * 2;
                    sum += input[position] + input[position + 1];
                    for index in [position, position + 1] {
                        let expected = input[index].exp2() + sum;
                        let error = (output[index] - expected).abs();
                        assert!(
                            error <= 1e-6 * expected.abs().max(1.0),
                            "{}: {} vs {}",
                            index,
                            output[index],
                            expected,
                        );
                    }
                }
            }
        }
    }

    /// Operation of [`Cases`].
    type Case = Box<dyn for<'k> Fn(KernelBuilder<'k>, Pointer<'k, Global, u32>, Sink<'k>)>;

    /// Combinations of operations, element types and modifiers, divided by whether the verifier accepts them.
    #[derive(Default)]
    struct Cases {
        /// Accepted combinations.
        accepted: Vec<Case>,

        /// Messages of the rejected combinations, without the names in backticks.
        rejected: BTreeSet<String>,
    }

    impl Cases {
        /// Enumerates the combinations.
        fn new() -> Self {
            let mut cases = Self::default();
            let (f16, bf16) = (F16::from_bits(0x3c00), BF16::from_bits(0x3f80));
            cases.add_element(u16::MAX);
            cases.add_element(u32::MAX);
            cases.add_element(u64::MAX);
            cases.add_element(i32::MIN);
            cases.add_element(i64::MIN);
            cases.add_element(f16);
            cases.add_element(bf16);
            cases.add_element(f32::NAN);
            cases.add_element(f64::NEG_INFINITY);
            cases.add_element(Pair::new(f16, f16));
            cases.add_element(Pair::new(bf16, bf16));
            cases.add_element(Pair::new(-0f32, f32::NAN));

            cases.add_numeric::<u16>();
            cases.add_numeric::<u32>();
            cases.add_numeric::<u64>();
            cases.add_numeric::<i32>();
            cases.add_numeric::<i64>();
            cases.add_numeric::<F16>();
            cases.add_numeric::<BF16>();
            cases.add_numeric::<f32>();
            cases.add_numeric::<f64>();
            cases.add_numeric::<Pair<F16>>();
            cases.add_numeric::<Pair<BF16>>();
            cases.add_numeric::<Pair<f32>>();

            cases.add_ordered::<u16>();
            cases.add_ordered::<u32>();
            cases.add_ordered::<u64>();
            cases.add_ordered::<i32>();
            cases.add_ordered::<i64>();
            cases.add_ordered::<F16>();
            cases.add_ordered::<BF16>();
            cases.add_ordered::<f32>();
            cases.add_ordered::<f64>();

            cases.add_integer::<u16>();
            cases.add_integer::<u32>();
            cases.add_integer::<u64>();
            cases.add_integer::<i32>();
            cases.add_integer::<i64>();

            for rounding in ROUNDINGS {
                cases.add(move |k, data, sink| sink.keep(data.cast().load().round_pair::<F16>(k.value(1.0), rounding)));
                cases
                    .add(move |k, data, sink| sink.keep(data.cast().load().round_pair::<BF16>(k.value(1.0), rounding)));
            }
            for order in [MemoryOrder::Acquire, MemoryOrder::Release, MemoryOrder::AcquireRelease] {
                for scope in [MemoryScope::Block, MemoryScope::Cluster, MemoryScope::Device] {
                    cases.add(move |k, _, _| k.fence(order, scope));
                }
            }
            cases
        }

        /// Traces one program with all accepted operations.
        fn program(&self) -> Result<Program, Error> {
            trace(|k, data, sink| self.accepted.iter().for_each(|case| case(k, data, sink)))
        }

        /// Keeps an operation if the verifier accepts it. Otherwise the error must name its line in this file.
        fn add(&mut self, case: impl for<'k> Fn(KernelBuilder<'k>, Pointer<'k, Global, u32>, Sink<'k>) + 'static) {
            match trace(&case).and_then(|program| program.verify(Target::Sm100a)) {
                Ok(_) => self.accepted.push(Box::new(case)),
                Err(Error::InvalidInstruction { location, message, .. }) => {
                    assert_eq!(location.file(), file!());
                    let message = message.split('`').step_by(2).collect::<Vec<_>>().join("_");
                    self.rejected.insert(message);
                }
                Err(error) => panic!("unexpected error: {error}"),
            }
        }

        /// Adds accesses and collectives of the element type of `value` and its conversions.
        fn add_element<T: Element>(&mut self, value: T) {
            self.add(|_, data, sink| sink.keep(data.cast::<T>().load()));
            self.add(|_, data, sink| sink.keep(data.cast::<T>().load_vector::<4>()));
            self.add(|_, data, sink| sink.keep(data.cast::<T>().load_vector::<8>()));
            self.add(|k, _, sink| sink.keep(k.shared::<T>(2, 16).load_vector::<2>()));
            self.add(|k, _, sink| sink.keep(k.local::<T>(2, 16).load_vector::<2>()));
            self.add(move |_, data, _| data.cast::<T>().store(value));
            self.add(move |k, data, _| data.cast::<T>().store_vector([k.value(value); 4]));
            self.add(move |k, _, _| k.shared::<T>(1, 8).store(value));
            self.add(move |k, _, _| k.local::<T>(1, 8).store(value));

            self.add(|_, data, sink| sink.keep(data.cast::<T>().load().shuffle(ShuffleMode::Up, 1)));
            for reduction in [
                WarpReduction::Add,
                WarpReduction::Minimum,
                WarpReduction::Maximum,
                WarpReduction::And,
                WarpReduction::Or,
                WarpReduction::Xor,
            ] {
                self.add(move |_, data, sink| sink.keep(data.cast::<T>().load().reduce(reduction)));
            }

            self.add(move |_, data, sink| sink.keep(data.load().equal(1).select(data.cast::<T>().load(), value)));
            self.add_conversions::<T, u16>();
            self.add_conversions::<T, u32>();
            self.add_conversions::<T, u64>();
            self.add_conversions::<T, i32>();
            self.add_conversions::<T, i64>();
            self.add_conversions::<T, F16>();
            self.add_conversions::<T, BF16>();
            self.add_conversions::<T, f32>();
            self.add_conversions::<T, f64>();
        }

        /// Adds conversions from `T` to `U` with every rounding.
        fn add_conversions<T: Element, U: Element>(&mut self) {
            self.add(|_, data, sink| sink.keep(data.cast::<T>().load().convert::<U>()));
            for rounding in ROUNDINGS {
                self.add(move |_, data, sink| sink.keep(data.cast::<T>().load().round::<U>(rounding)));
            }
        }

        /// Adds arithmetic that every numeric type supports.
        fn add_numeric<T: Numeric>(&mut self) {
            self.add(|_, data, sink| {
                let [a, b] = data.cast::<T>().load_vector();
                sink.keep([a + b, a - b, a * b, a.mul_add(b, b), -a]);
            });
            for rounding in ROUNDINGS {
                self.add(move |_, data, sink| {
                    let [a, b] = data.cast::<T>().load_vector();
                    sink.keep(a.add_rounded(b, rounding));
                });
                self.add(move |_, data, sink| {
                    let [a, b] = data.cast::<T>().load_vector();
                    sink.keep(a.sub_rounded(b, rounding));
                });
                self.add(move |_, data, sink| {
                    let [a, b] = data.cast::<T>().load_vector();
                    sink.keep(a.mul_rounded(b, rounding));
                });
            }
        }

        /// Adds comparisons and operations that need an order.
        fn add_ordered<T: Ordered>(&mut self) {
            self.add(|_, data, sink| {
                let [a, b] = data.cast::<T>().load_vector();
                sink.keep([a.minimum(b), a.maximum(b)]);
                sink.keep([a.equal(b), a.not_equal(b), a.less_than(b), a.less_than_or_equal(b)]);
                sink.keep([a.greater_than(b), a.greater_than_or_equal(b)]);
            });
            self.add(|_, data, sink| {
                let [a, b] = data.cast::<T>().load_vector();
                sink.keep(a / b);
            });
        }

        /// Adds logic, shifts, remainders and offsets.
        fn add_integer<T: Integer>(&mut self) {
            self.add(|_, data, sink| {
                let [a, b] = data.cast::<T>().load_vector();
                sink.keep([a & b, a | b, a ^ b, !a, a << 3, a >> 3, a % b]);
                sink.keep([data.offset(a).load(), data.offset(-1).offset(b).load()]);
            });
            self.add(|_, data, sink| sink.keep(data.cast::<T>().load().extract_bits(1, 2)));
        }
    }

    /// Every rounding.
    const ROUNDINGS: [Rounding; 4] = [Rounding::NearestEven, Rounding::Zero, Rounding::Down, Rounding::Up];

    #[test]
    fn test_instructions_locations() {
        let cases = Cases::new();
        assert_eq!(
            cases.rejected.iter().map(String::as_str).collect::<Vec<_>>(),
            [
                "_ memory has no access to 8 elements of _",
                "_ values must be converted to 32 bits first",
                "_ values only round to the nearest even value",
                "a packed conversion only rounds to the nearest even value or toward zero",
                "converting _ to _ is exact, so use _",
                "converting _ to _ needs _ with a rounding",
                "half precision values have no division instruction, so convert to _ first",
                "no warp reduction with this function supports _ values, so combine shuffles instead",
                "only 32-bit and 64-bit integers support this operation",
                "packed pairs need _ or _",
            ],
        );

        // Every line of an instruction comes from a call in this file and not from a function of the crate.
        let ptx = cases.program().unwrap().verify(Target::Sm100a).unwrap().emit(None).unwrap();
        for line in 1..=ptx.text().lines().count() {
            assert_eq!(ptx.origin(line).map_or(file!(), |origin| origin.location().file()), file!(), "line {line}");
        }
    }

    #[test]
    #[ignore = "requires ptxas"]
    fn test_instructions_ptxas() {
        // An error of the tool names the line of the rejected operation.
        let program = Cases::new().program().unwrap().verify(Target::Sm100a).unwrap();
        if let Err(error) = Assembler::from_env().assemble(&program, [1, 1, 1]) {
            panic!("{error}");
        }
    }

    #[test]
    #[ignore = "requires a B200 and ptxas"]
    fn test_instructions_gpu() {
        let device = Device::new();
        let floats = (0..32).map(|index| index as f32 * 0.75 - 11.0).collect::<Vec<_>>();
        let integers = (0..32u32).map(|index| index.wrapping_mul(0x9e37_79b9)).collect::<Vec<_>>();

        let mut signature = KernelSignature::new("instructions");
        let float_input = signature.pointer::<f32>("floats", 4);
        let integer_input = signature.pointer::<u32>("integers", 4);
        let output = signature.pointer::<u32>("output", 4);
        let program = Program::trace(&signature, &WarpLayout::uniform(1), |k| {
            let thread = k.special(SpecialRegister::WarpThreadIndex);
            let x = k.parameter(float_input).offset(thread).load();
            let n = k.parameter(integer_input).offset(thread).load();
            let (signed, wide) = (n.reinterpret::<i32>(), n.concatenate(thread));
            let odd = (n & 1).equal(1);
            let [low, high] = (wide + 0xffff_ffffu64).split();
            let [_, shifted] = (n.convert::<i64>() << 2).reinterpret::<u64>().split();
            let [first, second] = (x.pair(2.0) * k.value(Pair::new(3.0, 5.0))).unpack();
            let half = x.round::<BF16>(Rounding::NearestEven);

            let results = [
                (1.5 - x).reinterpret(),
                x.copysign(-3.0).reinterpret(),
                x.mul_add(x, 0.5).reinterpret(),
                x.maximum(0.25).minimum(4.0).reinterpret(),
                x.round::<i32>(Rounding::Zero).reinterpret(),
                half.convert::<f32>().reinterpret(),
                first.reinterpret(),
                second.reinterpret(),
                (signed >> 3).reinterpret(),
                (signed % 7).reinterpret(),
                n.extract_bits(5, 9),
                signed.extract_bits(5, 9).reinterpret(),
                low,
                high,
                shifted,
                odd.select(n, thread),
                n.shuffle(ShuffleMode::Exchange, 1),
                n.shuffle(ShuffleMode::Up, 1),
                n.shuffle(ShuffleMode::Index, 5),
                n.reduce(WarpReduction::Add),
            ];
            for (index, result) in results.into_iter().enumerate() {
                k.parameter(output).offset(thread).offset(32 * index).store(result);
            }
            Ok(())
        });

        let expected = |index: usize| -> Vec<u32> {
            let (x, n, thread) = (floats[index], integers[index], index as u32);
            let (signed, wide) = (n as i32, u64::from(thread) << 32 | u64::from(n));
            let sum = wide.wrapping_add(0xffff_ffff);

            // The inputs have few significant bits, so `bf16` represents them exactly.
            vec![
                (1.5 - x).to_bits(),
                x.copysign(-3.0).to_bits(),
                x.mul_add(x, 0.5).to_bits(),
                x.clamp(0.25, 4.0).to_bits(),
                x.trunc() as i32 as u32,
                x.to_bits(),
                (x * 3.0).to_bits(),
                10f32.to_bits(),
                (signed >> 3) as u32,
                (signed % 7) as u32,
                (n >> 5) & 0x1ff,
                ((signed << 18) >> 23) as u32,
                sum as u32,
                (sum >> 32) as u32,
                n >> 30,
                if n & 1 == 1 { n } else { thread },
                integers[index ^ 1],
                integers[index.saturating_sub(1)],
                integers[5],
                integers.iter().copied().fold(0, u32::wrapping_add),
            ]
        };

        let count = expected(0).len();
        let destination = device.upload(&vec![0u32; 32 * count]);
        let arguments = vec![device.upload(&floats).into(), device.upload(&integers).into(), destination.into()];
        device.launch(program.unwrap(), [1, 1, 1], arguments);

        let results = device.download::<u32>(destination, 32 * count);
        for thread in 0..32 {
            let results = (0..count).map(|index| results[thread + 32 * index]).collect::<Vec<_>>();
            assert_eq!(results, expected(thread), "thread {thread}");
        }
    }

    #[test]
    #[ignore = "requires a B200 and ptxas"]
    fn test_value_round_gpu() {
        let device = Device::new();
        let inputs = [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 70_000.75, -70_000.75, 1e19, -1.5, 0.0];
        let mut signature = KernelSignature::new("round");
        let input = signature.pointer::<f64>("input", 8);
        let output = signature.pointer::<u64>("output", 8);
        let program = Program::trace(&signature, &WarpLayout::uniform(1), |k| {
            let index = k.special(SpecialRegister::WarpThreadIndex) & 7;
            let wide = k.parameter(input).offset(index).load();
            let single = wide.round::<f32>(Rounding::NearestEven);
            let half = single.round::<BF16>(Rounding::Zero);

            let results = [
                wide.round::<u16>(Rounding::Zero).convert(),
                wide.round::<i32>(Rounding::Zero).convert(),
                wide.round::<u64>(Rounding::Zero),
                single.round::<u16>(Rounding::Zero).convert(),
                single.round::<i32>(Rounding::Zero).convert(),
                single.round::<u64>(Rounding::Zero),
                single.round::<i64>(Rounding::Zero).reinterpret(),
                half.round::<i32>(Rounding::Zero).convert(),
                half.round::<i64>(Rounding::Zero).reinterpret(),
            ];
            for (position, result) in results.into_iter().enumerate() {
                k.parameter(output).offset(index).offset(8 * position).store(result);
            }
            Ok(())
        });

        // Finite and infinite values saturate like in Rust, but NaN depends on both types.
        let expected = |input: f64| -> [u64; 9] {
            let single = input as f32;
            let half = f32::from_bits(single.to_bits() & 0xffff_0000);
            if input.is_nan() {
                return [1 << 15, i32::MIN as u64, 1 << 63, 0, 0, 1 << 63, 1 << 63, 0, 1 << 63];
            }
            [
                u64::from(input as u16),
                input as i32 as u64,
                input as u64,
                u64::from(single as u16),
                single as i32 as u64,
                single as u64,
                single as i64 as u64,
                half as i32 as u64,
                half as i64 as u64,
            ]
        };

        let destination = device.upload(&[0u64; 8 * 9]);
        device.launch(program.unwrap(), [1, 1, 1], vec![device.upload(&inputs).into(), destination.into()]);
        let results = device.download::<u64>(destination, 8 * 9);
        for (index, input) in inputs.into_iter().enumerate() {
            let results = (0..9).map(|position| results[index + 8 * position]).collect::<Vec<_>>();
            assert_eq!(results, expected(input), "{input}");
        }
    }

    #[test]
    #[ignore = "requires a B200 and ptxas"]
    fn test_paired_barriers_gpu() {
        let device = Device::new();
        let mut signature = KernelSignature::new("pairs");
        let output = signature.pointer::<u32>("output", 4);

        // Eight warps write one row each, and four warps read two rows each once the writer of the row has arrived.
        let layout = WarpLayout::new().with_role(0..8, "Producer").with_role(8..12, "Consumer");
        let program = Program::trace(&signature, &layout, |k| {
            let rows = k.shared::<u32>(8 * 32, 16);
            let barriers = k.paired_barriers(["Producer", "Consumer"]);
            k.on("Producer", || {
                // Later warps write later.
                delay(k, k.special(SpecialRegister::WarpIndex) * 20_000);
                let thread = k.special(SpecialRegister::ThreadIndex);
                rows.offset(thread).store(thread + 1);
                barriers.round(0).arrive();
            });
            k.on("Consumer", || {
                let thread = k.special(SpecialRegister::ThreadIndex) - 8 * 32;
                for round in 0..2 {
                    barriers.round(round).join();
                    let position = thread + round * 4 * 32;
                    k.parameter(output).offset(position).store(rows.offset(position).load());
                }
            });
            Ok(())
        });

        let destination = device.upload(&[0u32; 8 * 32]);
        let kernel = device.launch(program.unwrap(), [1, 1, 1], vec![destination.into()]);

        // A register names each barrier, so the assembler has to reserve all of them.
        assert_eq!(kernel.usage().barriers(), 16);
        assert_eq!(device.download::<u32>(destination, 8 * 32), (1..=8 * 32).collect::<Vec<_>>());
    }
}
