//! Tensor memory transport on Blackwell GPUs using native NVVM instructions (i.e., `tcgen05` family).
//!
//! Tensor memory is a separate on-chip memory with 128 rows and 512 columns of 32 bits per block. Compute capability
//! 10.7 adds 64 columns that require an exclusive allocation. Only matrix instructions and dedicated loads, stores
//! and copies can access tensor memory. This module emits allocations and releases, matrix products, transfers between
//! tensor memory and registers, copies of block scales, and the completion barriers and fences that order them.
//!
//! Planning uses this module to check the target and to size the shared buffers and scale storage. Emission uses it for
//! the explicit [`TmemOperation`] instructions, for ordinary products that the compiler places in tensor memory and as
//! the instruction layer below the product pipelines. Explicit operations and placed products also record their
//! communication in [`CtaSynchronization`](crate::kernels::gpu::synchronization::CtaSynchronization), which the
//! compiler simulates before it serializes the kernel.
//!
//! # Division of Work
//!
//! The matrix warp in a custom product layout, or warp zero by default, allocates and releases tensor memory in each
//! block. One thread per block group issues matrix products and commits their completion barriers. The four computation
//! warps move rows between tensor memory and registers. Explicit operations support three ways to divide one program
//! among threads and blocks:
//!
//!   | Step                     | One Block, 128 Threads | One Block, 192 Threads | Two Blocks, 128 Threads Each |
//!   | ------------------------ | ---------------------- | ---------------------- | ---------------------------- |
//!   | Allocate and release     | Threads 0 to 31        | Threads 0 to 31        | Threads 0 to 31 of both      |
//!   | Pack inputs, load, store | Threads 0 to 127       | Threads 0 to 127       | Threads 0 to 127 of both     |
//!   | Issue and commit         | Thread 0               | Thread 128             | Thread 0 of the first        |
//!   | Wait for completion      | Thread 0 or all        | Thread 128             | Thread 0 of both             |
//!
//! A cluster can contain several pairs of blocks. Each pair runs one program and numbers its blocks from zero when
//! dividing the work. The multicast mask of a commit and the address of a remote load use the physical ranks in
//! the cluster. For example, blocks 2 and 3 use the same rows as blocks 0 and 1, but commit with mask `0b1100`.
//! The commit signals a completion barrier at the same shared memory offset in each block of the pair, so each block
//! waits on its own copy. [Ordering and Fences](#ordering-and-fences) describes when all threads of a block wait.
//!
//! Two blocks with 192 threads each assign the threads of the second column in each block, as `streams` describes. In
//! the rings of `products` and in `streams`, the whole warp of the issuing thread runs the loop, and an election picks
//! the thread for each product and commit.
//!
//! # Row Ownership
//!
//! `tcgen05.ld.32x32b` and the matching store give each warp access to 32 fixed rows of the tensor memory in its block,
//! one row per thread. A tensor memory address holds the row in its high 16 bits and the column in its low 16 bits, so
//! each warp adds `32 << 16` times its warp index to reach its rows. Each block owns either 128 rows of a product or 64
//! rows, with each half of the output columns in different threads. In a cluster, a pair of warps holds each half. For
//! an accumulator with `N` output columns in block `r` of the pair (zero in a single block), the warps hold
//! these output rows:
//!
//! ```text
//!  tensor      128 rows per block                    64 rows per block
//!  memory      (one block, or 256 rows in two)       (128 rows in two blocks)
//!  rows        columns 0 to N-1                      columns 0 to N/2-1
//!             ┌──────────────────────────────┐      ┌────────────────────────────┐
//!   0 to 31   │ warp 0  rows 128r+0  to +31  │      │ warp 0  rows 64r+0  to +31 │ outputs
//!  32 to 63   │ warp 1  rows 128r+32 to +63  │      │ warp 1  rows 64r+32 to +63 │ 0 to N/2-1
//!             │                              │      ├────────────────────────────┤
//!  64 to 95   │ warp 2  rows 128r+64 to +95  │      │ warp 2  rows 64r+0  to +31 │ outputs
//!  96 to 127  │ warp 3  rows 128r+96 to +127 │      │ warp 3  rows 64r+32 to +63 │ N/2 to N-1
//!             └──────────────────────────────┘      └────────────────────────────┘
//! ```
//!
//! A single block with 64 rows interleaves the two halves instead. One instruction computes up to 64 rows and writes 16
//! rows into each warp. A second instruction with a destination offset of 16 rows computes the other half of the output
//! columns:
//!
//! ```text
//!  tensor memory rows    output rows    output columns
//!  32w+0  to 32w+15      16w to 16w+15  0 to N/2-1       first instruction
//!  32w+16 to 32w+31      16w to 16w+15  N/2 to N-1       second instruction, destination offset 16 << 16
//! ```
//!
//! An `F32` output of a result with 128 rows per block and a multiple of 32 columns uses `tcgen05.ld.16x256b` instead
//! ([PTX ISA 9.5] §9.7.18.2.3.1.4). One such load covers 16 rows, and a second one at a row offset of 16 covers the
//! rest of the warp. The threads of a warp receive these elements of column group `g`, where words `4g` and `4g+1`
//! of a thread hold its first row and words `4g+2` and `4g+3` hold its second row:
//!
//! ```text
//!  columns         8g and 8g+1   8g+2 and 8g+3   8g+4 and 8g+5   8g+6 and 8g+7
//!                 ┌─────────────┬───────────────┬───────────────┬───────────────┐
//!  rows 0 and 8   │ thread 0    │ thread 1      │ thread 2      │ thread 3      │
//!  rows 1 and 9   │ thread 4    │ thread 5      │ thread 6      │ thread 7      │
//!   ...           │  ...        │  ...          │  ...          │  ...          │
//!  rows 7 and 15  │ thread 28   │ thread 29     │ thread 30     │ thread 31     │
//!                 └─────────────┴───────────────┴───────────────┴───────────────┘
//! ```
//!
//! Complete output windows take the rows of a block directly. A shared result requires each block to gather the rows of
//! its peer before any thread can consume the full matrix.
//!
//! # Matrix Inputs
//!
//! One matrix instruction contracts 32 bytes of every row, i.e., 8 elements of `F32`, 16 elements of `F16` or `BF16`,
//! 32 elements of an 8-bit type or 64 packed `E2M1` elements. The instruction reads `F32` elements as `TF32`, which
//! ignores their low 13 bits, so packing copies them unchanged. A longer contraction needs several instructions that
//! accumulate into the same destination. The first instruction of each output part uses the product's accumulation
//! predicate. Every later instruction for that part adds to its partial sum.
//!
//! Each block supplies its own rows of the left-hand side input. In a cluster, each block also supplies half of the
//! columns of the right-hand side input.
//!
//! Packed shared inputs use atoms of eight 32-byte rows with a 32-byte swizzle and 256-byte base alignment. Each row
//! of an atom belongs to one output row (for the left-hand side input) or one output column (for the right-hand side
//! input), and the contraction varies fastest. The swizzle exchanges the two 16-byte sectors of a row wherever bit 7
//! of the byte offset is set, i.e., in the last four rows of each atom:
//!
//! ```text
//!   one atom (256 bytes)                   a matrix with K contraction bytes per row
//!   byte   0 ┌───────────┬───────────┐               K bytes
//!         32 │ sector 0  │ sector 1  │              ┌────────┬────────┬────────┬───
//!         64 │ 0 to 15   │ 16 to 31  │   rows 0-7   │ atom 0 │ atom 1 │ atom 2 │ ...
//!         96 │           │           │              ├────────┼────────┼────────┼───
//!        128 ├───────────┼───────────┤   rows 8-15  │ atom   │ atom   │ atom   │ ...
//!        160 │ sector 1  │ sector 0  │              │ K/32   │ K/32+1 │ K/32+2 │
//!        192 │ 16 to 31  │ 0 to 15   │              └────────┴────────┴────────┴───
//!        224 │           │           │   instruction g contracts atom column g
//!            └───────────┴───────────┘
//! ```
//!
//! A right-hand side input already laid out as contiguous 8 by 8 cells can use the original shared tile without
//! swizzling. The product pipelines can also read matrices in place that a TMA copy transferred in swizzled groups of
//! 64 or 128 bytes per row. A left-hand side input in tensor memory packs four consecutive bytes of a row into each
//! 32-bit column, i.e., one `F32` element, two `F16` or `BF16` elements, four 8-bit elements or eight `E2M1` elements.
//! One instruction reads eight columns, which hold 16-bit elements in this order:
//!
//! ```text
//!   bits        31      16 15       0   31      16 15       0         31      16 15       0
//!              ┌──────────┬──────────┐ ┌──────────┬──────────┐       ┌──────────┬──────────┐
//!   any row    │ element 1│ element 0│ │ element 3│ element 2│  ...  │element 15│element 14│
//!              └──────────┴──────────┘ └──────────┴──────────┘       └──────────┴──────────┘
//!                     column 0                column 1                      column 7
//! ```
//!
//! # Accumulators
//!
//! An accumulator holds one `F32`, `I32` or `F16` element in each column. An `F16` element uses only the low half of
//! its column, while a left-hand side input packs two of them. An accumulator and a left-hand side input with `F16` or
//! `F32` elements can have the same reference type. Validation keeps the two apart by the operation that allocated
//! them.
//!
//! # Sparse Products
//!
//! Each instruction consumes 32 bytes of retained values from a left row and 64 bytes from the corresponding right
//! column. The right input uses a 64-byte swizzle so each group fits in one atom row. A single `tcgen05.cp.128x128b`
//! copies the formatted selectors for 128 contraction positions into four tensor memory columns per block. A 16-bit
//! input selects one column with bit zero of its descriptor. An 8-bit input uses both columns of a pair and, if
//! scaled, one scale per pair.
//!
//! Each packed `E2M1` instruction consumes 128 logical elements and two or four scales. With 4:8 sparsity, selectors
//! address pairs of elements, so the instruction needs two columns. With 2:4 sparsity on compute capability 10.7,
//! selectors address individual elements. Bit 12 of the instruction descriptor selects this format and the metadata
//! address advances by four columns per instruction.
//!
//! ```text
//!     logical positions   0..32       32..64       64..96       96..128
//!     metadata address    base                     base + 2
//!     F16 or BF16         selector 0  selector 1   selector 0   selector 1
//!     I8, FP8 or E2M1 4:8 both columns             both columns
//!     E2M1 2:4            all four columns
//! ```
//!
//! # Block Scales
//!
//! A block-scaled product reads the scales of both inputs from tensor memory. Each scale covers a block of consecutive
//! contraction elements in one row of the left-hand side input or one column of the right-hand side input. Each block
//! of the cluster packs the left-hand side scales of the rows it owns. The right-hand side scales cover all output
//! columns. When a block owns 64 rows, each warp pair consumes a different half of those columns. Both pairs use the
//! same tensor memory addresses. The scales become readable after the explicit completion wait. Signed scales keep only
//! their magnitudes in tensor memory because packing moves their signs into the matrix elements. A left-hand side input
//! that is already in tensor memory is not packed again, so the signs of its scales have no effect. A load of signed
//! scales restores the signs from shared memory.
//!
//! An instruction with `FP8` inputs consumes one scale per row or column, and one with packed `E2M1` inputs consumes
//! four scales of 16 elements or two scales of 32 elements. A sparse product covers twice as many logical elements
//! per scale. The instruction descriptor selects the element type and the first scale within each group of four.
//!
//! Normally, scales move from shared to tensor memory in tiles of 512 bytes. A tile holds four consecutive scales for
//! each of 128 rows, where a "row" of the right-hand side scales is an output column. Line `i` lands in row `i` of
//! the 32 rows of every warp, so every warp can use all 128 rows. Each cell below holds the four scales of one row:
//!
//! ```text
//!                 bytes 0-3      bytes 4-7      bytes 8-11     bytes 12-15
//!                ┌──────────────┬──────────────┬──────────────┬──────────────┐
//!   line  0      │ row  0       │ row 32       │ row 64       │ row  96      │
//!   line  1      │ row  1       │ row 33       │ row 65       │ row  97      │
//!    ...         │  ...         │  ...         │  ...         │  ...         │
//!   line 31      │ row 31       │ row 63       │ row 95       │ row 127      │
//!                └──────────────┴──────────────┴──────────────┴──────────────┘
//!   tensor memory   column c       column c+1     column c+2     column c+3
//! ```
//!
//! [Column slices](TmemSlice) advance by full groups of four scales. For example, columns `128..132` of a
//! 128-row scale matrix start at native column 128. With 256 rows the same group starts at column 256 because
//! each group holds two tiles. A signed scale always uses its logical column in the full row of shared sign bytes.
//!
//! On compute capability 10.7, the left-hand side scales can use one row per tensor memory lane. Each block
//! supplies 128 rows in unswizzled tiles of 8 rows and 16 bytes. One copy takes 16 scales from each row,
//! placing them in four consecutive columns of that lane. No warp needs a copy of another warp's scales. A matrix
//! also used on the right, or accessed through a column slice, keeps the ordinary layout throughout its lifetime.
//!
//! # Ordering and Fences
//!
//! Products and scale copies run asynchronously and complete through a completion barrier (a native `mbarrier`) in
//! shared memory. Loads and stores between tensor memory and registers complete through `tcgen05.wait`, which covers
//! only the operations of the calling thread. An explicit product and the load of its result run in this order, where
//! `fence::before` and `fence::after` stand for `tcgen05.fence::before_thread_sync` and `::after_thread_sync`:
//!
//! ```text
//!   step     threads        emitted operations
//!   issue    computation    write the packed inputs to shared memory
//!            thread 0       initialize the completion barrier for one arrival
//!            all            shared memory proxy fence, block barrier, fence::after
//!            issuer         one matrix instruction per 32 contraction bytes ──────────┐
//!   commit   issuer         tcgen05.commit                                            ┆ runs
//!            ┄┄ array operations, writes and loads of other accumulators run here ┄┄  ┆ async
//!   wait     waiter         wait for phase 0 of the completion barrier ◀──────────────┘
//!            waiter         invalidate the completion barrier, fence::before
//!            all            block barrier, fence::after
//!   load     computation    one or two tcgen05.ld per wait::ld, then fence::before
//!            all            block barrier
//! ```
//!
//! In a single block with 128 threads, every thread waits for phase 0 and executes `fence::after` if the next
//! instruction loads the result straight into global memory without a mask. The wait then needs no block barrier.
//! Thread 0 invalidates the completion barrier after the block barrier of the load.
//!
//! Two consecutive products that add to one accumulator can form a joint pair. The first one then only writes its
//! packed inputs. The second one issues both products in program order behind its own barriers, and its commit and wait
//! cover both.
//!
//! In a pair, both blocks synchronize after the block barriers of the issue and the load. The wait needs no such
//! synchronization because the commit signals a completion barrier in each block and each waits for its own. Before
//! one block accesses the other's storage, the next issue, row exchange or release synchronizes the pair again.
//!
//! Matrix instructions and scale copies read shared memory through the asynchronous proxy, so the threads that wrote an
//! input must fence their writes before the issue. The tensor memory fences order the asynchronous operations of
//! different threads across a barrier.
//!
//! # Native References
//!
//! Shared memory descriptors follow [PTX ISA 8.8] §9.7.16.4.1–2 and the tensor memory layout follows §9.7.16.10.2–5.
//! Cross-thread ordering and shared memory proxy fences follow §9.7.16.6.4–5. The instruction descriptor, including
//! the additional scale and sparse formats on compute capability 10.7, follows [PTX ISA 9.5] §9.7.18.4.2.
//!
//! [PTX ISA 8.8]: https://docs.nvidia.com/cuda/archive/12.9.1/parallel-thread-execution/index.html
//! [PTX ISA 9.5]: https://docs.nvidia.com/cuda/parallel-thread-execution/#tcgen05-instuction-desc-kind-mxf4

use std::collections::VecDeque;
use std::ops::Range;

use ryft_core::{
    ArrayAddressing, ArrayReferenceTransform, ArraySliceAxis, ArrayType, DataType, Instruction, InstructionId,
    ReductionKind, ReferenceAccessMode, ReferenceAccessOperation, ValueId,
};
use ryft_kernels::KernelOperation;
use ryft_mlir::dialects::arith::IntegerComparisonPredicate;
use ryft_mlir::dialects::builtin::VectorTypeDimension;
use ryft_mlir::dialects::nvvm::{
    CtaGroupKind, SharedSpace, Tcgen05CpMulticast, Tcgen05CpShape, Tcgen05FenceKind, Tcgen05LdStShape, Tcgen05WaitKind,
};
use ryft_mlir::dialects::vector::{
    BitCastArguments, CombiningKind, LoadArguments, ReductionArguments, ShuffleArguments, StoreArguments,
};
use ryft_mlir::dialects::{arith, gpu, llvm, math, memref, nvvm, scf, vector};
use ryft_mlir::{Attribute, AttributeRef, Block, DetachedBlock, Operation, Type, TypeRef, UnknownLocationRef, Value};

use crate::kernels::gpu::lowering::epilogue::{Epilogue, Initializer};
use crate::kernels::gpu::lowering::mma::MAX_DESCRIPTOR_STRIDE;
use crate::kernels::gpu::lowering::module::{TmaWindow, element_type};
use crate::kernels::gpu::lowering::pipeline::{MatrixCopy, panel_columns};
use crate::kernels::gpu::lowering::tiles::{MatrixInput, TileLayout, swizzled_descriptor, swizzled_offset};
use crate::kernels::gpu::lowering::{
    Buffer, EntrySchedule, KernelValue, Lowered, Lowering, MatrixPlan, Participants, Plan, Reference, Storage, append,
    shape,
};
use crate::kernels::gpu::operations::{GpuExtension, GpuOperation};
use crate::kernels::gpu::scheduling::WarpRole;
use crate::kernels::gpu::synchronization::{StoreAction, SynchronizationEvent};
use crate::kernels::gpu::tmem::{TmemAccess, TmemSlice, is_scale};
use crate::kernels::gpu::{Error, Launch, SPECIALIZED_THREADS, Target, TmemOperation, tensor_issuer};

/// Arithmetic a thread can apply to the elements of a row before storing a tensor memory result.
#[derive(Copy, Clone)]
pub(super) enum RowArithmetic {
    /// Adds the two values.
    Add,

    /// Multiplies the two values.
    Multiply,
}

/// One step of the store, whose first input is the running result. The second input is the element of a read-only
/// column that corresponds to the row. `T` identifies that column. It is a parameter during planning and a window
/// during lowering. For a single row, it is the scalar together with its broadcast vector.
pub(super) struct RowOperation<T> {
    /// Operation to apply before any narrowing conversion.
    kind: RowArithmetic,

    /// Column of the second input, or [`None`] if the running result is also the second input.
    column: Option<T>,
}

impl<T> RowOperation<T> {
    /// Combines the running result with an element of `column`, or with itself without a column.
    pub(super) fn new(kind: RowArithmetic, column: Option<T>) -> Self {
        Self { kind, column }
    }

    /// Returns the same operation with its column replaced by the result of `function`.
    pub(super) fn map_column<U>(&self, function: impl FnOnce(&T) -> U) -> RowOperation<U> {
        RowOperation { kind: self.kind, column: self.column.as_ref().map(function) }
    }
}

/// Number of bytes in one native scale tile, which holds four scale blocks of one byte for each of 128 rows. The module
/// documentation shows its layout.
const SCALE_TILE_BYTES: usize = 128 * 4;

/// Descriptor fields of a scale tile in shared memory, without its address.
///
/// The bits follow [PTX ISA 8.8] §9.7.16.4.1. Bit 46 sets the fixed version field to one. Bits 32 through 45 hold the
/// stride between groups of eight 16-byte lines, i.e., 128 bytes in units of 16 bytes. Bits 61 through 63 stay zero
/// because the tile is not swizzled.
///
/// [PTX ISA 8.8]: https://docs.nvidia.com/cuda/archive/12.9.1/parallel-thread-execution/index.html
pub(super) const SCALE_DESCRIPTOR: u64 = (1 << 46) | (8 << 32);

/// Largest number of 32-bit columns in one load of an accumulator row. The last loads can read fewer columns.
const LOAD_WIDTH: usize = 32;

/// Largest number of 32-bit columns that one store writes. The last stores of a row can write fewer columns.
const STORE_WIDTH: usize = 16;

/// Largest number of column groups that a thread loads ahead of their stores when its row does not fit in registers.
/// Windows of 8 and 10 groups are no faster on a B200, and 14 groups spill registers. Refer to
/// [`Lowering::tmem_store_rows`].
const STORE_WINDOW: usize = 12;

/// Largest number of output columns that one matrix instruction computes.
const PRODUCT_WIDTH: usize = 256;

/// Distribution of the scale tiles of one input across the warps and blocks that consume them.
///
/// [`Lowering::tmem_copy_scales`] uses the distribution to select the native copy shape, its multicast across warps and
/// the number of tiles to read from the shared memory of each block. The stride between groups depends on the number
/// of rows that occupy distinct columns in tensor memory.
#[derive(Copy, Clone)]
pub(super) enum ScaleCopy {
    /// All four warps read the same scale matrix. Each block supplies every row in tiles of 128 rows, and each native
    /// copy sends one tile of 512 bytes to all warps.
    Replicated,

    /// Each block supplies only its own half of the rows, in one tile per group of four scale blocks. The tiles keep
    /// the column stride of the full matrix in tensor memory, which leaves four of every eight columns unused for 256
    /// rows. A block with 64 rows pads its tiles with zeros.
    Partitioned,

    /// Each of the 128 tensor memory lanes in a block holds one row of the left-hand side scales. Four scales
    /// occupy a single column. This layout requires compute capability 10.7.
    RowLanes,

    /// The two warp pairs consume consecutive halves of the right-hand side input. Each native copy reads 1024 bytes.
    /// The first tile of up to 128 output columns goes to warps zero and one and the second tile goes to warps two and
    /// three, at the same tensor memory columns. Tiles with fewer output columns end with zeros.
    ColumnHalves,
}

impl ScaleCopy {
    /// Returns the minimum physical allocation for this layout. A row per lane puts four scales in one
    /// column. The other layouts repeat scale words across warps and reserve whole groups of columns.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Unsupported`] if the scale matrix cannot be stored in this layout.
    pub(super) fn columns(self, rows: usize, blocks: usize) -> Result<usize, Error> {
        if !matches!(self, Self::RowLanes) {
            return scale_columns(self.group_rows(rows), blocks);
        }

        // Planning selects this layout only for 128 rows per block and complete groups of 16 scales.
        debug_assert!(matches!(rows, 128 | 256) && (1..=512).contains(&blocks) && blocks.is_multiple_of(16));
        Ok(allocation_width(blocks / 4))
    }

    /// Whether the two blocks of a pair supply disjoint sets of scale rows.
    pub(super) fn partitions_rows(self) -> bool {
        matches!(self, Self::Partitioned | Self::RowLanes)
    }

    /// Returns the number of rows used to compute the stride of each group of four scales. Only the warp pairs
    /// of [`Self::ColumnHalves`] share the same column addresses for the two halves of the scale matrix.
    fn group_rows(self, rows: usize) -> usize {
        match self {
            Self::Replicated | Self::Partitioned | Self::RowLanes => rows,
            Self::ColumnHalves => rows / 2,
        }
    }

    /// Returns the column stride between consecutive groups of four scales for a given row.
    fn stride(self, rows: usize) -> usize {
        match self {
            Self::RowLanes => 1,
            Self::Replicated | Self::Partitioned | Self::ColumnHalves => scale_stride(self.group_rows(rows)),
        }
    }

    /// Returns the number of tiles that each block stages for a group of four scale blocks of a matrix with `rows`
    /// rows.
    fn row_tiles(self, rows: usize) -> usize {
        match self {
            Self::Replicated => rows.div_ceil(128),
            Self::Partitioned | Self::RowLanes => 1,
            Self::ColumnHalves => 2,
        }
    }
}

impl MatrixPlan {
    /// Returns the distribution of the scales that a copy writes into `allocation`, which depends on its products.
    pub(super) fn scale_copy(&self, allocation: ValueId) -> ScaleCopy {
        if self.row_scales.contains(&allocation) {
            ScaleCopy::RowLanes
        } else if self.partitioned.contains(&allocation) {
            ScaleCopy::Partitioned
        } else if self.column_halves.contains(&allocation) {
            ScaleCopy::ColumnHalves
        } else {
            ScaleCopy::Replicated
        }
    }

    /// Returns whether `allocation`, with elements of `data_type`, holds scales instead of a left-hand side input.
    pub(super) fn holds_scales(&self, allocation: ValueId, data_type: DataType) -> bool {
        is_scale(data_type) && !self.packed.contains(&allocation)
    }
}

/// Whether the first native instruction of a product adds to the accumulator or replaces its contents.
#[derive(Copy, Clone)]
pub(super) enum Accumulate<'c, 't> {
    /// The same choice for every execution.
    Constant(bool),

    /// A 1-bit condition that the issuing thread evaluates, e.g., in a loop whose first iteration starts the sum.
    Runtime(KernelValue<'c, 't>),
}

impl From<bool> for Accumulate<'_, '_> {
    fn from(accumulate: bool) -> Self {
        Self::Constant(accumulate)
    }
}

/// A native tensor memory allocation or a range of its columns, kept separate from ordinary memrefs and their address
/// calculations.
///
/// [`Lowering::tmem_allocate`] creates the value for an explicit allocation or a compiler reservation. Its contents are
/// undefined until a store, a product without accumulation or a scale copy writes them. [`Lowering::tmem_slice`]
/// selects a range of columns of the same allocation. [`Lowering::tmem_release`] must receive the complete allocation
/// after its last reader. The product pipelines work with raw addresses from [`Lowering::tmem_allocate_columns`]
/// instead of this type.
#[derive(Clone)]
pub(super) struct Tmem<'c, 't> {
    /// Canonical allocation result used by lifetime and synchronization analysis. Every slice keeps the owner of its
    /// allocation unless [`Self::with_scale_signs`] replaces it.
    owner: ValueId,

    /// Pointer to the first column of this view in NVVM address space `6`. The pointer counts columns, not bytes.
    address: KernelValue<'c, 't>,

    /// First possible offset in 32-bit columns from the start of the allocation. Only synchronization checks use it
    /// because [`Self::address`] already includes the offset selected at runtime.
    first_column: usize,

    /// Maximum displacement from [`Self::first_column`] of a runtime selection, or zero for a static view.
    displacement: usize,

    /// Number of 32-bit columns in this view, each with space for 128 `F32` elements in every participating block.
    /// The view of an explicit accumulator, left-hand side input or sparse metadata covers only the columns that one
    /// thread uses, and the [allocation](allocation_width) can have more.
    columns: usize,

    /// Element type of the sum if this view is an accumulator. Each element then fills a whole column. Compiler
    /// reservations always accumulate in `F32`. Matrix inputs, scales and metadata ignore this type.
    accumulation_type: DataType,

    /// Whether this view is an accumulator with 64 rows per block instead of 128. A warp pair, or in a single
    /// block one half of every warp, then holds one half of the output columns in the same tensor memory columns.
    half_rows: bool,

    /// Element type of an explicit left-hand side input. The value is `None` for all other allocations, including
    /// compiler reservations, whose left-hand side inputs always have the same type as the right-hand side inputs.
    input_type: Option<DataType>,

    /// Logical shape, element type and distribution of an explicit scale matrix. The allocation width alone
    /// cannot distinguish these matrices because each tile is rounded up to a whole number of words.
    scales: Option<([u16; 2], DataType, ScaleCopy)>,

    /// Shared buffer with the signs of the scales whose magnitudes reside in tensor memory. It holds one byte per scale
    /// in row-major order, and only bit 7 of each byte can be set. The value is `None` for accumulators, matrix inputs
    /// and unsigned scales.
    scale_signs: Option<ScaleSigns<'c, 't>>,
}

impl<'c, 't> Tmem<'c, 't> {
    /// Divides the output columns of a product with 64 rows per block between two threads per row. Both halves use
    /// the same tensor memory columns in different rows, so each thread transfers only half the logical width.
    pub(super) fn with_half_rows(mut self) -> Self {
        debug_assert!(!self.half_rows && self.columns.is_multiple_of(2));
        self.half_rows = true;
        self.columns /= 2;
        self
    }

    /// Returns the canonical allocation result that identifies this allocation in the lifetime analysis.
    pub(super) fn owner(&self) -> ValueId {
        self.owner
    }

    /// Returns the logical shape of the selected scales for the matrix instruction descriptor.
    pub(super) fn scale_shape(&self) -> Option<[usize; 2]> {
        self.scales.map(|(shape, _, _)| shape.map(usize::from))
    }

    /// Replaces the logical owner and the sign storage of this view. Several scale matrices can occupy disjoint column
    /// ranges of one compiler reservation, and each range needs its own owner so that the synchronization checks track
    /// its copies and readers separately.
    pub(super) fn with_scale_signs(mut self, owner: ValueId, signs: Option<Buffer<'c, 't>>) -> Self {
        self.owner = owner;
        self.scale_signs = signs.map(|buffer| ScaleSigns {
            blocks: buffer.r#type.dimension(1).value().unwrap(),
            buffer,
            offset: None,
        });
        self
    }

    /// Returns the sign bytes that [`Lowering::tmem_pack`] folds into the packed elements, or `None` if the scales have
    /// no signs.
    pub(super) fn scale_signs(&self) -> Option<&ScaleSigns<'c, 't>> {
        self.scale_signs.as_ref()
    }
}

/// Signs of a scale matrix. Selecting columns changes the first byte of each row but keeps the allocation's stride.
#[derive(Clone)]
pub(super) struct ScaleSigns<'c, 't> {
    /// Number of scales per row of the selected view. The backing buffer can hold a wider matrix.
    blocks: usize,

    /// One byte per scale of the full allocation in row-major order.
    buffer: Buffer<'c, 't>,

    /// Initial column of a slice, in bytes.
    offset: Option<KernelValue<'c, 't>>,
}

impl<'c, 't> ScaleSigns<'c, 't> {
    /// Returns the index of one sign byte given a row and a column relative to the selected view.
    fn index(
        &self,
        lowering: &Lowering<'c, 't>,
        block: &mut DetachedBlock<'c, 't>,
        row: KernelValue<'c, 't>,
        column: KernelValue<'c, 't>,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let width = lowering.index(block, self.buffer.r#type.dimension(1).value().unwrap())?;
        let column = match self.offset {
            Some(offset) => append(block, arith::addi(offset, column, lowering.location)?)?,
            None => column,
        };
        lowering.row_major_index(block, row, width, column)
    }
}

/// One pending matrix product or copy and its shared completion barrier.
///
/// [`Lowering::tmem_mma`], [`Lowering::tmem_scale_copy`] and [`Lowering::tmem_copy`] return a token after
/// issuing the native instructions. The caller passes it once to [`Lowering::tmem_commit`] and then once to
/// [`Lowering::tmem_wait`] or [`Lowering::tmem_wait_in_every_thread`]. Until that wait, the destination and the inputs
/// of the operation stay reserved. The first function also invalidates the native barrier, so the next issue can reuse
/// its shared slot. After the second one, [`Lowering::tmem_retire`] does so.
///
/// In a [joint pair](MatrixPlan::joint_products), only the token of the second product is passed to these functions.
#[derive(Clone)]
pub(super) struct TmemToken<'c, 't> {
    /// Canonical completion token result that identifies the operation in synchronization events.
    owner: ValueId,

    /// Pointer to the shared `mbarrier` of this block, initialized for one completion arrival at phase zero.
    barrier: KernelValue<'c, 't>,
}

impl<'c, 't> TmemToken<'c, 't> {
    /// Creates the token of an operation that completes on `barrier`, which [`Lowering::tmem_issue_barrier`] returned.
    pub(super) fn new(owner: ValueId, barrier: KernelValue<'c, 't>) -> Self {
        Self { owner, barrier }
    }
}

/// Location and layout of the left-hand side input of a tensor memory product.
///
/// [`Lowering::tmem_issue`] matches on this value to address each group of 32 contraction bytes. The right-hand side
/// input always resides in shared memory and has its own descriptor.
#[derive(Copy, Clone)]
pub(super) enum ProductInput<'c, 't> {
    /// Pointer to the first column of an input in tensor memory. Each column packs one 32-bit, two 16-bit or four 8-bit
    /// elements per row and each block holds 128 rows.
    Tensor(KernelValue<'c, 't>),

    /// A matrix packed in shared memory with the 32-byte swizzle and the contraction varying fastest.
    Shared {
        /// 64-bit descriptor of the tile in the shared memory of each block.
        descriptor: KernelValue<'c, 't>,

        /// Number of logical output rows contributed by each block, either 128 or 64.
        rows: usize,
    },

    /// A compressed left matrix with half of each row retained and the selectors for its rows in tensor memory.
    Sparse {
        /// Location of the retained elements, either a pointer to their first tensor memory column or the descriptor of
        /// a matrix packed in shared memory.
        values: KernelValue<'c, 't>,

        /// Whether the retained elements reside in tensor memory.
        tensor: bool,

        /// Pointer to the first metadata column. Each column covers 32 logical contraction positions.
        metadata: KernelValue<'c, 't>,

        /// Number of columns in the selected range of metadata, excluding padding of the allocation.
        metadata_columns: usize,
    },

    /// A matrix read directly from a shared tile with a wider swizzle, without repacking it.
    Swizzled {
        /// 64-bit descriptor of the tile in the shared memory of each block.
        descriptor: KernelValue<'c, 't>,

        /// Number of logical output rows contributed by each block, either 128 or 64.
        rows: usize,

        /// Whether consecutive elements of the tile belong to consecutive output rows instead of consecutive positions
        /// along the contraction. The instruction then transposes the input.
        transpose: bool,

        /// Number of contiguous bytes in one row of a swizzle group, either 64 or 128.
        swizzle: usize,

        /// Number of column groups that alternate after every eight rows, or one if the groups follow one another.
        groups: usize,
    },

    /// Tensor memory holds a prefix of each row. The shared descriptor starts at the next 32-byte group.
    Split {
        /// Number of rows issued by the matrix instruction.
        rows: usize,

        /// Pointer to the first tensor memory column.
        tensor: KernelValue<'c, 't>,

        /// 64-bit descriptor of the trailing contraction elements, packed in shared memory with the 32-byte swizzle.
        shared: KernelValue<'c, 't>,

        /// Number of packed tensor memory columns per row, a multiple of the eight columns read by one instruction.
        columns: usize,
    },
}

/// Block scales of a product, which reside in tensor memory in the layout of [`Lowering::tmem_copy_scales`].
#[derive(Copy, Clone)]
pub(super) struct ProductScales<'c, 't> {
    /// Pointers to the first tensor memory columns of the left-hand side and right-hand side scales.
    addresses: [KernelValue<'c, 't>; 2],

    /// Scale element type shared by both matrices.
    data_type: DataType,

    /// Layout of the left-hand side scales. The right-hand side scales never occupy one row per lane.
    left_layout: ScaleCopy,

    /// Number of scales in each row of the left-hand side input and each column of the right-hand side input.
    blocks: usize,

    /// Number of rows of the right-hand side scales, which can exceed the number of output columns.
    right_rows: usize,
}

impl<'c, 't> ProductScales<'c, 't> {
    /// Describes scales of type `data_type` in allocated columns. `left_layout` applies to the left-hand side scales.
    /// The shape of the right-hand side scales consists of `right_rows`, which determines the stride between their
    /// groups, and the number of scales along the contraction, which both inputs share.
    pub(super) fn new(
        addresses: [KernelValue<'c, 't>; 2],
        data_type: DataType,
        left_layout: ScaleCopy,
        [right_rows, blocks]: [usize; 2],
    ) -> Self {
        Self { addresses, data_type, left_layout, blocks, right_rows }
    }
}

/// How the inputs of a product reach the shared buffers that its instructions read. See [`Lowering::tmem_mma`].
#[derive(Copy, Clone)]
pub(super) struct Transport {
    /// Instruction that owns the shared packing buffers. The first buffer holds the left-hand side input and the last
    /// one holds the right-hand side input.
    instruction: InstructionId,

    /// Position of a packing buffer that already holds the left-hand side input, or [`None`] to pack that input into
    /// the first buffer.
    packed_left: Option<usize>,

    /// Both snapshots are ready for direct issue in eight-row cells.
    cells: bool,

    /// Native layout of the right-hand side input if the instruction can read its shared copy directly, or [`None`]
    /// to pack it.
    tile: Option<TileLayout>,

    /// Tensor maps for two read-only tiles that can transfer directly into the packing buffers.
    transfers: Option<[MatrixCopy; 2]>,
}

impl Transport {
    /// Packs both inputs into the shared buffers that `instruction` owns.
    pub(super) fn new(instruction: InstructionId) -> Self {
        Self { instruction, packed_left: None, tile: None, transfers: None, cells: false }
    }

    pub(super) fn with_cells(mut self, cells: bool) -> Self {
        self.cells = cells;
        self
    }

    /// Reuses the packing buffer at `position`, which already holds the left-hand side input. [`None`] packs that
    /// input into the first buffer.
    pub(super) fn with_packed_left(mut self, position: Option<usize>) -> Self {
        self.packed_left = position;
        self
    }

    /// Reads the shared copy of the right-hand side input directly through its native layout. [`None`] packs it.
    pub(super) fn with_tile(mut self, tile: Option<TileLayout>) -> Self {
        self.tile = tile;
        self
    }

    /// Transfers two read-only tiles directly into the packing buffers through their tensor maps.
    pub(super) fn with_transfers(mut self, transfers: Option<[MatrixCopy; 2]>) -> Self {
        self.transfers = transfers;
        self
    }
}

/// Returns whether the GPU supports tensor memory. [`admit_target`] also checks the declared toolchain version.
pub(super) fn supports_tmem(target: &Target) -> bool {
    target.minimum_tmem_ptx().is_some()
}

/// Checks that the target can assemble the pinned NVVM tensor memory instructions.
///
/// # Errors
///
/// Returns [`Error::Unsupported`] if the architecture or PTX version lacks the required instructions.
pub(super) fn admit_target(target: &Target) -> Result<(), Error> {
    let Some(minimum) = target.minimum_tmem_ptx() else {
        return Err(Error::Unsupported {
            operation: "mosaic_gpu.tmem",
            reason: "`tcgen05` requires compute capability 10.0, 10.1, 10.3, 10.7, or 11.0 in the pinned compiler"
                .to_owned(),
        });
    };

    target.require_ptx("mosaic_gpu.tmem", "`tcgen05` on this target", minimum)
}

/// Checks the product kind after [`admit_target`]. The `i8` kind of dense and sparse products is architecture-specific
/// even though every target can copy and load packed bytes.
pub(super) fn admit_product(target: &Target, data_type: DataType) -> Result<(), Error> {
    if data_type == DataType::I8 && !matches!(target.compute_capability(), (10, 0) | (10, 1) | (11, 0)) {
        return Err(Error::Unsupported {
            operation: "mosaic_gpu.tmem",
            reason: "`tcgen05.mma` with `i8` inputs requires compute capability 10.0, 10.1, or 11.0".to_owned(),
        });
    }

    Ok(())
}

/// Checks the target and the participants in an ordinary tensor memory operation.
///
/// The four computation warps need 128 threads. A single block or a cluster of two can add a matrix warp
/// and a copy warp for a total of 192 threads per block. In the cluster, the kernel must then qualify as a
/// [product stream](super::streams). A single block can also run without one. The two-block product schedules assign
/// their own roles and check the target with [`admit_target`].
///
/// # Errors
///
/// Returns [`Error::Unsupported`] if the target lacks tensor memory or the launch has an incompatible block size.
pub(super) fn admit(target: &Target, launch: Launch) -> Result<(), Error> {
    admit_target(target)?;

    if !matches!(launch.threads_per_block(), 128 | SPECIALIZED_THREADS) {
        return Err(Error::Unsupported {
            operation: "mosaic_gpu.tmem",
            reason: "`tcgen05` requires 128 or 192 threads per block".to_owned(),
        });
    }

    if launch.threads_per_block() != 128 && launch.blocks_per_cluster() > 2 {
        return Err(Error::Unsupported {
            operation: "mosaic_gpu.tmem",
            reason: "`tcgen05` requires 128 threads per block in a cluster of more than two blocks".to_owned(),
        });
    }

    Ok(())
}

/// Returns the types of the two flat shared buffers that hold the packed matrix inputs of an explicit product.
///
/// Each of the `blocks` in one program packs its own rows and columns. The left-hand side buffer holds the 128
/// or 64 rows of one block. The right-hand side buffer holds all output columns in a single block and half of them in
/// each block of a cluster. The input shapes already account for compression. A sparse left row stores `K / 2` values.
/// Packed `NVFP4` inputs use `K / 2` bytes per row and store the right matrix transposed.
///
/// # Errors
///
/// Returns [`Error::Unsupported`] if the contraction is too long for the stride field of the shared memory descriptor.
pub(super) fn requirements(inputs: [ArrayType; 2], blocks: usize) -> Result<[ArrayType; 2], Error> {
    let left = shape(&inputs[0])?;
    let right = shape(&inputs[1])?;

    // The descriptor encodes an eight-row stride in 16-byte units, i.e., one unit for every two bytes of a row. The
    // stride of 16-bit elements is therefore the contraction extent, and `F32` doubles it. Scale allocations already
    // limit the narrower formats to a smaller contraction dimension.
    let stride = if inputs[0].data_type() == DataType::F32 { left[1].saturating_mul(2) } else { left[1] };
    if stride > MAX_DESCRIPTOR_STRIDE {
        return Err(Error::Unsupported {
            operation: "mosaic_gpu.tmem",
            reason: "`tcgen05` shared memory stride exceeds the descriptor encoding".to_owned(),
        });
    }

    Ok([
        ArrayType::new_static(inputs[0].data_type(), [left[0] / blocks * left[1]]),
        ArrayType::new_static(inputs[1].data_type(), [right[0] * right[1] / blocks]),
    ])
}

/// Returns the number of physical columns for an allocation, also used for its matching release. Ordinary allocations
/// round up to a power of two of at least 32 columns. The two exclusive widths on compute capability 10.7 are exact.
pub(super) fn allocation_width(columns: usize) -> usize {
    if matches!(columns, 544 | 576) { columns } else { columns.max(32).next_power_of_two() }
}

/// Returns the number of tensor memory columns to allocate for a scale matrix with the given logical rows and scales
/// per row.
///
/// The result rounds [`scale_width`] up to a legal native allocation, i.e., a power of two of at least 32 columns.
/// The partitioned layout uses the same quota as the replicated layout because it keeps the same column stride.
///
/// # Errors
///
/// Returns [`Error::Unsupported`] if `rows` is not a multiple of 8 in `[8, 256]`, if there are no scales or if
/// the packed tiles exceed the 512 available columns.
pub(super) fn scale_columns(rows: usize, blocks: usize) -> Result<usize, Error> {
    if !(8..=256).contains(&rows) || !rows.is_multiple_of(8) {
        return Err(Error::Unsupported {
            operation: "mosaic_gpu.tmem",
            reason: "scale storage requires rows divisible by 8 in [8, 256]".to_owned(),
        });
    }

    // Each group of four scales consumes one tile for every 128 rows, including the final partial tile.
    let maximum = 4 * (512 / scale_stride(rows));
    if !(1..=maximum).contains(&blocks) {
        return Err(Error::Unsupported {
            operation: "mosaic_gpu.tmem",
            reason: format!("scale storage for {rows} rows requires between 1 and {maximum} scales per row"),
        });
    }

    Ok(allocation_width(scale_width(rows, blocks)))
}

/// Returns the shared memory descriptor fields for a packed matrix, without its address. Narrow copies use unswizzled
/// 16-byte rows. Products use a 32-byte swizzle, except for the right-hand side of a sparse product which uses 64.
///
/// The bits follow [PTX ISA 8.8] §9.7.16.4.1:
///
///   | Bits     | Field                    | Value                                                        |
///   | -------- | ------------------------ | ------------------------------------------------------------ |
///   | 0 to 13  | Start address            | Added by [`Lowering::tmem_descriptor_at`], in 16-byte units  |
///   | 16 to 29 | Leading dimension offset | Zero, because each instruction selects one atom column       |
///   | 32 to 45 | Stride                   | Eight rows of `row_bytes` bytes, in 16-byte units            |
///   | 46 to 48 | Version                  | One                                                          |
///   | 61 to 63 | Swizzle mode             | Zero for 16 bytes, six for 32 bytes or four for 64 bytes     |
///
/// [PTX ISA 8.8]: https://docs.nvidia.com/cuda/archive/12.9.1/parallel-thread-execution/index.html
pub(super) fn matrix_descriptor(row_bytes: usize, swizzle: usize) -> u64 {
    let mode = match swizzle {
        16 => 0,
        32 => 6,
        64 => 4,
        _ => unreachable!(),
    };
    ((row_bytes as u64 / 2) << 32) | (1 << 46) | (mode << 61)
}

/// Returns the number of tensor memory columns occupied by a scale matrix, before rounding its enclosing allocation.
///
/// Every group of four scales per row takes four columns for up to 128 rows and eight columns for up to 256 rows. For
/// example, 256 rows with 6 scales each occupy 16 columns.
pub(super) fn scale_width(rows: usize, blocks: usize) -> usize {
    scale_stride(rows) * blocks.div_ceil(4)
}

/// Returns the type of the flat shared buffer that stages a scale matrix in the order of the native copies.
///
/// The buffer holds one tile of 512 bytes for each started interval of 128 rows and each started group of four scales.
/// With [`ScaleCopy::Partitioned`], each block needs just one tile per group because it stages only the rows it owns.
/// With [`ScaleCopy::ColumnHalves`], each group needs one tile for each half of the rows.
///
/// # Errors
///
/// Returns [`Error::Unsupported`] if the source is not a rank-2 array of scale elements or if its shape does not
/// satisfy [`ScaleCopy::columns`].
pub(super) fn scale_requirements(source: &ArrayType, layout: ScaleCopy) -> Result<ArrayType, Error> {
    let dimensions = shape(source)?;
    if !is_scale(source.data_type()) || dimensions.len() != 2 {
        return Err(Error::Unsupported {
            operation: "mosaic_gpu.tmem",
            reason: "scale transport requires a rank-2 `f8e8m0fnu`, `f8e4m3fn` or `f8e5m3fnu` array".to_owned(),
        });
    }
    layout.columns(dimensions[0], dimensions[1])?;
    Ok(ArrayType::new_static(
        DataType::U8,
        [layout.row_tiles(dimensions[0]) * dimensions[1].div_ceil(4) * SCALE_TILE_BYTES],
    ))
}

impl<'c, 't> Lowering<'c, 't> {
    /// Allocates `columns` tensor memory columns and returns the view that covers all of them.
    ///
    /// All threads of the block must call this function because it ends with a block barrier. It records one
    /// [`SynchronizationEvent::AllocateTensorMemory`] for each of the 32 threads of warp zero, in every block, and then
    /// delegates to [`Self::tmem_allocate_columns`]. The contents start undefined.
    ///
    /// # Parameters
    ///
    ///   - `owner`: Value that identifies the allocation in synchronization events.
    ///   - `columns`: Number of 32-bit columns from [`allocation_width`]. Planning has already checked that successive
    ///     allocations in a block never grow, which the native allocator requires.
    ///   - `address_slot`: Shared 32-bit scalar through which warp zero broadcasts the address.
    pub(super) fn tmem_allocate(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        owner: ValueId,
        columns: usize,
        address_slot: KernelValue<'c, 't>,
    ) -> Result<Tmem<'c, 't>, Error> {
        for thread in 0..32 {
            self.record_synchronization(None, thread, SynchronizationEvent::AllocateTensorMemory { value: owner })?;
        }
        let base = self.tmem_allocate_columns(block, address_slot, columns)?;
        let address = append(block, llvm::inttoptr(base, self.mlir_context.llvm_pointer_type(6)?, self.location)?)?;
        Ok(Tmem {
            owner,
            address,
            first_column: 0,
            displacement: 0,
            columns,
            accumulation_type: DataType::F32,
            half_rows: false,
            input_type: None,
            scales: None,
            scale_signs: None,
        })
    }

    /// Allocates the tensor memory of an explicit allocation `operation` and returns its view in the layout that the
    /// operation selects. For a scale matrix, `scales` supplies the layout and the optional shared storage for
    /// signs. The other parameters are those of [`Self::tmem_allocate`].
    pub(super) fn tmem_allocate_explicit(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        operation: TmemOperation,
        owner: ValueId,
        columns: usize,
        address_slot: KernelValue<'c, 't>,
        scales: Option<(ScaleCopy, Option<Buffer<'c, 't>>)>,
    ) -> Result<Tmem<'c, 't>, Error> {
        let mut allocation = self.tmem_allocate(block, owner, columns, address_slot)?;
        if let TmemOperation::Allocate { rows, columns: output_columns, data_type } = operation {
            allocation.accumulation_type = data_type;
            allocation.columns = usize::from(output_columns);
            let rows_per_block = if self.pair_rank.is_some() { rows / 2 } else { rows };
            if rows_per_block == 64 {
                allocation = allocation.with_half_rows();
            }
        } else if let TmemOperation::AllocateInput { columns: elements, data_type, .. } = operation {
            allocation.input_type = Some(data_type);
            allocation.columns = usize::from(elements) * data_type.bit_width() / 32;
        } else if let TmemOperation::AllocateScales { rows, blocks, data_type } = operation {
            let (layout, signs) = scales.unwrap();
            allocation.scales = Some(([rows, blocks], data_type, layout));
            allocation = allocation.with_scale_signs(owner, signs);
        } else if let TmemOperation::AllocateSparseMetadata { contraction, .. } = operation {
            allocation.columns = usize::from(contraction / 32);
        }

        Ok(allocation)
    }

    /// A product layout assigns allocation, permit and release to the same matrix warp in each block. Ordinary
    /// allocations and the default schedules keep warp zero.
    pub(super) fn allocation_warp(&self) -> Option<Range<usize>> {
        self.warp_layout.as_ref()?.threads(WarpRole::Matrix)
    }

    /// Selects the matrix warp for an assigned layout and the first warp for an ordinary allocation.
    fn allocation_participants(&self) -> Participants {
        if self.allocation_warp().is_some() { Participants::Role(WarpRole::Matrix) } else { Participants::FirstWarp }
    }

    /// Emits `tcgen05.alloc` and returns the address of the first column to every thread.
    ///
    /// The instruction writes the native address to `address_slot`. A block barrier publishes the slot and every thread
    /// then loads it. The 32-bit address counts columns in its low 16 bits and rows in its high 16 bits. In a pair,
    /// the same warp of both blocks allocates collectively, which requires that the blocks have met before. This
    /// function does not record the lifetime of the columns, so direct callers remain responsible for it.
    /// Release the columns with [`Self::tmem_release_columns`].
    ///
    /// An allocation of more than 512 columns leaves none for other blocks and owns the permit until its release.
    pub(super) fn tmem_allocate_columns(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        address_slot: KernelValue<'c, 't>,
        columns: usize,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let pointer = self.shared_pointer(block, address_slot)?;
        let is_exclusive = columns > 512;
        self.record_pair_event(SynchronizationEvent::AllocateTensorColumns)?;
        self.with_participants(block, self.allocation_participants(), |lowering, body| {
            let group = lowering.mlir_context.nvvm_cta_group_kind_attribute(lowering.tmem_group())?;
            let exclusive = lowering.mlir_context.boolean_attribute(is_exclusive);
            let columns = lowering.integer(body, 32, columns as u64)?;
            let allocation = body.append_operation(nvvm::tcgen05_alloc(
                &[pointer, columns],
                &[],
                &[("group", group.as_ref()), ("isExclusive", exclusive.as_ref())],
                false,
                lowering.location,
            )?)?;
            lowering.last_allocation = (!is_exclusive).then_some(allocation);
            Ok(())
        })?;

        if let Some(issue) = self.prefetched_product {
            // The allocation address, operand snapshots and completion slot are disjoint. Wait for each producer's
            // copies before its proxy fence and common publication join.
            let barrier = self.shared_pointer(block, self.storage[&issue].memref())?;
            self.wait_groups(block, 0)?;
            self.record_first_thread(SynchronizationEvent::ResetCompletionBarrier)?;
            self.set_transaction_barriers(block, &[barrier])?;
        }

        self.barrier(block)?;

        let zero = self.index(block, 0)?;
        append(
            block,
            memref::load(
                address_slot,
                &[zero],
                self.mlir_context.signless_integer_type(32),
                false,
                None,
                self.location,
            )?,
        )
    }

    /// Packs the shared inputs, initializes the completion barrier and issues one asynchronous matrix product.
    ///
    /// The computation threads pack each input that is not already in place. The tensor issuer of the first block then
    /// emits the native instructions through [`Self::tmem_issue`]. This function records
    /// [`SynchronizationEvent::IssueTensorMemory`] at the issuing thread or, in a pair,
    /// [`SynchronizationEvent::IssueTensorMemoryCluster`] at thread zero of the first block. The caller must pass the
    /// returned token to [`Self::tmem_commit`] and [`Self::tmem_wait`] before it reads the destination or changes the
    /// inputs.
    ///
    /// # Parameters
    ///
    ///   - `left`: Left-hand side input, either a reference to pack or an initialized tensor memory input.
    ///   - `right`: Right-hand side input. Packed `NVFP4` inputs are transposed, so their rows are output columns.
    ///   - `destination`: Accumulator that receives the product. Its width is the number of output columns, or half of
    ///     them if each block owns 64 rows.
    ///   - `owner`: Completion token that identifies the product in synchronization events.
    ///   - `barrier_slot`: Shared 64-bit scalar that stores the completion barrier.
    ///   - `transport`: Shared buffers of the inputs and the copies that can fill them without packing.
    ///   - `accumulate`: Whether to add the product to the destination instead of replacing its contents.
    ///   - `scales`: Left-hand side and right-hand side scales of a block-scaled product and the shape of the latter,
    ///     whose second extent is the number of scales along the contraction. The signs of the left-hand side scales
    ///     have no effect on a tensor memory input.
    ///   - `metadata`: The published selectors for a sparse left matrix.
    ///   - `is_joint`: Whether the next product issues this one together with its own, so that this function only packs
    ///     the inputs. The caller must then neither commit the returned token nor wait for it. Both products must have
    ///     the same shape and destination ([PTX ISA 9.5] §9.7.18.6.4.1).
    ///
    /// [PTX ISA 9.5]: https://docs.nvidia.com/cuda/parallel-thread-execution/#tcgen05-memory-consistency-model-canonical-sync-patterns-pipelined-same-thread
    #[allow(clippy::too_many_arguments)]
    pub(super) fn tmem_mma(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        left: &Lowered<'c, 't>,
        right: &Reference<'c, 't>,
        destination: &Tmem<'c, 't>,
        owner: ValueId,
        barrier_slot: KernelValue<'c, 't>,
        transport: Transport,
        accumulate: Accumulate<'c, 't>,
        scales: Option<(&[Tmem<'c, 't>; 2], [usize; 2])>,
        metadata: Option<&Tmem<'c, 't>>,
        is_joint: bool,
    ) -> Result<TmemToken<'c, 't>, Error> {
        let Transport { instruction, packed_left, mut tile, transfers, cells } = transport;
        let data_type = right.buffer.r#type.data_type();
        let packed = data_type == DataType::U8;
        let element_bytes = data_type.bit_width() / 8;
        let contraction = tile.map_or(right.shape[usize::from(packed)], TileLayout::contraction);

        // A sparse left-hand side input stores only the retained half of each row.
        let left_width = if metadata.is_some() { contraction / 2 } else { contraction };

        // Only `F8E4M3FN` scales have signs.
        let signs = [0, 1].map(|index| scales.and_then(|(scales, _)| scales[index].scale_signs()));

        // Partition the left-hand side input by row and the right-hand side input by column. The right-hand side input
        // of a packed `NVFP4` product is transposed, so its output columns are on axis zero.
        let right_axis = usize::from(!packed);
        let left_base = if cells {
            tile = Some(TileLayout::cells(right.buffer.owner, contraction));
            let fields = (1 << 46) | (8 << 32) | (128 << 16);
            let descriptor = self.mma_descriptor(block, left.reference().buffer.memref(), fields)?;
            ProductInput::Shared { descriptor, rows: 128 }
        } else if let Some([rows, columns]) = transfers {
            let [first, second, ..] = self.instruction_scratch[&instruction][..] else { unreachable!() };
            let left = self.partition_matrix(block, left.reference(), 0, rows)?;
            let right = self.partition_matrix(block, right, 1, columns)?;

            // The transfer finishes and retires its barrier before the product initializes the same slot.
            let barrier = self.shared_pointer(block, barrier_slot)?;
            let first_pointer = self.shared_pointer(block, first)?;
            let second_pointer = self.shared_pointer(block, second)?;
            let copies = [(rows, &left, first_pointer), (columns, &right, second_pointer)];
            self.stage_matrices(block, &copies, barrier)?;

            let [height, width] = columns.shape();
            tile = Some(TileLayout::swizzled_matrix(columns.input(), height, width, true, data_type));
            let rows = rows.shape()[0];
            let descriptor = self.mma_descriptor(block, first, swizzled_descriptor(rows, 1, false, 128))?;
            ProductInput::Swizzled { descriptor, rows, transpose: false, swizzle: 128, groups: 1 }
        } else if let Lowered::Tmem(input) = left {
            if let Some(metadata) = metadata {
                ProductInput::Sparse {
                    values: input.address,
                    tensor: true,
                    metadata: metadata.address,
                    metadata_columns: metadata.columns,
                }
            } else {
                ProductInput::Tensor(input.address)
            }
        } else {
            let buffer = self.instruction_scratch[&instruction][packed_left.unwrap_or(0)];
            if packed_left.is_none() {
                let event = SynchronizationEvent::PackTensorInput { token: owner, buffer: (instruction, 0) };
                self.tmem_issue_event(event)?;
                self.tmem_pack(block, left.reference(), buffer, 0, 32, signs[0])?;
            }
            let descriptor = self.tmem_descriptor(block, buffer, left_width * element_bytes, 32)?;
            if let Some(metadata) = metadata {
                ProductInput::Sparse {
                    values: descriptor,
                    tensor: false,
                    metadata: metadata.address,
                    metadata_columns: metadata.columns,
                }
            } else {
                ProductInput::Shared { descriptor, rows: if destination.half_rows { 64 } else { 128 } }
            }
        };

        let right_base = if let Some(layout) = tile {
            let buffer =
                if transfers.is_some() { self.instruction_scratch[&instruction][1] } else { right.buffer.memref() };
            self.mma_descriptor(block, buffer, layout.descriptor())?
        } else {
            let buffers = &self.instruction_scratch[&instruction];
            let (position, buffer) = (buffers.len() - 1, *buffers.last().unwrap());
            let swizzle = if metadata.is_some() { 64 } else { 32 };
            let event = SynchronizationEvent::PackTensorInput { token: owner, buffer: (instruction, position) };
            self.tmem_issue_event(event)?;
            self.tmem_pack(block, right, buffer, right_axis, swizzle, signs[1])?;
            self.tmem_descriptor(block, buffer, contraction * element_bytes, swizzle)?
        };

        // The two types differ only in mixed FP8 products.
        let left_type = match left {
            Lowered::Tmem(input) => input.input_type.unwrap_or(data_type),
            _ => left.reference().buffer.r#type.data_type(),
        };

        // Both products share the cell geometry and the allocation join. Fence once after that join, before the two
        // independent descriptors are used by the issuer.
        let initialize = if self.prefetched_product == Some(owner) {
            assert!(cells && is_joint && self.copy_groups.is_empty());
            self.prefetched_product = None;
            self.tmem_fence(block, Tcgen05FenceKind::After)?;
            false
        } else {
            // A cell pair published both products during allocation. Ordinary joint products initialize and publish
            // the barrier when the second pack finishes.
            !cells && !is_joint
        };

        let barrier = if initialize {
            self.tmem_issue_barrier(block, barrier_slot)?
        } else {
            self.shared_pointer(block, barrier_slot)?
        };

        let product = (left_base, right_base, accumulate);
        let products = if is_joint {
            self.packed_product = Some(product);
            Vec::new()
        } else {
            self.packed_product.take().into_iter().chain([product]).collect()
        };

        // A cluster with 64 rows per block computes all columns with one instruction, which gives a half to each warp
        // pair. In a single block, an instruction with 64 rows fills only the first 16 rows of every warp. A second one
        // computes the other half of the columns in the remaining rows. With 128 rows, a second instruction computes
        // the last 256 of 512 columns. The high half of an address counts rows and the low half counts columns.
        let (parts, columns, stride) = match (destination.half_rows, self.pair_rank) {
            (true, None) => (2, destination.columns, 16 << 16),
            (true, Some(_)) => (1, 2 * destination.columns, 0),
            (false, _) => {
                let columns = destination.columns.min(PRODUCT_WIDTH);
                (destination.columns / columns, columns, columns)
            }
        };

        // A product can read what the previous one of the same thread and shape wrote without waiting for it.
        self.with_participants(block, Participants::TensorIssuer, |lowering, body| {
            let issues = products.iter().flat_map(|&product| (0..parts).map(move |part| (part, product)));
            for (part, (left_base, mut right_base, accumulate)) in issues {
                let (mut address, mut tile) = (destination.address, tile);
                if part > 0 {
                    address = lowering.tmem_offset(body, address, part * stride)?;
                    if let Some(layout) = tile {
                        tile = Some(layout.with_column_offset(part * columns));
                    } else {
                        // Descriptor offsets count units of 16 bytes.
                        let offset = part * columns * contraction * element_bytes / 16;
                        let offset = lowering.integer(body, 64, offset as u64)?;
                        right_base = append(body, arith::addi(right_base, offset, lowering.location)?)?;
                    }
                }

                lowering.tmem_issue(
                    body,
                    left_base,
                    right_base,
                    address,
                    tile,
                    [left_type, data_type],
                    destination.accumulation_type,
                    contraction,
                    columns,
                    accumulate,
                    scales.map(|([left, right], shape)| {
                        // Allocations of compiler-managed scales carry no description, but only one of their two
                        // possible types has signs.
                        let managed = if signs[1].is_some() { DataType::F8E4M3FN } else { DataType::F8E8M0FNU };
                        let (data_type, layout) = left
                            .scales
                            .map_or((managed, ScaleCopy::Replicated), |(_, data_type, layout)| (data_type, layout));
                        ProductScales::new([left.address, right.address], data_type, layout, shape)
                    }),
                )?;
            }

            Ok(())
        })?;

        // A tensor memory input packs several elements per column, so its logical columns outnumber the physical ones.
        let left_slice = |rank: Option<usize>| {
            if let Lowered::Tmem(input) = left {
                let rows = ArraySliceAxis::new(rank.unwrap_or(0) * 128, 128, 1);
                let first = input.first_column * 4 / element_bytes;
                let width = left_width + input.displacement * 4 / element_bytes;
                let columns = ArraySliceAxis::new(first, width, 1);
                (input.owner, ArrayReferenceTransform::Slice { axes: vec![rows, columns] })
            } else {
                input_slice(left.reference(), 0, rank)
            }
        };

        // The first product of a joint pair counts as issued from here on, which reserves its packed inputs.
        self.record_tmem_product(
            owner,
            destination,
            left_slice,
            |rank| input_slice(right, right_axis, rank),
            // Kernel verification has already checked the initialization that a runtime choice needs.
            matches!(accumulate, Accumulate::Constant(true)),
            scales.map(|(scales, _)| scales.each_ref().map(|input| input.owner)),
            metadata.map(|input| input.owner),
        )?;

        Ok(TmemToken { owner, barrier })
    }

    /// Returns the part of the window `source` that the calling block transfers for a product. A pair of blocks
    /// divides the window along `axis` into consecutive tiles with the shape of `matrix`. A single block transfers
    /// the whole window.
    pub(super) fn partition_matrix(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        source: &Reference<'c, 't>,
        axis: usize,
        matrix: MatrixCopy,
    ) -> Result<Reference<'c, 't>, Error> {
        let mut window = source.clone();
        if let Some(rank) = self.pair_rank {
            let stride = self.index(block, matrix.shape()[axis] * window.strides[axis])?;
            let offset = append(block, arith::muli(rank, stride, self.location)?)?;
            window.offset = append(block, arith::addi(window.offset, offset, self.location)?)?;
        }
        Ok(window)
    }

    /// Records the issue of an explicit product for the synchronization checks. In a pair, only the first block
    /// issues the product, but the event covers the inputs of both blocks.
    ///
    /// # Parameters
    ///
    ///   - `token`: Completion token of the product.
    ///   - `destination`: Allocation that receives the product.
    ///   - `left`: Returns the storage and selection of the left-hand side input that the given block of the pair
    ///     supplies, or of the whole input without a rank.
    ///   - `right`: Returns the same for the right-hand side input.
    ///   - `accumulate`: Whether the product adds to the destination.
    ///   - `scales`: Allocations of the scales of a block-scaled product.
    ///   - `metadata`: Allocation of the selectors of a sparse product.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn record_tmem_product(
        &mut self,
        token: ValueId,
        destination: &Tmem<'c, 't>,
        left: impl Fn(Option<usize>) -> (ValueId, ArrayReferenceTransform),
        right: impl Fn(Option<usize>) -> (ValueId, ArrayReferenceTransform),
        accumulate: bool,
        scales: Option<[ValueId; 2]>,
        metadata: Option<ValueId>,
    ) -> Result<(), Error> {
        if self.pair_rank.is_some() {
            let left = [0, 1].map(|rank| left(Some(rank)));
            let right = [0, 1].map(|rank| right(Some(rank)));
            return self.record_synchronization(
                Some(0),
                0,
                SynchronizationEvent::IssueTensorMemoryCluster {
                    token,
                    destination: destination.owner,
                    left,
                    right,
                    accumulate,
                    scales,
                    metadata,
                },
            );
        }

        self.tmem_issue_event(SynchronizationEvent::IssueTensorMemory {
            token,
            destination: destination.owner,
            left: left(None),
            right: right(None),
            accumulate,
            scales,
            metadata,
        })
    }

    /// Packs an invariant left-hand side window of 16-bit elements into `transport` and returns its descriptor.
    ///
    /// The computation threads write the packed matrix. A pipeline calls this function before it publishes its shared
    /// stores and initializes its barriers, so this function emits no barrier of its own. The window has one or more
    /// complete rows of `columns` elements per physical row.
    pub(super) fn tmem_product_input(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        window: &Reference<'c, 't>,
        transport: KernelValue<'c, 't>,
        columns: usize,
    ) -> Result<KernelValue<'c, 't>, Error> {
        self.tmem_pack_matrix(block, window, transport, 0, 32, None, columns)?;
        self.mma_descriptor(block, transport, matrix_descriptor(columns * 2, 32))
    }

    /// Describes a 128-row left-hand side input of 16-bit elements that is already packed with the 32-byte swizzle.
    ///
    /// `address` is the 32-bit byte address of the matrix in shared memory and `contraction` is its number of elements
    /// per row. This function only computes a descriptor and does not access the matrix.
    pub(super) fn tmem_packed_input(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        address: KernelValue<'c, 't>,
        contraction: usize,
    ) -> Result<ProductInput<'c, 't>, Error> {
        let descriptor = self.tmem_descriptor_at(block, address, matrix_descriptor(contraction * 2, 32))?;
        Ok(ProductInput::Shared { descriptor, rows: 128 })
    }

    /// Describes a 128-row left-hand side input that a TMA copy left in 128-byte swizzled groups, without repacking it.
    ///
    /// The contraction varies fastest and each group holds 64 columns of a 16-bit type. `address` is the 32-bit byte
    /// address of the tile in shared memory. This function only computes a descriptor and does not access the tile.
    pub(super) fn tmem_swizzled_input(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        address: KernelValue<'c, 't>,
        layout: TileLayout,
    ) -> Result<ProductInput<'c, 't>, Error> {
        debug_assert!(layout.swizzled() && !layout.contiguous_columns());
        let descriptor = self.tmem_descriptor_at(block, address, layout.descriptor())?;
        Ok(ProductInput::Swizzled { descriptor, rows: 128, transpose: false, swizzle: 128, groups: 1 })
    }

    /// Issues one product in a single block and waits for it to complete.
    ///
    /// All threads of the block join the surrounding block barriers. Thread zero issues the product, commits it to
    /// `barrier` and waits for the parity in `phase`. After the emitted code, every thread of the block can load the
    /// destination and the block can reuse either input. Each completed product advances the barrier to the opposite
    /// parity, so the caller must alternate `phase` between calls. This function records no synchronization events.
    ///
    /// The whole-product schedule of the dual products runs different products in the two blocks of a cluster. It
    /// clears the cluster rank first, so the barriers here join only the calling block.
    ///
    /// # Parameters
    ///
    ///   - `left`: Left-hand side input of 128 rows.
    ///   - `right`: Byte address of the right-hand side tile in shared memory.
    ///   - `destination`: Address of the first accumulator column in tensor memory.
    ///   - `layout`: Native layout of the right-hand side tile, which also determines the contraction.
    ///   - `columns`: Number of output columns.
    ///   - `data_type`: Element type of both inputs.
    ///   - `accumulate`: Whether to add the product to the destination instead of replacing its contents.
    ///   - `barrier`: Pointer to the completion barrier, initialized for one arrival.
    ///   - `phase`: Parity of the barrier phase that this product completes, either zero or one.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn tmem_local_product(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        left: ProductInput<'c, 't>,
        right: KernelValue<'c, 't>,
        destination: KernelValue<'c, 't>,
        layout: TileLayout,
        columns: usize,
        data_type: DataType,
        accumulate: bool,
        barrier: KernelValue<'c, 't>,
        phase: KernelValue<'c, 't>,
    ) -> Result<(), Error> {
        debug_assert!(self.pair_rank.is_none());

        // Order all writers of shared inputs and readers of recycled tensor memory columns with the issuer. Only this
        // block participates, even when another block in the cluster runs a different product.
        self.fence_async_shared(block)?;
        self.tmem_fence(block, Tcgen05FenceKind::Before)?;
        block.append_operation(gpu::barrier(None, self.location)?)?;

        self.with_participants(block, Participants::FirstThread, |lowering, body| {
            lowering.tmem_fence(body, Tcgen05FenceKind::After)?;
            lowering.tmem_product(body, left, right, destination, layout, columns, [data_type; 2], accumulate)?;
            lowering.commit_product(body, barrier)?;
            lowering.await_transfer(body, barrier, phase)?;
            lowering.tmem_fence(body, Tcgen05FenceKind::Before)
        })?;

        block.append_operation(gpu::barrier(None, self.location)?)?;
        self.tmem_fence(block, Tcgen05FenceKind::After)
    }

    /// Retires the completion barrier of [`Self::tmem_local_product`] after the final product, including after a loop
    /// with zero iterations.
    ///
    /// Thread zero emits `mbarrier.inval` and a block barrier then lets the block reuse the shared slot.
    pub(super) fn tmem_finish_products(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        barrier: KernelValue<'c, 't>,
    ) -> Result<(), Error> {
        self.with_participants(block, Participants::FirstThread, |lowering, body| {
            body.append_operation(nvvm::mbarrier_inval(&[barrier], &[], &[], false, lowering.location)?)?;
            Ok(())
        })?;
        block.append_operation(gpu::barrier(None, self.location)?)?;
        Ok(())
    }

    /// Returns a copy of a 32-bit shared address that LLVM cannot see through.
    ///
    /// LLVM otherwise hoists a pair of 64-bit descriptors per instruction out of the loop, spilling them across
    /// products. The copy is an inline `mov.b32` marked as having side effects. It keeps just the shared address live
    /// until the product can issue. The caller builds its descriptors from the returned value.
    pub(super) fn product_address(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        value: KernelValue<'c, 't>,
    ) -> Result<KernelValue<'c, 't>, Error> {
        self.inline_assembly(block, "mov.b32 $0, $1;", "=r,r", &[value], value.r#type()?)
    }

    /// Issues a 128-row split product on behalf of both blocks of a pair.
    ///
    /// Only the elected thread of the first block may execute the emitted code. Each block supplies 64 rows of the
    /// left-hand side input and half the columns of the right-hand side input, at the same shared memory offsets. The
    /// module documentation shows how the result is distributed among the warps. The caller must first wait for both
    /// inputs in both blocks and commit with [`Self::commit_split_product`] after all issues. This function
    /// records no synchronization events.
    ///
    /// # Parameters
    ///
    ///   - `left`: Byte address of the left-hand side tile in shared memory.
    ///   - `right`: Address and swizzled layout of the right-hand side panel. Its layout determines the contraction.
    ///   - `destination`: Address of the first accumulator column in tensor memory.
    ///   - `columns`: Number of output columns across both warp pairs. Each block uses half as many tensor memory
    ///     columns.
    ///   - `data_types`: Element types of the left-hand side and right-hand side inputs, which must have equal widths.
    ///   - `accumulate`: Whether to add the product to the destination instead of replacing its contents.
    ///   - `transpose_left`: Whether consecutive elements of the left-hand side tile belong to consecutive output rows.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn issue_split_product(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        left: KernelValue<'c, 't>,
        right: MatrixInput<KernelValue<'c, 't>>,
        destination: KernelValue<'c, 't>,
        columns: usize,
        data_types: [DataType; 2],
        accumulate: bool,
        transpose_left: bool,
    ) -> Result<(), Error> {
        let layout = right.layout();
        debug_assert!(self.pair_rank.is_some() && layout.swizzled());

        let left = self.product_address(block, left)?;
        let right = self.product_address(block, right.data())?;

        // The projections read full transfer groups. Both orientations of the update read 64-column quadrants that the
        // computation warps published, including the transposed input from the peer block.
        let rows = if transpose_left { layout.contraction() } else { 64 };
        let width = if layout.contiguous_columns() { 64 } else { layout.contraction() };
        let swizzle = panel_columns(data_types[0], width) * (data_types[0].bit_width() / 8);
        let descriptor = self.tmem_descriptor_at(block, left, swizzled_descriptor(rows, 1, transpose_left, swizzle))?;
        let input = ProductInput::Swizzled { descriptor, rows: 64, transpose: transpose_left, swizzle, groups: 1 };
        self.tmem_product(block, input, right, destination, layout, columns, data_types, accumulate)
    }

    /// Issues a `[256, 128]` product of two `BF16` inputs on behalf of both blocks of a pair. As for
    /// [`Self::issue_split_product`], only the elected thread of the first block issues and commits the product.
    ///
    /// A projection reads 128 rows of `left` in shared memory per block and replaces `destination` in tensor memory.
    /// An update reads those rows from 64 packed tensor memory columns instead. Its accumulation predicate controls
    /// only the first contraction slice. A projection always replaces the previous result. In both
    /// cases the shared tile `right` supplies 64 output columns per block.
    pub(super) fn issue_wide_product(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        left: KernelValue<'c, 't>,
        right: MatrixInput<KernelValue<'c, 't>>,
        destination: KernelValue<'c, 't>,
        update: Option<Accumulate<'c, 't>>,
    ) -> Result<(), Error> {
        let layout = right.layout();
        debug_assert!(self.pair_rank.is_some() && layout.swizzled() && layout.contraction() == 128);
        debug_assert_eq!(layout.contiguous_columns(), update.is_some());

        let left = if update.is_some() {
            ProductInput::Tensor(self.tmem_address(block, left, 0)?)
        } else {
            // Both inputs use the same descriptor. Only the advance to the next group of 64 columns differs.
            let address = self.product_address(block, left)?;
            self.tmem_swizzled_input(block, address, layout)?
        };
        let right = self.product_address(block, right.data())?;
        self.tmem_product(
            block,
            left,
            right,
            destination,
            layout,
            128,
            [DataType::BF16; 2],
            update.unwrap_or(Accumulate::Constant(false)),
        )
    }

    /// Adds the product of two tiles that TMA copies left in swizzled shared memory to `destination`.
    ///
    /// In a pair, only the elected thread of the first block may execute the emitted code. Each block then supplies
    /// its part of both inputs at the same shared memory offsets. The caller must first wait for both copies and commit
    /// afterwards. This function records no synchronization events.
    ///
    /// # Parameters
    ///
    ///   - `transfers`: Copies that wrote the left-hand side and right-hand side tiles.
    ///   - `addresses`: 32-bit byte addresses of the two tiles in shared memory.
    ///   - `destination`: Allocation that holds the sum.
    ///   - `accumulate`: Whether to add the product to the sum instead of starting a new one.
    pub(super) fn tmem_accumulate_tiles(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        transfers: [MatrixCopy; 2],
        addresses: [KernelValue<'c, 't>; 2],
        destination: &Tmem<'c, 't>,
        accumulate: Accumulate<'c, 't>,
    ) -> Result<(), Error> {
        let [rows, columns] = transfers;
        let [height, width] = columns.shape();
        let data_type = columns.data_type();
        let mut layout = TileLayout::swizzled_matrix(columns.input(), height, width, true, data_type);
        if let TmaWindow::Interleaved(_) = columns.window() {
            layout = layout.with_interleaved_groups(width, data_type);
        }

        let mut groups = 1;
        if let TmaWindow::Interleaved([_, depth]) = rows.window() {
            groups = depth / panel_columns(rows.data_type(), depth);
        }
        let fields = [swizzled_descriptor(rows.shape()[0], groups, false, 128), layout.descriptor()];

        let mut descriptors = Vec::with_capacity(2);
        for (address, fields) in addresses.into_iter().zip(fields) {
            let address = self.product_address(block, address)?;
            descriptors.push(self.tmem_descriptor_at(block, address, fields)?);
        }

        let left = ProductInput::Swizzled {
            descriptor: descriptors[0],
            rows: rows.shape()[0],
            transpose: false,
            swizzle: 128,
            groups,
        };

        for start in (0..destination.columns).step_by(PRODUCT_WIDTH) {
            let address =
                if start == 0 { destination.address } else { self.tmem_offset(block, destination.address, start)? };
            self.tmem_issue(
                block,
                left,
                descriptors[1],
                address,
                Some(layout.with_column_offset(start)),
                [data_type; 2],
                destination.accumulation_type,
                height,
                destination.columns.min(PRODUCT_WIDTH),
                accumulate,
                None,
            )?;
        }

        Ok(())
    }

    /// Commits all earlier cluster operations of the calling thread to a completion barrier.
    ///
    /// Emits `tcgen05.commit` with `cta_group::2` and a multicast mask. When the operations finish, the hardware
    /// arrives once on the barrier at the same shared memory offset in each selected block. Only the thread that issued
    /// the operations may execute the emitted code.
    ///
    /// # Parameters
    ///
    ///   - `barrier`: Pointer to the completion barrier in the shared memory of the calling block.
    ///   - `mask`: Blocks to signal in the pair. `0b11` signals both blocks and `0b01` only the first.
    pub(super) fn commit_split_product(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        barrier: KernelValue<'c, 't>,
        mask: u16,
    ) -> Result<(), Error> {
        debug_assert!(self.pair_rank.is_some());
        let group = self.mlir_context.nvvm_cta_group_kind_attribute(CtaGroupKind::Cta2)?;
        let mask = self.pair_mask(block, mask)?;

        block.append_operation(nvvm::tcgen05_commit(
            &[barrier, mask],
            &[],
            &[("group", group.as_ref())],
            false,
            self.location,
        )?)?;
        Ok(())
    }

    /// Issues an unscaled product whose right-hand side input stays in its shared tile.
    ///
    /// The caller must already have selected the issuing thread. The pipeline owns the completion signal and the
    /// lifetime of each slice, so this function emits neither fences nor a commit and records no synchronization
    /// events. Tensor memory addresses are in columns and the shared tile address is in bytes. `columns` is the number
    /// of output columns and `data_types` holds the element types of the left-hand side and right-hand side inputs.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn tmem_product(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        left: ProductInput<'c, 't>,
        right: KernelValue<'c, 't>,
        destination: KernelValue<'c, 't>,
        layout: TileLayout,
        columns: usize,
        data_types: [DataType; 2],
        accumulate: impl Into<Accumulate<'c, 't>>,
    ) -> Result<(), Error> {
        let pointer = self.mlir_context.llvm_pointer_type(6)?;
        let destination = append(block, llvm::inttoptr(destination, pointer, self.location)?)?;
        let right = self.tmem_descriptor_at(block, right, layout.descriptor())?;
        self.tmem_issue(
            block,
            left,
            right,
            destination,
            Some(layout),
            data_types,
            DataType::F32,
            layout.contraction(),
            columns,
            accumulate.into(),
            None,
        )
    }

    /// Emits one native matrix instruction for each 32-byte group along the contracting axis.
    ///
    /// The caller must already have selected the issuing thread, ordered the writers of both inputs before the issue
    /// and arranged to commit afterward. Every instruction after the first accumulates into the destination, so the
    /// whole sequence computes one product. The instructions depend on the inputs:
    ///
    ///   | Inputs                                     | Intrinsic                                                   |
    ///   | ------------------------------------------ | ----------------------------------------------------------- |
    ///   | Unscaled                                   | `llvm.nvvm.tcgen05.mma.shared`                              |
    ///   | Sparse                                     | `llvm.nvvm.tcgen05.mma.sp.shared`                           |
    ///   | Block-scaled `FP8`                         | `llvm.nvvm.tcgen05.mma.shared.mxf8f6f4.block_scale.block32` |
    ///   | Block-scaled `E2M1`, 16 elements per scale | `llvm.nvvm.tcgen05.mma.shared.mxf4nvf4.block_scale.block16` |
    ///   | Block-scaled `E2M1`, 32 elements per scale | `llvm.nvvm.tcgen05.mma.shared.mxf4nvf4.block_scale.block32` |
    ///
    /// The names contain `tensor` instead of `shared` if the left-hand side input resides in tensor memory. The
    /// block-scaled sparse forms contain `sp.shared` and keep the other suffixes. The number at the end then counts
    /// the retained elements per scale, half of the logical ones.
    ///
    /// # Parameters
    ///
    ///   - `left`: Location of the left-hand side input, which also determines the rows contributed by each block.
    ///   - `right_base`: 64-bit descriptor of the right-hand side input in shared memory.
    ///   - `destination`: Pointer to the first accumulator column in tensor memory.
    ///   - `tile`: Native layout of the right-hand side input, or `None` for [`Self::tmem_pack`].
    ///   - `data_types`: Element types of the two inputs. `U8` represents two packed `E2M1` elements.
    ///   - `accumulation_type`: Element type of the accumulator. Block-scaled products require `F32`.
    ///   - `contraction`: Number of input entries along the contraction, counting a packed pair as one entry.
    ///   - `columns`: Number of output columns across both warp pairs.
    ///   - `accumulate`: Whether the first instruction also adds to the destination instead of replacing its contents.
    ///   - `scales`: Scales of a block-scaled product.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn tmem_issue(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        left: ProductInput<'c, 't>,
        right_base: KernelValue<'c, 't>,
        destination: KernelValue<'c, 't>,
        tile: Option<TileLayout>,
        data_types: [DataType; 2],
        accumulation_type: DataType,
        contraction: usize,
        columns: usize,
        accumulate: Accumulate<'c, 't>,
        scales: Option<ProductScales<'c, 't>>,
    ) -> Result<(), Error> {
        self.tmem_issue_range(
            block,
            left,
            right_base,
            destination,
            tile,
            data_types,
            accumulation_type,
            contraction,
            columns,
            accumulate,
            scales,
            None,
        )
    }

    /// Issues a disjoint part of the product. A range counts native contraction instructions. Only the instruction at
    /// the true start of the contraction can replace the destination.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn tmem_issue_range(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        left: ProductInput<'c, 't>,
        right_base: KernelValue<'c, 't>,
        destination: KernelValue<'c, 't>,
        tile: Option<TileLayout>,
        data_types: [DataType; 2],
        accumulation_type: DataType,
        contraction: usize,
        columns: usize,
        accumulate: Accumulate<'c, 't>,
        scales: Option<ProductScales<'c, 't>>,
        issued: Option<Range<usize>>,
    ) -> Result<(), Error> {
        debug_assert_eq!(data_types[0].bit_width(), data_types[1].bit_width());
        let packed = data_types[0] == DataType::U8;
        let element_bytes = data_types[0].bit_width() / 8;
        let split_products = self.pair_rank.is_some();
        let sparse = matches!(left, ProductInput::Sparse { .. });
        let (local_rows, transpose_left) = match left {
            ProductInput::Shared { rows, .. } => (rows, false),
            ProductInput::Swizzled { rows, transpose, .. } => (rows, transpose),
            ProductInput::Split { rows, .. } => (rows, false),
            ProductInput::Tensor(_) | ProductInput::Sparse { .. } => (128, false),
        };
        let rows = if split_products { local_rows * 2 } else { local_rows };

        // The instruction descriptor follows PTX ISA 9.5 §9.7.18.4.2. All forms encode N in units of 8 from bit 17 and
        // the input formats from bits 7 and 10. The ordinary form encodes M in units of 16 from bit 24. Scaled forms
        // encode it in units of 128 from bit 27, which gives the same bits because M is 128 or 256.
        //
        // In the ordinary form, bits 4 and 5 select the accumulator type and bits 15 and 16 transpose the left-hand
        // side and right-hand side inputs. Bit 3 stays zero, so `I32` sums wrap instead of saturating. A format of one
        // selects `BF16` over `F16`, `F8E5M2` over `F8E4M3FN` or signed over unsigned 8-bit integers. For packed inputs
        // it selects `E2M1`. A format of two selects `TF32`. In scaled products bits 23 and 24 select the scale
        // format. Bit 26 selects a row per lane for the left-hand side scales. Bits 4 and 29 hold the right-hand
        // side and left-hand side scale indices within a group of four.
        let [left_format, right_format] = data_types.map(|format| match format {
            DataType::F32 => 2,
            DataType::I8 | DataType::U8 | DataType::BF16 | DataType::F8E5M2 => 1,
            _ => 0,
        });
        let formats = (left_format << 7) | (right_format << 10);
        let formats = if let Some(scales) = scales {
            let format = match scales.data_type {
                DataType::F8E4M3FN => 0,
                DataType::F8E8M0FNU => 1,
                DataType::F8E5M3FNU => 2,
                _ => unreachable!(),
            };
            formats | (format << 23) | (u64::from(matches!(scales.left_layout, ScaleCopy::RowLanes)) << 26)
        } else {
            let accumulator = match accumulation_type {
                DataType::F16 => 0,
                DataType::F32 => 1,
                DataType::I32 => 2,
                _ => unreachable!(),
            };
            let transpose_right = u64::from(tile.is_some_and(TileLayout::contiguous_columns));
            formats | (accumulator << 4) | (u64::from(transpose_left) << 15) | (transpose_right << 16)
        };
        let descriptor = formats | ((columns as u64 / 8) << 17) | ((rows as u64 / 16) << 24);

        let step = if sparse { 64 / element_bytes } else { 32 / element_bytes };
        let groups = contraction / step;
        let scales_per_step = scales.map_or(0, |scales| scales.blocks / groups);
        let metadata_per_step = match left {
            ProductInput::Sparse { metadata_columns, .. } => metadata_columns / groups,
            ProductInput::Shared { .. }
            | ProductInput::Swizzled { .. }
            | ProductInput::Tensor(_)
            | ProductInput::Split { .. } => 0,
        };
        let issued = issued.unwrap_or(0..groups);
        if issued.is_empty() || issued.end > groups {
            return Err(Error::Invalid { message: "the matrix fragment exceeds the contraction".into() });
        }
        for group in issued {
            // Scales reside in groups of four per row. An `MXFP8` instruction consumes one of them, so four
            // instructions share a group. An instruction with packed inputs consumes a whole group or, with 32 elements
            // per scale, the first or second half of it.
            let first_scale = group * scales_per_step;
            let scale_index = first_scale as u64 % 4;

            // Bit two enables sparsity. Bit zero selects a column within a pair for 16-bit inputs. A packed
            // product with four columns per issue uses individual selectors, which require bit 12.
            let metadata_column = group * metadata_per_step;
            let selector = (u64::from(sparse) << 2)
                | (metadata_column as u64 % 2)
                | (u64::from(packed && metadata_per_step == 4) << 12);
            let descriptor =
                self.integer(block, 32, descriptor | selector | (scale_index << 4) | (scale_index << 29))?;

            // Each issue consumes 32 bytes per row of the left matrix. A sparse issue therefore reads 64 bytes per
            // column of the dense right matrix. Eight such columns occupy 32 units of 16 bytes. A tile with its own
            // layout supplies the stride instead.
            let stride = if sparse { 32 } else { 16 };
            let offset = tile.map_or(group * stride, |layout| layout.offset(group, element_bytes));
            let offset = self.integer(block, 64, offset as u64)?;
            let right_input = append(block, arith::addi(right_base, offset, self.location)?)?;

            // A shared suffix restarts at its own base. The right-hand side input and the accumulator continue across
            // the split.
            let (left_input, tensor_left) = match left {
                ProductInput::Split { shared, columns, .. } if group * 8 >= columns => {
                    let offset = self.integer(block, 64, ((group - columns / 8) * 16) as u64)?;
                    (append(block, arith::addi(shared, offset, self.location)?)?, false)
                }
                ProductInput::Tensor(tensor)
                | ProductInput::Split { tensor, .. }
                | ProductInput::Sparse { values: tensor, tensor: true, .. } => {
                    (self.tmem_offset(block, tensor, group * 8)?, true)
                }
                ProductInput::Shared { descriptor, .. } | ProductInput::Sparse { values: descriptor, .. } => {
                    let offset =
                        if sparse || tile.is_some() { self.integer(block, 64, (group * 16) as u64)? } else { offset };
                    (append(block, arith::addi(descriptor, offset, self.location)?)?, false)
                }
                ProductInput::Swizzled { descriptor, rows, transpose, swizzle, groups } => {
                    let offset = swizzled_offset(rows, groups, transpose, swizzle, element_bytes, group);
                    let offset = self.integer(block, 64, offset as u64)?;
                    (append(block, arith::addi(descriptor, offset, self.location)?)?, false)
                }
            };
            let enabled = match accumulate {
                Accumulate::Runtime(condition) if group == 0 => condition,
                Accumulate::Runtime(_) => self.integer(block, 1, 1)?,
                Accumulate::Constant(accumulate) => self.integer(block, 1, u64::from(accumulate || group != 0))?,
            };

            // The pinned Mosaic deserializer cannot reconstruct the NVVM MMA enum attributes. Use the corresponding
            // LLVM intrinsics with an explicit number of blocks and discard both operand collectors.
            let mut arguments = vec![destination, left_input, right_input, descriptor, enabled];
            if let ProductInput::Sparse { metadata, .. } = left {
                arguments.push(self.tmem_offset(block, metadata, metadata_column / 2 * 2)?);
            }
            let format = if let Some(scales) = scales {
                let scale_group = first_scale / 4;
                let left_offset = scale_group * scales.left_layout.stride(rows);
                let left_scale = self.tmem_offset(block, scales.addresses[0], left_offset)?;

                // When a block owns 64 rows, each warp pair holds only the right-hand side scales of its half of the
                // columns.
                let halved = split_products && local_rows == 64;
                let right_rows = if halved { scales.right_rows / 2 } else { scales.right_rows };
                let right_scale =
                    self.tmem_offset(block, scales.addresses[1], scale_group * scale_stride(right_rows))?;
                arguments.extend([left_scale, right_scale]);
                match (packed, scales_per_step) {
                    (true, 4) => ".mxf4nvf4.block_scale.block16",
                    (true, _) => ".mxf4nvf4.block_scale.block32",
                    (false, _) => ".mxf8f6f4.block_scale.block32",
                }
            } else {
                // LLVM kind 1 selects `tf32`, kind 2 selects `f8f6f4` and kind 3 selects `i8`. Kind 0 handles both
                // `F16` and `BF16`.
                let kind = match data_types[0] {
                    DataType::F32 => 1,
                    DataType::I8 => 3,
                    DataType::F8E4M3FN | DataType::F8E5M2 => 2,
                    _ => 0,
                };
                arguments.push(self.integer(block, 32, kind)?);
                ""
            };

            let sparsity = if sparse { ".sp" } else { "" };
            let memory = if tensor_left { "tensor" } else { "shared" };
            let intrinsic = format!("llvm.nvvm.tcgen05.mma{sparsity}.{memory}{format}");

            arguments.push(self.integer(block, 32, if split_products { 2 } else { 1 })?);

            let discard = self.integer(block, 32, 0)?;
            arguments.extend([discard, discard]);

            block.append_operation(llvm::call_intrinsic(
                &arguments,
                &[],
                None,
                self.mlir_context.string_attribute(intrinsic.as_str()).as_ref(),
                None,
                None,
                None,
                None,
                None,
                self.location,
            )?)?;
        }

        Ok(())
    }

    /// Packs a matrix or its sparse metadata in shared memory and copies the block's 128 rows into tensor memory. Each
    /// copy writes four or eight columns of matrix data or four columns of selectors. Compute the number of copies
    /// from the source, since the allocation can include padding.
    pub(super) fn tmem_copy(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        source: &Reference<'c, 't>,
        destination: &Tmem<'c, 't>,
        owner: ValueId,
        barrier_slot: KernelValue<'c, 't>,
        transport: KernelValue<'c, 't>,
    ) -> Result<TmemToken<'c, 't>, Error> {
        let data_type = source.buffer.r#type.data_type();
        let metadata = data_type == DataType::U8 && destination.input_type.is_none();
        let (shape, tiles, stride, columns, fields) = if metadata {
            self.tmem_pack_metadata(block, source, transport)?;
            (Tcgen05CpShape::Shape128x128b, source.shape[1], 128, 4, SCALE_DESCRIPTOR)
        } else {
            let bytes = source.shape[1] * (data_type.bit_width() / 8);
            let (shape, width) = if bytes.is_multiple_of(32) {
                (Tcgen05CpShape::Shape128x256b, 32)
            } else {
                (Tcgen05CpShape::Shape128x128b, 16)
            };
            self.tmem_pack(block, source, transport, 0, width, None)?;

            // Each copy advances one eight-row atom in shared memory and one row's worth of 32-bit columns in
            // tensor memory. Descriptor offsets count 16-byte sectors, including the leading offset of one sector.
            let fields = matrix_descriptor(bytes, width) | (1 << 16);
            (shape, bytes / width, 8 * width / 16, width / 4, fields)
        };

        let barrier = self.tmem_issue_barrier(block, barrier_slot)?;
        let descriptor = self.mma_descriptor(block, transport, fields)?;
        self.with_participants(block, Participants::TensorIssuer, |lowering, body| {
            let group = lowering.mlir_context.nvvm_cta_group_kind_attribute(lowering.tmem_group())?;
            let shape = lowering.mlir_context.nvvm_tcgen05_cp_shape_attribute(shape)?;
            for tile in 0..tiles {
                let offset = lowering.integer(body, 64, (tile * stride) as u64)?;
                let source = append(body, arith::addi(descriptor, offset, lowering.location)?)?;
                let destination = lowering.tmem_offset(body, destination.address, tile * columns)?;
                body.append_operation(nvvm::tcgen05_cp(
                    &[destination, source],
                    &[],
                    &[("group", group.as_ref()), ("shape", shape.as_ref())],
                    false,
                    lowering.location,
                )?)?;
            }
            Ok(())
        })?;

        self.record_tmem_copy(source, destination, owner)?;
        Ok(TmemToken { owner, barrier })
    }

    /// Hardware requires two ordered positions in each nibble. Replace any other code with the pair `(0, 1)` before
    /// issuing the copy, preserving every valid pair in the same byte.
    fn tmem_pack_metadata(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        source: &Reference<'c, 't>,
        transport: KernelValue<'c, 't>,
    ) -> Result<(), Error> {
        let bytes = source.shape[1] * 128 * 16;
        self.distributed(block, bytes, |lowering, body, index| {
            let location = lowering.location;
            let offset = if let Some(rank) = lowering.pair_rank {
                let bytes = lowering.index(body, bytes)?;
                let start = append(body, arith::muli(rank, bytes, location)?)?;
                append(body, arith::addi(start, index, location)?)?
            } else {
                index
            };
            let byte = lowering.load(body, &source.buffer, offset)?;
            let two = lowering.integer(body, 8, 2)?;
            let mask = lowering.integer(body, 8, 3)?;
            let four = lowering.integer(body, 8, 4)?;
            let nibble = lowering.integer(body, 8, 15)?;
            let low = append(body, arith::andi(byte, nibble, location)?)?;
            let high = append(body, arith::shrui(byte, four, location)?)?;
            let mut ordered = |pair| {
                let first = append(body, arith::andi(pair, mask, location)?)?;
                let second = append(body, arith::shrui(pair, two, location)?)?;
                let valid =
                    append(body, arith::cmpi(first, second, IntegerComparisonPredicate::UnsignedLessThan, location)?)?;
                append(body, arith::select(valid, pair, four, location)?)
            };
            let low = ordered(low)?;
            let high = ordered(high)?;
            let high = append(body, arith::shli(high, four, location)?)?;
            let result = append(body, arith::ori(low, high, location)?)?;
            body.append_operation(memref::store(result, transport, &[index], false, None, location)?)?;
            Ok(())
        })
    }

    /// Stages a scale matrix in shared memory and issues its asynchronous copy to tensor memory.
    ///
    /// The computation threads pack groups of four scales into the tile layout of the module documentation and zero the
    /// elements that the source does not have. For signed scales, they store the sign bytes in the shared buffer of
    /// `destination` and only the magnitudes in the tile. The tensor issuer of the first block then issues the native
    /// copies through [`Self::tmem_copy_scales`]. This function records [`SynchronizationEvent::CopyTensorMemory`] at
    /// the issuing thread or, in a pair, [`SynchronizationEvent::CopyTensorMemoryCluster`] at thread zero of the
    /// first block. The copy remains pending until the caller passes the token to [`Self::tmem_commit`] and
    /// [`Self::tmem_wait`]. Until then, no product can read the scales and `transport` cannot be reused.
    ///
    /// # Parameters
    ///
    ///   - `source`: Rank-2 scale matrix with one row per output row or column and one column per scale block.
    ///   - `destination`: Scale allocation with sign storage if the scales are signed.
    ///   - `owner`: Completion token that identifies the copy in synchronization events.
    ///   - `barrier_slot`: Shared 64-bit scalar that stores the completion barrier.
    ///   - `transport`: Shared buffer for the packed tiles, with the type returned by [`scale_requirements`].
    ///   - `layout`: Distribution of the scales. Left-hand side scales are partitioned between the blocks of a cluster.
    ///     Right-hand side scales are replicated or, if each block owns 64 output rows, split into column halves.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn tmem_scale_copy(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        source: &Reference<'c, 't>,
        destination: &Tmem<'c, 't>,
        owner: ValueId,
        barrier_slot: KernelValue<'c, 't>,
        transport: KernelValue<'c, 't>,
        layout: ScaleCopy,
    ) -> Result<TmemToken<'c, 't>, Error> {
        let rows = source.shape[0];
        let blocks = source.shape[1];
        let block_tiles = blocks.div_ceil(4);
        let local_row_tiles = layout.row_tiles(rows);

        // The two blocks or warp pairs can share fewer rows than two tiles hold. Each tile then ends with zeros.
        let tile_extent = match layout {
            ScaleCopy::Replicated | ScaleCopy::RowLanes => 128,
            ScaleCopy::Partitioned | ScaleCopy::ColumnHalves => rows / 2,
        };

        // Each native word contains four consecutive scales from the same row. A single scale fills its word by zero
        // extension. Partial groups, strided reads and unaligned rows of sign bytes use individual bytes.
        let wide = blocks.is_multiple_of(4)
            && source.strides[1] == 1
            && !matches!(source.buffer.storage, Storage::View(_))
            && destination
                .scale_signs
                .as_ref()
                .is_none_or(|signs| signs.buffer.r#type.dimension(1).value().unwrap().is_multiple_of(4));
        let width = if wide || blocks == 1 { 4 } else { 1 };
        let alignment = self.mlir_context.integer_attribute(self.mlir_context.signless_integer_type(64), 4);

        // Both blocks read the same tensor memory address in their own allocation. For left-hand side scales, select
        // the rows of each block while packing its shared source. Right-hand side scales stay replicated even for 256
        // output columns, unless each warp pair consumes a different half of them.
        //
        // Decode each byte position into its tile, its line of 16 bytes and its position in that line. The position
        // selects one of four intervals of 32 rows (a "quarter") and one of the four scale blocks in the group.
        self.distributed(block, local_row_tiles * block_tiles * SCALE_TILE_BYTES / width, |lowering, body, index| {
            let tile_bytes = lowering.index(body, SCALE_TILE_BYTES)?;
            let sixteen = lowering.index(body, 16)?;
            let four = lowering.index(body, 4)?;
            let thirty_two = lowering.index(body, 32)?;
            let tile_rows = lowering.index(body, tile_extent)?;
            let block_tiles = lowering.index(body, block_tiles)?;
            let index = if width == 4 { append(body, arith::muli(index, four, lowering.location)?)? } else { index };

            let tile = append(body, arith::divui(index, tile_bytes, lowering.location)?)?;
            let within = append(body, arith::remui(index, tile_bytes, lowering.location)?)?;
            let row_in_quarter = append(body, arith::divui(within, sixteen, lowering.location)?)?;
            let packed_column = append(body, arith::remui(within, sixteen, lowering.location)?)?;
            let quarter = append(body, arith::divui(packed_column, four, lowering.location)?)?;
            let block_in_tile = append(body, arith::remui(packed_column, four, lowering.location)?)?;

            // The two halves of a group are adjacent because one native copy reads both.
            let (row_tile, block_tile) = if let ScaleCopy::ColumnHalves = layout {
                let two = lowering.index(body, 2)?;
                (
                    append(body, arith::remui(tile, two, lowering.location)?)?,
                    append(body, arith::divui(tile, two, lowering.location)?)?,
                )
            } else {
                let row_tile = if layout.partitions_rows()
                    && let Some(rank) = lowering.pair_rank
                {
                    rank
                } else {
                    append(body, arith::divui(tile, block_tiles, lowering.location)?)?
                };
                (row_tile, append(body, arith::remui(tile, block_tiles, lowering.location)?)?)
            };
            let row_base = append(body, arith::muli(row_tile, tile_rows, lowering.location)?)?;
            let quarter_base = append(body, arith::muli(quarter, thirty_two, lowering.location)?)?;
            let row = append(body, arith::addi(row_base, quarter_base, lowering.location)?)?;
            let row = append(body, arith::addi(row, row_in_quarter, lowering.location)?)?;
            let column_base = append(body, arith::muli(block_tile, four, lowering.location)?)?;
            let column = append(body, arith::addi(column_base, block_in_tile, lowering.location)?)?;

            // A tile with fewer than 128 rows must also exclude the rows of the next one.
            let (position, bound) = if tile_extent < 128 {
                (append(body, arith::addi(quarter_base, row_in_quarter, lowering.location)?)?, tile_extent)
            } else {
                (row, rows)
            };
            let row_bound = lowering.index(body, bound)?;
            let column_bound = lowering.index(body, blocks)?;
            let valid_row = append(
                body,
                arith::cmpi(position, row_bound, IntegerComparisonPredicate::UnsignedLessThan, lowering.location)?,
            )?;

            let valid_column = append(
                body,
                arith::cmpi(column, column_bound, IntegerComparisonPredicate::UnsignedLessThan, lowering.location)?,
            )?;

            let valid = append(body, arith::andi(valid_row, valid_column, lowering.location)?)?;

            let byte = |block: &mut DetachedBlock<'c, 't>, bits| {
                let value = lowering.integer(block, 8, bits)?;
                if wide { lowering.broadcast_vector(block, value, 4) } else { Ok(value) }
            };
            let store = |block: &mut DetachedBlock<'c, 't>, base, index, value| -> Result<(), Error> {
                if wide {
                    block.append_operation(vector::store(
                        StoreArguments {
                            value_to_store: value,
                            base,
                            indices: vec![index],
                            non_temporal: None,
                            alignment: Some(alignment),
                        },
                        lowering.location,
                    )?)?;
                } else {
                    block.append_operation(memref::store(value, base, &[index], false, None, lowering.location)?)?;
                }
                Ok(())
            };

            let mut present = lowering.mlir_context.block::<TypeRef<'c, 't>, UnknownLocationRef<'c, 't>>(&[]);
            let source_index = lowering.tmem_source_index(&mut present, source, row, column)?;
            lowering.record_access(&source.buffer, ReferenceAccessMode::Read);
            let value = if wide {
                let vector = lowering.mlir_context.vector_type(
                    lowering.mlir_context.signless_integer_type(8),
                    &[VectorTypeDimension::Fixed(4)],
                    lowering.location,
                )?;
                let aligned = source.strides[0].is_multiple_of(4)
                    && matches!(&source.static_transform, Some(ArrayReferenceTransform::Slice { axes })
                        if axes.last().is_some_and(|axis| axis.start().is_multiple_of(4)));
                append(
                    &mut present,
                    vector::load(
                        LoadArguments {
                            base: source.buffer.memref(),
                            indices: vec![source_index],
                            result_type: vector.as_ref(),
                            non_temporal: None,
                            alignment: aligned.then_some(alignment),
                        },
                        lowering.location,
                    )?,
                )?
            } else {
                lowering.load(&mut present, &source.buffer, source_index)?
            };

            let value = if let Some(signs) = &destination.scale_signs {
                // The packed input reads signs in tile order even when the source starts partway through a matrix.
                let sign_mask = byte(&mut present, 0x80)?;
                let sign = append(&mut present, arith::andi(value, sign_mask, lowering.location)?)?;
                let index = signs.index(lowering, &mut present, row, column)?;
                store(&mut present, signs.buffer.memref(), index, sign)?;
                let magnitude_mask = byte(&mut present, 0x7f)?;
                append(&mut present, arith::andi(value, magnitude_mask, lowering.location)?)?
            } else {
                value
            };

            present.append_operation(scf::r#yield(&[value], lowering.location)?)?;

            let mut absent = lowering.mlir_context.block::<TypeRef<'c, 't>, UnknownLocationRef<'c, 't>>(&[]);
            let zero = byte(&mut absent, 0)?;
            absent.append_operation(scf::r#yield(&[zero], lowering.location)?)?;

            let value = append(
                body,
                scf::r#if(valid, &[value.r#type()?], present.try_into()?, Some(absent.try_into()?), lowering.location)?,
            )?;

            if blocks == 1 {
                let integer = lowering.mlir_context.signless_integer_type(32);
                let word = append(body, arith::extui(value, integer, lowering.location)?)?;
                let pointer = lowering.element_pointer(body, transport, index, 1, 3)?;
                body.append_operation(llvm::store(word, pointer, Some(4), false, lowering.location)?)?;
                Ok(())
            } else {
                // A full-width copy reads the same unswizzled 8-by-16-byte atoms as a matrix input. Each block
                // stages only the 128 rows that its own tensor memory lanes consume.
                let index = if matches!(layout, ScaleCopy::RowLanes) {
                    let local_row = append(body, arith::addi(quarter_base, row_in_quarter, lowering.location)?)?;
                    lowering.swizzled_index(body, local_row, column, blocks, 1, 16)?
                } else {
                    index
                };
                store(body, transport, index, value)
            }
        })?;

        let barrier = self.tmem_issue_barrier(block, barrier_slot)?;

        let fields = match layout {
            ScaleCopy::RowLanes => matrix_descriptor(blocks, 16) | (1 << 16),
            ScaleCopy::Replicated | ScaleCopy::Partitioned | ScaleCopy::ColumnHalves => SCALE_DESCRIPTOR,
        };
        let descriptor = self.mma_descriptor(block, transport, fields)?;
        self.with_participants(block, Participants::TensorIssuer, |lowering, body| {
            lowering.tmem_copy_scales(body, descriptor, destination.address, layout.group_rows(rows), blocks, layout)
        })?;

        self.record_tmem_copy(source, destination, owner)?;
        Ok(TmemToken { owner, barrier })
    }

    /// The simulator checks the exact byte count of the logical copy. For an immutable parameter with a runtime origin,
    /// the first tile represents every complete window of the same shape.
    fn record_tmem_copy(
        &mut self,
        source: &Reference<'c, 't>,
        destination: &Tmem<'c, 't>,
        owner: ValueId,
    ) -> Result<(), Error> {
        let selection = source.static_transform.clone().unwrap_or_else(|| {
            debug_assert!(matches!(source.buffer.storage, Storage::Global(_)));
            ArrayReferenceTransform::Slice { axes: source.shape.iter().map(|&size| (0..size).into()).collect() }
        });
        let source = (source.buffer.owner, selection);
        let destination = destination.owner;

        if self.pair_rank.is_some() {
            let event = SynchronizationEvent::CopyTensorMemoryCluster { token: owner, source, destination };
            self.record_synchronization(Some(0), 0, event)
        } else {
            self.tmem_issue_event(SynchronizationEvent::CopyTensorMemory { token: owner, source, destination })
        }
    }

    /// Emits a `tcgen05.cp` per packed scale tile, per pair of tiles with [`ScaleCopy::ColumnHalves`], or per
    /// 16 scales of every row with [`ScaleCopy::RowLanes`].
    ///
    /// The caller must already have selected the issuing thread. The caller also orders the writes of the source tiles
    /// and commits the copies before allowing any consumer to use the destination. In a pair, each copy reads the
    /// shared memory of both blocks and writes the tensor memory of both blocks. This function records no
    /// synchronization events.
    ///
    /// # Parameters
    ///
    ///   - `descriptor`: 64-bit descriptor of the first tile. A row per lane uses [`matrix_descriptor`] and the
    ///     other layouts use [`SCALE_DESCRIPTOR`].
    ///   - `destination`: Pointer to the first tensor memory column of the scales.
    ///   - `rows`: Number of rows in the full scale matrix, which determines the column stride between groups.
    ///     With [`ScaleCopy::ColumnHalves`], this is the number of rows consumed by one warp pair.
    ///   - `blocks`: Number of scales per row.
    ///   - `layout`: Distribution of the tiles across warps and blocks.
    pub(super) fn tmem_copy_scales(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        descriptor: KernelValue<'c, 't>,
        destination: KernelValue<'c, 't>,
        rows: usize,
        blocks: usize,
        layout: ScaleCopy,
    ) -> Result<(), Error> {
        let block_tiles = if matches!(layout, ScaleCopy::RowLanes) { blocks / 16 } else { blocks.div_ceil(4) };
        let (local_row_tiles, bytes, shape, multicast) = match layout {
            ScaleCopy::RowLanes => (1, 128, Tcgen05CpShape::Shape128x128b, Tcgen05CpMulticast::None),
            ScaleCopy::ColumnHalves => {
                (1, 2 * SCALE_TILE_BYTES, Tcgen05CpShape::Shape64x128b, Tcgen05CpMulticast::Warpx20123)
            }
            ScaleCopy::Replicated | ScaleCopy::Partitioned => {
                (layout.row_tiles(rows), SCALE_TILE_BYTES, Tcgen05CpShape::Shape32x128b, Tcgen05CpMulticast::Warpx4)
            }
        };
        let group = self.mlir_context.nvvm_cta_group_kind_attribute(self.tmem_group())?;
        let shape = self.mlir_context.nvvm_tcgen05_cp_shape_attribute(shape)?;
        let multicast = self.mlir_context.nvvm_tcgen05_cp_multicast_attribute(multicast)?;

        // Keep the full group stride of the allocation, which the matrix instructions also use. A partitioned copy
        // populates the first four columns of each group in both blocks from their respective shared tiles. Descriptor
        // offsets count units of 16 bytes and tensor memory offsets count columns.
        let stride = if matches!(layout, ScaleCopy::RowLanes) { 4 } else { scale_stride(rows) };
        for row_tile in 0..local_row_tiles {
            for block_tile in 0..block_tiles {
                let offset = self.integer(block, 64, ((row_tile * block_tiles + block_tile) * (bytes / 16)) as u64)?;
                let source = append(block, arith::addi(descriptor, offset, self.location)?)?;
                let destination = self.tmem_offset(block, destination, stride * block_tile + 4 * row_tile)?;
                block.append_operation(nvvm::tcgen05_cp(
                    &[destination, source],
                    &[],
                    &[("group", group.as_ref()), ("shape", shape.as_ref()), ("multicast", multicast.as_ref())],
                    false,
                    self.location,
                )?)?;
            }
        }

        Ok(())
    }

    /// Attaches the pending operation to its completion barrier. Kernel verification requires exactly one commit before
    /// the wait.
    ///
    /// The issuing thread emits `tcgen05.commit`. In a single block, this function records
    /// [`SynchronizationEvent::CommitTensorMemory`] at the issuing thread. In a pair, the commit signals both blocks
    /// and this function records [`SynchronizationEvent::CommitTensorMemoryCluster`] at thread zero of the first block.
    /// Before [`Self::tmem_wait`], the kernel can run array operations, complete writes, tile stores and loads of
    /// allocations that the operation does not write.
    ///
    /// `issuer` selects the thread that issued the operation, since a commit only covers the operations of its own
    /// thread. That is [`Participants::TensorIssuer`], or the thread that [`Participants::ProductWarp`] elects for the
    /// products of a ring.
    pub(super) fn tmem_commit(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        token: &TmemToken<'c, 't>,
        issuer: Participants,
    ) -> Result<(), Error> {
        self.with_participants(block, issuer, |lowering, body| {
            if issuer == Participants::ProductWarp {
                lowering.elected(body, |lowering, body| lowering.commit_products(body, token.barrier))
            } else {
                lowering.commit_products(body, token.barrier)
            }
        })?;

        if self.pair_rank.is_some() {
            self.record_synchronization(
                Some(0),
                0,
                SynchronizationEvent::CommitTensorMemoryCluster { token: token.owner },
            )?;
        } else {
            self.tmem_issue_event(SynchronizationEvent::CommitTensorMemory { token: token.owner })?;
        }

        Ok(())
    }

    /// Waits for the committed operation, retires its completion barrier and publishes the writes to the block.
    ///
    /// The tensor issuer of a specialized block, or otherwise thread zero of each block, waits on its local completion
    /// barrier and invalidates it. With `test`, a successful nonblocking acquire skips the blocking wait. Both paths
    /// retire the same phase. All threads then join a block barrier. After the emitted code, every thread can load the
    /// destination, the inputs can change and the next issue can reuse the barrier storage. This function records
    /// [`SynchronizationEvent::WaitTensorMemory`] at the waiting thread of every block.
    ///
    /// The blocks of a pair do not wait for each other here. The commit signals both completion barriers only
    /// after the whole operation, so each block knows on its own that its inputs, its rows of the destination and its
    /// completion barrier are free. The signal comes from the first block, so the waits of a pair have cluster scope.
    /// Operations that access the storage of the other block synchronize the pair first.
    pub(super) fn tmem_wait(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        token: &TmemToken<'c, 't>,
        test: bool,
    ) -> Result<(), Error> {
        let issuer = if self.specialized { Participants::TensorIssuer } else { Participants::FirstThread };
        self.tmem_issue_event(SynchronizationEvent::WaitTensorMemory { token: token.owner })?;
        self.tmem_issue_event(SynchronizationEvent::ResetCompletionBarrier)?;
        self.record_store(StoreAction::Wait);
        self.with_participants(block, issuer, |lowering, body| {
            // Each issue initializes its completion barrier again, so it always starts at phase zero.
            let phase = lowering.integer(body, 32, 0)?;
            if test {
                let ready = if lowering.pair_rank.is_some() {
                    let intrinsic = "llvm.nvvm.mbarrier.test.wait.parity.scope.cluster.space.cta";
                    lowering.integer_intrinsic(body, intrinsic, &[token.barrier, phase], 1)?
                } else {
                    let boolean = lowering.mlir_context.signless_integer_type(1);
                    append(
                        body,
                        nvvm::mbarrier_test_wait(
                            &[token.barrier, phase],
                            &[boolean.as_ref()],
                            &[],
                            false,
                            lowering.location,
                        )?,
                    )?
                };

                let one = lowering.integer(body, 1, 1)?;
                let pending = append(body, arith::xori(ready, one, lowering.location)?)?;
                lowering.when(body, pending, |block| lowering.await_completion(block, token.barrier, phase))?;
            } else {
                lowering.await_completion(body, token.barrier, phase)?;
            }

            // Only this thread waits on the local barrier. Retire it before publishing completion so the same block
            // barrier also orders reuse of the barrier storage.
            body.append_operation(nvvm::mbarrier_inval(&[token.barrier], &[], &[], false, lowering.location)?)?;
            lowering.tmem_fence(body, Tcgen05FenceKind::Before)
        })?;

        self.block_barrier(block)?;
        self.tmem_fence(block, Tcgen05FenceKind::After)
    }

    /// Waits for the committed operation in every thread, so that the load that follows needs no block barrier.
    ///
    /// A thread that observes the completion itself only needs a tensor memory fence before it reads the destination
    /// ([PTX ISA 9.5] §9.7.18.6.4.4). The block barrier of [`Self::tmem_wait`] would also publish the shared arrays
    /// that other threads wrote before the wait. Leaving it out is only correct because the load reads no shared array
    /// and writes to global memory. `Plan::waits_in_every_thread` checks both.
    ///
    /// The completion barrier must keep its phase until the last thread has observed it. The caller therefore
    /// invalidates it with [`Self::tmem_retire`] after the block barrier of the load. This function records
    /// [`SynchronizationEvent::WaitTensorMemory`] in every thread.
    ///
    /// [PTX ISA 9.5]: https://docs.nvidia.com/cuda/parallel-thread-execution/#tcgen05-memory-consistency-model-canonical-sync-patterns-non-pipelined-diff-thread
    pub(super) fn tmem_wait_in_every_thread(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        token: &TmemToken<'c, 't>,
    ) -> Result<(), Error> {
        self.record_uniform_synchronization(SynchronizationEvent::WaitTensorMemory { token: token.owner })?;
        let phase = self.integer(block, 32, 0)?;
        self.await_transfer(block, token.barrier, phase)?;

        self.tmem_fence(block, Tcgen05FenceKind::After)
    }

    /// Loads an accumulator or a left-hand side input into an array, one row per computation thread, or half of
    /// a row if the block owns 64 rows. A direct `F32` output or a pair of rounded and widened outputs can use
    /// [column pairs](Self::tmem_load_column_pairs) instead.
    ///
    /// The caller must have waited for the last product or store that wrote `source`. A final barrier publishes
    /// the output and lets later operations reuse the columns. For a shared output split between two blocks, the
    /// caller supplies that barrier with [`Self::cluster_gather_rows`] after the last column interval and an
    /// ordinary [barrier](Self::barrier) after each earlier interval. This function records one
    /// [`SynchronizationEvent::LoadTensorMemory`] per computation thread with the row and columns that it reads.
    ///
    /// # Parameters
    ///
    ///   - `source`: Tensor memory columns to load.
    ///   - `outputs`: Array window with contiguous columns that receives the rows and an optional second window.
    ///     A shared or complete global window may narrow `F32` values to `F16` or `BF16` after the row arithmetic.
    ///     A second global window receives those rounded values widened back to `F32`.
    ///   - `operations`: Operations to apply in order to each vector before storing it.
    ///   - `mask`: Optional Boolean column that selects the rows to store. It requires a narrowed global window.
    ///   - `reduction`: Optional extremum, absolute value flag and destination for one `F32`, `I32`, or `U32`
    ///     element per row. The reduction uses the original values before any arithmetic or conversion.
    pub(super) fn tmem_load(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        source: &Tmem<'c, 't>,
        outputs: (&Reference<'c, 't>, Option<&Reference<'c, 't>>),
        operations: &[RowOperation<&Reference<'c, 't>>],
        mask: Option<&Buffer<'c, 't>>,
        reduction: Option<(ReductionKind, bool, &Buffer<'c, 't>)>,
    ) -> Result<(), Error> {
        self.record_tmem_load(source)?;
        self.record_stream_load();

        // Load pairs of columns if no step needs a whole row in one thread. On a B200, `F32` outputs with row
        // arithmetic took 4% to 17% less time that way. Unmodified ones were faster for nine of ten shapes and 0.4%
        // slower for the other one. A single narrowed output took up to 21% longer, so it keeps rows. When storing
        // both widths, adjacent pairs let the threads of a warp write both outputs in contiguous groups.
        let output = outputs.0;
        let column_pairs = reduction.is_none()
            && source.input_type.is_none()
            && !source.half_rows
            && source.columns.is_multiple_of(32)
            && source.accumulation_type == DataType::F32
            && (output.buffer.r#type.data_type() == DataType::F32 || outputs.1.is_some())
            && mask.is_none()
            && matches!(output.buffer.storage, Storage::Global(_));

        self.with_participants(block, Participants::Compute, |lowering, body| {
            if column_pairs {
                lowering.tmem_load_column_pairs(body, source, outputs, operations)
            } else {
                lowering.tmem_load_rows(body, source, outputs, operations, mask, reduction)
            }
        })?;

        if self.gathers_rows(&outputs.0.buffer) { Ok(()) } else { self.barrier(block) }
    }

    /// Invalidates the completion barrier of an operation for which
    /// [every thread waited](Self::tmem_wait_in_every_thread). A block barrier must have joined the threads since then.
    pub(super) fn tmem_retire(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        token: &TmemToken<'c, 't>,
    ) -> Result<(), Error> {
        self.record_first_thread(SynchronizationEvent::ResetCompletionBarrier)?;

        self.with_participants(block, Participants::FirstThread, |lowering, body| {
            body.append_operation(nvvm::mbarrier_inval(&[token.barrier], &[], &[], false, lowering.location)?)?;
            Ok(())
        })
    }

    /// Records the exact row and column interval read by each of the 128 computation threads in every block. Rows count
    /// from the first block and columns count from the start of the allocation. A packed input records its 32-bit
    /// columns instead of its elements. A load of [column pairs](Self::tmem_load_column_pairs) records the same rows
    /// because replay only uses their union over each warp, which does not depend on the shape of the load.
    pub(super) fn record_tmem_load(&mut self, source: &Tmem<'c, 't>) -> Result<(), Error> {
        let (rows, run) = self.row_layout(source);
        let columns = source.columns;
        for rank in 0..self.synchronization.len() {
            for thread in 0..128 {
                let (row, half) =
                    if rows == 128 { (thread, 0) } else { (thread / (2 * run) * run + thread % run, thread / run % 2) };
                self.record_synchronization(
                    Some(rank),
                    thread as u32,
                    SynchronizationEvent::LoadTensorMemory {
                        value: source.owner,
                        transform: ArrayReferenceTransform::Slice {
                            axes: vec![
                                ArraySliceAxis::new(rank * rows + row, 1, 1),
                                ArraySliceAxis::new(
                                    source.first_column + half * columns,
                                    columns + source.displacement,
                                    1,
                                ),
                            ],
                        },
                    },
                )?;
            }
        }

        Ok(())
    }

    /// Emits the body of [`Self::tmem_load`] with `tcgen05.ld.16x256b`, which gives each thread two adjacent columns
    /// of every eight in four rows. The number of columns must be a multiple of 32.
    ///
    /// One load covers 16 rows, so each warp needs two of them for its 32 rows. The module documentation shows which
    /// elements a thread receives. At most 64 words are live at a time. `operations` apply to every pair with the
    /// values of its row.
    fn tmem_load_column_pairs(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        source: &Tmem<'c, 't>,
        outputs: (&Reference<'c, 't>, Option<&Reference<'c, 't>>),
        operations: &[RowOperation<&Reference<'c, 't>>],
    ) -> Result<(), Error> {
        // Thread `t` of a warp starts at row `t / 4` and column `2 * (t % 4)`.
        let warp_size = self.index(block, 32)?;
        let four = self.index(block, 4)?;
        let two = self.index(block, 2)?;
        let position = append(block, arith::remui(self.thread, warp_size, self.location)?)?;
        let first_row = append(block, arith::subi(self.thread, position, self.location)?)?;
        let local_row = append(block, arith::divui(position, four, self.location)?)?;
        let mut row = append(block, arith::addi(first_row, local_row, self.location)?)?;
        if let Some(rank) = self.pair_rank {
            let rows = self.index(block, 128)?;
            row = self.row_major_index(block, rank, rows, row)?;
        }

        let pair = append(block, arith::remui(position, four, self.location)?)?;
        let column = append(block, arith::muli(pair, two, self.location)?)?;
        let mut destination = |output: &Reference<'c, 't>| {
            self.record_access(&output.buffer, ReferenceAccessMode::Write);
            let stride = self.index(block, output.strides[0])?;
            let index = self.row_major_index(block, row, stride, column)?;
            let start = append(block, arith::addi(output.offset, index, self.location)?)?;
            Ok::<_, Error>((output.buffer.memref(), output.strides[0], start))
        };
        let first = destination(outputs.0)?;
        let second = outputs.1.map(destination).transpose()?;
        let base = self.tmem_row_base(block, source)?;

        // Each thread stores elements of four rows with a distance of eight and reads the operands of each row once.
        let mut row_operations: [Vec<_>; 4] = Default::default();
        if !operations.is_empty() {
            for (index, prepared) in row_operations.iter_mut().enumerate() {
                let offset = self.index(block, 8 * index)?;
                let row = append(block, arith::addi(row, offset, self.location)?)?;
                *prepared = self.row_operations(block, row, operations, 2)?;
            }
        }

        let vector = self.mlir_context.vector_type(
            element_type(self.mlir_context, DataType::F32)?,
            &[VectorTypeDimension::Fixed(2)],
            self.location,
        )?;

        // One load returns at most 64 words per thread, i.e., 128 columns of one half.
        for group in column_groups(source.columns, 128) {
            // Each half of the rows takes half as many words per thread as the group has columns.
            let words = group.len() / 2;
            for halves in [0, 1].chunks(if words == 64 { 1 } else { 2 }) {
                let mut loads = Vec::with_capacity(halves.len());
                for &half in halves {
                    let address = ((16 * half) << 16) + group.start;
                    let shape = Tcgen05LdStShape::Shape16x256b;
                    loads.push((16 * half, self.tmem_issue_load(block, base, address, words, shape)?));
                }

                self.tmem_complete(block, Tcgen05WaitKind::Load)?;

                for (half_row, loaded) in loads {
                    let elements = self.tmem_elements(block, loaded, words, DataType::F32)?;
                    for pair in 0..words / 2 {
                        let mask = [2 * pair, 2 * pair + 1].map(|word| word as i64);
                        let arguments = ShuffleArguments {
                            first: elements,
                            second: elements,
                            result_type: vector.as_ref(),
                            mask: self.mlir_context.dense_i64_array_attribute(&mask)?,
                        };

                        let values = append(block, vector::shuffle(arguments, self.location)?)?;

                        // Consecutive pairs of words alternate between two rows with a distance of eight.
                        let local_row = half_row + 8 * (pair % 2);
                        let values = self.transform_row(block, values, &row_operations[local_row / 8])?;

                        let store = |block: &mut DetachedBlock<'c, 't>, (base, stride, start), values| {
                            let offset = local_row * stride + group.start + 8 * (pair / 2);
                            let offset = self.index(block, offset)?;
                            let index = append(block, arith::addi(start, offset, self.location)?)?;
                            block.append_operation(vector::store(
                                StoreArguments {
                                    value_to_store: values,
                                    base,
                                    indices: vec![index],
                                    non_temporal: None,
                                    alignment: None,
                                },
                                self.location,
                            )?)?;
                            Ok::<_, Error>(())
                        };

                        if let Some(second) = second {
                            let data_type = outputs.0.buffer.r#type.data_type();
                            let (rounded, _) = self.tmem_round_and_pack(block, values, data_type, 1)?;
                            let widened = append(block, arith::extf(rounded, values.r#type()?, self.location)?)?;
                            store(block, first, rounded)?;
                            store(block, second, widened)?;
                        } else {
                            store(block, first, values)?;
                        }
                    }
                }
            }
        }

        self.tmem_fence(block, Tcgen05FenceKind::Before)
    }

    /// Emits the body of [`Self::tmem_load`] for one computation thread, which transfers all of its columns in groups
    /// of at most [`LOAD_WIDTH`].
    fn tmem_load_rows(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        source: &Tmem<'c, 't>,
        outputs: (&Reference<'c, 't>, Option<&Reference<'c, 't>>),
        operations: &[RowOperation<&Reference<'c, 't>>],
        mask: Option<&Buffer<'c, 't>>,
        reduction: Option<(ReductionKind, bool, &Buffer<'c, 't>)>,
    ) -> Result<(), Error> {
        let (output, widened) = outputs;
        let (row, row_start, base) = self.tmem_row(block, output, source)?;
        let widened = widened
            .map(|window| self.tmem_row(block, window, source).map(|(_, start, _)| (window, start)))
            .transpose()?;
        let packed_type = source.input_type.filter(|&data_type| data_type != DataType::F32);
        let elements_per_column = packed_type.map_or(1, |data_type| 32 / data_type.bit_width());
        let groups = column_groups(source.columns, LOAD_WIDTH);
        let mut width = groups[0].len();
        let mut operations = self.row_operations(block, row, operations, width)?;

        // All threads of a warp must take part in each native load, so the mask only guards the stores.
        let selected = mask.map(|mask| self.load(block, mask, row)).transpose()?;
        let mut extremum = None;

        // Overlap two full loads of an F32 row. Keep at most 64 words live and leave room for the extra
        // registers of a conversion, a packed input or a masked store by loading those vectors one at a time.
        let pair = source.input_type.is_none()
            && source.accumulation_type == DataType::F32
            && output.buffer.r#type.data_type() == DataType::F32
            && mask.is_none();
        let mut next = None;
        for group in groups {
            // Only the last groups are narrower. They need the column values in vectors of their own width.
            if group.len() != width {
                width = group.len();
                for [value, vector] in operations.iter_mut().filter_map(|operation| operation.column.as_mut()) {
                    *vector = self.broadcast_vector(block, *value, width)?;
                }
            }

            let column = group.start;
            let values = if let Some((kind, absolute, _)) = reduction {
                let (values, partial) =
                    self.tmem_load_reduce(block, base, group, source.accumulation_type, kind, absolute)?;
                extremum = Some(match extremum {
                    Some(value) => self.combine(block, kind, source.accumulation_type, None, value, partial)?,
                    None => partial,
                });
                values
            } else if let Some(data_type) = packed_type {
                let words = self.tmem_load_elements(block, base, column, width, DataType::I32)?;
                let element = element_type(self.mlir_context, data_type)?;
                let dimensions = [VectorTypeDimension::Fixed(width * elements_per_column)];
                let elements = self.mlir_context.vector_type(element, &dimensions, self.location)?;
                let arguments = BitCastArguments { source: words, result_type: elements.as_ref() };
                append(block, vector::bit_cast(arguments, self.location)?)?
            } else if let Some(words) = next.take() {
                self.tmem_elements(block, words, width, DataType::F32)?
            } else if pair && source.columns - column >= 2 * LOAD_WIDTH {
                let words = self.tmem_issue_load(block, base, column, width, Tcgen05LdStShape::Shape32x32b)?;
                next = Some(self.tmem_issue_load(block, base, column + width, width, Tcgen05LdStShape::Shape32x32b)?);
                self.tmem_complete(block, Tcgen05WaitKind::Load)?;
                self.tmem_elements(block, words, width, DataType::F32)?
            } else {
                self.tmem_load_elements(block, base, column, width, source.accumulation_type)?
            };

            let values = self.transform_row(block, values, &operations)?;

            let column = self.index(block, column * elements_per_column)?;
            let index = append(block, arith::addi(row_start, column, self.location)?)?;
            let data_type = output.buffer.r#type.data_type();
            let values = if packed_type.is_none() && data_type != source.accumulation_type {
                let (rounded, packed) = self.tmem_round_and_pack(block, values, data_type, width / 2)?;
                if matches!(output.buffer.storage, Storage::Global(_)) {
                    match selected {
                        Some(selected) => {
                            self.when(block, selected, |block| self.store_global_vector(block, output, index, packed))?;
                        }
                        None => self.store_global_vector(block, output, index, packed)?,
                    }

                    if let Some((window, start)) = widened {
                        let floats = append(block, arith::extf(rounded, values.r#type()?, self.location)?)?;
                        let index = append(block, arith::addi(start, column, self.location)?)?;
                        self.store_global_vector(block, window, index, floats)?;
                    }
                    continue;
                }

                rounded
            } else {
                values
            };

            self.record_access(&output.buffer, ReferenceAccessMode::Write);
            block.append_operation(vector::store(
                StoreArguments {
                    value_to_store: values,
                    base: output.buffer.memref(),
                    indices: vec![index],
                    non_temporal: None,
                    alignment: None,
                },
                self.location,
            )?)?;
        }

        if let Some((_, _, reduced)) = reduction {
            self.store(block, reduced, row, extremum.unwrap())?;
        }

        // Each `wait::ld` completes only the issuing thread's loads. Order all four warps' reads before the first
        // rendezvous so a later issue or collective release cannot reuse columns while another warp is reading.
        self.tmem_fence(block, Tcgen05FenceKind::Before)
    }

    /// Reads the value of each column once for the given row and broadcasts it over the first group of elements.
    pub(super) fn row_operations(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        row: KernelValue<'c, 't>,
        operations: &[RowOperation<&Reference<'c, 't>>],
        columns: usize,
    ) -> Result<Vec<RowOperation<[KernelValue<'c, 't>; 2]>>, Error> {
        let mut result = Vec::with_capacity(operations.len());
        for operation in operations {
            let column = if let Some(column) = operation.column {
                let index = if column.shape[0] == 1 {
                    column.offset
                } else {
                    let stride = self.index(block, column.strides[0])?;
                    self.row_major_index(block, row, stride, column.offset)?
                };
                let value = self.load(block, &column.buffer, index)?;
                Some([value, self.broadcast_vector(block, value, columns)?])
            } else {
                None
            };
            result.push(RowOperation::new(operation.kind, column));
        }

        Ok(result)
    }

    /// Applies the arithmetic of the original instructions in order, keeping each intermediate vector in registers.
    pub(super) fn transform_row(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        mut values: KernelValue<'c, 't>,
        operations: &[RowOperation<[KernelValue<'c, 't>; 2]>],
    ) -> Result<KernelValue<'c, 't>, Error> {
        for operation in operations {
            let right = operation.column.map_or(values, |[_, vector]| vector);
            values = match operation.kind {
                RowArithmetic::Add => append(block, arith::addf(values, right, self.location)?)?,
                RowArithmetic::Multiply => append(block, arith::mulf(values, right, self.location)?)?,
            };
        }
        Ok(values)
    }

    /// Loads a group of columns and returns its values and their extremum. On targets without `tcgen05.ld.red`, reduce
    /// the registers of the ordinary load. Both paths propagate NaNs, and both return the values with their signs.
    /// Integers always take the ordinary load. LLVM emits the `u32` instruction for its native `i32` intrinsic, which
    /// is wrong for `I32`. It could serve `U32` on the targets that have the instruction, but no device has run it.
    fn tmem_load_reduce(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        base: KernelValue<'c, 't>,
        columns: Range<usize>,
        data_type: DataType,
        kind: ReductionKind,
        absolute: bool,
    ) -> Result<(KernelValue<'c, 't>, KernelValue<'c, 't>), Error> {
        let scalar = element_type(self.mlir_context, data_type)?;
        if !self.native_tmem_load_reduce || data_type != DataType::F32 {
            let values = self.tmem_load_elements(block, base, columns.start, columns.len(), data_type)?;
            let vector = if absolute { append(block, math::absf(values, self.location)?)? } else { values };
            let kind = match (data_type, kind) {
                (DataType::I32, ReductionKind::Min) => CombiningKind::MinimumSignedInteger,
                (DataType::I32, ReductionKind::Max) => CombiningKind::MaximumSignedInteger,
                (DataType::U32, ReductionKind::Min) => CombiningKind::MinimumUnsignedInteger,
                (DataType::U32, ReductionKind::Max) => CombiningKind::MaximumUnsignedInteger,
                (_, ReductionKind::Min) => CombiningKind::MinimumFloat,
                (_, ReductionKind::Max) => CombiningKind::MaximumFloat,
                _ => unreachable!(),
            };
            let arguments = ReductionArguments {
                vector,
                accumulator: None,
                result_type: scalar.as_ref(),
                kind: self.mlir_context.vector_combining_kind_attribute(kind)?,
                fastmath: None,
            };
            let extremum = append(block, vector::reduction(arguments, self.location)?)?;
            return Ok((values, extremum));
        }

        // The pinned Mosaic deserializer cannot reconstruct the reduction kind of the NVVM operation. Use the LLVM
        // intrinsic, where zero selects the minimum and one the maximum. The two flags ignore signs and propagate NaNs.
        let arguments = [
            self.tmem_address(block, base, columns.start)?,
            self.integer(block, 32, u64::from(kind == ReductionKind::Max))?,
            self.integer(block, 1, u64::from(absolute))?,
            self.integer(block, 1, 1)?,
        ];
        let dimensions = [VectorTypeDimension::Fixed(columns.len())];
        let vector = self.mlir_context.vector_type(scalar, &dimensions, self.location)?;
        let result_type = self.mlir_context.llvm_literal_struct_type(&[vector.as_ref(), scalar.as_ref()], false)?;
        let intrinsic = format!("llvm.nvvm.tcgen05.ld.red.32x32b.x{}.f32", columns.len());
        let load = llvm::call_intrinsic(
            &arguments,
            &[],
            result_type.as_ref(),
            self.mlir_context.string_attribute(intrinsic.as_str()).as_ref(),
            None,
            None,
            None,
            None,
            None,
            self.location,
        )?;
        let load = append(block, load)?;
        let extract = |block: &mut DetachedBlock<'c, 't>, position, r#type| {
            let position = self.mlir_context.dense_i64_array_attribute(&[position])?;
            append(block, llvm::extract_value(load, r#type, position.as_ref(), self.location)?)
        };
        let values = extract(block, 0, vector.as_ref())?;
        let extremum = extract(block, 1, scalar.as_ref())?;

        self.tmem_complete(block, Tcgen05WaitKind::Load)?;

        Ok((values, extremum))
    }

    /// Loads all scales of an allocation into the shared array `output`. When two blocks divide the rows,
    /// [`Self::cluster_gather_rows`] exchanges and publishes them.
    ///
    /// Each warp can read the scales of many rows, so the computation threads divide the rows among them. Thread `t`
    /// loads the words of rows `t` and `t + 128`, or counts within its warp pair with [`ScaleCopy::ColumnHalves`], and
    /// restores the signs that [`Self::tmem_scale_copy`] separated. With [`ScaleCopy::Partitioned`] or
    /// [`ScaleCopy::RowLanes`], each block writes only its own rows before the exchange. This records one
    /// [`SynchronizationEvent::LoadTensorMemory`] per computation thread with all rows that its block holds.
    pub(super) fn tmem_load_scales(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        source: &Tmem<'c, 't>,
        output: &Buffer<'c, 't>,
        layout: ScaleCopy,
    ) -> Result<(), Error> {
        let dimensions = shape(&output.r#type)?;
        let (rows, blocks) = (dimensions[0], dimensions[1]);

        // Number of rows that a group of consecutive threads holds, size of the group and column stride of its words.
        let (local_rows, threads) = match layout {
            ScaleCopy::Replicated => (rows, 128),
            ScaleCopy::Partitioned => (rows / 2, 128),
            ScaleCopy::RowLanes => (128, 128),
            ScaleCopy::ColumnHalves => (rows / 2, 64),
        };
        let stride = layout.stride(rows);

        let first = source.first_column * 4 / stride;
        let width = blocks + source.displacement * 4 / stride;
        for rank in 0..self.synchronization.len() {
            let held = match layout {
                ScaleCopy::Partitioned | ScaleCopy::RowLanes => rank * local_rows..(rank + 1) * local_rows,
                ScaleCopy::Replicated | ScaleCopy::ColumnHalves => 0..rows,
            };
            for thread in 0..128 {
                let columns = ArraySliceAxis::new(first, width, 1);
                let transform = ArrayReferenceTransform::Slice { axes: vec![held.clone().into(), columns] };
                let event = SynchronizationEvent::LoadTensorMemory { value: source.owner, transform };
                self.record_synchronization(Some(rank), thread, event)?;
            }
        }

        self.with_participants(block, Participants::Compute, |lowering, body| {
            let location = lowering.location;
            let integer = lowering.mlir_context.signless_integer_type(32);
            let byte = lowering.mlir_context.signless_integer_type(8);

            let group_size = lowering.index(body, threads)?;
            let position = append(body, arith::remui(lowering.thread, group_size, location)?)?;
            let part = match layout {
                ScaleCopy::Replicated => None,
                ScaleCopy::Partitioned | ScaleCopy::RowLanes => lowering.pair_rank,
                ScaleCopy::ColumnHalves => Some(append(body, arith::divui(lowering.thread, group_size, location)?)?),
            };
            let bound = lowering.index(body, local_rows)?;
            let width = lowering.index(body, blocks)?;

            // With multicast, consecutive columns hold consecutive intervals of 32 rows. Each warp loads all the
            // words and selects its own because the dialect requires loads of at least two columns. A lane that
            // holds a full row can use every word directly.
            let warp = if matches!(layout, ScaleCopy::RowLanes) {
                None
            } else {
                let warp_size = lowering.index(body, 32)?;
                let warp = append(body, arith::divui(position, warp_size, location)?)?;
                Some(append(body, arith::index_castui(warp, integer, location)?)?)
            };
            let base = lowering.tmem_row_base(body, source)?;

            for first_row in (0..local_rows).step_by(threads) {
                let mut words = Vec::with_capacity(blocks.div_ceil(4));
                if let Some(warp) = warp {
                    for group in 0..blocks.div_ceil(4) {
                        let start = stride * group + first_row / 32;
                        let loaded = lowering.tmem_load_elements(body, base, start, threads / 32, DataType::I32)?;
                        words.push(append(body, llvm::extract_element(loaded, warp, integer.as_ref(), location)?)?);
                    }
                } else {
                    for start in (0..blocks / 4).step_by(4) {
                        let loaded = lowering.tmem_load_elements(body, base, start, 4, DataType::I32)?;
                        for index in 0..4 {
                            let index = lowering.integer(body, 32, index)?;
                            let element = llvm::extract_element(loaded, index, integer.as_ref(), location)?;
                            words.push(append(body, element)?);
                        }
                    }
                }

                // All threads of a warp must take part in each native load, so the bound only guards the stores.
                let first_row = lowering.index(body, first_row)?;
                let row = append(body, arith::addi(position, first_row, location)?)?;
                let less = IntegerComparisonPredicate::UnsignedLessThan;
                let present = append(body, arith::cmpi(row, bound, less, location)?)?;
                lowering.when(body, present, |body| {
                    let row = match part {
                        Some(part) => lowering.row_major_index(body, part, bound, row)?,
                        None => row,
                    };

                    for column in 0..blocks {
                        let shift = lowering.integer(body, 32, 8 * (column as u64 % 4))?;
                        let scale = append(body, arith::shrui(words[column / 4], shift, location)?)?;
                        let mut scale = append(body, arith::trunci(scale, byte, location)?)?;
                        let column = lowering.index(body, column)?;
                        let index = lowering.row_major_index(body, row, width, column)?;
                        if let Some(signs) = &source.scale_signs {
                            let sign_index = signs.index(lowering, body, row, column)?;
                            let sign = lowering.load(body, &signs.buffer, sign_index)?;
                            scale = append(body, arith::ori(scale, sign, location)?)?;
                        }
                        lowering.store(body, output, index, scale)?;
                    }

                    Ok(())
                })?;
            }

            // Order the reads of all warps before a later copy or release can reuse the columns.
            lowering.tmem_fence(body, Tcgen05FenceKind::Before)
        })?;

        if layout.partitions_rows() && self.gathers_rows(output) {
            self.cluster_gather_rows(block, output)
        } else {
            self.barrier(block)
        }
    }

    /// Loads consecutive `F32` values of the calling thread's row and waits until its registers hold them.
    ///
    /// All 32 threads of a warp must execute the emitted `tcgen05.ld.32x32b` and `wait::ld` together. The caller orders
    /// the load after earlier writes by other threads. This function records no synchronization events.
    ///
    /// # Parameters
    ///
    ///   - `base`: 32-bit address of the first row of this warp, as returned by [`Self::tmem_lane`].
    ///   - `start`: Number of columns to skip from `base`.
    ///   - `columns`: Number of values to load, a power of two up to 128.
    pub(super) fn tmem_load_vector(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        base: KernelValue<'c, 't>,
        start: usize,
        columns: usize,
    ) -> Result<KernelValue<'c, 't>, Error> {
        self.tmem_load_elements(block, base, start, columns, DataType::F32)
    }

    /// Loads one element of the given type from each of `columns` consecutive columns, as described in
    /// [`Self::tmem_load_vector`]. An `F16` element occupies the low half of its column and the load discards the other
    /// half. The words of packed inputs and scales load as `I32` elements.
    fn tmem_load_elements(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        base: KernelValue<'c, 't>,
        start: usize,
        columns: usize,
        data_type: DataType,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let words = self.tmem_issue_load(block, base, start, columns, Tcgen05LdStShape::Shape32x32b)?;
        self.tmem_complete(block, Tcgen05WaitKind::Load)?;
        self.tmem_elements(block, words, columns, data_type)
    }

    /// Issues a load of `words` 32-bit words per thread at an offset of `start` from the address `base`. The `shape`
    /// determines the rows and columns of these words, which are consecutive columns of one row for `32x32b`.
    /// The calling warp must complete all of its loads with [`Self::tmem_complete`] before using any of the returned
    /// registers.
    pub(super) fn tmem_issue_load(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        base: KernelValue<'c, 't>,
        start: usize,
        words: usize,
        shape: Tcgen05LdStShape,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let address = self.tmem_address(block, base, start)?;
        let words = self.tmem_words(words)?;
        let shape = self.mlir_context.nvvm_tcgen05_ld_st_shape_attribute(shape)?;
        append(block, nvvm::tcgen05_ld(&[address], &[words], &[("shape", shape.as_ref())], false, self.location)?)
    }

    /// Interprets the registers of a completed load as one element per column.
    pub(super) fn tmem_elements(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        mut values: KernelValue<'c, 't>,
        columns: usize,
        data_type: DataType,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let dimensions = [VectorTypeDimension::Fixed(columns)];
        match data_type {
            DataType::I32 | DataType::U32 => return Ok(values),
            DataType::F16 => {
                let half = self.mlir_context.signless_integer_type(16);
                let halves = self.mlir_context.vector_type(half, &dimensions, self.location)?;
                values = append(block, arith::trunci(values, halves, self.location)?)?;
            }
            _ => {}
        }

        let element = element_type(self.mlir_context, data_type)?;
        let elements = self.mlir_context.vector_type(element, &dimensions, self.location)?;
        append(block, arith::bitcast(values, elements, self.location)?)
    }

    /// Pairs adjacent stores to static slices of the same accumulator. Returns the accumulator and each source window
    /// with the columns that it initializes. The columns are disjoint. Each input must already be available as a
    /// complete read-only window. No copy, launch signal or other use can fall between the two stores.
    pub(super) fn tmem_store_pair<'a, Extension: GpuExtension>(
        &self,
        plan: &Plan,
        first: InstructionId,
        instructions: &[Instruction<KernelOperation<Extension>>],
        values: &'a [Option<Lowered<'c, 't>>],
    ) -> Option<(&'a Tmem<'c, 't>, [(&'a Reference<'c, 't>, TmemSlice); 2])> {
        if !matches!(plan.entry, EntrySchedule::Ordinary)
            || !self.copy_groups.is_empty()
            || plan.choices.launch_store().is_some()
        {
            return None;
        }

        let store = |index: usize| {
            let instruction = instructions.get(index)?;
            let KernelOperation::Extension(extension) = instruction.operation() else { return None };
            let GpuOperation::Tmem(access) = extension.operation() else { return None };
            let &[source, destination] = instruction.inputs() else { return None };
            if access.operation() != TmemOperation::Store {
                return None;
            }
            let parameter = plan.matrix.direct.get(&ValueId::new(first.region(), source))?;
            Some((destination, values[parameter.index()].as_ref()?.reference(), access.slice(1)?))
        };
        let (owner, left, a) = store(first.index())?;
        let (other, right, b) = store(first.index() + 1)?;
        let Lowered::Tmem(destination) = values[owner.index()].as_ref()? else { return None };

        // A full row of an accumulator uses one native column per element. Bound the group to 128 words per
        // thread so a wide tile cannot keep the inputs of a second wide tile live before the wait.
        if owner != other
            || destination.input_type.is_some()
            || destination.half_rows
            || a.columns() + b.columns() > 128
            || a.start() < b.start() + b.columns() && b.start() < a.start() + a.columns()
        {
            return None;
        }
        Some((destination, [(left, a), (right, b)]))
    }

    /// The slices have separate initialization checks in the source program. The native stores publish one
    /// write to their common allocation, so the same wait and block barrier cover all of their columns.
    pub(super) fn tmem_store_slices(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        destination: &Tmem<'c, 't>,
        tiles: [(&Reference<'c, 't>, TmemSlice); 2],
    ) -> Result<(), Error> {
        self.tmem_write_sum(block, destination, |lowering, body, _| {
            for (source, slice) in tiles {
                let start = usize::from(slice.start());
                let tile = lowering.tmem_slice(body, destination, start, usize::from(slice.columns()))?;
                let (_, row, base) = lowering.tmem_row(body, source, &tile)?;
                lowering.tmem_store_rows(body, source, &tile, row, base)?;
            }
            Ok(())
        })
    }

    /// Stores an array in tensor memory, one row per computation thread, or half of a row if the block owns 64 rows.
    ///
    /// Each 32-bit column receives one `F32` element, two `F16` or `BF16` elements or four 8-bit elements of a matrix
    /// input, or one element of an accumulator. An `F16` accumulator element occupies the low half and the store clears
    /// the other half. Every computation thread waits for its own stores. The caller must still publish them with a
    /// block barrier before another warp can use the allocation. The barrier inside the next product issue is
    /// sufficient. This function records [`SynchronizationEvent::StoreTensorMemory`] for every thread.
    pub(super) fn tmem_store(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        source: &Reference<'c, 't>,
        destination: &Tmem<'c, 't>,
    ) -> Result<(), Error> {
        self.record_uniform_synchronization(SynchronizationEvent::StoreTensorMemory { value: destination.owner })?;

        self.with_participants(block, Participants::Compute, |lowering, body| {
            let (_, row, base) = lowering.tmem_row(body, source, destination)?;

            // Order the overwrite after earlier readers. The wait covers every store issued by this thread.
            lowering.tmem_fence(body, Tcgen05FenceKind::After)?;
            lowering.tmem_store_rows(body, source, destination, row, base)?;
            lowering.tmem_complete(body, Tcgen05WaitKind::Store)?;
            lowering.tmem_fence(body, Tcgen05FenceKind::Before)
        })
    }

    /// Emits the body of [`Self::tmem_store`] for one computation thread, which writes all of its columns in groups of
    /// at most [`STORE_WIDTH`] before the block publishes the new contents.
    ///
    /// The assembler moves later loads ahead of the first store until they fill about 240 of the 255 registers of a
    /// thread. For a row of 512 columns with 32-bit elements, it then spills the thread index and the row address,
    /// which the code after the stores uses again. If the elements of a row need more than 256 registers, this function
    /// therefore loads [`STORE_WINDOW`] groups and then alternates between storing the oldest group and loading the
    /// next one behind a warp barrier. The barrier also orders memory between the threads of the warp, so the assembler
    /// does not move a load across it:
    ///
    /// ```text
    ///   load 0 to 11 │ store 0 │ barrier │ load 12 │ store 1 │ barrier │ load 13 │ ... │ load 31 │ store 20 to 31
    /// ```
    ///
    /// At most 192 registers then hold elements. The stores themselves need no barrier, since every thread of the warp
    /// already has to execute each of them. This function therefore records no synchronization event for the barrier. A
    /// block with specialized warps needs no window. There the stores sit in a branch that only the computation threads
    /// take and later code computes the row address again, so the same row does not spill.
    fn tmem_store_rows(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        source: &Reference<'c, 't>,
        destination: &Tmem<'c, 't>,
        row_start: KernelValue<'c, 't>,
        base: KernelValue<'c, 't>,
    ) -> Result<(), Error> {
        self.record_access(&source.buffer, ReferenceAccessMode::Read);
        let data_type = source.buffer.r#type.data_type();
        let elements_per_column =
            if data_type == destination.accumulation_type { 1 } else { 32 / data_type.bit_width() };
        let element = element_type(self.mlir_context, data_type)?;

        // A deferred input can include a masked load, a row normalization and a conversion. Evaluate one
        // vector at a time so the code and the number of live values do not grow with the contraction.
        if matches!(source.buffer.storage, Storage::View(_)) || source.strides[1] != 1 {
            debug_assert_eq!(elements_per_column, 2);
            debug_assert!(destination.columns.is_multiple_of(STORE_WIDTH));
            let first = self.index(block, 0)?;
            let step = self.index(block, STORE_WIDTH)?;
            return self.strided(block, first, destination.columns, step, |lowering, body, column| {
                let stride = lowering.index(body, source.strides[1] * elements_per_column)?;
                let start = lowering.row_major_index(body, column, stride, row_start)?;
                let mut elements = Vec::with_capacity(STORE_WIDTH * elements_per_column);
                for index in 0..STORE_WIDTH * elements_per_column {
                    let offset = lowering.index(body, index * source.strides[1])?;
                    let index = append(body, arith::addi(start, offset, lowering.location)?)?;
                    elements.push(lowering.load(body, &source.buffer, index)?);
                }

                let source = lowering.register_vector(body, &elements, data_type)?;
                let arguments = BitCastArguments { source, result_type: lowering.tmem_words(STORE_WIDTH)? };
                let words = append(body, vector::bit_cast(arguments, lowering.location)?)?;
                let integer = lowering.mlir_context.signless_integer_type(32);
                let offset = append(body, arith::index_castui(column, integer, lowering.location)?)?;
                let address = append(body, arith::addi(base, offset, lowering.location)?)?;
                lowering.tmem_store_vector(body, address, 0, words)
            });
        }

        let registers = destination.columns * elements_per_column * data_type.bit_width() / 32;
        let window = if registers > 256 && !self.specialized { STORE_WINDOW } else { 1 };
        let mut pending = VecDeque::with_capacity(window);

        for group in column_groups(destination.columns, STORE_WIDTH) {
            if pending.len() == window
                && let Some((start, words)) = pending.pop_front()
            {
                self.tmem_store_vector(block, base, start, words)?;
                if window > 1 {
                    let lanes = self.integer(block, 32, u64::from(u32::MAX))?;
                    block.append_operation(nvvm::bar_warp_sync(&[lanes], &[], &[], false, self.location)?)?;
                }
            }

            let dimensions = [VectorTypeDimension::Fixed(group.len() * elements_per_column)];
            let values = self.mlir_context.vector_type(element, &dimensions, self.location)?;
            let words = self.tmem_words(group.len())?;

            let offset = self.index(block, group.start * elements_per_column)?;
            let index = append(block, arith::addi(row_start, offset, self.location)?)?;
            let source = append(
                block,
                vector::load(
                    LoadArguments {
                        base: source.buffer.memref(),
                        indices: vec![index],
                        result_type: values.as_ref(),
                        non_temporal: None,
                        alignment: None,
                    },
                    self.location,
                )?,
            )?;
            let bits = if data_type == DataType::F16 && elements_per_column == 1 {
                let half = self.mlir_context.signless_integer_type(16);
                let halves = self.mlir_context.vector_type(half, &dimensions, self.location)?;
                let halves = append(block, arith::bitcast(source, halves, self.location)?)?;
                append(block, arith::extui(halves, words, self.location)?)?
            } else {
                let arguments = BitCastArguments { source, result_type: words };
                append(block, vector::bit_cast(arguments, self.location)?)?
            };
            pending.push_back((group.start, bits));
        }

        for (start, words) in pending {
            self.tmem_store_vector(block, base, start, words)?;
        }

        Ok(())
    }

    /// Issues an asynchronous store of packed 32-bit columns to the calling thread's row.
    ///
    /// All 32 threads of a warp must execute the emitted `tcgen05.st.32x32b` together. The caller completes all stores
    /// with [`Self::tmem_complete`] before publishing the rows of this warp.
    ///
    /// # Parameters
    ///
    ///   - `base`: 32-bit address of the first row of this warp, as returned by [`Self::tmem_lane`].
    ///   - `start`: Number of columns to skip from `base`.
    ///   - `values`: Vector of 32-bit words with one word per column.
    pub(super) fn tmem_store_vector(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        base: KernelValue<'c, 't>,
        start: usize,
        values: KernelValue<'c, 't>,
    ) -> Result<(), Error> {
        let address = self.tmem_address(block, base, start)?;
        let shape = self.mlir_context.nvvm_tcgen05_ld_st_shape_attribute(Tcgen05LdStShape::Shape32x32b)?;
        block.append_operation(nvvm::tcgen05_st(
            &[address, values],
            &[],
            &[("shape", shape.as_ref())],
            false,
            self.location,
        )?)?;
        Ok(())
    }

    /// Seeds the entire sum with its initial values before the loop, including when its trip count is zero.
    ///
    /// Each computation thread writes its own row. A final block barrier publishes the sum. This function records
    /// [`SynchronizationEvent::StoreTensorMemory`] for every thread.
    pub(super) fn tmem_initialize_sum(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        sum: &Tmem<'c, 't>,
        initial: &Initializer,
        values: &[Option<Lowered<'c, 't>>],
    ) -> Result<(), Error> {
        self.tmem_write_sum(block, sum, |lowering, body, lane| {
            lowering.initialize_matrix(body, lane, 0, initial, values)
        })
    }

    /// Scales a completed product and adds it to its slice of the resident sum.
    ///
    /// Each computation thread loads its row of the product, multiplies it by its row factor and then by the column
    /// factors, adds the previous sum and stores the result. The two multiplications round separately. The caller must
    /// have waited for the product. A final block barrier publishes the sum and frees the columns of `source` for the
    /// next product. This function records the loads of `source` and one [`SynchronizationEvent::StoreTensorMemory`] of
    /// `sum` for every thread.
    ///
    /// # Parameters
    ///
    ///   - `source`: Columns that hold the completed product.
    ///   - `sum`: Complete resident sum.
    ///   - `start`: First column of the sum that corresponds to column zero of the product.
    ///   - `row`: One `F32` factor per row.
    ///   - `column`: One `F32` factor per column of the sum.
    pub(super) fn tmem_update_sum(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        source: &Tmem<'c, 't>,
        sum: &Tmem<'c, 't>,
        start: usize,
        row: &Buffer<'c, 't>,
        column: &Buffer<'c, 't>,
    ) -> Result<(), Error> {
        debug_assert!(start + source.columns <= sum.columns);
        self.record_tmem_load(source)?;
        self.tmem_write_sum(block, sum, |lowering, body, lane| {
            let location = lowering.location;
            let product = lowering.tmem_row_base(body, source)?;
            let row = lowering.load(body, row, lowering.thread)?;
            let row = lowering.broadcast_vector(body, row, LOAD_WIDTH)?;
            for offset in (0..source.columns).step_by(LOAD_WIDTH) {
                let index = lowering.index(body, start + offset)?;
                lowering.record_access(column, ReferenceAccessMode::Read);
                let factors = append(
                    body,
                    vector::load(
                        LoadArguments {
                            base: column.memref(),
                            indices: vec![index],
                            result_type: row.r#type()?,
                            non_temporal: None,
                            alignment: None,
                        },
                        location,
                    )?,
                )?;

                let values = lowering.tmem_load_vector(body, product, offset, LOAD_WIDTH)?;
                let values = append(body, arith::mulf(values, row, location)?)?;
                let values = append(body, arith::mulf(values, factors, location)?)?;
                let previous = lowering.tmem_load_vector(body, lane, start + offset, LOAD_WIDTH)?;
                let updated = append(body, arith::addf(previous, values, location)?)?;
                let words = lowering.tmem_pack_vector(body, updated, DataType::F32, LOAD_WIDTH)?;
                lowering.tmem_store_vector(body, lane, start + offset, words)?;
            }

            Ok(())
        })
    }

    /// Streams the complete sum from tensor memory to the outputs of the epilogue.
    ///
    /// Each computation thread loads and stores its own row. The final block barrier orders all of these loads before
    /// the caller can release the columns. This function records one [`SynchronizationEvent::LoadTensorMemory`] per
    /// computation thread.
    pub(super) fn tmem_store_sum(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        sum: &Tmem<'c, 't>,
        outputs: &Epilogue,
        values: &[Option<Lowered<'c, 't>>],
    ) -> Result<(), Error> {
        self.record_tmem_load(sum)?;
        self.with_participants(block, Participants::Compute, |lowering, body| {
            let lane = lowering.tmem_row_base(body, sum)?;
            lowering.tmem_fence(body, Tcgen05FenceKind::After)?;
            lowering.store_outputs(body, lane, None, outputs, &[], values)?;
            lowering.tmem_fence(body, Tcgen05FenceKind::Before)
        })?;
        self.barrier(block)
    }

    /// Runs `write` on the computation threads to replace the contents of the sum, then publishes all rows together.
    ///
    /// The last argument of `write` is the 32-bit address of the first row of the calling warp. `write` may read the
    /// sum before it overwrites it because each warp owns its rows and completes each load with `wait::ld` before
    /// overwriting the same columns. The update therefore counts as one [`SynchronizationEvent::StoreTensorMemory`].
    /// The stores complete before the final block barrier, so another warp can then reuse the allocation.
    fn tmem_write_sum(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        sum: &Tmem<'c, 't>,
        write: impl FnOnce(&mut Self, &mut DetachedBlock<'c, 't>, KernelValue<'c, 't>) -> Result<(), Error>,
    ) -> Result<(), Error> {
        self.record_uniform_synchronization(SynchronizationEvent::StoreTensorMemory { value: sum.owner })?;
        self.with_participants(block, Participants::Compute, |lowering, body| {
            let lane = lowering.tmem_row_base(body, sum)?;
            lowering.tmem_fence(body, Tcgen05FenceKind::After)?;
            write(lowering, body, lane)?;
            lowering.tmem_complete(body, Tcgen05WaitKind::Store)?;
            lowering.tmem_fence(body, Tcgen05FenceKind::Before)
        })?;
        self.barrier(block)
    }

    /// Emits `tcgen05.wait`, which completes the outstanding tensor memory loads or stores of the calling thread. Other
    /// threads still need a tensor memory fence and a barrier before they can rely on the result.
    pub(super) fn tmem_complete(&self, block: &mut DetachedBlock<'c, 't>, kind: Tcgen05WaitKind) -> Result<(), Error> {
        let wait = self.mlir_context.nvvm_tcgen05_wait_kind_attribute(kind)?;
        block.append_operation(nvvm::tcgen05_wait(&[], &[], &[("kind", wait.as_ref())], false, self.location)?)?;
        Ok(())
    }

    /// Converts a vector of `F32` values to the 32-bit words of `columns` tensor memory columns.
    ///
    /// With `F32`, each word holds one value. With `F16` or `BF16`, this function rounds `2 * columns` values to
    /// `data_type` and packs two of them into each word, with the earlier element in the low half.
    pub(super) fn tmem_pack_vector(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        floats: KernelValue<'c, 't>,
        data_type: DataType,
        columns: usize,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let (_, words) = self.tmem_round_and_pack(block, floats, data_type, columns)?;
        Ok(words)
    }

    /// Returns both the values in the destination precision and their packed representation. A second output
    /// that widens the first must extend the rounded values, even when the accumulator is still in registers.
    fn tmem_round_and_pack(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        floats: KernelValue<'c, 't>,
        data_type: DataType,
        columns: usize,
    ) -> Result<(KernelValue<'c, 't>, KernelValue<'c, 't>), Error> {
        let source = if data_type == DataType::F32 {
            floats
        } else {
            let element = element_type(self.mlir_context, data_type)?;
            let dimensions = [VectorTypeDimension::Fixed(2 * columns)];
            let packed = self.mlir_context.vector_type(element, &dimensions, self.location)?;
            append(block, arith::truncf(floats, packed, self.location)?)?
        };
        let result_type = self.tmem_words(columns)?;
        let words = append(block, vector::bit_cast(BitCastArguments { source, result_type }, self.location)?)?;
        Ok((source, words))
    }

    /// Reads `columns` consecutive 32-bit words from global memory, starting at element `index` of the input
    /// allocation. The caller must have proven that this element is 16-byte aligned.
    pub(super) fn load_global_vector(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        source: &Reference<'c, 't>,
        index: KernelValue<'c, 't>,
        columns: usize,
    ) -> Result<KernelValue<'c, 't>, Error> {
        self.record_access(&source.buffer, ReferenceAccessMode::Read);
        let bytes = ArrayAddressing::element_byte_width_for_data_type(source.buffer.r#type.data_type());
        let pointer = self.element_pointer(block, source.buffer.memref(), index, bytes, 1)?;
        append(block, llvm::load(pointer, self.tmem_words(columns)?, Some(16), false, self.location)?)
    }

    /// Writes packed 32-bit words to global memory, starting at element `index` of the output allocation. The caller
    /// must preserve the alignment of a complete tile row up to 16 bytes.
    pub(super) fn store_global_vector(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        destination: &Reference<'c, 't>,
        index: KernelValue<'c, 't>,
        values: KernelValue<'c, 't>,
    ) -> Result<(), Error> {
        self.record_access(&destination.buffer, ReferenceAccessMode::Write);
        let bytes = ArrayAddressing::element_byte_width_for_data_type(destination.buffer.r#type.data_type());
        let pointer = self.element_pointer(block, destination.buffer.memref(), index, bytes, 1)?;

        // Converting a packed `F32` input to `F16` or `BF16` can leave only eight bytes of alignment between rows.
        let row_bytes = destination.shape.last().unwrap() * bytes;
        let alignment = 1 << row_bytes.trailing_zeros().min(4);
        block.append_operation(llvm::store(values, pointer, Some(alignment), false, self.location)?)?;
        Ok(())
    }

    /// Returns the vector type of the 32-bit words that one thread moves in a native transfer. The number of columns
    /// must be a power of two up to 128.
    pub(super) fn tmem_words(&self, columns: usize) -> Result<TypeRef<'c, 't>, Error> {
        debug_assert!(columns.is_power_of_two() && columns <= 128);
        let integer = self.mlir_context.signless_integer_type(32);
        Ok(self
            .mlir_context
            .vector_type(integer, &[VectorTypeDimension::Fixed(columns)], self.location)?
            .as_ref())
    }

    /// Releases a complete allocation after every thread has completed its tensor memory loads. No barrier has to
    /// follow. Warp zero also executes the next allocation, which is synchronous like the release (PTX ISA 9.5
    /// §9.7.18.6.1), and [Issue Granularity] in the PTX ISA lets warps exit directly after `tcgen05.dealloc`.
    ///
    /// The caller must have waited for every product and scale copy that uses the allocation. A block barrier joins the
    /// last readers before warp zero emits `tcgen05.dealloc`. In a pair, a second barrier also joins the readers of the
    /// other block. The simulator checks both barriers. This function records one
    /// [`SynchronizationEvent::ReleaseTensorMemory`] for each of the 32 threads of warp zero in every block.
    ///
    /// [Issue Granularity]: https://docs.nvidia.com/cuda/parallel-thread-execution/#tcgen05-issue-granularity
    pub(super) fn tmem_release(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        value: &Tmem<'c, 't>,
    ) -> Result<(), Error> {
        self.barrier(block)?;
        self.record_store(StoreAction::Release);
        for thread in 0..32 {
            self.record_synchronization(
                None,
                thread,
                SynchronizationEvent::ReleaseTensorMemory { value: value.owner },
            )?;
        }
        self.tmem_deallocate(block, value.address, allocation_width(value.columns))
    }

    /// Releases the single allocation of a pipeline, which [`Self::tmem_allocate_columns`] created. It first joins the
    /// final readers like [`Self::tmem_release`] but does not record the lifetime of the columns.
    pub(super) fn tmem_release_columns(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        base: KernelValue<'c, 't>,
        columns: usize,
    ) -> Result<(), Error> {
        self.barrier(block)?;
        let address = append(block, llvm::inttoptr(base, self.mlir_context.llvm_pointer_type(6)?, self.location)?)?;
        self.tmem_deallocate(block, address, columns)
    }

    /// Emits `tcgen05.dealloc` in the allocating warp of each block.
    fn tmem_deallocate(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        address: KernelValue<'c, 't>,
        columns: usize,
    ) -> Result<(), Error> {
        self.record_pair_event(SynchronizationEvent::DeallocateTensorColumns)?;
        self.with_participants(block, self.allocation_participants(), |lowering, body| {
            let group = lowering.mlir_context.nvvm_cta_group_kind_attribute(lowering.tmem_group())?;
            let exclusive = lowering.mlir_context.boolean_attribute(columns > 512);
            let columns = lowering.integer(body, 32, columns as u64)?;
            body.append_operation(nvvm::tcgen05_dealloc(
                &[address, columns],
                &[],
                &[("group", group.as_ref()), ("isExclusive", exclusive.as_ref())],
                false,
                lowering.location,
            )?)?;
            Ok(())
        })
    }

    /// Gives up the allocation permit of the block. Call this once, at the end of the launch in `block`.
    ///
    /// Tensor memory belongs to a processor, which can run several blocks. Only the block with the permit can allocate,
    /// so the others wait until it gives up the permit with `tcgen05.relinquish_alloc_permit`. It cannot allocate
    /// afterward, no matter which of its threads would do so, but its columns stay valid ([PTX ISA 9.5] §9.7.18.7.1).
    ///
    /// The allocating warp executes the instruction right after its last allocation. If that is in a loop or branch,
    /// the block could allocate again or not at all, and that warp executes the instruction at the end. No barrier
    /// follows in either case because the instruction is synchronous (§9.7.18.6.1).
    ///
    /// [PTX ISA 9.5]: https://docs.nvidia.com/cuda/parallel-thread-execution/#tcgen05-alloc-dealloc-relinquish-alloc-permit-instructions
    pub(super) fn tmem_relinquish(&mut self, block: &mut DetachedBlock<'c, 't>) -> Result<(), Error> {
        let relinquish = |group: AttributeRef<'c, 't>| {
            nvvm::tcgen05_relinquish_alloc_permit(&[], &[], &[("group", group)], false, self.location)
        };

        if let Some(allocation) = self.last_allocation
            && let Some(branch) = allocation.parent_operation()?
            && branch.parent_block()? == Some(block.as_ref())
        {
            let relinquish = relinquish(allocation.attribute("group")?.unwrap())?;
            allocation.parent_block()?.unwrap().insert_operation_after(relinquish, Some(allocation))?;
            return Ok(());
        }

        let group = self.mlir_context.nvvm_cta_group_kind_attribute(self.tmem_group())?;
        let relinquish = relinquish(group.as_ref())?;
        self.with_participants(block, self.allocation_participants(), |_, body| {
            body.append_operation(relinquish)?;
            Ok(())
        })
    }

    /// Returns the element index of a logical row and column of a window in the buffer that the window refers to. The
    /// result includes the offset and both strides of the window.
    fn tmem_source_index(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        window: &Reference<'c, 't>,
        row: KernelValue<'c, 't>,
        mut column: KernelValue<'c, 't>,
    ) -> Result<KernelValue<'c, 't>, Error> {
        if window.strides[1] != 1 {
            let stride = self.index(block, window.strides[1])?;
            column = append(block, arith::muli(column, stride, self.location)?)?;
        }
        let stride = self.index(block, window.strides[0])?;
        let index = self.row_major_index(block, row, stride, column)?;
        append(block, arith::addi(window.offset, index, self.location)?)
    }

    /// Packs this block's portion of an input into shared memory, with the contraction dimension varying fastest.
    ///
    /// The computation threads write the elements in 8-row atoms. Each row holds one swizzle group. In a cluster, each
    /// block packs its half of the major axis. The caller must publish the stores with a proxy fence and a block
    /// barrier before a product can read them. This function records only the reads of a source that an asynchronous
    /// copy filled.
    ///
    /// # Parameters
    ///
    ///   - `window`: Rank-2 source matrix.
    ///   - `transport`: Shared buffer that receives the packed elements.
    ///   - `major_axis`: Axis of `window` that corresponds to output rows (for the left-hand side input) or output
    ///     columns (for the right-hand side input). The other axis is the contraction.
    ///   - `swizzle`: Bytes per atom row, 16 for narrow copies, 64 for a sparse product's right input and 32 otherwise.
    ///   - `signs`: Scale signs to fold into packed `NVFP4` elements, as one byte per scale.
    pub(super) fn tmem_pack(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        window: &Reference<'c, 't>,
        transport: KernelValue<'c, 't>,
        major_axis: usize,
        swizzle: usize,
        signs: Option<&ScaleSigns<'c, 't>>,
    ) -> Result<(), Error> {
        self.tmem_pack_matrix(block, window, transport, major_axis, swizzle, signs, window.shape[1 - major_axis])
    }

    /// Packs a matrix with the given logical contraction. Only a complete, row-major left input can hold several
    /// logical rows in a physical row. Each vector stays in one logical row because its width divides the contraction.
    #[allow(clippy::too_many_arguments)]
    fn tmem_pack_matrix(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        window: &Reference<'c, 't>,
        transport: KernelValue<'c, 't>,
        major_axis: usize,
        swizzle: usize,
        signs: Option<&ScaleSigns<'c, 't>>,
        contraction: usize,
    ) -> Result<(), Error> {
        let element_bytes = window.buffer.r#type.data_type().bit_width() / 8;
        let source = &window.buffer;
        let deferred = matches!(source.storage, Storage::View(_));
        if deferred {
            for plan in &mut self.synchronization {
                plan.describe_matrix_input(source.owner, &source.r#type);
            }
        }

        // Either input can be a transposed view. Load along its contiguous axis and scatter the vector into
        // separate packed rows when its elements belong to different output rows or columns.
        let contraction_minor = window.strides[1 - major_axis] == 1;
        let rows_per_major = window.shape[1 - major_axis] / contraction;
        debug_assert!(rows_per_major == 1 || (major_axis == 0 && contraction_minor && signs.is_none()));
        let local_major = window.shape[major_axis] * rows_per_major / if self.pair_rank.is_some() { 2 } else { 1 };
        let local_columns = if contraction_minor { contraction } else { local_major };

        // The swizzle preserves each 16-byte sector. Contiguous `MXFP8` rows can move a whole sector at a time. An
        // `NVFP4` block shares one sign across at least half a sector. Whole input windows preserve both alignments.
        let vector_width = if deferred {
            1
        } else if element_bytes == 1 {
            let width = if signs.is_some() { 8 } else { 16 };
            if contraction_minor && window.strides[major_axis].is_multiple_of(width) { width } else { 1 }
        } else if contraction_minor {
            16 / element_bytes
        } else if window.strides[major_axis] == 1 {
            4
        } else {
            1
        };

        let alignment = (element_bytes == 1 && vector_width > 1).then(|| {
            self.mlir_context
                .integer_attribute(self.mlir_context.signless_integer_type(64), vector_width as i64)
        });

        // A store has to wait for its own load, and a loop with one element per iteration would also delay the next
        // load until then. Group rounds of the threads so that their loads from global memory are in flight together.
        // The limit of four rounds is a register budget of at most 16 live words. Only `F16` and `BF16` inputs form
        // groups because the effect on the vectors and signs of the other types has not been measured.
        // Channel groups can read full contraction tiles through views. Group those scalar loads too.
        // Elsewhere, keep view loops small because each element can require several operations and branches.
        let count = local_major * contraction / vector_width;
        let rounds = if element_bytes == 2 && (!deferred || self.first_channel.is_some()) {
            (2..=4).rev().find(|rounds| count.is_multiple_of(128 * rounds)).unwrap_or(1)
        } else {
            1
        };

        self.with_participants(block, Participants::Compute, |lowering, body| {
            lowering.strided_rounds(body, count, 128, 1, rounds, None, |lowering, body, indices| {
                let element = element_type(lowering.mlir_context, source.r#type.data_type())?;
                let mut loaded = Vec::with_capacity(indices.len());
                for &index in indices {
                    let index = if vector_width == 1 {
                        index
                    } else {
                        let stride = lowering.index(body, vector_width)?;
                        append(body, arith::muli(index, stride, lowering.location)?)?
                    };

                    let width = lowering.index(body, local_columns)?;
                    let row = append(body, arith::divui(index, width, lowering.location)?)?;
                    let column = append(body, arith::remui(index, width, lowering.location)?)?;
                    let (major, reduction) = if contraction_minor { (row, column) } else { (column, row) };
                    let swizzled =
                        lowering.swizzled_index(body, major, reduction, contraction, element_bytes, swizzle)?;

                    let source_major = if let Some(rank) = lowering.pair_rank {
                        let extent = lowering.index(body, local_major)?;
                        let offset = append(body, arith::muli(rank, extent, lowering.location)?)?;
                        append(body, arith::addi(major, offset, lowering.location)?)?
                    } else {
                        major
                    };

                    let (source_row, source_column) =
                        if major_axis == 0 { (source_major, reduction) } else { (reduction, source_major) };
                    let source_index = if rows_per_major == 1 {
                        lowering.tmem_source_index(body, window, source_row, source_column)?
                    } else {
                        let start = lowering.reshaped_row(body, window, source_row, contraction)?;
                        append(body, arith::addi(start, source_column, lowering.location)?)?
                    };
                    lowering.record_access(source, ReferenceAccessMode::Read);

                    let mut value = if vector_width == 1 {
                        lowering.load(body, source, source_index)?
                    } else {
                        let dimensions = [VectorTypeDimension::Fixed(vector_width)];
                        let vector = lowering.mlir_context.vector_type(element, &dimensions, lowering.location)?;
                        append(
                            body,
                            vector::load(
                                LoadArguments {
                                    base: source.memref(),
                                    indices: vec![source_index],
                                    result_type: vector.as_ref(),
                                    non_temporal: None,
                                    alignment,
                                },
                                lowering.location,
                            )?,
                        )?
                    };

                    // XOR the scale sign into both `E2M1` nibbles of each byte, including signed zeros.
                    if let Some(signs) = signs {
                        let block_bytes = lowering.index(body, contraction / signs.blocks)?;
                        let scale_column = append(body, arith::divui(source_column, block_bytes, lowering.location)?)?;
                        let scale_index = signs.index(lowering, body, source_row, scale_column)?;
                        let sign = lowering.load(body, &signs.buffer, scale_index)?;
                        let shift = lowering.integer(body, 8, 4)?;
                        let low_sign = append(body, arith::shrui(sign, shift, lowering.location)?)?;
                        let mask = append(body, arith::ori(sign, low_sign, lowering.location)?)?;
                        let mask =
                            if vector_width > 1 { lowering.broadcast_vector(body, mask, vector_width)? } else { mask };
                        value = append(body, arith::xori(value, mask, lowering.location)?)?;
                    }

                    loaded.push((major, reduction, swizzled, value));
                }

                for (major, reduction, swizzled, value) in loaded {
                    if vector_width == 1 {
                        body.append_operation(memref::store(
                            value,
                            transport,
                            &[swizzled],
                            false,
                            None,
                            lowering.location,
                        )?)?;
                    } else if contraction_minor {
                        body.append_operation(vector::store(
                            StoreArguments {
                                value_to_store: value,
                                base: transport,
                                indices: vec![swizzled],
                                non_temporal: None,
                                alignment,
                            },
                            lowering.location,
                        )?)?;
                    } else {
                        for element_index in 0..vector_width {
                            let offset = lowering.integer(body, 32, element_index as u64)?;
                            let value =
                                append(body, llvm::extract_element(value, offset, element, lowering.location)?)?;
                            let index = if element_index == 0 {
                                swizzled
                            } else {
                                let offset = lowering.index(body, element_index)?;
                                let major = append(body, arith::addi(major, offset, lowering.location)?)?;
                                lowering.swizzled_index(body, major, reduction, contraction, element_bytes, swizzle)?
                            };

                            body.append_operation(memref::store(
                                value,
                                transport,
                                &[index],
                                false,
                                None,
                                lowering.location,
                            )?)?;
                        }
                    }
                }

                Ok(())
            })
        })
    }

    /// Whether a shared result needs the rows held by the other block in its pair.
    pub(super) fn gathers_rows(&self, buffer: &Buffer<'c, 't>) -> bool {
        self.pair_rank.is_some() && matches!(buffer.storage, Storage::Shared(_))
    }

    /// Copies the peer block's rows of a shared result so that each block holds the full matrix of 256 or 128 rows.
    ///
    /// The first barrier publishes both blocks' contiguous rows and the completion barriers together. Each block
    /// then sends its half to the same offset in the peer. Without room for a completion barrier, threads instead
    /// read the peer's rows directly. Both paths join the pair before either block reuses its source rows.
    ///
    /// Each [`SynchronizationEvent::DistributedCopy`] describes one thread's share of the received rows. A bulk copy
    /// transfers their union. A single block or an output outside shared memory needs no exchange.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Invalid`] if the buffer has neither 256 nor 128 rows or if the blocks do not have 128 threads.
    pub(super) fn cluster_gather_rows(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        buffer: &Buffer<'c, 't>,
    ) -> Result<(), Error> {
        if !self.gathers_rows(buffer) {
            return Ok(());
        }

        let dimensions = shape(&buffer.r#type)?;
        if !matches!(dimensions.as_slice(), [256] | [128 | 256, _])
            || self.synchronization[0].participants().get() != 128
        {
            return Err(Error::Invalid {
                message: "cluster row replication requires 128 or 256 shared rows and 128 threads in each CTA"
                    .to_owned(),
            });
        }
        let rows_per_cta = dimensions[0] / 2;

        // Dense shared allocations start on a 16-byte boundary. The peer's half must also be aligned and
        // its byte count must fit in the transaction barrier's 20-bit count.
        let columns = dimensions.get(1).copied().unwrap_or(1);
        let bytes = ArrayAddressing::new(buffer.r#type.clone())?.element_byte_width();
        let span = rows_per_cta * columns * bytes;
        let received = self.row_barrier(block)?.filter(|_| span != 0 && span < 1 << 20 && span.is_multiple_of(16));
        if let Some(barrier) = received {
            self.fence_async_shared_space(block, SharedSpace::Cluster)?;
            self.initialize_barrier(block, barrier)?;
        } else {
            self.barrier(block)?;
        }

        // Two threads share each of 64 rows. The second one also copies the last element of an odd number of
        // columns, which leaves nothing for the first one if there is just one.
        let parts = 128 / rows_per_cta;
        let width = columns / parts;
        for cta_index in 0..2 {
            for thread in 0..128 {
                let row = (1 - cta_index) * rows_per_cta + thread / parts;
                let mut axes = vec![ArraySliceAxis::new(row, 1, 1)];
                if dimensions.len() == 2 {
                    let part = thread % parts;
                    axes.push(ArraySliceAxis::new(part * width, width + part * (columns % parts), 1));
                }
                let transform = ArrayReferenceTransform::Slice { axes };
                self.record_synchronization(
                    Some(cta_index),
                    thread as u32,
                    SynchronizationEvent::DistributedCopy {
                        source_block: (1 - cta_index) as u32,
                        source: (buffer.owner, transform.clone()),
                        destination: (buffer.owner, transform),
                    },
                )?;
            }
        }

        if let Some(barrier) = received {
            self.with_participants(block, Participants::FirstThread, |lowering, first| {
                let location = lowering.location;
                let word = lowering.mlir_context.signless_integer_type(32);
                let rank = append(first, arith::index_castui(lowering.pair_rank.unwrap(), word, location)?)?;
                let (_, peer) = lowering.pair_peer(first)?;
                let base = lowering.shared_address(first, buffer.memref())?;
                let base = append(first, arith::trunci(base, word, location)?)?;
                let bytes = lowering.integer(first, 32, span as u64)?;
                let address = lowering.row_major_index(first, rank, bytes, base)?;
                let source = lowering.shared_pointer_at(first, address)?;
                lowering.send_rows(first, peer, source, source, barrier, bytes)?;

                // The local wait covers the incoming bytes. Joining both blocks also retires the outgoing read.
                let zero = lowering.integer(first, 32, 0)?;
                lowering.wait_cluster_barrier(first, barrier, zero)
            })?;

            // Both blocks have accessed the shared memory of the other one, which needs the full order.
            self.global_barrier(block)?;
            return self.with_participants(block, Participants::FirstThread, |lowering, first| {
                first.append_operation(nvvm::mbarrier_inval(&[barrier], &[], &[], false, lowering.location)?)?;
                Ok(())
            });
        }

        let (peer, peer_rank) = self.pair_peer(block)?;
        let row_count = self.index(block, rows_per_cta)?;
        let row_start = append(block, arith::muli(peer, row_count, self.location)?)?;
        let row_width = self.index(block, columns)?;

        let element_bytes = self.index(block, bytes)?;
        let base = append(block, memref::extract_aligned_pointer_as_index(buffer.memref(), self.location)?)?;

        let part_width = if parts == 1 { row_width } else { self.index(block, width)? };
        self.distributed(block, 128, |lowering, body, position| {
            let (row, part) = if parts == 1 {
                (position, None)
            } else {
                let parts = lowering.index(body, parts)?;
                let row = append(body, arith::divui(position, parts, lowering.location)?)?;
                (row, Some(append(body, arith::remui(position, parts, lowering.location)?)?))
            };

            let row = append(body, arith::addi(row_start, row, lowering.location)?)?;
            let mut row_offset = append(body, arith::muli(row, row_width, lowering.location)?)?;
            let mut part_width = part_width;
            if let Some(part) = part {
                let start = append(body, arith::muli(part, part_width, lowering.location)?)?;
                row_offset = append(body, arith::addi(row_offset, start, lowering.location)?)?;
                if !columns.is_multiple_of(parts) {
                    part_width = append(body, arith::addi(part_width, part, lowering.location)?)?;
                }
            }

            let zero = lowering.index(body, 0)?;
            let one = lowering.index(body, 1)?;
            let mut copy =
                lowering.mlir_context.block(&[(lowering.mlir_context.index_type().as_ref(), lowering.location)]);
            let column = copy.argument(0)?.as_ref();
            let index = append(&mut copy, arith::addi(row_offset, column, lowering.location)?)?;

            let offset = append(&mut copy, arith::muli(index, element_bytes, lowering.location)?)?;
            let address = append(&mut copy, arith::addi(base, offset, lowering.location)?)?;
            let address = append(
                &mut copy,
                arith::index_castui(address, lowering.mlir_context.signless_integer_type(64), lowering.location)?,
            )?;
            let address = append(
                &mut copy,
                llvm::inttoptr(address, lowering.mlir_context.llvm_pointer_type(3)?, lowering.location)?,
            )?;
            let address = append(
                &mut copy,
                nvvm::mapa(
                    &[address, peer_rank],
                    &[lowering.mlir_context.llvm_pointer_type(7)?.as_ref()],
                    &[],
                    false,
                    lowering.location,
                )?,
            )?;

            let value = append(
                &mut copy,
                llvm::load(
                    address,
                    element_type(lowering.mlir_context, buffer.r#type.data_type())?,
                    Some(bytes as i64),
                    false,
                    lowering.location,
                )?,
            )?;

            lowering.store(&mut copy, buffer, index, value)?;

            copy.append_operation(scf::r#yield(&[], lowering.location)?)?;
            body.append_operation(scf::r#for(zero, part_width, one, &[], false, copy.try_into()?, lowering.location)?)?;

            Ok(())
        })?;

        // Each block has read the shared memory of the other one, which needs the full order.
        self.global_barrier(block)
    }

    /// Publishes the packed inputs and returns a pointer to the completion barrier that tracks this issue.
    ///
    /// Thread zero of each block initializes the barrier in `slot` for one arrival. Every thread must participate
    /// because the function ends with a block barrier and a tensor memory fence. The issuer can read all packed inputs
    /// afterward.
    pub(super) fn tmem_issue_barrier(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        slot: KernelValue<'c, 't>,
    ) -> Result<KernelValue<'c, 't>, Error> {
        // Initialization fences shared stores into the asynchronous proxy before the blocks synchronize. A separate
        // tensor memory fence orders the next asynchronous write after loads by other warps, even when a scale copy
        // targets columns recycled from a previous accumulator.
        let barrier = self.shared_pointer(block, slot)?;
        self.record_first_thread(SynchronizationEvent::ResetCompletionBarrier)?;
        self.initialize_barrier(block, barrier)?;
        self.tmem_fence(block, Tcgen05FenceKind::After)?;
        Ok(barrier)
    }

    /// Emits `tcgen05.fence`, which orders asynchronous tensor memory operations across a thread synchronization point.
    ///
    /// [`nvvm::Tcgen05FenceKind::Before`] goes between earlier tensor memory operations and the barrier that publishes
    /// them. [`nvvm::Tcgen05FenceKind::After`] goes between a barrier and the tensor memory operations that depend on
    /// it. The fence does not wait for completion and does not cover ordinary shared memory accesses.
    pub(super) fn tmem_fence(&self, block: &mut DetachedBlock<'c, 't>, kind: Tcgen05FenceKind) -> Result<(), Error> {
        block.append_operation(nvvm::tcgen05_fence(
            &[],
            &[],
            &[("kind", self.mlir_context.nvvm_tcgen05_fence_kind_attribute(kind)?.as_ref())],
            false,
            self.location,
        )?)?;
        Ok(())
    }

    /// Returns the native block group of the tensor memory instructions. The group is `cta_group::2` while the lowering
    /// cooperates with a peer block and `cta_group::1` otherwise.
    pub(super) fn tmem_group(&self) -> CtaGroupKind {
        if self.pair_rank.is_some() { CtaGroupKind::Cta2 } else { CtaGroupKind::Cta1 }
    }

    /// Records an operation of the tensor issuer in each participating block. The first thread represents
    /// the issuing warp even when the warp elects its issuer at run time.
    fn tmem_issue_event(&mut self, event: SynchronizationEvent) -> Result<(), Error> {
        let thread = tensor_issuer(self.synchronization[0].participants().get());
        self.record_synchronization(None, thread, event)
    }

    /// Returns the 64-bit descriptor of a shared buffer that [`Self::tmem_pack`] filled, where each row holds
    /// `row_bytes` contraction bytes. See [`matrix_descriptor`] for the individual fields.
    fn tmem_descriptor(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        value: KernelValue<'c, 't>,
        row_bytes: usize,
        swizzle: usize,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let fields = matrix_descriptor(row_bytes, swizzle);
        if self.first_channel.is_some() {
            // Keep only the shared address live across the loop. Otherwise LLVM can hoist a separate
            // 64-bit descriptor for each step of each product in the group.
            let address = append(block, memref::extract_aligned_pointer_as_index(value, self.location)?)?;
            let word = self.mlir_context.signless_integer_type(32);
            let address = append(block, arith::index_castui(address, word, self.location)?)?;
            let address = self.product_address(block, address)?;
            self.tmem_descriptor_at(block, address, fields)
        } else {
            self.mma_descriptor(block, value, fields)
        }
    }

    /// Combines the 32-bit shared byte address of a product input with its descriptor fields into a 64-bit descriptor.
    /// The address must be a multiple of 16 bytes because the descriptor stores it in 16-byte units.
    pub(super) fn tmem_descriptor_at(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        address: KernelValue<'c, 't>,
        fields: u64,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let address =
            append(block, arith::extui(address, self.mlir_context.signless_integer_type(64), self.location)?)?;
        self.mma_descriptor_at(block, address, fields)
    }

    /// Returns the number of output rows of `tensor` in each block. If it is 64, also returns the number of consecutive
    /// threads that hold the same half of their rows. The module documentation shows both layouts. After such a run,
    /// the next threads hold the other half of the same rows.
    fn row_layout(&self, tensor: &Tmem<'c, 't>) -> (usize, usize) {
        match (tensor.half_rows, self.pair_rank) {
            (false, _) => (128, 128),
            (true, None) => (64, 16),
            (true, Some(_)) => (64, 64),
        }
    }

    /// Returns the logical row of the calling thread, the index in `array` of its first element in that row and the
    /// 32-bit tensor memory address shared by its warp. In a cluster, the rows of the second block follow those of the
    /// first. If a block owns 64 rows, two threads hold the halves of each row.
    pub(super) fn tmem_row(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        array: &Reference<'c, 't>,
        tensor: &Tmem<'c, 't>,
    ) -> Result<(KernelValue<'c, 't>, KernelValue<'c, 't>, KernelValue<'c, 't>), Error> {
        let width = self.index(block, array.strides[0])?;
        let (rows, run) = self.row_layout(tensor);
        let mut row = self.thread;
        let mut half = None;
        if tensor.half_rows {
            let run = self.index(block, run)?;
            let two = self.index(block, 2)?;
            let position = append(block, arith::remui(row, run, self.location)?)?;
            let index = append(block, arith::divui(row, run, self.location)?)?;
            let pair = append(block, arith::divui(index, two, self.location)?)?;
            half = Some(append(block, arith::remui(index, two, self.location)?)?);
            row = self.row_major_index(block, pair, run, position)?;
        }
        if let Some(rank) = self.pair_rank {
            let rows = self.index(block, rows)?;
            let offset = append(block, arith::muli(rank, rows, self.location)?)?;
            row = append(block, arith::addi(row, offset, self.location)?)?;
        }

        let row_start = append(block, arith::muli(row, width, self.location)?)?;
        let mut row_start = append(block, arith::addi(array.offset, row_start, self.location)?)?;
        if let Some(half) = half {
            let columns = self.index(block, tensor.columns)?;
            row_start = self.row_major_index(block, half, columns, row_start)?;
        }

        Ok((row, row_start, self.tmem_row_base(block, tensor)?))
    }

    /// Returns the 32-bit address of the first column of `tensor` in the rows owned by the calling warp.
    pub(super) fn tmem_row_base(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        tensor: &Tmem<'c, 't>,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let integer = self.mlir_context.signless_integer_type(32);
        let base = append(block, llvm::ptrtoint(tensor.address, integer, self.location)?)?;
        self.tmem_lane(block, base)
    }

    /// Returns the 32-bit tensor memory address of the first row owned by the calling warp, at the column of `base`.
    ///
    /// Native documentation calls a tensor memory row a lane. The high 16 bits of an address select the row, so each
    /// warp advances by 32 rows at the same column. Every thread of a warp computes the same address, which the
    /// collective loads and stores require. Callers that name the result `lane` therefore hold an address and not the
    /// index of a thread or row.
    pub(super) fn tmem_lane(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        base: KernelValue<'c, 't>,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let integer = self.mlir_context.signless_integer_type(32);
        let warp_size = self.index(block, 32)?;
        let warp = append(block, arith::divui(self.thread, warp_size, self.location)?)?;

        // A dedicated computation group can start after the first four warps. Its threads still address the same four
        // intervals of 32 rows in tensor memory.
        let warp = if self.synchronization[0].participants().get() > SPECIALIZED_THREADS {
            let warps = self.index(block, 4)?;
            append(block, arith::remui(warp, warps, self.location)?)?
        } else {
            warp
        };

        let warp = append(block, arith::index_castui(warp, integer, self.location)?)?;
        let row_stride = self.integer(block, 32, 32 << 16)?;
        let warp_offset = append(block, arith::muli(warp, row_stride, self.location)?)?;
        append(block, arith::addi(base, warp_offset, self.location)?)
    }

    /// Selects the views for one instruction before removing its trailing index inputs. Only the copy or product
    /// destination and the source of a load participate in the pending-write checks.
    pub(super) fn tmem_inputs(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        matrix: &MatrixPlan,
        access: TmemAccess,
        inputs: &mut Vec<Lowered<'c, 't>>,
        literal: impl Fn(usize) -> Option<usize>,
    ) -> Result<(), Error> {
        let operation = access.operation();
        let count = operation.base_input_count();
        let tracked = if operation.accumulation().is_some() { operation.destination_index() } else { count - 1 };
        for input in 0..count {
            let Some(mut slice) = access.slice(input) else { continue };

            // A literal can select one half of a tile while the other half is still in flight. Use the same exact
            // range for the emitted address and for the synchronization check.
            let selector = match access.reference_slice(input).unwrap().index() {
                Some(index) if let Some(value) = literal(index.input) => {
                    let start = usize::from(slice.start()) + index.stride * value;
                    slice = TmemSlice::new(start as u16, slice.columns())?;
                    None
                }
                Some(index) => Some(inputs[index.input].array()),
                None => None,
            };
            let Lowered::Tmem(allocation) = &inputs[input] else { unreachable!() };

            // Map a whole number of logical elements to a whole number of native columns. Each pair of metadata
            // columns describes 64 contraction positions. The instruction descriptor selects within that pair.
            let units = if access.metadata_input() == Some(input) {
                (32, 1)
            } else if let Some(data_type) = allocation.input_type {
                (32 / data_type.bit_width(), 1)
            } else if let Some([rows, _]) = allocation.scale_shape() {
                (4, matrix.scale_copy(allocation.owner()).stride(rows))
            } else {
                (1, 1)
            };
            inputs[input] = Lowered::Tmem(self.tmem_access(block, allocation, slice, selector, units)?);

            if input == tracked && operation != TmemOperation::Store {
                for cta in &mut self.synchronization {
                    cta.record_tensor_slice(self.current_instruction.unwrap(), slice);
                }
            }
        }
        inputs.truncate(count);

        Ok(())
    }

    /// Maps a logical column selection to a native address. Matrix inputs pack several elements into one 32-bit
    /// column, whereas a group of four scales spans the words of all row tiles. Admission checks that every possible
    /// start is aligned and that both the first and the last selection fit the allocation.
    fn tmem_access(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        allocation: &Tmem<'c, 't>,
        slice: TmemSlice,
        selector: Option<&Buffer<'c, 't>>,
        (elements, columns): (usize, usize),
    ) -> Result<Tmem<'c, 't>, Error> {
        let physical = |width| usize::from(width).div_ceil(elements) * columns;
        let start = physical(slice.start());
        let mut view = self.tmem_slice(block, allocation, start, physical(slice.columns()))?;
        if let Some(([_, blocks], _, _)) = &mut view.scales {
            *blocks = slice.columns();
        }

        let mut sign_offset = None;
        if let Some((stride, count)) = slice.index() {
            let selector = self.read_scalar(block, selector.unwrap())?;
            let step = self.integer(block, 32, physical(stride) as u64)?;
            let offset = append(block, arith::muli(selector, step, self.location)?)?;
            let integer = self.mlir_context.signless_integer_type(32);
            let base = append(block, llvm::ptrtoint(view.address, integer, self.location)?)?;
            let address = append(block, arith::addi(base, offset, self.location)?)?;
            view.address =
                append(block, llvm::inttoptr(address, self.mlir_context.llvm_pointer_type(6)?, self.location)?)?;
            view.displacement = physical(stride) * usize::from(count - 1);

            // The signs remain in shared memory with one byte per logical scale.
            if view.scale_signs.is_some() {
                let step = self.integer(block, 32, u64::from(stride))?;
                let offset = append(block, arith::muli(selector, step, self.location)?)?;
                sign_offset =
                    Some(append(block, arith::index_castui(offset, self.mlir_context.index_type(), self.location)?)?);
            }
        }

        if let Some(signs) = &mut view.scale_signs {
            signs.blocks = usize::from(slice.columns());
            let start = self.index(block, usize::from(slice.start()))?;
            signs.offset = Some(match sign_offset {
                Some(offset) => append(block, arith::addi(start, offset, self.location)?)?,
                None => start,
            });
        }

        Ok(view)
    }

    /// Selects `columns` consecutive columns that begin `start` columns into the given view.
    ///
    /// The result keeps the owner and the sign storage of the allocation, so synchronization checks attribute its
    /// accesses to the same allocation.
    pub(super) fn tmem_slice(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        allocation: &Tmem<'c, 't>,
        start: usize,
        columns: usize,
    ) -> Result<Tmem<'c, 't>, Error> {
        debug_assert!(start + columns <= allocation.columns);
        let address = if start == 0 { allocation.address } else { self.tmem_offset(block, allocation.address, start)? };
        Ok(Tmem { address, first_column: allocation.first_column + start, columns, ..allocation.clone() })
    }

    /// Selects the half of a double-buffered allocation that holds one program's accumulator. The phase is
    /// uniform in both blocks. The synchronization trace describes one logical tile, so its columns start at zero
    /// in either half. The allocation kept for release still spans both halves.
    pub(super) fn tmem_half(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        allocation: &Tmem<'c, 't>,
        phase: KernelValue<'c, 't>,
        columns: usize,
    ) -> Result<Tmem<'c, 't>, Error> {
        // Native widths round up to a power of two. Only the slot stride includes the padding.
        let stride = allocation.columns / 2;
        debug_assert!(columns <= stride);
        let word = self.mlir_context.signless_integer_type(32);
        let base = append(block, llvm::ptrtoint(allocation.address, word, self.location)?)?;
        let stride = self.integer(block, 32, stride as u64)?;
        let offset = append(block, arith::muli(phase, stride, self.location)?)?;
        let address = append(block, arith::addi(base, offset, self.location)?)?;
        let pointer = self.mlir_context.llvm_pointer_type(6)?;
        let address = append(block, llvm::inttoptr(address, pointer, self.location)?)?;

        Ok(Tmem { address, columns, ..allocation.clone() })
    }

    /// Advances a tensor memory pointer by a number of columns, without applying ordinary pointer element arithmetic.
    /// Native addresses count columns, whereas pointer arithmetic would scale the offset by the element size.
    fn tmem_offset(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        address: KernelValue<'c, 't>,
        columns: usize,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let integer = self.mlir_context.signless_integer_type(32);
        let address = append(block, llvm::ptrtoint(address, integer, self.location)?)?;
        self.tmem_address(block, address, columns)
    }

    /// Converts a 32-bit tensor memory address plus a column offset to an NVVM pointer in address space `6`.
    pub(super) fn tmem_address(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        address: KernelValue<'c, 't>,
        columns: usize,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let columns = self.integer(block, 32, columns as u64)?;
        let address = append(block, arith::addi(address, columns, self.location)?)?;
        append(block, llvm::inttoptr(address, self.mlir_context.llvm_pointer_type(6)?, self.location)?)
    }
}

/// Splits `columns` consecutive columns into groups that one native load or store can transfer. The width of a group
/// is the largest power of two that is at most `maximum` and at most the number of remaining columns.
fn column_groups(columns: usize, maximum: usize) -> Vec<Range<usize>> {
    let mut groups = Vec::new();
    let mut start = 0;
    while start < columns {
        let width = maximum.min(1 << (columns - start).ilog2());
        groups.push(start..start + width);
        start += width;
    }
    groups
}

/// Returns the number of tensor memory columns between consecutive groups of four scale blocks. A group occupies four
/// columns for each started interval of 128 rows.
fn scale_stride(rows: usize) -> usize {
    4 * rows.div_ceil(128)
}

/// Returns the buffer owner and the static selection that a product reads from a matrix input, for synchronization
/// events.
///
/// With `rank`, the selection covers only the half of `major_axis` that block `rank` of the pair supplies.
/// Without it, the selection covers the whole window. Only complete windows into immutable global parameters can have a
/// runtime origin. Reserving the contiguous root covers every such origin without enumerating grid points.
pub(super) fn input_slice(
    window: &Reference<'_, '_>,
    major_axis: usize,
    rank: Option<usize>,
) -> (ValueId, ArrayReferenceTransform) {
    let axes = match &window.static_transform {
        Some(ArrayReferenceTransform::Slice { axes }) => {
            let mut axes = axes.clone();
            if let Some(rank) = rank {
                let axis = &axes[major_axis];
                let size = axis.size() / 2;
                axes[major_axis] = ArraySliceAxis::new(axis.start() + rank * size * axis.stride(), size, axis.stride());
            }
            axes
        }
        None if matches!(window.buffer.storage, Storage::Global(_)) => window
            .buffer
            .r#type
            .static_shape()
            .unwrap()
            .dimensions()
            .iter()
            .map(|extent| ArraySliceAxis::new(0, *extent, 1))
            .collect(),
        _ => unreachable!("matrix inputs are whole snapshots or complete global windows"),
    };
    (window.buffer.owner, ArrayReferenceTransform::Slice { axes })
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::num::{NonZeroU32, NonZeroUsize};

    use pretty_assertions::assert_eq;

    use ryft_core::DataType::{BF16, F8E4M3FN, F8E5M2, F8E5M3FNU, F8E8M0FNU};
    use ryft_core::{
        Add, AddOperation, Array, ArrayElement, ArrayIrType, ArrayIrValue, ArrayOperation, AtomId, Broadcast, Compare,
        Context as CoreContext, ConvertElementType, DimensionToScalar, MulOperation, ProgramError, ProjectedValue,
        ReferenceRead, ReferenceWrite, RegionId, Rem, StagingContext, Tracer as CoreTracer, Transpose, ValueProjection,
        bf16, f16,
    };
    use ryft_kernels::KernelOperation::Extension;
    use ryft_kernels::{
        BoundaryPolicy, Grid, GridAxis, KernelCallOperation, KernelCompiler, KernelCompilerConfiguration,
        KernelContextExtension, KernelDefinition, KernelOperation, KernelParameter, KernelParameterAccess,
        KernelSchedule, KernelSetting, MappingExpression, ParameterWindow,
    };
    use ryft_macros::kernel;
    use ryft_mlir::dialects::arith::IntegerComparisonPredicate;
    use ryft_mlir::dialects::nvvm::{
        CtaGroupKind, Tcgen05CpMulticast, Tcgen05CpMulticastAttributeRef, Tcgen05CpShape, Tcgen05CpShapeAttributeRef,
        Tcgen05FenceKindAttributeRef, Tcgen05LdStShape, Tcgen05WaitKind, Tcgen05WaitKindAttributeRef,
    };
    use ryft_mlir::dialects::vector::CombiningKind;
    use ryft_mlir::{BlockArgumentRef, Context, Operation, OperationRef, Region};

    #[cfg(feature = "xla")]
    use ryft_xla::{KernelCompilerBinding, Session};

    use crate::kernels::gpu::authoring::{tmem_matmul, tmem_matmul_sum, tmem_scaled_matmul, with_tmem_accumulator};
    use crate::kernels::gpu::interpretation::tests::packed_sparse_slice;
    use crate::kernels::gpu::lowering::memory::CopyRole;
    use crate::kernels::gpu::lowering::module::build;
    use crate::kernels::gpu::lowering::tests::{
        assert_serializes, completion_wait, constant_offset, deserialize, evaluate, integer_constant, is_shared,
        lowering, producer,
    };
    use crate::kernels::gpu::lowering::{Plan, SharedMemory, serialize};
    use crate::kernels::gpu::operations::GpuOperation;
    use crate::kernels::gpu::operations::GpuOperation::Tmem;
    use crate::kernels::gpu::scheduling::{LoopSchedule, LoopWork, Schedule};
    use crate::kernels::gpu::synchronization::{CtaSynchronization, SynchronizationError};
    use crate::kernels::gpu::tests::{
        is_named, named_operations, operations, sliced_scale_product, sliced_sparse_product, tmem_product,
    };
    use crate::kernels::gpu::{Accumulation, Compiler, Mma, Options};

    #[cfg(feature = "xla")]
    use crate::kernels::gpu::tests::{gpu_session, run_gpu_kernel};
    #[cfg(feature = "xla")]
    use crate::xla::MosaicGpuCustomCallAdapter;

    use super::*;

    /// Selects the element type at definition time while keeping the native `F32` accumulation contract.
    #[kernel(crate = "ryft_kernels", extension = GpuOperation)]
    fn product<T: ArrayElement>(
        #[input(data_type = T, rank = 2)] left: &Array,
        #[input(data_type = T, rank = 2)] right: &Array,
        #[output(data_type = F32, shape = [left.shape()[0], right.shape()[1]])] output: &mut Array,
    ) {
        output.store(tmem_matmul(left.load(), right.load()));
    }

    /// Retains the concrete family while inferring the context of the enclosing branch.
    #[kernel(inline, crate = "ryft_kernels", extension = self::GpuOperation)]
    fn inline_product(left: &Array, right: &Array) -> Array {
        tmem_matmul(left, right)
    }

    /// Exercises the same scoped product in a region nested inside a loop.
    #[kernel(crate = "ryft_kernels", extension = GpuOperation)]
    fn nested_product(
        #[input(data_type = BF16, rank = 2)] left: &Array,
        #[input(data_type = BF16, rank = 2)] right: &Array,
        #[input(data_type = Boolean, rank = 0)] enabled: &Array,
        #[output(data_type = F32, shape = [left.shape()[0], right.shape()[1]])] output: &mut Array,
    ) {
        let mut result = zeros::<f32>([left.shape()[0], right.shape()[1]]);
        for index in 0..2 {
            if enabled.load() & (index == 0) {
                result = inline_product(left.load(), right.load());
            }
        }
        output.store(result);
    }

    /// Computes two products on the same allocation, sharing the right matrix.
    fn sum<C>(
        first: &ProjectedValue<ArrayType, CoreTracer<C>>,
        second: &ProjectedValue<ArrayType, CoreTracer<C>>,
        right: &ProjectedValue<ArrayType, CoreTracer<C>>,
    ) -> Result<ProjectedValue<ArrayType, CoreTracer<C>>, ProgramError>
    where
        C: StagingContext<Type = ArrayIrType, Operation = KernelOperation<GpuOperation>>,
    {
        with_tmem_accumulator(first, right, |accumulator| accumulator.accumulate(second, right))
    }

    /// Each matrix contributes one contraction group to the same destination.
    #[kernel(crate = "ryft_kernels", extension = GpuOperation)]
    fn sum_of_products(
        #[input(data_type = BF16, rank = 2)] first: &Array,
        #[input(data_type = BF16, rank = 2)] second: &Array,
        #[input(data_type = BF16, rank = 2)] right: &Array,
        #[output(data_type = F32, shape = [first.shape()[0], right.shape()[1]])] output: &mut Array,
    ) {
        output.store(sum(first.load(), second.load(), right.load()));
    }

    /// Reuses the first input pair after a different product to exercise consecutive prefetches.
    #[kernel(crate = "ryft_kernels", extension = GpuOperation)]
    fn series(
        #[input(data_type = BF16, rank = 2)] a: &Array,
        #[input(data_type = BF16, rank = 2)] b: &Array,
        #[input(data_type = BF16, rank = 2)] c: &Array,
        #[input(data_type = BF16, rank = 2)] d: &Array,
        #[output(data_type = F32, shape = [a.shape()[0], b.shape()[1]])] output: &mut Array,
    ) {
        output.store(tmem_matmul_sum([&a, &c, &c, &a, &a], [&b, &d, &d, &b, &b]));
    }

    /// Traces native contraction groups and all scale and metadata copies. A packed split product maps a
    /// second pair of input tiles to expose non-zero origins for both the ordinary left input and the transposed right
    /// input. The kernel copies the left input to tensor memory first if `product` reads it from there. The product has
    /// one output column per row of the right scales, but only 32 if these fill whole tiles of 128 rows. A sparse
    /// product supplies 128 metadata positions for packed pairs or 256 for individual elements.
    fn scaled_product(
        rows: usize,
        product: TmemOperation,
        [left_type, right_type]: [DataType; 2],
        (scale_type, blocks, right_rows): (DataType, usize, usize),
        metadata_positions: usize,
        post_scale: bool,
    ) -> KernelDefinition<GpuOperation> {
        let packed = left_type == DataType::U8;
        let width = if packed { 64.max(8 * blocks) } else { 64 };
        let contraction = if product.sparse() { 2 * width } else { width };
        let columns = if right_rows < 128 { right_rows } else { 32 };
        let mut types = vec![
            ArrayType::new_static(left_type, [rows, width]),
            ArrayType::new_static(right_type, if packed { [columns, contraction] } else { [contraction, columns] }),
            ArrayType::new_static(scale_type, [rows, blocks]),
            ArrayType::new_static(scale_type, [right_rows, blocks]),
            ArrayType::new_static(DataType::F32, [rows, columns]),
        ];
        if product.sparse() {
            types.push(ArrayType::new_static(DataType::U8, [rows / 128, metadata_positions / 128, 128, 16]));
        }

        // In the dense packed split-product case, advance both inputs and the right scales by row.
        // The right input is already transposed.
        let mapped = packed && rows == 256 && !product.sparse();
        let grid = if mapped { Grid::new(vec![GridAxis::parallel(2usize)]).unwrap() } else { Grid::empty() };
        let parameters = types
            .into_iter()
            .enumerate()
            .map(|(index, r#type)| {
                let access =
                    if index == 4 { KernelParameterAccess::WriteOnly } else { KernelParameterAccess::ReadOnly };
                if mapped && matches!(index, 0 | 1 | 3 | 4) {
                    let block_shape = r#type.static_dimensions().unwrap();
                    let array = ArrayType::new_static(r#type.data_type(), [2 * block_shape[0], block_shape[1]]);
                    let window = ParameterWindow::BlockIndices {
                        block_shape,
                        boundary: BoundaryPolicy::InBounds,
                        indices: vec![MappingExpression::GridCoordinate(0), MappingExpression::Constant(0)],
                    };
                    (array, access, window)
                } else {
                    (r#type, access, ParameterWindow::WholeArray)
                }
            })
            .collect();
        let call = KernelCallOperation::from_windows(grid, parameters, vec![]).unwrap();

        KernelDefinition::<GpuOperation>::trace(call, |(references, _)| {
            let context = references[0].context();
            let mut left = references[0].read()?;
            let right = references[1].read()?;
            if product.left_in_tmem() {
                let allocate =
                    TmemOperation::AllocateInput { rows: rows as u16, columns: width as u16, data_type: left_type };
                let input = context.bind(Extension(Tmem(allocate.into())), vec![], &[])?.remove(0);
                let token =
                    context.bind(Extension(Tmem(TmemOperation::Copy.into())), vec![], &[left, input.clone()])?;
                context.bind(Extension(Tmem(TmemOperation::Commit.into())), vec![], &token)?;
                context.bind(Extension(Tmem(TmemOperation::Wait.into())), vec![], &token)?;
                left = input;
            }

            let mut scales = Vec::new();
            for (index, rows) in [(2, rows as u16), (3, right_rows as u16)] {
                let source = references[index].read()?;
                let allocate = TmemOperation::AllocateScales { rows, blocks: blocks as u16, data_type: scale_type };
                let destination = context.bind(Extension(Tmem(allocate.into())), vec![], &[])?.remove(0);
                let token = context.bind(
                    Extension(Tmem(TmemOperation::CopyScales.into())),
                    vec![],
                    &[source, destination.clone()],
                )?;
                context.bind(Extension(Tmem(TmemOperation::Commit.into())), vec![], &token)?;
                context.bind(Extension(Tmem(TmemOperation::Wait.into())), vec![], &token)?;
                scales.push(destination);
            }

            if product.sparse() {
                let source = references[5].read()?;
                let allocate =
                    TmemOperation::AllocateSparseMetadata { rows: rows as u16, contraction: metadata_positions as u16 };
                let metadata = context.bind(Extension(Tmem(allocate.into())), vec![], &[])?.remove(0);
                let copy = Extension(Tmem(TmemOperation::CopySparseMetadata.into()));
                let token = context.bind(copy, vec![], &[source, metadata.clone()])?;
                context.bind(Extension(Tmem(TmemOperation::Commit.into())), vec![], &token)?;
                context.bind(Extension(Tmem(TmemOperation::Wait.into())), vec![], &token)?;
                scales.push(metadata);
            }

            let (rows, columns) = (rows as u16, columns as u16);
            let allocate = TmemOperation::Allocate { rows, columns, data_type: DataType::F32 };
            let destination = context.bind(Extension(Tmem(allocate.into())), vec![], &[])?.remove(0);
            let mut inputs = vec![left.clone(), right];
            inputs.extend(scales.iter().chain([&destination]).cloned());
            let token = context.bind(Extension(Tmem(product.into())), vec![], &inputs)?;
            context.bind(Extension(Tmem(TmemOperation::Commit.into())), vec![], &token)?;
            context.bind(Extension(Tmem(TmemOperation::Wait.into())), vec![], &token)?;

            let result = context
                .bind(Extension(Tmem(TmemOperation::Load.into())), vec![], std::slice::from_ref(&destination))?
                .remove(0);
            let result = if post_scale {
                let scale = context.lift(ArrayIrValue::Array(Array::scalar(2.0f32)?))?;
                let scaled = context
                    .bind(
                        KernelOperation::Portable(ArrayOperation::Mul(MulOperation::new()).into()),
                        vec![],
                        &[result, scale],
                    )?
                    .remove(0);
                let addend = context.lift(ArrayIrValue::Array(Array::scalar(3.0f32)?))?;
                context
                    .bind(
                        KernelOperation::Portable(ArrayOperation::Add(AddOperation::new()).into()),
                        vec![],
                        &[scaled, addend],
                    )?
                    .remove(0)
            } else {
                result
            };
            references[4].write(&result)?;

            let input = product.left_in_tmem().then_some(left);
            for reference in scales.into_iter().chain([destination]).chain(input) {
                context.bind(Extension(Tmem(TmemOperation::Release.into())), vec![], &[reference])?;
            }
            Ok(())
        })
        .unwrap()
    }

    /// Each pair uses different matrix tiles. Only the right scales are replicated within the pair.
    fn multicast_product() -> (KernelDefinition<GpuOperation>, Options) {
        let product = TmemOperation::MmaNvfp4 { accumulate: false.into(), left_in_tmem: false };
        let definition = scaled_product(256, product, [DataType::U8; 2], (F8E4M3FN, 8, 32), 0, false);
        let launch = Launch::new(128).unwrap().with_blocks_per_cluster(4).unwrap();
        (definition, Options::default().with_launch(launch).with_tma(true))
    }

    #[test]
    fn test_admit() {
        let launch = Launch::new(128).unwrap();
        for (major, minor) in [(10, 0), (10, 1), (10, 3), (10, 7), (11, 0)] {
            admit(&Target::new(major, minor).unwrap(), launch).unwrap();
        }
        for (major, minor) in [(9, 0), (10, 2), (10, 4), (10, 6), (10, 8), (12, 0), (12, 1)] {
            assert!(matches!(
                admit(&Target::new(major, minor).unwrap(), launch),
                Err(Error::Unsupported { operation: "mosaic_gpu.tmem", reason })
                    if reason == "`tcgen05` requires compute capability 10.0, 10.1, 10.3, 10.7, or 11.0 in the pinned \
                                  compiler",
            ));
        }

        let target = Target::new(10, 0).unwrap();
        let specialized = Launch::new(192).unwrap();
        admit(&target, specialized).unwrap();
        admit(&target, specialized.with_blocks_per_cluster(2).unwrap()).unwrap();
        for launch in [Launch::new(32).unwrap(), Launch::new(448).unwrap().with_blocks_per_cluster(2).unwrap()] {
            assert!(matches!(
                admit(&target, launch),
                Err(Error::Unsupported { operation: "mosaic_gpu.tmem", reason })
                    if reason == "`tcgen05` requires 128 or 192 threads per block",
            ));
        }
        for blocks in [4, 8] {
            assert!(matches!(
                admit(&target, specialized.with_blocks_per_cluster(blocks).unwrap()),
                Err(Error::Unsupported { operation: "mosaic_gpu.tmem", reason })
                    if reason == "`tcgen05` requires 128 threads per block in a cluster of more than two blocks",
            ));
        }
    }

    #[test]
    fn test_admit_ptx_version() {
        let launch = Launch::new(128).unwrap();
        for (capability, minimum, older) in [
            ((10, 0), (8, 6), (8, 5)),
            ((10, 1), (8, 6), (8, 5)),
            ((10, 3), (8, 8), (8, 7)),
            ((10, 7), (9, 4), (9, 3)),
            ((11, 0), (9, 0), (8, 8)),
        ] {
            let target = Target::new(capability.0, capability.1).unwrap();
            let (major, minor) = minimum;
            admit(&target.clone().with_ptx_version(major, minor), launch).unwrap();
            assert!(matches!(
                admit(&target.with_ptx_version(older.0, older.1), launch),
                Err(Error::Unsupported { operation: "mosaic_gpu.tmem", reason })
                    if reason == format!("`tcgen05` on this target requires PTX {major}.{minor} or later"),
            ));
        }
    }

    #[test]
    fn test_requirements() {
        let inputs = [ArrayType::new_static(DataType::F16, [128, 16]), ArrayType::new_static(DataType::F16, [16, 32])];
        assert_eq!(
            requirements(inputs, 1).unwrap(),
            [ArrayType::new_static(DataType::F16, [2048]), ArrayType::new_static(DataType::F16, [512])],
        );

        let split_products =
            [ArrayType::new_static(DataType::F16, [256, 16]), ArrayType::new_static(DataType::F16, [16, 32])];
        assert_eq!(
            requirements(split_products, 2).unwrap(),
            [ArrayType::new_static(DataType::F16, [2048]), ArrayType::new_static(DataType::F16, [256])],
        );

        // The cluster packs 64 rows per block here, and a single block packs all of them with every output column.
        for (blocks, left, right) in [(1, 128 * 16, 16 * 32), (2, 64 * 16, 16 * 16)] {
            let inputs =
                [ArrayType::new_static(DataType::F32, [128, 16]), ArrayType::new_static(DataType::F32, [16, 32])];
            assert_eq!(
                requirements(inputs, blocks).unwrap(),
                [ArrayType::new_static(DataType::F32, [left]), ArrayType::new_static(DataType::F32, [right])],
            );
        }

        // The stride counts bytes, so `F32` elements reach the bound with half the contraction.
        for (data_type, contraction) in [(DataType::BF16, 16_384), (DataType::F32, 8192)] {
            let inputs = |contraction| {
                [
                    ArrayType::new_static(data_type, [128, contraction]),
                    ArrayType::new_static(data_type, [contraction, 32]),
                ]
            };
            assert!(requirements(inputs(contraction - 32), 1).is_ok());
            assert!(matches!(
                requirements(inputs(contraction), 1),
                Err(Error::Unsupported { operation: "mosaic_gpu.tmem", reason })
                    if reason == "`tcgen05` shared memory stride exceeds the descriptor encoding",
            ));
        }
    }

    #[test]
    fn test_scale_columns() {
        assert_eq!(scale_columns(8, 1).unwrap(), 32);
        assert_eq!(scale_columns(128, 1).unwrap(), 32);
        assert_eq!(scale_columns(136, 17).unwrap(), 64);
        assert_eq!(scale_columns(256, 17).unwrap(), 64);
        assert_eq!(scale_columns(128, 512).unwrap(), 512);
        assert_eq!(scale_columns(256, 256).unwrap(), 512);
        assert!(matches!(
            scale_columns(12, 4),
            Err(Error::Unsupported { operation: "mosaic_gpu.tmem", reason })
                if reason == "scale storage requires rows divisible by 8 in [8, 256]",
        ));
        assert!(matches!(
            scale_columns(136, 257),
            Err(Error::Unsupported { operation: "mosaic_gpu.tmem", reason })
                if reason == "scale storage for 136 rows requires between 1 and 256 scales per row",
        ));
    }

    #[test]
    fn test_scale_requirements() {
        assert_eq!(
            scale_requirements(&ArrayType::new_static(DataType::F8E8M0FNU, [32, 1]), ScaleCopy::Replicated).unwrap(),
            ArrayType::new_static(DataType::U8, [512]),
        );

        // Even identically shaped scales need different transports for the two inputs of a split product.
        let scales = ArrayType::new_static(DataType::F8E8M0FNU, [256, 5]);
        assert_eq!(
            scale_requirements(&scales, ScaleCopy::Partitioned).unwrap(),
            ArrayType::new_static(DataType::U8, [1024]),
        );
        assert_eq!(
            scale_requirements(&scales, ScaleCopy::ColumnHalves).unwrap(),
            ArrayType::new_static(DataType::U8, [2048]),
        );
        assert_eq!(
            scale_requirements(&scales, ScaleCopy::Replicated).unwrap(),
            ArrayType::new_static(DataType::U8, [2048]),
        );

        // The warp pairs share tensor memory columns, but each still stages all its own rows in shared memory.
        let scales = ArrayType::new_static(F8E8M0FNU, [256, 260]);
        assert_eq!(
            scale_requirements(&scales, ScaleCopy::ColumnHalves).unwrap(),
            ArrayType::new_static(DataType::U8, [65 * 1024]),
        );

        // Each of two blocks stages 128 rows. The 512 scales of one row occupy 128 consecutive columns.
        let scales = ArrayType::new_static(F8E8M0FNU, [256, 512]);
        assert_eq!(ScaleCopy::RowLanes.columns(256, 512).unwrap(), 128);
        assert_eq!(
            scale_requirements(&scales, ScaleCopy::RowLanes).unwrap(),
            ArrayType::new_static(DataType::U8, [128 * 512]),
        );

        for invalid in [ArrayType::new_static(DataType::F8E8M0FNU, [32]), ArrayType::new_static(DataType::U8, [32, 1])]
        {
            assert!(matches!(
                scale_requirements(&invalid, ScaleCopy::Replicated),
                Err(Error::Unsupported { operation: "mosaic_gpu.tmem", reason })
                    if reason == "scale transport requires a rank-2 `f8e8m0fnu`, `f8e4m3fn` or `f8e5m3fnu` array",
            ));
        }
    }

    #[test]
    fn test_lowering_tmem_allocate_exclusive() {
        let context = Context::new();
        let target = Target::new(10, 7)
            .unwrap()
            .with_ptx_version(9, 4)
            .with_maximum_shared_memory_bytes(227 * 1024)
            .unwrap();
        for (rows, columns) in [(128u16, 544u16), (128, 576), (256, 576)] {
            let tile = ArrayType::new_static(DataType::F32, [usize::from(rows), 64]);
            let parameters = [KernelParameterAccess::ReadOnly, KernelParameterAccess::WriteOnly]
                .map(|access| KernelParameter::whole_array(tile.clone(), access).unwrap());
            let call = KernelCallOperation::new(Grid::empty(), parameters.into()).unwrap();
            let definition = KernelDefinition::trace(call, |(references, _)| {
                let context = references[0].context();
                let bind = |operation, inputs: &[_]| context.bind(Extension(operation), vec![], inputs);
                let allocate = TmemOperation::Allocate { rows, columns, data_type: DataType::F32 };
                let allocation = bind(Tmem(allocate.into()), &[])?;

                // The last 64 columns straddle the ordinary limit at width 544 and lie beyond it at width 576.
                let last = TmemSlice::new(columns - 64, 64)?;
                let store = TmemOperation::Store.with_slice(1, last)?;
                bind(GpuOperation::Tmem(store), &[references[0].read()?, allocation[0].clone()])?;
                let load = TmemOperation::Load.with_slice(0, last)?;
                let result = bind(GpuOperation::Tmem(load), &allocation)?;
                bind(Tmem(TmemOperation::Release.into()), &allocation)?;
                references[1].write(&result[0])
            })
            .unwrap();
            let values = (0..rows * 64).map(f32::from).collect();
            let input = Array::matrix(usize::from(rows), 64, values).unwrap();
            assert_eq!(definition.interpret(vec![input.clone()], 1), Ok(vec![input]));

            let kernel = definition.verify().unwrap();
            let module =
                Compiler.module(&context, &kernel, &target, &Options::default(), &KernelSchedule::new()).unwrap();
            let restored = Context::new();
            let module = deserialize(&restored, &serialize(&module).unwrap());
            let [allocate] = named_operations(&module, "nvvm.tcgen05.alloc");
            let [release] = named_operations(&module, "nvvm.tcgen05.dealloc");
            for operation in [allocate, release] {
                assert_eq!(integer_constant(operation.operand_value(1).unwrap()), i64::from(columns));
                assert_eq!(
                    operation.attribute("isExclusive").unwrap(),
                    Some(restored.boolean_attribute(true).as_ref())
                );
            }

            // An exclusive allocation owns the permit until its release.
            let mut operations = operations(&module).into_iter().skip_while(|operation| *operation != release);
            assert!(
                operations.any(|operation| operation.name().as_str() == Ok("nvvm.tcgen05.relinquish_alloc_permit"))
            );
        }
    }

    #[test]
    fn test_lowering_tmem_allocate_loop() {
        #[kernel(crate = "ryft_kernels", extension = GpuOperation)]
        fn products(
            #[input(data_type = BF16, rank = 2)] left: &Array,
            #[input(data_type = BF16, rank = 2)] right: &Array,
            #[inout(data_type = F32, rank = 2)] output: &mut Array,
        ) {
            for _index in 0..2 {
                output.store(tmem_matmul(left.load(), right.load()));
            }
        }

        let definition = products::definition(
            &ArrayType::new_static(DataType::BF16, [128, 16]),
            &ArrayType::new_static(DataType::BF16, [16, 32]),
            &ArrayType::new_static(DataType::F32, [128, 32]),
        )
        .unwrap();
        let kernel = definition.verify().unwrap();
        let mlir_context = Context::new();
        let target = Target::new(10, 0).unwrap();
        let options = Options::default().with_launch(Launch::new(128).unwrap());
        let module = Compiler.module(&mlir_context, &kernel, &target, &options, &KernelSchedule::default()).unwrap();

        let mut counted = None;
        let mut sequence = Vec::new();
        for operation in operations(&module) {
            let step = match operation.name().as_str().unwrap() {
                "scf.for"
                    if operation.operand_value(0).unwrap().r#type().unwrap()
                        == mlir_context.signless_integer_type(64).as_ref() =>
                {
                    assert!(counted.is_none());
                    counted = Some(operation);
                    continue;
                }
                "nvvm.tcgen05.alloc" => "allocate",
                "llvm.call_intrinsic" => "mma",
                "nvvm.tcgen05.dealloc" => "release",
                _ => continue,
            };
            let guard = operation.parent_operation().unwrap().unwrap();
            assert_eq!(guard.parent_operation().unwrap().unwrap(), counted.unwrap());
            sequence.push(step);
        }
        assert_eq!(sequence, ["allocate", "mma", "release"]);
        assert_serializes(&module);
    }

    #[test]
    fn test_lowering_tmem_allocate_conditional() {
        let definition = nested_product::definition(
            &ArrayType::new_static(DataType::BF16, [128, 16]),
            &ArrayType::new_static(DataType::BF16, [16, 32]),
            &ArrayType::scalar(DataType::Boolean),
        )
        .unwrap();
        let verified = definition.verify().unwrap();
        let operations = definition
            .body()
            .entry_region_ref()
            .instructions_in_closure()
            .filter_map(|(id, instruction)| match instruction.operation() {
                Extension(Tmem(access)) => Some((id, access.operation())),
                _ => None,
            })
            .collect::<Vec<_>>();
        let region = operations[0].0.region();
        assert_ne!(region, definition.body().entry_region_ref().id());
        assert!(operations.iter().all(|(id, _)| id.region() == region));
        assert_eq!(
            operations.iter().map(|(_, operation)| *operation).collect::<Vec<_>>(),
            vec![
                TmemOperation::Allocate { rows: 128, columns: 32, data_type: DataType::F32 },
                TmemOperation::Mma { accumulate: false.into(), left_in_tmem: false },
                TmemOperation::Commit,
                TmemOperation::Wait,
                TmemOperation::Load,
                TmemOperation::Release,
            ],
        );

        let mlir_context = Context::new();
        let target = Target::new(10, 0).unwrap();
        let options = Options::default().with_launch(Launch::new(128).unwrap());
        let Err(Error::Instruction { location, source }) =
            Compiler.module(&mlir_context, &verified, &target, &options, &KernelSchedule::default())
        else {
            panic!("expected rejection of the nested tensor memory allocation");
        };
        assert_eq!(location.instruction(), operations[0].0);
        let allocation = &definition.body().region_ref(region).unwrap().instructions()[operations[0].0.index()];
        assert_eq!(location.provenance(), allocation.provenance());
        assert!(matches!(
            *source,
            Error::Unsupported { operation: "mosaic_gpu.tmem.allocate", reason }
                if reason == "tensor memory operations require the entry region or a loop body with a single caller",
        ));
    }

    #[test]
    fn test_lowering_tmem_mma() {
        for (major, minor, rows) in [(10, 0, 128), (10, 1, 256), (11, 0, 128)] {
            let left = ArrayType::new_static(DataType::BF16, [rows, 16]);
            let right = ArrayType::new_static(DataType::BF16, [16, 32]);
            let definition = sum_of_products::definition(&left, &left, &right).unwrap();
            let verified = definition.verify().unwrap();
            let mlir_context = Context::new();
            let target = Target::new(major, minor).unwrap();
            let options = Options::default()
                .with_launch(Launch::new(128).unwrap().with_blocks_per_cluster((rows / 128) as u32).unwrap());

            let module =
                Compiler.module(&mlir_context, &verified, &target, &options, &KernelSchedule::default()).unwrap();

            let wait = completion_wait(rows / 128);
            let mut sequence = Vec::new();
            let mut products = Vec::new();
            for operation in operations(&module) {
                let name = operation.name().as_str().unwrap().to_owned();
                match name.as_str() {
                    "llvm.call_intrinsic" if is_named(&operation, "llvm.nvvm.tcgen05.mma") => {
                        // Operand four selects whether this issue adds the prior accumulator contents.
                        let enabled = integer_constant(operation.operand_value(4).unwrap());
                        products.push((operation.operand_value(0).unwrap(), enabled != 0));
                        sequence.push(name);
                    }
                    _ if is_named(&operation, wait) => sequence.push("wait".to_owned()),
                    "nvvm.tcgen05.ld"
                    | "nvvm.tcgen05.alloc"
                    | "nvvm.tcgen05.commit"
                    | "nvvm.tcgen05.dealloc"
                    | "nvvm.tcgen05.relinquish_alloc_permit" => sequence.push(name),
                    _ => {}
                }
            }

            assert_eq!(
                sequence,
                [
                    "nvvm.tcgen05.alloc",
                    "nvvm.tcgen05.relinquish_alloc_permit",
                    "llvm.call_intrinsic",
                    "nvvm.tcgen05.commit",
                    "wait",
                    "llvm.call_intrinsic",
                    "nvvm.tcgen05.commit",
                    "wait",
                    "nvvm.tcgen05.ld",
                    "nvvm.tcgen05.ld",
                    "nvvm.tcgen05.dealloc",
                ],
            );
            let destination = products[0].0;
            assert_eq!(products, [(destination, false), (destination, true)]);
            assert_serializes(&module);
        }
    }

    #[test]
    fn test_lowering_tmem_mma_accumulation_type() {
        let target = Target::new(10, 0).unwrap();
        let options = Options::default().with_launch(Launch::new(128).unwrap());
        let schedule = KernelSchedule::default();
        let mlir_context = Context::new();
        let shape = ((32 / 8) << 17) | ((128 / 16) << 24);
        for ([left, right], accumulator, output, kind, types) in [
            ([DataType::F16; 2], DataType::F16, DataType::F16, 0, 0),
            ([DataType::F16; 2], DataType::F16, DataType::BF16, 0, 0),
            ([DataType::I8; 2], DataType::I32, DataType::I32, 3, (2 << 4) | (1 << 7) | (1 << 10)),
            ([DataType::I8; 2], DataType::I32, DataType::F32, 3, (2 << 4) | (1 << 7) | (1 << 10)),
            ([F8E4M3FN, F8E4M3FN], DataType::F16, DataType::F16, 2, 0),
            ([F8E4M3FN, F8E5M2], DataType::F32, DataType::F32, 2, (1 << 4) | (1 << 10)),
            ([F8E5M2, F8E4M3FN], DataType::F16, DataType::BF16, 2, 1 << 7),
            ([F8E5M2, F8E5M2], DataType::F32, DataType::F32, 2, (1 << 4) | (1 << 7) | (1 << 10)),
            ([DataType::F32; 2], DataType::F32, DataType::F32, 1, (1 << 4) | (2 << 7) | (2 << 10)),
        ] {
            let contraction = 2 * (256 / left.bit_width());
            let parameters = [
                (left, [128, contraction], KernelParameterAccess::ReadOnly),
                (right, [contraction, 32], KernelParameterAccess::ReadOnly),
                (accumulator, [128, 32], KernelParameterAccess::ReadOnly),
                (output, [128, 32], KernelParameterAccess::WriteOnly),
            ]
            .map(|(data_type, shape, access)| {
                KernelParameter::whole_array(ArrayType::new_static(data_type, shape), access).unwrap()
            });
            let call = KernelCallOperation::new(Grid::empty(), parameters.into()).unwrap();
            let definition = KernelDefinition::trace(call, |(references, _)| {
                let context = references[0].context();
                let bind = |operation: TmemOperation, values: &[_]| {
                    context.bind(Extension(Tmem(operation.into())), vec![], values)
                };
                let allocate = TmemOperation::Allocate { rows: 128, columns: 32, data_type: accumulator };
                let destination = bind(allocate, &[])?.remove(0);
                bind(TmemOperation::Store, &[references[2].read()?, destination.clone()])?;
                let inputs = [references[0].read()?, references[1].read()?, destination.clone()];
                let token = bind(TmemOperation::Mma { accumulate: true.into(), left_in_tmem: false }, &inputs)?;
                bind(TmemOperation::Commit, &token)?;
                bind(TmemOperation::Wait, &token)?;
                let mut result = bind(TmemOperation::Load, std::slice::from_ref(&destination))?.remove(0);
                bind(TmemOperation::Release, &[destination])?;
                if output != accumulator {
                    result = result.convert_element_type(output)?;
                }
                references[3].write(&result)
            })
            .unwrap();
            let kernel = definition.verify().unwrap();
            let module = Compiler.module(&mlir_context, &kernel, &target, &options, &schedule).unwrap();

            // Both instructions add to the stored values with the same descriptor.
            let issues = named_operations::<2>(&module, "llvm.call_intrinsic").map(|issue| {
                assert_eq!(
                    issue.string_attribute("intrin").unwrap().string().as_str(),
                    Ok("llvm.nvvm.tcgen05.mma.shared")
                );
                [3, 4, 5].map(|index| integer_constant(issue.operand_value(index).unwrap()))
            });
            assert_eq!(issues.map(|[descriptor, _, kind]| [descriptor, kind]), [[shape | types, kind]; 2]);
            assert!(issues.iter().all(|&[_, accumulate, _]| accumulate != 0));

            // Every element fills a column, so 32 columns take two stores of 16 words. An `F32` result comes back in
            // two loads of 16 words, one for each half of the rows, and other results in one load of 32 words.
            let stores = named_operations::<2>(&module, "nvvm.tcgen05.st");
            let halves = accumulator == DataType::F32 && output == DataType::F32;
            let loads = operations(&module)
                .iter()
                .filter(|operation| operation.name().as_str() == Ok("nvvm.tcgen05.ld"))
                .map(|load| load.result_type(0).unwrap().to_string())
                .collect::<Vec<_>>();
            assert_eq!(loads, if halves { vec!["vector<16xi32>"; 2] } else { vec!["vector<32xi32>"] });
            let names = operations(&module).iter().map(|operation| operation.name().to_string()).collect::<Vec<_>>();
            let position = names.iter().position(|name| name == "nvvm.tcgen05.ld").unwrap();
            let extended =
                stores.map(|store| producer(store.operand_value(1).unwrap()).name().as_str() == Ok("arith.extui"));
            assert_eq!(extended, [accumulator == DataType::F16; 2]);
            let truncated = names[position..].iter().any(|name| name == "arith.trunci");
            assert_eq!(truncated, accumulator == DataType::F16);
            let converted = accumulator == DataType::I32 && output == DataType::F32;
            assert_eq!(names.iter().any(|name| name == "arith.sitofp"), converted);
            assert_serializes(&module);
        }
    }

    #[test]
    fn test_lowering_tmem_mma_shape() {
        let mlir_context = Context::new();
        for (blocks, rows, data_type, columns, loads) in [
            (1, 64, DataType::BF16, 32, vec![16]),
            (1, 64, DataType::BF16, 48, vec![16, 8]),
            (1, 64, DataType::F32, 256, vec![32; 4]),
            (1, 128, DataType::BF16, 24, vec![16, 8]),
            (1, 128, DataType::BF16, 512, vec![64; 8]),
            (2, 128, DataType::BF16, 32, vec![16]),
            (2, 128, F8E4M3FN, 128, vec![32; 2]),
            (2, 256, DataType::BF16, 96, vec![32, 32, 16, 16]),
        ] {
            // Two instructions along the contraction.
            let contraction = 2 * (256 / data_type.bit_width());
            let half_rows = rows == 64 * blocks;
            let left = ArrayType::new_static(data_type, [rows, contraction]);
            let right = ArrayType::new_static(data_type, [contraction, columns]);
            let output = ArrayType::new_static(DataType::F32, [rows, columns]);
            let parameters = [
                (left, KernelParameterAccess::ReadOnly),
                (right, KernelParameterAccess::ReadOnly),
                (output, KernelParameterAccess::WriteOnly),
            ]
            .map(|(array, access)| KernelParameter::whole_array(array, access).unwrap());
            let call = KernelCallOperation::new(Grid::empty(), parameters.into()).unwrap();
            let definition = KernelDefinition::trace(call, |(references, _)| {
                let left = ValueProjection::<ArrayType>::into_projected(references[0].read()?)?;
                let right = ValueProjection::<ArrayType>::into_projected(references[1].read()?)?;
                references[2].write(tmem_matmul(&left, &right)?.value())
            })
            .unwrap();
            let verified = definition.verify().unwrap();
            let target = Target::new(10, 0).unwrap().with_maximum_shared_memory_bytes(227 * 1024).unwrap();
            let options = Options::default()
                .with_launch(Launch::new(128).unwrap().with_blocks_per_cluster(blocks as u32).unwrap());
            let module =
                Compiler.module(&mlir_context, &verified, &target, &options, &KernelSchedule::default()).unwrap();

            // A block with 64 rows holds two halves of the output columns in the same tensor memory columns.
            let row_columns = if half_rows { columns / 2 } else { columns };
            let [allocation] = named_operations(&module, "nvvm.tcgen05.alloc");
            let [release] = named_operations(&module, "nvvm.tcgen05.dealloc");
            for operation in [allocation, release] {
                let width = integer_constant(operation.operand_value(1).unwrap());
                assert_eq!(width, row_columns.next_power_of_two().max(32) as i64);
            }

            let issues = operations(&module)
                .into_iter()
                .filter(|operation| is_named(operation, "llvm.nvvm.tcgen05.mma"))
                .map(|issue| {
                    let descriptor = integer_constant(issue.operand_value(3).unwrap());
                    let accumulate = integer_constant(issue.operand_value(4).unwrap()) != 0;
                    let blocks = integer_constant(issue.operand_value(6).unwrap());
                    let offsets = [0, 2].map(|index| constant_offset(issue.operand_value(index).unwrap()));
                    ([(descriptor >> 17) & 63, (descriptor >> 24) & 31], accumulate, blocks, offsets)
                })
                .collect::<Vec<_>>();

            // With 64 rows, the second pair of instructions of a single block starts 16 rows into each warp and
            // computes the other half of the columns. With 128 rows and 512 columns, it starts 256 columns further.
            // Each column of the right-hand side input fills four descriptor units.
            let (width, addresses) = match (half_rows, blocks, columns) {
                (true, 1, _) => (columns / 2, vec![0, 16 << 16]),
                (false, 1, 512) => (256, vec![0, 256]),
                _ => (columns, vec![0]),
            };
            let shape = [width as i64 / 8, rows as i64 / 16];
            let mut expected = Vec::new();
            for (part, address) in addresses.into_iter().enumerate() {
                let start = (part * width * 4) as i64;
                expected.push((shape, false, blocks as i64, [address, start]));
                expected.push((shape, true, blocks as i64, [address, start + 16]));
            }
            assert_eq!(issues, expected);

            // Other tests cover the loads of column pairs, which split 128 rows into halves.
            let widths = operations(&module)
                .iter()
                .filter(|operation| operation.name().as_str() == Ok("nvvm.tcgen05.ld"))
                .map(|load| load.result_type(0).unwrap().to_string())
                .collect::<Vec<_>>();
            assert_eq!(widths, loads.iter().map(|width| format!("vector<{width}xi32>")).collect::<Vec<_>>());
            if !half_rows && columns % 32 == 0 {
                assert_serializes(&module);
                continue;
            }

            // Pairs of full loads share a wait before either store. Remaining groups drain separately.
            let mut expected = ["load", "load", "wait", "store", "store"].repeat(row_columns / 64);
            for _ in 2 * (row_columns / 64)..loads.len() {
                expected.extend(["load", "wait", "store"]);
            }
            let mut sequence = Vec::new();
            let mut column = 0;
            let mut widths = loads.into_iter();
            let mut pending = Vec::new();
            for operation in operations(&module) {
                match operation.name().as_str().unwrap() {
                    "nvvm.tcgen05.ld" => {
                        let width = widths.next().unwrap();
                        assert_eq!(constant_offset(operation.operand_value(0).unwrap()), column);
                        assert_eq!(operation.result_type(0).unwrap().to_string(), format!("vector<{width}xi32>"));
                        column += width;
                        pending.push(operation);
                        sequence.push("load");
                    }
                    "nvvm.tcgen05.wait" => sequence.push("wait"),
                    "vector.store" if column != 0 => {
                        let cast = producer(operation.operand_value(0).unwrap());
                        assert_eq!(producer(cast.operand_value(0).unwrap()), pending.remove(0));
                        sequence.push("store");
                    }
                    _ => {}
                }
            }
            assert_eq!(sequence, expected);
            assert_serializes(&module);
        }
    }

    #[test]
    fn test_lowering_tmem_mma_runtime_accumulation() {
        let context = Context::new();
        let target = Target::new(10, 0).unwrap().with_maximum_shared_memory_bytes(227 * 1024).unwrap();
        let accumulate = Accumulation::Runtime;
        let dense = TmemOperation::Mma { accumulate, left_in_tmem: false };
        let sparse = TmemOperation::MmaSparse { accumulate, left_in_tmem: false };
        let scaled = TmemOperation::MmaBlockScaled { accumulate, left_in_tmem: false };
        for (product, blocks, rows, columns, parts) in [
            (dense, 1, 128, 64, 1),
            (dense, 1, 64, 64, 2),
            (dense, 1, 128, 512, 2),
            (dense, 2, 128, 64, 1),
            (sparse, 1, 128, 64, 1),
            (scaled, 1, 128, 128, 1),
        ] {
            // Each contraction takes two instructions. A sparse product consumes twice as many rows of the right
            // input for the same number of retained elements in the left input.
            let matrix = |data_type: DataType, rows, columns| {
                let bytes = rows * columns * data_type.bit_width() / 8;
                Array::new(ArrayType::new_static(data_type, [rows, columns]), vec![0; bytes]).unwrap()
            };
            let contraction = if product.sparse() { 128 } else { 64 };
            let mut inputs = vec![matrix(F8E4M3FN, rows, 64), matrix(F8E4M3FN, contraction, columns)];
            if product.sparse() {
                let metadata = ArrayType::new_static(DataType::U8, [1, 1, 128, 16]);
                inputs.push(Array::new(metadata, vec![0x44; 128 * 16]).unwrap());
            }
            if product.block_scaled() {
                inputs.extend([matrix(F8E8M0FNU, rows, 2), matrix(F8E8M0FNU, columns, 2)]);
            }
            inputs.push(matrix(DataType::F32, rows, columns));

            let definition = tmem_product(product, &inputs, inputs.len() - 1, TmemOperation::Load, false, 1);
            let kernel = definition.verify().unwrap();
            let options =
                Options::default().with_launch(Launch::new(128).unwrap().with_blocks_per_cluster(blocks).unwrap());
            let module = Compiler.module(&context, &kernel, &target, &options, &KernelSchedule::new()).unwrap();
            assert!(module.verify().unwrap());

            // Only the first issue of each output part tests the iteration. The next one always adds to the sum.
            let predicates = operations(&module)
                .into_iter()
                .filter(|operation| is_named(operation, "llvm.nvvm.tcgen05.mma"))
                .map(|operation| operation.operand_value(4).unwrap())
                .collect::<Vec<_>>();
            assert_eq!(predicates.len(), 2 * parts);
            assert_eq!(producer(predicates[0]).name().as_str(), Ok("arith.cmpi"));
            assert_eq!(predicates[0].r#type().unwrap().to_string(), "i1");
            for pair in predicates.as_chunks::<2>().0 {
                assert_eq!(pair[0], predicates[0]);
                assert_ne!(integer_constant(pair[1]), 0);
            }
            assert_serializes(&module);
        }
    }

    #[test]
    fn test_lowering_tmem_mma_runtime_accumulation_slice() {
        let parameters = [
            (ArrayType::new_static(BF16, [128, 32]), KernelParameterAccess::ReadOnly),
            (ArrayType::new_static(BF16, [32, 32]), KernelParameterAccess::ReadOnly),
            (ArrayType::new_static(DataType::F32, [128, 64]), KernelParameterAccess::ReadOnly),
            (ArrayType::scalar(DataType::Boolean), KernelParameterAccess::ReadOnly),
            (ArrayType::new_static(DataType::F32, [128, 32]), KernelParameterAccess::WriteOnly),
        ]
        .map(|(array, access)| KernelParameter::whole_array(array, access).unwrap());
        let call = KernelCallOperation::new(Grid::empty(), parameters.into()).unwrap();
        let definition = KernelDefinition::trace(call, |(references, _)| {
            let [left, right, initial, condition, output] = references.as_slice() else { unreachable!() };
            let context = left.context();
            let bind = |operation, inputs: &[_]| context.bind(Extension(operation), vec![], inputs);
            let allocate = TmemOperation::Allocate { rows: 128, columns: 64, data_type: DataType::F32 };
            let sum = bind(Tmem(allocate.into()), &[])?;
            bind(Tmem(TmemOperation::Store.into()), &[initial.read()?, sum[0].clone()])?;

            // The predicate follows the destination and precedes its index. Only the second half is in flight.
            let product = TmemOperation::Mma { accumulate: Accumulation::Runtime, left_in_tmem: false };
            let access = product.with_slice(2, TmemSlice::new(0, 32)?.with_index(32, 2)?)?;
            let inputs = [left.read()?, right.read()?, sum[0].clone(), condition.read()?, context.scalar::<u32>(1)?];
            let token = bind(GpuOperation::Tmem(access), &inputs)?;
            bind(Tmem(TmemOperation::Commit.into()), &token)?;
            let load = TmemOperation::Load.with_slice(0, TmemSlice::new(0, 32)?)?;
            let result = bind(GpuOperation::Tmem(load), &sum)?;
            bind(Tmem(TmemOperation::Wait.into()), &token)?;
            bind(Tmem(TmemOperation::Release.into()), &sum)?;
            output.write(&result[0])
        })
        .unwrap();
        let kernel = definition.verify().unwrap();
        let context = Context::new();
        let target = Target::new(10, 0).unwrap().with_maximum_shared_memory_bytes(227 * 1024).unwrap();
        let module = Compiler.module(&context, &kernel, &target, &Options::default(), &KernelSchedule::new()).unwrap();
        let [first, second] = named_operations(&module, "llvm.call_intrinsic");
        assert_eq!(constant_offset(first.operand_value(0).unwrap()), 32);
        assert_eq!(producer(first.operand_value(4).unwrap()).name().as_str(), Ok("memref.load"));
        assert_ne!(integer_constant(second.operand_value(4).unwrap()), 0);
        assert_serializes(&module);
    }

    #[test]
    fn test_lowering_tmem_mma_left_in_tmem() {
        let mlir_context = Context::new();
        for ([data_type, right_type], accumulator_type, rows, columns, types) in [
            ([BF16; 2], DataType::F32, 128, 32, (1 << 4) | (1 << 7) | (1 << 10)),
            ([DataType::F16; 2], DataType::F32, 256, 64, 1 << 4),
            ([BF16; 2], DataType::F32, 128, 80, (1 << 4) | (1 << 7) | (1 << 10)),
            ([DataType::I8; 2], DataType::I32, 128, 256, (2 << 4) | (1 << 7) | (1 << 10)),
            ([F8E4M3FN, F8E5M2], DataType::F32, 128, 64, (1 << 4) | (1 << 10)),
            ([F8E5M2, F8E4M3FN], DataType::F16, 256, 128, 1 << 7),
            ([DataType::F32; 2], DataType::F32, 256, 64, (1 << 4) | (2 << 7) | (2 << 10)),
        ] {
            let output = ArrayType::new_static(accumulator_type, [rows, 32]);
            let inputs = [
                ArrayType::new_static(data_type, [rows, columns]),
                ArrayType::new_static(right_type, [columns, 32]),
                output.clone(),
                ArrayType::scalar(DataType::I64),
            ];
            let call = KernelCallOperation::from_windows(
                Grid::empty(),
                inputs
                    .into_iter()
                    .map(|input| (input, KernelParameterAccess::ReadOnly, ParameterWindow::WholeArray))
                    .chain([(output, KernelParameterAccess::WriteOnly, ParameterWindow::WholeArray)])
                    .collect(),
                vec![],
            )
            .unwrap();
            let definition = KernelDefinition::trace(call, |(references, _)| {
                let [left, right, initial, limit, output] = references.as_slice() else { unreachable!() };
                let context = left.context();
                let input = TmemOperation::AllocateInput { rows: rows as u16, columns: columns as u16, data_type };
                let allocation =
                    TmemOperation::Allocate { rows: rows as u16, columns: 32, data_type: accumulator_type };
                let input = context.bind(Extension(Tmem(input.into())), vec![], &[])?.remove(0);
                let accumulator = context.bind(Extension(Tmem(allocation.into())), vec![], &[])?.remove(0);
                context.bind(Extension(Tmem(TmemOperation::Store.into())), vec![], &[left.read()?, input.clone()])?;
                context.bind(
                    Extension(Tmem(TmemOperation::Store.into())),
                    vec![],
                    &[initial.read()?, accumulator.clone()],
                )?;

                let state = vec![context.scalar::<i64>(0)?, limit.read()?, input, right.clone(), accumulator];
                let results = context.while_loop(
                    4,
                    None,
                    state,
                    |_, state| state[0].less_than(&state[1]),
                    |body, mut state| {
                        let product = TmemOperation::Mma { accumulate: true.into(), left_in_tmem: true };
                        let inputs = [state[2].clone(), state[3].read()?, state[4].clone()];
                        let token = body.bind(Extension(Tmem(product.into())), vec![], &inputs)?;
                        body.bind(Extension(Tmem(TmemOperation::Commit.into())), vec![], &token)?;
                        body.bind(Extension(Tmem(TmemOperation::Wait.into())), vec![], &token)?;
                        state[0] = state[0].add(&body.scalar::<i64>(1)?)?;
                        Ok(state)
                    },
                )?;

                let result = context.bind(Extension(Tmem(TmemOperation::Load.into())), vec![], &results[4..5])?;
                output.write(&result[0])?;
                context.bind(Extension(Tmem(TmemOperation::Release.into())), vec![], &results[4..5])?;
                context.bind(Extension(Tmem(TmemOperation::Release.into())), vec![], &results[2..3])?;
                Ok(())
            })
            .unwrap();
            let kernel = definition.verify().unwrap();
            let target = Target::new(10, 0).unwrap();
            let options = Options::default()
                .with_launch(Launch::new(128).unwrap().with_blocks_per_cluster((rows / 128) as u32).unwrap());
            let schedule = KernelSchedule::default();

            // Only the right input needs a shared transport. Both addresses survive even a zero-trip loop.
            let plan = Plan::new(&kernel, &target, &options, &schedule).unwrap();
            assert_eq!(plan.instruction_scratch.len(), 1);
            assert_eq!(plan.instruction_scratch[0].1, [ArrayType::new_static(right_type, [columns * 32 * 128 / rows])]);
            let module = Compiler.module(&mlir_context, &kernel, &target, &options, &schedule).unwrap();
            let wait = completion_wait(rows / 128);
            let mut sequence = Vec::new();
            for operation in operations(&module) {
                match operation.name().as_str().unwrap() {
                    "nvvm.tcgen05.alloc" => sequence.push("allocate"),
                    "nvvm.tcgen05.st" => sequence.push("store"),
                    "nvvm.tcgen05.wait" => {
                        let kind = operation
                            .attribute("kind")
                            .unwrap()
                            .unwrap()
                            .cast::<Tcgen05WaitKindAttributeRef>()
                            .unwrap();
                        sequence.push(match kind.value().unwrap() {
                            Tcgen05WaitKind::Load => "wait::ld",
                            Tcgen05WaitKind::Store => "wait::st",
                        });
                    }
                    "scf.for"
                        if operation.operand_value(0).unwrap().r#type().unwrap()
                            == mlir_context.signless_integer_type(64).as_ref() =>
                    {
                        sequence.push("loop");
                    }
                    "llvm.call_intrinsic" if is_named(&operation, "llvm.nvvm.tcgen05.mma") => {
                        let guard = operation.parent_operation().unwrap().unwrap();
                        assert_eq!(guard.parent_operation().unwrap().unwrap().name().as_str(), Ok("scf.for"));
                        assert_eq!(
                            operation.string_attribute("intrin").unwrap().string().as_str(),
                            Ok("llvm.nvvm.tcgen05.mma.tensor"),
                        );

                        // The descriptor holds the types of the accumulator, the left input and the right input.
                        let mask = (3 << 4) | (7 << 7) | (7 << 10);
                        assert_eq!(integer_constant(operation.operand_value(3).unwrap()) & mask, types);
                        assert_ne!(integer_constant(operation.operand_value(4).unwrap()), 0);
                        sequence.push("mma");
                    }
                    "nvvm.tcgen05.commit" => sequence.push("commit"),
                    _ if is_named(&operation, wait) => sequence.push("complete"),
                    "nvvm.tcgen05.ld" => sequence.push("load"),
                    "nvvm.tcgen05.dealloc" => {
                        let guard = operation.parent_operation().unwrap().unwrap();
                        assert_eq!(guard.parent_operation().unwrap().unwrap().name().as_str(), Ok("gpu.launch"));
                        sequence.push("release");
                    }
                    _ => {}
                }
            }

            // Each store writes up to 16 columns and each instruction reads eight, whatever the number of elements in
            // them.
            let physical = columns * data_type.bit_width() / 32;
            let widths = |name| {
                named_operations::<2>(&module, name)
                    .map(|operation| integer_constant(operation.operand_value(1).unwrap()))
            };
            let width = physical.next_power_of_two().max(32) as i64;
            assert_eq!(widths("nvvm.tcgen05.alloc"), [width, 32]);
            assert_eq!(widths("nvvm.tcgen05.dealloc"), [32, width]);

            let mut expected = vec!["allocate", "allocate"];
            expected.extend(vec!["store"; physical.div_ceil(16)]);
            expected.extend(["wait::st", "store", "store", "wait::st", "loop"]);
            expected.extend(vec!["mma"; physical / 8]);
            expected.extend(["commit", "complete"]);
            expected.extend(vec!["load"; if accumulator_type == DataType::F32 { 2 } else { 1 }]);
            expected.extend(["wait::ld", "release", "release"]);
            assert_eq!(sequence, expected);
            assert_serializes(&module);
        }
    }

    #[test]
    fn test_lowering_tmem_mma_block_scales() {
        // Each product takes two instructions. The descriptor holds the input formats in bits 7 and 10, the scale
        // format in bits 23 and 24 and the first scale within its group of four in bits 4 and 29. Bit 2 marks a sparse
        // product. The offsets select the tensor memory columns of the left and right groups. A group takes
        // eight columns instead of four if the allocation has more than 128 rows, even if the product reads fewer.
        let unsupported = "packed matrix products with `F8E5M3FNU` scales or `F8E4M3FN` scales per 32 elements \
                           (64 for sparse products) require compute capability 10.7";
        let mlir_context = Context::new();
        for (rows, product, data_types, scales, positions, intrinsic, expected) in [
            (
                128,
                TmemOperation::MmaBlockScaled { accumulate: false.into(), left_in_tmem: false },
                [F8E4M3FN, F8E5M2],
                (F8E8M0FNU, 2, 32),
                0,
                "llvm.nvvm.tcgen05.mma.shared.mxf8f6f4.block_scale.block32",
                [(0x0888_0400, [0, 0]), (0x2888_0410, [0, 0])],
            ),
            (
                256,
                TmemOperation::MmaBlockScaled { accumulate: false.into(), left_in_tmem: true },
                [F8E5M2, F8E4M3FN],
                (F8E8M0FNU, 2, 32),
                0,
                "llvm.nvvm.tcgen05.mma.tensor.mxf8f6f4.block_scale.block32",
                [(0x1088_0080, [0, 0]), (0x3088_0090, [0, 0])],
            ),
            (
                128,
                TmemOperation::MmaNvfp4 { accumulate: false.into(), left_in_tmem: false },
                [DataType::U8; 2],
                (F8E8M0FNU, 8, 32),
                0,
                "llvm.nvvm.tcgen05.mma.shared.mxf4nvf4.block_scale.block16",
                [(0x0888_0480, [0, 0]), (0x0888_0480, [4, 4])],
            ),
            (
                128,
                TmemOperation::MmaNvfp4 { accumulate: false.into(), left_in_tmem: false },
                [DataType::U8; 2],
                (F8E8M0FNU, 4, 32),
                0,
                "llvm.nvvm.tcgen05.mma.shared.mxf4nvf4.block_scale.block32",
                [(0x0888_0480, [0, 0]), (0x4888_04a0, [0, 0])],
            ),
            (
                128,
                TmemOperation::MmaNvfp4 { accumulate: false.into(), left_in_tmem: true },
                [DataType::U8; 2],
                (F8E4M3FN, 8, 24),
                0,
                "llvm.nvvm.tcgen05.mma.tensor.mxf4nvf4.block_scale.block16",
                [(0x0806_0480, [0, 0]), (0x0806_0480, [4, 4])],
            ),
            (
                128,
                TmemOperation::MmaNvfp4 { accumulate: false.into(), left_in_tmem: false },
                [DataType::U8; 2],
                (F8E4M3FN, 8, 256),
                0,
                "llvm.nvvm.tcgen05.mma.shared.mxf4nvf4.block_scale.block16",
                [(0x0808_0480, [0, 0]), (0x0808_0480, [4, 8])],
            ),
            (
                256,
                TmemOperation::MmaNvfp4 { accumulate: false.into(), left_in_tmem: false },
                [DataType::U8; 2],
                (F8E8M0FNU, 8, 256),
                0,
                "llvm.nvvm.tcgen05.mma.shared.mxf4nvf4.block_scale.block16",
                [(0x1088_0480, [0, 0]), (0x1088_0480, [8, 8])],
            ),
            (
                128,
                TmemOperation::MmaSparseBlockScaled { accumulate: false.into() },
                [DataType::U8; 2],
                (F8E4M3FN, 8, 32),
                128,
                "llvm.nvvm.tcgen05.mma.sp.shared.mxf4nvf4.block_scale.block16",
                [(0x0808_0484, [0, 0]), (0x0808_0484, [4, 4])],
            ),
            (
                256,
                TmemOperation::MmaSparseBlockScaled { accumulate: false.into() },
                [DataType::U8; 2],
                (F8E8M0FNU, 4, 32),
                128,
                "llvm.nvvm.tcgen05.mma.sp.shared.mxf4nvf4.block_scale.block32",
                [(0x1088_0484, [0, 0]), (0x5088_04a4, [0, 0])],
            ),
            (
                128,
                TmemOperation::MmaNvfp4 { accumulate: false.into(), left_in_tmem: false },
                [DataType::U8; 2],
                (F8E5M3FNU, 8, 32),
                0,
                "llvm.nvvm.tcgen05.mma.shared.mxf4nvf4.block_scale.block16",
                [(0x0908_0480, [0, 0]), (0x0908_0480, [4, 4])],
            ),
            (
                128,
                TmemOperation::MmaNvfp4 { accumulate: false.into(), left_in_tmem: false },
                [DataType::U8; 2],
                (F8E5M3FNU, 4, 32),
                0,
                "llvm.nvvm.tcgen05.mma.shared.mxf4nvf4.block_scale.block32",
                [(0x0908_0480, [0, 0]), (0x4908_04a0, [0, 0])],
            ),
            (
                128,
                TmemOperation::MmaNvfp4 { accumulate: false.into(), left_in_tmem: false },
                [DataType::U8; 2],
                (F8E4M3FN, 4, 32),
                0,
                "llvm.nvvm.tcgen05.mma.shared.mxf4nvf4.block_scale.block32",
                [(0x0808_0480, [0, 0]), (0x4808_04a0, [0, 0])],
            ),
            (
                128,
                TmemOperation::MmaSparseBlockScaled { accumulate: false.into() },
                [DataType::U8; 2],
                (F8E5M3FNU, 8, 32),
                256,
                "llvm.nvvm.tcgen05.mma.sp.shared.mxf4nvf4.block_scale.block16",
                [(0x0908_1484, [0, 0]), (0x0908_1484, [4, 4])],
            ),
            (
                128,
                TmemOperation::MmaSparseBlockScaled { accumulate: false.into() },
                [DataType::U8; 2],
                (F8E5M3FNU, 4, 32),
                256,
                "llvm.nvvm.tcgen05.mma.sp.shared.mxf4nvf4.block_scale.block32",
                [(0x0908_1484, [0, 0]), (0x4908_14a4, [0, 0])],
            ),
            (
                128,
                TmemOperation::MmaSparseBlockScaled { accumulate: false.into() },
                [DataType::U8; 2],
                (F8E4M3FN, 4, 32),
                256,
                "llvm.nvvm.tcgen05.mma.sp.shared.mxf4nvf4.block_scale.block32",
                [(0x0808_1484, [0, 0]), (0x4808_14a4, [0, 0])],
            ),
            (
                128,
                TmemOperation::MmaSparseBlockScaled { accumulate: false.into() },
                [DataType::U8; 2],
                (F8E8M0FNU, 4, 32),
                256,
                "llvm.nvvm.tcgen05.mma.sp.shared.mxf4nvf4.block_scale.block32",
                [(0x0888_1484, [0, 0]), (0x4888_14a4, [0, 0])],
            ),
        ] {
            let definition = scaled_product(rows, product, data_types, scales, positions, false);
            let kernel = definition.verify().unwrap();
            let options = Options::default()
                .with_launch(Launch::new(128).unwrap().with_blocks_per_cluster((rows / 128) as u32).unwrap());
            let schedule = KernelSchedule::new();
            let target = Target::new(10, 0).unwrap();
            let extended = scales.0 == F8E5M3FNU || scales.0 == F8E4M3FN && scales.1 == 4;
            if extended && !product.sparse() {
                assert!(matches!(
                    Plan::new(&kernel, &target, &options, &schedule).map_err(Error::into_cause),
                    Err(Error::Unsupported { reason, .. }) if reason == unsupported,
                ));
            }

            let target =
                if extended || positions == 256 { Target::new(10, 7).unwrap().with_ptx_version(9, 4) } else { target };
            let module = Compiler.module(&mlir_context, &kernel, &target, &options, &schedule).unwrap();
            let products = named_operations::<2>(&module, "llvm.nvvm.tcgen05.mma").map(|operation| {
                assert_eq!(operation.string_attribute("intrin").unwrap().string().as_str(), Ok(intrinsic));
                // The metadata of a sparse product precedes the scales. Each issue uses two or four columns.
                let offset = |index| {
                    let pointer = producer(operation.operand_value(index).unwrap());
                    let address = producer(pointer.operand_value(0).unwrap());
                    integer_constant(address.operand_value(1).unwrap())
                };
                let first = 5 + usize::from(product.sparse());
                let metadata = product.sparse().then(|| offset(5));
                (integer_constant(operation.operand_value(3).unwrap()), [first, first + 1].map(offset), metadata)
            });
            let metadata = [0, if positions == 256 { 4 } else { 2 }].map(|column| product.sparse().then_some(column));
            assert_eq!(products.map(|(_, _, metadata)| metadata), metadata);
            assert_eq!(products.map(|(descriptor, offsets, _)| (descriptor, offsets)), expected);

            // A sign covers twice as many logical elements on the right as retained elements on the left.
            if product.sparse() && scales.0 == F8E4M3FN {
                let signed = operations(&module).into_iter().filter(|operation| {
                    operation.name().as_str() == Ok("arith.xori")
                        && operation.result_type(0).unwrap().to_string() == "vector<8xi8>"
                });
                let sign_bytes = signed.map(|operation| {
                    let broadcast = producer(operation.operand_value(1).unwrap());
                    let mask = producer(broadcast.operand_value(0).unwrap());
                    let sign = producer(mask.operand_value(0).unwrap());
                    let index = producer(sign.operand_value(1).unwrap());
                    let column = producer(index.operand_value(1).unwrap());
                    integer_constant(column.operand_value(1).unwrap())
                });
                assert_eq!(sign_bytes.collect::<Vec<_>>(), [64, 128].map(|bytes| bytes / scales.1 as i64));
            }

            // A left input in tensor memory arrives as a matrix copy, even though its packed pairs share the element
            // type of sparse metadata.
            let copies = operations(&module)
                .into_iter()
                .filter(|operation| operation.name().as_str() == Ok("nvvm.tcgen05.cp"))
                .map(|copy| {
                    let shape = copy.attribute("shape").unwrap().unwrap();
                    shape.cast::<Tcgen05CpShapeAttributeRef>().unwrap().value().unwrap()
                })
                .collect::<Vec<_>>();
            let count = |shape| copies.iter().filter(|&&copy| copy == shape).count();
            assert_eq!(count(Tcgen05CpShape::Shape128x256b), if product.left_in_tmem() { 2 } else { 0 });
            assert_eq!(count(Tcgen05CpShape::Shape128x128b), positions / 128);
            assert_serializes(&module);
        }

        // With one selector per packed pair, a sparse product reaches the same limit at 64 logical elements per scale.
        let product = TmemOperation::MmaSparseBlockScaled { accumulate: false.into() };
        let definition = scaled_product(128, product, [DataType::U8; 2], (F8E4M3FN, 4, 32), 128, false);
        let kernel = definition.verify().unwrap();
        let target = Target::new(10, 0).unwrap();
        let options = Options::default().with_launch(Launch::new(128).unwrap());
        assert!(matches!(
            Plan::new(&kernel, &target, &options, &KernelSchedule::new()).map_err(Error::into_cause),
            Err(Error::Unsupported { operation: "mosaic_gpu.tmem.mma_sparse_block_scaled", reason })
                if reason == unsupported,
        ));
    }

    #[test]
    fn test_lowering_tmem_mma_row_scales() {
        let context = Context::new();
        let target = Target::new(10, 7).unwrap().with_ptx_version(9, 4);
        let product = TmemOperation::MmaNvfp4 { accumulate: false.into(), left_in_tmem: false };
        for (rows, descriptor) in [(128, 0x0d08_0480), (256, 0x1508_0480)] {
            let definition = scaled_product(rows, product, [DataType::U8; 2], (F8E5M3FNU, 16, 32), 0, false);
            let kernel = definition.verify().unwrap();
            let options = Options::default()
                .with_launch(Launch::new(128).unwrap().with_blocks_per_cluster((rows / 128) as u32).unwrap());
            let module = Compiler.module(&context, &kernel, &target, &options, &KernelSchedule::new()).unwrap();

            // A single copy fills 128 lanes with 16 scales each. Only the right scales use warp multicast.
            let [left, right @ ..] = named_operations::<5>(&module, "nvvm.tcgen05.cp");
            let shape = left.attribute("shape").unwrap().unwrap();
            let shape = shape.cast::<Tcgen05CpShapeAttributeRef>().unwrap().value().unwrap();
            assert_eq!(shape, Tcgen05CpShape::Shape128x128b);
            let none = context.nvvm_tcgen05_cp_multicast_attribute(Tcgen05CpMulticast::None).unwrap();
            let four = context.nvvm_tcgen05_cp_multicast_attribute(Tcgen05CpMulticast::Warpx4).unwrap();
            assert_eq!(left.attribute("multicast").unwrap(), Some(none.as_ref()));
            assert!(right.iter().all(|copy| copy.attribute("multicast").unwrap() == Some(four.as_ref())));

            // Descriptor bit 26 selects one row per lane. The left scales advance one word per four scales.
            for (group, operation) in named_operations::<4>(&module, "llvm.nvvm.tcgen05.mma").into_iter().enumerate() {
                assert_eq!(integer_constant(operation.operand_value(3).unwrap()), descriptor);
                let offsets = [5, 6].map(|index| {
                    let pointer = producer(operation.operand_value(index).unwrap());
                    let address = producer(pointer.operand_value(0).unwrap());
                    integer_constant(address.operand_value(1).unwrap())
                });
                assert_eq!(offsets, [group as i64, 4 * group as i64]);
            }
            assert_serializes(&module);
        }
    }

    #[test]
    fn test_lowering_tmem_mma_block_scales_ptx_version() {
        let product = TmemOperation::MmaBlockScaled { accumulate: false.into(), left_in_tmem: false };
        let definition = scaled_product(128, product, [F8E4M3FN, F8E5M2], (F8E8M0FNU, 2, 32), 0, false);
        let kernel = definition.verify().unwrap();
        let target = Target::new(10, 0).unwrap();
        let options = Options::default().with_launch(Launch::new(128).unwrap());
        let schedule = KernelSchedule::new();

        Plan::new(&kernel, &target.clone().with_ptx_version(8, 8), &options, &schedule).unwrap();
        let older = target.with_ptx_version(8, 7);
        assert!(matches!(
            Plan::new(&kernel, &older, &options, &schedule).map_err(Error::into_cause),
            Err(Error::Unsupported { operation: "mosaic_gpu.tmem.mma_block_scaled", reason })
                if reason == "`tcgen05.mma` with an explicit scale block size requires PTX 8.8 or later",
        ));
    }

    #[test]
    fn test_lowering_tmem_mma_tile_transfers() {
        let mlir_context = Context::new();
        let schedule = KernelSchedule::default();
        for (blocks, depth, columns) in [(1, 128, 128), (1, 128, 512), (2, 128, 128), (1, 64, 128)] {
            let rows = 128 * blocks;
            let left = ArrayType::new_static(DataType::BF16, [rows, depth]);
            let right = ArrayType::new_static(DataType::BF16, [depth, columns]);
            let product = product::definition::<bf16>(&left, &right).unwrap();
            let definition = KernelDefinition::trace(product.operation().clone(), |(references, _)| {
                let context = references[0].context();
                let load = |index| {
                    let zero = context.scalar::<i64>(0)?;
                    let padding = (index == 1 && depth == 64).then_some(bf16::from_f32(0.0));
                    let index = context.scalar::<i64>(index)?;
                    let left =
                        context.tile_load(&references[0], [rows, 64], &[zero.clone(), index.clone()], padding)?;
                    let right = context.tile_load(&references[1], [64, columns], &[index, zero], padding)?;
                    Ok::<_, ProgramError>((
                        ValueProjection::<ArrayType>::into_projected(left)?,
                        ValueProjection::<ArrayType>::into_projected(right)?,
                    ))
                };
                let (left, right) = load(0)?;
                let result = with_tmem_accumulator(&left, &right, |accumulator| {
                    accumulator.wait()?;
                    let (left, right) = load(1)?;
                    accumulator.accumulate(&left, &right)
                })?;
                references[2].write(result.value())
            })
            .unwrap();
            let kernel = definition.verify().unwrap();
            let target = Target::new(10, 0).unwrap().with_maximum_shared_memory_bytes(227 * 1024).unwrap();
            let options = Options::default()
                .with_launch(Launch::new(128).unwrap().with_blocks_per_cluster(blocks as u32).unwrap())
                .with_tma(true);
            let plan = Plan::new(&kernel, &target, &options, &schedule).unwrap();

            // A complete second pair reuses the maps and shared buffers. A padded pair keeps its ordinary loads.
            assert_eq!(plan.matrix.transfers.len(), 1);
            assert_eq!(plan.instruction_scratch.len(), if depth == 128 { 1 } else { 2 });
            let module = Compiler.module(&mlir_context, &kernel, &target, &options, &schedule).unwrap();
            let transfers = operations(&module)
                .into_iter()
                .filter(|operation| operation.name().as_str() == Ok("nvvm.cp.async.bulk.tensor.shared.cluster.global"))
                .count();
            assert_eq!(transfers, 2 * depth / 64);

            // A step along the contraction advances by 16 rows of a swizzled group, i.e., 128 units of 16 bytes. The
            // second instruction for 512 columns starts four groups of 64 columns and 64 rows further.
            let issues = operations(&module)
                .into_iter()
                .filter(|operation| is_named(operation, "llvm.nvvm.tcgen05.mma"))
                .map(|issue| [0, 2].map(|index| constant_offset(issue.operand_value(index).unwrap())))
                .collect::<Vec<_>>();
            let mut expected = vec![[0, 0], [0, 128], [0, 256], [0, 384]];
            if columns == 512 {
                expected.extend([[256, 2048], [256, 2176], [256, 2304], [256, 2432]]);
            }
            assert_eq!(issues[..expected.len()], expected);
            assert_serializes(&module);
        }
    }

    #[test]
    fn test_lowering_tmem_mma_prefetch() {
        let left = ArrayType::new_static(DataType::BF16, [128, 16]);
        let right = ArrayType::new_static(DataType::BF16, [16, 32]);
        let definition = series::definition(&left, &right, &left, &right).unwrap();
        let kernel = definition.verify().unwrap();
        let mlir_context = Context::new();
        let target = Target::new(10, 0).unwrap();
        let options = Options::default().with_launch(Launch::new(128).unwrap());
        let schedule = KernelSchedule::new().with_buffering_depth(NonZeroUsize::new(2).unwrap());

        // One pair of swizzled tiles, two alternating input pairs and a single reinitialized barrier.
        let plan = Plan::new(&kernel, &target, &options, &schedule).unwrap();
        assert_eq!(plan.instruction_scratch.len(), 1);
        assert_eq!(plan.shared_memory.bytes, 15_392);

        for warps in 0..=3 {
            let schedule = match NonZeroUsize::new(warps) {
                None => schedule,
                Some(warps) => schedule.with_producer_warps(warps),
            };
            let module = Compiler.module(&mlir_context, &kernel, &target, &options, &schedule).unwrap();

            let mut sequence = Vec::new();
            for operation in operations(&module) {
                match operation.name().as_str().unwrap() {
                    "vector.load" => sequence.push("pack"),
                    "gpu.barrier" if !sequence.is_empty() => sequence.push("barrier"),
                    "llvm.call_intrinsic" => sequence.push("issue"),
                    "nvvm.tcgen05.commit" => sequence.push("commit"),
                    "nvgpu.device_async_copy" => sequence.push("copy"),
                    "nvgpu.device_async_wait" => sequence.push("drain"),
                    "nvvm.mbarrier.try_wait.parity" => sequence.push("wait"),
                    "nvvm.tcgen05.ld" => break,
                    _ => (),
                }
            }
            let mut expected =
                ["pack", "pack", "pack", "barrier", "issue", "commit", "copy", "copy", "drain", "wait", "barrier"]
                    .repeat(4);
            expected.extend(["pack", "pack", "pack", "barrier", "issue", "commit", "wait"]);
            assert_eq!(sequence, expected);
            assert_serializes(&module);
        }
    }

    #[test]
    fn test_lowering_tmem_mma_joint_products() {
        let left = ArrayType::new_static(DataType::BF16, [128, 16]);
        let right = ArrayType::new_static(DataType::BF16, [16, 32]);
        let definition = series::definition(&left, &right, &left, &right).unwrap();
        let kernel = definition.verify().unwrap();
        let mlir_context = Context::new();
        let target = Target::new(10, 0).unwrap();
        let options = Options::default().with_launch(Launch::new(128).unwrap());
        let schedule = KernelSchedule::new();

        // Five products share four packed tiles of 4 KiB or 1 KiB, one barrier and the address of the allocation.
        let plan = Plan::new(&kernel, &target, &options, &schedule).unwrap();
        assert_eq!(plan.shared_memory.bytes, 10_264);

        // The issues of a pair have no commit, wait or barrier in between.
        let module = Compiler.module(&mlir_context, &kernel, &target, &options, &schedule).unwrap();
        let mut sequence = Vec::new();
        for operation in operations(&module) {
            match operation.name().as_str().unwrap() {
                "vector.load" => sequence.push("pack"),
                "gpu.barrier" if !sequence.is_empty() => sequence.push("barrier"),
                "llvm.call_intrinsic" => sequence.push("issue"),
                "nvvm.tcgen05.commit" => sequence.push("commit"),
                "nvvm.mbarrier.try_wait.parity" => sequence.push("wait"),
                "nvvm.tcgen05.ld" => break,
                _ => (),
            }
        }

        let pack = ["pack"; 3];
        let pair = [&pack[..], &pack, &["barrier", "issue", "issue", "commit", "wait", "barrier"]].concat();
        let last = [&pack[..], &["barrier", "issue", "commit", "wait"]].concat();
        assert_eq!(sequence, [pair.as_slice(), &pair, &last].concat());

        // The products of a pair read different tiles.
        let issues = operations(&module)
            .into_iter()
            .filter(|operation| is_named(operation, "llvm.nvvm.tcgen05.mma"))
            .collect::<Vec<_>>();
        for operand in [1, 2] {
            assert_ne!(issues[0].operand_value(operand).unwrap(), issues[1].operand_value(operand).unwrap());
        }
        assert_serializes(&module);

        // The report marks the issue, the commit and the wait of the first product of each pair.
        let report = Compiler.report(&kernel, &target, &options, &schedule);
        assert_eq!(report.effective_schedule().buffering_depth(), None);
        let joint = report.settings().values().filter(|setting| {
            matches!(setting, KernelSetting::Emulated { effective, .. } if effective == "joint with the next product")
        });
        assert_eq!(joint.count(), 6);
    }

    #[cfg(feature = "xla")]
    #[test]
    #[ignore = "requires a GPU with compute capability 10.0 and PJRT_PLUGIN_CUDA_13_LIB"]
    fn test_lowering_tmem_mma_joint_products_gpu() {
        // Two pairs and an odd last product. Every element depends on all inputs of the product `a * b` or `c * d`.
        let session = gpu_session();
        for (depth, columns) in [(16, 32), (32, 64)] {
            let matrix = |rows: usize, columns: usize, seed: usize| {
                let values =
                    (0..rows * columns).map(|index| (7 * (index / columns) + 5 * (index % columns) + seed) % 8);
                values.collect::<Vec<_>>()
            };

            let inputs = [(128, depth, 0), (depth, columns, 1), (128, depth, 2), (depth, columns, 5)];
            let values = inputs.map(|(rows, columns, seed)| matrix(rows, columns, seed));
            let expected = (0..128 * columns).map(|index| {
                let product = |left: &[usize], right: &[usize]| {
                    let row = index / columns * depth;
                    (0..depth).map(|k| left[row + k] * right[k * columns + index % columns]).sum::<usize>()
                };
                (3 * product(&values[0], &values[1]) + 2 * product(&values[2], &values[3])) as f32
            });
            let expected = Array::matrix(128, columns, expected.collect::<Vec<_>>()).unwrap();

            let types = inputs.map(|(rows, columns, _)| ArrayType::new_static(DataType::BF16, [rows, columns]));
            let definition = series::definition(&types[0], &types[1], &types[2], &types[3]).unwrap();
            let inputs = [0, 1, 2, 3].map(|index| {
                let (rows, columns, _) = inputs[index];
                let values = values[index].iter().map(|&value| bf16::from_f32(value as f32)).collect::<Vec<_>>();
                Array::matrix(rows, columns, values).unwrap()
            });

            let target = Target::new(10, 0).unwrap().with_maximum_shared_memory_bytes(227 * 1024).unwrap();
            let options = Options::default().with_launch(Launch::new(128).unwrap());
            let plan = Plan::new(&definition.verify().unwrap(), &target, &options, &KernelSchedule::new()).unwrap();
            assert_eq!(plan.matrix.joint_products.len(), 2);
            let binding = KernelCompilerBinding::new_with_extensions::<_, _, GpuOperation>(
                Compiler,
                target,
                options,
                KernelSchedule::new(),
                MosaicGpuCustomCallAdapter,
                2,
            )
            .unwrap();
            assert_eq!(run_gpu_kernel(&session, &definition, binding, &inputs), expected.storage_bytes());
        }
    }

    #[cfg(feature = "xla")]
    #[test]
    #[ignore = "requires a GPU with compute capability 10.0 and PJRT_PLUGIN_CUDA_13_LIB"]
    fn test_lowering_tmem_mma_joint_products_rounding_gpu() {
        /// Sums five products of two alternating pairs of inputs.
        #[kernel(crate = "ryft_kernels", extension = self::GpuOperation)]
        fn series<T: ArrayElement>(
            #[input(data_type = T, rank = 2)] a: &Array,
            #[input(data_type = T, rank = 2)] b: &Array,
            #[input(data_type = T, rank = 2)] c: &Array,
            #[input(data_type = T, rank = 2)] d: &Array,
            #[output(data_type = F32, shape = [a.shape()[0], b.shape()[1]])] output: &mut Array,
        ) {
            output.store(tmem_matmul_sum([&a, &c, &c, &a, &a], [&b, &d, &d, &b, &b]));
        }

        /// Compares joint products bit by bit with the same products issued separately.
        fn check<T: ArrayElement + Into<f64>>(session: &Session, [depth, columns]: [usize; 2], convert: fn(f32) -> T) {
            // Signed values of nine magnitudes, so that the partial sums do not fit into the accumulator exactly.
            let inputs = [[128, depth], [depth, columns], [128, depth], [depth, columns]];
            let values = [0, 1, 2, 3].map(|input| {
                let [rows, columns] = inputs[input];
                let values = (0..rows * columns).map(|index| {
                    let value = ((7919 * index + 6101 * input) % 2003) as f32 / 1001.0 - 1.0;
                    value * 2f32.powi((index % 9) as i32 - 4)
                });
                values.collect::<Vec<_>>()
            });

            let types = inputs.map(|shape| ArrayType::new_static(T::data_type(), shape));
            let definition = series::definition::<T>(&types[0], &types[1], &types[2], &types[3]).unwrap();
            let inputs = [0, 1, 2, 3].map(|input| {
                let [rows, columns] = inputs[input];
                Array::matrix(rows, columns, values[input].iter().copied().map(convert).collect()).unwrap()
            });

            // A requested buffering depth keeps the asynchronous copies, which need a wait after each product.
            let target = Target::new(10, 0).unwrap().with_maximum_shared_memory_bytes(227 * 1024).unwrap();
            let options = Options::default().with_launch(Launch::new(128).unwrap());
            let joint = KernelSchedule::new();
            let separate = joint.with_buffering_depth(NonZeroUsize::new(2).unwrap());
            let outputs = [(joint, 2), (separate, 0)].map(|(schedule, products)| {
                let plan = Plan::new(&definition.verify().unwrap(), &target, &options, &schedule).unwrap();
                assert_eq!(plan.matrix.joint_products.len(), products);
                let binding = KernelCompilerBinding::new_with_extensions::<_, _, GpuOperation>(
                    Compiler,
                    target.clone(),
                    options.clone(),
                    schedule,
                    MosaicGpuCustomCallAdapter,
                    2,
                )
                .unwrap();
                run_gpu_kernel(session, &definition, binding, &inputs)
            });
            assert_eq!(outputs[0], outputs[1]);

            // The accumulator rounds, because the exact sums of the same inputs differ from its results.
            let inputs = inputs.map(|input| input.elements::<T>().unwrap());
            let exact = (0..128 * columns).map(|index| {
                let product = |left: &[T], right: &[T]| {
                    let row = index / columns * depth;
                    let terms = (0..depth).map(|k| left[row + k].into() * right[k * columns + index % columns].into());
                    terms.sum::<f64>()
                };
                (3.0 * product(&inputs[0], &inputs[1]) + 2.0 * product(&inputs[2], &inputs[3])) as f32
            });
            let exact = Array::matrix(128, columns, exact.collect::<Vec<_>>()).unwrap();
            assert_ne!(outputs[0], exact.storage_bytes());
        }

        let session = gpu_session();
        for shape in [[16, 32], [64, 64]] {
            check(&session, shape, f16::from_f32);
            check(&session, shape, bf16::from_f32);
        }
    }

    #[test]
    fn test_lowering_tmem_mma_prefetch_multiple_uses() {
        let left = ArrayType::new_static(DataType::BF16, [128, 16]);
        let right = ArrayType::new_static(DataType::BF16, [16, 32]);
        let series = series::definition(&left, &right, &left, &right).unwrap();
        let definition = KernelDefinition::trace(series.operation().clone(), |(references, _)| {
            let left = ValueProjection::<ArrayType>::into_projected(references[0].read()?)?;
            let right = ValueProjection::<ArrayType>::into_projected(references[1].read()?)?;
            let result = with_tmem_accumulator(&left, &right, |accumulator| {
                let reused_left = ValueProjection::<ArrayType>::into_projected(references[2].read()?)?;
                let reused_right = ValueProjection::<ArrayType>::into_projected(references[3].read()?)?;
                accumulator.accumulate(&reused_left, &reused_right)?;
                for _ in 0..2 {
                    let left = ValueProjection::<ArrayType>::into_projected(references[0].read()?)?;
                    let right = ValueProjection::<ArrayType>::into_projected(references[1].read()?)?;
                    accumulator.accumulate(&left, &right)?;
                }
                accumulator.accumulate(&reused_left, &reused_right)
            })?;
            references[4].write(result.value())
        })
        .unwrap();
        let verified = definition.verify().unwrap();
        let target = Target::new(10, 0).unwrap();
        let options = Options::default().with_launch(Launch::new(128).unwrap());
        let schedule = KernelSchedule::default();
        let plan = Plan::new(&verified, &target, &options, &schedule).unwrap();

        // The first pair remains live through the final product. Neither of the next two pairs can overwrite it.
        assert_eq!(plan.prefetches().len(), 6);
        assert!(plan.prefetches().iter().all(|id| !plan.matrix.slots.contains_key(id)));

        let mlir_context = Context::new();
        let module = Compiler.module(&mlir_context, &verified, &target, &options, &schedule).unwrap();
        assert_eq!(module.verify(), Ok(true));
    }

    #[test]
    fn test_lowering_tmem_mma_prefetch_mixed_shapes() {
        let left = ArrayType::new_static(DataType::BF16, [128, 16]);
        let right = ArrayType::new_static(DataType::BF16, [16, 32]);
        let target = Target::new(10, 0).unwrap();
        let options = Options::default().with_launch(Launch::new(128).unwrap());
        let schedule = KernelSchedule::new().with_buffering_depth(NonZeroUsize::new(2).unwrap());

        let wider_left = ArrayType::new_static(DataType::BF16, [128, 32]);
        let taller_right = ArrayType::new_static(DataType::BF16, [32, 32]);
        let mixed = series::definition(&left, &right, &wider_left, &taller_right).unwrap();
        let mixed = mixed.verify().unwrap();
        let larger = target.clone().with_maximum_shared_memory_bytes(51_264).unwrap();
        let plan = Plan::new(&mixed, &larger, &options, &schedule).unwrap();
        assert_eq!(plan.instruction_scratch.len(), 3);
        assert_eq!(plan.shared_memory.bytes, 51_264);
        assert!(matches!(
            Plan::new(&mixed, &target, &options, &schedule),
            Err(Error::SharedMemory { required: 51_264, maximum: 49_152 }),
        ));
    }

    #[test]
    fn test_lowering_issue_split_product() {
        let context = Context::new();
        let source = ValueId::new(RegionId::new(0), AtomId::new(0));
        for (data_types, columns, [transpose, contiguous], descriptor, kind, offsets) in [
            ([BF16; 2], 128, [false, false], 0x0820_0490, 0, [1542, 1542]),
            ([BF16; 2], 256, [false, true], 0x0841_0490, 0, [518, 896]),
            ([BF16; 2], 256, [true, true], 0x0841_8490, 0, [896, 896]),
            ([F8E4M3FN; 2], 128, [false, false], 0x0820_0010, 2, [1542, 1542]),
            ([F8E4M3FN; 2], 256, [false, true], 0x0841_0010, 2, [258, 768]),
            ([F8E4M3FN; 2], 256, [true, true], 0x0841_8010, 2, [384, 768]),
            ([F8E5M2, F8E4M3FN], 128, [false, false], 0x0820_0090, 2, [1542, 1542]),
            ([F8E4M3FN, F8E5M2], 128, [false, true], 0x0821_0410, 2, [258, 384]),
            ([F8E4M3FN, F8E5M2], 128, [true, true], 0x0821_8410, 2, [384, 384]),
        ] {
            let mut block = context.block(&[(context.index_type().as_ref(), context.unknown_location())]);
            let thread = block.argument(0).unwrap().as_ref();
            let mut lowering = lowering(&context, thread, thread);
            lowering.pair_rank = Some(thread);
            let base = lowering.integer(&mut block, 32, 0).unwrap();
            let bytes = data_types[0].bit_width() / 8;
            let (rows, width) = if contiguous { (128, columns / 2) } else { (64, 512 / bytes) };
            let layout = TileLayout::swizzled_matrix(source, rows, width, contiguous, data_types[1]);
            lowering
                .issue_split_product(
                    &mut block,
                    base,
                    MatrixInput::new(layout, base),
                    base,
                    columns,
                    data_types,
                    false,
                    transpose,
                )
                .unwrap();

            // The final issue crosses a swizzle group on each non-transposed tile. Each transposed
            // tile advances by whole rows at its own physical stride.
            let issues = block
                .operations()
                .unwrap()
                .map(Result::unwrap)
                .filter(|operation| operation.name().as_str() == Ok("llvm.call_intrinsic"))
                .collect::<Vec<_>>();
            assert_eq!(issues.len(), layout.contraction() * bytes / 32);
            let issue = issues.last().unwrap();
            assert_eq!(integer_constant(issue.operand_value(3).unwrap()), descriptor);
            assert_eq!(integer_constant(issue.operand_value(5).unwrap()), kind);
            assert_eq!(integer_constant(issue.operand_value(6).unwrap()), 2);
            let addresses = [1, 2].map(|index| producer(issue.operand_value(index).unwrap()));
            assert_eq!(addresses.map(|address| integer_constant(address.operand_value(1).unwrap())), offsets);

            // The exchanged tile has a 64-byte swizzle. Only the narrower right tile uses the same layout.
            if bytes == 1 && transpose {
                let fields = addresses.map(|address| producer(address.operand_value(0).unwrap()));
                let fields = fields.map(|field| integer_constant(field.operand_value(1).unwrap()) as u64);
                let exchanged = 0x8000_4020_0200_0000;
                let transposed = if columns == 128 { exchanged } else { 0x4000_4040_0400_0000 };
                assert_eq!(fields, [exchanged, transposed]);
            }
        }
    }

    #[test]
    fn test_lowering_issue_wide_product() {
        let context = Context::new();
        let source = ValueId::new(RegionId::new(0), AtomId::new(0));
        for (update, [rows, columns], descriptor, offsets) in
            [(false, [64, 128], 0x1020_0490, [1024, 512]), (true, [128, 64], 0x1021_0490, [32, 512])]
        {
            let mut block = context.block(&[(context.index_type().as_ref(), context.unknown_location())]);
            let thread = block.argument(0).unwrap().as_ref();
            let mut lowering = lowering(&context, thread, thread);
            lowering.pair_rank = Some(thread);
            let base = lowering.integer(&mut block, 32, 0).unwrap();
            let layout = TileLayout::swizzled_matrix(source, rows, columns, update, BF16);
            let first = update.then_some(Accumulate::Constant(true));
            lowering.issue_wide_product(&mut block, base, MatrixInput::new(layout, base), base, first).unwrap();

            let issues = block
                .operations()
                .unwrap()
                .map(Result::unwrap)
                .filter(|operation| operation.name().as_str() == Ok("llvm.call_intrinsic"))
                .collect::<Vec<_>>();
            assert_eq!(issues.len(), 8);
            assert_eq!(integer_constant(issues[0].operand_value(3).unwrap()), descriptor);
            assert_eq!(integer_constant(issues[0].operand_value(4).unwrap()) != 0, update);

            // At the second swizzle group the projection skips 128 rows on the left and 64 on the right. The
            // update advances by 32 packed tensor columns on the left and 64 shared rows on the right.
            assert_eq!([1, 2].map(|i| constant_offset(issues[4].operand_value(i).unwrap())), offsets);
        }
    }

    #[test]
    fn test_lowering_tmem_product_swizzled_input() {
        let context = Context::new();
        let mut block = context.block(&[(context.index_type().as_ref(), context.unknown_location())]);
        let thread = block.argument(0).unwrap().as_ref();
        let lowering = lowering(&context, thread, thread);
        let source = ValueId::new(RegionId::new(0), AtomId::new(0));
        let address = lowering.integer(&mut block, 32, 0).unwrap();
        let left = TileLayout::swizzled_matrix(source, 128, 128, false, DataType::BF16);
        let right = TileLayout::swizzled_matrix(source, 128, 128, true, DataType::BF16);
        let input = lowering.tmem_swizzled_input(&mut block, address, left).unwrap();
        lowering
            .tmem_product(&mut block, input, address, address, right, 128, [DataType::BF16; 2], false)
            .unwrap();

        // The same tile advances by columns on the left and by rows on the right. After four issues the left
        // input crosses into the next group of 64 columns, 16 KiB from the start of the tile.
        let mut offsets = Vec::new();
        for operation in block.operations().unwrap().map(Result::unwrap) {
            if operation.name().as_str() == Ok("llvm.call_intrinsic") {
                offsets.push([1, 2].map(|index| {
                    let address = producer(operation.operand_value(index).unwrap());
                    integer_constant(address.operand_value(1).unwrap())
                }));
            }
        }
        assert_eq!(offsets, [[0, 0], [2, 128], [4, 256], [6, 384], [1024, 512], [1026, 640], [1028, 768], [1030, 896]]);
    }

    #[test]
    fn test_lowering_tmem_copy() {
        let mlir_context = Context::new();
        for (blocks, data_type, row_bytes) in [
            (1, DataType::F32, Some(16)),
            (2, BF16, Some(48)),
            (1, BF16, Some(128)),
            (2, BF16, Some(128)),
            (1, DataType::I8, Some(128)),
            (2, DataType::I8, Some(128)),
            (1, F8E4M3FN, Some(128)),
            (2, F8E5M2, Some(128)),
            (1, DataType::U8, None),
            (2, DataType::U8, None),
        ] {
            let rows = 128 * blocks;
            let (r#type, allocate, copy) = if let Some(bytes) = row_bytes {
                let columns = 8 * bytes / data_type.bit_width();
                (
                    ArrayType::new_static(data_type, [rows, columns]),
                    TmemOperation::AllocateInput { rows: rows as u16, columns: columns as u16, data_type },
                    TmemOperation::Copy,
                )
            } else {
                (
                    ArrayType::new_static(DataType::U8, [blocks, 2, 128, 16]),
                    TmemOperation::AllocateSparseMetadata { rows: rows as u16, contraction: 256 },
                    TmemOperation::CopySparseMetadata,
                )
            };
            let input = KernelParameter::whole_array(r#type, KernelParameterAccess::ReadOnly).unwrap();
            let call = KernelCallOperation::new(Grid::empty(), vec![input]).unwrap();
            let definition = KernelDefinition::trace(call, |(references, _)| {
                let context = references[0].context();
                let bind = |operation: TmemOperation, values: &[_]| {
                    context.bind(Extension(Tmem(operation.into())), vec![], values)
                };
                let destination = bind(allocate, &[])?.remove(0);
                let token = bind(copy, &[references[0].read()?, destination.clone()])?;
                bind(TmemOperation::Commit, &token)?;
                bind(TmemOperation::Wait, &token)?;
                bind(TmemOperation::Release, &[destination])?;
                Ok(())
            })
            .unwrap();
            let target = Target::new(10, 0).unwrap();
            let options = Options::default()
                .with_launch(Launch::new(128).unwrap().with_blocks_per_cluster(blocks as u32).unwrap());
            let kernel = definition.verify().unwrap();
            let module =
                Compiler.module(&mlir_context, &kernel, &target, &options, &KernelSchedule::default()).unwrap();

            // An unswizzled eight-row atom spans eight descriptor units and fills four columns. A swizzled atom
            // doubles both counts. The selectors of 256 contraction positions form two separate tiles of 2 KiB.
            let (shape, fields, expected) = match row_bytes {
                Some(16) => (Tcgen05CpShape::Shape128x128b, (1u64 << 46) | (8 << 32) | (1 << 16), vec![(0, 0)]),
                Some(48) => {
                    let fields = (1u64 << 46) | (24 << 32) | (1 << 16);
                    (Tcgen05CpShape::Shape128x128b, fields, vec![(0, 0), (8, 4), (16, 8)])
                }
                Some(128) => {
                    let fields = (6u64 << 61) | (1 << 46) | (64 << 32) | (1 << 16);
                    (Tcgen05CpShape::Shape128x256b, fields, vec![(0, 0), (16, 8), (32, 16), (48, 24)])
                }
                Some(_) => unreachable!(),
                None => (Tcgen05CpShape::Shape128x128b, (1u64 << 46) | (8 << 32), vec![(0, 0), (128, 4)]),
            };
            let shape = mlir_context.nvvm_tcgen05_cp_shape_attribute(shape).unwrap();
            let group = if blocks == 2 { CtaGroupKind::Cta2 } else { CtaGroupKind::Cta1 };
            let group = mlir_context.nvvm_cta_group_kind_attribute(group).unwrap();
            let mut copies = Vec::new();
            for operation in operations(&module) {
                if operation.name().as_str() == Ok("nvvm.tcgen05.cp") {
                    assert_eq!(operation.attribute("shape").unwrap(), Some(shape.as_ref()));
                    assert_eq!(operation.attribute("group").unwrap(), Some(group.as_ref()));
                    let source = producer(operation.operand_value(1).unwrap());
                    let descriptor = producer(source.operand_value(0).unwrap());
                    assert_eq!(descriptor.name().as_str(), Ok("arith.ori"));
                    assert_eq!(integer_constant(descriptor.operand_value(1).unwrap()), fields as i64);
                    let pointer = producer(operation.operand_value(0).unwrap());
                    let destination = producer(pointer.operand_value(0).unwrap());
                    copies.push((
                        integer_constant(source.operand_value(1).unwrap()),
                        integer_constant(destination.operand_value(1).unwrap()),
                    ));
                }
            }
            assert_eq!(copies, expected);

            // Both selector pairs of a byte fall back to positions zero and one unless they are in increasing order.
            if data_type == DataType::U8 {
                for pair in named_operations::<2>(&module, "arith.select") {
                    let order = producer(pair.operand_value(0).unwrap());
                    assert_eq!(
                        order.integer_attribute("predicate").unwrap().signless_value(),
                        IntegerComparisonPredicate::UnsignedLessThan as i64,
                    );
                    assert_eq!(integer_constant(pair.operand_value(2).unwrap()), 0b01_00);
                }
            }
            assert_serializes(&module);
        }
    }

    #[test]
    fn test_lowering_tmem_scale_copy() {
        for (rows, packed, post_scale) in
            [(128, false, false), (256, false, false), (128, true, false), (256, true, false), (128, true, true)]
        {
            let definition = if packed {
                let product = TmemOperation::MmaNvfp4 { accumulate: false.into(), left_in_tmem: false };
                scaled_product(rows, product, [DataType::U8; 2], (F8E4M3FN, 8, 32), 0, post_scale)
            } else {
                let product = TmemOperation::MmaBlockScaled { accumulate: false.into(), left_in_tmem: false };
                scaled_product(rows, product, [F8E4M3FN; 2], (F8E8M0FNU, 2, 32), 0, post_scale)
            };
            let mapped = packed && rows == 256;
            let verified = definition.verify().unwrap();
            let mlir_context = Context::new();
            let target = Target::new(10, 0).unwrap();
            let options = Options::default()
                .with_launch(Launch::new(128).unwrap().with_blocks_per_cluster((rows / 128) as u32).unwrap());

            // Both inputs can be packed directly. Only a tile consumed by arithmetic needs a snapshot.
            let target = if post_scale { target.with_maximum_shared_memory_bytes(131_072).unwrap() } else { target };
            let plan = Plan::new(&verified, &target, &options, &KernelSchedule::default()).unwrap();
            assert_eq!(plan.matrix.direct.len(), if post_scale { 2 } else { 3 });

            let module =
                Compiler.module(&mlir_context, &verified, &target, &options, &KernelSchedule::default()).unwrap();
            assert_eq!(module.verify(), Ok(true));

            let mut post_operations = Vec::new();
            let mut scale_tiles = Vec::new();
            let mut products = Vec::new();
            let mut mapped_rows = Vec::new();
            for operation in operations(&module) {
                let name = operation.name().as_str().unwrap().to_owned();

                // Trace the first two shared byte reads to the 128-row tile selection for each set of scales.
                // A split-product left read starts at `(block_id % 2) * 128`. All other reads enumerate the tiles.
                if name == (if packed { "vector.load" } else { "memref.load" })
                    && scale_tiles.len() < 2
                    && operation.result_type(0).unwrap().to_string() == (if packed { "vector<4xi8>" } else { "i8" })
                    && is_shared(operation.operand_value(0).unwrap())
                {
                    let address = producer(operation.operand_value(1).unwrap());
                    let index = producer(address.operand_value(1).unwrap());
                    let row_start = producer(index.operand_value(0).unwrap());
                    let row = producer(row_start.operand_value(0).unwrap());
                    let quarter = producer(row.operand_value(0).unwrap());
                    let row_base = producer(quarter.operand_value(0).unwrap());
                    assert_eq!(row_base.name().as_str(), Ok("arith.muli"));
                    assert_eq!(integer_constant(row_base.operand_value(1).unwrap()), 128);
                    let tile = producer(row_base.operand_value(0).unwrap());
                    if tile.name().as_str() == Ok("arith.remui") {
                        assert_eq!(
                            tile.operand_value(0).unwrap().cast::<BlockArgumentRef>().unwrap().argument_index(),
                            0,
                        );
                        assert_eq!(integer_constant(tile.operand_value(1).unwrap()), 2);
                    }
                    scale_tiles.push(tile.name().as_str().unwrap().to_owned());
                }

                // A grid step moves a full input tile. The second CTA starts halfway through that tile.
                if mapped
                    && name == "vector.store"
                    && is_shared(operation.operand_value(1).unwrap())
                    && operation.operand_value(0).unwrap().r#type().unwrap().to_string() == "vector<8xi8>"
                {
                    let signed = producer(operation.operand_value(0).unwrap());
                    assert_eq!(signed.name().as_str(), Ok("arith.xori"));
                    let load = producer(signed.operand_value(0).unwrap());
                    assert_eq!(load.name().as_str(), Ok("vector.load"));
                    assert!(!is_shared(load.operand_value(0).unwrap()));
                    assert_eq!(load.result_type(0).unwrap().to_string(), "vector<8xi8>");
                    assert_eq!(load.integer_attribute("alignment").unwrap().signless_value(), 8);
                    assert_eq!(operation.integer_attribute("alignment").unwrap().signless_value(), 8);
                    let address = producer(load.operand_value(1).unwrap());
                    let origin = producer(address.operand_value(0).unwrap());
                    let row_origin = producer(origin.operand_value(0).unwrap());
                    let row_offset = producer(row_origin.operand_value(1).unwrap());
                    let start = producer(row_offset.operand_value(0).unwrap());
                    let physical = producer(address.operand_value(1).unwrap());
                    let row_start = producer(physical.operand_value(0).unwrap());
                    let row = producer(row_start.operand_value(0).unwrap());
                    let offset = producer(row.operand_value(1).unwrap());
                    mapped_rows.push((
                        integer_constant(start.operand_value(1).unwrap()),
                        integer_constant(offset.operand_value(1).unwrap()),
                    ));

                    // The same tile row supplies one sign for all sixteen elements, in both nibbles.
                    let broadcast = producer(signed.operand_value(1).unwrap());
                    assert_eq!(broadcast.name().as_str(), Ok("vector.broadcast"));
                    let mask = producer(broadcast.operand_value(0).unwrap());
                    assert_eq!(mask.name().as_str(), Ok("arith.ori"));
                    let low = producer(mask.operand_value(1).unwrap());
                    assert_eq!(low.name().as_str(), Ok("arith.shrui"));
                    assert_eq!(integer_constant(low.operand_value(1).unwrap()), 4);
                    assert_eq!(low.operand_value(0).unwrap(), mask.operand_value(0).unwrap());
                    let sign = producer(mask.operand_value(0).unwrap());
                    assert!(is_shared(sign.operand_value(0).unwrap()));
                    let index = producer(sign.operand_value(1).unwrap());
                    let scale_row = producer(index.operand_value(0).unwrap());
                    assert_eq!(scale_row.operand_value(0).unwrap(), row_start.operand_value(0).unwrap());
                    let column = producer(index.operand_value(1).unwrap());
                    assert_eq!(column.name().as_str(), Ok("arith.divui"));
                    assert_eq!(column.operand_value(0).unwrap(), physical.operand_value(1).unwrap());
                    assert_eq!(integer_constant(column.operand_value(1).unwrap()), 8);
                }

                if matches!(name.as_str(), "arith.mulf" | "arith.addf") {
                    post_operations.push(name.clone());
                }
                if is_named(&operation, "llvm.nvvm.tcgen05.mma") {
                    let intrinsic = if packed {
                        "llvm.nvvm.tcgen05.mma.shared.mxf4nvf4.block_scale.block16"
                    } else {
                        "llvm.nvvm.tcgen05.mma.shared.mxf8f6f4.block_scale.block32"
                    };
                    assert_eq!(operation.attribute("intrin").unwrap().unwrap().to_string(), format!("\"{intrinsic}\""));
                    assert_eq!(operation.operand_count(), 10);
                    assert_eq!(operation.result_count(), 0);
                    let descriptor = integer_constant(operation.operand_value(3).unwrap());
                    let scale_offsets = [5, 6].map(|index| {
                        let pointer = producer(operation.operand_value(index).unwrap());
                        let address = producer(pointer.operand_value(0).unwrap());
                        integer_constant(address.operand_value(1).unwrap())
                    });
                    products.push((descriptor, scale_offsets));
                }
            }

            if mapped {
                assert_eq!(mapped_rows, [(256, 128), (32, 16)]);
            }
            assert_eq!(scale_tiles, [if rows == 256 { "arith.remui" } else { "arith.divui" }, "arith.divui"]);
            post_operations.dedup();
            assert_eq!(post_operations, if post_scale { vec!["arith.mulf", "arith.addf"] } else { vec![] });

            // `NVFP4` advances by one tile per issue. `MXFP8` selects the next scale within each tile instead.
            let shape = if rows == 256 { 0x1008_0000 } else { 0x0808_0000 };
            if packed {
                let descriptor = shape | 0x480;
                assert_eq!(products, [(descriptor, [0, 0]), (descriptor, [if rows == 256 { 8 } else { 4 }, 4])]);
            } else {
                assert_eq!(products, [(shape | 0x0080_0000, [0, 0]), (shape | 0x2080_0010, [0, 0])]);
            }

            // The mapped product is round-tripped with attribute checks below.
            if !mapped {
                assert_serializes(&module);
            }
        }
    }

    #[test]
    fn test_lowering_tmem_scale_copy_half_rows() {
        let mlir_context = Context::new();
        let target = Target::new(10, 0).unwrap();
        let options = Options::default().with_launch(Launch::new(128).unwrap().with_blocks_per_cluster(2).unwrap());
        let scaled = TmemOperation::MmaBlockScaled { accumulate: false.into(), left_in_tmem: false };
        let packed = TmemOperation::MmaNvfp4 { accumulate: false.into(), left_in_tmem: false };
        for (product, data_types, scales, expected) in [
            (scaled, [F8E4M3FN; 2], (F8E8M0FNU, 2, 32), [(0x0888_0000, [0, 0]), (0x2888_0010, [0, 0])]),
            (scaled, [F8E5M2, F8E4M3FN], (F8E8M0FNU, 2, 32), [(0x0888_0080, [0, 0]), (0x2888_0090, [0, 0])]),
            (packed, [DataType::U8; 2], (F8E4M3FN, 8, 32), [(0x0808_0480, [0, 0]), (0x0808_0480, [4, 4])]),
            (packed, [DataType::U8; 2], (F8E8M0FNU, 4, 32), [(0x0888_0480, [0, 0]), (0x4888_04a0, [0, 0])]),
        ] {
            let definition = scaled_product(128, product, data_types, scales, 0, false);
            let kernel = definition.verify().unwrap();
            let module =
                Compiler.module(&mlir_context, &kernel, &target, &options, &KernelSchedule::default()).unwrap();

            // All warps read the padded left scales of their own block. Each warp pair reads the right scales of its
            // half of the output columns, so one copy covers two tiles.
            let copies = operations(&module)
                .iter()
                .filter(|operation| operation.name().as_str() == Ok("nvvm.tcgen05.cp"))
                .map(|copy| {
                    let shape = copy.attribute("shape").unwrap().unwrap();
                    let shape = shape.cast::<Tcgen05CpShapeAttributeRef>().unwrap().value().unwrap();
                    let multicast = copy.attribute("multicast").unwrap().unwrap();
                    let multicast = multicast.cast::<Tcgen05CpMulticastAttributeRef>().unwrap().value().unwrap();
                    (shape, multicast)
                })
                .collect::<Vec<_>>();
            let groups = scales.1.div_ceil(4);
            let left = vec![(Tcgen05CpShape::Shape32x128b, Tcgen05CpMulticast::Warpx4); groups];
            let right = vec![(Tcgen05CpShape::Shape64x128b, Tcgen05CpMulticast::Warpx20123); groups];
            assert_eq!(copies, [left, right].concat());

            // Both blocks together contribute 128 rows, and every group of four scales takes four columns.
            let products = named_operations::<2>(&module, "llvm.nvvm.tcgen05.mma").map(|issue| {
                let scales = [5, 6].map(|index| {
                    let pointer = producer(issue.operand_value(index).unwrap());
                    let address = producer(pointer.operand_value(0).unwrap());
                    integer_constant(address.operand_value(1).unwrap())
                });
                (integer_constant(issue.operand_value(3).unwrap()), scales)
            });
            assert_eq!(products, expected);
            assert_serializes(&module);
        }
    }

    #[test]
    fn test_lowering_tmem_scale_copy_window() {
        /// Each program reads four of twelve scale columns for its right-hand side input.
        #[kernel(crate = "ryft_kernels", extension = GpuOperation, grid(row = 2, column = 3))]
        fn mapped(
            #[input(data_type = U8, rank = 2)] left: &Array,
            #[input(data_type = U8, rank = 2)] right: &Array,
            #[input(data_type = F8E4M3FN, rank = 2)] left_scales: &Array,
            #[input(data_type = F8E4M3FN, rank = 2, block = [32, 4], index = [row, column])] right_scales: &Array,
            #[output(data_type = F32, shape = [256, 96], block = [128, 32], index = [row, column])] output: &mut Array,
        ) {
            output.store(tmem_scaled_matmul(left.load(), right.load(), left_scales.load(), right_scales.load()));
        }

        let definition = mapped::definition(
            &ArrayType::new_static(DataType::U8, [128, 32]),
            &ArrayType::new_static(DataType::U8, [32, 32]),
            &ArrayType::new_static(DataType::F8E4M3FN, [128, 4]),
            &ArrayType::new_static(DataType::F8E4M3FN, [64, 12]),
        )
        .unwrap();
        let kernel = definition.verify().unwrap();
        let context = Context::new();
        let target = Target::new(10, 0).unwrap();
        let options = Options::default().with_launch(Launch::new(128).unwrap()).with_mma(Mma::Tmem);
        let module = Compiler.module(&context, &kernel, &target, &options, &KernelSchedule::default()).unwrap();

        // Follow the sign stores to their original scale reads. Only the reads include the mapped origin and stride.
        let mut strides = Vec::new();
        for store in operations(&module) {
            if store.name().as_str() != Ok("vector.store") {
                continue;
            }
            let sign = producer(store.operand_value(0).unwrap());
            if sign.name().as_str() != Ok("arith.andi") {
                continue;
            }
            let load = producer(sign.operand_value(0).unwrap());
            assert_eq!(load.result_type(0).unwrap().to_string(), "vector<4xi8>");
            assert!(!is_shared(load.operand_value(0).unwrap()));
            let address = producer(load.operand_value(1).unwrap());
            let source = producer(address.operand_value(1).unwrap());
            let destination = producer(store.operand_value(2).unwrap());
            let input_row = producer(source.operand_value(0).unwrap());
            let output_row = producer(destination.operand_value(0).unwrap());
            assert_eq!(input_row.operand_value(0).unwrap(), output_row.operand_value(0).unwrap());
            assert_eq!(source.operand_value(1).unwrap(), destination.operand_value(1).unwrap());
            strides.push((
                integer_constant(input_row.operand_value(1).unwrap()),
                integer_constant(output_row.operand_value(1).unwrap()),
            ));
        }
        assert_eq!(strides, [(4, 4), (12, 4)]);
        assert_serializes(&module);
    }

    #[test]
    fn test_lowering_tmem_scale_copy_multicast() {
        let (definition, options) = multicast_product();
        let kernel = definition.verify().unwrap();
        let context = Context::new();
        let target = Target::new(10, 0).unwrap();
        let schedule = KernelSchedule::default();
        let report = Compiler.report(&kernel, &target, &options, &schedule);
        assert_eq!(report.settings()["tma"], KernelSetting::Applied("TMA".into()));
        assert_eq!(report.settings()["instruction[7]"], KernelSetting::Applied("cp.async.bulk multicast".into()));
        let module = Compiler.module(&context, &kernel, &target, &options, &schedule).unwrap();

        let [launch] = named_operations(&module, "gpu.launch");
        let body = launch.region(0).unwrap().blocks().unwrap().next().unwrap().unwrap();
        let block = body.argument(0).unwrap().as_ref();
        let [copy] = named_operations(&module, "nvvm.cp.async.bulk.shared.cluster.global");
        let [charge] = named_operations(&module, "nvvm.mbarrier.arrive.expect_tx");
        let leader = copy.parent_operation().unwrap().unwrap();
        assert_eq!(leader.parent_operation().unwrap(), charge.parent_operation().unwrap());
        assert_eq!(copy.operand_value(2).unwrap(), charge.operand_value(0).unwrap());
        assert_eq!(integer_constant(copy.operand_value(3).unwrap()), 32 * 8);
        assert_eq!(integer_constant(charge.operand_value(1).unwrap()), 32 * 8);
        assert!(operations(&module).iter().any(|wait| {
            wait.name().as_str() == Ok("llvm.call_intrinsic")
                && wait.string_attribute("intrin").unwrap().string().as_str()
                    == Ok("llvm.nvvm.mbarrier.try.wait.parity.scope.cluster.space.cta")
                && wait.operand_value(0).unwrap() == copy.operand_value(2).unwrap()
        }));

        // The leader of each pair in the first cluster reads the 32 rows of eight scales that belong to its own
        // program. Both blocks of the pair receive them at the same address.
        let cluster = body.argument(12).unwrap().as_ref();
        let [scales] = operations(&module)
            .into_iter()
            .filter(|operation| {
                operation
                    .integer_attribute("mosaic_gpu.from_kernel_arg_idx")
                    .is_ok_and(|index| index.signless_value() == 3)
            })
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();
        let scales = scales.result(0).unwrap().as_ref();
        let mut destinations = Vec::new();
        for rank in 0..4 {
            let value = |input| evaluate(input, vec![(cluster, 0), (block, rank), (scales, 0)]);
            assert_eq!(value(leader.operand_value(0).unwrap()), usize::from(rank % 2 == 0));
            destinations.push(value(copy.operand_value(0).unwrap()));
            assert_eq!(value(copy.operand_value(1).unwrap()), rank / 2 * 256);
            assert_eq!(value(copy.operand_value(4).unwrap()), 0b11 << (rank / 2 * 2));
        }
        destinations.dedup();
        assert_eq!(destinations.len(), 1);
        assert_serializes(&module);
    }

    #[cfg(feature = "xla")]
    #[test]
    #[ignore = "requires a GPU with compute capability 10.0 and PJRT_PLUGIN_CUDA_13_LIB"]
    fn test_lowering_tmem_scale_copy_multicast_gpu() {
        // Every packed pair contains two ones. The first pair of blocks uses positive unit scales, the
        // second negative scales of twice the magnitude. A multicast to the wrong pair changes every sum.
        let (definition, options) = multicast_product();
        let binding = KernelCompilerBinding::new_with_extensions::<_, _, GpuOperation>(
            Compiler,
            Target::new(10, 0).unwrap(),
            options,
            KernelSchedule::new(),
            MosaicGpuCustomCallAdapter,
            2,
        )
        .unwrap();
        let inputs = [
            Array::matrix(512, 64, vec![0x22u8; 512 * 64]).unwrap(),
            Array::matrix(64, 64, vec![0x22u8; 64 * 64]).unwrap(),
            Array::matrix(256, 8, vec![1.0f32; 256 * 8]).unwrap().convert_element_type(F8E4M3FN).unwrap(),
            Array::matrix(64, 8, [[1.0f32; 32 * 8], [-2.0; 32 * 8]].concat())
                .unwrap()
                .convert_element_type(F8E4M3FN)
                .unwrap(),
        ];
        let output = run_gpu_kernel(&gpu_session(), &definition, binding, &inputs);
        let expected = Array::matrix(512, 32, [[128.0f32; 256 * 32], [-256.0; 256 * 32]].concat()).unwrap();
        assert_eq!(output.len(), expected.storage_bytes().len());
        assert_eq!(output.iter().zip(expected.storage_bytes()).position(|(x, y)| x != y), None);
    }

    #[test]
    fn test_lowering_tmem_scale_copy_serialization() {
        // Omitted group and multicast attributes would still verify with their single-CTA defaults.
        let product = TmemOperation::MmaNvfp4 { accumulate: false.into(), left_in_tmem: false };
        let definition = scaled_product(256, product, [DataType::U8; 2], (F8E4M3FN, 8, 32), 0, false);
        let verified = definition.verify().unwrap();
        let target = Target::new(10, 0).unwrap();
        let options = Options::default().with_launch(Launch::new(128).unwrap().with_blocks_per_cluster(2).unwrap());
        let mlir_context = Context::new();
        let module = Compiler.module(&mlir_context, &verified, &target, &options, &KernelSchedule::default()).unwrap();

        let restored_context = Context::new();
        let restored = deserialize(&restored_context, &serialize(&module).unwrap());
        let group = restored_context.nvvm_cta_group_kind_attribute(CtaGroupKind::Cta2).unwrap();
        let shape = restored_context.nvvm_tcgen05_cp_shape_attribute(Tcgen05CpShape::Shape32x128b).unwrap();
        let multicast = restored_context.nvvm_tcgen05_cp_multicast_attribute(Tcgen05CpMulticast::Warpx4).unwrap();
        let load = restored_context.nvvm_tcgen05_ld_st_shape_attribute(Tcgen05LdStShape::Shape16x256b).unwrap();
        let wait = restored_context.nvvm_tcgen05_wait_kind_attribute(Tcgen05WaitKind::Load).unwrap();

        let mut sequence = Vec::new();
        for operation in operations(&restored) {
            let name = operation.name().as_str().unwrap().to_owned();
            if matches!(
                name.as_str(),
                "nvvm.tcgen05.alloc"
                    | "nvvm.tcgen05.dealloc"
                    | "nvvm.tcgen05.commit"
                    | "nvvm.tcgen05.relinquish_alloc_permit"
                    | "nvvm.tcgen05.cp",
            ) {
                assert_eq!(operation.attribute("group").unwrap(), Some(group.as_ref()));
            }
            match name.as_str() {
                "nvvm.tcgen05.alloc" => sequence.push("allocate"),
                "nvvm.fence.proxy" => sequence.push("proxy"),
                "nvvm.tcgen05.fence" => {
                    let kind =
                        operation.attribute("kind").unwrap().unwrap().cast::<Tcgen05FenceKindAttributeRef>().unwrap();
                    sequence.push(kind.value().unwrap().as_str());
                }
                "nvvm.tcgen05.cp" => {
                    assert_eq!(operation.attribute("shape").unwrap(), Some(shape.as_ref()));
                    assert_eq!(operation.attribute("multicast").unwrap(), Some(multicast.as_ref()));
                    sequence.push("copy");
                }
                "llvm.call_intrinsic" if is_named(&operation, "llvm.nvvm.tcgen05.mma") => sequence.push("issue"),
                "nvvm.tcgen05.commit" => {
                    assert_eq!(operation.operand_count(), 2);
                    assert_eq!(integer_constant(operation.operand_value(1).unwrap()), 3);
                    sequence.push("commit");
                }
                _ if is_named(&operation, completion_wait(2)) => sequence.push("wait"),
                "nvvm.tcgen05.ld" => {
                    assert_eq!(operation.attribute("shape").unwrap(), Some(load.as_ref()));
                    assert_eq!(operation.result_type(0).unwrap().to_string(), "vector<16xi32>");
                    sequence.push("load");
                }
                "nvvm.tcgen05.wait" => {
                    assert_eq!(operation.attribute("kind").unwrap(), Some(wait.as_ref()));
                    sequence.push("wait::ld");
                }
                "nvvm.tcgen05.dealloc" => sequence.push("release"),
                "nvvm.tcgen05.relinquish_alloc_permit" => sequence.push("relinquish"),
                _ => (),
            }
        }

        let mut expected =
            ["allocate", "proxy", "after", "copy", "copy", "commit", "wait", "before", "after"].repeat(2);
        expected.extend(["allocate", "relinquish", "proxy", "after", "issue", "issue", "commit", "wait"]);
        expected.extend(["before", "after", "load", "load", "wait::ld", "before"]);
        expected.extend(["release", "release", "release"]);
        assert_eq!(sequence, expected);
    }

    #[test]
    fn test_lowering_tmem_wait() {
        let left = ArrayType::new_static(DataType::BF16, [128, 32]);
        let right = ArrayType::new_static(DataType::BF16, [32, 32]);
        let product = product::definition::<bf16>(&left, &right).unwrap();
        let target = Target::new(10, 0).unwrap();
        let options = Options::default().with_launch(Launch::new(128).unwrap());
        let schedule = KernelSchedule::default();
        for dependent in [false, true] {
            let definition = KernelDefinition::trace(product.operation().clone(), |(references, _)| {
                let left = ValueProjection::<ArrayType>::into_projected(references[0].read()?)?;
                let right = ValueProjection::<ArrayType>::into_projected(references[1].read()?)?;
                let result = with_tmem_accumulator(&left, &right, |accumulator| {
                    let next = right.matrix_transpose()?;
                    let next = if dependent { next.matrix_transpose()? } else { next };
                    accumulator.accumulate(&left, &next)
                })?;
                references[2].write(result.value())
            })
            .unwrap();
            let kernel = definition.verify().unwrap();

            // The wait publishes a single result. The second transpose reads the result of the first one, so each of
            // the two needs a barrier of its own.
            let mut expected = if dependent { ["store", "barrier"].repeat(2) } else { vec!["store"] };
            expected.insert(0, "commit");
            expected.extend(["wait", "retire", "barrier"]);

            let check = |options: &Options| {
                let mlir_context = Context::new();
                let module = Compiler.module(&mlir_context, &kernel, &target, options, &schedule).unwrap();

                let mut sequence = Vec::new();
                for operation in operations(&module) {
                    match operation.name().as_str().unwrap() {
                        "nvvm.tcgen05.commit" => sequence.push("commit"),
                        "memref.store" if !sequence.is_empty() => sequence.push("store"),
                        "nvvm.mbarrier.try_wait.parity" => sequence.push("wait"),
                        "nvvm.mbarrier.inval" => sequence.push("retire"),
                        "gpu.barrier" if !sequence.is_empty() => {
                            let retired = sequence.last() == Some(&"retire");
                            sequence.push("barrier");
                            if retired {
                                break;
                            }
                        }
                        _ => (),
                    }
                }

                // One iteration of a transpose stores several elements.
                sequence.dedup();
                assert_eq!(sequence, expected);
                assert_serializes(&module);
            };
            check(&options);

            // Assigning the transpose to one warp still leaves the block-wide publication to the wait.
            let work = LoopWork::new(&kernel).unwrap();
            let transpose = work.entry().rows().next().unwrap();
            let plan = Schedule::ordinary(&work).with_rows(128, |roles| roles.assign(1..2, &transpose)).unwrap();
            check(&options.clone().with_loop_schedule(LoopSchedule::Explicit(plan)));
        }
    }

    #[test]
    fn test_lowering_tmem_wait_in_every_thread() {
        // The load of the last product can share its barrier with the wait, so every thread waits. An array operation
        // between the commit and the wait needs the barrier of the wait. So do a load that reads a mask and one that
        // stages its result in shared memory.
        #[kernel(crate = "ryft_kernels", extension = GpuOperation, grid(column = 2))]
        fn staged(
            #[input(data_type = BF16, rank = 2)] left: &Array,
            #[input(data_type = BF16, rank = 2, block = [64, 256], index = [0, column])] right: &Array,
            #[input(data_type = F32, rank = 2)] rows: &Array,
            #[output(data_type = BF16, shape = [128, 512], block = [128, 256], index = [0, column])] output: &mut Array,
        ) {
            output.store((tmem_matmul(left.load(), right.load()) * rows.load()) as bf16);
        }

        let left = ArrayType::new_static(DataType::BF16, [128, 32]);
        let right = ArrayType::new_static(DataType::BF16, [32, 32]);
        let product = product::definition::<bf16>(&left, &right).unwrap();
        let parameters = [
            (left.clone(), KernelParameterAccess::ReadOnly),
            (right.clone(), KernelParameterAccess::ReadOnly),
            (ArrayType::new_static(DataType::F32, [128, 32]), KernelParameterAccess::WriteOnly),
            (right.clone(), KernelParameterAccess::WriteOnly),
        ]
        .map(|(array, access)| KernelParameter::whole_array(array, access).unwrap());
        let call = KernelCallOperation::new(Grid::empty(), parameters.into()).unwrap();
        let overlapped = KernelDefinition::trace(call, |(references, _)| {
            let context = references[0].context();
            let bind = |operation, inputs: &[_]| context.bind(Extension(Tmem(operation)), vec![], inputs);
            let right = references[1].read()?;
            let allocate = TmemOperation::Allocate { rows: 128, columns: 32, data_type: DataType::F32 };
            let accumulator = bind(allocate.into(), &[])?;
            let issue = TmemOperation::Mma { accumulate: false.into(), left_in_tmem: false };
            let token = bind(issue.into(), &[references[0].read()?, right.clone(), accumulator[0].clone()])?;
            bind(TmemOperation::Commit.into(), &token)?;
            let transpose = ValueProjection::<ArrayType>::into_projected(right)?.matrix_transpose()?;
            bind(TmemOperation::Wait.into(), &token)?;
            let result = bind(TmemOperation::Load.into(), &accumulator)?;
            bind(TmemOperation::Release.into(), &accumulator)?;
            references[2].write(&result[0])?;
            references[3].write(transpose.value())
        })
        .unwrap();

        let parameters = [
            (left.clone(), KernelParameterAccess::ReadOnly),
            (right.clone(), KernelParameterAccess::ReadOnly),
            (ArrayType::new_static(DataType::I64, [128, 1]), KernelParameterAccess::ReadOnly),
            (ArrayType::new_static(DataType::F16, [128, 32]), KernelParameterAccess::WriteOnly),
        ]
        .map(|(array, access)| KernelParameter::whole_array(array, access).unwrap());
        let call = KernelCallOperation::new(Grid::empty(), parameters.into()).unwrap();
        let masked = KernelDefinition::trace(call, |(references, _)| {
            let context = references[0].context();
            references[3].write(&context.full([128, 32], f16::ZERO)?)?;
            context.for_loop(0..2, None, references.clone(), |index, state| {
                let context = index.context();
                let bind = |operation, inputs: &[_]| context.bind(Extension(Tmem(operation)), vec![], inputs);
                let mask = ArrayType::new_static(DataType::Boolean, [128, 32]);
                let mask = state[2].read()?.greater_than_or_equal(&index)?.broadcast(mask, &[0, 1])?;
                let allocate = TmemOperation::Allocate { rows: 128, columns: 32, data_type: DataType::F32 };
                let accumulator = bind(allocate.into(), &[])?;
                let issue = TmemOperation::Mma { accumulate: false.into(), left_in_tmem: false };
                let token = bind(issue.into(), &[state[0].read()?, state[1].read()?, accumulator[0].clone()])?;
                bind(TmemOperation::Commit.into(), &token)?;
                bind(TmemOperation::Wait.into(), &token)?;
                let result = bind(TmemOperation::Load.into(), &accumulator)?;
                context.masked_store(&state[3], &result[0].convert_element_type(DataType::F16)?, &mask)?;
                bind(TmemOperation::Release.into(), &accumulator)?;
                Ok(state)
            })?;

            Ok(())
        })
        .unwrap();

        let [left, right] = [[128, 64], [64, 512]].map(|shape| ArrayType::new_static(DataType::BF16, shape));
        let staged = staged::definition(&left, &right, &ArrayType::new_static(DataType::F32, [128, 1])).unwrap();
        let context = Context::new();
        let target = Target::new(10, 0).unwrap().with_maximum_shared_memory_bytes(227 * 1024).unwrap();
        for (definition, threads, blocks, tma, every) in [
            (&product, 128, 1, false, true),
            (&product, 192, 1, false, false),
            (&product, 128, 2, false, false),
            (&overlapped, 128, 1, false, false),
            (&masked, 128, 1, false, false),
            (&staged, 128, 1, true, false),
        ] {
            let kernel = definition.verify().unwrap();
            let launch = Launch::new(threads).unwrap().with_blocks_per_cluster(blocks).unwrap();
            let options = Options::default().with_launch(launch).with_tma(tma);
            let module = Compiler.module(&context, &kernel, &target, &options, &KernelSchedule::new()).unwrap();
            let mut sequence = Vec::new();
            for operation in operations(&module) {
                match operation.name().as_str().unwrap() {
                    "nvvm.tcgen05.commit" => sequence.push("commit"),
                    _ if is_named(&operation, completion_wait(blocks as usize)) => {
                        // A wait with cluster scope has a loop of its own.
                        let mut parent = operation.parent_operation().unwrap().unwrap();
                        if blocks == 2 {
                            parent = parent.parent_operation().unwrap().unwrap();
                        }

                        assert_eq!(parent.name().as_str(), Ok(if every { "gpu.launch" } else { "scf.if" }));
                        sequence.push("wait");
                    }
                    "gpu.barrier" if !sequence.is_empty() => sequence.push("barrier"),
                    "nvvm.tcgen05.fence" => sequence.push("fence"),
                    "nvvm.mbarrier.inval" => sequence.push("retire"),
                    "nvvm.tcgen05.wait" => sequence.push("load"),
                    _ => (),
                }
            }

            let start = sequence.iter().position(|step| *step == "commit").unwrap();

            // The invalidation follows the block barrier of the load if the other threads can still wait.
            let expected = if every {
                ["commit", "wait", "fence", "load", "fence", "barrier", "retire"]
            } else {
                ["commit", "wait", "retire", "fence", "barrier", "fence", "load"]
            };

            assert_eq!(sequence[start..start + expected.len()], expected);
            assert_serializes(&module);
        }
    }

    #[test]
    fn test_lowering_tmem_reset_completion_barrier() {
        let mlir_context = Context::new();
        let target = Target::new(10, 0).unwrap();
        let shared = [(ArrayType::new_static(DataType::I64, [1]), 16)];
        let shared = SharedMemory::new(shared.into(), target.maximum_shared_memory_bytes()).unwrap();
        let launch = Launch::new(128).unwrap();
        let module =
            build(&mlir_context, &target, launch, "reset", &[], &shared, &[], [1, 1, 1], |block, _, shared, _| {
                let mut lowering = lowering(&mlir_context, block.argument(3)?.as_ref(), block.argument(9)?.as_ref());
                lowering.synchronization =
                    vec![CtaSynchronization::new(NonZeroU32::new(128).unwrap(), HashMap::new())?];

                // Each step initializes the barrier, invalidates it or does both. The replay can only order them with
                // the waits of other threads if the lowering records every change.
                let barrier = lowering.tmem_issue_barrier(block, shared[0])?;
                let token = TmemToken::new(ValueId::new(RegionId::new(0), AtomId::new(0)), barrier);
                let mut resets = vec![1];
                for step in 0..3 {
                    match step {
                        0 => lowering.tmem_wait(block, &token, false)?,
                        1 => lowering.stage_matrices(block, &[], barrier)?,
                        _ => lowering.tmem_retire(block, &token)?,
                    }

                    let events = lowering.synchronization[0].events();
                    resets.push(events.filter(|event| **event == SynchronizationEvent::ResetCompletionBarrier).count());
                }

                assert_eq!(resets, [1, 2, 4, 5]);
                Ok(())
            })
            .unwrap();

        let changes = operations(&module)
            .iter()
            .filter_map(|operation| match operation.name().as_str().unwrap() {
                "nvvm.mbarrier.init" => Some("initialize"),
                "nvvm.mbarrier.inval" => Some("invalidate"),
                _ => None,
            })
            .collect::<Vec<_>>();
        assert_eq!(changes, ["initialize", "invalidate", "initialize", "invalidate", "invalidate"]);
    }

    #[test]
    fn test_lowering_tmem_test_barriers() {
        let context = Context::new();
        let schedule = KernelSchedule::default();
        for (threads, blocks) in [(128, 1), (192, 1), (128, 2)] {
            let left = ArrayType::new_static(DataType::BF16, [128 * blocks as usize, 16]);
            let right = ArrayType::new_static(DataType::BF16, [16, 32]);
            let definition = product::definition::<bf16>(&left, &right).unwrap();
            let kernel = definition.verify().unwrap();
            let target = Target::new(10, 0).unwrap();
            let options =
                Options::default().with_launch(Launch::new(threads).unwrap().with_blocks_per_cluster(blocks).unwrap());
            let ordinary = Compiler.report(&kernel, &target, &options, &schedule);
            let key = Compiler.code_generation_key(&target, &options, &ordinary).unwrap();
            let choice = Schedule::ordinary(&LoopWork::new(&kernel).unwrap()).with_barrier_tests().unwrap();
            let options = options.with_loop_schedule(LoopSchedule::Explicit(choice));
            let report = Compiler.report(&kernel, &target, &options, &schedule);
            assert_eq!(report.settings()["test_barriers"], KernelSetting::Applied("tensor memory".into()));
            assert_ne!(key, Compiler.code_generation_key(&target, &options, &report).unwrap());

            let module = Compiler.module(&context, &kernel, &target, &options, &schedule).unwrap();
            let [commit] = named_operations(&module, "nvvm.tcgen05.commit");
            let test = if blocks == 2 {
                "llvm.nvvm.mbarrier.test.wait.parity.scope.cluster.space.cta"
            } else {
                "nvvm.mbarrier.test.wait"
            };

            let [test] = named_operations(&module, test);
            let [wait] = named_operations(&module, completion_wait(blocks as usize));
            let [retire] = named_operations(&module, "nvvm.mbarrier.inval");
            let barrier = commit.operand_value(0).unwrap();
            for operation in [test, wait, retire] {
                assert_eq!(operation.operand_value(0).unwrap(), barrier);
            }
            assert_eq!(integer_constant(test.operand_value(1).unwrap()), 0);
            assert_eq!(wait.operand_value(1).unwrap(), test.operand_value(1).unwrap());

            // Both members of a cluster test their local barrier. Only the commit is restricted to the leader.
            let issuer = test.parent_operation().unwrap().unwrap();
            let thread = producer(issuer.operand_value(0).unwrap());
            assert_eq!(thread.name().as_str(), Ok("arith.cmpi"));
            assert_eq!(integer_constant(thread.operand_value(1).unwrap()), if threads == 192 { 128 } else { 1 });

            // Only the blocking wait depends on the probe. Retiring the barrier must happen on both paths. A wait with
            // cluster scope has a loop of its own.
            let mut guard = wait.parent_operation().unwrap().unwrap();
            if blocks == 2 {
                assert_eq!(guard.name().as_str(), Ok("scf.while"));
                guard = guard.parent_operation().unwrap().unwrap();
            }

            let pending = producer(guard.operand_value(0).unwrap());
            assert_eq!(pending.name().as_str(), Ok("arith.xori"));
            assert_eq!(producer(pending.operand_value(0).unwrap()), test);
            assert_ne!(integer_constant(pending.operand_value(1).unwrap()), 0);
            assert_eq!(guard.parent_block().unwrap(), test.parent_block().unwrap());
            assert_eq!(retire.parent_block().unwrap(), test.parent_block().unwrap());
            assert_serializes(&module);
        }
    }

    #[test]
    fn test_lowering_tmem_store() {
        // Only a row that needs more than 256 registers bounds the loads ahead of its stores. An `F16` element takes
        // half a register until the store widens it. With 192 threads, the stores already sit in a branch.
        let context = Context::new();
        let target = Target::new(10, 0).unwrap().with_maximum_shared_memory_bytes(227 * 1024).unwrap();
        for (data_type, columns, threads, bounded) in [
            (DataType::F32, 512, 128, true),
            (DataType::F32, 512, 192, false),
            (DataType::F32, 256, 128, false),
            (DataType::F16, 512, 128, false),
        ] {
            let inputs = [(DataType::F16, [128, 16]), (DataType::F16, [16, columns]), (data_type, [128, columns])].map(
                |(data_type, shape)| {
                    let bytes = shape[0] * shape[1] * data_type.bit_width() / 8;
                    Array::new(ArrayType::new_static(data_type, shape), vec![0; bytes]).unwrap()
                },
            );
            let product = TmemOperation::Mma { accumulate: true.into(), left_in_tmem: false };
            let definition = tmem_product(product, &inputs, 2, TmemOperation::Load, false, 1);
            let kernel = definition.verify().unwrap();
            let options = Options::default().with_launch(Launch::new(threads).unwrap());
            let module = Compiler.module(&context, &kernel, &target, &options, &KernelSchedule::new()).unwrap();

            // Thread 33 moves row 33 of the array and its warp addresses the second row tile of the accumulator.
            let [launch] = named_operations(&module, "gpu.launch");
            let body = launch.region(0).unwrap().blocks().unwrap().next().unwrap().unwrap();
            let thread = body.argument(3).unwrap().as_ref();
            let mut events = Vec::new();
            for operation in operations(&module) {
                match operation.name().as_str().unwrap() {
                    "vector.load" => {
                        let index = evaluate(operation.operand_value(1).unwrap(), vec![(thread, 33)]);
                        events.push(("load", index - 33 * columns));
                    }
                    "nvvm.tcgen05.st" => {
                        let address = evaluate(operation.operand_value(0).unwrap(), vec![(thread, 33)]);
                        events.push(("store", address - (1 << 21)));
                    }
                    "nvvm.bar.warp.sync" => events.push(("barrier", 0)),
                    "nvvm.tcgen05.wait" => break,
                    _ => {}
                }
            }

            let mut expected = Vec::new();
            for column in (0..columns).step_by(16) {
                if bounded && column >= 192 {
                    expected.extend([("store", column - 192), ("barrier", 0)]);
                }
                expected.push(("load", column));
                if !bounded {
                    expected.push(("store", column));
                }
            }
            if bounded {
                expected.extend((columns - 192..columns).step_by(16).map(|column| ("store", column)));
            }
            assert_eq!(events, expected);
            assert_serializes(&module);
        }
    }

    #[test]
    fn test_lowering_tmem_store_pair() {
        let context = Context::new();
        let target = Target::new(10, 0).unwrap().with_maximum_shared_memory_bytes(227 * 1024).unwrap();
        let options = Options::default();
        let schedule = KernelSchedule::new();

        // Only adjacent, disjoint slices with two direct inputs can share a wait. Using the same input twice
        // keeps its shared snapshot. A trailing index must still go through the ordinary address calculation.
        for (start, reuse, paired) in
            [(Some(64), false, true), (Some(32), false, false), (Some(64), true, false), (None, false, false)]
        {
            let tile = ArrayType::new_static(DataType::F32, [128, 64]);
            let parameters =
                [KernelParameterAccess::ReadOnly, KernelParameterAccess::ReadOnly, KernelParameterAccess::WriteOnly]
                    .map(|access| KernelParameter::whole_array(tile.clone(), access).unwrap());
            let call = KernelCallOperation::new(Grid::empty(), parameters.into()).unwrap();
            let definition = KernelDefinition::trace(call, |(references, _)| {
                let context = references[0].context();
                let bind = |operation, inputs: &[_]| context.bind(Extension(operation), vec![], inputs);
                let allocate = TmemOperation::Allocate { rows: 128, columns: 128, data_type: DataType::F32 };
                let sum = bind(Tmem(allocate.into()), &[])?;
                let left = references[0].read()?;
                let right = if reuse { left.clone() } else { references[1].read()? };
                let first = TmemSlice::new(0, 64)?;
                let mut inputs = vec![right, sum[0].clone()];
                let second = if let Some(start) = start {
                    TmemSlice::new(start, 64)?
                } else {
                    inputs.push(context.scalar::<u32>(1)?);
                    first.with_index(64, 2)?
                };
                let store = |slice| TmemOperation::Store.with_slice(1, slice).map(GpuOperation::Tmem);
                bind(store(first)?, &[left, sum[0].clone()])?;
                bind(store(second)?, &inputs)?;
                // Even an indexed read can write directly to the complete output window.
                let load = TmemOperation::Load.with_slice(0, if start.is_some() { first } else { second })?;
                let result = bind(GpuOperation::Tmem(load), &inputs[1..])?;
                bind(Tmem(TmemOperation::Release.into()), &sum)?;
                references[2].write(&result[0])
            })
            .unwrap();
            let kernel = definition.verify().unwrap();
            let module = Compiler.module(&context, &kernel, &target, &options, &schedule).unwrap();
            for load in named_operations::<8>(&module, "vector.load") {
                assert_eq!(is_shared(load.operand_value(0).unwrap()), reuse);
            }

            for store in named_operations::<32>(&module, "vector.store") {
                assert!(!is_shared(store.operand_value(1).unwrap()));
            }

            // Thread 33 is lane one of the second warp. It moves row 33 of each tile, and its warp addresses the second
            // row tile of the accumulator.
            let [launch] = named_operations(&module, "gpu.launch");
            let body = launch.region(0).unwrap().blocks().unwrap().next().unwrap().unwrap();
            let thread = body.argument(3).unwrap().as_ref();
            let mut stores = Vec::new();
            for store in named_operations::<8>(&module, "nvvm.tcgen05.st") {
                let load = producer(producer(store.operand_value(1).unwrap()).operand_value(0).unwrap());
                assert_eq!(load.name().as_str(), Ok("vector.load"));
                let array = producer(load.operand_value(0).unwrap());
                stores.push((
                    array.integer_attribute("mosaic_gpu.from_kernel_arg_idx").ok().map(|index| index.signless_value()),
                    evaluate(load.operand_value(1).unwrap(), vec![(thread, 33)]),
                    evaluate(store.operand_value(0).unwrap(), vec![(thread, 33)]),
                ));
            }
            let expected = [(0, 0), (1, usize::from(start.unwrap_or(64)))].map(|(array, first)| {
                [0, 16, 32, 48].map(|column| {
                    let source = if reuse { None } else { Some(array) };
                    (source, 33 * 64 + column, (1 << 21) + first + column)
                })
            });
            assert_eq!(stores, expected.concat());

            let mut events = Vec::new();
            for operation in operations(&module) {
                match operation.name().as_str().unwrap() {
                    "nvvm.tcgen05.st" => events.push("store"),
                    "nvvm.tcgen05.wait" => events.push("wait"),
                    "gpu.barrier" if !events.is_empty() => events.push("publish"),
                    "nvvm.tcgen05.ld" => break,
                    _ => {}
                }
            }
            let mut expected = vec!["store"; if paired { 8 } else { 4 }];
            expected.extend(["wait", "publish"]);
            assert_eq!(events, expected.repeat(if paired { 1 } else { 2 }));
        }
    }

    #[test]
    fn test_lowering_tmem_load_column_pairs() {
        let context = Context::new();
        let target = Target::new(10, 0).unwrap();
        for (rows, columns, shape) in [
            (128, 32, "16x256b"),
            (128, 96, "16x256b"),
            (128, 256, "16x256b"),
            (256, 64, "16x256b"),
            (128, 48, "32x32b"),
            (64, 32, "32x32b"),
        ] {
            let left = ArrayType::new_static(DataType::BF16, [rows, 16]);
            let right = ArrayType::new_static(DataType::BF16, [16, columns]);
            let definition = product::definition::<bf16>(&left, &right).unwrap();
            let kernel = definition.verify().unwrap();
            let blocks = rows.div_ceil(128);
            let options = Options::default()
                .with_launch(Launch::new(128).unwrap().with_blocks_per_cluster(blocks as u32).unwrap());
            let module = Compiler.module(&context, &kernel, &target, &options, &KernelSchedule::new()).unwrap();

            let loads = operations(&module)
                .into_iter()
                .filter(|operation| operation.name().as_str() == Ok("nvvm.tcgen05.ld"))
                .collect::<Vec<_>>();
            assert!(!loads.is_empty());
            assert!(loads.iter().all(|load| load.to_string().contains(&format!("shape_{shape}"))));
            if shape == "32x32b" {
                assert_serializes(&module);
                continue;
            }

            // Follow every word from its row and column in tensor memory to its position in the output. Each element
            // must arrive exactly once.
            let [launch] = named_operations(&module, "gpu.launch");
            let body = launch.region(0).unwrap().blocks().unwrap().next().unwrap().unwrap();
            let [block, thread] = [0, 3].map(|index| body.argument(index).unwrap().as_ref());
            let mut stored = vec![0; rows * columns];
            for operation in operations(&module) {
                if operation.name().as_str() != Ok("vector.store") || is_shared(operation.operand_value(1).unwrap()) {
                    continue;
                }

                let shuffle = producer(operation.operand_value(0).unwrap());
                let words = shuffle.dense_integer_64_array_attribute("mask").unwrap().values().collect::<Vec<_>>();
                let load = producer(producer(shuffle.operand_value(0).unwrap()).operand_value(0).unwrap());
                assert!(loads.contains(&load));
                for rank in 0..blocks {
                    for index in 0..128 {
                        let values = vec![(block, rank), (thread, index)];
                        let address = evaluate(load.operand_value(0).unwrap(), values.clone());
                        let position = evaluate(operation.operand_value(2).unwrap(), values);
                        for (offset, &word) in words.iter().enumerate() {
                            let word = word as usize;
                            let row = 128 * rank + (address >> 16) + index % 32 / 4 + 8 * (word / 2 % 2);
                            let column = (address & 0xffff) + 8 * (word / 4) + 2 * (index % 4) + word % 2;
                            assert_eq!(position + offset, row * columns + column);
                            stored[position + offset] += 1;
                        }
                    }
                }
            }

            assert_eq!(stored, vec![1; rows * columns]);
            assert_serializes(&module);
        }
    }

    #[cfg(feature = "xla")]
    #[test]
    #[ignore = "requires a GPU with compute capability 10.0 and PJRT_PLUGIN_CUDA_13_LIB"]
    fn test_lowering_tmem_load_column_pairs_gpu() {
        // The product at each position is 256 times its row plus its column. Only the device can check which elements
        // a thread receives from each load. The second kernel also adds half of the row, so each element needs the
        // summand of its own row.
        #[kernel(crate = "ryft_kernels", extension = GpuOperation)]
        fn shifted(
            #[input(data_type = BF16, rank = 2)] left: &Array,
            #[input(data_type = BF16, rank = 2)] right: &Array,
            #[input(data_type = F32, rank = 2)] rows: &Array,
            #[output(data_type = F32, shape = [left.shape()[0], right.shape()[1]])] output: &mut Array,
        ) {
            output.store(tmem_matmul(left.load(), right.load()) + rows.load());
        }

        let session = gpu_session();
        for (rows, columns) in [(128, 32), (128, 64), (128, 96), (128, 128), (128, 256), (256, 64)] {
            let left = (0..16 * rows).map(|index| match index % 16 {
                0 => (index / 16) as f32,
                1 => 1.0,
                _ => 0.0,
            });

            let right = (0..16 * columns).map(|index| match index / columns {
                0 => 256.0,
                1 => (index % columns) as f32,
                _ => 0.0,
            });

            let types = [[rows, 16], [16, columns]].map(|shape| ArrayType::new_static(DataType::BF16, shape));
            let inputs = [
                Array::matrix(rows, 16, left.map(bf16::from_f32).collect::<Vec<_>>()).unwrap(),
                Array::matrix(16, columns, right.map(bf16::from_f32).collect::<Vec<_>>()).unwrap(),
                Array::matrix(rows, 1, (0..rows).map(|row| row as f32 / 2.0).collect::<Vec<_>>()).unwrap(),
            ];

            let product = product::definition::<bf16>(&types[0], &types[1]).unwrap();
            let summand = ArrayType::new_static(DataType::F32, [rows, 1]);
            let shifted = shifted::definition(&types[0], &types[1], &summand).unwrap();
            for (definition, inputs, factor) in [(product, &inputs[..2], 256.0), (shifted, &inputs[..], 256.5)] {
                let launch = Launch::new(128).unwrap().with_blocks_per_cluster(rows as u32 / 128).unwrap();
                let binding = KernelCompilerBinding::new_with_extensions::<_, _, GpuOperation>(
                    Compiler,
                    Target::new(10, 0).unwrap(),
                    Options::default().with_launch(launch),
                    KernelSchedule::new(),
                    MosaicGpuCustomCallAdapter,
                    2,
                )
                .unwrap();
                let output = run_gpu_kernel(&session, &definition, binding, inputs);
                let expected =
                    (0..rows * columns).map(|index| factor * (index / columns) as f32 + (index % columns) as f32);
                let expected = Array::matrix(rows, columns, expected.collect::<Vec<_>>()).unwrap();
                assert_eq!(output.len(), expected.storage_bytes().len());
                assert_eq!(output.iter().zip(expected.storage_bytes()).position(|(x, y)| x != y), None);
            }
        }

        // A slice can start at any group of eight columns, also between two groups of 32 columns.
        let input = Array::matrix(128, 64, (0..128 * 64).map(|index| index as f32).collect::<Vec<_>>()).unwrap();
        for start in [8, 24] {
            let parameters = [
                (ArrayType::new_static(DataType::F32, [128, 64]), KernelParameterAccess::ReadOnly),
                (ArrayType::new_static(DataType::F32, [128, 32]), KernelParameterAccess::WriteOnly),
            ]
            .map(|(array, access)| KernelParameter::whole_array(array, access).unwrap());
            let call = KernelCallOperation::new(Grid::empty(), parameters.into()).unwrap();
            let definition = KernelDefinition::trace(call, |(references, _)| {
                let context = references[0].context();
                let bind = |operation, inputs: &[_]| context.bind(Extension(Tmem(operation)), vec![], inputs);
                let allocate = TmemOperation::Allocate { rows: 128, columns: 64, data_type: DataType::F32 };
                let accumulator = bind(allocate.into(), &[])?;
                bind(TmemOperation::Store.into(), &[references[0].read()?, accumulator[0].clone()])?;
                let load = TmemOperation::Load.with_slice(0, TmemSlice::new(start, 32)?)?;
                let result = bind(load, &accumulator)?;
                bind(TmemOperation::Release.into(), &accumulator)?;
                references[1].write(&result[0])
            })
            .unwrap();

            let binding = KernelCompilerBinding::new_with_extensions::<_, _, GpuOperation>(
                Compiler,
                Target::new(10, 0).unwrap(),
                Options::default().with_launch(Launch::new(128).unwrap()),
                KernelSchedule::new(),
                MosaicGpuCustomCallAdapter,
                2,
            )
            .unwrap();
            let output = run_gpu_kernel(&session, &definition, binding, std::slice::from_ref(&input));
            let expected = (0..128 * 32).map(|index| (index / 32 * 64 + start as usize + index % 32) as f32);
            let expected = Array::matrix(128, 32, expected.collect::<Vec<_>>()).unwrap();
            assert_eq!(output, expected.storage_bytes());
        }
    }

    #[test]
    fn test_lowering_tmem_load_row_factors() {
        #[kernel(crate = "ryft_kernels", extension = GpuOperation, grid(tile = 2))]
        fn scaled(
            #[input(data_type = BF16, rank = 2)] left: &Array,
            #[input(data_type = BF16, rank = 2)] right: &Array,
            #[input(data_type = F32, rank = 2, block = [128, 1], index = [0, tile])] rows: &Array,
            #[input(data_type = F32, rank = 2, block = [1, 1], index = [0, tile])] scale: &Array,
            #[output(data_type = F32, shape = [128, 64], block = [128, 32], index = [0, tile])] output: &mut Array,
        ) {
            output.store(tmem_matmul(left.load(), right.load()) * rows.load() * scale.load());
        }

        let left = ArrayType::new_static(DataType::BF16, [128, 16]);
        let right = ArrayType::new_static(DataType::BF16, [16, 32]);
        let rows = ArrayType::new_static(DataType::F32, [128, 2]);
        let scale = ArrayType::new_static(DataType::F32, [1, 2]);
        let definition = scaled::definition(&left, &right, &rows, &scale).unwrap();
        let kernel = definition.verify().unwrap();
        let context = Context::new();
        let target = Target::new(10, 0).unwrap();
        let options = Options::default().with_launch(Launch::new(128).unwrap());
        let module = Compiler.module(&context, &kernel, &target, &options, &KernelSchedule::default()).unwrap();
        assert_eq!(module.verify(), Ok(true));

        // The first two stores pack the inputs. The other 16 write one pair of columns each, multiplied twice in the
        // original order, directly to the output.
        let [_, _, stores @ ..] = named_operations::<18>(&module, "vector.store");
        let [launch] = named_operations(&module, "gpu.launch");
        let body = launch.region(0).unwrap().blocks().unwrap().next().unwrap().unwrap();
        let [block, thread] = [0, 3].map(|index| body.argument(index).unwrap().as_ref());
        for store in stores {
            assert!(!is_shared(store.operand_value(1).unwrap()));
            let second = producer(store.operand_value(0).unwrap());
            let first = producer(second.operand_value(0).unwrap());
            assert_eq!(producer(first.operand_value(0).unwrap()).name().as_str(), Ok("vector.shuffle"));
            let factors = [first, second].map(|multiply| {
                assert_eq!(multiply.name().as_str(), Ok("arith.mulf"));
                let broadcast = producer(multiply.operand_value(1).unwrap());
                assert_eq!(broadcast.name().as_str(), Ok("vector.broadcast"));
                let load = producer(broadcast.operand_value(0).unwrap());
                assert!(!is_shared(load.operand_value(0).unwrap()));
                load.operand_value(1).unwrap()
            });

            // A thread stores elements of four rows, and each one needs the factor of its own row. The windows of the
            // second tile start at column 32 of the output and at column one of the factors.
            for index in 0..128 {
                let evaluate = |value| evaluate(value, vec![(block, 1), (thread, index)]);
                let position = evaluate(store.operand_value(2).unwrap());
                let (row, column) = (position / 64, position % 64);
                assert!(column >= 32);
                assert_eq!(factors.map(evaluate), [2 * row + 1, 1]);
            }
        }
    }

    #[test]
    fn test_lowering_tmem_load_row_summand_cluster() {
        // The second block stores rows 128 to 255, so it must also read the summands of these rows.
        #[kernel(crate = "ryft_kernels", extension = GpuOperation)]
        fn shifted(
            #[input(data_type = BF16, rank = 2)] left: &Array,
            #[input(data_type = BF16, rank = 2)] right: &Array,
            #[input(data_type = F32, rank = 2)] rows: &Array,
            #[output(data_type = F32, shape = [256, 32])] output: &mut Array,
        ) {
            output.store(tmem_matmul(left.load(), right.load()) + rows.load());
        }

        let left = ArrayType::new_static(DataType::BF16, [256, 16]);
        let right = ArrayType::new_static(DataType::BF16, [16, 32]);
        let rows = ArrayType::new_static(DataType::F32, [256, 1]);
        let definition = shifted::definition(&left, &right, &rows).unwrap();
        let kernel = definition.verify().unwrap();
        let context = Context::new();
        let target = Target::new(10, 0).unwrap();
        let options = Options::default().with_launch(Launch::new(128).unwrap().with_blocks_per_cluster(2).unwrap());
        let module = Compiler.module(&context, &kernel, &target, &options, &KernelSchedule::new()).unwrap();
        let [launch] = named_operations(&module, "gpu.launch");
        let body = launch.region(0).unwrap().blocks().unwrap().next().unwrap().unwrap();
        let [block, thread] = [0, 3].map(|index| body.argument(index).unwrap().as_ref());

        let mut stored = vec![0; 256 * 32 / 2];
        for store in operations(&module) {
            if store.name().as_str() != Ok("vector.store") || is_shared(store.operand_value(1).unwrap()) {
                continue;
            }

            let sum = producer(store.operand_value(0).unwrap());
            assert_eq!(sum.name().as_str(), Ok("arith.addf"));
            let summand = producer(producer(sum.operand_value(1).unwrap()).operand_value(0).unwrap());
            assert_eq!(summand.name().as_str(), Ok("memref.load"));
            for rank in 0..2 {
                for index in 0..128 {
                    let [position, row] = [store.operand_value(2).unwrap(), summand.operand_value(1).unwrap()]
                        .map(|value| evaluate(value, vec![(block, rank), (thread, index)]));
                    assert_eq!(row, position / 32);
                    stored[position / 2] += 1;
                }
            }
        }
        assert_eq!(stored, vec![1; 256 * 32 / 2]);
        assert_serializes(&module);
    }

    #[test]
    fn test_lowering_tmem_load_conversion() {
        #[kernel(crate = "ryft_kernels", extension = GpuOperation, grid(column = 2))]
        fn squared<T: ArrayElement>(
            #[input(data_type = T, rank = 2)] left: &Array,
            #[input(data_type = T, rank = 2, block = [64, 256], index = [0, column])] right: &Array,
            #[input(data_type = F32, rank = 2)] rows: &Array,
            #[output(data_type = T, shape = [256, 512], block = [256, 256], index = [0, column])] output: &mut Array,
            #[output(data_type = F32, shape = [512, 256], block = [256, 256], index = [column, 0])] widened: &mut Array,
        ) {
            let product = tmem_matmul(left.load(), right.load());
            let shifted = product + product + rows.load();
            let result = (shifted * shifted) as T;
            output.store(result);
            widened.store(result as f32);
        }

        // Neither the accumulator nor the converted tile fits in shared memory. Each block doubles, shifts and squares
        // its own rows in registers. Both stores use the same rounded pair of columns.
        let rows = ArrayType::new_static(DataType::F32, [256, 1]);
        let types = |data_type| [[256, 64], [64, 512]].map(|shape| ArrayType::new_static(data_type, shape));
        let [left, right] = types(DataType::BF16);
        let brain = squared::definition::<bf16>(&left, &right, &rows).unwrap();
        let [left, right] = types(DataType::F16);
        let half = squared::definition::<f16>(&left, &right, &rows).unwrap();
        for (definition, vector) in [(brain, "vector<2xbf16>"), (half, "vector<2xf16>")] {
            let kernel = definition.verify().unwrap();
            let context = Context::new();
            let target = Target::new(10, 0).unwrap();
            let options = Options::default().with_launch(Launch::new(128).unwrap().with_blocks_per_cluster(2).unwrap());
            let module = Compiler.module(&context, &kernel, &target, &options, &KernelSchedule::new()).unwrap();

            let [] = named_operations(&module, "nvvm.mapa");
            let [launch] = named_operations(&module, "gpu.launch");
            let body = launch.region(0).unwrap().blocks().unwrap().next().unwrap().unwrap();
            let [block, thread, cluster] = [0, 3, 12].map(|index| body.argument(index).unwrap().as_ref());
            let stores = operations(&module)
                .into_iter()
                .filter(|op| op.name().as_str() == Ok("vector.store") && !is_shared(op.operand_value(1).unwrap()))
                .collect::<Vec<_>>();
            assert_eq!(stores.len(), 256);
            for &[narrow, wide] in stores.as_chunks::<2>().0 {
                // The second program writes the right half of the first output and the lower half of the second.
                let [first, second] = [narrow, wide].map(|store| {
                    evaluate(store.operand_value(2).unwrap(), vec![(block, 3), (thread, 0), (cluster, 1)])
                });
                assert_eq!(first % 512, 256 + second % 256);
                assert_eq!(second / 256, 256 + first / 512);

                let [conversion, extension] = [narrow, wide].map(|store| producer(store.operand_value(0).unwrap()));
                assert_eq!(conversion.name().as_str(), Ok("arith.truncf"));
                assert_eq!(extension.name().as_str(), Ok("arith.extf"));
                assert_eq!(producer(extension.operand_value(0).unwrap()), conversion);
                assert_eq!(conversion.result_type(0).unwrap().to_string(), vector);
                let square = producer(conversion.operand_value(0).unwrap());
                assert_eq!(square.name().as_str(), Ok("arith.mulf"));
                assert_eq!(square.operand_value(0).unwrap(), square.operand_value(1).unwrap());
                let shift = producer(square.operand_value(0).unwrap());
                assert_eq!(shift.name().as_str(), Ok("arith.addf"));
                assert_eq!(producer(shift.operand_value(1).unwrap()).name().as_str(), Ok("vector.broadcast"));
                let double = producer(shift.operand_value(0).unwrap());
                assert_eq!(double.name().as_str(), Ok("arith.addf"));
                assert_eq!(double.operand_value(0).unwrap(), double.operand_value(1).unwrap());
            }

            assert_serializes(&module);
        }
    }

    #[test]
    fn test_lowering_tmem_load_conversion_half_rows() {
        #[kernel(crate = "ryft_kernels", extension = GpuOperation)]
        fn rounded(
            #[input(data_type = BF16, rank = 2)] left: &Array,
            #[input(data_type = BF16, rank = 2)] right: &Array,
            #[output(data_type = BF16, shape = [64, 32])] output: &mut Array,
        ) {
            output.store(tmem_matmul(left.load(), right.load()) as bf16);
        }

        let left = ArrayType::new_static(DataType::BF16, [64, 16]);
        let right = ArrayType::new_static(DataType::BF16, [16, 32]);
        let definition = rounded::definition(&left, &right).unwrap();
        let kernel = definition.verify().unwrap();
        let context = Context::new();
        let target = Target::new(10, 0).unwrap();
        let options = Options::default().with_launch(Launch::new(128).unwrap());
        let module = Compiler.module(&context, &kernel, &target, &options, &KernelSchedule::new()).unwrap();

        // Each thread rounds the 16 columns that it holds and packs them into eight words.
        let [conversion] = named_operations(&module, "arith.truncf");
        assert_eq!(conversion.result_type(0).unwrap().to_string(), "vector<16xbf16>");
        assert_serializes(&module);
    }

    #[test]
    fn test_lowering_tmem_load_conversion_narrow_columns() {
        #[kernel(crate = "ryft_kernels", extension = GpuOperation)]
        fn scaled(
            #[input(data_type = BF16, rank = 2)] left: &Array,
            #[input(data_type = BF16, rank = 2)] right: &Array,
            #[input(data_type = F32, rank = 2)] rows: &Array,
            #[output(data_type = BF16, shape = [128, 56])] output: &mut Array,
        ) {
            output.store((tmem_matmul(left.load(), right.load()) * rows.load()) as bf16);
        }

        let left = ArrayType::new_static(DataType::BF16, [128, 16]);
        let right = ArrayType::new_static(DataType::BF16, [16, 56]);
        let rows = ArrayType::new_static(DataType::F32, [128, 1]);
        let definition = scaled::definition(&left, &right, &rows).unwrap();
        let kernel = definition.verify().unwrap();
        let context = Context::new();
        let target = Target::new(10, 0).unwrap();
        let options = Options::default().with_launch(Launch::new(128).unwrap());
        let module = Compiler.module(&context, &kernel, &target, &options, &KernelSchedule::new()).unwrap();

        // Each thread reads the factor of its row once and repeats it for loads of 32, 16 and 8 columns.
        let factors = named_operations::<3>(&module, "vector.broadcast");
        assert_eq!(
            factors.map(|factor| factor.result_type(0).unwrap().to_string()),
            ["vector<32xf32>", "vector<16xf32>", "vector<8xf32>"],
        );
        let [first, second, third] = factors.map(|factor| factor.operand_value(0).unwrap());
        assert_eq!(first, second);
        assert_eq!(first, third);
        assert_serializes(&module);
    }

    #[test]
    fn test_lowering_tmem_load_conversion_extra_use() {
        #[kernel(crate = "ryft_kernels", extension = GpuOperation)]
        fn rounded(
            #[input(data_type = F16, rank = 2)] left: &Array,
            #[input(data_type = F16, rank = 2)] right: &Array,
            #[output(data_type = F16, shape = [128, 32])] output: &mut Array,
            #[output(data_type = F32, shape = [128, 32])] widened: &mut Array,
            #[output(data_type = F16, shape = [128, 32])] duplicate: &mut Array,
        ) {
            let product = tmem_matmul(left.load(), right.load()) as f16;
            output.store(product);
            widened.store(product as f32);
            duplicate.store(product);
        }

        let left = ArrayType::new_static(DataType::F16, [128, 16]);
        let right = ArrayType::new_static(DataType::F16, [16, 32]);
        let definition = rounded::definition(&left, &right).unwrap();
        let kernel = definition.verify().unwrap();
        let context = Context::new();
        let target = Target::new(10, 0).unwrap();
        let options = Options::default().with_launch(Launch::new(128).unwrap());
        let module = Compiler.module(&context, &kernel, &target, &options, &KernelSchedule::new()).unwrap();

        // The third use needs the original snapshot after the first two writes.
        let [conversion, ..] = named_operations::<16>(&module, "arith.truncf");
        assert_eq!(conversion.result_type(0).unwrap().to_string(), "f16");
        let [widen, ..] = named_operations::<16>(&module, "arith.extf");
        assert!(is_shared(producer(widen.operand_value(0).unwrap()).operand_value(0).unwrap()));
        assert_serializes(&module);
    }

    #[test]
    fn test_lowering_tmem_load_masked() {
        // A mask with one value per row lets each thread store its row directly. Any other mask needs both tiles,
        // including one with a single value for all rows and one whose values select the columns of a square tile.
        for (shape, limits, axes, alignment, generated) in [
            ([128, 12], [128, 1], [0, 1], Some(8), false),
            ([128, 64], [128, 1], [0, 1], Some(16), false),
            ([256, 64], [256, 1], [0, 1], Some(16), false),
            ([256, 64], [256, 1], [0, 1], Some(16), true),
            ([128, 64], [1, 64], [0, 1], None, false),
            ([128, 64], [1, 1], [0, 1], None, false),
            ([128, 128], [128, 1], [1, 0], None, false),
        ] {
            let parameters = [
                (ArrayType::new_static(DataType::F32, shape), KernelParameterAccess::ReadOnly),
                (ArrayType::new_static(DataType::I64, limits), KernelParameterAccess::ReadOnly),
                (ArrayType::new_static(DataType::F16, shape), KernelParameterAccess::WriteOnly),
            ];
            let parameters =
                parameters.map(|(r#type, access)| KernelParameter::whole_array(r#type, access).unwrap()).to_vec();
            let call = KernelCallOperation::new(Grid::empty(), parameters).unwrap();
            let definition = KernelDefinition::trace(call, |(references, _)| {
                let [input, bounds, output] = references.as_slice() else { unreachable!() };
                let context = input.context();
                output.write(&context.full(shape, f16::ZERO)?)?;
                let [rows, columns] = shape.map(|size| size as u16);
                let allocation = if columns == 12 {
                    TmemOperation::AllocateInput { rows, columns, data_type: DataType::F32 }
                } else {
                    TmemOperation::Allocate { rows, columns, data_type: DataType::F32 }
                };
                let sum = context.bind(Extension(Tmem(allocation.into())), vec![], &[])?.remove(0);
                context.bind(Extension(Tmem(TmemOperation::Store.into())), vec![], &[input.read()?, sum.clone()])?;
                let state = vec![sum, bounds.clone(), output.clone()];
                let state = context.for_loop(0..2, None, state, |index, state| {
                    let context = index.context();
                    let mask = ArrayType::new_static(DataType::Boolean, shape);
                    let rows = if generated { context.iota::<i64>(limits, 0)? } else { state[1].read()? };
                    let start = index.add(&context.scalar::<i64>(1)?)?;
                    let mask = rows.greater_than_or_equal(&start)?.broadcast(mask, &axes)?;
                    let result = context.bind(Extension(Tmem(TmemOperation::Load.into())), vec![], &state[..1])?;
                    context.masked_store(&state[2], &result[0].convert_element_type(DataType::F16)?, &mask)?;
                    Ok(state)
                })?;
                context.bind(Extension(Tmem(TmemOperation::Release.into())), vec![], &state[..1])?;
                Ok(())
            })
            .unwrap();

            let kernel = definition.verify().unwrap();
            let target = Target::new(10, 0).unwrap().with_maximum_shared_memory_bytes(160 * 1024).unwrap();
            let options = Options::default()
                .with_launch(Launch::new(128).unwrap().with_blocks_per_cluster(shape[0] as u32 / 128).unwrap());
            let plan = Plan::new(&kernel, &target, &options, &KernelSchedule::new()).unwrap();
            let mut tiles = plan
                .storage
                .iter()
                .filter(|(id, r#type)| {
                    id.region() != kernel.definition().body().entry()
                        && r#type.static_shape().unwrap().dimensions() == shape
                })
                .map(|(_, r#type)| r#type.data_type())
                .collect::<Vec<_>>();
            tiles.sort_by_key(|data_type| data_type.bit_width());
            let expected: &[_] =
                if alignment.is_some() { &[] } else { &[DataType::Boolean, DataType::F16, DataType::F32] };
            assert_eq!(tiles, expected);

            // All threads load every column, and the element of the mask in the row of the thread guards both stores.
            let context = Context::new();
            let module = Compiler.module(&context, &kernel, &target, &options, &KernelSchedule::new()).unwrap();
            if let Some(alignment) = alignment {
                let guards = named_operations::<2>(&module, "llvm.store").map(|store| {
                    assert_eq!(store.integer_attribute("alignment").unwrap().signless_value(), alignment);
                    let guard = store.parent_operation().unwrap().unwrap();
                    assert_eq!(guard.name().as_str(), Ok("scf.if"));
                    producer(guard.operand_value(0).unwrap())
                });
                assert_eq!(guards[0], guards[1]);
                if generated {
                    // The thread compares its own row with a uniform bound. Neither column needs a shared slot.
                    assert_eq!(guards[0].name().as_str(), Ok("arith.cmpi"));
                    let stored = plan.storage.iter().any(|(_, ty)| ty.static_shape().unwrap().dimensions() == limits);
                    assert!(!stored);
                } else {
                    assert_eq!(guards[0].name().as_str(), Ok("memref.load"));
                    assert!(is_shared(guards[0].operand_value(0).unwrap()));
                }
                for load in named_operations::<2>(&module, "nvvm.tcgen05.ld") {
                    assert_eq!(load.parent_operation().unwrap(), guards[0].parent_operation().unwrap());
                }
            }
            assert_serializes(&module);
        }
    }

    #[test]
    fn test_lowering_tmem_load_input() {
        // Each case lists the first element and the number of elements of every load. The last ones are narrower if the
        // row does not fill groups of 32 columns.
        let mlir_context = Context::new();
        for (blocks, data_type, columns, element, expected) in [
            (1, DataType::F32, 4, "f32", vec![(0, 4)]),
            (1, DataType::F32, 40, "f32", vec![(0, 32), (32, 8)]),
            (1, DataType::F16, 32, "f16", vec![(0, 32)]),
            (2, BF16, 24, "bf16", vec![(0, 16), (16, 8)]),
            (2, BF16, 128, "bf16", vec![(0, 64), (64, 64)]),
            (1, F8E4M3FN, 256, "i8", vec![(0, 128), (128, 128)]),
            (2, DataType::U8, 96, "i8", vec![(0, 64), (64, 32)]),
        ] {
            let matrix = ArrayType::new_static(data_type, [128 * blocks, columns]);
            let parameters = [KernelParameterAccess::ReadOnly, KernelParameterAccess::WriteOnly]
                .map(|access| KernelParameter::whole_array(matrix.clone(), access).unwrap());
            let call = KernelCallOperation::new(Grid::empty(), parameters.into()).unwrap();
            let definition = KernelDefinition::trace(call, |(references, _)| {
                let context = references[0].context();
                let bind = |operation: TmemOperation, values: &[_]| {
                    context.bind(Extension(Tmem(operation.into())), vec![], values)
                };
                let (rows, columns) = (128 * blocks as u16, columns as u16);
                let input = bind(TmemOperation::AllocateInput { rows, columns, data_type }, &[])?.remove(0);
                bind(TmemOperation::Store, &[references[0].read()?, input.clone()])?;
                let result = bind(TmemOperation::Load, std::slice::from_ref(&input))?.remove(0);
                bind(TmemOperation::Release, &[input])?;
                references[1].write(&result)
            })
            .unwrap();
            let kernel = definition.verify().unwrap();
            let target = Target::new(10, 0).unwrap();
            let options = Options::default()
                .with_launch(Launch::new(128).unwrap().with_blocks_per_cluster(blocks as u32).unwrap());
            let module =
                Compiler.module(&mlir_context, &kernel, &target, &options, &KernelSchedule::default()).unwrap();

            // Each block writes its own rows to the output, so the result needs no shared memory.
            let loads = operations(&module)
                .into_iter()
                .filter(|operation| operation.name().as_str() == Ok("vector.store"))
                .map(|store| {
                    assert!(!is_shared(store.operand_value(1).unwrap()));
                    let load = producer(producer(store.operand_value(0).unwrap()).operand_value(0).unwrap());
                    assert_eq!(load.name().as_str(), Ok("nvvm.tcgen05.ld"));
                    let start = integer_constant(producer(store.operand_value(2).unwrap()).operand_value(1).unwrap());
                    let elements = store.operand_value(0).unwrap().r#type().unwrap().to_string();
                    (start, load.result_type(0).unwrap().to_string(), elements)
                })
                .collect::<Vec<_>>();
            let expected = expected.into_iter().map(|(start, elements)| {
                let words = elements * data_type.bit_width() / 32;
                (start, format!("vector<{words}xi32>"), format!("vector<{elements}x{element}>"))
            });
            assert_eq!(loads, expected.collect::<Vec<_>>());
            assert_serializes(&module);
        }
    }

    #[test]
    fn test_lowering_tmem_load_reduce() {
        let mlir_context = Context::new();
        for (columns, widths, data_type, kind, absolute, name, combining_kind) in [
            (64, [32; 2], DataType::F32, ReductionKind::Max, true, "arith.maximumf", CombiningKind::MaximumFloat),
            (64, [32; 2], DataType::F32, ReductionKind::Min, false, "arith.minimumf", CombiningKind::MinimumFloat),
            (40, [32, 8], DataType::F32, ReductionKind::Max, true, "arith.maximumf", CombiningKind::MaximumFloat),
            (64, [32; 2], DataType::I32, ReductionKind::Max, false, "arith.maxsi", CombiningKind::MaximumSignedInteger),
            (40, [32, 8], DataType::I32, ReductionKind::Min, false, "arith.minsi", CombiningKind::MinimumSignedInteger),
            (
                64,
                [32; 2],
                DataType::U32,
                ReductionKind::Max,
                false,
                "arith.maxui",
                CombiningKind::MaximumUnsignedInteger,
            ),
            (
                40,
                [32, 8],
                DataType::U32,
                ReductionKind::Min,
                false,
                "arith.minui",
                CombiningKind::MinimumUnsignedInteger,
            ),
        ] {
            let matrix = ArrayType::new_static(data_type, [128, usize::from(columns)]);
            let parameters = [
                (matrix.clone(), KernelParameterAccess::ReadOnly),
                (matrix, KernelParameterAccess::WriteOnly),
                (ArrayType::new_static(data_type, [128]), KernelParameterAccess::WriteOnly),
            ];
            let parameters = parameters.map(|(r#type, access)| KernelParameter::whole_array(r#type, access).unwrap());
            let call = KernelCallOperation::new(Grid::empty(), parameters.into()).unwrap();
            let definition = KernelDefinition::trace(call, |(references, _)| {
                let context = references[0].context();
                let bind = |operation: TmemOperation, values: &[_]| {
                    context.bind(Extension(Tmem(operation.into())), vec![], values)
                };
                let source = bind(TmemOperation::Allocate { rows: 128, columns, data_type }, &[])?.remove(0);
                bind(TmemOperation::Store, &[references[0].read()?, source.clone()])?;
                let results = bind(TmemOperation::LoadReduce { kind, absolute }, std::slice::from_ref(&source))?;
                bind(TmemOperation::Release, &[source])?;
                references[1].write(&results[0])?;
                references[2].write(&results[1])
            })
            .unwrap();
            let kernel = definition.verify().unwrap();

            // PTX 9.0 renamed compute capability 10.1 to 11.0. Without a PTX version the assembler may not know the
            // instruction. The native reduction of integers is unsigned, so `I32` cannot use it. `U32` could, but also
            // takes the ordinary load.
            for (capability, version, native) in [
                ((10, 0), Some((9, 0)), false),
                ((10, 1), None, false),
                ((10, 1), Some((8, 8)), true),
                ((10, 1), Some((9, 0)), false),
                ((10, 3), Some((8, 8)), true),
                ((10, 7), Some((9, 4)), true),
                ((11, 0), None, false),
                ((11, 0), Some((9, 0)), true),
            ] {
                let target = Target::new(capability.0, capability.1).unwrap();
                let options = Options::default().with_launch(Launch::new(128).unwrap());
                let target = version.map_or(target.clone(), |(major, minor)| target.with_ptx_version(major, minor));
                let module =
                    Compiler.module(&mlir_context, &kernel, &target, &options, &KernelSchedule::default()).unwrap();

                // The row has two groups of columns. One more reduction combines their extrema. Address arithmetic also
                // clamps indices with `arith.minui`, so select the reduction by its element type.
                let element = element_type(&mlir_context, data_type).unwrap();
                let combined = operations(&module)
                    .into_iter()
                    .filter(|operation| {
                        operation.name().as_str() == Ok(name)
                            && operation.operand_value(0).unwrap().r#type().unwrap() == element
                    })
                    .collect::<Vec<_>>();
                let [combined] = combined[..] else { panic!("expected one `{name}` operation on `{data_type}`") };
                let extrema = [0, 1].map(|index| producer(combined.operand_value(index).unwrap()));
                let stores = named_operations::<2>(&module, "vector.store");
                if native && data_type == DataType::F32 {
                    let [] = named_operations(&module, "nvvm.tcgen05.ld");
                    let [] = named_operations(&module, "vector.reduction");
                    let loads = named_operations::<2>(&module, "llvm.call_intrinsic");
                    let flags = [i64::from(kind == ReductionKind::Max), i64::from(absolute), 1];
                    for (((extremum, store), load), width) in extrema.into_iter().zip(stores).zip(loads).zip(widths) {
                        let intrinsic = load.string_attribute("intrin").unwrap();
                        assert_eq!(
                            intrinsic.string().as_str(),
                            Ok(format!("llvm.nvvm.tcgen05.ld.red.32x32b.x{width}.f32").as_str())
                        );
                        assert_eq!(
                            [1, 2, 3].map(|index| integer_constant(load.operand_value(index).unwrap()).abs()),
                            flags
                        );
                        for (index, field) in
                            [producer(store.operand_value(0).unwrap()), extremum].into_iter().enumerate()
                        {
                            assert_eq!(field.name().as_str(), Ok("llvm.extractvalue"));
                            assert_eq!(producer(field.operand_value(0).unwrap()), load);
                            assert_eq!(
                                field.attribute("position").unwrap(),
                                Some(mlir_context.dense_i64_array_attribute(&[index as i64]).unwrap().as_ref()),
                            );
                        }
                    }
                } else {
                    let [] = named_operations(&module, "llvm.call_intrinsic");
                    let loads = named_operations::<2>(&module, "nvvm.tcgen05.ld");
                    let kind = mlir_context.vector_combining_kind_attribute(combining_kind).unwrap();
                    for ((reduction, store), load) in extrema.into_iter().zip(stores).zip(loads) {
                        assert_eq!(reduction.name().as_str(), Ok("vector.reduction"));
                        assert_eq!(reduction.attribute("kind").unwrap(), Some(kind.as_ref()));

                        // The stored row keeps its signs even if the reduction ignores them.
                        let mut values = producer(reduction.operand_value(0).unwrap());
                        if absolute {
                            assert_eq!(values.name().as_str(), Ok("math.absf"));
                            values = producer(values.operand_value(0).unwrap());
                        }
                        assert_eq!(producer(store.operand_value(0).unwrap()), values);
                        let words = if data_type == DataType::F32 {
                            producer(values.operand_value(0).unwrap())
                        } else {
                            values
                        };
                        assert_eq!(words, load);
                    }
                }

                assert_serializes(&module);
            }
        }
    }

    #[test]
    fn test_lowering_tmem_load_scales() {
        // The left scales of a two-block product give each block its own rows. With 64 rows per block, the right scales
        // give each pair of warps a different half of the output columns. Without a product, each warp holds every row.
        let mlir_context = Context::new();
        for (data_type, scales, rows, loaded, starts, words, gathered) in [
            (F8E4M3FN, 5, vec![256], 0, vec![0, 8, 4, 12], "vector<4xi32>", false),
            (F8E8M0FNU, 1, vec![32], 0, vec![0], "vector<4xi32>", false),
            (F8E8M0FNU, 5, vec![256, 64], 0, vec![0, 8], "vector<4xi32>", true),
            (F8E8M0FNU, 32, vec![256, 32], 0, vec![0, 4], "vector<4xi32>", true),
            (F8E8M0FNU, 5, vec![128, 256], 0, vec![0, 4], "vector<4xi32>", true),
            (F8E8M0FNU, 1, vec![128, 256], 0, vec![0], "vector<4xi32>", true),
            (F8E8M0FNU, 5, vec![128, 256], 1, vec![0, 4, 2, 6], "vector<2xi32>", false),
            (F8E8M0FNU, 5, vec![128, 96], 1, vec![0, 4], "vector<2xi32>", false),
        ] {
            let mut types =
                rows.iter().map(|&rows| ArrayType::new_static(data_type, [rows, scales])).collect::<Vec<_>>();
            types.push(types[loaded].clone());
            if let [rows, columns] = rows[..] {
                types.push(ArrayType::new_static(F8E4M3FN, [rows, 32 * scales]));
                types.push(ArrayType::new_static(F8E4M3FN, [32 * scales, columns]));
            }
            let parameters = types.into_iter().enumerate().map(|(index, r#type)| {
                let output = index == rows.len();
                let access = if output { KernelParameterAccess::WriteOnly } else { KernelParameterAccess::ReadOnly };
                KernelParameter::whole_array(r#type, access).unwrap()
            });
            let call = KernelCallOperation::new(Grid::empty(), parameters.collect()).unwrap();
            let definition = KernelDefinition::trace(call, |(references, _)| {
                let context = references[0].context();
                let bind = |operation: TmemOperation, values: &[_]| {
                    context.bind(Extension(Tmem(operation.into())), vec![], values)
                };
                let complete = |token: Vec<_>| {
                    bind(TmemOperation::Commit, &token)?;
                    bind(TmemOperation::Wait, &token)
                };
                let accumulator = match rows[..] {
                    [rows, columns] => {
                        let (rows, columns) = (rows as u16, columns as u16);
                        bind(TmemOperation::Allocate { rows, columns, data_type: DataType::F32 }, &[])?
                    }
                    _ => vec![],
                };
                let mut allocations = Vec::new();
                for (source, &rows) in references.iter().zip(&rows) {
                    let allocate =
                        TmemOperation::AllocateScales { rows: rows as u16, blocks: scales as u16, data_type };
                    let allocation = bind(allocate, &[])?.remove(0);
                    complete(bind(TmemOperation::CopyScales, &[source.read()?, allocation.clone()])?)?;
                    allocations.push(allocation);
                }
                if let [left, right] = &allocations[..] {
                    let [first, second] = [3, 4].map(|index| references[index].read().unwrap());
                    let inputs = [first, second, left.clone(), right.clone(), accumulator[0].clone()];
                    let product = TmemOperation::MmaBlockScaled { accumulate: false.into(), left_in_tmem: false };
                    complete(bind(product, &inputs)?)?;
                }

                let result = bind(TmemOperation::Load, &allocations[loaded..=loaded])?.remove(0);
                for allocation in allocations.into_iter().chain(accumulator) {
                    bind(TmemOperation::Release, &[allocation])?;
                }
                references[rows.len()].write(&result)
            })
            .unwrap();
            let kernel = definition.verify().unwrap();
            let target = if scales == 32 {
                Target::new(10, 7).unwrap().with_ptx_version(9, 4)
            } else {
                Target::new(10, 0).unwrap()
            };
            let target = target.with_maximum_shared_memory_bytes(227 * 1024).unwrap();
            let options = Options::default()
                .with_launch(Launch::new(128).unwrap().with_blocks_per_cluster(rows.len() as u32).unwrap());
            let module =
                Compiler.module(&mlir_context, &kernel, &target, &options, &KernelSchedule::default()).unwrap();

            // Each case lists the first column of every load. All loads have the same width.
            let operations = operations(&module);
            let named = |name: &str| {
                operations
                    .iter()
                    .filter(|operation| operation.name().as_str() == Ok(name))
                    .copied()
                    .collect::<Vec<_>>()
            };
            let loads = named("nvvm.tcgen05.ld");
            let columns = loads.iter().map(|load| {
                assert_eq!(load.result_type(0).unwrap().to_string(), words);
                let address = producer(producer(load.operand_value(0).unwrap()).operand_value(0).unwrap());
                integer_constant(address.operand_value(1).unwrap())
            });
            assert_eq!(columns.collect::<Vec<_>>(), starts);

            // The second full-width copy starts one 8-by-16-byte atom later in shared memory and fills the
            // next four columns in each lane.
            if scales == 32 {
                let copy = named("nvvm.tcgen05.cp")[1];
                let descriptor = producer(copy.operand_value(1).unwrap());
                let address = producer(producer(copy.operand_value(0).unwrap()).operand_value(0).unwrap());
                assert_eq!(integer_constant(descriptor.operand_value(1).unwrap()), 8);
                assert_eq!(integer_constant(address.operand_value(1).unwrap()), 4);
            }

            // Every loaded byte of signed scales takes its sign from shared memory.
            let signed = named("arith.ori").into_iter().filter(|mask| mask.result_type(0).unwrap().to_string() == "i8");
            assert_eq!(signed.count(), if data_type == F8E4M3FN { 2 * scales } else { 0 });

            // The entire half tile is contiguous even when each row holds an odd number of scales.
            let copies = named("nvvm.cp.async.bulk.shared.cluster.shared.cta");
            assert_eq!(copies.len(), usize::from(gathered));
            if gathered {
                let bytes = integer_constant(copies[0].operand_value(3).unwrap());
                assert_eq!(bytes, (rows[loaded] / 2 * scales) as i64);
            }
            assert_serializes(&module);
        }
    }

    #[test]
    fn test_lowering_tmem_update_sum() {
        #[kernel(crate = "ryft_kernels", extension = GpuOperation)]
        fn accumulate<const N: usize>(
            #[input(data_type = U8, rank = 2)] left: &Array,
            #[input(data_type = U8, rank = 2)] right: &Array,
            #[input(data_type = F8E4M3FN, rank = 2)] left_scales: &Array,
            #[input(data_type = F8E4M3FN, rank = 2)] right_scales: &Array,
            #[input(data_type = F32, rank = 2)] rows: &Array,
            #[input(data_type = F32, rank = 2)] columns: &Array,
            #[output(data_type = F32, shape = [128, N])] output: &mut Array,
        ) {
            let mut sum = zeros::<f32>([128, N]);
            for index in 0..2 {
                let row = rows.load();
                let column = columns.load();
                let product = tmem_scaled_matmul(left.load(), right.load(), left_scales.load(), right_scales.load());
                sum += product * row * column;
            }
            output.store(sum);
        }

        let context = Context::new();
        let target = Target::new(10, 0).unwrap().with_maximum_shared_memory_bytes(128 * 1024).unwrap();
        let options = Options::default().with_launch(Launch::new(128).unwrap()).with_mma(Mma::Tmem);
        let schedule = KernelSchedule::new();
        for (channels, width) in [(256, 256), (32, 1)] {
            let definition = if channels == 256 { accumulate::definition::<256> } else { accumulate::definition::<32> };
            let definition = definition(
                &ArrayType::new_static(DataType::U8, [128, 32]),
                &ArrayType::new_static(DataType::U8, [channels, 32]),
                &ArrayType::new_static(DataType::F8E4M3FN, [128, 4]),
                &ArrayType::new_static(DataType::F8E4M3FN, [channels, 4]),
                &ArrayType::new_static(DataType::F32, [128, 1]),
                &ArrayType::new_static(DataType::F32, [1, width]),
            )
            .unwrap();
            let kernel = definition.verify().unwrap();
            let module = Compiler.module(&context, &kernel, &target, &options, &schedule).unwrap();

            // A single broadcast scalar cannot supply a full vector of column factors.
            if width == 1 {
                let [add, ..] = named_operations::<16>(&module, "arith.addf");
                assert_eq!(add.result_type(0).unwrap().to_string(), "f32");
            } else {
                // Two 128-column issues share one set of factors. The second must continue at column 128.
                let adds = named_operations::<8>(&module, "arith.addf");
                for (index, add) in adds.into_iter().enumerate() {
                    let columns = producer(add.operand_value(1).unwrap());
                    let rows = producer(columns.operand_value(0).unwrap());
                    let factors = producer(columns.operand_value(1).unwrap());
                    assert_eq!(rows.name().as_str(), Ok("arith.mulf"));
                    assert_eq!(columns.name().as_str(), Ok("arith.mulf"));
                    assert_eq!(producer(rows.operand_value(1).unwrap()).name().as_str(), Ok("vector.broadcast"));
                    assert_eq!(factors.name().as_str(), Ok("vector.load"));
                    assert_eq!(integer_constant(factors.operand_value(1).unwrap()), (index * 32) as i64);
                }
            }
            assert_serializes(&module);
        }
    }

    #[test]
    fn test_lowering_tmem_load_multiple_uses() {
        #[kernel(crate = "ryft_kernels")]
        fn scaled(
            #[input(data_type = BF16, rank = 2)] left: &Array,
            #[input(data_type = BF16, rank = 2)] right: &Array,
            #[input(data_type = F32, rank = 2)] rows: &Array,
            #[output(data_type = F32, shape = [128, 32])] output: &mut Array,
            #[output(data_type = F32, shape = [128, 32])] original: &mut Array,
        ) {
            let product = left.load().dot::<f32>(right.load());
            output.store(product * rows.load());
            original.store(product);
        }

        let left = ArrayType::new_static(DataType::BF16, [128, 16]);
        let right = ArrayType::new_static(DataType::BF16, [16, 32]);
        let rows = ArrayType::new_static(DataType::F32, [128, 1]);
        let definition = scaled::definition(&left, &right, &rows).unwrap();
        let kernel = definition.verify().unwrap();
        let context = Context::new();
        let target = Target::new(10, 0).unwrap();
        let options = Options::default().with_launch(Launch::new(128).unwrap()).with_mma(Mma::Tmem);
        let module = Compiler.module(&context, &kernel, &target, &options, &KernelSchedule::default()).unwrap();
        assert_eq!(module.verify(), Ok(true));

        // Keep the unscaled product available for the second reader.
        let [_, _, store] = named_operations(&module, "vector.store");
        assert!(is_shared(store.operand_value(1).unwrap()));
        assert_eq!(producer(store.operand_value(0).unwrap()).name().as_str(), Ok("arith.bitcast"));
    }

    #[test]
    fn test_lowering_tmem_load_before_reuse() {
        // The results with 32 columns leave tensor memory in pairs of columns, the one with 48 columns in rows.
        for (data_type, rows, columns) in [
            (DataType::F16, 128, 32),
            (DataType::BF16, 128, 32),
            (DataType::F16, 256, 32),
            (DataType::BF16, 256, 32),
            (DataType::BF16, 128, 48),
        ] {
            let left = ArrayType::new_static(data_type, [rows, 16]);
            let right = ArrayType::new_static(data_type, [16, columns]);
            let product = match data_type {
                DataType::F16 => product::definition::<f16>(&left, &right),
                DataType::BF16 => product::definition::<bf16>(&left, &right),
                _ => unreachable!(),
            }
            .unwrap();

            let definition = KernelDefinition::trace(product.operation().clone(), |(references, _)| {
                let context = references[0].context();
                let [rows, columns] = [rows, columns].map(|size| size as u16);
                let allocate = TmemOperation::Allocate { rows, columns, data_type: DataType::F32 };
                let destination = context.bind(Extension(Tmem(allocate.into())), vec![], &[])?.remove(0);

                // Reuse the allocation for an overwrite and an accumulation after reading the preceding result.
                for accumulate in [false, false, true] {
                    let inputs = [references[0].read()?, references[1].read()?, destination.clone()];
                    let token = context.bind(
                        Extension(Tmem(
                            TmemOperation::Mma { accumulate: accumulate.into(), left_in_tmem: false }.into(),
                        )),
                        vec![],
                        &inputs,
                    )?;
                    context.bind(Extension(Tmem(TmemOperation::Commit.into())), vec![], &token)?;
                    context.bind(Extension(Tmem(TmemOperation::Wait.into())), vec![], &token)?;
                    let result = context
                        .bind(Extension(Tmem(TmemOperation::Load.into())), vec![], std::slice::from_ref(&destination))?
                        .remove(0);
                    references[2].write(&result)?;
                }

                context.bind(Extension(Tmem(TmemOperation::Release.into())), vec![], &[destination])?;
                Ok(())
            })
            .unwrap();

            let verified = definition.verify().unwrap();
            let mlir_context = Context::new();
            let target = Target::new(10, 0).unwrap();
            let options = Options::default()
                .with_launch(Launch::new(128).unwrap().with_blocks_per_cluster((rows / 128) as u32).unwrap());
            let module =
                Compiler.module(&mlir_context, &verified, &target, &options, &KernelSchedule::default()).unwrap();

            let wait = completion_wait(rows / 128);
            let mut sequence = Vec::new();
            let mut products = Vec::new();
            for operation in operations(&module) {
                match operation.name().as_str().unwrap() {
                    "nvvm.tcgen05.alloc" => sequence.push("allocate"),
                    "nvvm.fence.proxy" => sequence.push("proxy"),
                    "gpu.barrier" if !sequence.is_empty() => sequence.push("barrier"),
                    "nvvm.cluster.arrive" if !sequence.is_empty() => sequence.push("arrive"),
                    "nvvm.cluster.wait" if !sequence.is_empty() => sequence.push("cluster wait"),
                    "nvvm.tcgen05.fence" => {
                        let kind = operation
                            .attribute("kind")
                            .unwrap()
                            .unwrap()
                            .cast::<Tcgen05FenceKindAttributeRef>()
                            .unwrap();
                        sequence.push(kind.value().unwrap().as_str());
                    }
                    _ if is_named(&operation, wait) => sequence.push("wait"),
                    "llvm.call_intrinsic" => {
                        assert_eq!(
                            operation.attribute("intrin").unwrap().unwrap().to_string(),
                            "\"llvm.nvvm.tcgen05.mma.shared\"",
                        );
                        assert_eq!(operation.operand_count(), 9);
                        assert_eq!(operation.result_count(), 0);
                        let descriptor = integer_constant(operation.operand_value(3).unwrap());
                        let accumulate = integer_constant(operation.operand_value(4).unwrap()) != 0;
                        products.push((descriptor, accumulate));

                        // Version 1, 32-byte swizzle and an eight-row stride of 256 bytes in 16-byte units.
                        for index in [1, 2] {
                            let operand = producer(operation.operand_value(index).unwrap());
                            let shared = producer(operand.operand_value(0).unwrap());
                            assert_eq!(
                                integer_constant(shared.operand_value(1).unwrap()) as u64,
                                0xc000_4010_0000_0000,
                            );
                        }
                        sequence.push("issue");
                    }
                    "nvvm.tcgen05.commit" => sequence.push("commit"),
                    "nvvm.tcgen05.ld" => sequence.push("load"),
                    "nvvm.tcgen05.wait" => sequence.push("wait::ld"),
                    "nvvm.tcgen05.dealloc" => sequence.push("release"),
                    "nvvm.tcgen05.relinquish_alloc_permit" => sequence.push("relinquish"),
                    _ => (),
                }
            }

            let shape = (rows as i64 / 16) << 24 | (columns as i64 / 8) << 17;
            let descriptor = shape | if data_type == DataType::BF16 { 0x490 } else { 0x10 };
            assert_eq!(products, [(descriptor, false), (descriptor, false), (descriptor, true)]);

            let barrier = if rows == 256 { &["barrier", "arrive", "cluster wait"][..] } else { &["barrier"] };
            let mut expected = vec!["allocate", "relinquish"];
            expected.extend_from_slice(barrier);
            for _ in 0..3 {
                expected.push("proxy");
                expected.extend_from_slice(barrier);
                expected.extend(["after", "issue", "commit", "wait"]);
                if rows == 256 {
                    expected.extend(["before", "barrier"]);
                }

                expected.extend(["after", "load"]);
                if columns == 48 {
                    expected.push("wait::ld");
                }

                expected.extend(["load", "wait::ld", "before"]);
                expected.extend_from_slice(barrier);
            }
            expected.extend_from_slice(barrier);

            expected.push("release");

            // The release needs no barrier after it. Only the program of a pair ends with one.
            if rows == 256 {
                expected.extend_from_slice(barrier);
            }

            assert_eq!(sequence, expected);
            assert_serializes(&module);
        }
    }

    #[test]
    fn test_lowering_tmem_load_during_product() {
        for (threads, blocks) in [(128, 1), (192, 1), (128, 2)] {
            let rows = 128 * blocks as usize;
            let left = ArrayType::new_static(DataType::BF16, [rows, 16]);
            let right = ArrayType::new_static(DataType::BF16, [16, 32]);
            let product = product::definition::<bf16>(&left, &right).unwrap();
            let definition = KernelDefinition::trace(product.operation().clone(), |(references, _)| {
                let context = references[0].context();
                let bind = |operation: TmemOperation, values: &[_]| {
                    context.bind(Extension(Tmem(operation.into())), vec![], values)
                };

                // Two consumers force a shared snapshot. A single write could take the rows directly.
                let store = |accumulator| {
                    let result = bind(TmemOperation::Load, &[accumulator])?.remove(0);
                    references[2].write(&result)?;
                    references[2].write(&result)
                };

                let left = references[0].read()?;
                let right = references[1].read()?;
                let allocate = TmemOperation::Allocate { rows: rows as u16, columns: 32, data_type: DataType::F32 };
                let first = bind(allocate, &[])?.remove(0);
                let second = bind(allocate, &[])?.remove(0);
                let mma = TmemOperation::Mma { accumulate: false.into(), left_in_tmem: false };

                let token = bind(mma, &[left.clone(), right.clone(), first.clone()])?;
                bind(TmemOperation::Commit, &token)?;
                bind(TmemOperation::Wait, &token)?;

                // Store the first product while the second one runs.
                let token = bind(mma, &[left, right, second.clone()])?;
                bind(TmemOperation::Commit, &token)?;
                store(first.clone())?;
                bind(TmemOperation::Wait, &token)?;
                store(second.clone())?;

                for accumulator in [first, second] {
                    bind(TmemOperation::Release, &[accumulator])?;
                }
                Ok(())
            })
            .unwrap();

            let kernel = definition.verify().unwrap();
            let target = Target::new(10, 0).unwrap().with_maximum_shared_memory_bytes(227 * 1024).unwrap();
            let options =
                Options::default().with_launch(Launch::new(threads).unwrap().with_blocks_per_cluster(blocks).unwrap());
            let mlir_context = Context::new();
            let module =
                Compiler.module(&mlir_context, &kernel, &target, &options, &KernelSchedule::default()).unwrap();

            let sequence = operations(&module)
                .into_iter()
                .filter_map(|operation| match operation.name().as_str().unwrap() {
                    _ if is_named(&operation, completion_wait(blocks as usize)) => Some("wait"),
                    _ if is_named(&operation, "llvm.nvvm.tcgen05.mma") => Some("issue"),
                    "nvvm.tcgen05.commit" => Some("commit"),
                    "nvvm.tcgen05.ld" => Some("load"),
                    "gpu.barrier" => Some("barrier"),
                    "nvvm.cluster.wait" => Some("cluster wait"),
                    "nvvm.cp.async.bulk.shared.cluster.shared.cta" => Some("send"),
                    _ => None,
                })
                .collect::<Vec<_>>();

            // Each load, exchange and write publishes its results before the next step. The first exchange
            // leaves the second product in flight. Each block waits for the product on its own.
            let barrier = if blocks == 2 { &["barrier", "cluster wait"][..] } else { &["barrier"] };
            let exchange = if blocks == 2 { &["send", "wait", "barrier", "cluster wait"][..] } else { &[] };
            let store = [&["load"], barrier, exchange, barrier, barrier].concat();
            let expected = [&["issue", "commit"], &store[..], &["wait", "barrier"], &store].concat();
            let issue = sequence.iter().rposition(|&step| step == "issue").unwrap();
            assert_eq!(sequence[issue..issue + expected.len()], expected);
            assert_serializes(&module);
        }
    }

    #[test]
    fn test_lowering_tmem_pack_vector() {
        let context = Context::new();
        let location = context.unknown_location();
        let dimensions = [VectorTypeDimension::Fixed(32)];
        let floats = context.vector_type(context.float32_type(), &dimensions, location).unwrap();
        let mut block = context.block(&[(floats.as_ref(), location), (context.index_type().as_ref(), location)]);
        let row = block.argument(0).unwrap().as_ref();
        let thread = block.argument(1).unwrap().as_ref();
        let lowering = lowering(&context, thread, thread);

        // Round once before packing two values per column. Accumulators retain every bit of the original row.
        for (data_type, columns) in [(DataType::F32, 32), (DataType::F16, 16), (DataType::BF16, 16)] {
            let packed = producer(lowering.tmem_pack_vector(&mut block, row, data_type, columns).unwrap());
            assert_eq!(packed.name().as_str(), Ok("vector.bitcast"));
            assert_eq!(packed.result_type(0).unwrap().to_string(), format!("vector<{columns}xi32>"));
            let source = packed.operand_value(0).unwrap();
            if data_type == DataType::F32 {
                assert_eq!(source, row);
            } else {
                let conversion = producer(source);
                assert_eq!(conversion.name().as_str(), Ok("arith.truncf"));
                assert_eq!(conversion.operand_value(0).unwrap(), row);
                let element = element_type(&context, data_type).unwrap();
                assert_eq!(
                    source.r#type().unwrap(),
                    context.vector_type(element, &dimensions, location).unwrap().as_ref(),
                );
            }
        }
    }

    #[test]
    fn test_lowering_tmem_pack_rounds() {
        #[kernel(crate = "ryft_kernels", extension = GpuOperation)]
        fn transposed_product(
            #[input(data_type = BF16, rank = 2)] left: &Array,
            #[input(data_type = BF16, rank = 2)] right: &Array,
            #[output(data_type = F32, shape = [left.shape()[1], right.shape()[0]])] output: &mut Array,
        ) {
            output.store(left.load().dot::<f32>(right.load(), contracting = ([0], [1])));
        }

        let context = Context::new();
        let target = Target::new(10, 0).unwrap();
        for (threads, depth, columns, transposed, expected) in [
            (128, 16, 32, false, [(256, 2), (128, 1)]),
            (128, 32, 96, false, [(512, 4), (384, 3)]),
            (128, 48, 64, false, [(384, 3), (384, 3)]),
            (192, 48, 64, false, [(384, 3), (384, 3)]),
            (128, 32, 64, true, [(512, 4), (256, 2)]),
        ] {
            let options = Options::default().with_launch(Launch::new(threads).unwrap());
            let shapes = if transposed { [[depth, 64], [columns, depth]] } else { [[128, depth], [depth, columns]] };
            let [left, right] = shapes.map(|shape| ArrayType::new_static(DataType::BF16, shape));
            let (definition, options) = if transposed {
                (transposed_product::definition(&left, &right).unwrap(), options.with_mma(Mma::Tmem))
            } else {
                (product::definition::<bf16>(&left, &right).unwrap(), options)
            };
            let kernel = definition.verify().unwrap();
            let module = Compiler.module(&context, &kernel, &target, &options, &KernelSchedule::new()).unwrap();

            // An iteration covers several rounds of the 128 computation threads if whole groups fill the matrix.
            // The first dependent store follows the last load of its group. The other threads of a larger block never
            // reach the loop.
            let [launch] = named_operations(&module, "gpu.launch");
            let body = launch.region(0).unwrap().blocks().unwrap().next().unwrap().unwrap();
            let size = body.argument(9).unwrap().as_ref();
            let mut groups = Vec::new();
            for copy in operations(&module).into_iter().filter(|operation| operation.name().as_str() == Ok("scf.for")) {
                let block = copy.region(0).unwrap().blocks().unwrap().next().unwrap().unwrap();
                let names = block
                    .operations()
                    .unwrap()
                    .map(|operation| operation.unwrap().name().to_string())
                    .collect::<Vec<_>>();
                let loads = names.iter().filter(|name| *name == "vector.load").count();
                if loads == 0 {
                    continue;
                }

                let last = names.iter().rposition(|name| name == "vector.load").unwrap();
                assert!(!names[..last].iter().any(|name| name.ends_with(".store")));
                let [end, step] =
                    [1, 2].map(|index| evaluate(copy.operand_value(index).unwrap(), vec![(size, threads as usize)]));
                groups.push((step, loads));
                let guard = copy.parent_operation().unwrap().unwrap();
                assert_eq!(guard.name().as_str() == Ok("scf.if"), threads == 192);

                // Follow every element from the source to its swizzled position. Transposing both inputs exchanges
                // which of the two packing loops can move a whole vector along the contraction.
                let shape = shapes[groups.len() - 1];
                let contraction_minor = (groups.len() == 1) != transposed;
                let mut packed = vec![0; shape[0] * shape[1]];
                let index = block.argument(0).unwrap().as_ref();
                for store in block.operations().unwrap().map(Result::unwrap) {
                    // A row of the contraction moves as a vector. The elements of the other input leave it one by one.
                    let value = match store.name().as_str().unwrap() {
                        "vector.store" => store.operand_value(0).unwrap(),
                        "memref.store" => producer(store.operand_value(0).unwrap()).operand_value(0).unwrap(),
                        _ => continue,
                    };

                    let is_vector = store.name().as_str() == Ok("vector.store");
                    let load = producer(value);
                    let elements = if is_vector {
                        0..8
                    } else {
                        let element = producer(store.operand_value(0).unwrap()).operand_value(1).unwrap();
                        let element = integer_constant(element) as usize;
                        element..element + 1
                    };

                    for position in (0..128).flat_map(|thread| (thread..end).step_by(step)) {
                        let source = evaluate(load.operand_value(1).unwrap(), vec![(index, position)]);
                        let target = evaluate(store.operand_value(2).unwrap(), vec![(index, position)]);
                        for (offset, element) in elements.clone().enumerate() {
                            let [row, column] = [(source + element) / shape[1], (source + element) % shape[1]];
                            let [major, contraction] = if contraction_minor { [row, column] } else { [column, row] };
                            let atom = major / 8 * (depth / 16) + contraction / 16;
                            let sector = if major % 8 < 4 { 0 } else { 8 };
                            let expected = 128 * atom + 16 * (major % 8) + ((contraction % 16) ^ sector);
                            assert_eq!(target + offset, expected);
                            packed[expected] += 1;
                        }
                    }
                }

                assert_eq!(packed, vec![1; shape[0] * shape[1]]);
            }

            assert_eq!(groups, expected);
            assert_serializes(&module);
        }
    }

    #[test]
    fn test_lowering_tmem_pack_mxfp8() {
        #[kernel(crate = "ryft_kernels", extension = GpuOperation)]
        fn multiply(
            #[input(data_type = F8E4M3FN, rank = 2)] left: &Array,
            #[input(data_type = F8E4M3FN, rank = 2)] right: &Array,
            #[input(data_type = F8E8M0FNU, rank = 2)] left_scales: &Array,
            #[input(data_type = F8E8M0FNU, rank = 2)] right_scales: &Array,
            #[output(data_type = F32, shape = [128, 32])] output: &mut Array,
        ) {
            let input = left.load();
            let tiles = right.tiles([32, 32]).pad(0);
            let mut total = zeros::<f32>([128, 32]);
            for index in 0..3 {
                let matrix = tiles.load([index, 0]);
                let columns = right_scales.load();
                let first = tmem_scaled_matmul(input, matrix, left_scales.load(), columns);
                let second = tmem_scaled_matmul(input, matrix.transpose([1, 0]), left_scales.load(), columns);
                total += first + second;
            }
            output.store(total);
        }

        let definition = multiply::definition(
            &ArrayType::new_static(DataType::F8E4M3FN, [128, 32]),
            &ArrayType::new_static(DataType::F8E4M3FN, [96, 32]),
            &ArrayType::new_static(DataType::F8E8M0FNU, [128, 1]),
            &ArrayType::new_static(DataType::F8E8M0FNU, [32, 1]),
        )
        .unwrap();
        let kernel = definition.verify().unwrap();
        let context = Context::new();
        let target = Target::new(10, 0).unwrap().with_maximum_shared_memory_bytes(128 * 1024).unwrap();
        let options = Options::default().with_launch(Launch::new(128).unwrap()).with_mma(Mma::Tmem);
        let module = Compiler.module(&context, &kernel, &target, &options, &KernelSchedule::new()).unwrap();

        // Both products share one packed left input despite the separate scale reads. Only the transposed right
        // input stores consecutive contraction elements in a sector.
        let sector = context
            .vector_type(
                context.signless_integer_type(8),
                &[VectorTypeDimension::Fixed(16)],
                context.unknown_location(),
            )
            .unwrap();
        let mut sources = Vec::new();
        for store in operations(&module) {
            if store.name().as_str() == Ok("vector.store")
                && store.operand_value(0).unwrap().r#type().unwrap() == sector.as_ref()
            {
                assert!(is_shared(store.operand_value(1).unwrap()));
                let load = producer(store.operand_value(0).unwrap());
                assert_eq!(load.name().as_str(), Ok("vector.load"));
                assert_eq!(load.integer_attribute("alignment").unwrap().signless_value(), 16);
                assert_eq!(store.integer_attribute("alignment").unwrap().signless_value(), 16);
                sources.push(is_shared(load.operand_value(0).unwrap()));
            }
        }
        assert_eq!(sources, [false, true]);
        assert_serializes(&module);
    }

    #[test]
    fn test_lowering_tmem_pack_invariant_input() {
        #[kernel(crate = "ryft_kernels", extension = GpuOperation)]
        fn projections(
            #[input(data_type = U8, rank = 2)] left: &Array,
            #[input(data_type = F8E4M3FN, rank = 2)] first_scales: &Array,
            #[input(data_type = F8E4M3FN, rank = 2)] second_scales: &Array,
            #[input(data_type = U8, rank = 2)] right: &Array,
            #[input(data_type = F8E4M3FN, rank = 2)] scales: &Array,
            #[output(data_type = F32, shape = [128, 32])] output: &mut Array,
        ) {
            let matrix = left.load();
            let first = first_scales.load();
            let second = second_scales.load();
            let mut total = zeros::<f32>([128, 32]);
            for index in 0..3 {
                let values = right.load();
                let factors = scales.load();
                let product = tmem_scaled_matmul(matrix, values, first, factors);
                total += product + tmem_scaled_matmul(matrix, values, second, factors);
            }
            output.store(total);
        }

        let scales = ArrayType::new_static(DataType::F8E4M3FN, [128, 4]);
        let definition = projections::definition(
            &ArrayType::new_static(DataType::U8, [128, 32]),
            &scales,
            &scales,
            &ArrayType::new_static(DataType::U8, [32, 32]),
            &ArrayType::new_static(DataType::F8E4M3FN, [32, 4]),
        )
        .unwrap();
        let kernel = definition.verify().unwrap();
        let target = Target::new(10, 0).unwrap().with_maximum_shared_memory_bytes(128 * 1024).unwrap();
        let options = Options::default().with_launch(Launch::new(128).unwrap()).with_mma(Mma::Tmem);
        let schedule = KernelSchedule::new();
        let plan = Plan::new(&kernel, &target, &options, &schedule).unwrap();

        // The same bytes with different scale signs need distinct packed inputs and scale intervals.
        // Without room for the second input, both products refresh the signs and pack inside the loop.
        let context = Context::new();
        for (budget, expected) in [(plan.shared_memory.bytes, 2), (plan.shared_memory.bytes - 1, 0)] {
            let schedule = schedule.with_maximum_scratch_bytes(budget);
            let module = Compiler.module(&context, &kernel, &target, &options, &schedule).unwrap();
            let mut packed = Vec::new();
            let mut scales = 0;
            for operation in operations(&module) {
                if operation.name().as_str() == Ok("nvvm.tcgen05.cp") {
                    let issuer = operation.parent_operation().unwrap().unwrap();
                    let parent = issuer.parent_operation().unwrap().unwrap();
                    if parent.name().as_str() == Ok("gpu.launch") {
                        scales += 1;
                    }
                }
                if operation.name().as_str() == Ok("vector.store")
                    && is_shared(operation.operand_value(1).unwrap())
                    && producer(operation.operand_value(0).unwrap()).name().as_str() == Ok("arith.xori")
                {
                    let packing = operation.parent_operation().unwrap().unwrap();
                    let parent = packing.parent_operation().unwrap().unwrap();
                    if parent.name().as_str() == Ok("gpu.launch") {
                        packed.push(operation.operand_value(1).unwrap());
                    }
                }
            }
            assert_eq!(packed.len(), expected);
            assert_eq!(scales, expected);
            if expected == 2 {
                assert_ne!(packed[0], packed[1]);
            }
            assert_serializes(&module);
        }
    }

    #[test]
    fn test_lowering_tmem_pack_before_publication() {
        let mlir_context = Context::new();
        let input = ArrayType::new_static(DataType::BF16, [128, 16]);
        let target = Target::new(10, 0).unwrap();
        build(
            &mlir_context,
            &target,
            Launch::new(128).unwrap(),
            "prefetch",
            &[(0, input.clone())],
            &SharedMemory::new(
                vec![(input.clone(), 16), (ArrayType::new_static(DataType::BF16, [2048]), 256)],
                target.maximum_shared_memory_bytes(),
            )
            .unwrap(),
            &[],
            [1, 1, 1],
            |block, globals, shared, _| {
                let mut lowering = lowering(&mlir_context, block.argument(3)?.as_ref(), block.argument(9)?.as_ref());
                let region = RegionId::new(0);
                let source = ValueId::new(region, AtomId::new(0));
                let snapshot = ValueId::new(region, AtomId::new(1));
                lowering.synchronization = vec![CtaSynchronization::new(
                    NonZeroU32::new(128).unwrap(),
                    HashMap::from([(source, input.clone()), (snapshot, input.clone())]),
                )?];
                let source = lowering.reference(
                    block,
                    Buffer { owner: source, storage: Storage::Global(globals[0]), r#type: input.clone() },
                )?;
                let destination = lowering.reference(
                    block,
                    Buffer { owner: snapshot, storage: Storage::Shared(shared[0]), r#type: input.clone() },
                )?;

                // Only the final warp copies. Waiting drains its groups but cannot publish them to warp zero.
                lowering.issue_copy(block, &source, &destination, snapshot, Some(CopyRole::Matrix(32)))?;
                lowering.wait_groups(block, 0)?;
                let read = InstructionId::new(region, 1);
                lowering.current_instruction = Some(read);
                lowering.tmem_pack(block, &destination, shared[1], 0, 32, None)?;
                lowering.barrier(block)?;
                assert_eq!(
                    lowering.synchronization[0].simulate(),
                    Err(SynchronizationError::PendingAccess { thread: 0, instruction: read, value: snapshot }),
                );
                Ok(())
            },
        )
        .unwrap();
    }

    #[test]
    fn test_lowering_tmem_pack_before_completion() {
        let mlir_context = Context::new();
        let target = Target::new(10, 0).unwrap();
        let [left, right] = [[128, 16], [16, 32]].map(|shape| ArrayType::new_static(DataType::BF16, shape));
        let shared = [
            (ArrayType::new_static(DataType::BF16, [2048]), 256),
            (ArrayType::new_static(DataType::BF16, [512]), 256),
            (ArrayType::scalar(DataType::U32), 16),
            (ArrayType::scalar(DataType::U64), 16),
        ];
        build(
            &mlir_context,
            &target,
            Launch::new(128).unwrap(),
            "reuse",
            &[(0, left.clone()), (1, right.clone())],
            &SharedMemory::new(shared.into(), target.maximum_shared_memory_bytes()).unwrap(),
            &[],
            [1, 1, 1],
            |block, globals, shared, _| {
                let mut lowering = lowering(&mlir_context, block.argument(3)?.as_ref(), block.argument(9)?.as_ref());
                let [left_value, right_value, sum, first, second] =
                    [0, 1, 2, 3, 4].map(|index| ValueId::new(RegionId::new(0), AtomId::new(index)));
                lowering.synchronization = vec![CtaSynchronization::new(
                    NonZeroU32::new(128).unwrap(),
                    HashMap::from([
                        (left_value, left.clone()),
                        (right_value, right.clone()),
                        (sum, ArrayType::new_static(DataType::F32, [128, 32])),
                    ]),
                )?];
                let [left, right] = [(left_value, globals[0], left.clone()), (right_value, globals[1], right.clone())]
                    .map(|(owner, storage, r#type)| Buffer { owner, storage: Storage::Global(storage), r#type });
                let left = Lowered::Reference(lowering.reference(block, left)?);
                let right = lowering.reference(block, right)?;
                let owner = InstructionId::new(RegionId::new(0), 0);
                lowering.instruction_scratch.insert(owner, shared[..2].to_vec());

                // Both products of a joint pair pack into the same buffers, so the second one overwrites the first.
                let sum = lowering.tmem_allocate(block, sum, 32, shared[2])?;
                for (token, is_joint) in [(first, true), (second, false)] {
                    lowering.tmem_mma(
                        block,
                        &left,
                        &right,
                        &sum,
                        token,
                        shared[3],
                        Transport::new(owner),
                        (!is_joint).into(),
                        None,
                        None,
                        is_joint,
                    )?;
                }

                let packs = [first, second].into_iter().flat_map(|token| {
                    [0, 1].map(|index| SynchronizationEvent::PackTensorInput { token, buffer: (owner, index) })
                });
                let events = lowering.synchronization[0].events();
                let events = events.filter(|event| matches!(event, SynchronizationEvent::PackTensorInput { .. }));
                assert_eq!(events.cloned().collect::<Vec<_>>(), packs.collect::<Vec<_>>());
                assert_eq!(
                    lowering.synchronization[0].simulate(),
                    Err(SynchronizationError::TensorMemory {
                        value: first,
                        instruction: owner,
                        reason: "packed input is overwritten before its product completes",
                    }),
                );
                Ok(())
            },
        )
        .unwrap();
    }

    #[test]
    fn test_lowering_cluster_gather_rows() {
        /// Multiplies mapped tiles and masks the last output tile when the result has fewer columns than the product.
        #[kernel(crate = "ryft_kernels", extension = GpuOperation, grid(row = 2, column = 3))]
        fn mapped<const ROWS: usize, const COLUMNS: usize>(
            #[input(data_type = F16, rank = 2, block = [ROWS, 16], index = [row, 0])] left: &Array,
            #[input(data_type = F16, rank = 2, block = [16, 32], index = [0, column])] right: &Array,
            #[output(
                data_type = F32,
                shape = [left.shape()[0], COLUMNS],
                block = [ROWS, 32],
                index = [row, column],
                boundary = masked,
            )]
            output: &mut Array,
        ) {
            output.store(tmem_matmul(left.load(), right.load()));
        }

        /// Checks that clipping adds one shared output tile and requires a gather only when two blocks share the tile.
        fn check<const ROWS: usize>(blocks: u32) {
            let left = ArrayType::new_static(DataType::F16, [2 * ROWS, 16]);
            let right = ArrayType::new_static(DataType::F16, [16, 96]);
            let mlir_context = Context::new();
            let target = Target::new(10, 0).unwrap();
            let options =
                Options::default().with_launch(Launch::new(128).unwrap().with_blocks_per_cluster(blocks).unwrap());
            let schedule = KernelSchedule::default();
            let lower = |definition: &KernelDefinition<GpuOperation>, target: &Target| {
                let kernel = definition.verify().unwrap();
                let plan = Plan::new(&kernel, target, &options, &schedule).unwrap();
                let module = Compiler.module(&mlir_context, &kernel, target, &options, &schedule).unwrap();
                assert_eq!(module.verify(), Ok(true));

                // Pair barriers also map a remote address. Only the fallback reads it directly.
                let operations = operations(&module);
                let is_read = |operation: &OperationRef<'_, '_, '_>| {
                    operation.name().as_str() == Ok("llvm.load")
                        && producer(operation.operand_value(0).unwrap()).name().as_str() == Ok("nvvm.mapa")
                };

                let reads = operations.iter().any(is_read);
                let copy = operations
                    .iter()
                    .find(|operation| operation.name().as_str() == Ok("nvvm.cp.async.bulk.shared.cluster.shared.cta"));
                if let Some(copy) = copy {
                    let [launch] = named_operations(&module, "gpu.launch");
                    let [commit] = named_operations(&module, "nvvm.tcgen05.commit");
                    let body = launch.region(0).unwrap().blocks().unwrap().next().unwrap().unwrap();
                    let block = body.argument(0).unwrap().as_ref();
                    let destination = producer(copy.operand_value(0).unwrap());
                    let source = copy.operand_value(1).unwrap();
                    let bytes = ROWS / 2 * 32 * 4;
                    assert_eq!(destination.operand_value(0).unwrap(), source);
                    assert_eq!(integer_constant(copy.operand_value(3).unwrap()), bytes as i64);

                    // Both the data and the completion go to the same peer, with the byte count it expects.
                    let [charge] = named_operations(&module, "nvvm.mbarrier.arrive.expect_tx");
                    let address = producer(copy.operand_value(2).unwrap()).operand_value(0).unwrap();
                    let remote = producer(producer(address).operand_value(0).unwrap());
                    assert_eq!(remote.name().as_str(), Ok("nvvm.mapa"));
                    assert_eq!(remote.operand_value(1).unwrap(), destination.operand_value(1).unwrap());
                    assert_eq!(remote.operand_value(0).unwrap(), charge.operand_value(0).unwrap());
                    assert_eq!(charge.operand_value(1).unwrap(), copy.operand_value(3).unwrap());

                    let first = evaluate(source, vec![(block, 0)]);
                    for rank in 0..blocks as usize {
                        let peer = evaluate(destination.operand_value(1).unwrap(), vec![(block, rank)]);
                        let mask = evaluate(commit.operand_value(1).unwrap(), vec![(block, rank)]);
                        assert_eq!(peer, rank ^ 1);
                        assert_eq!(mask, 0b11 << (rank & !1));
                        assert_eq!(evaluate(source, vec![(block, rank)]), first + (rank % 2) * bytes);
                    }
                }

                // Only the first arrival after the blocks access each other has the full order. It lets each block
                // overwrite the rows that the other one has read or that it has sent itself, because only the receiver
                // sees a copy complete.
                let mut accessed = false;
                for operation in &operations {
                    accessed |= Some(operation) == copy || is_read(operation);
                    let is_any = |names: [&str; 2]| names.iter().any(|name| is_named(operation, name));
                    if is_any(["nvvm.cluster.arrive", "llvm.nvvm.mbarrier.arrive.scope.cluster"]) {
                        assert!(std::mem::take(&mut accessed));
                    } else if is_any(["nvvm.cluster.arrive.relaxed", "llvm.nvvm.mbarrier.arrive.relaxed"]) {
                        assert!(!accessed);
                    }
                }

                assert!(!accessed);
                assert_serializes(&module);
                (plan.shared_memory.bytes, copy.is_some(), reads)
            };
            let complete = mapped::definition::<ROWS, 96>(&left, &right).unwrap();
            let (bytes, copied, read) = lower(&complete, &target);
            assert!(!copied && !read);

            let clipped = mapped::definition::<ROWS, 95>(&left, &right).unwrap();
            let tile = bytes.next_multiple_of(16) + ROWS * 32 * 4;
            let extra = if blocks == 2 { 8 } else { 0 };
            assert_eq!(lower(&clipped, &target), (tile + extra, blocks > 1, false));

            if blocks == 2 {
                let tight = target.with_maximum_shared_memory_bytes(tile).unwrap();
                assert_eq!(lower(&clipped, &tight), (tile, false, true));
            }
        }

        check::<128>(1);
        check::<256>(2);
        check::<128>(2);
        check::<256>(4);
    }

    #[test]
    fn test_lowering_tmem_inputs_literal_index() {
        let parameters = [
            (64, KernelParameterAccess::ReadOnly),
            (32, KernelParameterAccess::ReadOnly),
            (32, KernelParameterAccess::WriteOnly),
        ]
        .map(|(columns, access)| {
            KernelParameter::whole_array(ArrayType::new_static(DataType::F32, [128, columns]), access).unwrap()
        });
        let call = KernelCallOperation::new(Grid::empty(), parameters.into()).unwrap();
        let definition = KernelDefinition::trace(call, |(references, _)| {
            let context = references[0].context();
            let bind = |operation, inputs: &[_]| context.bind(Extension(operation), vec![], inputs);
            let allocate = TmemOperation::Allocate { rows: 128, columns: 64, data_type: DataType::F32 };
            let sum = bind(Tmem(allocate.into()), &[])?;
            bind(Tmem(TmemOperation::Store.into()), &[references[0].read()?, sum[0].clone()])?;

            // Refresh the first half while reading the second. Treating the literal as a runtime index would
            // incorrectly reserve both halves until the wait.
            let index = context.zeros::<u32>([])?;
            let copy = TmemOperation::Copy.with_slice(1, TmemSlice::new(0, 32)?.with_index(32, 2)?)?;
            let token = bind(GpuOperation::Tmem(copy), &[references[1].read()?, sum[0].clone(), index])?;
            bind(Tmem(TmemOperation::Commit.into()), &token)?;
            let load = TmemOperation::Load.with_slice(0, TmemSlice::new(32, 32)?)?;
            let result = bind(GpuOperation::Tmem(load), &sum)?;
            bind(Tmem(TmemOperation::Wait.into()), &token)?;
            bind(Tmem(TmemOperation::Release.into()), &sum)?;
            references[2].write(&result[0])
        })
        .unwrap();
        let kernel = definition.verify().unwrap();
        let context = Context::new();
        let target = Target::new(10, 0).unwrap().with_maximum_shared_memory_bytes(227 * 1024).unwrap();
        let module = Compiler.module(&context, &kernel, &target, &Options::default(), &KernelSchedule::new()).unwrap();
        let events = operations(&module)
            .into_iter()
            .filter_map(|operation| match operation.name().as_str().unwrap() {
                "nvvm.tcgen05.commit" => Some("commit"),
                "nvvm.tcgen05.ld" => Some("load"),
                "nvvm.mbarrier.try_wait.parity" => Some("wait"),
                _ => None,
            })
            .collect::<Vec<_>>();
        assert_eq!(events, ["commit", "load", "wait"]);
        assert_serializes(&module);
    }

    #[test]
    fn test_lowering_tmem_inputs_scales() {
        let definition = sliced_scale_product();
        let kernel = definition.verify().unwrap();
        let context = Context::new();
        let target = Target::new(10, 0).unwrap().with_maximum_shared_memory_bytes(227 * 1024).unwrap();
        let module = Compiler.module(&context, &kernel, &target, &Options::default(), &KernelSchedule::new()).unwrap();

        // Both inputs share one 132-scale allocation. Each of the four issues selects a different byte from
        // the first group on the left and the last group on the right.
        let issues = named_operations::<4>(&module, "llvm.call_intrinsic");
        for (index, issue) in issues.iter().enumerate() {
            let descriptor = integer_constant(issue.operand_value(3).unwrap());
            assert_eq!([(descriptor >> 29) & 3, (descriptor >> 4) & 3], [index as i64; 2]);
            assert_eq!(constant_offset(issue.operand_value(5).unwrap()), 0);
            assert_eq!(constant_offset(issue.operand_value(6).unwrap()), 128);
        }
        assert_serializes(&module);
    }

    #[test]
    fn test_lowering_tmem_inputs_sparse() {
        let context = Context::new();
        let target = Target::new(10, 0).unwrap().with_maximum_shared_memory_bytes(227 * 1024).unwrap();
        for start in [0, 64] {
            let definition = sliced_sparse_product(start);
            let kernel = definition.verify().unwrap();
            let module =
                Compiler.module(&context, &kernel, &target, &Options::default(), &KernelSchedule::new()).unwrap();

            // Two BF16 issues read adjacent columns of the selected metadata pair. Only bit zero changes.
            let issues = named_operations::<2>(&module, "llvm.call_intrinsic");
            for (index, issue) in issues.iter().enumerate() {
                assert_eq!(integer_constant(issue.operand_value(3).unwrap()) & 7, 4 | index as i64);
                assert_eq!(constant_offset(issue.operand_value(5).unwrap()), i64::from(start / 32));
            }
            assert_serializes(&module);
        }
    }

    #[test]
    fn test_lowering_tmem_inputs_packed_sparse() {
        // The first selector format holds pairs in two columns per instruction. The second one requires compute
        // capability 10.7 and holds individual elements in four columns, which bit 12 of the descriptor selects.
        for (width, minor, descriptor) in [(64, 0, 0x0820_0484), (128, 7, 0x0820_1484)] {
            for start in [0, width] {
                let (definition, _, _) = packed_sparse_slice(start, width);
                let kernel = definition.verify().unwrap();
                let context = Context::new();
                let target = Target::new(10, minor)
                    .unwrap()
                    .with_ptx_version(9, 4)
                    .with_maximum_shared_memory_bytes(227 * 1024)
                    .unwrap();
                let module =
                    Compiler.module(&context, &kernel, &target, &Options::default(), &KernelSchedule::new()).unwrap();

                let [issue] = named_operations(&module, "llvm.call_intrinsic");
                assert_eq!(
                    issue.string_attribute("intrin").unwrap().string().as_str(),
                    Ok("llvm.nvvm.tcgen05.mma.sp.shared.mxf4nvf4.block_scale.block16"),
                );
                assert_eq!(integer_constant(issue.operand_value(3).unwrap()), descriptor);
                assert_eq!(constant_offset(issue.operand_value(5).unwrap()), i64::from(start / 32));
                assert_serializes(&module);
            }
        }
    }

    #[test]
    fn test_lowering_tmem_access() {
        let context = Context::new();
        for (array, allocate, copy, slice, offsets, columns) in [
            // Two BF16 elements share each word. A 32-element row takes two copies of eight columns each.
            (
                ArrayType::new_static(BF16, [128, 32]),
                TmemOperation::AllocateInput { rows: 128, columns: 128, data_type: BF16 },
                TmemOperation::Copy,
                TmemSlice::new(64, 32).unwrap(),
                vec![32, 40],
                64,
            ),
            // Four scales in each of 256 rows occupy eight columns. Each row tile supplies four columns.
            (
                ArrayType::new_static(F8E4M3FN, [256, 4]),
                TmemOperation::AllocateScales { rows: 256, blocks: 32, data_type: F8E4M3FN },
                TmemOperation::CopyScales,
                TmemSlice::new(4, 4).unwrap(),
                vec![8, 12],
                64,
            ),
            // The final four scales of a wide row fit in one tile even though the reservation has 256 columns.
            (
                ArrayType::new_static(F8E4M3FN, [128, 4]),
                TmemOperation::AllocateScales { rows: 128, blocks: 132, data_type: F8E4M3FN },
                TmemOperation::CopyScales,
                TmemSlice::new(128, 4).unwrap(),
                vec![128],
                256,
            ),
        ] {
            let parameters = [KernelParameterAccess::ReadOnly, KernelParameterAccess::WriteOnly]
                .map(|access| KernelParameter::whole_array(array.clone(), access).unwrap());
            let call = KernelCallOperation::new(Grid::empty(), parameters.into()).unwrap();
            let definition = KernelDefinition::trace(call, |(references, _)| {
                let context = references[0].context();
                let bind = |operation, values: &[_]| context.bind(Extension(operation), vec![], values);
                let allocation = bind(Tmem(allocate.into()), &[])?.remove(0);
                let copy = GpuOperation::Tmem(copy.with_slice(1, slice)?);
                let token = bind(copy, &[references[0].read()?, allocation.clone()])?;
                bind(Tmem(TmemOperation::Commit.into()), &token)?;
                bind(Tmem(TmemOperation::Wait.into()), &token)?;
                let load = GpuOperation::Tmem(TmemOperation::Load.with_slice(0, slice)?);
                let result = bind(load, std::slice::from_ref(&allocation))?;
                bind(Tmem(TmemOperation::Release.into()), &[allocation])?;
                references[1].write(&result[0])
            })
            .unwrap();
            let kernel = definition.verify().unwrap();
            let target = Target::new(10, 0).unwrap();
            let module =
                Compiler.module(&context, &kernel, &target, &Options::default(), &KernelSchedule::new()).unwrap();
            let copies = operations(&module)
                .into_iter()
                .filter(|operation| operation.name().as_str() == Ok("nvvm.tcgen05.cp"))
                .map(|copy| constant_offset(copy.operand_value(0).unwrap()))
                .collect::<Vec<_>>();
            assert_eq!(copies, offsets);

            // Only the access moves. Both the reservation and its release still cover the full allocation.
            let [allocation] = named_operations(&module, "nvvm.tcgen05.alloc");
            let [release] = named_operations(&module, "nvvm.tcgen05.dealloc");
            assert_eq!(integer_constant(allocation.operand_value(1).unwrap()), columns);
            assert_eq!(integer_constant(release.operand_value(1).unwrap()), columns);
            assert_eq!(constant_offset(release.operand_value(0).unwrap()), 0);
            assert_serializes(&module);
        }
    }

    #[test]
    fn test_lowering_tmem_access_runtime_index() {
        let context = Context::new();
        for (array, allocate, copy, slice, offsets, loads) in [
            // Two BF16 elements share each word, so a step of 32 elements advances 16 columns.
            (
                ArrayType::new_static(BF16, [128, 32]),
                TmemOperation::AllocateInput { rows: 128, columns: 128, data_type: BF16 },
                TmemOperation::Copy,
                TmemSlice::new(64, 32).unwrap().with_index(32, 2).unwrap(),
                [[32, 40], [48, 56]],
                1,
            ),
            // Four scales in each of 256 rows occupy eight columns, so a step of four scales advances eight columns.
            (
                ArrayType::new_static(F8E4M3FN, [256, 4]),
                TmemOperation::AllocateScales { rows: 256, blocks: 32, data_type: F8E4M3FN },
                TmemOperation::CopyScales,
                TmemSlice::new(4, 4).unwrap().with_index(4, 2).unwrap(),
                [[8, 12], [16, 20]],
                2,
            ),
        ] {
            let parameters = [KernelParameterAccess::ReadOnly, KernelParameterAccess::WriteOnly].map(|access| {
                let window = ParameterWindow::BlockIndices {
                    block_shape: array.static_dimensions().unwrap().to_vec(),
                    boundary: BoundaryPolicy::InBounds,
                    indices: vec![MappingExpression::GridCoordinate(0), MappingExpression::Constant(0)],
                };
                let shape = array.static_dimensions().unwrap();
                (ArrayType::new_static(array.data_type(), [2 * shape[0], shape[1]]), access, window)
            });
            let grid = Grid::new(vec![GridAxis::parallel(2usize)]).unwrap();
            let call = KernelCallOperation::from_windows(grid, parameters.into(), vec![]).unwrap();
            let definition = KernelDefinition::trace(call, |(references, coordinates)| {
                let context = references[0].context();
                let bind = |operation, values: &[_]| context.bind(Extension(operation), vec![], values);
                let coordinate = coordinates[0].to_scalar()?.convert_element_type(DataType::U32)?;
                let index = coordinate.rem(&context.scalar::<u32>(2)?)?;
                let allocation = bind(Tmem(allocate.into()), &[])?.remove(0);
                let source = references[0].read()?;
                let transfer = |slice, index: Option<&_>| {
                    let mut inputs = vec![source.clone(), allocation.clone()];
                    inputs.extend(index.cloned());
                    let token = bind(GpuOperation::Tmem(copy.with_slice(1, slice)?), &inputs)?;
                    bind(Tmem(TmemOperation::Commit.into()), &token)?;
                    bind(Tmem(TmemOperation::Wait.into()), &token)
                };

                // An indexed copy initializes no particular columns, so static copies first fill both selections.
                let (stride, _) = slice.index().unwrap();
                transfer(TmemSlice::new(slice.start(), slice.columns())?, None)?;
                transfer(TmemSlice::new(slice.start() + stride, slice.columns())?, None)?;
                transfer(slice, Some(&index))?;
                let load = GpuOperation::Tmem(TmemOperation::Load.with_slice(0, slice)?);
                let result = bind(load, &[allocation.clone(), index])?;
                bind(Tmem(TmemOperation::Release.into()), &[allocation])?;
                references[1].write(&result[0])
            })
            .unwrap();
            let kernel = definition.verify().unwrap();
            let target = Target::new(10, 0).unwrap();
            let module =
                Compiler.module(&context, &kernel, &target, &Options::default(), &KernelSchedule::new()).unwrap();

            // The first four copies are static. Each grid position selects one slice for the last copies and the loads.
            let [launch] = named_operations(&module, "gpu.launch");
            let body = launch.region(0).unwrap().blocks().unwrap().next().unwrap().unwrap();
            let [block, thread] = [0, 3].map(|index| body.argument(index).unwrap().as_ref());
            let addresses = |name, position| {
                operations(&module)
                    .into_iter()
                    .filter(|operation| operation.name().as_str() == Ok(name))
                    .map(|operation| {
                        evaluate(operation.operand_value(0).unwrap(), vec![(block, position), (thread, 0)])
                    })
                    .collect::<Vec<_>>()
            };
            for position in 0..2 {
                assert_eq!(
                    addresses("nvvm.tcgen05.cp", position),
                    [offsets[0], offsets[1], offsets[position]].concat(),
                );
                assert_eq!(addresses("nvvm.tcgen05.ld", position), offsets[position][..loads]);
            }

            // The signs of one row occupy 32 consecutive bytes, one per scale, so their index advances in scales
            // instead of columns. Each copy stores the signs before the magnitudes.
            if array.data_type() == F8E4M3FN {
                let [_, _, _, _, signs, _] = named_operations(&module, "vector.store");
                let buffer = signs.operand_value(1).unwrap();
                let mut parents = std::iter::successors(Some(signs), |operation| operation.parent_operation().unwrap());
                let copy = parents.find(|operation| operation.name().as_str() == Ok("scf.for")).unwrap();
                let copy = copy.region(0).unwrap().blocks().unwrap().next().unwrap().unwrap();
                let iteration = copy.argument(0).unwrap().as_ref();
                for position in 0..2 {
                    let index = |value| evaluate(value, vec![(block, position), (thread, 0), (iteration, 0)]);
                    assert_eq!(index(signs.operand_value(2).unwrap()), 4 + 4 * position);
                    let loads = operations(&module)
                        .into_iter()
                        .filter(|operation| operation.name().as_str() == Ok("memref.load"))
                        .filter(|load| load.operand_value(0).unwrap() == buffer)
                        .map(|load| index(load.operand_value(1).unwrap()))
                        .collect::<Vec<_>>();
                    let row = [4, 5, 6, 7].map(|scale| scale + 4 * position);
                    assert_eq!(loads, [row, row.map(|scale| scale + 128 * 32)].concat());
                }
            }

            assert_serializes(&module);
        }
    }

    #[test]
    fn test_input_slice() {
        let mlir_context = Context::new();
        let matrix = ArrayType::new_static(DataType::BF16, [512, 64]);
        let owner = ValueId::new(RegionId::new(0), AtomId::new(0));
        let target = Target::new(10, 0).unwrap();
        build(
            &mlir_context,
            &target,
            Launch::new(128).unwrap(),
            "matrix_window",
            &[(0, matrix.clone())],
            &SharedMemory::default(),
            &[],
            [1, 1, 1],
            |block, globals, _, _| {
                let lowering = lowering(&mlir_context, block.argument(3)?.as_ref(), block.argument(9)?.as_ref());
                let root = lowering
                    .reference(block, Buffer { owner, storage: Storage::Global(globals[0]), r#type: matrix.clone() })?;
                let starts = [lowering.index(block, 256)?, lowering.index(block, 32)?];
                let mut window = lowering.window(block, &root, &starts, &[256, 32])?;

                // An unknown origin requires covering every possible tile, including those read by the second CTA.
                assert_eq!(input_slice(&window, 0, Some(1)), (owner, root.static_transform.unwrap()));

                // A known origin lets us reserve just the rows or columns owned by the second CTA.
                window.static_transform =
                    Some(ArrayReferenceTransform::Slice { axes: vec![(256..512).into(), (32..64).into()] });
                assert_eq!(
                    input_slice(&window, 0, Some(1)),
                    (owner, ArrayReferenceTransform::Slice { axes: vec![(384..512).into(), (32..64).into()] }),
                );
                assert_eq!(
                    input_slice(&window, 1, Some(1)),
                    (owner, ArrayReferenceTransform::Slice { axes: vec![(256..512).into(), (48..64).into()] }),
                );
                Ok(())
            },
        )
        .unwrap();
    }
}
