//! Tensor memory transport on Blackwell GPUs using native NVVM instructions (i.e., `tcgen05` family).
//!
//! Tensor memory is a separate on-chip memory with 128 rows and 512 columns of 32 bits per block. Only matrix
//! instructions and dedicated loads, stores and copies can access it. This module emits its allocation and release,
//! matrix products, transfers between tensor memory and registers, copies of block scales, and the completion barriers
//! and fences that order all of these operations.
//!
//! Planning uses this module to check the target and to size the shared buffers and scale storage. Emission uses it for
//! the explicit [`TmemOperation`](crate::kernels::gpu::tmem::TmemOperation) instructions, for ordinary products that
//! the compiler places in tensor memory and as the instruction layer below the product pipelines. Explicit operations
//! and placed products also record their communication in
//! [`CtaSynchronization`](crate::kernels::gpu::synchronization::CtaSynchronization), which the compiler simulates
//! before it serializes the kernel.
//!
//! # Division of Work
//!
//! Warp zero of each block allocates and releases tensor memory collectively. One thread per block group issues matrix
//! products and commits their completion barriers. The four computation warps move rows between tensor memory and
//! registers. Explicit operations support three launches:
//!
//!   | Step                     | One Block, 128 Threads | One Block, 192 Threads | Two Blocks, 128 Threads Each |
//!   | ------------------------ | ---------------------- | ---------------------- | ---------------------------- |
//!   | Allocate and release     | Threads 0 to 31        | Threads 0 to 31        | Threads 0 to 31 of both      |
//!   | Pack inputs, load, store | Threads 0 to 127       | Threads 0 to 127       | Threads 0 to 127 of both     |
//!   | Issue and commit         | Thread 0               | Thread 128             | Thread 0 of the first        |
//!   | Wait for completion      | Thread 0               | Thread 128             | Thread 0 of both             |
//!
//! In a cluster, one issue and one commit act on both blocks. The commit signals a completion barrier at the same
//! shared memory offset in each block, so each block waits on its own copy.
//!
//! # Row Ownership
//!
//! `tcgen05.ld.32x32b` and the matching store give each warp access to 32 fixed rows of the tensor memory in its block,
//! one row per thread. A tensor memory address holds the row in its high 16 bits and the column in its low 16 bits, so
//! each warp adds `32 << 16` times its warp index to reach its rows. Each block owns 128 rows of a product or, for a
//! 128-row collective product, 64 rows with half the columns in each pair of warps. Only the collective product
//! pipelines use the second layout. For an accumulator with `N` output columns in the block of cluster rank `r`
//! (zero in a single block), the warps hold these output rows:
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
//! Complete output windows take the rows of a block directly. A shared result requires each block to gather the rows of
//! its peer before any thread can consume the full matrix.
//!
//! # Matrix Inputs
//!
//! One matrix instruction contracts 32 bytes of every row, i.e., 16 elements of `F16` or `BF16`, 32 elements of an
//! 8-bit type or 64 packed `E2M1` elements. A longer contraction needs several instructions that accumulate into the
//! same destination. Each block supplies its own rows of the left-hand side input. In a cluster, each block also
//! supplies half of the columns of the right-hand side input.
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
//! 64 or 128 bytes per row. A left-hand side input in tensor memory packs two consecutive `F16` or `BF16` elements into
//! each 32-bit column, so one instruction reads eight columns:
//!
//! ```text
//!   bits        31      16 15       0   31      16 15       0         31      16 15       0
//!              ┌──────────┬──────────┐ ┌──────────┬──────────┐       ┌──────────┬──────────┐
//!   any row    │ element 1│ element 0│ │ element 3│ element 2│  ...  │element 15│element 14│
//!              └──────────┴──────────┘ └──────────┴──────────┘       └──────────┴──────────┘
//!                     column 0                column 1                      column 7
//! ```
//!
//! # Block Scales
//!
//! A block-scaled product reads the scales of both inputs from tensor memory. Each scale covers a block of consecutive
//! contraction elements in one row of the left-hand side input or one column of the right-hand side input. Each block
//! of the cluster packs the left-hand side scales of the rows it owns. The right-hand side scales cover all output
//! columns. When a block owns 64 rows, each warp pair consumes a different half of those columns. Both pairs use the
//! same tensor memory addresses. The scales become readable after the explicit completion wait. Signed scales keep only
//! their magnitudes in tensor memory because packing moves their signs into the matrix elements.
//!
//! The scales move from shared to tensor memory in tiles of 512 bytes. A tile holds four consecutive scales for each of
//! 128 rows, where a "row" of the right-hand side scales is an output column. Line `i` of the tile lands in row `i` of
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
//!            ┄┄┄ the kernel can do unrelated work here ┄┄┄                            ┆ async
//!   wait     waiter         wait for phase 0 of the completion barrier ◀──────────────┘
//!            waiter         invalidate the completion barrier, fence::before
//!            all            block barrier, fence::after
//!   load     computation    tcgen05.ld and wait::ld per 32 columns, then fence::before
//!            all            block barrier
//! ```
//!
//! In a cluster, a cluster barrier follows each of these block barriers. Matrix instructions and scale copies read
//! shared memory through the asynchronous proxy, so the threads that wrote an input must fence their writes before the
//! issue. The tensor memory fences order the asynchronous operations of different threads across a barrier.
//!
//! # Native References
//!
//! Shared memory descriptors follow [PTX ISA 8.8] §9.7.16.4.1–2 and the tensor memory layout follows §9.7.16.10.2–5.
//! Cross-thread ordering and shared memory proxy fences follow §9.7.16.6.4-5.
//!
//! [PTX ISA 8.8]: https://docs.nvidia.com/cuda/archive/12.9.1/parallel-thread-execution/index.html

use ryft_core::{
    ArrayAddressing, ArrayReferenceTransform, ArraySliceAxis, ArrayType, DataType, InstructionId, ValueId,
};
use ryft_mlir::dialects::builtin::VectorTypeDimension;
use ryft_mlir::dialects::{arith, gpu, llvm, memref, nvvm, scf, vector};
use ryft_mlir::{Attribute, Block, DetachedBlock, Type, TypeRef, UnknownLocationRef, Value};

use crate::kernels::gpu::lowering::epilogue::{Epilogue, Initializer};
use crate::kernels::gpu::lowering::mma::MAX_DESCRIPTOR_STRIDE;
use crate::kernels::gpu::lowering::module::element_type;
use crate::kernels::gpu::lowering::pipeline::panel_columns;
use crate::kernels::gpu::lowering::tiles::{TileLayout, swizzled_descriptor, swizzled_offset};
use crate::kernels::gpu::lowering::{
    Buffer, KernelValue, Lowered, Lowering, Participants, Reference, Storage, append, shape,
};
use crate::kernels::gpu::synchronization::SynchronizationEvent;
use crate::kernels::gpu::{Error, SPECIALIZED_THREADS, Target, tensor_issuer};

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

/// Number of 32-bit columns that one load reads into registers before waiting. An accumulator has at least 32 columns
/// and a power-of-two width, so its loads always read complete groups. Only packed inputs can have fewer columns.
const LOAD_WIDTH: usize = 32;

/// Number of 32-bit columns that one store writes. This is half of [`LOAD_WIDTH`] because a store can also write a
/// packed input with just 16 columns, i.e., 32 elements of `F16` or `BF16` per row.
const STORE_WIDTH: usize = 16;

/// Distribution of the scale tiles of one input across the warps and blocks that consume them.
///
/// [`Lowering::tmem_copy_scales`] uses the distribution to select the native copy shape, its multicast across warps and
/// the number of tiles to read from the shared memory of each block. The column stride in tensor memory depends only on
/// the number of rows in the full scale matrix.
#[derive(Copy, Clone)]
pub(super) enum ScaleCopy {
    /// All four warps read the same scale matrix. Each block supplies every row in tiles of 128 rows, and each native
    /// copy sends one tile of 512 bytes to all warps.
    Replicated,

    /// Each block supplies only its own 128 rows, in one tile per group of four scale blocks. The tiles keep the column
    /// stride of the full matrix in tensor memory, which leaves four of every eight columns unused for 256 rows.
    Partitioned,

    /// The two warp pairs consume consecutive halves of the right-hand side input. Each native copy reads 1024 bytes.
    /// The first tile of 128 output columns goes to warps zero and one and the second tile goes to warps two and three,
    /// at the same tensor memory columns.
    ColumnHalves,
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

    /// Offset of this view in 32-bit columns from the start of the allocation. Only synchronization checks use it
    /// because [`Self::address`] already includes the offset.
    first_column: usize,

    /// Number of 32-bit columns in this view, each with space for 128 `F32` elements in every participating block.
    columns: usize,

    /// Shared buffer with the signs of the scales whose magnitudes reside in tensor memory. It holds one byte per scale
    /// in row-major order, and only bit 7 of each byte can be set. The value is `None` for accumulators, matrix inputs
    /// and unsigned scales.
    scale_signs: Option<Buffer<'c, 't>>,
}

impl<'c, 't> Tmem<'c, 't> {
    /// Replaces the logical owner and the sign storage of this view. Several scale matrices can occupy disjoint column
    /// ranges of one compiler reservation, and each range needs its own owner so that the synchronization checks track
    /// its copies and readers separately.
    pub(super) fn with_scale_signs(mut self, owner: ValueId, signs: Option<Buffer<'c, 't>>) -> Self {
        self.owner = owner;
        self.scale_signs = signs;
        self
    }

    /// Returns the sign bytes that [`Lowering::tmem_pack`] folds into the packed elements, or `None` if the scales have
    /// no signs.
    pub(super) fn scale_signs(&self) -> Option<&Buffer<'c, 't>> {
        self.scale_signs.as_ref()
    }
}

/// One pending matrix product or scale copy and its shared completion barrier.
///
/// [`Lowering::tmem_mma`] and [`Lowering::tmem_scale_copy`] return a token after issuing the native instructions. The
/// caller passes it once to [`Lowering::tmem_commit`] and then once to [`Lowering::tmem_wait`]. Until that wait, the
/// destination and the inputs of the operation stay reserved. The wait invalidates the native barrier, so the next
/// issue can reuse its shared slot.
#[derive(Clone)]
pub(super) struct TmemToken<'c, 't> {
    /// Canonical completion token result that identifies the operation in synchronization events.
    owner: ValueId,

    /// Pointer to the shared `mbarrier` of this block, initialized for one completion arrival at phase zero.
    barrier: KernelValue<'c, 't>,
}

/// Location and layout of the left-hand side input of a tensor memory product.
///
/// [`Lowering::tmem_issue`] matches on this value to address each group of 32 contraction bytes. The right-hand side
/// input always resides in shared memory and has its own descriptor.
#[derive(Copy, Clone)]
pub(super) enum ProductInput<'c, 't> {
    /// Pointer to the first column of an input in tensor memory. Each column packs two 16-bit elements per row and each
    /// block holds 128 rows.
    Tensor(KernelValue<'c, 't>),

    /// A matrix packed in shared memory with the 32-byte swizzle and the contraction varying fastest.
    Shared {
        /// 64-bit descriptor of the tile in the shared memory of each block.
        descriptor: KernelValue<'c, 't>,

        /// Number of logical output rows contributed by each block, either 128 or 64.
        rows: usize,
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
    },

    /// Tensor memory holds a prefix of each row. The shared descriptor starts at the next 32-byte group.
    Split {
        /// Pointer to the first tensor memory column.
        tensor: KernelValue<'c, 't>,

        /// 64-bit descriptor of the trailing contraction elements, packed in shared memory with the 32-byte swizzle.
        shared: KernelValue<'c, 't>,

        /// Number of packed tensor memory columns per row, a multiple of the eight columns read by one instruction.
        columns: usize,
    },
}

/// Returns whether the target supports the pinned NVVM tensor memory instructions, which depends only on its compute
/// capability.
pub(super) fn supports_tmem(target: &Target) -> bool {
    matches!(target.compute_capability(), (10, 0) | (10, 1) | (11, 0))
}

/// Checks the architecture and the full participating block required by the initial pinned NVVM instruction set.
///
/// The four computation warps need 128 threads. A single block can add a matrix warp and a copy warp for a total of 192
/// threads. For a collective schedule with 448 threads per block, the planner checks its logical products against an
/// equivalent target with one 128-thread block instead of the launch itself.
///
/// # Errors
///
/// Returns [`Error::Unsupported`] if the compute capability has no tensor memory instructions or if the launch has a
/// different number of threads per block.
pub(super) fn admit(target: &Target) -> Result<(), Error> {
    if !supports_tmem(target) {
        return Err(Error::Unsupported {
            operation: "mosaic_gpu.tmem",
            reason: "`tcgen05` requires compute capability 10.0, 10.1, or 11.0 in the pinned compiler".to_owned(),
        });
    }

    if target.threads_per_block() != 128
        && !(target.threads_per_block() == SPECIALIZED_THREADS && target.blocks_per_cluster() == 1)
    {
        return Err(Error::Unsupported {
            operation: "mosaic_gpu.tmem",
            reason: "`tcgen05` requires 128 threads per block or 192 threads in a single-block cluster".to_owned(),
        });
    }

    Ok(())
}

/// Returns the types of the two flat shared buffers that hold the packed matrix inputs of an explicit product.
///
/// Each block packs its own rows and columns. The left-hand side buffer holds the 128 rows of one block. The right-hand
/// side buffer holds all output columns in a single block and half of them in each block of a cluster. The verifier has
/// already checked the shapes `[M, K]` and `[K, N]`, where `M` is 128 per block.
///
/// # Errors
///
/// Returns [`Error::Unsupported`] if the contraction is too long for the stride field of the shared memory descriptor.
pub(super) fn requirements(inputs: [ArrayType; 2]) -> Result<[ArrayType; 2], Error> {
    let left = shape(&inputs[0])?;
    let right = shape(&inputs[1])?;

    // The descriptor encodes an eight-row stride in 16-byte units. Each ordinary input element occupies two bytes, so
    // the encoded stride equals the contraction extent. Scale allocations already limit the narrower formats to a
    // smaller contraction dimension.
    if left[1] > MAX_DESCRIPTOR_STRIDE {
        return Err(Error::Unsupported {
            operation: "mosaic_gpu.tmem",
            reason: "`tcgen05` shared memory stride exceeds the descriptor encoding".to_owned(),
        });
    }

    Ok([
        ArrayType::new_static(inputs[0].data_type(), [128 * left[1]]),
        ArrayType::new_static(inputs[1].data_type(), [right[0] * right[1] / (left[0] / 128)]),
    ])
}

/// Returns the number of tensor memory columns to allocate for a scale matrix with the given logical rows and scales
/// per row.
///
/// The result rounds [`scale_width`] up to a legal native allocation, i.e., a power of two of at least 32 columns. The
/// partitioned layout uses the same quota as the replicated layout because it keeps the same column stride.
///
/// # Errors
///
/// Returns [`Error::Unsupported`] if `rows` is not a multiple of 32 in `[32, 256]` or `blocks` is not in `[1, 128]`.
pub(super) fn scale_columns(rows: usize, blocks: usize) -> Result<usize, Error> {
    if !(32..=256).contains(&rows) || !rows.is_multiple_of(32) || blocks == 0 || blocks > 128 {
        return Err(Error::Unsupported {
            operation: "mosaic_gpu.tmem",
            reason: "scale storage requires rows divisible by 32 in [32, 256] and blocks in [1, 128]".to_owned(),
        });
    }

    Ok(scale_width(rows, blocks).max(32).next_power_of_two())
}

/// Returns the shared memory descriptor fields for a matrix packed with a 32-byte swizzle, without its address.
///
/// The bits follow [PTX ISA 8.8] §9.7.16.4.1:
///
///   | Bits     | Field                    | Value                                                        |
///   | -------- | ------------------------ | ------------------------------------------------------------ |
///   | 0 to 13  | Start address            | Added by [`Lowering::tmem_descriptor_at`], in 16-byte units  |
///   | 16 to 29 | Leading dimension offset | Zero, because each instruction selects one atom column       |
///   | 32 to 45 | Stride                   | Eight rows of `row_bytes` bytes, in 16-byte units            |
///   | 46 to 48 | Version                  | One                                                          |
///   | 61 to 63 | Swizzle mode             | Six, which selects 32 bytes                                  |
///
/// [PTX ISA 8.8]: https://docs.nvidia.com/cuda/archive/12.9.1/parallel-thread-execution/index.html
pub(super) fn matrix_descriptor(row_bytes: usize) -> u64 {
    ((row_bytes as u64 / 2) << 32) | (1 << 46) | (6 << 61)
}

/// Returns the number of tensor memory columns occupied by a scale matrix, before rounding its enclosing allocation.
///
/// Every group of four scales per row takes four columns for up to 128 rows and eight columns for up to 256 rows. For
/// example, 256 rows with 6 scales each occupy 16 columns.
pub(super) fn scale_width(rows: usize, blocks: usize) -> usize {
    scale_stride(rows) * blocks.div_ceil(4)
}

/// Returns the type of the flat shared buffer that stages a scale matrix in native `32x128b.warpx4` copy order.
///
/// The buffer holds one tile of 512 bytes for each started interval of 128 rows and each started group of four scales.
/// With `partition_rows`, each block needs just one 128-row tile per group because it stages only the rows it owns.
///
/// # Errors
///
/// Returns [`Error::Unsupported`] if the source is not a rank-2 array of `F8E8M0FNU` or `F8E4M3FN` elements or if its
/// shape does not satisfy [`scale_columns`].
pub(super) fn scale_requirements(source: &ArrayType, partition_rows: bool) -> Result<ArrayType, Error> {
    let dimensions = shape(source)?;
    if !matches!(source.data_type(), DataType::F8E8M0FNU | DataType::F8E4M3FN) || dimensions.len() != 2 {
        return Err(Error::Unsupported {
            operation: "mosaic_gpu.tmem",
            reason: "scale transport requires a rank-2 `f8e8m0fnu` or `f8e4m3fn` array".to_owned(),
        });
    }

    scale_columns(dimensions[0], dimensions[1])?;
    let row_tiles = if partition_rows { 1 } else { dimensions[0].div_ceil(128) };

    Ok(ArrayType::new_static(DataType::U8, [row_tiles * dimensions[1].div_ceil(4) * SCALE_TILE_BYTES]))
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
    ///   - `columns`: Number of 32-bit columns, a power of two from 32 through 512. Planning has already checked that
    ///     successive allocations in a block never grow, which the native allocator requires.
    ///   - `address_slot`: Shared 32-bit scalar through which warp zero broadcasts the address.
    ///   - `scale_signs`: Shared storage for the scale signs, if the allocation holds signed scales.
    pub(super) fn tmem_allocate(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        owner: ValueId,
        columns: usize,
        address_slot: KernelValue<'c, 't>,
        scale_signs: Option<Buffer<'c, 't>>,
    ) -> Result<Tmem<'c, 't>, Error> {
        for thread in 0..32 {
            self.record_synchronization(None, thread, SynchronizationEvent::AllocateTensorMemory { value: owner })?;
        }

        let base = self.tmem_allocate_columns(block, address_slot, columns)?;
        let address = append(block, llvm::inttoptr(base, self.mlir_context.llvm_pointer_type(6)?, self.location)?)?;
        Ok(Tmem { owner, address, first_column: 0, columns, scale_signs })
    }

    /// Emits `tcgen05.alloc` in warp zero and returns the address of the first column to every thread.
    ///
    /// The instruction writes the native address to `address_slot`. A block barrier publishes the slot and every thread
    /// then loads it. The 32-bit address counts columns in its low 16 bits and rows in its high 16 bits. In a cluster,
    /// warp zero of both blocks allocates collectively. This function records no allocation event, so pipelines that
    /// call it directly remain responsible for the lifetime of the columns. Release them with
    /// [`Self::tmem_release_columns`].
    pub(super) fn tmem_allocate_columns(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        address_slot: KernelValue<'c, 't>,
        columns: usize,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let pointer = self.shared_pointer(block, address_slot)?;
        self.with_participants(block, Participants::FirstWarp, |lowering, body| {
            let columns = lowering.integer(body, 32, columns as u64)?;
            body.append_operation(nvvm::tcgen05_alloc(
                &[pointer, columns],
                &[],
                &[("group", lowering.mlir_context.nvvm_cta_group_kind_attribute(lowering.tmem_group())?.as_ref())],
                false,
                lowering.location,
            )?)?;
            Ok(())
        })?;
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
    /// [`SynchronizationEvent::IssueTensorMemory`] at the issuing thread or, in a cluster,
    /// [`SynchronizationEvent::IssueTensorMemoryCluster`] at thread zero of the first block. The caller must pass the
    /// returned token to [`Self::tmem_commit`] and [`Self::tmem_wait`] before it reads the destination or changes the
    /// inputs.
    ///
    /// # Parameters
    ///
    ///   - `left`: Left-hand side input, either a reference to pack or an initialized tensor memory input.
    ///   - `right`: Right-hand side input. Packed `NVFP4` inputs are transposed, so their rows are output columns.
    ///   - `destination`: Accumulator that receives the product. Its width is the number of output columns.
    ///   - `owner`: Completion token that identifies the product in synchronization events.
    ///   - `barrier_slot`: Shared 64-bit scalar that stores the completion barrier.
    ///   - `transport`: Instruction that owns the shared packing buffers. The first buffer holds the left-hand side
    ///     input and the last one holds the right-hand side input.
    ///   - `packed_left`: Position of a packing buffer that already holds the left-hand side input, or `None` to pack
    ///     that input into the first buffer.
    ///   - `tile`: Native layout of the right-hand side input if the instruction can read its shared copy directly, or
    ///     `None` to pack it.
    ///   - `accumulate`: Whether to add the product to the destination instead of replacing its contents.
    ///   - `scales`: Left-hand side and right-hand side scales of a block-scaled product.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Unsupported`] if an `NVFP4` product has scales without sign storage.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn tmem_mma(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        left: &Lowered<'c, 't>,
        right: &Reference<'c, 't>,
        destination: &Tmem<'c, 't>,
        owner: ValueId,
        barrier_slot: KernelValue<'c, 't>,
        transport: InstructionId,
        packed_left: Option<usize>,
        tile: Option<TileLayout>,
        accumulate: bool,
        scales: Option<&[Tmem<'c, 't>; 2]>,
    ) -> Result<TmemToken<'c, 't>, Error> {
        let data_type = right.buffer.r#type.data_type();
        let packed = data_type == DataType::U8;
        let element_bytes = data_type.bit_width() / 8;
        let collective = self.cluster_rank.is_some();
        let contraction = tile.map_or(right.shape[usize::from(packed)], TileLayout::contraction);

        let signs = [0, 1].map(|index| scales.and_then(|scales| scales[index].scale_signs()));
        if packed && signs.iter().any(Option::is_none) {
            return Err(Error::Unsupported {
                operation: "mosaic_gpu.tmem",
                reason: "`NVFP4` multiplication requires signed scale storage on the allocation".to_owned(),
            });
        }

        // Partition the left-hand side input by row and the right-hand side input by column. The right-hand side input
        // of a packed `NVFP4` product is transposed, so its output columns are on axis zero.
        let right_axis = usize::from(!packed);
        let left_base = if let Lowered::Tmem(input) = left {
            ProductInput::Tensor(input.address)
        } else {
            let buffer = self.instruction_scratch[&transport][packed_left.unwrap_or(0)];
            if packed_left.is_none() {
                self.tmem_pack(block, left.reference(), buffer, 0, element_bytes, signs[0])?;
            }
            let descriptor = self.tmem_descriptor(block, buffer, contraction * element_bytes)?;
            ProductInput::Shared { descriptor, rows: 128 }
        };

        let right_base = if let Some(layout) = tile {
            self.mma_descriptor(block, right.buffer.memref(), layout.descriptor())?
        } else {
            let buffer = *self.instruction_scratch[&transport].last().unwrap();
            self.tmem_pack(block, right, buffer, right_axis, element_bytes, signs[1])?;
            self.tmem_descriptor(block, buffer, contraction * element_bytes)?
        };

        let barrier = self.tmem_issue_barrier(block, barrier_slot)?;

        self.with_participants(block, Participants::TensorIssuer, |lowering, body| {
            lowering.tmem_issue(
                body,
                left_base,
                right_base,
                destination.address,
                tile,
                [data_type; 2],
                contraction,
                destination.columns,
                accumulate,
                scales.map(|[left, right]| [left.address, right.address]),
            )
        })?;

        // A tensor memory input packs two elements per column, so its logical columns start at twice the physical ones.
        let left_slice = |rank: Option<usize>| {
            if let Lowered::Tmem(input) = left {
                let rows = ArraySliceAxis::new(rank.unwrap_or(0) * 128, 128, 1);
                let columns = ArraySliceAxis::new(2 * input.first_column, contraction, 1);
                (input.owner, ArrayReferenceTransform::Slice { axes: vec![rows, columns] })
            } else {
                operand_slice(left.reference(), 0, rank)
            }
        };

        let scales = scales.map(|scales| scales.iter().map(|scale| scale.owner).collect()).unwrap_or_default();
        if collective {
            let left = [0, 1].map(|rank| left_slice(Some(rank)));
            let right = [0, 1].map(|rank| operand_slice(right, right_axis, Some(rank)));
            self.record_synchronization(
                Some(0),
                0,
                SynchronizationEvent::IssueTensorMemoryCluster {
                    token: owner,
                    destination: destination.owner,
                    left,
                    right,
                    accumulate,
                    scales,
                },
            )?;
        } else {
            self.tmem_issue_event(SynchronizationEvent::IssueTensorMemory {
                token: owner,
                destination: destination.owner,
                left: left_slice(None),
                right: operand_slice(right, right_axis, None),
                accumulate,
                scales,
            })?;
        }

        Ok(TmemToken { owner, barrier })
    }

    /// Packs an invariant left-hand side window of 16-bit elements into `transport` and returns its descriptor.
    ///
    /// The computation threads write the packed matrix. A pipeline calls this function before it publishes its shared
    /// stores and initializes its barriers, so this function emits no barrier of its own.
    pub(super) fn tmem_product_input(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        window: &Reference<'c, 't>,
        transport: KernelValue<'c, 't>,
    ) -> Result<KernelValue<'c, 't>, Error> {
        self.tmem_pack(block, window, transport, 0, 2, None)?;
        self.tmem_descriptor(block, transport, window.shape[1] * 2)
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
        let descriptor = self.tmem_descriptor_at(block, address, matrix_descriptor(contraction * 2))?;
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
        Ok(ProductInput::Swizzled { descriptor, rows: 128, transpose: false, swizzle: 128 })
    }

    /// Issues one product in a single block and waits for it to complete.
    ///
    /// All threads of the block join the surrounding block barriers. Thread zero issues the product, commits it to
    /// `barrier` and waits for the parity in `phase`. After the emitted code, every thread of the block can load the
    /// destination and the block can reuse either input. Each completed product advances the barrier to the opposite
    /// parity, so the caller must alternate `phase` between calls. This function records no synchronization events.
    ///
    /// The independent schedule of the dual products runs different products in the two blocks of a cluster. It clears
    /// the cluster rank first, so the barriers here join only the calling block.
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
        debug_assert!(self.cluster_rank.is_none());

        // Order all writers of shared inputs and readers of recycled tensor memory columns with the issuer. Only this
        // block participates, even when another block in the cluster runs a different product.
        self.fence_async_shared(block)?;
        self.tmem_fence(block, nvvm::Tcgen05FenceKind::Before)?;
        block.append_operation(gpu::barrier(None, self.location)?)?;

        self.with_participants(block, Participants::FirstThread, |lowering, body| {
            lowering.tmem_fence(body, nvvm::Tcgen05FenceKind::After)?;
            lowering.tmem_product(body, left, right, destination, layout, columns, [data_type; 2], accumulate)?;
            lowering.commit_product(body, barrier)?;
            lowering.await_transfer(body, barrier, phase)?;
            lowering.tmem_fence(body, nvvm::Tcgen05FenceKind::Before)
        })?;

        block.append_operation(gpu::barrier(None, self.location)?)?;
        self.tmem_fence(block, nvvm::Tcgen05FenceKind::After)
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
        append(
            block,
            llvm::inline_asm(
                &[value],
                value.r#type()?,
                self.mlir_context.string_attribute("mov.b32 $0, $1;").as_ref(),
                self.mlir_context.string_attribute("=r,r").as_ref(),
                true,
                false,
                None,
                None,
                None,
                self.location,
            )?,
        )
    }

    /// Issues a 128-row collective product on behalf of both blocks of a cluster.
    ///
    /// Only the elected thread of the first block may execute the emitted code. Each block supplies 64 rows of the
    /// left-hand side input and half the columns of the right-hand side input, at the same shared memory offsets. The
    /// module documentation shows how the result is distributed among the warps. The caller must first wait for both
    /// inputs in both blocks and commit with [`Self::commit_collective_product`] after all issues. This function
    /// records no synchronization events.
    ///
    /// # Parameters
    ///
    ///   - `left`: Byte address of the left-hand side tile in shared memory.
    ///   - `right`: Byte address of the right-hand side tile in shared memory.
    ///   - `destination`: Address of the first accumulator column in tensor memory.
    ///   - `layout`: Swizzled layout of the right-hand side tile, which also determines the contraction.
    ///   - `columns`: Number of output columns across both warp pairs. Each block uses half as many tensor memory
    ///     columns.
    ///   - `data_types`: Element types of the left-hand side and right-hand side inputs, which must have equal widths.
    ///   - `accumulate`: Whether to add the product to the destination instead of replacing its contents.
    ///   - `transpose_left`: Whether consecutive elements of the left-hand side tile belong to consecutive output rows.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn issue_collective_product(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        left: KernelValue<'c, 't>,
        right: KernelValue<'c, 't>,
        destination: KernelValue<'c, 't>,
        layout: TileLayout,
        columns: usize,
        data_types: [DataType; 2],
        accumulate: bool,
        transpose_left: bool,
    ) -> Result<(), Error> {
        debug_assert!(self.cluster_rank.is_some() && layout.swizzled());

        let left = self.product_address(block, left)?;
        let right = self.product_address(block, right)?;

        // The projections read full transfer groups. Both orientations of the update read 64-column quadrants that the
        // computation warps published, including the transposed input from the peer block.
        let rows = if transpose_left { layout.contraction() } else { 64 };
        let width = if layout.contiguous_columns() { 64 } else { layout.contraction() };
        let swizzle = panel_columns(data_types[0], width) * (data_types[0].bit_width() / 8);
        let descriptor = self.tmem_descriptor_at(block, left, swizzled_descriptor(rows, transpose_left, swizzle))?;
        let input = ProductInput::Swizzled { descriptor, rows: 64, transpose: transpose_left, swizzle };
        self.tmem_product(block, input, right, destination, layout, columns, data_types, accumulate)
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
    ///   - `mask`: Blocks to signal, one bit per cluster rank. `0b11` signals both blocks and `0b01` only the first.
    pub(super) fn commit_collective_product(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        barrier: KernelValue<'c, 't>,
        mask: u16,
    ) -> Result<(), Error> {
        debug_assert!(self.cluster_rank.is_some());
        let group = self.mlir_context.nvvm_cta_group_kind_attribute(nvvm::CtaGroupKind::Cta2)?;
        let mask = self.integer(block, 16, mask.into())?;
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
        accumulate: bool,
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
            layout.contraction(),
            columns,
            accumulate,
            None,
        )
    }

    /// Emits one native matrix instruction for each 32-byte group along the contracting axis.
    ///
    /// The caller must already have selected the issuing thread, ordered the writers of both inputs before the issue
    /// and arranged to commit afterward. Every instruction after the first accumulates into the destination, so the
    /// whole sequence computes one product. The instructions depend on the inputs:
    ///
    ///   | Inputs                                    | Intrinsic                                                   |
    ///   | ----------------------------------------- | ----------------------------------------------------------- |
    ///   | Unscaled, left-hand side in tensor memory | `llvm.nvvm.tcgen05.mma.tensor`                              |
    ///   | Unscaled, left-hand side in shared memory | `llvm.nvvm.tcgen05.mma.shared`                              |
    ///   | Block-scaled with 32 elements per scale   | `llvm.nvvm.tcgen05.mma.shared.mxf8f6f4.block_scale.block32` |
    ///   | Block-scaled `NVFP4`                      | `llvm.nvvm.tcgen05.mma.shared.mxf4nvf4.block_scale.block16` |
    ///
    /// # Parameters
    ///
    ///   - `left`: Location of the left-hand side input, which also determines the rows contributed by each block.
    ///   - `right_base`: 64-bit descriptor of the right-hand side input in shared memory.
    ///   - `destination`: Pointer to the first accumulator column in tensor memory.
    ///   - `tile`: Native layout of the right-hand side input, or `None` if it is packed with the 32-byte swizzle.
    ///   - `data_types`: Element types of the two inputs. `U8` represents two packed `E2M1` elements.
    ///   - `contraction`: Number of input entries along the contraction, counting a packed pair as one entry.
    ///   - `columns`: Number of output columns across both warp pairs.
    ///   - `accumulate`: Whether the first instruction also adds to the destination instead of replacing its contents.
    ///   - `scales`: Pointers to the first tensor memory columns of the left-hand side and right-hand side scales, for
    ///     a block-scaled product.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn tmem_issue(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        left: ProductInput<'c, 't>,
        right_base: KernelValue<'c, 't>,
        destination: KernelValue<'c, 't>,
        tile: Option<TileLayout>,
        data_types: [DataType; 2],
        contraction: usize,
        columns: usize,
        accumulate: bool,
        scales: Option<[KernelValue<'c, 't>; 2]>,
    ) -> Result<(), Error> {
        debug_assert_eq!(data_types[0].bit_width(), data_types[1].bit_width());
        let packed = data_types[0] == DataType::U8;
        let element_bytes = data_types[0].bit_width() / 8;
        let collective = self.cluster_rank.is_some();
        let (local_rows, transpose_left) = match left {
            ProductInput::Shared { rows, .. } => (rows, false),
            ProductInput::Swizzled { rows, transpose, .. } => (rows, transpose),
            ProductInput::Tensor(_) | ProductInput::Split { .. } => (128, false),
        };
        let rows = if collective { local_rows * 2 } else { local_rows };

        // The instruction descriptor follows PTX ISA 8.8 §9.7.16.4.2. All forms encode N in units of 8 from bit 17 and
        // the input formats from bits 7 and 10. The ordinary form encodes M in units of 16 from bit 24. Scaled forms
        // encode it in units of 128 from bit 27, which gives the same bits because M is 128 or 256.
        //
        // In the ordinary form, bit 4 selects `F32` accumulation and bits 15 and 16 transpose the left-hand side and
        // right-hand side inputs. A format of one selects `BF16` over `F16` or `F8E5M2` over `F8E4M3FN`. In the scaled
        // forms, a format of one selects `E2M1` and zero selects `F8E4M3FN`. Bit 23 selects `UE8M0` over `UE4M3`
        // scales. Bits 4 and 29 hold the right-hand side and left-hand side scale indices within a group of four.
        let formats = if scales.is_some() {
            if packed { (1 << 7) | (1 << 10) } else { 1 << 23 }
        } else {
            let [left, right] = data_types.map(|format| u64::from(matches!(format, DataType::BF16 | DataType::F8E5M2)));
            let transpose_right = u64::from(tile.is_some_and(TileLayout::contiguous_columns));
            (1 << 4) | (left << 7) | (right << 10) | (u64::from(transpose_left) << 15) | (transpose_right << 16)
        };
        let descriptor = formats | ((columns as u64 / 8) << 17) | ((rows as u64 / 16) << 24);

        for group in 0..contraction / (32 / element_bytes) {
            // An `MXFP8` instruction consumes one scale per row, so four instructions share a group of four scales. An
            // `NVFP4` instruction consumes a whole group and always starts at index zero.
            let scale_index = if scales.is_some() && !packed { group as u64 % 4 } else { 0 };
            let descriptor = self.integer(block, 32, descriptor | (scale_index << 4) | (scale_index << 29))?;

            // Each issue advances by 32 bytes per row, or eight packed tensor memory columns. A tile of unswizzled
            // cells supplies its own stride along the contracting axis.
            let offset = tile.map_or(group * 16, |layout| layout.offset(group, element_bytes));
            let offset = self.integer(block, 64, offset as u64)?;
            let right_input = append(block, arith::addi(right_base, offset, self.location)?)?;

            // A shared suffix restarts at its own base. The right-hand side input and the accumulator continue across
            // the split.
            let (left_input, tensor_left) = match left {
                ProductInput::Split { shared, columns, .. } if group * 8 >= columns => {
                    let offset = self.integer(block, 64, ((group - columns / 8) * 16) as u64)?;
                    (append(block, arith::addi(shared, offset, self.location)?)?, false)
                }
                ProductInput::Tensor(tensor) | ProductInput::Split { tensor, .. } => {
                    (self.tmem_offset(block, tensor, group * 8)?, true)
                }
                ProductInput::Shared { descriptor, .. } => {
                    let offset = if tile.is_some() { self.integer(block, 64, (group * 16) as u64)? } else { offset };
                    (append(block, arith::addi(descriptor, offset, self.location)?)?, false)
                }
                ProductInput::Swizzled { descriptor, rows, transpose, swizzle } => {
                    let offset = swizzled_offset(rows, transpose, swizzle, element_bytes, group);
                    let offset = self.integer(block, 64, offset as u64)?;
                    (append(block, arith::addi(descriptor, offset, self.location)?)?, false)
                }
            };
            let enabled = self.integer(block, 1, u64::from(accumulate || group != 0))?;

            // The pinned Mosaic deserializer cannot reconstruct the NVVM MMA enum attributes. Use the corresponding
            // LLVM intrinsics with an explicit number of blocks and discard both operand collectors.
            let mut arguments = vec![destination, left_input, right_input, descriptor, enabled];
            let intrinsic = if let Some(scales) = scales {
                let scale_group = if packed { group } else { group / 4 };
                let left_scale = self.tmem_offset(block, scales[0], scale_group * scale_stride(rows))?;

                // When a block owns 64 rows, each warp pair holds only the right-hand side scales of its half of the
                // columns.
                let local_columns = if collective && local_rows == 64 { columns / 2 } else { columns };
                let right_scale = self.tmem_offset(block, scales[1], scale_group * scale_stride(local_columns))?;
                arguments.extend([left_scale, right_scale]);
                if packed {
                    "llvm.nvvm.tcgen05.mma.shared.mxf4nvf4.block_scale.block16"
                } else {
                    "llvm.nvvm.tcgen05.mma.shared.mxf8f6f4.block_scale.block32"
                }
            } else {
                // LLVM kind 2 selects `f8f6f4`. Kind 0 handles both `F16` and `BF16`.
                let kind = if element_bytes == 1 { 2 } else { 0 };
                arguments.push(self.integer(block, 32, kind)?);
                if tensor_left { "llvm.nvvm.tcgen05.mma.tensor" } else { "llvm.nvvm.tcgen05.mma.shared" }
            };

            arguments.push(self.integer(block, 32, if collective { 2 } else { 1 })?);

            let discard = self.integer(block, 32, 0)?;
            arguments.extend([discard, discard]);

            block.append_operation(llvm::call_intrinsic(
                &arguments,
                &[],
                None,
                self.mlir_context.string_attribute(intrinsic).as_ref(),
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

    /// Stages a scale matrix in shared memory and issues its asynchronous copy to tensor memory.
    ///
    /// The computation threads pack groups of four scales into the tile layout of the module documentation and zero
    /// the elements that the source does not have. For signed scales, they store the sign bytes in the shared buffer
    /// of `destination` and only the magnitudes in the tile. The tensor issuer of the first block then issues
    /// `tcgen05.cp.32x128b.warpx4` for each tile. This function records [`SynchronizationEvent::CopyTensorMemory`] at
    /// the issuing thread or, in a cluster, [`SynchronizationEvent::CopyTensorMemoryCluster`] at thread zero of the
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
    ///   - `partition_rows`: Whether each block of a cluster stages only the 128 rows it owns, as for left-hand side
    ///     scales.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn tmem_scale_copy(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        source: &Reference<'c, 't>,
        destination: &Tmem<'c, 't>,
        owner: ValueId,
        barrier_slot: KernelValue<'c, 't>,
        transport: KernelValue<'c, 't>,
        partition_rows: bool,
    ) -> Result<TmemToken<'c, 't>, Error> {
        self.record_copy_read(source)?;
        let rows = source.shape[0];
        let blocks = source.shape[1];
        let block_tiles = blocks.div_ceil(4);
        let local_row_tiles = if partition_rows { 1 } else { rows.div_ceil(128) };

        // Each native word contains four consecutive scales from the same row. A single scale fills its word by zero
        // extension. Partial groups and strided reads use individual bytes.
        let wide =
            blocks.is_multiple_of(4) && source.strides[1] == 1 && !matches!(source.buffer.storage, Storage::View(_));
        let width = if wide || blocks == 1 { 4 } else { 1 };
        let alignment = self.mlir_context.integer_attribute(self.mlir_context.signless_integer_type(64), 4);

        // Both blocks read the same tensor memory address in their own allocation. For left-hand side scales, select
        // the 128 rows of each block while packing its shared source. Right-hand side scales stay replicated even for
        // 256 output columns.
        //
        // Decode each byte position into its tile, its line of 16 bytes and its position in that line. The position
        // selects one of four intervals of 32 rows (a "quarter") and one of the four scale blocks in the group.
        self.distributed(block, local_row_tiles * block_tiles * SCALE_TILE_BYTES / width, |lowering, body, index| {
            let tile_bytes = lowering.index(body, SCALE_TILE_BYTES)?;
            let sixteen = lowering.index(body, 16)?;
            let four = lowering.index(body, 4)?;
            let thirty_two = lowering.index(body, 32)?;
            let tile_rows = lowering.index(body, 128)?;
            let block_tiles = lowering.index(body, block_tiles)?;
            let index = if width == 4 { append(body, arith::muli(index, four, lowering.location)?)? } else { index };

            let tile = append(body, arith::divui(index, tile_bytes, lowering.location)?)?;
            let within = append(body, arith::remui(index, tile_bytes, lowering.location)?)?;
            let row_in_quarter = append(body, arith::divui(within, sixteen, lowering.location)?)?;
            let packed_column = append(body, arith::remui(within, sixteen, lowering.location)?)?;
            let quarter = append(body, arith::divui(packed_column, four, lowering.location)?)?;
            let block_in_tile = append(body, arith::remui(packed_column, four, lowering.location)?)?;

            let row_tile = if partition_rows {
                lowering.cluster_rank.unwrap()
            } else {
                append(body, arith::divui(tile, block_tiles, lowering.location)?)?
            };

            let block_tile = append(body, arith::remui(tile, block_tiles, lowering.location)?)?;
            let row_base = append(body, arith::muli(row_tile, tile_rows, lowering.location)?)?;
            let quarter_base = append(body, arith::muli(quarter, thirty_two, lowering.location)?)?;
            let row = append(body, arith::addi(row_base, quarter_base, lowering.location)?)?;
            let row = append(body, arith::addi(row, row_in_quarter, lowering.location)?)?;
            let column_base = append(body, arith::muli(block_tile, four, lowering.location)?)?;
            let column = append(body, arith::addi(column_base, block_in_tile, lowering.location)?)?;

            let row_bound = lowering.index(body, rows)?;
            let column_bound = lowering.index(body, blocks)?;
            let valid_row = append(
                body,
                arith::cmpi(row, row_bound, arith::IntegerComparisonPredicate::UnsignedLessThan, lowering.location)?,
            )?;

            let valid_column = append(
                body,
                arith::cmpi(
                    column,
                    column_bound,
                    arith::IntegerComparisonPredicate::UnsignedLessThan,
                    lowering.location,
                )?,
            )?;

            let valid = append(body, arith::andi(valid_row, valid_column, lowering.location)?)?;

            let byte = |block: &mut DetachedBlock<'c, 't>, bits| {
                let value = lowering.integer(block, 8, bits)?;
                if wide { lowering.broadcast_vector(block, value, 4) } else { Ok(value) }
            };
            let store = |block: &mut DetachedBlock<'c, 't>, base, index, value| -> Result<(), Error> {
                if wide {
                    block.append_operation(vector::store(
                        vector::StoreArguments {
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
                        vector::LoadArguments {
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
                let index = lowering.row_major_index(&mut present, row, column_bound, column)?;
                store(&mut present, signs.memref(), index, sign)?;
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
                store(body, transport, index, value)
            }
        })?;

        let barrier = self.tmem_issue_barrier(block, barrier_slot)?;

        // Scale tiles are unswizzled, with descriptor version one and a stride of 128 bytes in 16-byte units.
        let descriptor = self.mma_descriptor(block, transport, SCALE_DESCRIPTOR)?;
        self.with_participants(block, Participants::TensorIssuer, |lowering, body| {
            let layout = if partition_rows { ScaleCopy::Partitioned } else { ScaleCopy::Replicated };
            lowering.tmem_copy_scales(body, descriptor, destination.address, rows, blocks, layout)
        })?;

        // The simulator checks the exact byte count of the logical copy. For an immutable parameter with a runtime
        // origin, the first tile represents every complete window of the same shape.
        let selection = source.static_transform.clone().unwrap_or_else(|| {
            debug_assert!(matches!(source.buffer.storage, Storage::Global(_)));
            ArrayReferenceTransform::Slice { axes: vec![(0..rows).into(), (0..blocks).into()] }
        });
        let source = (source.buffer.owner, selection);
        let destination = destination.owner;

        if self.cluster_rank.is_some() {
            let event = SynchronizationEvent::CopyTensorMemoryCluster { token: owner, source, destination };
            self.record_synchronization(Some(0), 0, event)?;
        } else {
            self.tmem_issue_event(SynchronizationEvent::CopyTensorMemory { token: owner, source, destination })?;
        }

        Ok(TmemToken { owner, barrier })
    }

    /// Emits one `tcgen05.cp` for each packed scale tile, or for each pair of tiles with [`ScaleCopy::ColumnHalves`].
    ///
    /// The caller must already have selected the issuing thread. The caller also orders the writes of the source tiles
    /// and commits the copies before allowing any consumer to use the destination. In a cluster, each copy reads the
    /// shared memory of both blocks and writes the tensor memory of both blocks. This function records no
    /// synchronization events.
    ///
    /// # Parameters
    ///
    ///   - `descriptor`: 64-bit descriptor of the first tile, with the fields of [`SCALE_DESCRIPTOR`].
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
        let block_tiles = blocks.div_ceil(4);
        let (local_row_tiles, bytes, shape, multicast) = match layout {
            ScaleCopy::ColumnHalves => {
                (1, 2 * SCALE_TILE_BYTES, nvvm::Tcgen05CpShape::Shape64x128b, nvvm::Tcgen05CpMulticast::Warpx20123)
            }
            ScaleCopy::Replicated | ScaleCopy::Partitioned => (
                if matches!(layout, ScaleCopy::Partitioned) { 1 } else { rows.div_ceil(128) },
                SCALE_TILE_BYTES,
                nvvm::Tcgen05CpShape::Shape32x128b,
                nvvm::Tcgen05CpMulticast::Warpx4,
            ),
        };
        let group = self.mlir_context.nvvm_cta_group_kind_attribute(self.tmem_group())?;
        let shape = self.mlir_context.nvvm_tcgen05_cp_shape_attribute(shape)?;
        let multicast = self.mlir_context.nvvm_tcgen05_cp_multicast_attribute(multicast)?;

        // Keep the full group stride of the allocation, which the matrix instructions also use. A partitioned copy
        // populates the first four columns of each group in both blocks from their respective shared tiles. Descriptor
        // offsets count units of 16 bytes and tensor memory offsets count columns.
        for row_tile in 0..local_row_tiles {
            for block_tile in 0..block_tiles {
                let offset = self.integer(block, 64, ((row_tile * block_tiles + block_tile) * (bytes / 16)) as u64)?;
                let source = append(block, arith::addi(descriptor, offset, self.location)?)?;
                let destination =
                    self.tmem_offset(block, destination, scale_stride(rows) * block_tile + 4 * row_tile)?;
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
    /// The tensor issuer of the first block emits `tcgen05.commit`. In a cluster, the commit signals the barriers of
    /// both blocks. This function records [`SynchronizationEvent::CommitTensorMemory`] at the issuing thread or, in a
    /// cluster, [`SynchronizationEvent::CommitTensorMemoryCluster`] at thread zero of the first block. The emitted code
    /// does not wait, so the kernel can do unrelated work before [`Self::tmem_wait`].
    pub(super) fn tmem_commit(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        token: &TmemToken<'c, 't>,
    ) -> Result<(), Error> {
        self.with_participants(block, Participants::TensorIssuer, |lowering, body| {
            if lowering.cluster_rank.is_some() {
                lowering.commit_collective_product(body, token.barrier, 0b11)
            } else {
                lowering.commit_product(body, token.barrier)
            }
        })?;

        if self.cluster_rank.is_some() {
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
    /// barrier and invalidates it. All threads then join a block barrier. After the emitted code, every thread can load
    /// the destination, the inputs can change and the next issue can reuse the barrier storage. This function records
    /// [`SynchronizationEvent::WaitTensorMemory`] at the waiting thread of every block.
    pub(super) fn tmem_wait(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        token: &TmemToken<'c, 't>,
    ) -> Result<(), Error> {
        let issuer = if self.specialized { Participants::TensorIssuer } else { Participants::FirstThread };
        self.tmem_issue_event(SynchronizationEvent::WaitTensorMemory { token: token.owner })?;
        self.with_participants(block, issuer, |lowering, body| {
            // Each issue initializes its completion barrier again, so it always starts at phase zero.
            let phase = lowering.integer(body, 32, 0)?;
            lowering.await_transfer(body, token.barrier, phase)?;

            // Only this thread waits on the local barrier. Retire it before publishing completion so the same
            // rendezvous also orders reuse of the barrier storage.
            body.append_operation(nvvm::mbarrier_inval(&[token.barrier], &[], &[], false, lowering.location)?)?;
            lowering.tmem_fence(body, nvvm::Tcgen05FenceKind::Before)
        })?;

        self.barrier(block)?;
        self.tmem_fence(block, nvvm::Tcgen05FenceKind::After)
    }

    /// Loads an accumulator into an ordinary `F32` array, one row per computation thread.
    ///
    /// The caller must have waited for the last product or store that wrote `source`. A final block barrier publishes
    /// the output and lets later operations reuse the columns. In a cluster, each block writes only its own 128 rows,
    /// so a shared output also needs [`Self::cluster_gather_rows`]. This function records one
    /// [`SynchronizationEvent::LoadTensorMemory`] per computation thread with the row and columns that it reads.
    ///
    /// # Parameters
    ///
    ///   - `source`: Tensor memory columns to load. Their number must be a multiple of 32.
    ///   - `output`: Array window with contiguous columns that receives the rows.
    ///   - `factors`: Scalars or columns of row factors that multiply each row in order before it is stored.
    pub(super) fn tmem_load(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        source: &Tmem<'c, 't>,
        output: &Reference<'c, 't>,
        factors: &[&Reference<'c, 't>],
    ) -> Result<(), Error> {
        self.record_tmem_load(source)?;
        self.with_participants(block, Participants::Compute, |lowering, body| {
            lowering.tmem_load_rows(body, source, output, factors)
        })?;

        self.barrier(block)
    }

    /// Records the exact row and column interval read by each of the 128 computation threads in every block. Rows count
    /// from the first block and columns count from the start of the allocation.
    fn record_tmem_load(&mut self, source: &Tmem<'c, 't>) -> Result<(), Error> {
        for rank in 0..self.synchronization.len() {
            for thread in 0..128 {
                self.record_synchronization(
                    Some(rank),
                    thread,
                    SynchronizationEvent::LoadTensorMemory {
                        value: source.owner,
                        transform: ArrayReferenceTransform::Slice {
                            axes: vec![
                                ArraySliceAxis::new(rank * 128 + thread as usize, 1, 1),
                                ArraySliceAxis::new(source.first_column, source.columns, 1),
                            ],
                        },
                    },
                )?;
            }
        }

        Ok(())
    }

    /// Emits the body of [`Self::tmem_load`] for one computation thread, which transfers one complete row in groups of
    /// [`LOAD_WIDTH`] columns.
    fn tmem_load_rows(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        source: &Tmem<'c, 't>,
        output: &Reference<'c, 't>,
        factors: &[&Reference<'c, 't>],
    ) -> Result<(), Error> {
        let (row, row_start, base) = self.tmem_row(block, output, source)?;
        let mut scales = Vec::with_capacity(factors.len());
        for factor in factors {
            let index = if factor.shape[0] == 1 {
                factor.offset
            } else {
                let stride = self.index(block, factor.strides[0])?;
                self.row_major_index(block, row, stride, factor.offset)?
            };
            let value = self.load(block, &factor.buffer, index)?;
            scales.push(self.broadcast_vector(block, value, LOAD_WIDTH)?);
        }

        for column in (0..source.columns).step_by(LOAD_WIDTH) {
            let mut values = self.tmem_load_vector(block, base, column, LOAD_WIDTH)?;
            for &scale in &scales {
                values = append(block, arith::mulf(values, scale, self.location)?)?;
            }

            let column = self.index(block, column)?;
            let index = append(block, arith::addi(row_start, column, self.location)?)?;
            block.append_operation(vector::store(
                vector::StoreArguments {
                    value_to_store: values,
                    base: output.buffer.memref(),
                    indices: vec![index],
                    non_temporal: None,
                    alignment: None,
                },
                self.location,
            )?)?;
        }

        // Each `wait::ld` completes only the issuing thread's loads. Order all four warps' reads before the first
        // rendezvous so a later issue or collective release cannot reuse columns while another warp is reading.
        self.tmem_fence(block, nvvm::Tcgen05FenceKind::Before)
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
        let address = self.tmem_address(block, base, start)?;
        let words = self.tmem_words(columns)?;
        let shape = self.mlir_context.nvvm_tcgen05_ld_st_shape_attribute(nvvm::Tcgen05LdStShape::Shape32x32b)?;
        let values =
            append(block, nvvm::tcgen05_ld(&[address], &[words], &[("shape", shape.as_ref())], false, self.location)?)?;
        self.tmem_complete(block, nvvm::Tcgen05WaitKind::Load)?;

        let dimensions = [VectorTypeDimension::Fixed(columns)];
        let floats = self.mlir_context.vector_type(self.mlir_context.float32_type(), &dimensions, self.location)?;
        append(block, arith::bitcast(values, floats, self.location)?)
    }

    /// Stores an array in tensor memory, one row per computation thread.
    ///
    /// Each 32-bit column receives two `F16` or `BF16` elements of a matrix input or one `F32` element of an
    /// accumulator. Every computation thread waits for its own stores. The caller must still publish them with a block
    /// barrier before another warp can use the allocation. The barrier inside the next product issue is sufficient.
    /// This function records [`SynchronizationEvent::StoreTensorMemory`] for every thread.
    pub(super) fn tmem_store(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        source: &Reference<'c, 't>,
        destination: &Tmem<'c, 't>,
    ) -> Result<(), Error> {
        self.record_copy_read(source)?;
        self.record_uniform_synchronization(SynchronizationEvent::StoreTensorMemory { value: destination.owner })?;

        self.with_participants(block, Participants::Compute, |lowering, body| {
            lowering.tmem_store_rows(body, source, destination)
        })
    }

    /// Emits the body of [`Self::tmem_store`] for one computation thread, which writes one complete row in groups of
    /// [`STORE_WIDTH`] columns before the block publishes the new contents.
    fn tmem_store_rows(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        source: &Reference<'c, 't>,
        destination: &Tmem<'c, 't>,
    ) -> Result<(), Error> {
        let data_type = source.buffer.r#type.data_type();
        let elements_per_column = if data_type == DataType::F32 { 1 } else { 2 };
        let width = STORE_WIDTH * elements_per_column;
        let element = element_type(self.mlir_context, data_type)?;
        let values = self.mlir_context.vector_type(element, &[VectorTypeDimension::Fixed(width)], self.location)?;
        let words = self.tmem_words(STORE_WIDTH)?;
        let (_, row_start, base) = self.tmem_row(block, source, destination)?;

        // Order the overwrite after earlier readers. The smallest packed input uses only half of its allocation.
        self.tmem_fence(block, nvvm::Tcgen05FenceKind::After)?;
        for start in (0..source.shape[1]).step_by(width) {
            let offset = self.index(block, start)?;
            let index = append(block, arith::addi(row_start, offset, self.location)?)?;
            let source = append(
                block,
                vector::load(
                    vector::LoadArguments {
                        base: source.buffer.memref(),
                        indices: vec![index],
                        result_type: values.as_ref(),
                        non_temporal: None,
                        alignment: None,
                    },
                    self.location,
                )?,
            )?;
            let bits = append(
                block,
                vector::bit_cast(vector::BitCastArguments { source, result_type: words }, self.location)?,
            )?;
            self.tmem_store_vector(block, base, start / elements_per_column, bits)?;
        }

        // The wait covers all disjoint stores by this thread. Publish them before any warp can use the tile.
        self.tmem_complete(block, nvvm::Tcgen05WaitKind::Store)?;
        self.tmem_fence(block, nvvm::Tcgen05FenceKind::Before)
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
        let shape = self.mlir_context.nvvm_tcgen05_ld_st_shape_attribute(nvvm::Tcgen05LdStShape::Shape32x32b)?;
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
                let factors = append(
                    body,
                    vector::load(
                        vector::LoadArguments {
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
            lowering.tmem_fence(body, nvvm::Tcgen05FenceKind::After)?;
            lowering.store_outputs(body, lane, None, outputs, &[], values)?;
            lowering.tmem_fence(body, nvvm::Tcgen05FenceKind::Before)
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
        write: impl FnOnce(&Self, &mut DetachedBlock<'c, 't>, KernelValue<'c, 't>) -> Result<(), Error>,
    ) -> Result<(), Error> {
        self.record_uniform_synchronization(SynchronizationEvent::StoreTensorMemory { value: sum.owner })?;
        self.with_participants(block, Participants::Compute, |lowering, body| {
            let lane = lowering.tmem_row_base(body, sum)?;
            lowering.tmem_fence(body, nvvm::Tcgen05FenceKind::After)?;
            write(lowering, body, lane)?;
            lowering.tmem_complete(body, nvvm::Tcgen05WaitKind::Store)?;
            lowering.tmem_fence(body, nvvm::Tcgen05FenceKind::Before)
        })?;
        self.barrier(block)
    }

    /// Emits `tcgen05.wait`, which completes the outstanding tensor memory loads or stores of the calling thread. Other
    /// threads still need a tensor memory fence and a barrier before they can rely on the result.
    pub(super) fn tmem_complete(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        kind: nvvm::Tcgen05WaitKind,
    ) -> Result<(), Error> {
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
        let source = if data_type == DataType::F32 {
            floats
        } else {
            let element = element_type(self.mlir_context, data_type)?;
            let dimensions = [VectorTypeDimension::Fixed(2 * columns)];
            let packed = self.mlir_context.vector_type(element, &dimensions, self.location)?;
            append(block, arith::truncf(floats, packed, self.location)?)?
        };
        let result_type = self.tmem_words(columns)?;
        append(block, vector::bit_cast(vector::BitCastArguments { source, result_type }, self.location)?)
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
        let bytes = ArrayAddressing::element_byte_width_for_data_type(source.buffer.r#type.data_type());
        let pointer = self.element_pointer(block, source.buffer.memref(), index, bytes, 1)?;
        append(block, llvm::load(pointer, self.tmem_words(columns)?, Some(16), false, self.location)?)
    }

    /// Writes packed 32-bit words to global memory, starting at element `index` of the output allocation. The caller
    /// must have proven that this element is 16-byte aligned.
    pub(super) fn store_global_vector(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        destination: &Reference<'c, 't>,
        index: KernelValue<'c, 't>,
        values: KernelValue<'c, 't>,
    ) -> Result<(), Error> {
        let bytes = ArrayAddressing::element_byte_width_for_data_type(destination.buffer.r#type.data_type());
        let pointer = self.element_pointer(block, destination.buffer.memref(), index, bytes, 1)?;
        block.append_operation(llvm::store(values, pointer, Some(16), false, self.location)?)?;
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

    /// Releases a complete allocation after every thread has completed its tensor memory loads.
    ///
    /// The caller must have waited for every product and scale copy that uses the allocation. A block barrier joins the
    /// last readers before warp zero emits `tcgen05.dealloc`. This function records one
    /// [`SynchronizationEvent::ReleaseTensorMemory`] for each of the 32 threads of warp zero in every block.
    pub(super) fn tmem_release(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        value: &Tmem<'c, 't>,
    ) -> Result<(), Error> {
        self.barrier(block)?;
        for thread in 0..32 {
            self.record_synchronization(
                None,
                thread,
                SynchronizationEvent::ReleaseTensorMemory { value: value.owner },
            )?;
        }
        self.tmem_deallocate(block, value.address, value.columns)
    }

    /// Releases the single allocation of a pipeline, which [`Self::tmem_allocate_columns`] created. A block barrier
    /// waits for the final readers first. This function records no release event.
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

    /// Emits `tcgen05.dealloc` in warp zero of each block. The following block barrier orders the release before the
    /// next allocation.
    fn tmem_deallocate(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        address: KernelValue<'c, 't>,
        columns: usize,
    ) -> Result<(), Error> {
        self.with_participants(block, Participants::FirstWarp, |lowering, body| {
            let columns = lowering.integer(body, 32, columns as u64)?;
            body.append_operation(nvvm::tcgen05_dealloc(
                &[address, columns],
                &[],
                &[("group", lowering.mlir_context.nvvm_cta_group_kind_attribute(lowering.tmem_group())?.as_ref())],
                false,
                lowering.location,
            )?)?;
            Ok(())
        })?;
        self.barrier(block)
    }

    /// Relinquishes the allocation permit of the block after its final logical grid iteration and all releases.
    ///
    /// Warp zero emits `tcgen05.relinquish_alloc_permit`. The block cannot allocate tensor memory afterward.
    pub(super) fn tmem_relinquish(&mut self, block: &mut DetachedBlock<'c, 't>) -> Result<(), Error> {
        self.with_participants(block, Participants::FirstWarp, |lowering, body| {
            body.append_operation(nvvm::tcgen05_relinquish_alloc_permit(
                &[],
                &[],
                &[("group", lowering.mlir_context.nvvm_cta_group_kind_attribute(lowering.tmem_group())?.as_ref())],
                false,
                lowering.location,
            )?)?;
            Ok(())
        })?;
        self.barrier(block)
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
    /// The computation threads divide the elements among themselves and write them in the 32-byte swizzled layout of
    /// the module documentation. In a cluster, each block packs its half of the major axis. The caller must publish the
    /// stores with a proxy fence and a block barrier before a product can read them. This function records only the
    /// reads of a source that an asynchronous copy filled.
    ///
    /// # Parameters
    ///
    ///   - `window`: Rank-2 source matrix.
    ///   - `transport`: Shared buffer that receives the packed elements.
    ///   - `major_axis`: Axis of `window` that corresponds to output rows (for the left-hand side input) or output
    ///     columns (for the right-hand side input). The other axis is the contraction.
    ///   - `element_bytes`: Number of bytes per element, either one or two.
    ///   - `signs`: Scale signs to fold into packed `NVFP4` elements, as one byte per scale.
    pub(super) fn tmem_pack(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        window: &Reference<'c, 't>,
        transport: KernelValue<'c, 't>,
        major_axis: usize,
        element_bytes: usize,
        signs: Option<&Buffer<'c, 't>>,
    ) -> Result<(), Error> {
        // Check a prefetched snapshot at its first packing load. The issue barrier comes too late to publish it.
        self.record_copy_read(window)?;

        let source = &window.buffer;

        // A transposed tile already stores the contracting dimension contiguously. Pack it like the left-hand side
        // input.
        let contraction_minor = major_axis == 0 || window.strides[1] != 1;
        let contraction = window.shape[1 - major_axis];
        let local_major = window.shape[major_axis] / if self.cluster_rank.is_some() { 2 } else { 1 };
        let local_columns = if contraction_minor { contraction } else { local_major };

        // The swizzle preserves each 16-byte sector. Contiguous `MXFP8` rows can move a whole sector at a time. An
        // `NVFP4` block shares one sign across half a sector. Whole input windows preserve both alignments.
        let vector_width = if element_bytes == 1 {
            let width = if signs.is_some() { 8 } else { 16 };
            if window.strides[1 - major_axis] == 1 && window.strides[major_axis].is_multiple_of(width) {
                width
            } else {
                1
            }
        } else if contraction_minor {
            8
        } else {
            4
        };

        let alignment = (element_bytes == 1 && vector_width > 1).then(|| {
            self.mlir_context
                .integer_attribute(self.mlir_context.signless_integer_type(64), vector_width as i64)
        });

        self.distributed(block, local_major * contraction / vector_width, |lowering, body, index| {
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
            let swizzled = lowering.mma_swizzled_index(body, major, reduction, contraction, element_bytes)?;

            let source_major = if let Some(rank) = lowering.cluster_rank {
                let extent = lowering.index(body, local_major)?;
                let offset = append(body, arith::muli(rank, extent, lowering.location)?)?;
                append(body, arith::addi(major, offset, lowering.location)?)?
            } else {
                major
            };

            let (source_row, source_column) =
                if major_axis == 0 { (source_major, reduction) } else { (reduction, source_major) };
            let source_index = lowering.tmem_source_index(body, window, source_row, source_column)?;

            // XOR the scale sign into both `E2M1` nibbles of each byte, including signed zeros.
            let apply_sign = |body: &mut DetachedBlock<'c, 't>, value| {
                let Some(signs) = signs else { return Ok(value) };
                let block_bytes = lowering.index(body, 8)?;
                let scale_column = append(body, arith::divui(source_column, block_bytes, lowering.location)?)?;
                let scale_columns = lowering.index(body, contraction / 8)?;
                let scale_index = lowering.row_major_index(body, source_row, scale_columns, scale_column)?;
                let sign = lowering.load(body, signs, scale_index)?;
                let shift = lowering.integer(body, 8, 4)?;
                let low_sign = append(body, arith::shrui(sign, shift, lowering.location)?)?;
                let mask = append(body, arith::ori(sign, low_sign, lowering.location)?)?;
                let mask = if vector_width > 1 { lowering.broadcast_vector(body, mask, vector_width)? } else { mask };
                append(body, arith::xori(value, mask, lowering.location)?)
            };

            if vector_width > 1 {
                let element = element_type(lowering.mlir_context, source.r#type.data_type())?;
                let vector = lowering.mlir_context.vector_type(
                    element,
                    &[VectorTypeDimension::Fixed(vector_width)],
                    lowering.location,
                )?;

                let values = append(
                    body,
                    vector::load(
                        vector::LoadArguments {
                            base: source.memref(),
                            indices: vec![source_index],
                            result_type: vector.as_ref(),
                            non_temporal: None,
                            alignment,
                        },
                        lowering.location,
                    )?,
                )?;
                let values = apply_sign(body, values)?;

                if !contraction_minor {
                    for element_index in 0..vector_width {
                        let offset = lowering.integer(body, 32, element_index as u64)?;
                        let value = append(body, llvm::extract_element(values, offset, element, lowering.location)?)?;
                        let index = if element_index == 0 {
                            swizzled
                        } else {
                            let offset = lowering.index(body, element_index)?;
                            let major = append(body, arith::addi(major, offset, lowering.location)?)?;
                            lowering.mma_swizzled_index(body, major, reduction, contraction, element_bytes)?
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

                    return Ok(());
                }

                body.append_operation(vector::store(
                    vector::StoreArguments {
                        value_to_store: values,
                        base: transport,
                        indices: vec![swizzled],
                        non_temporal: None,
                        alignment,
                    },
                    lowering.location,
                )?)?;

                return Ok(());
            }

            let value = lowering.load(body, source, source_index)?;
            let value = apply_sign(body, value)?;
            body.append_operation(memref::store(value, transport, &[swizzled], false, None, lowering.location)?)?;

            Ok(())
        })
    }

    /// Copies the peer block's 128 rows of a shared result so that each block holds the full matrix of 256 rows.
    ///
    /// The caller must first publish every slice of the 128 contiguous rows of both blocks with a block barrier and a
    /// cluster barrier. Each thread reads one row from the shared memory of the peer, and a final barrier publishes the
    /// copies. This function records one [`SynchronizationEvent::DistributedCopy`] per thread. It does nothing in a
    /// single block or if the buffer is not in shared memory.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Invalid`] if the buffer does not have 256 rows or the blocks do not have 128 threads each.
    pub(super) fn cluster_gather_rows(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        buffer: &Buffer<'c, 't>,
    ) -> Result<(), Error> {
        let Some(rank) = self.cluster_rank else { return Ok(()) };
        if !matches!(buffer.storage, Storage::Shared(_)) {
            return Ok(());
        }

        let rows_per_cta = 128;
        let dimensions = shape(&buffer.r#type)?;
        let participants = self.synchronization[0].participants().get();
        if dimensions.len() != 2 || dimensions[0] != 2 * rows_per_cta || rows_per_cta != participants as usize {
            return Err(Error::Invalid {
                message: "cluster row replication requires one shared row per declared thread in each CTA".to_owned(),
            });
        }

        let columns = dimensions[1];
        for cta_index in 0..2 {
            for thread in 0..participants {
                let row = (1 - cta_index) * rows_per_cta + thread as usize;
                let transform = ArrayReferenceTransform::Slice {
                    axes: vec![ArraySliceAxis::new(row, 1, 1), ArraySliceAxis::new(0, columns, 1)],
                };
                self.record_synchronization(
                    Some(cta_index),
                    thread,
                    SynchronizationEvent::DistributedCopy {
                        source_block: (1 - cta_index) as u32,
                        source: (buffer.owner, transform.clone()),
                        destination: (buffer.owner, transform),
                    },
                )?;
            }
        }

        let one = self.index(block, 1)?;
        let peer = append(block, arith::subi(one, rank, self.location)?)?;
        let peer_rank =
            append(block, arith::index_castui(peer, self.mlir_context.signless_integer_type(32), self.location)?)?;
        let row_count = self.index(block, rows_per_cta)?;
        let row_start = append(block, arith::muli(peer, row_count, self.location)?)?;
        let row_width = self.index(block, columns)?;

        let bytes = ArrayAddressing::new(buffer.r#type.clone())?.element_byte_width();
        let element_bytes = self.index(block, bytes)?;
        let base = append(block, memref::extract_aligned_pointer_as_index(buffer.memref(), self.location)?)?;

        self.distributed(block, rows_per_cta, |lowering, body, row| {
            let row = append(body, arith::addi(row_start, row, lowering.location)?)?;
            let row_offset = append(body, arith::muli(row, row_width, lowering.location)?)?;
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
            body.append_operation(scf::r#for(zero, row_width, one, &[], false, copy.try_into()?, lowering.location)?)?;

            Ok(())
        })?;

        self.barrier(block)
    }

    /// Publishes the packed inputs and returns a pointer to the completion barrier that tracks this issue.
    ///
    /// Thread zero of each block initializes the barrier in `slot` for one arrival. Every thread must participate
    /// because the function ends with a block barrier and a tensor memory fence. The issuer can read all packed inputs
    /// afterward.
    fn tmem_issue_barrier(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        slot: KernelValue<'c, 't>,
    ) -> Result<KernelValue<'c, 't>, Error> {
        // Initialization fences shared stores into the asynchronous proxy before the block barrier and the cluster
        // barrier. A separate tensor memory fence orders the next asynchronous write after loads by other warps, even
        // when a scale copy targets columns recycled from a previous accumulator.
        let barrier = self.shared_pointer(block, slot)?;
        self.initialize_barrier(block, barrier)?;
        self.tmem_fence(block, nvvm::Tcgen05FenceKind::After)?;
        Ok(barrier)
    }

    /// Emits `tcgen05.fence`, which orders asynchronous tensor memory operations across a thread synchronization point.
    ///
    /// [`nvvm::Tcgen05FenceKind::Before`] goes between earlier tensor memory operations and the barrier that publishes
    /// them. [`nvvm::Tcgen05FenceKind::After`] goes between a barrier and the tensor memory operations that depend on
    /// it. The fence does not wait for completion and does not cover ordinary shared memory accesses.
    pub(super) fn tmem_fence(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        kind: nvvm::Tcgen05FenceKind,
    ) -> Result<(), Error> {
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
    fn tmem_group(&self) -> nvvm::CtaGroupKind {
        if self.cluster_rank.is_some() { nvvm::CtaGroupKind::Cta2 } else { nvvm::CtaGroupKind::Cta1 }
    }

    /// Records an operation of the tensor issuer in each participating block, i.e., thread 128 of a block with 192
    /// threads and thread zero otherwise.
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
    ) -> Result<KernelValue<'c, 't>, Error> {
        self.mma_descriptor(block, value, matrix_descriptor(row_bytes))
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

    /// Returns the logical row of the calling thread, the index of the first element of that row in `array` and the
    /// 32-bit tensor memory address shared by its warp. In a cluster, the rows of the second block start at 128.
    fn tmem_row(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        array: &Reference<'c, 't>,
        tensor: &Tmem<'c, 't>,
    ) -> Result<(KernelValue<'c, 't>, KernelValue<'c, 't>, KernelValue<'c, 't>), Error> {
        let width = self.index(block, array.strides[0])?;
        let row = if let Some(rank) = self.cluster_rank {
            let rows = self.index(block, 128)?;
            let offset = append(block, arith::muli(rank, rows, self.location)?)?;
            append(block, arith::addi(self.thread, offset, self.location)?)?
        } else {
            self.thread
        };
        let row_start = append(block, arith::muli(row, width, self.location)?)?;
        let row_start = append(block, arith::addi(array.offset, row_start, self.location)?)?;

        Ok((row, row_start, self.tmem_row_base(block, tensor)?))
    }

    /// Returns the 32-bit address of the first column of `tensor` in the rows owned by the calling warp.
    fn tmem_row_base(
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

/// Returns the number of tensor memory columns between consecutive groups of four scale blocks. A group occupies four
/// columns for each started interval of 128 rows.
fn scale_stride(rows: usize) -> usize {
    4 * rows.div_ceil(128)
}

/// Returns the buffer owner and the static selection that a product reads from a matrix input, for synchronization
/// events.
///
/// With `rank`, the selection covers only the half of `major_axis` that the block with that cluster rank supplies.
/// Without it, the selection covers the whole window. Only complete windows into immutable global parameters can have a
/// runtime origin. Reserving the contiguous root covers every such origin without enumerating grid points.
fn operand_slice(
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

    use ryft_core::DataType::{BF16, F8E4M3FN, F8E5M2};
    use ryft_core::{
        Add, AddOperation, Array, ArrayElement, ArrayIrType, ArrayIrValue, ArrayOperation, AtomId, Compare,
        Context as CoreContext, MulOperation, ProgramError, ProjectedValue, ReferenceRead, ReferenceWrite, RegionId,
        StagingContext, Tracer as CoreTracer, Transpose, ValueProjection, bf16, f16,
    };
    use ryft_kernels::KernelOperation::Extension;
    use ryft_kernels::{
        BoundaryPolicy, Grid, GridAxis, KernelCallOperation, KernelContextExtension, KernelDefinition, KernelOperation,
        KernelParameterAccess, KernelSchedule, MappingExpression, ParameterWindow,
    };
    use ryft_macros::kernel;
    use ryft_mlir::{BlockArgumentRef, Context, Operation};

    use crate::kernels::gpu::authoring::{tmem_matmul, tmem_matmul_sum, tmem_scaled_matmul, with_tmem_accumulator};
    use crate::kernels::gpu::lowering::tests::{
        assert_serializes, deserialize, integer_constant, is_shared, lowering, producer,
    };
    use crate::kernels::gpu::lowering::{Plan, SharedMemory, module, serialize};
    use crate::kernels::gpu::operations::GpuOperation;
    use crate::kernels::gpu::operations::GpuOperation::Tmem;
    use crate::kernels::gpu::synchronization::{CtaSynchronization, SynchronizationError};
    use crate::kernels::gpu::tests::{named_operations, operations};
    use crate::kernels::gpu::tmem::TmemOperation;
    use crate::kernels::gpu::{Compiler, Mma, Options};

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

    /// Reuses the first operand pair after a different product to exercise consecutive prefetches.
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

    /// Traces two native contraction groups and both scale copies. A collective packed product maps a second
    /// pair of input tiles to expose non-zero origins for both the ordinary left input and the transposed right input.
    fn scaled_product(rows: usize, packed: bool, post_scale: bool) -> KernelDefinition<GpuOperation> {
        let blocks = if packed { 8 } else { 2 };
        let scale_type = if packed { DataType::F8E4M3FN } else { DataType::F8E8M0FNU };
        let types = [
            ArrayType::new_static(if packed { DataType::U8 } else { DataType::F8E4M3FN }, [rows, 64]),
            if packed {
                ArrayType::new_static(DataType::U8, [32, 64])
            } else {
                ArrayType::new_static(DataType::F8E4M3FN, [64, 32])
            },
            ArrayType::new_static(scale_type, [rows, blocks]),
            ArrayType::new_static(scale_type, [32, blocks]),
            ArrayType::new_static(DataType::F32, [rows, 32]),
        ];

        // In the packed collective case, advance both inputs by row. The right input is already transposed.
        let mapped = packed && rows == 256;
        let grid = if mapped { Grid::new(vec![GridAxis::parallel(2usize)]).unwrap() } else { Grid::empty() };
        let parameters = types
            .into_iter()
            .enumerate()
            .map(|(index, r#type)| {
                let access =
                    if index == 4 { KernelParameterAccess::WriteOnly } else { KernelParameterAccess::ReadOnly };
                if mapped && matches!(index, 0 | 1 | 4) {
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
            let left = references[0].read()?;
            let right = references[1].read()?;

            let mut scales = Vec::new();
            for (index, rows) in [(2, rows as u16), (3, 32)] {
                let source = references[index].read()?;
                let allocate = TmemOperation::AllocateScales { rows, blocks: blocks as u16, data_type: scale_type };
                let destination = context.bind(Extension(Tmem(allocate)), vec![], &[])?.remove(0);
                let token =
                    context.bind(Extension(Tmem(TmemOperation::CopyScales)), vec![], &[source, destination.clone()])?;
                context.bind(Extension(Tmem(TmemOperation::Commit)), vec![], &token)?;
                context.bind(Extension(Tmem(TmemOperation::Wait)), vec![], &token)?;
                scales.push(destination);
            }

            let allocate = TmemOperation::Allocate { rows: rows as u16, columns: 32 };
            let destination = context.bind(Extension(Tmem(allocate)), vec![], &[])?.remove(0);
            let mma = if packed {
                TmemOperation::MmaNvfp4 { accumulate: false }
            } else {
                TmemOperation::MmaBlockScaled { accumulate: false }
            };
            let inputs = [left, right, scales[0].clone(), scales[1].clone(), destination.clone()];
            let token = context.bind(Extension(Tmem(mma)), vec![], &inputs)?;
            context.bind(Extension(Tmem(TmemOperation::Commit)), vec![], &token)?;
            context.bind(Extension(Tmem(TmemOperation::Wait)), vec![], &token)?;

            let result = context
                .bind(Extension(Tmem(TmemOperation::Load)), vec![], std::slice::from_ref(&destination))?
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

            for reference in scales.into_iter().chain([destination]) {
                context.bind(Extension(Tmem(TmemOperation::Release)), vec![], &[reference])?;
            }
            Ok(())
        })
        .unwrap()
    }

    #[test]
    fn test_admit() {
        for (major, minor) in [(10, 0), (10, 1), (11, 0)] {
            admit(&Target::new(major, minor).unwrap().with_threads_per_block(128).unwrap()).unwrap();
        }
        for (major, minor) in [(9, 0), (10, 3), (12, 0), (12, 1)] {
            assert!(matches!(
                admit(&Target::new(major, minor).unwrap().with_threads_per_block(128).unwrap()),
                Err(Error::Unsupported { operation: "mosaic_gpu.tmem", reason })
                    if reason == "`tcgen05` requires compute capability 10.0, 10.1, or 11.0 in the pinned compiler",
            ));
        }
        let specialized = Target::new(10, 0).unwrap().with_threads_per_block(192).unwrap();
        admit(&specialized).unwrap();
        for target in [Target::new(10, 0).unwrap(), specialized.with_blocks_per_cluster(2).unwrap()] {
            assert!(matches!(
            admit(&target),
            Err(Error::Unsupported { operation: "mosaic_gpu.tmem", reason })
                if reason == "`tcgen05` requires 128 threads per block or 192 threads in a single-block cluster",
            ));
        }
    }

    #[test]
    fn test_requirements() {
        let inputs = [ArrayType::new_static(DataType::F16, [128, 16]), ArrayType::new_static(DataType::F16, [16, 32])];
        assert_eq!(
            requirements(inputs).unwrap(),
            [ArrayType::new_static(DataType::F16, [2048]), ArrayType::new_static(DataType::F16, [512])],
        );

        let collective =
            [ArrayType::new_static(DataType::F16, [256, 16]), ArrayType::new_static(DataType::F16, [16, 32])];
        assert_eq!(
            requirements(collective).unwrap(),
            [ArrayType::new_static(DataType::F16, [2048]), ArrayType::new_static(DataType::F16, [256])],
        );

        let overflow =
            [ArrayType::new_static(DataType::BF16, [128, 16_384]), ArrayType::new_static(DataType::BF16, [16_384, 32])];
        assert!(matches!(
            requirements(overflow),
            Err(Error::Unsupported { operation: "mosaic_gpu.tmem", reason })
                if reason == "`tcgen05` shared memory stride exceeds the descriptor encoding",
        ));
    }

    #[test]
    fn test_scale_columns() {
        assert_eq!(scale_columns(128, 1).unwrap(), 32);
        assert_eq!(scale_columns(256, 17).unwrap(), 64);
        assert_eq!(scale_columns(256, 128).unwrap(), 256);
        assert!(matches!(
            scale_columns(31, 4),
            Err(Error::Unsupported { operation: "mosaic_gpu.tmem", reason })
                if reason == "scale storage requires rows divisible by 32 in [32, 256] and blocks in [1, 128]",
        ));
    }

    #[test]
    fn test_scale_requirements() {
        assert_eq!(
            scale_requirements(&ArrayType::new_static(DataType::F8E8M0FNU, [32, 1]), false).unwrap(),
            ArrayType::new_static(DataType::U8, [512]),
        );

        // Even identically shaped scales need different transports for the two operands of a collective product.
        let scales = ArrayType::new_static(DataType::F8E8M0FNU, [256, 5]);
        assert_eq!(scale_requirements(&scales, true).unwrap(), ArrayType::new_static(DataType::U8, [1024]));
        assert_eq!(scale_requirements(&scales, false).unwrap(), ArrayType::new_static(DataType::U8, [2048]));

        for invalid in [ArrayType::new_static(DataType::F8E8M0FNU, [32]), ArrayType::new_static(DataType::U8, [32, 1])]
        {
            assert!(matches!(
                scale_requirements(&invalid, false),
                Err(Error::Unsupported { operation: "mosaic_gpu.tmem", reason })
                    if reason == "scale transport requires a rank-2 `f8e8m0fnu` or `f8e4m3fn` array",
            ));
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
        let target = Target::new(10, 0).unwrap().with_threads_per_block(128).unwrap();
        let module = Compiler
            .module(&mlir_context, &kernel, &target, &Options::default(), &KernelSchedule::default())
            .unwrap();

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
                Extension(Tmem(operation)) => Some((id, *operation)),
                _ => None,
            })
            .collect::<Vec<_>>();
        let region = operations[0].0.region();
        assert_ne!(region, definition.body().entry_region_ref().id());
        assert!(operations.iter().all(|(id, _)| id.region() == region));
        assert_eq!(
            operations.iter().map(|(_, operation)| *operation).collect::<Vec<_>>(),
            vec![
                TmemOperation::Allocate { rows: 128, columns: 32 },
                TmemOperation::Mma { accumulate: false },
                TmemOperation::Commit,
                TmemOperation::Wait,
                TmemOperation::Load,
                TmemOperation::Release,
            ],
        );

        let mlir_context = Context::new();
        let target = Target::new(10, 0).unwrap().with_threads_per_block(128).unwrap();
        let Err(Error::Instruction { location, source }) =
            Compiler.module(&mlir_context, &verified, &target, &Options::default(), &KernelSchedule::default())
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
            let target = Target::new(major, minor)
                .unwrap()
                .with_threads_per_block(128)
                .unwrap()
                .with_blocks_per_cluster((rows / 128) as u32)
                .unwrap();

            let module = Compiler
                .module(&mlir_context, &verified, &target, &Options::default(), &KernelSchedule::default())
                .unwrap();

            let mut sequence = Vec::new();
            let mut products = Vec::new();
            for operation in operations(&module) {
                let name = operation.name().as_str().unwrap().to_owned();
                match name.as_str() {
                    "llvm.call_intrinsic" => {
                        // Operand four selects whether this issue adds the prior accumulator contents.
                        let enabled = integer_constant(operation.operand_value(4).unwrap());
                        products.push((operation.operand_value(0).unwrap(), enabled != 0));
                        sequence.push(name);
                    }
                    "nvvm.tcgen05.ld"
                    | "nvvm.tcgen05.alloc"
                    | "nvvm.tcgen05.commit"
                    | "nvvm.mbarrier.try_wait.parity"
                    | "nvvm.tcgen05.dealloc"
                    | "nvvm.tcgen05.relinquish_alloc_permit" => sequence.push(name),
                    _ => {}
                }
            }

            assert_eq!(
                sequence,
                [
                    "nvvm.tcgen05.alloc",
                    "llvm.call_intrinsic",
                    "nvvm.tcgen05.commit",
                    "nvvm.mbarrier.try_wait.parity",
                    "llvm.call_intrinsic",
                    "nvvm.tcgen05.commit",
                    "nvvm.mbarrier.try_wait.parity",
                    "nvvm.tcgen05.ld",
                    "nvvm.tcgen05.dealloc",
                    "nvvm.tcgen05.relinquish_alloc_permit",
                ],
            );
            let destination = products[0].0;
            assert_eq!(products, [(destination, false), (destination, true)]);
            assert_serializes(&module);
        }
    }

    #[test]
    fn test_lowering_tmem_mma_from_tmem() {
        let mlir_context = Context::new();
        for (data_type, rows, columns) in [(DataType::BF16, 128, 32), (DataType::F16, 256, 64)] {
            let output = ArrayType::new_static(DataType::F32, [rows, 32]);
            let inputs = [
                ArrayType::new_static(data_type, [rows, columns]),
                ArrayType::new_static(data_type, [columns, 32]),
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
                let allocation = TmemOperation::Allocate { rows: rows as u16, columns: 32 };
                let operand = context.bind(Extension(Tmem(input)), vec![], &[])?.remove(0);
                let accumulator = context.bind(Extension(Tmem(allocation)), vec![], &[])?.remove(0);
                context.bind(Extension(Tmem(TmemOperation::Store)), vec![], &[left.read()?, operand.clone()])?;
                context.bind(Extension(Tmem(TmemOperation::Store)), vec![], &[initial.read()?, accumulator.clone()])?;

                let state = vec![context.scalar::<i64>(0)?, limit.read()?, operand, right.clone(), accumulator];
                let results = context.while_loop(
                    4,
                    None,
                    state,
                    |_, state| state[0].less_than(&state[1]),
                    |body, mut state| {
                        let product = TmemOperation::MmaFromTmem { accumulate: true };
                        let inputs = [state[2].clone(), state[3].read()?, state[4].clone()];
                        let token = body.bind(Extension(Tmem(product)), vec![], &inputs)?;
                        body.bind(Extension(Tmem(TmemOperation::Commit)), vec![], &token)?;
                        body.bind(Extension(Tmem(TmemOperation::Wait)), vec![], &token)?;
                        state[0] = state[0].add(&body.scalar::<i64>(1)?)?;
                        Ok(state)
                    },
                )?;

                let result = context.bind(Extension(Tmem(TmemOperation::Load)), vec![], &results[4..5])?;
                output.write(&result[0])?;
                context.bind(Extension(Tmem(TmemOperation::Release)), vec![], &results[4..5])?;
                context.bind(Extension(Tmem(TmemOperation::Release)), vec![], &results[2..3])?;
                Ok(())
            })
            .unwrap();
            let kernel = definition.verify().unwrap();
            let target = Target::new(10, 0)
                .unwrap()
                .with_threads_per_block(128)
                .unwrap()
                .with_blocks_per_cluster((rows / 128) as u32)
                .unwrap();
            let options = Options::default();
            let schedule = KernelSchedule::default();

            // Only the right input needs a shared transport. Both addresses survive even a zero-trip loop.
            let plan = Plan::new(&kernel, &target, &options, &schedule).unwrap();
            assert_eq!(plan.instruction_scratch.len(), 1);
            assert_eq!(plan.instruction_scratch[0].1, [ArrayType::new_static(data_type, [columns * 32 * 128 / rows])]);
            let module = Compiler.module(&mlir_context, &kernel, &target, &options, &schedule).unwrap();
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
                            .cast::<nvvm::Tcgen05WaitKindAttributeRef>()
                            .unwrap();
                        sequence.push(match kind.value().unwrap() {
                            nvvm::Tcgen05WaitKind::Load => "wait::ld",
                            nvvm::Tcgen05WaitKind::Store => "wait::st",
                        });
                    }
                    "scf.while" => sequence.push("loop"),
                    "llvm.call_intrinsic" => {
                        let guard = operation.parent_operation().unwrap().unwrap();
                        assert_eq!(guard.parent_operation().unwrap().unwrap().name().as_str(), Ok("scf.while"));
                        assert_eq!(
                            operation.string_attribute("intrin").unwrap().string().as_str(),
                            Ok("llvm.nvvm.tcgen05.mma.tensor"),
                        );
                        assert_ne!(integer_constant(operation.operand_value(4).unwrap()), 0);
                        sequence.push("mma");
                    }
                    "nvvm.tcgen05.commit" => sequence.push("commit"),
                    "nvvm.mbarrier.try_wait.parity" => sequence.push("complete"),
                    "nvvm.tcgen05.ld" => sequence.push("load"),
                    "nvvm.tcgen05.dealloc" => {
                        let guard = operation.parent_operation().unwrap().unwrap();
                        assert_eq!(guard.parent_operation().unwrap().unwrap().name().as_str(), Ok("gpu.launch"));
                        sequence.push("release");
                    }
                    _ => {}
                }
            }
            let mut expected = vec!["allocate", "allocate"];
            expected.extend(vec!["store"; columns / 32]);
            expected.extend(["wait::st", "store", "store", "wait::st", "loop"]);
            expected.extend(vec!["mma"; columns / 16]);
            expected.extend(["commit", "complete", "load", "wait::ld", "release", "release"]);
            assert_eq!(sequence, expected);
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
        let target = Target::new(10, 0).unwrap().with_threads_per_block(128).unwrap();
        let options = Options::default();
        let schedule = KernelSchedule::new().with_buffering_depth(NonZeroUsize::new(2).unwrap());

        // One pair of swizzled operands, two alternating input pairs and a single reinitialized barrier.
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
                ["pack", "pack", "barrier", "issue", "commit", "copy", "copy", "drain", "wait", "barrier"].repeat(4);
            expected.extend(["pack", "pack", "barrier", "issue", "commit", "wait", "barrier"]);
            assert_eq!(sequence, expected);
            assert_serializes(&module);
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
        let target = Target::new(10, 0).unwrap().with_threads_per_block(128).unwrap();
        let options = Options::default();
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
        let target = Target::new(10, 0).unwrap().with_threads_per_block(128).unwrap();
        let options = Options::default();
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
    fn test_lowering_issue_collective_product() {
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
            lowering.cluster_rank = Some(thread);
            let base = lowering.integer(&mut block, 32, 0).unwrap();
            let bytes = data_types[0].bit_width() / 8;
            let (rows, width) = if contiguous { (128, columns / 2) } else { (64, 512 / bytes) };
            let layout = TileLayout::swizzled_matrix(source, rows, width, contiguous, data_types[1]);
            lowering
                .issue_collective_product(&mut block, base, base, base, layout, columns, data_types, false, transpose)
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
    fn test_lowering_tmem_scale_copy() {
        for (rows, packed, post_scale) in
            [(128, false, false), (256, false, false), (128, true, false), (256, true, false), (128, true, true)]
        {
            let definition = scaled_product(rows, packed, post_scale);
            let mapped = packed && rows == 256;
            let verified = definition.verify().unwrap();
            let mlir_context = Context::new();
            let target = Target::new(10, 0)
                .unwrap()
                .with_threads_per_block(128)
                .unwrap()
                .with_blocks_per_cluster((rows / 128) as u32)
                .unwrap();

            // Both operands can be packed directly. Only a tile consumed by arithmetic needs a snapshot.
            let target = if post_scale { target.with_maximum_shared_memory_bytes(131_072).unwrap() } else { target };
            let plan = Plan::new(&verified, &target, &Options::default(), &KernelSchedule::default()).unwrap();
            assert_eq!(plan.matrix.direct.len(), if post_scale { 2 } else { 3 });

            let module = Compiler
                .module(&mlir_context, &verified, &target, &Options::default(), &KernelSchedule::default())
                .unwrap();
            assert_eq!(module.verify(), Ok(true));

            let mut post_operations = Vec::new();
            let mut scale_tiles = Vec::new();
            let mut products = Vec::new();
            let mut mapped_rows = Vec::new();
            for operation in operations(&module) {
                let name = operation.name().as_str().unwrap().to_owned();

                // Trace the first two shared byte reads to the 128-row tile selection for each set of scales.
                // A collective left read starts at `(block_id % 2) * 128`. All other reads enumerate the tiles.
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
                if name == "llvm.call_intrinsic" {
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
        let target = Target::new(10, 0).unwrap().with_threads_per_block(128).unwrap();
        let options = Options::default().with_mma(Mma::Tmem);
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
    fn test_lowering_tmem_scale_copy_serialization() {
        // Omitted group and multicast attributes would still verify with their single-CTA defaults.
        let definition = scaled_product(256, true, false);
        let verified = definition.verify().unwrap();
        let target =
            Target::new(10, 0).unwrap().with_threads_per_block(128).unwrap().with_blocks_per_cluster(2).unwrap();
        let mlir_context = Context::new();
        let module = Compiler
            .module(&mlir_context, &verified, &target, &Options::default(), &KernelSchedule::default())
            .unwrap();

        let restored_context = Context::new();
        let restored = deserialize(&restored_context, &serialize(&module).unwrap());
        let group = restored_context.nvvm_cta_group_kind_attribute(nvvm::CtaGroupKind::Cta2).unwrap();
        let shape = restored_context.nvvm_tcgen05_cp_shape_attribute(nvvm::Tcgen05CpShape::Shape32x128b).unwrap();
        let multicast = restored_context.nvvm_tcgen05_cp_multicast_attribute(nvvm::Tcgen05CpMulticast::Warpx4).unwrap();
        let load = restored_context.nvvm_tcgen05_ld_st_shape_attribute(nvvm::Tcgen05LdStShape::Shape32x32b).unwrap();
        let wait = restored_context.nvvm_tcgen05_wait_kind_attribute(nvvm::Tcgen05WaitKind::Load).unwrap();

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
                    let kind = operation
                        .attribute("kind")
                        .unwrap()
                        .unwrap()
                        .cast::<nvvm::Tcgen05FenceKindAttributeRef>()
                        .unwrap();
                    sequence.push(kind.value().unwrap().as_str());
                }
                "nvvm.tcgen05.cp" => {
                    assert_eq!(operation.attribute("shape").unwrap(), Some(shape.as_ref()));
                    assert_eq!(operation.attribute("multicast").unwrap(), Some(multicast.as_ref()));
                    sequence.push("copy");
                }
                "llvm.call_intrinsic" => sequence.push("issue"),
                "nvvm.tcgen05.commit" => {
                    assert_eq!(operation.operand_count(), 2);
                    assert_eq!(integer_constant(operation.operand_value(1).unwrap()), 3);
                    sequence.push("commit");
                }
                "nvvm.mbarrier.try_wait.parity" => sequence.push("wait"),
                "nvvm.tcgen05.ld" => {
                    assert_eq!(operation.attribute("shape").unwrap(), Some(load.as_ref()));
                    assert_eq!(operation.result_type(0).unwrap().to_string(), "vector<32xi32>");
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
        expected.extend(["allocate", "proxy", "after", "issue", "issue", "commit", "wait", "before", "after"]);
        expected.extend(["load", "wait::ld", "before"]);
        expected.extend(["release", "release", "release", "relinquish"]);
        assert_eq!(sequence, expected);
    }

    #[test]
    fn test_lowering_tmem_wait() {
        let left = ArrayType::new_static(DataType::BF16, [128, 32]);
        let right = ArrayType::new_static(DataType::BF16, [32, 32]);
        let product = product::definition::<bf16>(&left, &right).unwrap();
        let target = Target::new(10, 0).unwrap().with_threads_per_block(128).unwrap();
        let options = Options::default();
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
            if dependent {
                // The second transpose would read the first one's shared result before the wait.
                let expected = "wait for the pending tensor memory operation before synchronizing the block";
                assert!(matches!(
                    Plan::new(&kernel, &target, &options, &schedule),
                    Err(Error::Instruction { location, source })
                        if location.instruction().index() == 5
                            && matches!(*source, Error::Unsupported { operation: "transpose", ref reason }
                                if reason == expected),
                ));
                continue;
            }

            let mlir_context = Context::new();
            let module = Compiler.module(&mlir_context, &kernel, &target, &options, &schedule).unwrap();

            let mut sequence = Vec::new();
            for operation in operations(&module) {
                match operation.name().as_str().unwrap() {
                    "nvvm.tcgen05.commit" => sequence.push("commit"),
                    "memref.store" if !sequence.is_empty() => sequence.push("store"),
                    "nvvm.mbarrier.try_wait.parity" => sequence.push("wait"),
                    "nvvm.mbarrier.inval" => sequence.push("retire"),
                    "gpu.barrier" if !sequence.is_empty() => {
                        sequence.push("barrier");
                        break;
                    }
                    _ => (),
                }
            }
            assert_eq!(sequence, ["commit", "store", "wait", "retire", "barrier"]);
            assert_serializes(&module);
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
        let target = Target::new(10, 0).unwrap().with_threads_per_block(128).unwrap();
        let module = Compiler
            .module(&context, &kernel, &target, &Options::default(), &KernelSchedule::default())
            .unwrap();
        assert_eq!(module.verify(), Ok(true));

        // Multiply the loaded vector twice in the original order before writing it directly to the output.
        let [_, store] = named_operations(&module, "vector.store");
        assert!(!is_shared(store.operand_value(1).unwrap()));
        let [first, second] = named_operations(&module, "arith.mulf");
        assert_eq!(producer(store.operand_value(0).unwrap()), second);
        assert_eq!(producer(second.operand_value(0).unwrap()), first);
        assert_eq!(producer(first.operand_value(0).unwrap()).name().as_str(), Ok("arith.bitcast"));

        // The first factor advances by the physical row stride even though the window is one column wide.
        let [rows, _] = [first, second].map(|multiply| {
            let broadcast = producer(multiply.operand_value(1).unwrap());
            assert_eq!(broadcast.name().as_str(), Ok("vector.broadcast"));
            let load = producer(broadcast.operand_value(0).unwrap());
            assert!(!is_shared(load.operand_value(0).unwrap()));
            producer(load.operand_value(1).unwrap())
        });
        let offset = producer(rows.operand_value(0).unwrap());
        assert_eq!(offset.name().as_str(), Ok("arith.muli"));
        assert_eq!(integer_constant(offset.operand_value(1).unwrap()), 2);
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
        let target = Target::new(10, 0)
            .unwrap()
            .with_threads_per_block(128)
            .unwrap()
            .with_maximum_shared_memory_bytes(128 * 1024)
            .unwrap();
        let options = Options::default().with_mma(Mma::Tmem);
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
                let [add] = named_operations(&module, "arith.addf");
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
        let target = Target::new(10, 0).unwrap().with_threads_per_block(128).unwrap();
        let options = Options::default().with_mma(Mma::Tmem);
        let module = Compiler.module(&context, &kernel, &target, &options, &KernelSchedule::default()).unwrap();
        assert_eq!(module.verify(), Ok(true));

        // Keep the unscaled product available for the second reader.
        let [_, store] = named_operations(&module, "vector.store");
        assert!(is_shared(store.operand_value(1).unwrap()));
        assert_eq!(producer(store.operand_value(0).unwrap()).name().as_str(), Ok("arith.bitcast"));
    }

    #[test]
    fn test_lowering_tmem_load_before_reuse() {
        for (data_type, rows) in
            [(DataType::F16, 128), (DataType::BF16, 128), (DataType::F16, 256), (DataType::BF16, 256)]
        {
            let left = ArrayType::new_static(data_type, [rows, 16]);
            let right = ArrayType::new_static(data_type, [16, 32]);
            let product = match data_type {
                DataType::F16 => product::definition::<f16>(&left, &right),
                DataType::BF16 => product::definition::<bf16>(&left, &right),
                _ => unreachable!(),
            }
            .unwrap();

            let definition = KernelDefinition::trace(product.operation().clone(), |(references, _)| {
                let context = references[0].context();
                let allocate = TmemOperation::Allocate { rows: rows as u16, columns: 32 };
                let destination = context.bind(Extension(Tmem(allocate)), vec![], &[])?.remove(0);

                // Reuse the allocation for an overwrite and an accumulation after reading the preceding result.
                for accumulate in [false, false, true] {
                    let inputs = [references[0].read()?, references[1].read()?, destination.clone()];
                    let token = context.bind(Extension(Tmem(TmemOperation::Mma { accumulate })), vec![], &inputs)?;
                    context.bind(Extension(Tmem(TmemOperation::Commit)), vec![], &token)?;
                    context.bind(Extension(Tmem(TmemOperation::Wait)), vec![], &token)?;
                    let result = context
                        .bind(Extension(Tmem(TmemOperation::Load)), vec![], std::slice::from_ref(&destination))?
                        .remove(0);
                    references[2].write(&result)?;
                }

                context.bind(Extension(Tmem(TmemOperation::Release)), vec![], &[destination])?;
                Ok(())
            })
            .unwrap();

            let verified = definition.verify().unwrap();
            let mlir_context = Context::new();
            let target = Target::new(10, 0)
                .unwrap()
                .with_threads_per_block(128)
                .unwrap()
                .with_blocks_per_cluster((rows / 128) as u32)
                .unwrap();
            let module = Compiler
                .module(&mlir_context, &verified, &target, &Options::default(), &KernelSchedule::default())
                .unwrap();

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
                            .cast::<nvvm::Tcgen05FenceKindAttributeRef>()
                            .unwrap();
                        sequence.push(kind.value().unwrap().as_str());
                    }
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
                    "nvvm.mbarrier.try_wait.parity" => sequence.push("wait"),
                    "nvvm.tcgen05.ld" => sequence.push("load"),
                    "nvvm.tcgen05.wait" => sequence.push("wait::ld"),
                    "nvvm.tcgen05.dealloc" => {
                        sequence.push("release");
                        break;
                    }
                    _ => (),
                }
            }

            let shape = if rows == 256 { 0x1008_0000 } else { 0x0808_0000 };
            let descriptor = shape | if data_type == DataType::BF16 { 0x490 } else { 0x10 };
            assert_eq!(products, [(descriptor, false), (descriptor, false), (descriptor, true)]);

            let barrier = if rows == 256 { &["barrier", "arrive", "cluster wait"][..] } else { &["barrier"] };
            let mut expected = vec!["allocate"];
            expected.extend_from_slice(barrier);
            for _ in 0..3 {
                expected.push("proxy");
                expected.extend_from_slice(barrier);
                expected.extend(["after", "issue", "commit", "wait", "before"]);
                expected.extend_from_slice(barrier);
                expected.push("after");
                expected.extend(["load", "wait::ld", "before"]);
                expected.extend_from_slice(barrier);
            }
            expected.extend_from_slice(barrier);
            expected.push("release");
            assert_eq!(sequence, expected);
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
        let target = Target::new(10, 0)
            .unwrap()
            .with_threads_per_block(128)
            .unwrap()
            .with_maximum_shared_memory_bytes(128 * 1024)
            .unwrap();
        let options = Options::default().with_mma(Mma::Tmem);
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
        let target = Target::new(10, 0)
            .unwrap()
            .with_threads_per_block(128)
            .unwrap()
            .with_maximum_shared_memory_bytes(128 * 1024)
            .unwrap();
        let options = Options::default().with_mma(Mma::Tmem);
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
        let target = Target::new(10, 0).unwrap().with_threads_per_block(128).unwrap();
        module::build(
            &mlir_context,
            &target,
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
                let operand = lowering.reference(
                    block,
                    Buffer { owner: snapshot, storage: Storage::Shared(shared[0]), r#type: input.clone() },
                )?;

                // Only the final warp copies. Waiting drains its groups but cannot publish them to warp zero.
                lowering.issue_copy(block, &source, &operand, snapshot, Some(32))?;
                lowering.wait_groups(block, 0)?;
                let read = InstructionId::new(region, 1);
                lowering.current_instruction = Some(read);
                lowering.tmem_pack(block, &operand, shared[1], 0, 2, None)?;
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
        fn check<const ROWS: usize>() {
            let left = ArrayType::new_static(DataType::F16, [2 * ROWS, 16]);
            let right = ArrayType::new_static(DataType::F16, [16, 96]);
            let mlir_context = Context::new();
            let target = Target::new(10, 0)
                .unwrap()
                .with_threads_per_block(128)
                .unwrap()
                .with_blocks_per_cluster((ROWS / 128) as u32)
                .unwrap();
            let options = Options::default();
            let schedule = KernelSchedule::default();
            let lower = |definition: KernelDefinition<GpuOperation>| {
                let kernel = definition.verify().unwrap();
                let plan = Plan::new(&kernel, &target, &options, &schedule).unwrap();
                let module = Compiler.module(&mlir_context, &kernel, &target, &options, &schedule).unwrap();
                assert_eq!(module.verify(), Ok(true));

                let gathered =
                    operations(&module).into_iter().any(|operation| operation.name().as_str() == Ok("nvvm.mapa"));
                (plan.shared_memory.bytes, gathered)
            };
            let (complete, gathered) = lower(mapped::definition::<ROWS, 96>(&left, &right).unwrap());

            assert!(!gathered);
            let clipped = lower(mapped::definition::<ROWS, 95>(&left, &right).unwrap());
            assert_eq!(clipped, (complete.next_multiple_of(16) + ROWS * 32 * 4, ROWS == 256));
        }

        check::<128>();
        check::<256>();
    }

    #[test]
    fn test_operand_slice() {
        let mlir_context = Context::new();
        let matrix = ArrayType::new_static(DataType::BF16, [512, 64]);
        let owner = ValueId::new(RegionId::new(0), AtomId::new(0));
        let target = Target::new(10, 0).unwrap().with_threads_per_block(128).unwrap();
        module::build(
            &mlir_context,
            &target,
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
                assert_eq!(operand_slice(&window, 0, Some(1)), (owner, root.static_transform.unwrap()));

                // A known origin lets us reserve just the rows or columns owned by the second CTA.
                window.static_transform =
                    Some(ArrayReferenceTransform::Slice { axes: vec![(256..512).into(), (32..64).into()] });
                assert_eq!(
                    operand_slice(&window, 0, Some(1)),
                    (owner, ArrayReferenceTransform::Slice { axes: vec![(384..512).into(), (32..64).into()] }),
                );
                assert_eq!(
                    operand_slice(&window, 1, Some(1)),
                    (owner, ArrayReferenceTransform::Slice { axes: vec![(256..512).into(), (48..64).into()] }),
                );
                Ok(())
            },
        )
        .unwrap();
    }
}
