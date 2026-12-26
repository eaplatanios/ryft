//! Collective schedule for [`DualProducts`], in which both blocks of a cluster contribute to every matrix instruction.
//!
//! The names `A`, `B`, `F`, `X`, `Y`, `R`, `S`, `U`, `V`, `W`, `Z`, `P`, `Q` and `D` are those of the
//! [`dual`](crate::kernels::gpu::lowering::dual) module, and `N` is the number of channels. A product is _dense_ if
//! both of its inputs are ordinary matrices and _block-scaled_ if both carry block scales.
//!
//! [`Lowering::collective_products`] is the entry point. [`Lowering::dual_products`] calls it during emission. Planning
//! uses only [`CollectiveOperands::rows`] and [`SIGNALS`], to size the shared allocation.
//!
//! # Thread Roles
//!
//! Each block has 448 threads. Its warps run separate loops over the same iterations and synchronize through completion
//! barriers ([`ARRIVALS`]) instead of block barriers.
//!
//!   | Threads    | Warps   | Role                                                                                   |
//!   | ---------- | ------- | -------------------------------------------------------------------------------------- |
//!   | 0 to 255   | 0 to 7  | Row warps, which compute `W` and `Z` from `U` and `V` and store `P` and `Q` at the end |
//!   | 256 to 383 | 8 to 11 | Reduction warps, which read `D` and add it to global memory                            |
//!   | 384 to 415 | 12      | Copy warp, whose first thread copies dense matrices to shared memory                   |
//!   | 416 to 447 | 13      | Matrix warp, in which one elected thread of the first block issues every product       |
//!
//! Some row threads have additional roles. Threads 0 to 127 clear the sums, copy the tiles with one value per row and
//! pack block-scaled matrices. Thread 0 initializes the barriers, exchanges transformed rows with the peer and signals
//! the matrix warp. Thread 256 issues the reductions. The copy warp has no work if all products are block-scaled, and
//! the matrix warp of the second block never has any.
//!
//! # Division of Rows and Columns
//!
//! In every product, the block with cluster rank `r` supplies 64 rows of the left-hand side input and the part of the
//! right-hand side input that belongs to half of the output columns. A cluster computes `C = min(N, 256)` output
//! columns of `P`, `Q` and `D`, starting at `c`. For 512 channels, two clusters share each grid point and `c` is 0 or
//! 256.
//!
//!   | Product      | Left-hand side input of block `r`  | Right-hand side input of block `r`       |
//!   | ------------ | ---------------------------------- | ---------------------------------------- |
//!   | `U = A · Xᵀ` | Rows `64r` to `64r + 63` of `A`    | Rows `64r` to `64r + 63` of `X`          |
//!   | `V = B · Yᵀ` | Rows `64r` to `64r + 63` of `B`    | Rows `64r` to `64r + 63` of `Y`          |
//!   | `P += W · R` | Rows `64r` to `64r + 63` of `W`    | `C / 2` columns of `R` from `c + rC / 2` |
//!   | `Q += Z · S` | Rows `64r` to `64r + 63` of `Z`    | `C / 2` columns of `S` from `c + rC / 2` |
//!   | `D = Wᵀ · F` | Columns `64r` to `64r + 63` of `W` | `C / 2` columns of `F` from `c + rC / 2` |
//!
//! The tensor memory of block `r` receives rows `64r` to `64r + 63` of each result, with all output columns that the
//! cluster computes. The eight row warps divide the 64 rows of `U`, `V`, `W` and `Z` into squares of 32 rows and 32
//! columns.
//!
//! ```text
//!  column           0          32         64         96         128
//!                   ┌──────────┬──────────┬──────────┬──────────┐
//!  row 64r          │ warp 0   │ warp 4   │ warp 2   │ warp 6   │
//!                   ├──────────┼──────────┼──────────┼──────────┤
//!  row 64r + 32     │ warp 1   │ warp 5   │ warp 3   │ warp 7   │
//!                   └──────────┴──────────┴──────────┴──────────┘
//! ```
//!
//! Only `D` needs rows that the other block computed, because its left-hand side input is a set of columns of `W`. Each
//! block therefore keeps one quadrant of its rows and sends the other to the _exchange tile_ of its peer.
//!
//! ```text
//!  column            0                       64                      128
//!                    ┌───────────────────────┬───────────────────────┐
//!  block 0 computes  │ stays in block 0      │ sent to block 1       │  rows 0 to 63
//!                    ├───────────────────────┼───────────────────────┤
//!  block 1 computes  │ sent to block 0       │ stays in block 1      │  rows 64 to 127
//!                    └───────────────────────┴───────────────────────┘
//!                      exchange tile of        exchange tile of
//!                      block 0                 block 1
//! ```
//!
//! # Panels
//!
//! In this module a _panel_ is the part of a projection's contracted dimension that a block stages at a time. A slot of
//! 32 KiB holds 64 rows of 256 `BF16` or 512 `F8E4M3FN` elements. A `BF16` projection with 512 channels therefore needs
//! two panels, and the second accumulates into the result of the first. The copy warp overwrites both inputs of the
//! first panel with the second one as soon as the first product completes. All other projections fit in one panel, and
//! their left-hand side input stays in shared memory for the whole loop. Every cluster computes the complete
//! projections, even if it owns only half of the output columns.
//!
//! With `BF16` rows and 256 channels, each changing tile is _split_ into two halves ([`CollectiveOperands::split`]).
//! `X` and `R` are the same tile in this case, and so are `Y` and `S`. A projection reads 64 rows with all 256 columns
//! and an update reads all 128 rows with 128 columns. Their common quadrant is already in place, so the update needs a
//! copy of only one more quadrant. Each update commits its halves separately, which lets the copy warp refill the first
//! half earlier.
//!
//! # Timeline
//!
//! The diagram shows one iteration with dense products whose projections fit in one panel each. The labels on the
//! arrows are completion barriers. The updates run in the opposite order of the sums, so the first one is `Q`.
//!
//! ```text
//!  copy warps           matrix warp             row warps              reduction warps
//!  (both blocks)        (first block)           (both blocks)          (both blocks)
//!
//!  copy `X` and `Y`
//!   └──── `load0` ────▶ issue `U` and `V`
//!                        └──── `projected` ───▶ read `U` and `V`
//!  copy `S` and `R`                             compute `W` and `Z`
//!   └──── `staged` ───▶ wait for both ◀┐        exchange quadrants
//!                                      └─ `ready` ─┘
//!                       issue `Q += Z · S`
//!                       issue `P += W · R`
//!  refill slots ◀─────── `updated` ─┘
//!                       wait for previous `D`
//!                       to be released
//!                       issue `D = Wᵀ · F`
//!                        └──────────────── `reduced` ────────────────▶ read `D`
//!                       allow the next `D` ◀──────── `released` ────────┘
//!                                                                      add `D` to global
//!                                                                      memory
//! ```
//!
//! Several cases change this order.
//!
//!   - If `Z` depends only on `U`, the row warps publish `Z` before they wait for `V`. The `transformed` barrier then
//!     lets the matrix warp issue `Q` without waiting for `W`.
//!   - In that case, with 256 channels and two dense projections, the matrix warp also issues the next `U` right after
//!     `Q`. The next `V` stays behind the reduction to protect the exchanged rows from reuse.
//!   - With `BF16` rows, `S` and `R` reuse the slots of the projection inputs. The copy warp waits for the projections
//!     before it starts these copies. With `F8E4M3FN` rows they have dedicated slots, so it waits only for the updates
//!     of the previous iteration.
//!   - A block-scaled projection has no transfer. The row warps pack its changing inputs and signal the matrix warp,
//!     which first waits for `released`, because the scales replace the previous `D` in tensor memory.
//!   - If all products are block-scaled, one commit covers `P`, `Q` and `D`. The row warps wait for it before the next
//!     iteration because the changing matrices and the transformed rows have a single slot.

use ryft_core::{Array, ArrayIrValue, ArrayMemberType, AtomId, DataType, RegionRef, Typed};
use ryft_kernels::{KernelExtension, KernelOperation};
use ryft_mlir::dialects::arith::IntegerComparisonPredicate;
use ryft_mlir::dialects::{arith, memref, nvvm};
use ryft_mlir::{Block, DetachedBlock, Type};

use crate::kernels::gpu::Error;
use crate::kernels::gpu::lowering::dual::{
    CollectiveOperands, DualProducts, Operands, PROJECTION_COLUMNS, Projection, REDUCTION_COLUMN, SUM_COLUMNS,
    TENSOR_COLUMNS, TILE_BYTES,
};
use crate::kernels::gpu::lowering::memory::Reduction;
use crate::kernels::gpu::lowering::pipeline::MatrixCopy;
use crate::kernels::gpu::lowering::placement::slot;
use crate::kernels::gpu::lowering::tiles::TileLayout;
use crate::kernels::gpu::lowering::{KernelValue, Lowered, Lowering, append, element_type};

mod barriers;

/// Shared memory layout of one block when the updates are dense. Both blocks use the same layout. All fields are in
/// bytes, and offsets are relative to the shared allocation of the pipeline.
///
/// The table lists the regions in memory order. The last two columns give example offsets in KiB for two dense
/// projections, with 256 or 512 channels for `BF16` rows and 512 channels for `F8E4M3FN` rows and projections.
///
///   | Region                                                     | `BF16`           | `F8E4M3FN`  |
///   | ---------------------------------------------------------- | ---------------- | ----------- |
///   | This block's columns of `F`                                | 0                | 0           |
///   | `fixed[1]`                                                 | 32               | 16          |
///   | `changing[0]`                                              | 64               | 48          |
///   | `changing[1]`                                              | 96               | 80          |
///   | `fixed[0]`, or all tiles of a block-scaled projection      | 128              | 112         |
///   | `updates`                                                  | Same as changing | 144 and 160 |
///   | `transformed`, with 64 rows of `W` and then 64 rows of `Z` | 160              | 176         |
///   | Exchange tile with 64 columns of `W`                       | 192              | 192         |
///   | Reduction buffers                                          | 208              | 200         |
///   | Tiles with one value per row, then the barriers            | 224              | 216         |
struct Layout {
    /// Offsets of the left-hand side inputs of the projections. Each slot holds one panel with 64 rows. If the first
    /// projection is block-scaled, the first offset is the base of its packed tiles.
    fixed: [usize; 2],

    /// Offsets of the changing right-hand side inputs of the projections. Each slot holds one panel with 64 rows. With
    /// split tiles, the two projections swap slots in every iteration.
    changing: [usize; 2],

    /// Offsets of the right-hand side inputs of the updates, in issue order, which is the opposite of sum order. Each
    /// slot holds 128 rows of this block's output columns. With `F8E4M3FN` updates, each input has a dedicated slot, so
    /// both copies can start before the projections finish. With `BF16` updates, these are the slots in `changing`.
    updates: [usize; 2],

    /// Offset of this block's 64 rows of `W`. The rows of `Z`, the exchange tile and the reduction buffers follow at
    /// multiples of `half`.
    transformed: usize,

    /// Size of 64 rows and 128 columns of `W`. The rows of `Z` and the exchange tile have the same size.
    half: usize,
}

impl CollectiveOperands {
    /// Computes the shared memory layout. It reserves one slot per live matrix and the storage needed to exchange the
    /// transformed rows.
    fn layout(&self) -> Layout {
        // Keep the dynamic panels and the reduction input in the first 128 KiB where possible. The upper portion of
        // shared memory also serves the row warps and outgoing reductions.
        let [first, second] = [0, 1].map(|i| match self.projections[i] {
            Projection::Ordinary { fixed, .. } => fixed.panel([64, self.columns(i)]).bytes(),
            Projection::Scaled(_) => 0,
        });
        let right = self.reduction.panel([128, self.block_columns()]).bytes();
        let changing = [right + second, right + second + first];
        let fixed = [changing[1] + second, right];
        let end = fixed[0] + first + self.scaled().map_or(0, |projection| projection.bytes());
        let (updates, transformed) = if self.reduction.data_type() == DataType::BF16 {
            (changing, end)
        } else {
            ([end, end + right], end + 2 * right)
        };
        Layout { fixed, changing, updates, transformed, half: 64 * 128 * (self.reduction.data_type().bit_width() / 8) }
    }

    /// Returns the byte offset of the tiles with one value per row, which follow the reduction buffers.
    pub(super) fn rows(&self) -> usize {
        let layout = self.layout();
        layout.transformed + 3 * layout.half + Reduction::COLLECTIVE_SHARED_BYTES
    }
}

/// Number of arrivals that complete one phase of each completion barrier.
///
/// Each active barrier advances once per iteration, so the parity of the iteration number selects the phase to wait
/// for. A barrier with two arrivals joins both blocks at the matrix warp. The names below are the bindings in
/// [`Lowering::collective_products`]. Barriers 0 to 11 form pairs. The position in a pair is that of a projection for
/// `load0`, `load1` and `projected`, and that of an update in issue order for `staged` and `updated`. A `partial`
/// barrier belongs to an update if tiles are split and to a projection otherwise.
///
///   | Index  | Name          | Arrivals | Completed by                                         | Waiting threads    |
///   | ------ | ------------- | -------- | ---------------------------------------------------- | ------------------ |
///   | 0, 1   | `load0`       | 1        | Copies of the first panel or half in both blocks     | Matrix warp        |
///   | 2, 3   | `load1`       | 1        | Copies of the second panel or half in both blocks    | Matrix warp        |
///   | 4, 5   | `staged`      | 1        | Copies of an update's tile in both blocks            | Matrix warp        |
///   | 6, 7   | `partial`     | 1        | First half of a split update, or first of two panels | Copy warps         |
///   | 8, 9   | `projected`   | 1        | Last panel of a projection                           | Row and copy warps |
///   | 10, 11 | `updated`     | 1        | Last product of an update                            | Copy warps         |
///   | 12     | `transformed` | 2        | Thread 0 of each block after it publishes `Z` early  | Matrix warp        |
///   | 13     | `ready`       | 2        | Thread 0 of each block after all rows are in place   | Matrix warp        |
///   | 14     | `reduced`     | 1        | Product `D`                                          | Reduction warps    |
///   | 15     | `released`    | 2        | Thread 256 of each block after the last read of `D`  | Matrix warp        |
///   | 16     | `received`    | 1        | Quadrant of `W` that the peer sends                  | Thread 0           |
///
/// The matrix warp waits only on the barriers in the first block. For `load0`, `load1` and `staged`, the copy warp of
/// that block contributes the arrival together with the byte count of both blocks. Every product that completes a
/// barrier signals the copies of that barrier in both blocks, so all other waits are local.
///
/// Block-scaled products use some barriers differently. Commits of scale copies signal only the first block, because no
/// thread of its peer waits for them.
///
///   - With one block-scaled projection, the first `load0` barrier takes two arrivals instead of one. Thread 0 of each
///     block signals it after packing the changing inputs. The first `load1` barrier completes with the copy of that
///     projection's scales to tensor memory. Unless the row warps publish `Z` early, the second `projected` barrier
///     covers both projections and the first one stays unused.
///   - If all products are block-scaled, `transformed` announces the packed changing inputs of the projections. The two
///     `staged` barriers complete with the scale copies of the projections and of the other three products. The second
///     `projected` barrier covers both projections, and `reduced` covers both updates and `D`, so the row warps also
///     wait for `reduced`. The `ready` and `released` barriers keep their meaning, and the others stay unused.
const ARRIVALS: [usize; 17] = [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 1, 2, 1];

/// Number of completion barriers in each block. They occupy the last `8 * SIGNALS` bytes of the shared allocation of
/// the pipeline. Every collective reserves all of them even if its products use fewer.
pub(super) const SIGNALS: usize = ARRIVALS.len();

impl<'c, 't> Lowering<'c, 't> {
    /// Emits the loop of `products` with both blocks contributing to every product, followed by the final stores.
    ///
    /// Warps 0 to 7 process rows, warps 8 to 11 stream the reduction, warp 12 issues transfers and warp 13 issues
    /// products. Only one thread of each issuing warp participates. No barrier across the whole block occurs inside the
    /// loops. Before the loops, the function stages the invariant matrices, clears both sums, initializes the
    /// completion barriers and joins both blocks. After the loops, it joins both blocks again, stores the sums,
    /// invalidates the barriers and releases tensor memory. If `count` is zero, it stores the initial zeros.
    ///
    /// # Parameters
    ///
    ///   - `block`: MLIR block that receives the operations.
    ///   - `products`: Plan of the loop, which must use a collective schedule.
    ///   - `body`: Body region of the loop.
    ///   - `values`: Lowered values of the entry region, indexed by atom.
    ///   - `captures`: Lowered loop inputs, indexed by their position in the loop state.
    ///   - `inputs`: Uniform inputs of the row computation, paired with the body atoms that they supply. The function
    ///     adds the inputs with one value per row and the counter.
    ///   - `count`: Number of iterations as a 32-bit integer, which must be equal in both blocks.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn collective_products<Extension: KernelExtension>(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        products: &DualProducts,
        body: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
        values: &[Option<Lowered<'c, 't>>],
        captures: &[Option<Lowered<'c, 't>>],
        mut inputs: Vec<(AtomId, KernelValue<'c, 't>)>,
        count: KernelValue<'c, 't>,
    ) -> Result<(), Error> {
        let location = self.location;
        let word = self.mlir_context.signless_integer_type(32);
        let copies = &products.copies;
        let (dense, scaled) = match &products.operands {
            Operands::Independent { .. } => unreachable!(),
            Operands::Collective(inputs) => (Some(inputs), None),
            Operands::Scaled(operands) => (None, Some(operands.as_ref())),
        };
        let packed = products.operands.scaled();
        let mixed = dense.is_some() && packed.is_some();
        let columns = products.channels.min(256);
        let split = dense.is_some_and(CollectiveOperands::split);
        let halves = if split { 2 } else { 1 };
        let early = dense.is_some() && products.rows.supports_early_store(body);

        let zero = self.index(block, 0)?;
        let width = self.index(block, columns / 2)?;
        let rank = self.cluster_rank.unwrap();
        let height = self.index(block, 64)?;
        let first_row = append(block, arith::muli(rank, height, location)?)?;
        let first_channel = self.first_channel.unwrap_or(zero);
        let offset = append(block, arith::muli(rank, width, location)?)?;
        let column = append(block, arith::addi(first_channel, offset, location)?)?;
        let leader = append(block, arith::cmpi(rank, zero, IntegerComparisonPredicate::Equal, location)?)?;
        let rank = append(block, arith::index_castui(rank, word, location)?)?;

        let compare = |block: &mut DetachedBlock<'c, 't>, index, predicate| {
            let bound = self.index(block, index)?;
            append(block, arith::cmpi(self.thread, bound, predicate, location)?)
        };
        let first = compare(block, 0, IntegerComparisonPredicate::Equal)?;
        let writers = compare(block, 128, IntegerComparisonPredicate::UnsignedLessThan)?;
        let rows = compare(block, 256, IntegerComparisonPredicate::UnsignedLessThan)?;
        let reducer = compare(block, 256, IntegerComparisonPredicate::Equal)?;
        let lower = compare(block, 256, IntegerComparisonPredicate::UnsignedGreaterThanOrEqual)?;
        let upper = compare(block, 384, IntegerComparisonPredicate::UnsignedLessThan)?;
        let reductions = append(block, arith::andi(lower, upper, location)?)?;
        let loader = compare(block, 384, IntegerComparisonPredicate::Equal)?;
        let issuer = compare(block, 416, IntegerComparisonPredicate::UnsignedGreaterThanOrEqual)?;
        let issuer = append(block, arith::andi(leader, issuer, location)?)?;

        let tensor = self.tmem_allocate_columns(block, self.storage[&slot(0)].memref(), TENSOR_COLUMNS)?;

        // `lane` is the tensor memory address of column 0 in the tensor memory rows that belong to the current warp.
        // Warps whose indices differ by a multiple of four share the same tensor memory rows.
        let lane = self.tmem_lane(block, tensor)?;
        let result = self.add_offset(block, tensor, REDUCTION_COLUMN)?;
        let shared =
            append(block, memref::extract_aligned_pointer_as_index(self.pipeline_barriers.unwrap(), location)?)?;
        let shared = append(block, arith::index_castui(shared, word, location)?)?;

        let right = shared;
        let mut fixed = [shared; 2];
        let mut dynamic = [shared; 2];
        let mut updates = [shared; 2];
        let layout = dense.map(CollectiveOperands::layout);
        if let Some(layout) = &layout {
            for i in 0..2 {
                fixed[i] = self.add_offset(block, shared, layout.fixed[i])?;
                dynamic[i] = self.add_offset(block, shared, layout.changing[i])?;
                updates[i] = self.add_offset(block, shared, layout.updates[i])?;
            }
        }
        let packed_base = if mixed { fixed[0] } else { shared };
        let (left, exchange, scales, reduction_slots) = if let Some(operands) = scaled {
            let [x, y, z] = operands.transformed();
            let data = [self.add_offset(block, shared, x.data())?, self.add_offset(block, shared, y.data())?];
            let scales = [
                self.add_offset(block, shared, x.scales())?,
                self.add_offset(block, shared, y.scales())?,
                self.add_offset(block, shared, z.scales())?,
            ];
            (
                data,
                self.add_offset(block, shared, z.data())?,
                Some(scales),
                self.add_offset(block, shared, operands.bytes())?,
            )
        } else {
            let layout = layout.as_ref().unwrap();
            let first = self.add_offset(block, shared, layout.transformed)?;
            let second = self.add_offset(block, first, layout.half)?;
            let exchange = self.add_offset(block, second, layout.half)?;
            ([first, second], exchange, None, self.add_offset(block, exchange, layout.half)?)
        };

        let mut barriers = [shared; SIGNALS];
        let base = products.bytes() - 8 * SIGNALS;
        for (i, barrier) in barriers.iter_mut().enumerate() {
            let address = self.add_offset(block, shared, base + 8 * i)?;
            *barrier = self.shared_pointer_at(block, address)?;
        }

        // `ARRIVALS` documents each barrier. A partial signal releases the first half of a split update or the first
        // panel of a streamed projection.
        let (
            &[load0, load1, staged, partial, projected, updated, [transformed, ready], [reduced, released]],
            &[received],
        ) = barriers.as_chunks::<2>()
        else {
            unreachable!()
        };
        let transfers = [load0, load1];

        let source = |matrix: MatrixCopy| values[matrix.input().atom().index()].as_ref().unwrap().reference();
        if let Some(inputs) = dense {
            // Every invariant matrix that fits in one panel stays in shared memory for the whole loop. This includes
            // the columns of the reduction's right-hand side input that this block supplies.
            let matrix = inputs.reduction.panel([128, inputs.block_columns()]);
            let window = self.window(block, source(matrix), &[zero, column], &matrix.shape())?;
            let mut windows = Vec::with_capacity(3);
            windows.push((matrix, window, right));
            for (i, &address) in fixed.iter().enumerate() {
                if let Projection::Ordinary { fixed, .. } = inputs.projections[i]
                    && inputs.columns(i) == products.channels
                {
                    let matrix = fixed.panel([64, products.channels]);
                    let window = self.window(block, source(matrix), &[first_row, zero], &matrix.shape())?;
                    windows.push((matrix, window, address));
                }
            }

            let mut resident = Vec::with_capacity(windows.len());
            for (matrix, window, address) in &windows {
                resident.push((*matrix, window, self.shared_pointer_at(block, *address)?));
            }
            self.stage_matrices(block, &resident, transfers[0][0])?;
        }
        if let Some(operands) = packed {
            self.when(block, writers, |block| self.pack_invariant_operands(block, operands, packed_base, values))?;
        }
        let mut arrivals = ARRIVALS;
        if mixed {
            // Each block packs its half of the block-scaled projection's inputs and signals the barrier itself, instead
            // of issuing a bulk transfer.
            arrivals[0] = 2;
        }
        self.when(block, first, |block| {
            for (barrier, arrivals) in barriers.into_iter().zip(arrivals) {
                self.init_signal(block, barrier, arrivals)?;
            }
            block.append_operation(nvvm::fence_mbarrier_init(&[], &[], &[], false, location)?)?;
            Ok(())
        })?;
        self.when(block, writers, |block| {
            self.tmem_fence(block, nvvm::Tcgen05FenceKind::After)?;
            let zero = self.integer(block, 32, 0)?;
            let words = self.broadcast_vector(block, zero, 64)?;
            for start in (0..PROJECTION_COLUMNS[0]).step_by(64) {
                self.tmem_store_vector(block, lane, start, words)?;
            }
            self.tmem_complete(block, nvvm::Tcgen05WaitKind::Store)?;
            self.tmem_fence(block, nvvm::Tcgen05FenceKind::Before)
        })?;
        self.fence_async_shared(block)?;
        self.barrier(block)?;

        let one = self.integer(block, 32, 1)?;
        let start = self.integer(block, 32, 0)?;
        let index_type = self.mlir_context.index_type();

        // With split `BF16` panels the second projection feeds the first update. Alternate slots so the first completed
        // update always frees the next first projection's storage.
        let slots = |block: &mut DetachedBlock<'c, 't>, phase| -> Result<_, Error> {
            let even = append(block, arith::cmpi(phase, start, IntegerComparisonPredicate::Equal, location)?)?;
            let first = append(block, arith::select(even, dynamic[0], dynamic[1], location)?)?;
            let second = append(block, arith::select(even, dynamic[1], dynamic[0], location)?)?;
            Ok([first, second])
        };
        if let Some(inputs) = dense {
            let loads = inputs.projections.each_ref().map(|projection| match projection {
                Projection::Ordinary { load, .. } => Some(&copies.loads()[*load]),
                Projection::Scaled(_) => None,
            });
            let separate = inputs.reduction.data_type() == DataType::F8E4M3FN;
            self.when_active(block, loader, |this, block| {
                // The copies of both blocks credit the same barrier on the leader, so `bytes` counts both of them.
                let transaction = |this: &Self, block: &mut DetachedBlock<'c, 't>, barrier, bytes| {
                    this.when(block, leader, |block| this.expect_transfer(block, barrier, bytes))?;
                    this.mapped_barrier(block, barrier, start)
                };
                this.product_iterations(block, count, &[], |this, block, iteration, _| {
                    let index = append(block, arith::index_castui(iteration, index_type, location)?)?;
                    let phase = append(block, arith::andi(iteration, one, location)?)?;
                    let mut windows = [None, None];
                    for (window, load) in windows.iter_mut().zip(loads) {
                        if let Some(load) = load {
                            *window =
                                Some(this.pipeline_window(block, load, |p| captures[p].as_ref().unwrap(), index)?);
                        }
                    }

                    let previous =
                        append(block, arith::cmpi(iteration, start, IntegerComparisonPredicate::NotEqual, location)?)?;
                    let alternate = append(block, arith::xori(phase, one, location)?)?;
                    if split {
                        let bytes = this.integer(block, 32, TILE_BYTES as u64)?;
                        let slots = slots(block, phase)?;
                        for i in 0..2 {
                            // The next projection reuses the preceding update's two halves in consumption order.
                            let matrix = loads[i].unwrap().matrix().unwrap().panel([64, 128]);
                            for (half, signal) in [partial[i], updated[i]].into_iter().enumerate() {
                                this.when(block, previous, |block| this.await_transfer(block, signal, alternate))?;
                                let barrier = transaction(this, block, transfers[half][i], bytes)?;
                                let offset = this.index(block, half * 128)?;
                                let address = this.add_offset(block, slots[i], half * TILE_BYTES / 2)?;
                                this.issue_matrix_panel(
                                    block,
                                    matrix,
                                    windows[i].as_ref().unwrap(),
                                    first_row,
                                    offset,
                                    address,
                                    barrier,
                                )?;
                            }
                        }

                        // A projection reads half the rows and an update reads half the columns. Their common
                        // quadrant is already in place. Only the other 64 rows need a new transfer.
                        let row = append(block, arith::subi(height, first_row, location)?)?;
                        let peer = append(block, arith::xori(rank, one, location)?)?;
                        let stride = this.integer(block, 32, (TILE_BYTES / 2) as u64)?;
                        for i in 0..2 {
                            this.await_transfer(block, projected[i], phase)?;
                            let barrier = transaction(this, block, staged[1 - i], bytes)?;
                            let matrix = loads[i].unwrap().matrix().unwrap().panel([64, 128]);
                            let address = this.row_major_index(block, peer, stride, slots[i])?;
                            this.issue_matrix_panel(
                                block,
                                matrix,
                                windows[i].as_ref().unwrap(),
                                row,
                                column,
                                address,
                                barrier,
                            )?;
                        }
                    } else {
                        for (panel, signals) in transfers.into_iter().enumerate() {
                            for i in 0..2 {
                                let Projection::Ordinary { fixed: invariant, .. } = inputs.projections[i] else {
                                    continue;
                                };
                                let columns = inputs.columns(i);
                                let streamed = columns < products.channels;
                                if panel == 0 {
                                    let signal = if separate { projected[i] } else { updated[i] };
                                    this.when(block, previous, |block| this.await_transfer(block, signal, alternate))?;
                                } else if streamed {
                                    this.await_transfer(block, partial[i], phase)?;
                                } else {
                                    continue;
                                }

                                // Both blocks contribute a changing panel. Only contractions with several panels also
                                // replace the matching panel of the left-hand side input before the next issue.
                                let offset = this.index(block, panel * columns)?;
                                let matrix = loads[i].unwrap().matrix().unwrap().panel([64, columns]);
                                let bytes = matrix.bytes() * if streamed { 4 } else { 2 };
                                let bytes = this.integer(block, 32, bytes as u64)?;
                                let barrier = transaction(this, block, signals[i], bytes)?;
                                this.issue_matrix_panel(
                                    block,
                                    matrix,
                                    windows[i].as_ref().unwrap(),
                                    first_row,
                                    offset,
                                    dynamic[i],
                                    barrier,
                                )?;
                                if streamed {
                                    let matrix = invariant.panel([64, columns]);
                                    this.issue_matrix_panel(
                                        block,
                                        matrix,
                                        source(matrix),
                                        first_row,
                                        offset,
                                        fixed[i],
                                        barrier,
                                    )?;
                                }
                            }
                        }

                        for (slot, i) in [1, 0].into_iter().enumerate() {
                            if separate {
                                this.when(block, previous, |block| {
                                    this.await_transfer(block, updated[slot], alternate)
                                })?;
                            } else {
                                this.await_transfer(block, projected[slot], phase)?;
                            }
                            let load = &copies.loads()[inputs.updates[i]];
                            let window = this.pipeline_window(block, load, |p| captures[p].as_ref().unwrap(), index)?;
                            let matrix = load.matrix().unwrap().panel([128, inputs.block_columns()]);
                            let bytes = this.integer(block, 32, (2 * matrix.bytes()) as u64)?;
                            let barrier = transaction(this, block, staged[slot], bytes)?;
                            this.issue_matrix_panel(block, matrix, &window, zero, column, updates[slot], barrier)?;
                        }
                    }
                    Ok(Vec::new())
                })?;

                // For an empty range the resident sums still hold their initial zeros and no completion is pending.
                let active = append(block, arith::cmpi(count, start, IntegerComparisonPredicate::NotEqual, location)?)?;
                this.when(block, active, |block| {
                    let last = append(block, arith::subi(count, one, location)?)?;
                    let phase = append(block, arith::andi(last, one, location)?)?;
                    if split {
                        this.await_transfer(block, partial[0], phase)?;
                        this.await_transfer(block, partial[1], phase)?;
                    }
                    this.await_transfer(block, updated[0], phase)?;
                    this.await_transfer(block, updated[1], phase)
                })?;
                Ok(())
            })?;
        }

        // When both projections fit in one panel, issue the next first projection after the first update consumes its
        // transformed rows. Keep the second projection behind the reduction to protect the exchanged rows from reuse.
        self.when_active(block, issuer, |this, block| {
            // Elect once for the entire loop. The same thread must issue all products and their commits.
            let elected = append(block, nvvm::elect_sync(&[], &[], &[], true, location)?)?;
            this.when_active(block, elected, |this, block| {
                let advance = early && products.channels == 256 && !mixed;
                let project = |this: &Self, block: &mut DetachedBlock<'c, 't>, panel: usize, i: usize, phase| {
                    let inputs = dense.unwrap();
                    let Projection::Ordinary { fixed: invariant, load } = inputs.projections[i] else { unreachable!() };
                    let load = &copies.loads()[load];
                    let types = [invariant.data_type(), load.matrix().unwrap().data_type()];
                    let columns = inputs.columns(i);
                    let output = this.add_offset(block, tensor, PROJECTION_COLUMNS[i])?;
                    let layout = TileLayout::swizzled_matrix(load.output(), 64, columns / halves, false, types[1]);
                    let input = if split { slots(block, phase)?[i] } else { dynamic[i] };
                    for half in 0..halves {
                        this.wait_leader(block, transfers[panel + half][i], phase)?;
                        this.tmem_fence(block, nvvm::Tcgen05FenceKind::After)?;
                        let left = this.add_offset(block, fixed[i], half * TILE_BYTES / 2)?;
                        let right = this.add_offset(block, input, half * TILE_BYTES / 2)?;
                        this.issue_collective_product(
                            block,
                            left,
                            right,
                            output,
                            layout,
                            128,
                            types,
                            panel + half != 0,
                            false,
                        )?;
                    }
                    let barrier = if (panel + 1) * columns == products.channels { projected[i] } else { partial[i] };
                    this.commit_collective_product(block, barrier, 0b11)
                };
                if advance {
                    let active =
                        append(block, arith::cmpi(count, start, IntegerComparisonPredicate::NotEqual, location)?)?;
                    this.when(block, active, |block| project(this, block, 0, 0, start))?;
                }

                this.product_iterations(block, count, &[], |this, block, iteration, _| {
                    let phase = append(block, arith::andi(iteration, one, location)?)?;
                    let wait_reduction = |this: &Self, block: &mut DetachedBlock<'c, 't>| {
                        let previous = append(
                            block,
                            arith::cmpi(iteration, start, IntegerComparisonPredicate::NotEqual, location)?,
                        )?;
                        this.when(block, previous, |block| {
                            let alternate = append(block, arith::xori(phase, one, location)?)?;
                            this.wait_leader(block, released, alternate)
                        })
                    };
                    if let Some(operands) = packed {
                        // Scale copies reuse the preceding reduction's tensor memory columns. Both
                        // blocks must finish reading those columns before the issuer can overwrite them.
                        wait_reduction(this, block)?;
                        let (available, copied, complete) = if mixed {
                            (load0[0], load1[0], projected[0])
                        } else {
                            (transformed, staged[0], projected[1])
                        };
                        this.wait_leader(block, available, phase)?;
                        this.tmem_fence(block, nvvm::Tcgen05FenceKind::After)?;
                        this.issue_encoded_products(block, operands, packed_base, tensor, copied, phase, true)?;

                        // With no early reader, the ordinary projection's commit covers both products.
                        if early || scaled.is_some() {
                            this.commit_collective_product(block, complete, 0b11)?;
                        }
                    }
                    if let Some(operands) = scaled {
                        this.wait_leader(block, ready, phase)?;
                        this.tmem_fence(block, nvvm::Tcgen05FenceKind::After)?;
                        this.issue_encoded_products(block, operands, shared, tensor, staged[1], phase, false)?;
                    } else {
                        let inputs = dense.unwrap();
                        let data_type = inputs.reduction.data_type();

                        // Finish the first projection before the second. The row warps can start on the first result
                        // alone, or wait for the second commit to acquire both results.
                        for pass in (0..products.channels.div_ceil(256)).rev() {
                            for i in usize::from(mixed)..2 {
                                let panels = products.channels / inputs.columns(i);
                                if pass < panels && !(advance && i == 0) {
                                    project(this, block, panels - pass - 1, i, phase)?;
                                }
                            }
                        }

                        if !early {
                            this.wait_leader(block, ready, phase)?;
                        }
                        for (slot, i) in [1, 0].into_iter().enumerate() {
                            this.wait_leader(block, staged[slot], phase)?;
                            if early {
                                this.wait_leader(block, [transformed, ready][slot], phase)?;
                            }
                            this.tmem_fence(block, nvvm::Tcgen05FenceKind::After)?;
                            let output = this.add_offset(block, tensor, SUM_COLUMNS[i])?;
                            let load = &copies.loads()[inputs.updates[i]];
                            let types = [data_type, load.matrix().unwrap().data_type()];
                            let layout = TileLayout::swizzled_matrix(
                                load.output(),
                                128 / halves,
                                inputs.block_columns(),
                                true,
                                types[1],
                            );
                            let input = if split { slots(block, phase)?[i] } else { updates[slot] };
                            for half in 0..halves {
                                let lhs = this.add_offset(block, left[i], half * TILE_BYTES / 4)?;
                                let rhs = this.add_offset(block, input, half * TILE_BYTES / 2)?;
                                this.issue_collective_product(
                                    block, lhs, rhs, output, layout, columns, types, true, false,
                                )?;
                                let barrier = if split && half == 0 { partial[slot] } else { updated[slot] };
                                this.commit_collective_product(block, barrier, 0b11)?;
                            }
                            if advance && slot == 0 {
                                let next = append(block, arith::addi(iteration, one, location)?)?;
                                let more = append(
                                    block,
                                    arith::cmpi(next, count, IntegerComparisonPredicate::NotEqual, location)?,
                                )?;
                                this.when(block, more, |block| {
                                    let alternate = append(block, arith::xori(phase, one, location)?)?;
                                    project(this, block, 0, 0, alternate)
                                })?;
                            }
                        }

                        if !mixed {
                            wait_reduction(this, block)?;
                        }
                        this.tmem_fence(block, nvvm::Tcgen05FenceKind::After)?;
                        let layout = TileLayout::swizzled_matrix(
                            inputs.reduction.input(),
                            128,
                            inputs.block_columns(),
                            true,
                            data_type,
                        );
                        this.issue_collective_product(
                            block,
                            exchange,
                            right,
                            result,
                            layout,
                            columns,
                            [data_type; 2],
                            false,
                            true,
                        )?;
                    }
                    this.commit_collective_product(block, reduced, 0b11)?;
                    this.tmem_fence(block, nvvm::Tcgen05FenceKind::Before)?;
                    Ok(Vec::new())
                })?;
                Ok(())
            })
        })?;

        self.when_active(block, rows, |this, block| {
            for (position, initial) in &products.row_inputs {
                let value = this.initialize_collective_row(block, initial, rank, values)?;
                inputs.push((body.input_ids()[*position], value));
            }

            // Issue the row loads together so independent reads can overlap.
            let mut offset = products.operands.row_offset();
            let mut rows = Vec::new();
            for load in products.operands.row_loads(copies) {
                let address = this.add_offset(block, shared, offset)?;
                inputs.push((load.output().atom(), address));
                rows.push((load, this.shared_pointer_at(block, address)?));
                offset += load.bytes();
            }

            let projection = this.add_offset(block, lane, PROJECTION_COLUMNS[0])?;
            this.product_iterations(block, count, &[], |this, block, iteration, _| {
                let phase = append(block, arith::andi(iteration, one, location)?)?;
                let index = append(block, arith::index_castui(iteration, index_type, location)?)?;
                let counter = body.input_ids()[copies.counter()];
                let data_type = body.atoms()[counter.index()].r#type().as_array_type().unwrap().data_type();
                let r#type = element_type(this.mlir_context, data_type)?;
                inputs.push((counter, append(block, arith::index_castui(index, r#type, location)?)?));
                this.when(block, writers, |block| {
                    if let Some(operands) = packed {
                        this.pack_changing_operands(block, operands, packed_base, copies, captures, index, true)?;
                        this.fence_async_shared(block)?;
                    }
                    for &(load, pointer) in &rows {
                        let source =
                            this.pipeline_window(block, load, |position| captures[position].as_ref().unwrap(), index)?;
                        this.stage_rows(block, &source, pointer)?;
                    }
                    Ok(())
                })?;
                this.warp_barrier(block, 1, 256)?;
                if packed.is_some() {
                    let signal = if mixed { load0[0] } else { transformed };
                    this.when(block, first, |block| this.signal_leader(block, signal))?;
                }
                let [first_projection, complete] = projected;
                this.await_transfer(block, if early { first_projection } else { complete }, phase)?;
                this.tmem_fence(block, nvvm::Tcgen05FenceKind::After)?;
                if let Some(operands) = scaled {
                    this.when(block, writers, |block| {
                        this.pack_changing_operands(block, operands, shared, copies, captures, index, false)
                    })?;
                }
                this.publish_collective_rows(
                    block,
                    body,
                    &products.rows,
                    &inputs,
                    projection,
                    rank,
                    left[0],
                    left[1],
                    exchange,
                    early.then_some((transformed, complete, phase)),
                    scales,
                )?;
                this.tmem_fence(block, nvvm::Tcgen05FenceKind::Before)?;
                if scaled.is_some() {
                    this.fence_async_shared_space(block, nvvm::SharedSpace::Cluster)?;
                } else {
                    this.fence_async_shared(block)?;
                }
                this.warp_barrier(block, 1, 256)?;
                this.when(block, first, |block| {
                    if let Some(layout) = &layout {
                        this.exchange_rows(block, rank, left[0], exchange, received, phase, layout.half / 2)?;
                    }
                    this.signal_leader(block, ready)
                })?;
                if scaled.is_some() {
                    // The changing matrices and both orientations of the transformed rows share
                    // a single slot. Their last consumer is the streamed reduction.
                    this.await_transfer(block, reduced, phase)?;
                    this.tmem_fence(block, nvvm::Tcgen05FenceKind::After)?;
                }
                Ok(Vec::new())
            })?;
            Ok(())
        })?;

        self.when_active(block, reductions, |this, block| {
            this.product_iterations(block, count, &[], |this, block, iteration, _| {
                let phase = append(block, arith::andi(iteration, one, location)?)?;
                let index = append(block, arith::index_castui(iteration, index_type, location)?)?;
                let full =
                    this.pipeline_store_window(block, &copies.stores()[0], |i| captures[i].as_ref().unwrap(), index)?;
                let destination = this.window(block, &full, &[zero, first_channel], &[128, columns])?;
                this.await_transfer(block, reduced, phase)?;
                this.tmem_fence(block, nvvm::Tcgen05FenceKind::After)?;
                this.reduce_collective_product(
                    block,
                    products.reduction,
                    &destination,
                    result,
                    rank,
                    reduction_slots,
                    released,
                    reducer,
                )?;
                Ok(Vec::new())
            })?;
            this.wait_collective_reductions(block, reducer, false)
        })?;

        self.barrier(block)?;
        self.when_active(block, rows, |this, block| {
            this.tmem_fence(block, nvvm::Tcgen05FenceKind::After)?;
            for (i, update) in products.updates.iter().enumerate() {
                let address = this.add_offset(block, lane, SUM_COLUMNS[i])?;
                this.store_collective_output(block, address, rank, first_channel, &update.output, values)?;
            }
            this.tmem_fence(block, nvvm::Tcgen05FenceKind::Before)
        })?;
        self.when(block, first, |block| {
            for barrier in barriers.into_iter() {
                self.invalidate_signal(block, barrier)?;
            }
            Ok(())
        })?;
        self.tmem_release_columns(block, tensor, TENSOR_COLUMNS)
    }

    /// Sends one quadrant of this block's transformed rows to the peer and waits for the one that the peer sends.
    ///
    /// The 64 rows of each block consist of two contiguous quadrants with 64 columns each. The caller has already
    /// stored the diagonal quadrant (i.e., the one whose columns have the same range as the block's rows) in the local
    /// exchange tile. This function copies the other one into the exchange tile of the peer. The copies in both
    /// directions must complete before the reduction reads the tiles, so the caller signals the matrix warp only
    /// afterward. A single thread per block runs the emitted operations.
    ///
    /// # Parameters
    ///
    ///   - `block`: MLIR block that receives the operations.
    ///   - `rank`: Cluster rank of this block as a 32-bit integer.
    ///   - `source`: Shared memory address of this block's 64 rows, in bytes.
    ///   - `exchange`: Shared memory address of the exchange tile, in bytes. Its offset is equal in both blocks.
    ///   - `received`: Local completion barrier for the incoming quadrant.
    ///   - `phase`: Parity of the barrier phase to wait for.
    ///   - `bytes`: Size of one quadrant in bytes.
    #[allow(clippy::too_many_arguments)]
    fn exchange_rows(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        rank: KernelValue<'c, 't>,
        source: KernelValue<'c, 't>,
        exchange: KernelValue<'c, 't>,
        received: KernelValue<'c, 't>,
        phase: KernelValue<'c, 't>,
        bytes: usize,
    ) -> Result<(), Error> {
        let location = self.location;
        let one = self.integer(block, 32, 1)?;
        let peer = append(block, arith::xori(rank, one, location)?)?;
        let bytes = self.integer(block, 32, bytes as u64)?;
        let source = self.row_major_index(block, peer, bytes, source)?;
        let source = self.shared_pointer_at(block, source)?;
        let destination = self.row_major_index(block, rank, bytes, exchange)?;
        let destination = self.shared_pointer_at(block, destination)?;
        let pointer = self.mlir_context.llvm_pointer_type(7)?;
        let destination = append(block, nvvm::mapa(&[destination, peer], &[pointer.as_ref()], &[], false, location)?)?;
        let barrier = self.mapped_barrier(block, received, peer)?;
        self.expect_transfer(block, received, bytes)?;
        block.append_operation(nvvm::cp_async_bulk_shared_cluster_shared_cta(
            &[destination, source, barrier, bytes],
            &[],
            &[],
            false,
            location,
        )?)?;
        self.await_transfer(block, received, phase)
    }
}
