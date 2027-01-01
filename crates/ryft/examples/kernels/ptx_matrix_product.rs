//! Accumulate a Gram matrix on B200 with tensor cores and a kernel written at the level of PTX instructions.
//!
//! For `BF16` samples X with shape `[samples, features]`, the kernel computes `G ← G + XᵀX` in `F32`. G is symmetric,
//! so the kernel changes only the elements on and below the diagonal. Statistics of this kind appear in least squares,
//! whitening and second-order optimizers. The example is a guide to the parts of [`ryft::cuda::kernels::ptx`] that a
//! kernel around matrix products needs: roles that overlap copies, products and scalar work, transaction barriers
//! between them, and tensor memory.
//!
//! The kernel also writes the elements above the diagonal, but it adds -0 to them, which changes no number. Only the
//! bits of a NaN can change there. Nothing else may write G while the kernel runs.
//!
//! # Tiles
//!
//! Tensor cores (`tcgen05` in PTX) are the matrix units of a processor. One of their instructions multiplies two
//! operands and sums over 16 samples. The result stays in tensor memory, a separate memory of the processor with 128
//! rows and 512 columns of `F32` values, and later instructions can add to it.
//!
//! Two blocks on neighboring processors form a cluster and compute one tile of 256 rows and 512 columns. The left
//! operand of a block consists of the 128 features of its rows. The right operand consists of the 512 features of the
//! columns, which both blocks need. Each block therefore loads one half of the right operand from device memory and
//! multicasts it, i.e. one copy fills the shared memory of both blocks:
//!
//! ```text
//!                               right operand
//!                        ┌─────────────┬─────────────┐
//!                        │  loaded by  │  loaded by  │                    column of G
//!                        │   block 0   │   block 1   │                    0      512    1024
//!                        └─────────────┴─────────────┘                0  ┌──────┐
//!      left operand            tile of G                                 │ tile │
//!   ┌───────────────┐    ┌─────────────┬─────────────┐              256  ├──────┤
//!   │ rows   0..128 │    │  product 0  │  product 1  │  block 0          │ tile │
//!   ├───────────────┤    ├─────────────┼─────────────┤              512  ├──────┼──────┐
//!   │ rows 128..256 │    │  product 0  │  product 1  │  block 1          │ tile │ tile │
//!   └───────────────┘    └─────────────┴─────────────┘              768  ├──────┼──────┤
//!                        0..256         256..512                         │ tile │ tile │
//!                                                                  1024  └──────┴──────┘
//! ```
//!
//! Both operands are parts of the same array. [`MatrixOrder::Outer`] lets the tensor cores read it with the features
//! along the rows of shared memory, so nothing has to transpose X. Incomplete tiles need no special case. The copies
//! fill elements outside X with zeros and skip rows below G. Columns behind the end of a row lie above the diagonal,
//! where the kernel adds -0.
//!
//! # Roles
//!
//! One warp loads chunks of 32 samples into a ring of slots, one warp issues products, and four warps move finished
//! results to G. The picture shows the transaction barriers that connect them. A transaction barrier counts: it
//! completes after a given number of arrivals and bytes, and threads, copies and matrix products can all arrive. A named
//! barrier only joins warps. Use it when all of them have to be at the same point.
//!
//! ```text
//!   Load                      Matrix                                Accumulate
//!   ────                      ──────                                ──────────
//!   wait chunks.empty ◀─┐     wait result_empty ◀─────────────┐
//!   copy a chunk        │     for each chunk                  │
//!        │              │       wait chunks.full              │
//!        └ chunks.full ─┼────▶  issue the products            │
//!                       └─────  commit to chunks.empty        │
//!                             commit to result_full ────────┐ │
//!                                                           └─┼───▶ wait result_full
//!                                                             │     for each piece of 16 columns
//!                                                             │       load from tensor memory
//!                                                             │       clear above the diagonal
//!                                                             │       add to G with a bulk copy
//!                                                             └──── arrive at result_empty
//! ```
//!
//! - _Commit_ asks the tensor cores to arrive at a barrier when they have finished the products so far, so no thread
//!   has to wait for them.
//! - Each barrier completes again and again, e.g. once for each chunk in a slot. One such round is a generation,
//!   and a [`Cursor`] names the generation for which a role waits next. [`Cursor::new`] waits for the first arrivals.
//!   Slots start empty, so waits for them begin with [`Cursor::released`], whose first round returns at once.
//! - Copies and products run asynchronously. One elected thread issues them for its warp, and the other threads follow
//!   the same loops and waits, which keeps the warp together.
//! - The copies of a chunk also reach the other block, so a slot is empty only when the products of both blocks have
//!   finished with it.
//!
//! # Schedule
//!
//! The host lists the tiles and passes the list to the kernel. Cluster `i` of `n` computes tiles `i`, `i + n` and so
//! on. All clusters read the same samples at about the same time, so tiles that share features also share the reads
//! from device memory. `Shape::tiles` keeps such tiles together. Without this grouping (i.e., row by row), the large
//! product below took 5% longer.
//!
//! # Running the Example
//!
//! ```bash
//! cargo run --release -p ryft --no-default-features --features ptx --example kernels_ptx_matrix_product
//! ```
//!
//! The program checks the kernel and prints its resources, which needs neither a GPU nor the CUDA toolkit. With a B200
//! it then compares the result for a shape with incomplete tiles with a computation on the host, and measures a large
//! product. The launcher rejects GPUs of other architectures. Set `RYFT_PTXAS` to select an assembler.
//!
//! On several B200s the large product reached 1.46 to 1.54 PFLOP/s, counting one multiplication and one addition per
//! sample for each element on or below the diagonal. The power limit keeps the clock below its maximum. The same
//! products without any copies reached 1.83 to 1.88 PFLOP/s. The 1,332 tiles divide evenly among the 74 clusters.
//! With one feature more, the rate drops to 1.22 PFLOP/s because the last round is mostly idle. Small products spend
//! most of their time on the launch and the first loads (e.g., 0.05 PFLOP/s for 1,024 samples and features).

#[path = "ptx_device.rs"]
mod device;

use std::array::from_fn;
use std::error::Error;
use std::iter::repeat;
use std::time::Instant;

use ryft::cuda::kernels::ptx::{
    Assembler, Axis, BF16, Carried, Cursor, Error as KernelError, Global, KernelBuilder, KernelSignature, MatrixOrder,
    MatrixProduct, NamedBarrier, Pipeline, Pointer, Program, Shared, SharedMatrix, SharedMatrixLayout, SpecialRegister,
    Target, TensorColumns, TensorCoreGroup, TensorFence, TensorMemory, TensorTiles, TransactionBarriers, Value,
    VerifiedProgram, WarpLayout,
};
use ryft::cuda::{
    CudaDevicePointer, CudaKernelLaunch, CudaKernelLauncher, CudaScalarType, CudaTensorMapL2Promotion,
    CudaTensorMapLayout, CudaTensorMapSwizzle, CudaVersion,
};

use device::{Device, NoDevice};

/// Processors of a B200, each of which holds one block.
const PROCESSORS: u32 = 148;

/// Pairs of `BF16` elements that the tensor cores of a processor multiply and add in one clock cycle.
const PROCESSOR_PRODUCTS: u32 = 4096;

/// Highest clock rate of the processors of a B200 in Hz.
const MAXIMUM_CLOCK: f64 = 1.965e9;

/// Blocks in a cluster.
const CLUSTER_BLOCKS: u32 = 2;

/// Mask that selects every block of a cluster.
const ALL_BLOCKS: u16 = (1 << CLUSTER_BLOCKS) - 1;

/// Rows of G that a block computes, which are also the rows of tensor memory. A thread can load only the row that
/// belongs to it, so [`Role::Accumulate`] needs one thread for each of them.
const BLOCK_ROWS: u32 = 128;

/// Rows of G in a tile.
const TILE_ROWS: u32 = CLUSTER_BLOCKS * BLOCK_ROWS;

/// Columns of G in a tile. Their `F32` results fill the 512 columns of tensor memory.
const TILE_COLUMNS: u32 = 512;

/// Largest number of columns that one product can have.
const PRODUCT_COLUMNS: u32 = 256;

/// Products side by side in a tile.
const PRODUCTS: usize = (TILE_COLUMNS / PRODUCT_COLUMNS) as usize;

/// Samples in a slot.
const CHUNK_SAMPLES: u32 = 32;

/// Features in a panel, whose rows of 128 bytes are the longest that a swizzle supports. A swizzle permutes the pieces
/// of 16 bytes in each row, so that a column of the panel is spread over the banks of shared memory. The copies write
/// this order, and the tensor cores expect it.
const PANEL_FEATURES: u32 = 64;

/// Elements in a panel.
const PANEL_ELEMENTS: u32 = PANEL_FEATURES * CHUNK_SAMPLES;

/// Panels of the left operand, which come first in a slot.
const LEFT_PANELS: u32 = BLOCK_ROWS / PANEL_FEATURES;

/// Panels of the right operand, which follow those of the left one.
const RIGHT_PANELS: u32 = TILE_COLUMNS / PANEL_FEATURES;

/// Elements in a slot.
const SLOT_ELEMENTS: u32 = (LEFT_PANELS + RIGHT_PANELS) * PANEL_ELEMENTS;

/// Slots for chunks. Five fit into shared memory. Three are too few to hide the latency of the loads.
const SLOTS: usize = 5;

/// Columns of G that one bulk copy updates.
const COPY_COLUMNS: u32 = 16;

/// Buffers for these copies. One of them can fill while the other one drains.
const COPY_BUFFERS: u32 = 2;

/// Features along each side of the square regions of G that the schedule completes one after another. A complete
/// region has 72 tiles, nearly one for each of the 74 clusters.
const REGION_FEATURES: u32 = 3072;

/// Task of a group of warps.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum Role {
    /// Moves results from tensor memory to G.
    Accumulate,

    /// Issues the products.
    Matrix,

    /// Copies samples into shared memory.
    Load,
}

/// Extents of X.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct Shape {
    /// Number of samples.
    samples: u32,

    /// Number of features.
    features: u32,
}

impl Shape {
    /// Largest supported number of samples or features. The kernel has no such limit, but up to this number of samples
    /// all sums in [`Problem::check`] are exact.
    const MAXIMUM_EXTENT: u32 = 1 << 16;

    /// Creates a shape. The extents need not be multiples of anything.
    ///
    /// # Errors
    ///
    /// Returns an error if an extent is zero or exceeds [`Self::MAXIMUM_EXTENT`].
    fn new(samples: u32, features: u32) -> Result<Self, String> {
        for extent in [samples, features] {
            if !(1..=Self::MAXIMUM_EXTENT).contains(&extent) {
                return Err(format!("an extent must be between 1 and {}, got {}", Self::MAXIMUM_EXTENT, extent));
            }
        }

        Ok(Self { samples, features })
    }

    /// Returns the distance between consecutive rows of X and of G in elements. Tensor maps need multiples of 16 bytes.
    fn stride(self) -> u32 {
        self.features.next_multiple_of(8)
    }

    /// Returns the first row and column of every tile that contains elements on or below the diagonal.
    fn tiles(self) -> Vec<[u32; 2]> {
        let rows = (0..self.features).step_by(TILE_ROWS as usize);
        let tiles =
            rows.flat_map(|row| (0..row + TILE_ROWS).step_by(TILE_COLUMNS as usize).map(move |column| [row, column]));
        let mut tiles = tiles.collect::<Vec<_>>();
        tiles.sort_by_key(|tile| (tile.map(|feature| feature / REGION_FEATURES), *tile));
        tiles
    }

    /// Returns the number of blocks along each axis of the launch, which is at most one for each processor.
    fn grid(self) -> [u32; 3] {
        let tiles = self.tiles().len() as u32;
        [CLUSTER_BLOCKS * tiles.min(PROCESSORS / CLUSTER_BLOCKS), 1, 1]
    }

    /// Describes X to the copy hardware as panels of [`PANEL_FEATURES`] by [`CHUNK_SAMPLES`] elements.
    fn samples_map(self) -> CudaTensorMapLayout {
        let extents = [self.features, self.samples].map(u64::from);
        let tile = [PANEL_FEATURES, CHUNK_SAMPLES];
        CudaTensorMapLayout::new(CudaScalarType::BF16, extents, [u64::from(self.stride()) * 2], tile)
            .with_swizzle(CudaTensorMapSwizzle::Bytes128)
            .with_l2_promotion(CudaTensorMapL2Promotion::Bytes128)
    }

    /// Describes G to the copy hardware as pieces of [`COPY_COLUMNS`] by [`BLOCK_ROWS`] elements. They have no
    /// swizzle, because one did not make large products faster.
    fn gram_map(self) -> CudaTensorMapLayout {
        let extents = [self.features; 2].map(u64::from);
        let tile = [COPY_COLUMNS, BLOCK_ROWS];
        CudaTensorMapLayout::new(CudaScalarType::F32, extents, [u64::from(self.stride()) * 4], tile)
    }
}

/// Values and resources that the roles of a block share.
#[derive(Copy, Clone)]
struct Block<'k> {
    /// Builder that records the kernel.
    k: KernelBuilder<'k>,

    /// Rank of the block in its cluster.
    rank: Value<'k, u32>,

    /// Number of samples.
    samples: Value<'k, u32>,

    /// First row and column of every tile.
    tiles: Pointer<'k, Global, u32>,

    /// Number of tiles.
    tile_count: Value<'k, u32>,

    /// Slots with the operands for [`CHUNK_SAMPLES`] samples each. A slot is empty once no block of the cluster reads it
    /// anymore. It starts at a multiple of 1,024 bytes, after which the pattern of the swizzle repeats.
    chunks: Pipeline<'k, BF16, SLOTS>,

    /// Results on their way to G.
    copies: Pointer<'k, Shared, f32>,

    /// Tensor memory of the processor.
    memory: TensorMemory<'k>,

    /// Columns of tensor memory that hold the result of each product.
    results: [TensorColumns<'k, f32>; PRODUCTS],

    /// Barrier for the warps that use tensor memory. They join once behind its allocation and once before its release.
    memory_users: NamedBarrier<'k>,

    /// Barrier for the warps of [`Role::Accumulate`].
    accumulators: NamedBarrier<'k>,

    /// Completes when tensor memory holds the result of a product for all samples. `with_release` tells the verifier
    /// that the next result has to wait for [`Self::result_empty`].
    result_full: TransactionBarriers<'k, PRODUCTS>,

    /// Completes when every row of a result has left tensor memory.
    result_empty: TransactionBarriers<'k, PRODUCTS>,
}

impl<'k> Block<'k> {
    /// Declares the resources of a block. The arrival counts are the numbers of blocks, threads or copies that must
    /// report before a barrier completes.
    fn new(
        k: KernelBuilder<'k>,
        samples: Value<'k, u32>,
        tiles: Pointer<'k, Global, u32>,
        tile_count: Value<'k, u32>,
    ) -> Self {
        let memory = k.tensor_memory(TensorCoreGroup::Block);
        let chunk_empty = k.transaction_barriers(CLUSTER_BLOCKS);
        let result_empty = k.transaction_barriers(BLOCK_ROWS);
        Self {
            k,
            rank: k.special(SpecialRegister::ClusterBlockRank),
            samples,
            tiles,
            tile_count,
            chunks: Pipeline::new(k, SLOT_ELEMENTS, 1024, k.transaction_barriers(1), chunk_empty),
            copies: k.shared(COPY_BUFFERS * BLOCK_ROWS * COPY_COLUMNS, 128),
            memory,
            results: from_fn(|product| product as u32 * PRODUCT_COLUMNS)
                .map(|first| memory.columns(first..first + PRODUCT_COLUMNS)),
            memory_users: k.named_barrier([Role::Accumulate, Role::Matrix]),
            accumulators: k.named_barrier([Role::Accumulate]),
            result_full: k.transaction_barriers(1).with_release(result_empty),
            result_empty,
        }
    }

    /// Repeats `body` for every tile of the cluster with the first row of this block and the first column. Every role
    /// calls this function, so all of them process the same tiles in the same order.
    fn for_each_tile<S: Carried<'k> + Copy>(&self, state: S, body: impl FnOnce([Value<'k, u32>; 2], S) -> S) -> S {
        let first = self.k.special(SpecialRegister::ClusterIndex(Axis::X));
        let (_, state) = self.k.repeat((first, state), |iteration, (index, state)| {
            iteration.exit_when(index.greater_than_or_equal(self.tile_count), (index, state));
            let [row, column] = self.tiles.offset(index * 2).load_vector();
            let state = body([row + self.rank * BLOCK_ROWS, column], state);
            (index + self.k.special(SpecialRegister::ClusterCount(Axis::X)), state)
        });

        state
    }

    /// Repeats `body` for the first sample of every chunk.
    fn for_each_chunk<S: Carried<'k> + Copy>(&self, state: S, body: impl FnOnce(Value<'k, u32>, S) -> S) -> S {
        let (_, state) = self.k.repeat((self.k.value(0u32), state), |iteration, (sample, state)| {
            iteration.exit_when(sample.greater_than_or_equal(self.samples), (sample, state));
            (sample + CHUNK_SAMPLES, body(sample, state))
        });

        state
    }

    /// Loads the operands of all tiles.
    fn load(&self, panels: TensorTiles<'k, BF16, 2>) {
        let k = self.k;

        // This holds in one thread of the warp, which acts for all 32.
        let leader = k.elect();
        let empty = self.for_each_tile(Cursor::released(k), |[row, column], empty| {
            self.for_each_chunk(empty, |sample, empty| {
                let next = self.chunks.empty().wait(empty);
                let (chunk, full) = (self.chunks.buffer(empty), self.chunks.full().slot(empty));

                k.when(leader, || {
                    // The panels that the other block sends count as well.
                    full.arrive_expecting((LEFT_PANELS + RIGHT_PANELS) * panels.bytes());
                    for panel in 0..LEFT_PANELS {
                        let start = [row + panel * PANEL_FEATURES, sample];
                        panels.load(start, chunk.offset(panel * PANEL_ELEMENTS), full);
                    }

                    // The rank decides which half of the right operand this block sends.
                    const HALF: u32 = RIGHT_PANELS / CLUSTER_BLOCKS;
                    let half_column = column + self.rank * (HALF * PANEL_FEATURES);
                    let half = chunk.offset((self.rank * HALF + LEFT_PANELS) * PANEL_ELEMENTS);

                    for panel in 0..HALF {
                        let start = [half_column + panel * PANEL_FEATURES, sample];
                        panels.load_multicast(start, half.offset(panel * PANEL_ELEMENTS), full, ALL_BLOCKS);
                    }
                });

                next
            })
        });

        // The other block still arrives at the barriers of this one, so their memory must stay valid until then.
        self.chunks.drain(empty);
    }

    /// Issues the products of all tiles. The tensor cores run them in order while the warp continues.
    fn multiply(&self) {
        let k = self.k;
        self.memory.allocate();

        // The accumulating warps may use tensor memory from here on.
        self.memory_users.join();

        let leader = k.elect();
        let product = MatrixProduct::new(TensorCoreGroup::Block, BLOCK_ROWS, PRODUCT_COLUMNS);
        self.for_each_tile((Cursor::new(k), Cursor::released(k)), |_, (full, results)| {
            // The barriers of both products share a cursor. It advances below, once per tile, so the results of these
            // waits are not needed.
            for index in 0..PRODUCTS as u32 {
                let _ = self.result_empty.at(index).wait(results);
            }

            // The first product of a tile overwrites its result, and all later ones add to it.
            let (full, _) = self.for_each_chunk((full, k.predicate(false)), |_, (full, is_later_chunk)| {
                // The fence keeps the products behind this wait and, for the first chunk, behind those for the results.
                let next = self.chunks.full().wait(full);
                k.tensor_fence(TensorFence::AfterSynchronization);

                let left = operand(self.chunks.buffer(full), BLOCK_ROWS);
                for (index, columns) in self.results.into_iter().enumerate() {
                    let first_panel = LEFT_PANELS + index as u32 * (PRODUCT_COLUMNS / PANEL_FEATURES);
                    let right = operand(self.chunks.buffer(full).offset(first_panel * PANEL_ELEMENTS), PRODUCT_COLUMNS);
                    for step in 0..operand_layout(BLOCK_ROWS).steps() {
                        let accumulate = if step == 0 { is_later_chunk } else { k.predicate(true) };
                        k.when(leader, || product.issue(columns, left.step(step), right.step(step), accumulate));
                    }
                }

                // The slots of both blocks lose a reader once all products so far have finished.
                k.when(leader, || self.memory.commit_to_blocks(self.chunks.empty().slot(full), ALL_BLOCKS));
                (next, k.predicate(true))
            });

            for index in 0..PRODUCTS as u32 {
                k.when(leader, || self.memory.commit(self.result_full.at(index)));
            }

            (full, results.next())
        });

        // All loads from tensor memory have finished behind this join.
        self.memory_users.join();
        self.memory.release();
    }

    /// Adds the results of all tiles to G.
    fn accumulate(&self, pieces: TensorTiles<'k, f32, 2>) {
        const COLUMNS: usize = COPY_COLUMNS as usize;

        let k = self.k;
        self.memory_users.join();
        let leader = k.special(SpecialRegister::WarpIndex).equal(0) & k.elect();
        let thread = k.special(SpecialRegister::ThreadIndex);
        let buffered_row = self.copies.offset(thread * COPY_COLUMNS);
        self.for_each_tile(Cursor::new(k), |[row, column], results| {
            for (index, columns) in self.results.into_iter().enumerate() {
                // The cursor is shared here as well. The fence keeps the loads from tensor memory behind the wait.
                let _ = self.result_full.at(index as u32).wait(results);
                k.tensor_fence(TensorFence::AfterSynchronization);

                let product_column = column + index as u32 * PRODUCT_COLUMNS;
                for piece in 0..PRODUCT_COLUMNS / COPY_COLUMNS {
                    // Adding -0 changes no number, so elements above the diagonal keep their values.
                    let first_column = product_column + piece * COPY_COLUMNS;
                    let sums = columns.load::<COLUMNS>(piece * COPY_COLUMNS);
                    let masked: [_; COLUMNS] = from_fn(|offset| {
                        let is_stored = (first_column + offset as u32).less_than_or_equal(row + thread);
                        is_stored.select(sums[offset], -0f32)
                    });

                    // The latest copy uses the other buffer, so only the one before it has to finish. Only the leader
                    // has copies to wait for, and the join makes the other threads wait for it.
                    k.wait_for_bulk_reads(COPY_BUFFERS - 1);
                    self.accumulators.join();
                    let buffer = piece % COPY_BUFFERS * (BLOCK_ROWS * COPY_COLUMNS);

                    for (offset, vector) in (0..).step_by(4).zip(masked.as_chunks::<4>().0) {
                        buffered_row.offset(buffer + offset).store_vector(*vector);
                    }

                    // One thread copies the rows of all threads, so it needs their finished stores. The proxy fence
                    // orders the stores of each thread before later copies, and the join extends this to the thread
                    // that copies.
                    //
                    // The addition is atomic, but tiles do not overlap, so it only saves a load of G. Each copy forms
                    // its own bulk group, because the wait above counts groups.
                    k.proxy_fence();
                    self.accumulators.join();
                    k.when(leader, || pieces.add(self.copies.offset(buffer), [first_column, row]));
                    k.commit_bulk_group();
                }

                // The next products may overwrite the columns once the loads have finished. The fence keeps the
                // arrival behind the loads.
                k.wait_for_tensor_loads();
                k.tensor_fence(TensorFence::BeforeSynchronization);
                self.result_empty.at(index as u32).arrive();
            }

            results.next()
        });

        // G is complete only once the copies have written it. PTX does not promise that the end of the kernel waits for
        // them.
        k.wait_for_bulk_writes(0);
        self.memory_users.join();
    }
}

/// Arrays of one problem on a device. The samples are small integers, so after one run every sum is exact in `F32`.
struct Problem<'d> {
    /// Device that owns the arrays.
    device: &'d Device,

    /// Extents of X.
    shape: Shape,

    /// Array X.
    samples: CudaDevicePointer<'d>,

    /// Array G.
    gram: CudaDevicePointer<'d>,

    /// First row and column of every tile.
    tiles: CudaDevicePointer<'d>,
}

impl<'d> Problem<'d> {
    /// Uploads the samples, the initial values of G and the list of tiles.
    fn new(device: &'d Device, shape: Shape) -> Result<Self, Box<dyn Error>> {
        let stride = shape.stride() as usize;
        let mut samples = vec![0; shape.samples as usize * stride * 2];
        for (sample, row) in (0..).zip(samples.chunks_exact_mut(stride * 2)) {
            for (feature, element) in (0..shape.features).zip(row.as_chunks_mut::<2>().0) {
                // The upper half of an `F32` encoding is the `BF16` encoding of these integers.
                let [_, _, low, high] = Self::sample(sample, feature).to_le_bytes();
                *element = [low, high];
            }
        }

        let columns = 0..stride as u32;
        let gram = (0..shape.features).flat_map(|row| columns.clone().map(move |column| Self::initial(row, column)));
        let gram = gram.flat_map(f32::to_le_bytes).collect::<Vec<_>>();
        let tiles = shape.tiles().into_iter().flatten().flat_map(u32::to_le_bytes).collect::<Vec<_>>();

        let upload = |bytes: &[u8]| -> Result<_, Box<dyn Error>> {
            let pointer = device.allocate(bytes.len())?;
            device.write(pointer, bytes)?;
            Ok(pointer)
        };

        Ok(Self { device, shape, samples: upload(&samples)?, gram: upload(&gram)?, tiles: upload(&tiles)? })
    }

    /// Returns an element of X, which is a pseudorandom integer between -15 and 15.
    fn sample(sample: u32, feature: u32) -> f32 {
        let bits = sample.wrapping_mul(0x9e37_79b9) ^ feature.wrapping_mul(0x85eb_ca6b);
        ((bits.wrapping_mul(0xc2b2_ae35) >> 16) % 31) as f32 - 15.0
    }

    /// Returns the initial value of an element of G or of the padding between its rows. The values include -0, which
    /// would become +0 if the kernel added +0 to it.
    fn initial(row: u32, column: u32) -> f32 {
        let value = Self::sample(column, row);
        if value == 0.0 { -0.0 } else { value }
    }

    /// Runs the kernel `count` times and returns the mean time of a run in seconds.
    fn run(&self, program: &VerifiedProgram, count: u32) -> Result<f64, Box<dyn Error>> {
        let image = Assembler::from_env().assemble(program, self.shape.grid())?;
        let mut launcher = CudaKernelLauncher::new(CudaVersion::CUDA_13_0)?;
        let arguments = vec![
            launcher.encode_tensor_map(self.samples, &self.shape.samples_map())?.into(),
            launcher.encode_tensor_map(self.gram, &self.shape.gram_map())?.into(),
            self.tiles.into(),
            self.shape.samples.into(),
            (self.shape.tiles().len() as u32).into(),
        ];

        let launch = CudaKernelLaunch::new(self.device.stream(), arguments);

        // SAFETY: The image comes from a verified program. Nothing checks that the tensor maps agree with it, so they
        // use the element types, tile extents and swizzles of the kernel. The arrays have the extents of the shape,
        // and the last argument is the length of the list of tiles. The device keeps its context current on this
        // thread and outlives the launches, and nothing captures a graph.
        let seconds = unsafe {
            launcher.prepare(image.artifact(), &launch)?;
            self.device.synchronize()?;
            let start = Instant::now();

            for _ in 0..count {
                launcher.launch(image.artifact(), &launch)?;
            }

            self.device.synchronize()?;
            let seconds = start.elapsed().as_secs_f64();
            launcher.shutdown()?;
            seconds
        };

        Ok(seconds / f64::from(count))
    }

    /// Compares every `step`-th row of G after one run with the exact result, bit by bit.
    ///
    /// # Errors
    ///
    /// Returns an error that names the first element that differs.
    fn check(&self, step: usize) -> Result<(), Box<dyn Error>> {
        let stride = self.shape.stride() as usize;
        let gram = self.device.read(self.gram, self.shape.features as usize * stride * 4)?;
        for (row, actual) in (0..).zip(gram.chunks_exact(stride * 4)).step_by(step) {
            let mut sums = vec![0f32; row as usize + 1];
            for sample in 0..self.shape.samples {
                let left = Self::sample(sample, row);
                for (column, sum) in (0..).zip(&mut sums) {
                    *sum += left * Self::sample(sample, column);
                }
            }

            // Elements above the diagonal and the padding must keep their initial values.
            let sums = sums.into_iter().map(Some).chain(repeat(None));
            let expected = (0..).zip(sums).map(|(column, sum)| Self::initial(row, column) + sum.unwrap_or(-0.0));
            for (column, (actual, expected)) in actual.as_chunks::<4>().0.iter().zip(expected).enumerate() {
                let actual = f32::from_le_bytes(*actual);
                if actual.to_bits() != expected.to_bits() {
                    return Err(format!("G[{row}, {column}] is {actual} instead of {expected}").into());
                }
            }
        }

        Ok(())
    }
}

/// Returns how an operand with the given number of features lies in a slot, which is the way in which the copies write
/// panels. Each row of shared memory holds features of one sample.
const fn operand_layout(features: u32) -> SharedMatrixLayout {
    SharedMatrixLayout::new(MatrixOrder::Outer, CudaTensorMapSwizzle::Bytes128, features, CHUNK_SAMPLES)
}

/// Views consecutive panels as an operand of the tensor cores. The address depends on the slot, and `broadcast` shows
/// the assembler that all threads of the warp hold the same one, which the products need.
fn operand<'k>(panels: Pointer<'k, Shared, BF16>, features: u32) -> SharedMatrix<'k, BF16> {
    SharedMatrix::new(panels, operand_layout(features)).broadcast()
}

/// Traces and checks the kernel. The program does not depend on the shape, which is an argument of the launch.
fn program() -> Result<VerifiedProgram, KernelError> {
    let mut signature = KernelSignature::new("gram_matrix");
    let samples_map = signature.tensor_map("samples");
    let gram_map = signature.tensor_map("gram");
    let tiles = signature.pointer::<u32>("tiles", 8);
    let sample_count = signature.scalar::<u32>("sample_count");
    let tile_count = signature.scalar::<u32>("tile_count");

    // The thread index names the row of tensor memory, so the accumulating warps come first. Six warps fit with any
    // number of registers, so the layout requests none.
    let layout = WarpLayout::new()
        .with_role(0..4, Role::Accumulate)
        .with_role(4..5, Role::Matrix)
        .with_role(5..6, Role::Load)
        .with_blocks_per_cluster(CLUSTER_BLOCKS);
    let program = Program::trace(&signature, &layout, |k| {
        let block = Block::new(k, k.parameter(sample_count), k.parameter(tiles), k.parameter(tile_count));
        k.initialize_transaction_barriers();
        k.on(Role::Accumulate, || block.accumulate(k.parameter(gram_map).tiles([COPY_COLUMNS, BLOCK_ROWS])));
        k.on(Role::Matrix, || block.multiply());
        k.on(Role::Load, || block.load(k.parameter(samples_map).tiles([PANEL_FEATURES, CHUNK_SAMPLES])));
        Ok(())
    })?;

    program.verify(Target::Sm100a)
}

fn main() -> Result<(), Box<dyn Error>> {
    let program = program()?;
    let resources = program.resources();
    println!(
        "{}: {} blocks per cluster, {} threads per block, {} bytes of shared memory, PTX {}",
        program.signature().name(),
        resources.blocks_per_cluster(),
        resources.threads(),
        resources.shared_bytes(),
        program.emit(None)?.version(),
    );

    let device = match Device::new() {
        Ok(device) if device.target()? == Target::Sm100a => device,
        Ok(_) => {
            println!("The kernel did not run because it needs a B200");
            return Ok(());
        }
        Err(error) if error.is::<NoDevice>() => {
            println!("The kernel did not run because {error}");
            return Ok(());
        }
        Err(error) => return Err(error),
    };

    let shape = Shape::new(1000, 777)?;
    let problem = Problem::new(&device, shape)?;
    problem.run(&program, 1)?;
    problem.check(1)?;
    println!("{} samples with {} features: the result is exact", shape.samples, shape.features);

    let shape = Shape::new(16384, 18432)?;
    let problem = Problem::new(&device, shape)?;
    problem.run(&program, 1)?;
    problem.check(4001)?;
    let seconds = problem.run(&program, 500)?;

    // Each of the `features * (features + 1) / 2` elements needs one multiplication and one addition per sample.
    let [samples, features] = [shape.samples, shape.features].map(f64::from);
    let rate = samples * features * (features + 1.0) / seconds;
    let peak = 2.0 * f64::from(PROCESSORS * PROCESSOR_PRODUCTS) * MAXIMUM_CLOCK;
    println!(
        "{} samples with {} features: {:.2} ms, {:.2} PFLOP/s, {:.0}% of the {:.2} PFLOP/s that the tensor \
         cores reach at their maximum clock",
        samples,
        features,
        seconds * 1e3,
        rate / 1e15,
        100.0 * rate / peak,
        peak / 1e15,
    );

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_shape_new() {
        assert_eq!(Shape::new(1, 65536), Ok(Shape { samples: 1, features: 65536 }));
        assert_eq!(Shape::new(0, 1), Err("an extent must be between 1 and 65536, got 0".to_string()));
        assert_eq!(Shape::new(1, 65537), Err("an extent must be between 1 and 65536, got 65537".to_string()));
    }

    #[test]
    fn test_shape_tiles() {
        assert_eq!(Shape::new(1, 1).unwrap().tiles(), [[0, 0]]);
        assert_eq!(Shape::new(1, 513).unwrap().tiles(), [[0, 0], [256, 0], [512, 0], [512, 512]]);

        // The region in the lower left corner comes before the second one on the diagonal.
        let tiles = Shape::new(1, 3329).unwrap().tiles();
        assert_eq!(tiles.len(), 56);
        assert_eq!(tiles[41..44], [[2816, 2560], [3072, 0], [3072, 512]]);
        assert_eq!(tiles[53..], [[3328, 2560], [3072, 3072], [3328, 3072]]);
    }

    #[test]
    fn test_shape_grid() {
        assert_eq!(Shape::new(1, 513).unwrap().grid(), [8, 1, 1]);
        assert_eq!(Shape::new(1, 18432).unwrap().grid(), [148, 1, 1]);
    }

    #[test]
    fn test_program() {
        let program = program().unwrap();
        let resources = program.resources();
        assert_eq!((resources.threads(), resources.blocks_per_cluster(), resources.named_barriers()), (192, 2, 2));
        assert_eq!(resources.shared_bytes(), 222224);
    }

    #[test]
    #[ignore = "requires a B200 GPU and `ptxas`"]
    fn test_problem_run() {
        // The shapes cover single elements, full tiles, one element more than a tile and several rounds of tiles.
        let (device, program) = (Device::new().unwrap(), program().unwrap());
        for (samples, features) in
            [(1, 1), (100, 1), (32, 256), (33, 257), (64, 512), (65, 513), (1000, 777), (300, 5001)]
        {
            let problem = Problem::new(&device, Shape::new(samples, features).unwrap()).unwrap();
            problem.run(&program, 1).unwrap();
            assert_eq!(problem.check(1).map_err(|error| error.to_string()), Ok(()), "{samples} x {features}");
        }
    }
}
