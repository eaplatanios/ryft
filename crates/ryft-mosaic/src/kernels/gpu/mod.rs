//! Compiles verified Ryft kernels to Mosaic GPU bytecode for NVIDIA GPUs.
//!
//! [Verify](ryft_kernels::KernelDefinition::verify) a kernel, then choose a [`Target`], [`Options`] and
//! [`KernelSchedule`]. The [`Compiler`] [reports](KernelCompiler::report) how it would implement each request.
//! [Admission](KernelCompiler::admit) checks compatibility with the operations, layouts, target and resource budget.
//! Run this check before reusing an artifact. [Direct compilation](VerifiedKernel::compile) performs the same check
//! and reuses the resulting plan to allocate storage, lower the body to MLIR and serialize a [`CompiledKernel`].
//! [`Compiler::module`] exposes the typed module before serialization.
//!
#![cfg_attr(
    feature = "xla",
    doc = "The [custom call adapter](crate::xla::MosaicGpuCustomCallAdapter) embeds the compiled kernel in XLA."
)]
//! The native Mosaic runtime compiles the bytecode to device code and executes the kernel.
//!
//! # Choosing a Launch
//!
//! Start with [`Options::default`] and [`KernelSchedule::new`]. The [`Target`] describes the device and toolchain.
//! The compiler infers the block and cluster dimensions from the operations and the work assigned to each warp.
//! An unconstrained pointwise kernel uses one block of 32, 64 or 128 threads per program, depending on the number of
//! elements in its largest output window. Other scalar kernels use one block of 32 threads. Portable matrix products
//! use scalar accumulation unless [`Options::with_mma`] authorizes a different implementation.
//!
//! With [`Mma::Tmem`], [`LoopSchedule::Auto`] tries the following implementations in order when the work permits them.
//! Each product schedule starts with two stages unless the loop or the kernel specifies a depth.
//!
//!   | Implementation                      | Division of Work                                                  |
//!   | ----------------------------------- | ----------------------------------------------------------------- |
//!   | [`ProductSchedule::SplitProducts`]   | Two blocks split each product and start both sums at zero.       |
//!   | [`ProductSchedule::WholeProducts`]   | Two blocks issue different products and can load initial sums.   |
//!   | [`ProductSchedule::SingleBlock`]     | One block overlaps copies, matrix instructions and row work.     |
//!   | [`LoopSchedule::Ordinary`]           | Each instruction retains its own lowering and local copy rings.  |
//!
//! If a placement cannot fit the available storage, the compiler can try the next implementation. An explicit
//! [`LoopSchedule::Products`] request requires that decomposition. [`Options::with_launch`] independently requires
//! both dimensions, even with automatic scheduling. A traced [`ExplicitKernel`] also fixes both dimensions.
//!
//! Inspect `loop_schedule`, `threads_per_block`, `blocks_per_cluster` and `blocks_per_program` in the
//! [report](KernelCompiler::report) or read [`CompiledKernel::launch`] after compilation. A skipped candidate appears
//! under `schedule_fallback`. If no product schedule applies, `product_pipeline` can explain the failed match. The
//! tuning key uses the effective decisions and the caller's scratch budget.
//!
//! The report lists the matrix family and accumulator storage for each product under `accumulator[region,instruction]`.
//! A single-block product pipeline also reports the issuing threads, row owners and barrier counts under
//! `product_participants`. `thread_roles` describes the threads of a block for every schedule.
//!
//! Each `shared_buffer[index]` gives the byte range, alignment and allocation scope. `shared_scope[scope]` gives the
//! bytes of all buffers with the same lifetime and the range that they occupy. Use `shared_bytes` for the peak per
//! block. Adding the individual sizes would count reused storage more than once and omit alignment gaps.
//!
//! If the compiler rejects a kernel, `loop_schedule` has the error that admission returns. Every `blocker[constraint]`
//! names a constraint that rejects the kernel, such as `blocker[compute_capability]` and `blocker[shared_memory]`.
//! The compiler first looks for relaxed constraints that admit the kernel, e.g., without a launch pin or for a compute
//! capability with the missing instructions. It then restores one constraint at a time. Those that reject the kernel
//! again are the blockers, each with its own error. If no relaxed request admits the kernel, `blocker[kernel]` has the
//! first error and the report does not separate the constraints. For several alternatives, e.g., a larger block or
//! another GPU, the report prefers to keep the compute capability.
//!
//! Every native product instruction that the target lacks is marked as rejected, as is every other instruction that the
//! compiler cannot lower on its own. The remaining native instructions of a rejected kernel have no setting.
//!
//! To compare native implementations, pass the [admitted options](Compiler::native_options) for a portable dot to the
//! tuner. With the `xla` feature, `Target::try_from(&facts)` uses the common compute capability and the smallest shared
//! memory limit among the devices of the call. `Compiler::native_regions` then proposes every matrix family for one or
//! more tile variants of a kernel, and the tuner reports why it rejected a proposal.
//!
//! # Execution Model
//!
//! A logical program runs in one CUDA thread block or a pair of blocks. Threads in a block share storage and divide
//! tile elements among themselves. Both blocks of a pair replicate local arrays and synchronize at the same barriers.
//! The first block performs ordinary global writes. For a direct tensor memory store, each block writes its own rows.
//!
//! [Group several pairs](Launch::with_blocks_per_cluster) in a cluster to run independent programs side by side.
//! For example, a cluster of six blocks runs three programs. A grid of five programs needs two clusters.
//!
//! ```text
//! Block Ranks     0, 1     2, 3     4, 5
//! Cluster 0         0        1        2
//! Cluster 1         3        4       idle
//! ```
//!
//! The two blocks of a cluster can also [run one program each](Launch::with_blocks_per_program) and share the copies of
//! the tiles that both programs read.
//!
//! Use [`KernelContextExtension::snake_tile_indices`](ryft_kernels::KernelContextExtension::snake_tile_indices) to map
//! a linear grid coordinate to a pair of tile indices. Consecutive programs then traverse adjacent strips of a matrix
//! in alternating directions. For overlapping image windows, [`ImageWindows`](ryft_kernels::ImageWindows) maps a row
//! and filter offsets to a masked load of consecutive channels.
//!
//! Portable dot products use scalar accumulation by default. Compiler options or GPU extensions select
//! native tensor core instructions. Exponential and reciprocal square root accept default and highest accuracy.
//! [`Options::with_exponential`] selects the lowering policy for default-accuracy `F32` exponentials.
//! Admission rejects explicit tolerances that the compiler cannot guarantee. Product pipelines fold row reductions
//! in column order unless [reassociation](Options::with_reassociated_rows) is enabled.
//!
//! A kernel with `#[kernel(extension = GpuOperation)]` exposes its definition for explicit verification and compiler
//! selection. [`nvfp4_matmul`] and [`tmem_matmul`] stage native products through ordinary array helper calls. Use
//! [`tmem_matmul_sum`] for a fixed series of products or [`with_tmem_accumulator`] to stage custom work between them.
//! Native tensor memory operations can run in the entry region and in bounded loop bodies with a single caller. The
//! compiler rejects them in loop predicates and conditional branches.
//!
//! [Interpretation](ryft_kernels::KernelDefinition::interpret) checks reference accesses, completion
//! and sparse metadata and evaluates matrix products with their native accumulator types. A two-block
//! [tensor memory product](TmemOperation) has one logical output with 128 or 256 rows, split evenly between the blocks.
//! This gives a deterministic numerical reference. Physical bank placement, relative timing of blocks and
//! instruction-specific rounding remain device properties. Only the tensor memory products of `F32` inputs, of dense
//! block-scaled inputs and of sparse packed `E2M1` inputs model that rounding, as measured on compute capability 10.0.
//!
//! For parallel reductions, `total.atomic_accumulate(value)` in the entry region adds to a whole global `F32` scalar.
//! A tile view also accepts `tiles.atomic_accumulate(indices, values)` on `F32` and `U32` parameters, including runtime
//! indices in bounded loops. Declare the destination as a read-write parameter and access it only through atomic
//! additions. Each program adds each valid element once, including in a two-block cluster. Competing additions
//! can round differently across executions.
//!
//! Use `tiles.reduce_sum(indices, values)` when a read-write `F32` parameter is only updated by reductions and the
//! caller observes the sum after kernel completion. The compiler can defer additions, reorder contributions and
//! flush subnormals to signed zero. Eligible aligned matrices use asynchronous bulk reductions. Outside the paired
//! product schedules, the report has a `bulk_reduction[region,instruction]` setting for the update that uses one.
//! If the aligned source does not fit in the scratch budget, each thread adds its own elements.
//!
//! # Native Instruction Selection
//!
//! [`Options::with_mma`] selects [`Mma::Warp`] for smaller `F16` and `BF16` products, [`Mma::Tmem`] for products using
//! tensor memory or [`Mma::Wgmma`] for compatible dot and scaled dot operations on Hopper. Scaled dot on WGMMA
//! requires `BF16` matrices and scales so packing can preserve the canonical `BF16` multiplication rounding. Explicit
//! [`GpuOperation`] values retain their own numerical and storage contracts through tracing and executable caching.
//! For example, [warp matrix multiplication](GpuOperation::WarpMma) starts from an explicit `F32` accumulator. Explicit
//! [warpgroup products](GpuOperation::Wgmma) also accept mixed `F8E4M3FN` and `F8E5M2` inputs. They share two more
//! accumulator types with explicit [tensor memory products](TmemOperation::Mma), `I32` for `I8` inputs and `F16` for
//! `F16`, `F8E4M3FN` and `F8E5M2` inputs. Only the tensor memory products accept `F32` inputs, which they multiply as
//! `TF32`. A dense tensor memory product can have 64 instead of 128 rows per block, as [`TmemOperation::Allocate`]
//! explains. Packed `NVFP4` inputs require their own extension, separate from portable scaled dot operations.
//!
//! With [`Mma::Tmem`], [`tmem_scaled_matmul`] takes two element tiles and two block scale tiles. The compiler reserves
//! tensor memory for the accumulator and both sets of scales. Each product waits for its scale copies. A split product
//! keeps the left-hand side scales and advances the other scales with the output channels. Use [`quantization`] to
//! encode or reconstruct tiles in the same kernel.
//!
//! Each instruction family has its own admission rules:
//!
//!   | Family           | Compute Capability           | Threads per Block       | Requirements                      |
//!   | ---------------- | ---------------------------- | ----------------------- | --------------------------------- |
//!   | 16-Bit Warp MMA  | 9.x through 12.x             | Multiple of 32          | `F16`/`BF16`, `F32` accumulator   |
//!   | WGMMA            | 9.0                          | 128, 160, 288           | `F16`/`BF16`, explicit `FP8`/`I8` |
//!   | `NVFP4` Warp MMA | 12.0, 12.1                   | 32                      | Packed `E2M1`, `E4M3` scales      |
//!   | Tensor Memory    | 10.0, 10.1, 10.3, 10.7, 11.0 | 128, 192, 256, 320, 448 | Depends on the schedule           |
//!
//! Matrix shapes, layouts, and compiler support impose further checks documented on each operation. Family names
//! such as Blackwell do not imply support for every instruction family. The pinned CUDA 12.9 runtime admits compute
//! capability 10.1. CUDA 13.4 calls this target 11.0 and supports 10.7 as of PTX 9.4. XLA checks these toolchain
//! requirements before execution. See [`Target::with_ptx_version`] for instruction availability.
//!
//! With 128 threads all four warps compute and thread zero issues tensor memory products. A single block can use 192
//! threads to keep the four computation warps separate from the warp issuing matrix instructions and the warp issuing
//! asynchronous copies. Pin this layout with [`Options::with_launch`]. The whole block still participates
//! in barriers. With one or two blocks, a second warpgroup can bring the total to 256 threads per block by storing
//! the previous result while the first warpgroup computes the next one. A loop with two projections, two sums and one
//! tile reduction can use 448 threads per block to split each product across the cluster and give the reduction its
//! own four warps.
//!
//! On Hopper, a kernel whose only loop has the form of a product pipeline can keep its running sum in registers. One
//! group of 128 threads computes 64 rows and two groups compute 128 rows. One more warp copies the tiles of later
//! iterations, which gives 160 or 288 threads. [`LoopSchedule::Auto`] selects this schedule for [`Mma::Wgmma`] with two
//! or more pipeline stages if no launch is pinned or if the pinned launch is the one it needs. The report then has
//! `wgmma` under `product_pipeline`. Otherwise, the same entry names the first unmet requirement. With 288 threads,
//! each thread has at most 168 registers, so wide products of 128 rows can spill and run one after another. The report
//! compares an estimate of the registers with this limit under `product_registers`. The estimate can be too low, so
//! [measure](Compiler::report_assembly) every product of 128 rows. Prefer 64 rows. This schedule has only been
//! compiled, not run on a device.
//!
//! In a block or a cluster of two blocks with 192 threads each, the three groups of warps can run through
//! the programs on their own, so the products and copies of one program overlap the stores of the preceding one.
//! A [pinned launch](Options::with_launch) selects this _product stream_. If the kernel does not qualify, compilation
//! fails with a reason for two blocks, while a single block runs its programs one after the other and reports
//! the reason under `schedule_fallback`. Without a launch or worker constraint, [`LoopSchedule::Auto`] or a schedule
//! that only selects a dynamic grid replaces a deferred store with a stream for at least 256 programs on compute
//! capability 10.0. The stream must keep the number of stages and the asynchronous store. With [`LoopSchedule::Auto`],
//! pinning the launch of that stream selects the same plan, including its dynamic grid. The kernel must meet these
//! requirements:
//!
//!   - The kernel issues its products itself, in loops that copy their tiles ahead with [`Options::with_tma`]. All
//!     loops must copy tiles of the same shapes from the same parameters and have the same number of stages. Six stages
//!     of 64 contraction elements were up to 8% faster on a B200 than three stages of 128, whose inputs take the same
//!     shared memory, and at most 1% slower.
//!   - All products add to one `F32` accumulator with up to 256 columns, which the compiler allocates twice. The kernel
//!     allocates it outside of its loops and cannot make another tensor memory allocation or access a range of columns.
//!     Each loop starts a new sum. A product before it can do this, or [`Accumulation::Runtime`] in its first
//!     iteration.
//!   - One [`TmemOperation::Load`] after each loop writes the result directly to a complete output window, possibly
//!     with a masked store of whole rows.
//!   - All other loops only update a counter with a proven range, and the grid has no sequential axis with more than
//!     one step. With one block, these loops cannot copy tiles ahead.
//!
//! The copies of a tile alternate between its groups of 64 columns after every eight rows if the window of the
//! parameter has a multiple of eight rows. The compiler checks the communication of the stream, but not the scopes of
//! its waits and only some of its memory fences. Streams have only run on compute capability 10.0.
//!
//! A [pinned pair](Options::with_launch) with 128 threads per block can also run a stream when [`LoopSchedule::Auto`]
//! infers a full ring. Warp three of each block copies the inputs and warp zero of the first issues the products. Both
//! join the four warps that store each output. With multiple visits per pair, the copy warps fill the first ring of the
//! next visit before joining the current store.
//!
//! This schedule needs a static grid of at least 256 programs, one fixed loop with at least two rotations, `F16` inputs
//! and output, and one complete asynchronous store on compute capability 10.0. The compiler keeps the ordinary plan if
//! the extra barriers would displace the store or shorten the ring. Explicit pipeline depths and
//! [`LoopSchedule::Ordinary`] keep their original schedules.
//!
//! # Asynchronous Copies
//!
//! [`Options::with_tma`] selects the tensor memory accelerator (TMA) for explicit copies of whole boxes from global
//! to shared memory with checked descriptor shapes. Up to two TMA copies to distinct scratch allocations may overlap.
//! Wait on their tokens in either order. Each wait publishes only its own transfer. When two blocks run one
//! program, the first block multicasts each whole box to both blocks. Each block waits on its local barrier.
//!
//! A pair can also receive [replicated scales](TmemOperation::CopyScales) from one contiguous bulk transfer.
//! The entry region must read a complete, 16-byte aligned tile of a read-only parameter and use it only for that
//! copy. Each block packs the scales locally after the transfer completes. Partitioned scales keep ordinary reads.
//!
//! The same option lets an explicit [matrix product](TmemOperation::Mma) read two complete `F16` or `BF16` tiles
//! directly in the shared layout that the tensor cores expect. Both loads must read aligned tiles of read-only
//! parameters and have no other users, and no [trace event](trace_event) can separate them from the product. In a
//! cluster each block transfers its own rows of the left matrix and its own columns of the right matrix. Other products
//! keep the ordinary loads and packing step.
//!
//! On Hopper, the option also covers WGMMA products of two `F16` or `BF16` matrices if one block runs each program. TMA
//! copies both inputs straight into the shared layout that the instruction reads, so the threads neither load nor pack
//! them. Each input must be a whole read or a tile load of a read-only parameter, and only such products can use it.
//! The contraction `K` and the output columns `N` must be multiples of 16 up to 256. TMA writes each input in groups of
//! 128, 64, or 32 bytes per row, whichever is the widest that divides its rows. The rows of the parameter must consist
//! of whole groups and a tile must start at one. A read with its own [warps](ExplicitKernel::warps) stays a separate
//! step, and so does one that a [trace event](trace_event) separates from the product. A loop that loads its tiles
//! ahead keeps them in its copy ring. Its products and all others keep the packing step.
//!
//! A [`TmemOperation::Load`] outside of all loops can write its `F32` result directly to a complete output window.
//! Each thread can first apply a chain of additions and multiplications to its own row in registers. The right-hand
//! side input of each operation must be the current value itself or a read-only column with one element per row.
//!
//! If the kernel converts the result to `F16` or `BF16` before writing it, a block of 128 threads or a product stream
//! can also use TMA for the store. The tile and the output must both have a multiple of 64 columns. The threads must
//! not access the window themselves before the load. If a sequential grid axis has more than one step, the store must
//! be the only access to the output.
//!
//! All such stores of a kernel share one slot of 16 KiB, or two if a tile has more than 64 columns. The report has one
//! `product_store[region,instruction]` setting for each load that uses them. If the slots do not fit or the kernel has
//! no TMA descriptor left, each thread writes its own row.
//!
//! With or without this option, a masked store can also write such a converted tile directly from tensor memory. The
//! mask must be a `[rows, 1]` array broadcast along the columns, so that each thread decides whether to write its own
//! row. The tile then needs no shared memory.
//!
//! With explicit global-to-shared copies, [buffering depth](KernelSchedule::buffering_depth) limits each thread to one
//! through eight committed groups. The default is one, or two when a pair of blocks splits a pointwise output.
//! Issue copies to distinct scratch allocations before the first wait to overlap the transfers. In a single block,
//! each wait publishes its completed prefix. Newer groups still reserve their destinations. In a pair, the first
//! wait publishes all pending groups. Aligned 32-bit rows can move four elements per transfer. Copies of `F16`
//! and `BF16` use pairs with scalar cleanup of a final unpaired element.
//!
//! An entry copy can read a static window or [index tiles at runtime](ryft_kernels::TileStream::indexed) along one or
//! more leading axes of a read-only input. Apply any static slices before the first runtime index. Each index selects
//! a position relative to the current view. Negative positions count from the end of the axis once before clamping.
//! Every possible tile must fit and meet the alignment requirement.
//!
//! A bounded loop directly in the entry region can copy complete contiguous `F32`, `F16` or `BF16` tiles from a
//! read-only parameter. After any static leading indices, a scalar `I64` index selects the tile along the next axis.
//! Each iteration copies into whole scratch buffers allocated in the body and waits for all copies before reuse.
//! The compiler provides 16-byte alignment even when the buffer requests less. The body must use ordinary copies
//! and scalar dot lowering and contain no nested regions or extensions. When two blocks share the program, each
//! copies into its own scratch and both wait before publishing the result.
//!
//! Request two or more [pipeline stages](KernelSchedule::with_pipeline_stages) to prefetch complete, aligned tiles
//! of read-only inputs across iterations. The first tile can come from a runtime counter if the compiler can bound
//! every address the loop visits. Each eligible load reserves one shared tile per stage, up to eight stages or the
//! loop's iteration bound, whichever is smaller. For contiguous tiles a single thread can use `cp.async.bulk` with
//! one completion barrier per stage. A pair needs these bulk transfers so both blocks can publish the current tile
//! without waiting for future tiles. Sequential loops can reuse storage after draining their copies. Nested loops
//! reserve separate slots for all live tiles and barriers.
//!
//! The same request overlaps the copies and products of a loop that issues [tensor memory products](TmemOperation::Mma)
//! itself, with one or two blocks per cluster. The loop needs a constant range, as in
//! [`for_loop`](ryft_kernels::KernelContextExtension::for_loop). Each iteration adds one product to an accumulator
//! from outside the loop, commits it and waits for it. The product must read two tiles that [`Options::with_tma`] can
//! transfer directly, and the body can contain nothing else except index arithmetic. The product before the loop that
//! starts the sum overlaps as well if it reads the tiles of the preceding index and computes that index with the same
//! operations as the body. Each stage reserves shared memory for both tiles.
//!
//! Without a stage hint, [`LoopSchedule::Auto`] tries up to three stages. For longer contractions it considers up to
//! six if every slot gets at least two turns. Selecting only a [dynamic grid](scheduling::Schedule::with_dynamic_grid)
//! also leaves the stage count automatic. If two stages cannot fit, the compiler keeps the original issue order.
//! See `product_loop[region,instruction]` in the report for the depth or the reason a request could not apply.
//!
//! Persistent workers and dynamic grids can also overlap a store with the next product. The compiler needs disjoint
//! output windows, one accumulator of at most 256 columns and a direct conversion to a complete output tile. A second
//! warpgroup stores that tile from one half of the allocation while the first computes into the other. If a later
//! group replaces some rows, the store finishes before the first replacement. Pin 128 threads to store immediately.
//! With no worker constraint, [`LoopSchedule::Auto`] considers a dynamic grid for this overlap starting at 256 programs
//! if the launch is unspecified or pinned to 256 threads per block. The claim must fit alongside all selected transfers
//! and stages.
//!
//! A [loop's own stage count](ryft_core::WhileOperation::pipeline_stages) overrides the schedule for that loop
//! alone. One disables lookahead. Higher counts require every tile load to run ahead. For example, a load indexed
//! by a running sum produces an error at that load. With only a kernel default, the same load stays in its original
//! iteration. The [compiler report](KernelCompiler::report) lists the copy mechanism for each load and the effective
//! depth, local shared bytes before alignment and live tensor memory columns for each loop.
//!
//! Use [`Options::with_loop_schedule`] to require or disable a product schedule. The [`scheduling`] module also lets
//! a caller require a ring depth and shared offset for individual loads. A copy ring does not change the number of
//! outstanding WGMMA groups in the loop.
//!
//! # Matrix Resources
//!
//! Shared input packing, barrier slots and alignment gaps contribute to the conservative shared memory bound. Each
//! WGMMA instruction contracts 16 elements for `F16` or `BF16` and 32 for `FP8` or `I8`. By default, each instruction
//! forms a group and the enclosing loop's stage count or [`KernelSchedule::pipeline_stages`] bounds the number of
//! outstanding groups between one and eight. At depth two or more, two adjacent independent WGMMA products can keep
//! separate accumulators in registers and share a final wait.
//! [`Schedule::with_wgmma`](scheduling::Schedule::with_wgmma) sets the exact commit boundaries and partial waits
//! of one explicit product, including its own final wait.
//!
//! With [`Mma::Tmem`] the compiler reserves up to 512 columns across the result, the left-hand side input and any
//! explicit allocations. It can pack the input in shared memory or split the output channels into smaller products.
//! [`KernelCompiler::report`] lists the selected input placement and channel count per product. A loop can retain an
//! invariant left-hand side input and an exclusive sum in tensor memory across products. The predicate must be
//! independent of the sum. Other products can reuse the remaining columns after each wait.
//!
//! A loop of [block-scaled products](tmem_scaled_matmul) can keep a zero-initialized sum in tensor memory
//! even when each product has different outer factors. For a result of shape `[128, N]`, multiply by a column of
//! `128` row factors and then a row of `N` column factors before adding to the sum. The computation warps round
//! both multiplications separately and write each interval of the sum back to its own tensor memory columns.
//!
//! With 192 threads and at least two pipeline stages, one or two independent projections can feed an accumulating
//! matrix product in tensor memory. Each projection needs an invariant left-hand side input. The first stays in tensor
//! memory and the optional second stays in shared memory. Each product reads its right-hand side input directly
//! from an aligned tile. The tile can be contiguous or a strided matrix window that TMA can copy into the required
//! shared layout. A tile can serve both a projection and the update.
//!
//! The four computation warps combine the projections and any read-only row scalars into the next matrix input, one
//! row per thread, preserving reduction order. A warp skips rescaling the sum only if every factor equals one. It can
//! also skip repeated selections when unsigned bounds prove the predicate true in every column of every row it owns.
//! The matrix warp can start the next iteration's projections in a separate set of columns. The report marks
//! `product_pipeline` as applied when it selects this schedule. The copy warp can fill wholly out-of-bounds tiles with
//! padding. A single product can also consume staged rows or produce rows for a reduction or a complete tile store.
//! Partial tiles, unproven ordered checks and dependencies between rows require ordinary lowering.
//!
//! With 320 threads, two groups of four computation warps can share the same copies. Each group owns 128
//! rows of a 256-row projection, its own row statistics and its part of the sum. While one group prepares
//! the input of the update, the matrix warp can issue products for the other group.
//!
//! Two 128-thread blocks can share two projections when a loop updates two sums and reduces a third product into a
//! global tile. One block computes both projections and publishes their transformed rows to its peer. It can stream the
//! third product through two reduction buffers while the peer updates both sums in tensor memory. This division of
//! work can load non-zero initial sums for `BF16` products.
//!
//! With 448 threads per block, the blocks split each product and both sums must start at zero. For 128-row
//! projections each block contributes 64 rows to every product. Each cluster owns up to 256 output channels.
//! For 512 channels each cluster repeats the projections over two panels before transforming the rows.
//!
//! For 256-row `BF16` projections with 128 channels, each block contributes 128 rows to the projections and sums
//! and 64 rows to the reduced product. Each block packs the inputs of its updates into the tensor memory columns
//! it just read. Only the reduced product needs an exchange between blocks.
//!
//! With two stages, block-scaled projections can keep their invariant matrices in shared memory and their scales
//! in tensor memory. Each projection can use either `MXFP8` or packed `NVFP4`. The matrix warp packs the changing
//! inputs in alternating slots. The computation warps can carry row statistics or quantize each transformed row
//! directly into the left input of an `MXFP8` product with an `F32` sum. The compiler requires the complete sum,
//! both slots and all scale groups to fit before selecting this schedule.
//!
//! A zero-initialized sum can also span several blocks when its full width exceeds the shared memory budget. Each
//! block computes independent channels of the same logical program, including the original loop limits and checks. The
//! compiler requires one final store, possibly after normalizing rows and converting the element type. It keeps the
//! full sum when another operation needs it or the output mapping could assign a column to different blocks across
//! iterations.
//!
//! For explicit accumulation, use [`KernelDefinition::trace`](ryft_kernels::KernelDefinition::trace). Initialize
//! the accumulator before [`while_loop`](ryft_kernels::KernelContextExtension::while_loop) so that a loop with zero
//! iterations still has a result. Pass the reference in the loop state and return it unchanged in the same slot. Commit
//! and wait for each product in the body. Load the final result and release the allocation after the loop. Release any
//! allocation created in the body before that iteration ends. If the compiler overlaps the products of a loop, one wait
//! after the loop replaces the waits of the individual iterations.
//!
//! For a counted loop over a non-empty range starting at zero, [`Accumulation::Runtime`] with a scalar predicate
//! `step > 0` lets the first product initialize the accumulator. Pass the predicate immediately after the destination.
//!
//! When the only use of the result is to convert it to `F16` or `BF16` and write a complete, aligned output tile,
//! each block can round and store its own rows directly. Neither the `F32` result nor the converted tile needs a
//! shared memory buffer.
//!
//! [`TmemOperation::Allocate`] selects the type of an explicit accumulator, `F32` for every floating-point product,
//! `F16` for `F16` and unscaled FP8 inputs or `I32` for `I8` inputs. It can also hold a `U32` tile, which no product
//! writes. With 128 rows per block, each element fills a physical column for every type. With 64 rows, two output
//! columns share one physical column. [`TmemOperation::Store`] writes a whole array into an accumulator or a left-hand
//! side input created by [`TmemOperation::AllocateInput`]. Set `left_in_tmem` to multiply that input by an ordinary
//! array with [`TmemOperation::Mma`], [`TmemOperation::MmaSparse`], [`TmemOperation::MmaBlockScaled`] or
//! [`TmemOperation::MmaNvfp4`]. Each physical column holds one `F32` element, two `F16` or `BF16` elements, four `I8`,
//! `F8E4M3FN` or `F8E5M2` elements or four packed `E2M1` pairs per row, with a minimum allocation of 32 columns. For an
//! asynchronous write, [`TmemOperation::Copy`] packs each block's 128 rows in shared memory. Commit and wait for its
//! token before using the destination. [`TmemOperation::Load`] returns an accumulator, a left-hand side input or block
//! scales as an array of the same type. [`TmemOperation::LoadReduce`] returns an `F32`, `I32` or `U32` accumulator or
//! an `F32` left-hand side input together with one extremum per row from a single pass over its columns. The element
//! type selects a floating-point, signed or unsigned comparison. The compiler uses a native load with reduction for
//! `F32` when the target supports it and otherwise reduces the loaded registers.
//!
//! Use [`TmemOperation::with_slice`] to access part of an allocation. For example, a product can write one half of
//! an accumulator while another operation reads the other half. Both operations take the original reference.
//!
//! ```text
//! Logical Columns      0                      64                     128
//!                      |-----------------------|-----------------------|
//! Index 0              |<------ 64 columns --->|
//! Index 1                                      |<------ 64 columns --->|
//! ```
//!
//! [`TmemSlice::new(0, 64)?.with_index(64, 2)?`](TmemSlice::with_index) describes these two choices.
//! A runtime write initializes only the selected columns. If the verifier cannot tell which half was written,
//! initialize both before reading either one. Accumulators with 64 rows per block split their columns across
//! different rows of physical storage and require whole accesses. For sparse metadata, slice the product input
//! in units of contraction positions before compression. Copy and release the entire metadata allocation.
//!
//! [`TmemOperation::MmaBlockScaled`] multiplies any pair of `F8E4M3FN` and `F8E5M2` matrices with one `F8E8M0FNU` scale
//! per 32 elements. [`TmemOperation::MmaNvfp4`] multiplies packed `E2M1` matrices with signed `F8E4M3FN` scales per 16
//! elements or `F8E8M0FNU` scales per 16 or 32 elements. On compute capability 10.7 both block sizes also accept
//! `F8E4M3FN` and unsigned `F8E5M3FNU`. [`TmemOperation::MmaSparseBlockScaled`] doubles the block sizes for packed
//! inputs. [`GpuOperation::BlockScaledMatmul`] supports only `F8E4M3FN` elements with `F8E8M0FNU` scales and packed
//! elements with signed `F8E4M3FN` scales.
//!
//! Physical allocation widths, including rounded scale storage, cannot increase within a block, even across releases.
//! Allocations repeated by a loop or sequential grid must therefore have equal widths. A block that runs several
//! programs (e.g., on a dynamic grid) allocates its tensor memory only once if the kernel has only explicit
//! accumulators and left-hand side inputs, all outside of loops and at most 512 columns wide together. Schedules that
//! overlap products allocate it for each program. For two-block scaled products, each block packs the left scales of
//! its own rows and all right scales. Use separate allocations for the two scale arrays. The compiler checks the
//! communication events recorded during lowering through [`synchronization`].

use std::collections::BTreeMap;
use std::convert::identity;
use std::num::NonZeroUsize;

use sha2::{Digest, Sha256};
use thiserror::Error;

use ryft_core::{
    Accuracy, Array, ArrayIrOperation, ArrayIrType, ArrayIrValue, ArrayOperation, ArrayType, DataType, Dimension,
    Domain, EagerContext, InstructionId, InterpretableOperation, Operation as CoreOperation, ProgramError, Provenance,
    TypeError, Typed, ValueId,
};
use ryft_kernels::{
    KERNEL_ANALYSIS_SHA256, KernelCompilationError, KernelCompiler, KernelCompilerConfiguration, KernelCompilerReport,
    KernelDefinition, KernelError, KernelExtension, KernelInitializationError, KernelInstructionLocation,
    KernelOperation, KernelSchedule, KernelSetting, VerifiedKernel,
};
use ryft_macros::sources_sha256;
use ryft_mlir::{Context, Error as MlirError, Module};
use ryft_xla_sys::mlir::dialects::mosaic::gpu::{MOSAIC_GPU_RESOURCE_SCHEMA_VERSION, MOSAIC_GPU_SERDE_VERSION};
use ryft_xla_sys::{JAX_COMMIT, XLA_COMMIT};

use crate::kernels::gpu::lowering::report::report_blockers;
use crate::kernels::gpu::lowering::validation::OrdinaryLaunch;
use crate::kernels::gpu::lowering::{LoweredKernel, Plan};
use crate::kernels::gpu::scheduling::WarpLayout;
use crate::kernels::gpu::scheduling::explicit::ordered;
use crate::kernels::gpu::synchronization::SynchronizationError;

pub mod authoring;
pub mod lowering;
pub mod native;
pub mod operations;
pub mod quantization;
pub mod scheduling;
pub mod synchronization;
pub mod tmem;

mod interpretation;

pub use authoring::{
    ExplicitKernel, MatrixRef, TmemAccumulator, nvfp4_matmul, tmem_matmul, tmem_matmul_sum, tmem_scaled_matmul,
    trace_event, with_tmem_accumulator,
};
pub use native::{NativeBlock, NativeIntrinsic};
pub use operations::{AtomicOperation, Exchange, GpuExtension, GpuOperation};
pub use quantization::{
    QuantizationOperation, mxfp8_dequantize, mxfp8_quantize, nvfp4_dequantize, nvfp4_quantize,
    nvfp4_quantize_with_maximum,
};
pub use scheduling::{LoopSchedule, ProductSchedule};
pub use tmem::{Accumulation, TmemAccess, TmemOperation, TmemSlice, format_tmem_sparse_metadata};

#[cfg(feature = "xla")]
pub(crate) use lowering::peers::PeerPlan;

/// GPU target, lowering and native source verification errors. When an instruction fails, the error preserves its
/// location and the original cause.
#[derive(Debug, Error)]
pub enum Error {
    #[error("{source} at {location}")]
    Instruction {
        location: KernelInstructionLocation,

        #[source]
        source: Box<Self>,
    },

    #[error("invalid Mosaic GPU configuration: {message}")]
    Invalid { message: String },

    #[error("copy buffering depth must be in [1, {MAXIMUM_COPY_GROUPS}]")]
    CopyDepth,

    #[error("tensor memory prefetch requires one to three producer warps, got {requested}")]
    ProducerWarps { requested: usize },

    #[error("Mosaic GPU cannot lower `{operation}`: {reason}")]
    Unsupported { operation: &'static str, reason: String },

    #[error("Mosaic GPU requires {required} shared memory bytes, exceeding the limit {maximum}")]
    SharedMemory { required: usize, maximum: usize },

    #[error(transparent)]
    Kernel(#[from] KernelError),

    #[error(transparent)]
    Initialization(#[from] KernelInitializationError),

    #[error(transparent)]
    Type(#[from] TypeError),

    #[error(transparent)]
    Program(#[from] ProgramError),

    #[error(transparent)]
    Mlir(#[from] MlirError),

    #[error("invalid Mosaic GPU synchronization: {0}")]
    Synchronization(#[from] SynchronizationError),
}

impl Error {
    /// Extracts the original compiler error once its location has been recorded separately.
    fn into_cause(self) -> Self {
        match self {
            Self::Instruction { source, .. } => *source,
            error => error,
        }
    }

    /// Preserves the innermost failing instruction when an enclosing control flow operation propagates its error.
    fn at_instruction(self, instruction: InstructionId, provenance: &Provenance) -> Self {
        match self {
            Self::Instruction { .. } => self,
            source => Self::Instruction {
                location: KernelInstructionLocation::new(instruction, provenance.clone()),
                source: Box::new(source),
            },
        }
    }

    /// Only an implementation constraint or a resource miss permits another attempt. A failed synchronization
    /// proof, malformed program or invalid request must reach the caller.
    fn can_try_another_launch(&self) -> bool {
        match self {
            Self::Instruction { source, .. } => source.can_try_another_launch(),
            Self::Unsupported { .. } | Self::SharedMemory { .. } => true,
            Self::Invalid { .. }
            | Self::CopyDepth
            | Self::ProducerWarps { .. }
            | Self::Kernel(_)
            | Self::Initialization(_)
            | Self::Type(_)
            | Self::Program(_)
            | Self::Mlir(_)
            | Self::Synchronization(_) => false,
        }
    }
}

/// GPU architecture, toolchain support and device resource limits.
///
/// The execution integration must match this architecture and validate the declared resource capacity against every
/// selected device. Compiler payloads include the architecture so native hash caches cannot cross device targets.
///
/// Three separate layers decide whether a kernel can run.
///
///   - The compute capability determines the instructions and the largest shared memory allocation of the hardware.
///   - The pinned compiler and the declared PTX ISA version determine which of these instructions the toolchain can
///     emit. Some instructions need a declared version, because the compiler has an equivalent without them.
///   - The CUDA runtime and the selected devices have their own limits. A target does not contain them. XLA checks them
///     against the target before it registers a kernel.
///
/// The compiler also has automatic schedules that were only measured on compute capability 10.0. Other targets can
/// support their instructions, but do not select them on their own.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Target {
    /// Exact CUDA compute capability.
    compute_capability: (u32, u32),

    /// PTX ISA version guaranteed by the compilation toolchain, when known.
    ptx_version: Option<(u32, u32)>,

    /// Per-block shared memory capacity that every selected device must support.
    maximum_shared_memory_bytes: usize,

    /// Number of streaming multiprocessors available to this device, when reported by the caller.
    multiprocessor_count: Option<NonZeroUsize>,
}

impl Target {
    /// Creates a target for the given compute capability with a conservative 48 KiB shared memory limit.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Invalid`] unless the major version is in `9..=12` and the minor version is in `0..=9`.
    /// Individual instructions can impose narrower requirements.
    pub fn new(major: u32, minor: u32) -> Result<Self, Error> {
        if !matches!(major, 9..=12) || minor > 9 {
            return Err(Error::Invalid {
                message: format!("unsupported compute capability `{major}.{minor}`, expected 9.0 through 12.9"),
            });
        }

        Ok(Self {
            compute_capability: (major, minor),
            ptx_version: None,
            maximum_shared_memory_bytes: DEFAULT_SHARED_MEMORY_BYTES,
            multiprocessor_count: None,
        })
    }

    /// Declares the PTX ISA version supported by both the code generator and the assembler. This declaration enables
    /// instruction selection without changing the version emitted by the toolchain. Leave it unset if the version is
    /// unknown.
    ///
    /// WGMMA and bulk transfers require PTX 8.0 or later. An older declared version rejects WGMMA and explicit TMA
    /// copies. Optional bulk transfers fall back to ordinary copies and stores. If the version is unknown, the
    /// compiler relies on the toolchain to support the instructions of the target architecture.
    ///
    /// Tensor memory requires PTX 8.6 on compute capabilities 10.0 and 10.1, 8.8 on 10.3, 9.0 on 11.0 and 9.4 on
    /// 10.7. The `I8` product instructions are unavailable on 10.3 and 10.7. Declaring PTX 9.4 on 10.7 lets the
    /// compiler store left scales by row and refill the left input of a two-stage product loop as soon as the tensor
    /// cores finish reading it. The right input still waits for the whole product.
    ///
    /// PTX 9.4 and newer support native global `F32` atomic addition that preserves subnormal inputs and results.
    /// Otherwise, the compiler uses compare-and-swap to preserve the same arithmetic.
    pub fn with_ptx_version(mut self, major: u32, minor: u32) -> Self {
        self.ptx_version = Some((major, minor));
        self
    }

    /// Sets the shared memory limit per block. A zero limit admits only kernels requiring no shared storage.
    ///
    /// The compiler packs shared buffers into one dynamic allocation, including any padding needed for alignment. It
    /// reduces a larger declaration to 227 KiB on compute capabilities 9.0 and 10.0 and to 99 KiB on 12.0 and 12.1. The
    /// limit of 12.1 was measured on a GB10. The others come from NVIDIA's documentation. The compiler knows no limit
    /// for compute capabilities 10.1, 10.3, 10.7 and 11.0, so it relies on the declaration.
    ///
    /// XLA checks the declared limit against every selected device's opt-in capacity before execution. Devices without
    /// a reported capacity retain the 48 KiB limit.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Invalid`] if `bytes` exceeds [`i32::MAX`].
    pub fn with_maximum_shared_memory_bytes(mut self, bytes: usize) -> Result<Self, Error> {
        if bytes > i32::MAX as usize {
            return Err(Error::Invalid {
                message: "shared memory capacity exceeds the native byte count range".to_owned(),
            });
        }

        self.maximum_shared_memory_bytes = bytes;
        Ok(self)
    }

    /// Sets the number of streaming multiprocessors available for scheduling independent blocks.
    ///
    /// CUDA PJRT reports this count as `core_count`. Supply it when targeting a device partition or when the
    /// compute capability alone does not identify the size of the GPU. This is a scheduling hint. The kernel
    /// can still run on a compatible device with fewer processors.
    pub fn with_multiprocessor_count(mut self, count: NonZeroUsize) -> Self {
        self.multiprocessor_count = Some(count);
        self
    }

    /// Returns the exact admitted CUDA compute capability.
    #[inline]
    pub fn compute_capability(&self) -> (u32, u32) {
        self.compute_capability
    }

    /// Returns the declared PTX ISA version, if known.
    #[inline]
    pub fn ptx_version(&self) -> Option<(u32, u32)> {
        self.ptx_version
    }

    /// Returns the declared per-block shared memory capacity.
    #[inline]
    pub fn maximum_shared_memory_bytes(&self) -> usize {
        self.maximum_shared_memory_bytes
    }

    /// Returns the declared limit, reduced to the opt-in capacity of the compute capability if that is known. An
    /// oversized declaration still has to pass device admission before execution.
    ///
    /// The 99 KiB of 12.1 were read from a GB10. The capacities of 9.0, 10.0 and 12.0 come from the documentation of
    /// NVIDIA and were not read from a device. Nothing reduces the declaration on 10.1, 10.3, 10.7 and 11.0.
    fn shared_memory_capacity(&self) -> usize {
        let hardware = match self.compute_capability {
            (9, 0) | (10, 0) => 227 * 1024,
            (12, 0) | (12, 1) => 99 * 1024,
            _ => usize::MAX,
        };
        self.maximum_shared_memory_bytes.min(hardware)
    }

    /// Returns the smaller of the effective device capacity and any scratch limit set by the schedule.
    fn shared_memory_limit(&self, schedule: &KernelSchedule) -> usize {
        self.shared_memory_capacity().min(schedule.maximum_scratch_bytes().unwrap_or(usize::MAX))
    }

    /// Returns the declared streaming multiprocessor count, if any.
    #[inline]
    pub fn multiprocessor_count(&self) -> Option<NonZeroUsize> {
        self.multiprocessor_count
    }

    /// Returns the declared count or a conservative estimate for a whole device. The default values
    /// follow the device specifications in OpenXLA: 114 for the H100 PCIe (132 for its SXM version), 148 for the B200
    /// and B300 (152 in the GB200 and GB300) and 212 for the Vera Rubin NVL72. Returns [`None`] for other devices,
    /// whose processor counts vary more.
    fn processors(&self) -> Option<usize> {
        if let Some(count) = self.multiprocessor_count {
            return Some(count.get());
        }

        match self.compute_capability {
            (9, 0) => Some(114),
            (10, 0) | (10, 3) => Some(148),
            (10, 7) => Some(212),
            _ => None,
        }
    }

    // Methods that start with `has` describe the GPU alone. Methods that start with `supports` also check the declared
    // toolchain, or only the toolchain if every compute capability since 9.0 has the instruction.

    /// Whether the toolchain can issue `cp.async.bulk`, including tensor transfers and reductions.
    fn supports_bulk_copies(&self) -> bool {
        self.ptx_version().is_none_or(|version| version >= (8, 0))
    }

    /// Whether the toolchain can issue fences that only release or only acquire, and release fences that only order
    /// the shared memory of a block. Both need PTX 8.6, which is also the first version with compute capability 10.0.
    fn supports_one_sided_fences(&self) -> bool {
        self.compute_capability() >= (10, 0) || self.ptx_version().is_some_and(|version| version >= (8, 6))
    }

    /// Whether the GPU can move registers between the warps of a running block with `setmaxnreg`.
    /// [`Self::validate_register_redistribution`] also checks the declared toolchain.
    fn has_register_redistribution(&self) -> bool {
        matches!(self.compute_capability(), (9..=12, 0) | (10, 1))
    }

    /// Whether the toolchain can launch a dependent grid before the current one finishes.
    fn supports_dependent_launch(&self) -> bool {
        self.ptx_version().is_none_or(|version| version >= (7, 8))
    }

    /// Whether a global atomic `F32` addition can preserve subnormal inputs and results in hardware. An undeclared PTX
    /// version selects the equivalent compare-and-swap loop.
    fn supports_atomic_f32_add(&self) -> bool {
        self.compute_capability() >= (9, 0) && self.ptx_version().is_some_and(|version| version >= (9, 4))
    }

    /// Whether the GPU has tensor memory. [`Self::validate_tmem`] also checks the declared toolchain version.
    fn has_tmem(&self) -> bool {
        matches!(self.compute_capability(), (10, 0) | (10, 1) | (10, 3) | (10, 7) | (11, 0))
    }

    /// Whether the GPU has the tensor memory extensions of compute capability 10.7. They include exclusive allocations
    /// of more than 512 columns, block scales in `F8E5M3FNU`, `F8E4M3FN` scales for 32 elements each and sparse
    /// selectors for individual `FP4` elements.
    fn has_extended_tmem(&self) -> bool {
        self.compute_capability() == (10, 7)
    }

    /// Whether the tensor cores can announce that they finished reading a left input before they finish the product.
    /// This also enables left scales stored by row. An undeclared PTX version leaves both disabled.
    fn supports_early_tmem_release(&self) -> bool {
        self.has_extended_tmem() && self.ptx_version().is_some_and(|version| version >= (9, 4))
    }

    /// Whether the GPU has `tcgen05.ld.red`, which compute capability 10.0 lacks.
    fn has_tmem_load_reduce(&self) -> bool {
        self.has_tmem() && self.compute_capability() != (10, 0)
    }

    /// Whether the toolchain can issue `tcgen05.ld.red` for this GPU. PTX 9.0 renamed capability 10.1 to 11.0, so each
    /// name covers its own versions. An undeclared version selects an ordinary load followed by a reduction.
    fn supports_tmem_load_reduce(&self) -> bool {
        self.has_tmem_load_reduce()
            && self.ptx_version().is_some_and(|version| match self.compute_capability() {
                (10, 1) => version == (8, 8),
                (10, 7) => version >= (9, 4),
                (11, 0) => version >= (9, 0),
                _ => version >= (8, 8),
            })
    }

    /// Whether automatic planning can select the product streams and partitioned copies that were only measured on
    /// compute capability 10.0. This is not a limit of the hardware or the toolchain, and a launch pin can
    /// still select a product stream elsewhere.
    fn selects_measured_schedules(&self) -> bool {
        self.compute_capability() == (10, 0)
    }

    /// Whether automatic planning can keep the results of `mma.sync` products in registers while a separate warp copies
    /// the next tiles. The instructions exist on all targets, but the schedule was only designed for the shared memory
    /// of compute capabilities 12.0 and 12.1, which do not have warpgroup or tensor memory products.
    fn selects_fragment_schedule(&self) -> bool {
        matches!(self.compute_capability(), (12, 0) | (12, 1))
    }

    /// Returns the first PTX version with tensor memory instructions for this target. PTX 9.0 renamed SM 101 to
    /// SM 110. PTX 8.8 and 9.4 introduced the target names for SM 103 and SM 107 respectively.
    pub(crate) fn minimum_tmem_ptx(&self) -> Option<(u32, u32)> {
        match self.compute_capability() {
            (10, 0) | (10, 1) => Some((8, 6)),
            (10, 3) => Some((8, 8)),
            (10, 7) => Some((9, 4)),
            (11, 0) => Some((9, 0)),
            _ => None,
        }
    }

    /// Rejects a native instruction if the caller declared a toolchain too old to assemble it.
    fn require_ptx(&self, operation: &'static str, instruction: &str, (major, minor): (u32, u32)) -> Result<(), Error> {
        if self.ptx_version().is_some_and(|version| version < (major, minor)) {
            return Err(Error::Unsupported {
                operation,
                reason: format!("{instruction} requires PTX {major}.{minor} or later"),
            });
        }
        Ok(())
    }

    /// Checks the target, warpgroup and maximum number of outstanding groups. An explicit operation requires native
    /// support, whereas an incompatible compiler option is an invalid configuration even without any products.
    fn validate_wgmma(
        &self,
        launch: Launch,
        schedule: &KernelSchedule,
        operation: Option<&'static str>,
    ) -> Result<(), Error> {
        let unsupported = |reason: &str| match operation {
            Some(operation) => Error::Unsupported { operation, reason: reason.into() },
            None => Error::Invalid { message: reason.into() },
        };

        if self.compute_capability() != (9, 0) {
            return Err(unsupported("`wgmma` requires compute capability `9.0`"));
        }

        if launch.threads_per_block() != 128 {
            return Err(unsupported("`wgmma` requires exactly 128 threads per block"));
        }

        if self.ptx_version().is_some_and(|version| version < (8, 0)) {
            return Err(unsupported("`wgmma` requires PTX 8.0 or later"));
        }

        if schedule.pipeline_stages().is_some_and(|stages| stages.get() > WGMMA_MAXIMUM_STAGES) {
            return Err(Error::Invalid { message: format!("`wgmma` stages must be in [1, {WGMMA_MAXIMUM_STAGES}]") });
        }

        Ok(())
    }

    /// Checks the target and the block size of a native `NVFP4` warp product. `operation` names the product.
    fn validate_nvfp4(&self, launch: Launch, operation: &'static str) -> Result<(), Error> {
        // The block-scaled instruction debuted with SM 120. The SM 121 target name followed in PTX 8.8.
        let minimum = match self.compute_capability() {
            (12, 0) => (8, 7),
            (12, 1) => (8, 8),
            _ => {
                let reason = "native block scaled warp MMA requires compute capability 12.0 or 12.1".to_owned();
                return Err(Error::Unsupported { operation, reason });
            }
        };

        if launch.threads_per_block() != 32 {
            let reason = "native block scaled warp MMA requires exactly 32 threads per block".to_owned();
            return Err(Error::Unsupported { operation, reason });
        }

        self.require_ptx(operation, "native block scaled warp MMA on this target", minimum)
    }

    /// Checks that the target can assemble the pinned NVVM tensor memory instructions.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Unsupported`] if the architecture or PTX version lacks the required instructions.
    fn validate_tmem(&self) -> Result<(), Error> {
        let Some(minimum) = self.minimum_tmem_ptx() else {
            return Err(Error::Unsupported {
                operation: "mosaic_gpu.tmem",
                reason: "`tcgen05` requires compute capability 10.0, 10.1, 10.3, 10.7, or 11.0 in the pinned compiler"
                    .to_owned(),
            });
        };

        self.require_ptx("mosaic_gpu.tmem", "`tcgen05` on this target", minimum)
    }

    /// Checks the target and the participants in an ordinary tensor memory operation.
    ///
    /// The four computation warps need 128 threads. A single block or a cluster of two can add a matrix warp
    /// and a copy warp for a total of 192 threads per block. In the cluster, the kernel must then qualify as a
    /// product stream. A single block can also run without one. The two-block product schedules assign their own roles
    /// and check the target with [`Self::validate_tmem`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::Unsupported`] if the target lacks tensor memory or the launch has an incompatible block size.
    fn validate_tmem_launch(&self, launch: Launch) -> Result<(), Error> {
        self.validate_tmem()?;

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

    /// Checks the product kind after [`Self::validate_tmem`]. The `i8` kind of dense and sparse products is
    /// architecture-specific even though every target can copy and load packed bytes.
    fn validate_tmem_product(&self, data_type: DataType) -> Result<(), Error> {
        if data_type == DataType::I8 && !matches!(self.compute_capability(), (10, 0) | (10, 1) | (11, 0)) {
            return Err(Error::Unsupported {
                operation: "mosaic_gpu.tmem",
                reason: "`tcgen05.mma` with `i8` inputs requires compute capability 10.0, 10.1, or 11.0".to_owned(),
            });
        }

        Ok(())
    }

    /// Checks that the target can apply the register limits of a schedule with `setmaxnreg`.
    fn validate_register_redistribution(&self) -> Result<(), Error> {
        if !self.has_register_redistribution() {
            return Err(Error::Invalid {
                message: "register limits require `setmaxnreg`, which needs compute capability 9.0, 10.0, 10.1, 11.0 \
                          or 12.0"
                    .into(),
            });
        }

        if self.ptx_version().is_some_and(|version| version < (8, 0)) {
            return Err(Error::Invalid { message: "register limits require PTX 8.0 or later".into() });
        }

        Ok(())
    }

    /// Checks whether the target can claim another cluster's work and distribute its coordinates to all blocks.
    fn validate_dynamic_grid(&self, launch: Launch) -> Result<(), Error> {
        if self.compute_capability() < (10, 0) {
            return Err(Error::Invalid { message: "a dynamic grid requires compute capability 10.0 or later".into() });
        }

        if self.ptx_version().is_some_and(|version| version < (8, 6)) {
            return Err(Error::Invalid { message: "a dynamic grid requires PTX 8.6 or later".into() });
        }

        // Multicast was architecture-specific in PTX 8.6. PTX 8.8 added family targets and PTX 9.0
        // renamed SM 101 to SM 110.
        if launch.blocks_per_cluster() > 1 {
            let (major, minor) = match self.compute_capability() {
                (10, 0) | (10, 1) | (12, 0) => (8, 6),
                (10, 3) | (12, 1) => (8, 8),
                (10, 7) => (9, 4),
                (11, 0) => (9, 0),
                _ => {
                    return Err(Error::Invalid {
                        message: "a clustered dynamic grid requires cluster launch control multicast".into(),
                    });
                }
            };
            if self.ptx_version().is_some_and(|version| version < (major, minor)) {
                return Err(Error::Invalid {
                    message: format!("a clustered dynamic grid on this target requires PTX {major}.{minor} or later"),
                });
            }
        }

        Ok(())
    }
}

/// Physical dimensions of a Mosaic GPU kernel. All threads in a block participate in its block barriers. In a cluster,
/// consecutive pairs of blocks cooperate on successive logical programs. For example, with four blocks, ranks 0 and 1
/// share a program and ranks 2 and 3 share the next one. The two blocks of a cluster can also
/// [run one program each](Self::with_blocks_per_program).
///
/// Use [`Options::with_launch`] to require particular dimensions and [`CompiledKernel::launch`] to inspect the
/// dimensions that the compiler selected.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct Launch {
    /// Number of threads participating in every block barrier.
    threads_per_block: u32,

    /// Physical blocks in a cluster, including all cooperating pairs.
    blocks_per_cluster: u32,

    /// Physical blocks that cooperate on one program, which are one or two.
    blocks_per_program: u32,
}

impl Launch {
    /// Creates a launch with the given number of threads per block and one block per cluster.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Invalid`] for an empty block or more than 1,024 threads.
    pub fn new(threads: u32) -> Result<Self, Error> {
        if threads == 0 || threads > 1024 {
            return Err(Error::Invalid { message: "threads per block must be between 1 and 1024".to_owned() });
        }
        Ok(Self { threads_per_block: threads, blocks_per_cluster: 1, blocks_per_program: 1 })
    }

    /// Selects one block or a cluster of up to four cooperating pairs. Each pair executes a separate program,
    /// partitions collective matrix operations between its two blocks and assigns a single owner to global writes.
    /// An unassigned pair in the last cluster skips the program. Schedules that prescribe a particular number of
    /// participants still require their original launch dimensions.
    ///
    /// A WGMMA product is not collective. Both blocks of a pair compute all of it, unless each block
    /// [runs its own program](Self::with_blocks_per_program). This function discards an earlier choice of the blocks
    /// per program, so make that choice afterwards.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Invalid`] unless `blocks` is one or a positive even number at most eight.
    pub fn with_blocks_per_cluster(mut self, blocks: u32) -> Result<Self, Error> {
        if !matches!(blocks, 1 | 2 | 4 | 6 | 8) {
            return Err(Error::Invalid { message: "blocks per cluster must be 1, 2, 4, 6 or 8".to_owned() });
        }
        self.blocks_per_cluster = blocks;
        self.blocks_per_program = blocks.min(2);
        Ok(self)
    }

    /// Selects how many blocks of a cluster cooperate on one program. By default, two blocks cooperate, which is the
    /// only choice for more than two blocks per cluster. With one, each block of a two-block cluster computes its own
    /// program and the blocks share the copies of the tiles that both programs read.
    ///
    /// The two programs of a cluster are neighbors along the last parallel axis of the grid. They share a tile if the
    /// window of its parameter does not depend on that axis and if the position of the tile within the window depends
    /// only on constants and the loop counter. Each block then loads one half of the rows from global memory and sends
    /// this half to both blocks, so a cluster reads the tile once. Consider a matrix product with one program per
    /// output tile. If the last axis selects the columns of the output, both programs need the same tile of the left
    /// matrix, and each block loads its own tile of the right matrix. If the last axis selects the rows, they share
    /// the tile of the right matrix instead. The order of the grid axes therefore selects the shared input.
    ///
    /// ```text
    /// global memory         loaded by         shared memory of both blocks
    /// ┌────────────┐                         ┌────────────┐   ┌────────────┐
    /// │ upper half │ ──────▶ block 0 ──────▶ │ upper half │   │ upper half │
    /// ├────────────┤                         ├────────────┤   ├────────────┤
    /// │ lower half │ ──────▶ block 1 ──────▶ │ lower half │   │ lower half │
    /// └────────────┘                         └────────────┘   └────────────┘
    ///  shared tile                              block 0          block 1
    /// ```
    ///
    /// The compiler finds the shared tiles itself, and the kernel needs at least one. It considers the loads of loops
    /// that request at least two [pipeline stages](KernelSchedule::with_pipeline_stages). Such a loop must run directly
    /// in the kernel for a constant number of at least two iterations, because the blocks wait for each other before
    /// one of them overwrites a tile that the other one may still read. All tiles that it loads must run ahead. A tile
    /// whose rows are not contiguous in global memory must fit one tensor map transfer.
    ///
    /// The extent of the last parallel axis and the number of
    /// [persistent workers](KernelSchedule::with_persistent_workers) must be even. Tensor memory and a dynamic grid are
    /// not supported. If a kernel does not meet a requirement, the compiler rejects it and names the requirement.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Invalid`] if `blocks` is neither one nor two, if the cluster has a single block or if one block
    /// per program is requested for a cluster of more than two blocks. Select the
    /// [blocks per cluster](Self::with_blocks_per_cluster) first.
    pub fn with_blocks_per_program(mut self, blocks: u32) -> Result<Self, Error> {
        let message = match (self.blocks_per_cluster, blocks) {
            (2, 1) | (2.., 2) => {
                self.blocks_per_program = blocks;
                return Ok(self);
            }
            (1, 1 | 2) => "blocks per program require a cluster, so select two blocks per cluster first",
            (_, 1) => "one block per program requires two blocks per cluster",
            _ => "blocks per program must be 1 or 2",
        };
        Err(Error::Invalid { message: message.to_owned() })
    }

    /// Returns the number of threads in each CUDA block.
    #[inline]
    pub fn threads_per_block(&self) -> u32 {
        self.threads_per_block
    }

    /// Returns the number of physical blocks in each cluster.
    #[inline]
    pub fn blocks_per_cluster(&self) -> u32 {
        self.blocks_per_cluster
    }

    /// Returns the number of blocks that participate in one program's matrix instructions and barriers.
    #[inline]
    pub fn blocks_per_program(&self) -> u32 {
        self.blocks_per_program
    }

    /// Number of independent programs a full cluster can execute at once.
    fn programs_per_cluster(&self) -> u32 {
        self.blocks_per_cluster / self.blocks_per_program
    }

    /// Whether the blocks of a cluster run separate programs and share the copies of common tiles.
    fn shares_tiles(&self) -> bool {
        self.blocks_per_cluster > 1 && self.blocks_per_program == 1
    }
}

/// Native matrix instructions selected for kernel products.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum Mma {
    /// Warp matrix multiplication of two `F16` or two `BF16` matrices with default precision and explicit `F32`
    /// accumulation. Either axis of each matrix can contract. Each warp computes 16 rows and 8 columns at a time. The
    /// row count can be 1 through 16 or a larger multiple of 16. The contraction must be a positive multiple of 16, the
    /// column count a positive multiple of 8 and the block a whole number of warps. For an ordinary portable product,
    /// [automatic scheduling](LoopSchedule::Auto) tries one warp per output fragment of the largest product, up to 16
    /// warps per block. It can fall back to one warp when the wider block would prevent another instruction or a
    /// required pipeline.
    ///
    /// On compute capabilities 12.0 and 12.1, automatic scheduling can also keep all products of a loop with at least
    /// two [pipeline stages](KernelSchedule::with_pipeline_stages) in registers while an additional warp copies the
    /// tiles of the next iterations. Products of 16 to 256 rows qualify if the loop only combines elements that the
    /// same thread owns and reduces complete rows. Any other loop keeps the lowering above. The `product_order` setting
    /// of the report describes the warps.
    Warp,

    /// Hopper warpgroup matrix multiplication with explicit `F32` accumulation. Either axis of each matrix can
    /// contract. One instruction computes 64 rows, so a product with a larger multiple of 64 rows takes several
    /// sequences of instructions. Each sequence starts from new registers and stores its rows before the next one.
    /// In a loop with two or more pipeline stages, the compiler can instead keep the running sum in registers across
    /// iterations.
    Wgmma,

    /// Tensor memory for `F16` or `BF16` matrix multiplication with default precision and explicit `F32` accumulation.
    /// Either axis of each matrix can contract. A single block computes 64, 128 or 256 output rows.
    /// The contraction must be a positive multiple of 16 below 16,384
    /// and the output width a power of two from 32 through 512. Two `BF16` projections can each produce 16 columns if
    /// the compiler can pipeline them with a product that updates a resident sum. The compiler can split a wide output
    /// across products or blocks. This setting also enables [`tmem_scaled_matmul`] with its own packing and rounding
    /// requirements.
    Tmem,
}

/// A cubic approximation of `2^t` for `0 <= t < 1` and the column pairs that use it.
///
/// The coefficients are in ascending degree order. For a base-two exponent `z`, the approximation evaluates the
/// polynomial at `t = z - floor(z)` and adjusts the encoded exponent by `floor(z)`. Use finite scaled arguments in
/// `[-126, 126]` for normal results. The lower clamp maps negative infinity to zero, which allows masked entries.
/// The packed maximum also replaces NaN with the lower limit. Results below the normal range do not preserve gradual
/// underflow. No upper saturation is applied. Out-of-range exponents can wrap the sign bit.
///
/// Construction checks the endpoints and monotonicity on the fractional interval. It provides no bound on the
/// approximation error between the endpoints. Validate the chosen polynomial against the input range and accuracy
/// requirements of the computation.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct CubicExp2 {
    /// Bit patterns of the four `F32` coefficients, in ascending degree order.
    coefficients: [u32; 4],

    /// Bit mask selecting the column pairs that use the polynomial.
    pairs: u64,
}

impl CubicExp2 {
    /// Selects a polynomial for the indicated pairs of a 128-element register row. Bit `i` selects columns `2*i` and
    /// `2*i + 1`, so bit zero selects the first two columns.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Invalid`] if the mask is empty, any coefficient is negative or non-finite, the constant term
    /// differs from one or the sum differs from two by more than `1/1024`.
    pub fn new(coefficients: [f32; 4], pairs: u64) -> Result<Self, Error> {
        if pairs == 0 {
            return Err(Error::Invalid { message: "select at least one column pair for the cubic exponential".into() });
        }

        if coefficients.iter().any(|&c| !c.is_finite() || c < 0.0) {
            return Err(Error::Invalid {
                message: format!(
                    "cubic exponential coefficients must be finite and non-negative, got {coefficients:?}"
                ),
            });
        }

        if coefficients[0] != 1.0 {
            return Err(Error::Invalid {
                message: format!("cubic exponential requires a constant term of 1, got {}", coefficients[0]),
            });
        }

        let sum = coefficients.into_iter().map(f64::from).sum::<f64>();
        if (sum - 2.0).abs() > 1.0 / 1024.0 {
            return Err(Error::Invalid {
                message: format!("cubic exponential coefficients must sum to within 1/1024 of 2, got {sum}"),
            });
        }

        Ok(Self { coefficients: coefficients.map(f32::to_bits), pairs })
    }

    /// Returns the four `F32` bit patterns in ascending degree order.
    pub fn coefficients(&self) -> [u32; 4] {
        self.coefficients
    }

    /// Returns the mask of column pairs selected for polynomial evaluation.
    pub fn pairs(&self) -> u64 {
        self.pairs
    }
}

/// Lowering policy for [default-accuracy](Accuracy::Default) `F32` exponentials.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum Exponential {
    /// Use the ordinary mathematical exponential.
    #[default]
    Default,

    /// Multiply by `log₂(e)`, then use `ex2.approx.ftz.f32`. The hardware flushes subnormal inputs and outputs to
    /// signed zero. Rounding the scaled input can increase error at large magnitudes.
    Approximate,

    /// Additionally form paired row arguments of `exp(x - y)` as `fma(x, log₂(e), -round(y * log₂(e)))`. Adjacent
    /// independent additions and multiplications in these rows also use pairs. Reduction order is unaffected. Other
    /// default-accuracy `F32` exponentials follow [`Self::Approximate`].
    ///
    /// Use only when both scaled operands remain finite and the change in rounding is acceptable. Near cancellation,
    /// even equal inputs can produce a non-zero exponent. Scaling before subtraction can overflow for finite operands
    /// whose difference is small.
    FusedDifferences,

    /// Uses [paired differences](Self::FusedDifferences) with a precomputed base-two shift. When a
    /// [projection mask](scheduling::Schedule::with_projection_mask) selects `y * ln(2)` against positive infinity,
    /// form the visible argument as `fma(x, log₂(e), -y)`. This skips both the conversion to natural units and its
    /// rounded inverse. For example, the original round trip maps 13 to 13.000001. The caller must supply finite shifts
    /// and scores that stay finite when scaled. All other rows use the ordinary paired differences policy. Check
    /// `base_two_shift` in the compiler report before relying on the conversion being elided.
    BaseTwoDifferences,

    /// Uses [`Self::FusedDifferences`] with a [`CubicExp2`] approximation on selected column pairs of eligible
    /// 128-element rows. Other pairs retain the hardware approximation. The cancellation and range limitations of both
    /// choices apply. Check `mixed_exp2` in the compiler report.
    Mixed(CubicExp2),
}

/// How a product pipeline reduces the `F32` values of a row. Reordering additions can change rounding or overflow.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum RowReduction {
    /// Fold from the identity in ascending column order.
    #[default]
    Ordered,

    /// Accumulate columns of equal index modulo four in ascending order. Combine neighboring accumulators, then
    /// combine the two results. Requires complete rows. Prefix publication uses a separate fragment reduction, and a
    /// product pipeline with sums in registers keeps the source order.
    Four,

    /// Use eight partial accumulators. This also allows a [prefix](scheduling::SingleBlockProducts::publish_prefix)
    /// to contribute its elements before the remaining columns become available.
    Eight,
}

/// Instruction selection and resource limits for the Mosaic GPU [`Compiler`].
///
/// By default, portable dot products use scalar accumulation and asynchronous copies use ordinary copy groups.
/// Native matrix instructions can change the order of accumulation and floating-point rounding.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Options {
    /// Maximum number of instructions and individual literal elements admitted before native IR construction.
    maximum_instructions: usize,

    /// Whether explicit asynchronous global-to-shared copies use the tensor memory accelerator.
    tma: bool,

    /// Explicit native matrix multiplication selection, absent for the scalar baseline.
    mma: Option<Mma>,

    /// Lowering policy for default-accuracy `F32` exponentials.
    exponential: Exponential,

    /// Order for eligible row reductions in a product pipeline.
    row_reduction: RowReduction,

    /// Whether an explicit reciprocal in row normalization must round to nearest.
    precise_reciprocal: bool,

    /// Whether paired final rows may approximate the sum of a scalar and a natural logarithm.
    fused_log_add: bool,

    /// Logical output channels per row for a required packed store.
    packed_store: Option<usize>,

    /// Required loop implementation or automatic selection for this kernel.
    loop_schedule: LoopSchedule,

    /// Roles with a physical warp assignment, checked against the selected implementation.
    warp_layout: Option<WarpLayout>,

    /// Exact physical dimensions required by the caller, if any.
    launch: Option<Launch>,

    /// Required CUDA grid in blocks, with X varying fastest.
    native_grid: Option<[usize; 3]>,

    /// Logical axes in order of increasing stride in the parallel program ordinal.
    grid_order: Option<Vec<usize>>,

    /// Cross-device operations surrounding the single local program, installed only by the peer binding.
    #[cfg(feature = "xla")]
    peers: Option<PeerPlan>,
}

impl Options {
    /// Binds the verified rank programs to this compilation. The ordinary adapter cannot submit the result.
    #[cfg(feature = "xla")]
    pub(crate) fn with_peers(mut self, peers: PeerPlan) -> Self {
        self.peers = Some(peers);
        self
    }

    /// Limits source construction work across all regions of the kernel body. Each instruction, dimension literal
    /// and array literal element costs one unit, including literals embedded in constant operations. Block mappings
    /// are excluded. Product schedules apply the same limit separately to the scalar work of unrolling their row
    /// operations. Zero admits only bodies without instructions or literals.
    pub fn with_maximum_instructions(mut self, maximum: usize) -> Self {
        self.maximum_instructions = maximum;
        self
    }

    /// Selects TMA for explicit asynchronous global-to-shared copies. The compiler checks descriptor shapes, alignment
    /// and target support. Each copy has its own transaction barrier. At most two may be pending, independent of the
    /// [buffering depth](KernelSchedule::buffering_depth) for ordinary copy groups.
    ///
    /// Also permits [direct transfers of matrix tiles](self#asynchronous-copies) for explicit tensor memory products
    /// and their results, and for the inputs of WGMMA products. A block can also load consecutive pixels of an image or
    /// gather groups of four rows from an immutable matrix. The compiler keeps ordinary loads when it cannot prove the
    /// alignment, padding or resource requirements. Product pipelines and blocks that
    /// [run one program each](Launch::with_blocks_per_program) can use TMA for strided
    /// tiles independently of this option.
    pub fn with_tma(mut self, tma: bool) -> Self {
        self.tma = tma;
        self
    }

    /// Selects a native matrix implementation for portable dot operations. The selected instructions use native
    /// accumulation order and rounding. A tensor memory or WGMMA product can accumulate directly into an exclusive loop
    /// sum. Only WGMMA supports portable scaled dot operations. Explicit [`GpuOperation`] instructions retain their own
    /// contracts.
    pub fn with_mma(mut self, mma: Mma) -> Self {
        self.mma = Some(mma);
        self
    }

    /// Selects the policy for [default-accuracy](Accuracy::Default) `F32` exponentials. Each call replaces the
    /// previous choice. Use [`Exponential::Default`] to restore ordinary lowering. [Highest accuracy](Accuracy::Highest)
    /// and other element types keep their usual lowering. Check `fused_differences` in the
    /// [compiler report](KernelCompiler::report) to see whether the compiler fused eligible row differences.
    pub fn with_exponential(mut self, exponential: Exponential) -> Self {
        self.exponential = exponential;
        self
    }

    /// Allows single-block product pipelines to compute `F32` row sums and maxima with eight independent accumulators.
    /// The compiler combines the partial results before applying the reduction identity. Reordering additions can
    /// change rounding and overflow. By default each reduction starts at its identity and folds the columns in order.
    ///
    /// This option preserves the order of loop updates and all other reductions. A paired schedule can separately
    /// [seed a sum](scheduling::SingleBlockProducts::seed_row_sum) with its scalar addend before the first pair. This
    /// option does not enable [approximate exponentials](Self::with_exponential). When both options apply, the
    /// compiler also scales adjacent inputs to the hardware exponential in pairs. Check `reassociated_rows` in the
    /// [compiler report](KernelCompiler::report) to see whether the selected pipeline uses this option.
    pub fn with_reassociated_rows(self, reassociated_rows: bool) -> Self {
        self.with_row_reduction(if reassociated_rows { RowReduction::Eight } else { RowReduction::Ordered })
    }

    /// Selects the reduction order for `F32` row sums and maxima in single-block product pipelines. A request for
    /// [four accumulators](RowReduction::Four) is ignored for fragmented rows. Explicitly seeding a fragmented sum
    /// requires [eight accumulators](RowReduction::Eight). Check `reassociated_rows` in the
    /// [report](KernelCompiler::report) before relying on a non-default order.
    pub fn with_row_reduction(mut self, order: RowReduction) -> Self {
        self.row_reduction = order;
        self
    }

    /// Requests round-to-nearest for an explicit `F32` reciprocal in the final `sum * (1 / row)` of a single-block
    /// product pipeline. Ordinary `sum / row` and other divisions retain their original lowering. Disabled by default.
    /// Check `precise_reciprocal` in the [report](KernelCompiler::report) to confirm the request applied.
    pub fn with_precise_reciprocal(mut self, precise: bool) -> Self {
        self.precise_reciprocal = precise;
        self
    }

    /// Allows paired final rows to evaluate `x + ln(y)` as `LN_2 * fma(x, LOG2_E, lg2.approx.ftz(y))` for
    /// default-accuracy `F32` operations. This is disabled by default. Check `fused_log_add` in the
    /// [compiler report](KernelCompiler::report) to see whether the selected pipeline uses it.
    ///
    /// Use a positive normal `y` and finite `x` whose scaled value remains finite. The hardware logarithm flushes
    /// subnormals to zero. Approximation and rounding can cause large relative errors near cancellation. This choice
    /// leaves row reductions and exponential policies unchanged.
    pub fn with_fused_log_add(mut self, fused_log_add: bool) -> Self {
        self.fused_log_add = fused_log_add;
        self
    }

    /// Requires one 128-thread block per program to write 128 rows of `channels` elements through shared memory with a
    /// TMA store. Each program reads a complete contiguous `F32` tile, reshapes, transposes, reshapes again, converts
    /// to `BF16` and writes a complete output tile.
    ///
    /// Enable [TMA](Self::with_tma) and choose a multiple of 64 channels in `64..=512`. Each group of four consecutive
    /// output elements must come from four consecutive, aligned input elements. The compiler rejects additional
    /// instructions, partial tiles and incompatible launches.
    pub fn with_packed_store(mut self, channels: usize) -> Self {
        self.packed_store = Some(channels);
        self
    }

    /// Selects a [`LoopSchedule`] or an explicit [`Schedule`](scheduling::Schedule) for this kernel. A product schedule
    /// is a requirement. The compiler rejects it if the kernel, target or stage limits are incompatible. The default is
    /// [`LoopSchedule::Auto`].
    pub fn with_loop_schedule(mut self, schedule: impl Into<LoopSchedule>) -> Self {
        self.loop_schedule = schedule.into();
        self
    }

    /// Requires the selected implementation to use these warps and, if present, their register budgets. Admission
    /// derives the launch and rejects conflicting pins or roles that the implementation cannot use.
    pub fn with_warp_layout(mut self, layout: WarpLayout) -> Self {
        self.warp_layout = Some(layout);
        self
    }

    /// Returns the requested physical warp assignment.
    pub fn warp_layout(&self) -> Option<&WarpLayout> {
        self.warp_layout.as_ref()
    }

    /// Requires these exact block and cluster dimensions. The compiler rejects incompatible schedules and
    /// instructions. Leave the launch unspecified to let the compiler select both dimensions.
    pub fn with_launch(mut self, launch: Launch) -> Self {
        self.launch = Some(launch);
        self
    }

    /// Reshapes the selected CUDA grid into `[x, y, z]` blocks. X varies fastest. This changes the physical coordinates
    /// of each worker without reordering the logical program axes.
    ///
    /// The product must equal the selected number of blocks, including cluster padding and any persistent worker limit.
    /// Each cluster fits along X. The compiler rejects peer bindings, zero dimensions and extents beyond CUDA's limits
    /// of `[2^31 - 1, 65535, 65535]`.
    pub fn with_native_grid(mut self, grid: [usize; 3]) -> Self {
        self.native_grid = Some(grid);
        self
    }

    /// Returns the physical grid requested with [`Self::with_native_grid`].
    pub fn native_grid(&self) -> Option<[usize; 3]> {
        self.native_grid
    }

    /// Maps consecutive program ordinals to logical grid coordinates, fastest axis first.
    ///
    /// For example, `[0, 2, 1]` traverses axis zero before axis two and axis one last. This controls which programs are
    /// adjacent, without promising a particular execution order. Supply each parallel axis exactly once by its position
    /// in the original grid. Sequential axes keep their original nesting and must be omitted. The same mapping applies
    /// to each worker and to later grid claims. The physical [launch grid](Self::with_native_grid) and the layout of
    /// each individual program are independent of this choice.
    ///
    /// For a product with independent output tiles on a `[row, column]` grid, `with_grid_order([0, 1])` makes
    /// consecutive rows share the same right-hand panel until the column changes. Try this order when the right panel
    /// is larger, even on a square grid. Compare both orders on the target device to check cache reuse.
    ///
    /// Admission rejects invalid permutations and peer bindings. Clusters that share tiles between programs require the
    /// last parallel axis to vary fastest. Omitting this choice preserves the compiler's automatic traversal.
    pub fn with_grid_order(mut self, axes: impl Into<Vec<usize>>) -> Self {
        self.grid_order = Some(axes.into());
        self
    }

    /// Returns the fastest-first logical axis order requested by [`Self::with_grid_order`].
    pub fn grid_order(&self) -> Option<&[usize]> {
        self.grid_order.as_deref()
    }

    /// Returns the maximum source work across nested regions, counting instructions and individual literal elements.
    #[inline]
    pub fn maximum_instructions(&self) -> usize {
        self.maximum_instructions
    }

    /// Returns whether explicit asynchronous copies require the tensor memory accelerator.
    #[inline]
    pub fn tma(&self) -> bool {
        self.tma
    }

    /// Returns the explicitly selected native matrix multiplication implementation.
    #[inline]
    pub fn mma(&self) -> Option<Mma> {
        self.mma
    }

    /// Returns the selected exponential policy.
    pub fn exponential(&self) -> Exponential {
        self.exponential
    }

    /// Returns whether the caller permits [reassociation within rows](Self::with_reassociated_rows).
    pub fn reassociated_rows(&self) -> bool {
        self.row_reduction != RowReduction::Ordered
    }

    /// Returns the requested [row reduction order](Self::with_row_reduction).
    pub fn row_reduction(&self) -> RowReduction {
        self.row_reduction
    }

    /// Returns whether the caller requests [round-to-nearest reciprocals](Self::with_precise_reciprocal).
    pub fn precise_reciprocal(&self) -> bool {
        self.precise_reciprocal
    }

    /// Returns whether the caller permits [approximate final row statistics](Self::with_fused_log_add).
    pub fn fused_log_add(&self) -> bool {
        self.fused_log_add
    }

    /// Returns the logical channels per row requested by [`Self::with_packed_store`], if any.
    pub fn packed_store(&self) -> Option<usize> {
        self.packed_store
    }

    /// Returns the requested loop implementation before the compiler matches the kernel.
    #[inline]
    pub fn loop_schedule(&self) -> &LoopSchedule {
        &self.loop_schedule
    }

    /// Returns the launch required by [`Self::with_launch`], if any.
    #[inline]
    pub fn launch(&self) -> Option<Launch> {
        self.launch
    }

    /// Peer coordination requires an ordinary launch that uses device-resolved addresses.
    fn has_peers(&self) -> bool {
        #[cfg(feature = "xla")]
        {
            self.peers.is_some()
        }

        #[cfg(not(feature = "xla"))]
        {
            false
        }
    }

    /// Returns the left input index for both explicit and compiler-selected WGMMA products.
    fn wgmma_lhs_index<Extension: GpuExtension>(&self, operation: &KernelOperation<Extension>) -> Option<usize> {
        match operation {
            KernelOperation::Portable(ArrayIrOperation::Array(
                ArrayOperation::Dot(_) | ArrayOperation::ScaledDot(_),
            )) => (self.mma == Some(Mma::Wgmma)).then_some(0),
            KernelOperation::Extension(extension) => match extension.operation() {
                GpuOperation::Wgmma { accumulate } => Some(usize::from(accumulate)),
                _ => None,
            },
            _ => None,
        }
    }
}

impl Default for Options {
    #[inline]
    fn default() -> Self {
        Self {
            maximum_instructions: 16_384,
            tma: false,
            mma: None,
            exponential: Exponential::Default,
            row_reduction: RowReduction::Ordered,
            precise_reciprocal: false,
            fused_log_add: false,
            packed_store: None,
            loop_schedule: LoopSchedule::Auto,
            warp_layout: None,
            launch: None,
            native_grid: None,
            grid_order: None,
            #[cfg(feature = "xla")]
            peers: None,
        }
    }
}

/// Checked binary compiler input and the native host buffer ABI derived from a verified kernel.
///
/// [`Self::buffer_types`] lists input and output buffer types in native order. [`Self::parameter_slots`] maps each
/// [kernel parameter](ryft_kernels::KernelParameter) to the slot it uses in the native array of buffer pointers.
///
/// The compiler hashes the exact module bytes consumed by Mosaic. With the `xla` feature, it also records the identity
/// of the verified definition so the adapter can distinguish kernels with the same buffer layout. The compiled kernel
/// stores no runtime pointers, client, executable, or XLA-owned envelope.
#[derive(Clone, Debug)]
pub struct CompiledKernel {
    /// Versioned binary Mosaic GPU source.
    module: Vec<u8>,

    /// SHA-256 of the exact module bytes.
    hash: [u8; 32],

    /// SHA-256 of the source semantics and explicit loop hints.
    #[cfg(feature = "xla")]
    source_hash: [u8; 32],

    /// Device requirements used to compile the kernel.
    target: Target,

    /// Physical dimensions of the launch in the compiled module.
    launch: Launch,

    /// Input and output buffer types in native order, excluding assertion tokens.
    buffer_types: Vec<ArrayType>,

    /// Native buffer slot for each kernel parameter in declaration order.
    parameter_slots: Vec<usize>,

    /// Conservative CTA-local storage bound, including alignment gaps and instruction transport allocations.
    shared_memory_bytes: usize,

    /// The peer adapter checks this plan before enabling collective metadata.
    #[cfg(feature = "xla")]
    peers: Option<PeerPlan>,
}

impl CompiledKernel {
    /// Returns binary MLIR with the pinned Mosaic source serde version.
    #[inline]
    pub fn module(&self) -> &[u8] {
        &self.module
    }

    /// Returns the exact native cache key for this binary compiler input.
    #[inline]
    pub fn hash(&self) -> &[u8; 32] {
        &self.hash
    }

    /// Checks a separately supplied kernel at the XLA boundary, including hints that affect compilation only.
    #[cfg(feature = "xla")]
    pub(crate) fn matches<Extension: KernelExtension>(
        &self,
        kernel: &VerifiedKernel<'_, Extension>,
    ) -> Result<bool, TypeError> {
        Ok(self.source_hash == source_hash(kernel)?)
    }

    /// Returns the immutable target required by this payload.
    #[inline]
    pub fn target(&self) -> &Target {
        &self.target
    }

    /// Returns the block and cluster dimensions used by the compiled kernel.
    #[inline]
    pub fn launch(&self) -> Launch {
        self.launch
    }

    /// Returns the input buffer types followed by the output buffer types. A read-write parameter has both an input
    /// and an output entry, even when they share storage. This slice omits assertion tokens, so the native slots in
    /// [`Self::parameter_slots`] cannot always be used to index it.
    #[inline]
    pub fn buffer_types(&self) -> &[ArrayType] {
        &self.buffer_types
    }

    /// Returns the native buffer slot used by each kernel parameter in declaration order. Read-only parameters use
    /// their input slot. Write-only and read-write parameters use their output slot.
    ///
    /// Ordered assertions reserve a token slot after the inputs and another after the outputs. For example, a kernel
    /// with one read-write parameter and an ordered assertion uses slot 0 for the input and slot 2 for the output.
    /// This function returns `[2]`, while [`Self::buffer_types`] contains just the two array types.
    #[inline]
    pub fn parameter_slots(&self) -> &[usize] {
        &self.parameter_slots
    }

    /// Returns the conservative shared memory bound, including temporary values and possible alignment gaps.
    #[inline]
    pub fn shared_memory_bytes(&self) -> usize {
        self.shared_memory_bytes
    }

    /// Returns the verified rank programs required by this artifact.
    #[cfg(feature = "xla")]
    pub(crate) fn peers(&self) -> Option<&PeerPlan> {
        self.peers.as_ref()
    }
}

/// Stateless compiler for admitted portable kernels and exact Mosaic GPU extensions.
///
/// Extension instructions must be staged as [`GpuOperation`] so verification checks the exact instructions that reach
/// lowering. A conversion from another extension family cannot establish this contract.
///
/// The compiler reports unsupported semantics as [`KernelCompilationError::Unsupported`]. Other failures, such
/// as an invalid configuration or a shared memory limit violation, retain their concrete [`Error`](enum@Error) in
/// [`KernelCompilationError::Compiler`]. The compiler starts no external tool and checks no installed version, so
/// it never reports an unavailable or incompatible compiler.
///
/// The configuration key identifies the pinned native sources, target, options, requested pipeline stages, copy
/// depth, producer warp count, persistent worker bound and scratch budget. It includes separate SHA-256 digests for
/// this compiler and the [shared kernel analyses](KERNEL_ANALYSIS_SHA256). Both digests ignore comments and whitespace
/// between Rust tokens. A change to either digest invalidates ahead-of-time bundles and tuning records. Other
/// dependencies, including the Rust MLIR builders, lie outside those digests. Changes to the Rust debug formatting
/// of the target or options can also invalidate the key.
///
/// [Code generation keys](KernelCompilerConfiguration::code_generation_key) omit unused options and use the effective
/// schedule so tuning can share a trial across equivalent requests. Artifact reuse still requires the complete
/// [configuration key](KernelCompilerConfiguration::configuration_key).
#[derive(Copy, Clone, Debug, Default)]
pub struct Compiler;

impl Compiler {
    /// Returns the native matrix options admitted for the portable products of `kernel`.
    ///
    /// Calling this method opts into native accumulation order and rounding. Normal compilation retains scalar dot
    /// arithmetic unless [a matrix family](Options::with_mma) is requested. An explicit family restricts the search to
    /// that family. All candidates preserve the other options and schedule.
    ///
    /// The returned order is independent of performance. Qualify and time candidates with the XLA kernel tuner. An
    /// empty result means no native candidate applies. Use [admission](KernelCompiler::admit) or the
    /// [compiler report](KernelCompiler::report) to inspect an individual rejection.
    pub fn native_options<Extension: GpuExtension>(
        &self,
        kernel: &VerifiedKernel<'_, Extension>,
        target: &Target,
        options: &Options,
        schedule: &KernelSchedule,
    ) -> Vec<Options> {
        self.matrix_options(kernel.definition(), options)
            .into_iter()
            .filter(|candidate| self.admit(kernel, target, candidate, schedule).is_ok())
            .collect()
    }

    /// Adds the registers and spills that the assembler measured for a kernel to its [report](KernelCompiler::report).
    ///
    /// This compiler stops at a Mosaic module and cannot measure registers itself. The CUDA plugin lowers the module to
    /// PTX and assembles it later. If the environment variable `MOSAIC_GPU_DUMP_TO` names an existing directory when
    /// the process starts, the plugin writes the log of the assembler to a file that ends in `.ptxas`. No other
    /// variable is necessary. If the directory does not exist, the log goes to the standard output. The output of
    /// `ptxas -v` for the dumped PTX has the same format. Spills depend on the version of the assembler.
    ///
    /// The result has the measurement under `assembled_registers` and keeps the estimates of the compiler. The setting
    /// is [`KernelSetting::Applied`] without spills and [`KernelSetting::Emulated`] with spills. Therefore,
    /// [`KernelCompilerReport::require_applied`] rejects a kernel that spills or was never measured.
    ///
    /// Every Mosaic kernel has the same function name, so this function cannot check that `log` belongs to the kernel
    /// of `report`. Use a separate directory for each kernel.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Invalid`] if `log` does not describe the registers of exactly one kernel, or if it has no spill
    /// counts or a line about spills in an unknown format. An incomplete log therefore never looks like a kernel
    /// without spills.
    pub fn report_assembly(&self, report: KernelCompilerReport, log: &str) -> Result<KernelCompilerReport, Error> {
        // Extracts the number before `unit` from a line with comma-separated properties.
        let property = |line: &str, unit: &str| {
            line.split(", ").find_map(|part| part.trim().strip_suffix(unit)?.trim_end().parse::<usize>().ok())
        };

        let mut registers = log.lines().filter_map(|line| Some(property(line.split_once(": Used ")?.1, "registers")));
        let (Some(Some(registers)), None) = (registers.next(), registers.next()) else {
            return Err(Error::Invalid {
                message: "the assembler log must have the register usage of exactly one kernel".into(),
            });
        };

        // The properties of the function always have the counts. A warning repeats them if the kernel spills.
        let spills = log.lines().filter(|line| line.contains("spill"));
        let spills = spills.map(|line| property(line, "bytes spill stores").zip(property(line, "bytes spill loads")));
        let Some((stores, loads)) = spills.collect::<Option<Vec<_>>>().and_then(|spills| spills.into_iter().max())
        else {
            return Err(Error::Invalid { message: "the assembler log must have readable spill counts".into() });
        };

        let measured = format!("{registers} per thread measured by the assembler");
        let setting = if stores == 0 && loads == 0 {
            KernelSetting::Applied(format!("{measured}, no spills"))
        } else {
            KernelSetting::Emulated {
                requested: "no spills".into(),
                effective: format!("{measured}, {stores} bytes of spill stores and {loads} bytes of spill loads"),
            }
        };
        Ok(report.with_setting("assembled_registers", setting))
    }

    /// Returns `options` once for each matrix family that it permits, without checking admission. The result is empty
    /// if the kernel has no portable product.
    pub(crate) fn matrix_options<Extension: GpuExtension>(
        &self,
        definition: &KernelDefinition<Extension>,
        options: &Options,
    ) -> Vec<Options> {
        let entry = definition.body().entry_region_ref();
        if !entry.instructions_in_closure().any(|(_, instruction)| {
            matches!(
                instruction.operation(),
                KernelOperation::Portable(ArrayIrOperation::Array(
                    ArrayOperation::Dot(_) | ArrayOperation::ScaledDot(_)
                ))
            )
        }) {
            return Vec::new();
        }

        [Mma::Tmem, Mma::Warp, Mma::Wgmma]
            .into_iter()
            .filter(|&family| options.mma().is_none_or(|pinned| pinned == family))
            .map(|family| options.clone().with_mma(family))
            .collect()
    }

    /// Checks the selected schedule for this launch and evaluates the kernel on host arrays. A verified schedule
    /// preserves the portable computation, so replay can use program order even when the device overlaps work.
    /// Calling [`KernelDefinition::interpret`](ryft_kernels::KernelDefinition::interpret) directly evaluates just
    /// the definition and has no access to a separately supplied schedule.
    ///
    /// # Errors
    ///
    /// Returns an error for an inadmissible schedule, unchecked code, register limits or dependencies, or when
    /// host execution fails (e.g., if the grid exceeds `maximum_programs`).
    pub fn interpret<Extension>(
        &self,
        kernel: &VerifiedKernel<'_, Extension>,
        target: &Target,
        options: &Options,
        schedule: &KernelSchedule,
        inputs: Vec<Array>,
        maximum_programs: usize,
    ) -> Result<Vec<Array>, KernelCompilationError<Error>>
    where
        EagerContext<ArrayIrValue<Array>, KernelOperation<Extension>>: Domain<
                Type = ArrayIrType,
                Value = ArrayIrValue<Array>,
                Constant = ArrayIrValue<Array>,
                Operation = KernelOperation<Extension>,
            >,
        Extension: GpuExtension + InterpretableOperation<EagerContext<ArrayIrValue<Array>, KernelOperation<Extension>>>,
    {
        #[cfg(feature = "xla")]
        if options.peers.is_some() {
            return Err(Error::Invalid { message: "use PeerProtocol::interpret for a peer kernel".into() }.into());
        }

        let choices = options.loop_schedule();
        let unverified_ordinary = choices
            .ordinary_choices()
            .is_some_and(|choices| choices.native_code() || choices.register_limits().is_some());
        if unverified_ordinary
            || options.warp_layout().and_then(WarpLayout::register_limits).is_some()
            || choices.split_product_choices().is_some_and(|choices| !choices.verify())
        {
            return Err(Error::Invalid { message: "cannot interpret an unverified GPU schedule".into() }.into());
        }

        self.admit(kernel, target, options, schedule)?;

        Ok(kernel.definition().interpret(inputs, maximum_programs).map_err(Error::from)?)
    }

    /// Builds typed MLIR for inspection before serialization. Use [`Module::verify`] to check the returned IR.
    /// [Compilation](KernelCompiler::compile) verifies the module as part of serialization.
    ///
    /// # Errors
    ///
    /// Returns an [`Error`](enum@Error) if admission, MLIR construction or synchronization simulation fails.
    #[inline]
    pub fn module<'c, 't, Extension: GpuExtension>(
        &self,
        mlir_context: &'c Context<'t>,
        kernel: &VerifiedKernel<'_, Extension>,
        target: &Target,
        options: &Options,
        schedule: &KernelSchedule,
    ) -> Result<Module<'c, 't>, Error> {
        lowering::module(mlir_context, kernel, target, options, schedule).map(LoweredKernel::into_module)
    }

    /// Plans the kernel in the order that the schedule requests.
    fn plan<Extension: GpuExtension>(
        kernel: &VerifiedKernel<'_, Extension>,
        target: &Target,
        options: &Options,
        schedule: &KernelSchedule,
    ) -> Result<Plan, Error> {
        ordered(kernel, options, |ordered, options, _| Plan::new(ordered, target, options, schedule))
            .unwrap_or_else(|| Plan::new(kernel, target, options, schedule))
    }

    /// Reports the same plan used by admission and emission. A rejected order refers to the submitted
    /// instructions, even when the error was discovered while planning a different execution order.
    fn report_plan<Extension: GpuExtension>(
        kernel: &VerifiedKernel<'_, Extension>,
        target: &Target,
        options: &Options,
        schedule: &KernelSchedule,
        plan: Result<Plan, Error>,
        submitted: &VerifiedKernel<'_, Extension>,
        position: impl Fn(InstructionId) -> InstructionId,
    ) -> KernelCompilerReport {
        let body = kernel.definition().body();
        let failure = plan.as_ref().err();
        let rejected = match failure {
            Some(Error::Instruction { location, .. }) => {
                Some(body.instruction(location.instruction()).unwrap().operation())
            }
            _ => None,
        };

        // An invalid option applies even to kernels without matrix products. An explicit product can fail on
        // its own target or stage requirement without any option being requested.
        let invalid_mma = match (options.mma(), failure) {
            (Some(Mma::Wgmma), Some(Error::Invalid { .. })) => {
                let launch = options.launch().or_else(|| match options.loop_schedule() {
                    LoopSchedule::Explicit(schedule) => schedule.required_launch(),
                    _ => None,
                });
                launch
                    .map_or_else(|| OrdinaryLaunch::new(kernel, options).map(|inferred| inferred.launch()), Ok)
                    .and_then(|launch| target.validate_wgmma(launch, schedule, None))
                    .err()
            }
            _ => None,
        };

        let wgmma_failure = invalid_mma.as_ref().or_else(|| {
            failure.filter(|_| rejected.is_some_and(|operation| options.wgmma_lhs_index(operation).is_some()))
        });

        let mut loops = plan.as_ref().map(|plan| plan.loop_resources(kernel)).unwrap_or_default();
        let (mut effective, matrix_groups) = effective_schedule(kernel, options, schedule, plan.as_ref(), &mut loops);

        // A worker limit can prevent a further split even when the final grid needs no persistent loop.
        if let Ok(plan) = &plan
            && let Some(workers) = schedule.persistent_workers()
            && plan.benefits_from_more_groups(target, options)
            && plan.parallel_count() > workers.get() / 2
        {
            effective =
                effective.with_persistent_workers(workers.min(NonZeroUsize::new(plan.parallel_count()).unwrap()));
        }

        // The worker limit also bounds the blocks that share the leading transfers of a peer protocol.
        #[cfg(feature = "xla")]
        let transfer_blocks = options
            .peers
            .as_ref()
            .zip(plan.as_ref().ok())
            .and_then(|(peers, plan)| plan.transfer_blocks(peers, target, schedule));

        #[cfg(feature = "xla")]
        if schedule.persistent_workers().is_some()
            && let Some((blocks, _)) = &transfer_blocks
        {
            effective = effective.with_persistent_workers(NonZeroUsize::new(*blocks).unwrap());
        }

        // Admission enforces the smaller of the device and schedule limits. Reject the schedule only
        // when the kernel exceeds the caller's own limit.
        let scratch_failure = match (schedule.maximum_scratch_bytes(), failure) {
            (Some(maximum), Some(Error::SharedMemory { required, .. })) if *required > maximum => {
                effective = effective.without_maximum_scratch_bytes();
                Some(KernelSetting::Rejected {
                    requested: maximum.to_string(),
                    reason: Error::SharedMemory { required: *required, maximum }.to_string(),
                })
            }
            _ => None,
        };

        // The tuner compares keys before admission. If only the ring exceeds device capacity, a failed request must not
        // hide a serial candidate that fits.
        let pipeline_failure = if let Some(error @ Error::SharedMemory { .. }) = failure
            && scratch_failure.is_none()
            && schedule.pipeline_stages().is_some_and(|stages| stages.get() > 1)
            && Self.admit(kernel, target, options, &schedule.without_pipeline_stages()).is_ok()
        {
            Some(error)
        } else {
            wgmma_failure
        };

        if pipeline_failure.is_some() {
            effective = effective.without_pipeline_stages();
        }

        // Planning stops at the first instruction that it cannot lower. Mark the others too.
        let mut rejections = BTreeMap::new();
        if let Some(error) = failure {
            rejections = Plan::rejected_instructions(kernel, target, options);
            if let Error::Instruction { location, source } = error {
                rejections.insert(location.instruction(), source.to_string());
            }
        }

        let mut uses_mma = false;
        let mut uses_tma = plan.as_ref().is_ok_and(|plan| plan.streams_products() || options.packed_store().is_some());
        let mut uses_approximate_exp = false;
        let mut overrides = Vec::new();
        let mut native_calls = 0;

        // Number instruction and precision settings in the submitted program. Look up each decision at the position
        // used to plan the instruction, including any moved row producers.
        let mut report = KernelCompilerReport::new(*schedule, effective).with_dense_body(submitted, |id, operation| {
            let id = position(id);
            if let Some(reason) = rejections.remove(&id) {
                return Some(KernelSetting::Rejected { requested: operation.name().into(), reason });
            }

            if let Some(error) = &invalid_mma
                && options.wgmma_lhs_index(operation).is_some()
            {
                return Some(KernelSetting::Rejected { requested: "WGMMA".into(), reason: error.to_string() });
            }

            match operation {
                KernelOperation::Portable(ArrayIrOperation::While(operation)) => {
                    let instruction = body.instruction(id).unwrap();
                    let location = KernelInstructionLocation::new(id, instruction.provenance().clone());
                    let hint = operation.pipeline_stages().or(options.loop_schedule().copy_stages(id));
                    if let Some(error) = failure {
                        return hint.map(|requested| KernelSetting::Rejected {
                            requested: format!("{requested} stages at {location}"),
                            reason: error.to_string(),
                        });
                    }

                    // The predicate and body share the caller's WGMMA limit. Other callers of either region
                    // can still use its full capacity.
                    let predicate = loops[instruction.regions()[0].index()];
                    let usage = loops[instruction.regions()[1].index()];
                    let requested = hint.or(schedule.pipeline_stages());
                    let capacity =
                        predicate.stages.max(usage.stages).max(predicate.matrix_groups).max(usage.matrix_groups).max(1);

                    // Product schedules and explicit tensor memory rings can overlap iterations without a hint.
                    let stages = if plan
                        .as_ref()
                        .is_ok_and(|plan| plan.pairs_products() || plan.has_product_ring(instruction.regions()[1]))
                    {
                        usage.stages
                    } else {
                        requested.map_or(1, |stages| stages.get().min(capacity))
                    };

                    let decision = |effective| match requested {
                        Some(requested) if requested.get() != stages => {
                            KernelSetting::Emulated { requested: requested.to_string(), effective }
                        }
                        _ => KernelSetting::Applied(effective),
                    };

                    if operation.pipeline_stages().is_some() {
                        overrides.push((id, decision(stages.to_string())));
                    }

                    let unit = if stages == 1 { "stage" } else { "stages" };
                    Some(decision(format!(
                        "{stages} {unit}, {} shared bytes, {} tensor memory columns at {location}",
                        usage.shared_bytes, usage.columns,
                    )))
                }
                KernelOperation::Portable(ArrayIrOperation::Array(
                    ArrayOperation::Dot(_) | ArrayOperation::ScaledDot(_),
                )) => {
                    uses_mma = true;
                    Some(KernelSetting::Applied(match options.mma() {
                        None => "scalar dot".into(),
                        Some(Mma::Warp) => "mma.sync".into(),
                        Some(Mma::Wgmma) => "WGMMA".into(),
                        Some(Mma::Tmem) => plan.as_ref().ok()?.product_description(id),
                    }))
                }
                KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Exp(exp)))
                    if options.exponential() != Exponential::Default && exp.accuracy() == Accuracy::Default =>
                {
                    let output = body.instruction(id).ok()?.outputs()[0];
                    let r#type = body.region(id.region()).ok()?.atoms()[output.index()].r#type();
                    if !matches!(r#type.as_ref(), ArrayIrType::Array(array) if array.data_type() == DataType::F32) {
                        return None;
                    }

                    uses_approximate_exp = true;
                    Some(KernelSetting::Applied("ex2.approx.ftz.f32".into()))
                }
                KernelOperation::Portable(ArrayIrOperation::ReferenceRead(_)) => {
                    let plan = plan.as_ref().ok()?;
                    let output = ValueId::new(id.region(), body.instruction(id).ok()?.outputs()[0]);
                    if plan.multicasts_scales(output) {
                        uses_tma = true;
                        return Some(KernelSetting::Applied("cp.async.bulk multicast".into()));
                    }

                    if let Some(transfer) = plan.tile_transfer(output) {
                        uses_tma = true;
                        return Some(KernelSetting::Applied(transfer.into()));
                    }

                    plan.prefetches().contains(&output).then(|| KernelSetting::Applied("cp.async".into()))
                }
                KernelOperation::TileLoad(_) => {
                    let plan = plan.as_ref().ok()?;
                    let output = body.instruction(id).ok()?.outputs()[0];
                    if let Some(transfer) = plan.tile_transfer(ValueId::new(id.region(), output)) {
                        uses_tma = true;
                        return Some(KernelSetting::Applied(transfer.into()));
                    }

                    if plan.stages_matrix(id) {
                        uses_tma = true;
                        return Some(KernelSetting::Applied("cp.async.bulk.tensor".into()));
                    }

                    if plan.pipelines_load(id)? {
                        let copy = plan.pipeline_copy(id);
                        uses_tma |= copy == "cp.async.bulk.tensor";
                        return Some(KernelSetting::Applied(copy.into()));
                    }

                    let location =
                        KernelInstructionLocation::new(id, body.instruction(id).unwrap().provenance().clone());
                    let mut effective = format!("ordinary tile load at {location}");
                    if let Some(reason) = plan.pipeline_fallback(id) {
                        effective.push_str(&format!(" ({reason})"));
                    }

                    Some(KernelSetting::Emulated { requested: "cp.async".into(), effective })
                }
                KernelOperation::AsyncCopy(_) if options.tma() => {
                    uses_tma = true;
                    let pair = plan.as_ref().is_ok_and(|plan| plan.launch().blocks_per_program() == 2);
                    Some(KernelSetting::Applied(if pair { "TMA multicast" } else { "TMA" }.into()))
                }
                KernelOperation::AsyncCopy(_) if issues_copy_group(kernel, id) => {
                    Some(KernelSetting::Applied("cp.async".into()))
                }
                KernelOperation::AsyncCopy(_) => Some(KernelSetting::Emulated {
                    requested: "async copy".into(),
                    effective: "no committed copy group".into(),
                }),
                KernelOperation::Extension(extension) => {
                    let native = extension.operation();
                    if native == GpuOperation::BlockScaledMatmul {
                        uses_mma = true;
                        return Some(KernelSetting::Applied(plan.as_ref().ok()?.product_description(id)));
                    }

                    if let GpuOperation::Native(block) = &native {
                        native_calls += block.calls().len();
                    }

                    // A rejected kernel applies none of its native instructions.
                    if failure.is_some() {
                        return None;
                    }

                    let name = extension.name().into();
                    if let GpuOperation::Tmem(access) = &native {
                        let instruction = body.instruction(id).ok()?;
                        let token = match access.operation() {
                            TmemOperation::Mma { .. } => instruction.outputs().first(),
                            TmemOperation::Commit | TmemOperation::Wait => instruction.inputs().first(),
                            _ => None,
                        };
                        if let (Some(&token), Ok(plan)) = (token, &plan)
                            && plan.joint_products().contains(&ValueId::new(id.region(), token))
                        {
                            let effective = "joint with the next product".into();
                            return Some(KernelSetting::Emulated { requested: name, effective });
                        }
                    }

                    // A loop that overlaps its copies and products completes its iterations together.
                    if plan.as_ref().is_ok_and(|plan| plan.has_product_ring(id.region())) {
                        let effective = match native {
                            GpuOperation::Tmem(access) if access.operation() == TmemOperation::Commit => {
                                "one commit for each slot of the copy ring and one after the loop"
                            }
                            GpuOperation::Tmem(access) if access.operation() == TmemOperation::Wait => {
                                "waits before each slot is reused and one wait after the loop"
                            }
                            _ => return Some(KernelSetting::Applied(name)),
                        };

                        return Some(KernelSetting::Emulated { requested: name, effective: effective.into() });
                    }

                    Some(KernelSetting::Applied(name))
                }
                _ => None,
            }
        });

        if native_calls > 0 && failure.is_none() {
            report = report.with_setting("unverified_native_code", KernelSetting::Applied(native_calls.to_string()));
        }

        if matrix_groups > 0 {
            report = report.with_setting("wgmma_groups", KernelSetting::Applied(matrix_groups.to_string()));
        }

        for (id, decision) in overrides {
            report = report.with_setting(format!("pipeline_stages[{},{}]", id.region().index(), id.index()), decision);
        }

        #[cfg(feature = "xla")]
        if let Some(peers) = &options.peers
            && plan.is_ok()
        {
            report = report.with_setting(
                "peer_protocol",
                KernelSetting::Applied(format!(
                    "{} ranks, {} counter words per rank",
                    peers.ranks(),
                    peers.counter_words()
                )),
            );

            if let Some((_, blocks)) = transfer_blocks {
                report = report.with_setting("peer_transfer_blocks", KernelSetting::Applied(blocks));
            }
        }

        if let Some(channels) = options.packed_store() {
            let requested = format!("128 rows, {channels} channels");
            let setting = match &plan {
                Ok(_) => KernelSetting::Applied(requested),
                Err(error) => KernelSetting::Rejected { requested, reason: error.to_string() },
            };
            report = report.with_setting("packed_store", setting);
        }

        if let Some(order) = options.grid_order() {
            let requested = format!("{order:?}");
            let setting = match &plan {
                Ok(_) => KernelSetting::Applied(requested),
                Err(error) => KernelSetting::Rejected { requested, reason: error.to_string() },
            };
            report = report.with_setting("grid_order", setting);
        }

        if let Some(grid) = options.native_grid() {
            let requested = format!("{grid:?}");
            let setting = match &plan {
                Ok(_) => KernelSetting::Applied(requested),
                Err(error) => KernelSetting::Rejected { requested, reason: error.to_string() },
            };
            report = report.with_setting("native_grid", setting);
        }

        report = match &plan {
            Ok(plan) => plan
                .report_schedule(kernel, plan.report_storage(submitted, options, report))
                .with_setting(
                    "threads_per_block",
                    KernelSetting::Applied(plan.launch().threads_per_block().to_string()),
                )
                .with_setting(
                    "blocks_per_cluster",
                    KernelSetting::Applied(plan.launch().blocks_per_cluster().to_string()),
                )
                .with_setting(
                    "blocks_per_program",
                    KernelSetting::Applied(plan.launch().blocks_per_program().to_string()),
                ),
            Err(error) => {
                let requested = options.loop_schedule().description();
                let skipped = Plan::skipped_candidates(kernel, target, options, schedule);
                if !skipped.is_empty() {
                    report = report.with_setting("schedule_fallback", KernelSetting::Ignored(skipped.join("; ")));
                }

                report_blockers(kernel, target, options, schedule, error, report)
                    .with_setting("loop_schedule", KernelSetting::Rejected { requested, reason: error.to_string() })
            }
        };

        // The copy limit is checked before the number of producers. Diagnose the latter independently at the largest
        // legal depth, keeping the prefetch enabled. Admission always uses the original request.
        let producer_failure = if matches!(failure, Some(Error::CopyDepth)) && schedule.producer_warps().is_some() {
            let bounded = schedule.with_buffering_depth(NonZeroUsize::new(MAXIMUM_COPY_GROUPS).unwrap());
            Plan::new(kernel, target, options, &bounded).err()
        } else {
            None
        };
        if let Some(error @ Error::ProducerWarps { requested }) = producer_failure.as_ref().or(failure) {
            report = report.with_setting(
                "producer_warps",
                KernelSetting::Rejected { requested: requested.to_string(), reason: error.to_string() },
            );
        }

        if let Some(setting) = scratch_failure {
            report = report.with_setting("maximum_scratch_bytes", setting);
        }

        if let Some(depth) = schedule.buffering_depth()
            && let Some(error @ Error::CopyDepth) = failure
        {
            report = report.with_setting(
                "buffering_depth",
                KernelSetting::Rejected { requested: depth.to_string(), reason: error.to_string() },
            );
        }

        if let Some(stages) = schedule.pipeline_stages()
            && let Some(error) = pipeline_failure
        {
            report = report.with_setting(
                "pipeline_stages",
                KernelSetting::Rejected { requested: stages.to_string(), reason: error.to_string() },
            );
        }

        if let Some(mma) = options.mma() {
            let (name, error) = match mma {
                Mma::Warp => ("mma.sync", failure),
                Mma::Wgmma => ("WGMMA", wgmma_failure),
                Mma::Tmem => ("tcgen05", failure),
            };

            let choice = match error {
                Some(error)
                    if invalid_mma.is_some()
                        || matches!(
                            rejected,
                            Some(KernelOperation::Portable(ArrayIrOperation::Array(
                                ArrayOperation::Dot(_) | ArrayOperation::ScaledDot(_)
                            )))
                        )
                        || matches!(rejected, Some(KernelOperation::Extension(extension))
                            if extension.operation() == GpuOperation::BlockScaledMatmul)
                        || uses_mma && matches!(error, Error::SharedMemory { .. }) =>
                {
                    KernelSetting::Rejected { requested: name.into(), reason: error.to_string() }
                }
                _ if uses_mma => KernelSetting::Applied(name.into()),
                _ => KernelSetting::Ignored(name.into()),
            };

            report = report.with_setting("mma", choice);
        }

        if options.tma() {
            let choice = match (failure, rejected) {
                (Some(error), Some(KernelOperation::AsyncCopy(_))) => {
                    KernelSetting::Rejected { requested: "TMA".into(), reason: error.to_string() }
                }
                _ if uses_tma => KernelSetting::Applied("TMA".into()),
                _ => KernelSetting::Ignored("TMA".into()),
            };
            report = report.with_setting("tma", choice);
        }

        if options.exponential() != Exponential::Default {
            let name = "ex2.approx.ftz.f32".into();
            let choice = if uses_approximate_exp { KernelSetting::Applied(name) } else { KernelSetting::Ignored(name) };
            report = report.with_setting("approximate_exp", choice);
        }

        if options.exponential() == Exponential::BaseTwoDifferences {
            let name = "paired F32 fma(x, log2(e), -y) for an existing base-two shift".into();
            let choice = if plan.as_ref().is_ok_and(Plan::has_base_two_shift) {
                KernelSetting::Applied(name)
            } else {
                KernelSetting::Ignored(name)
            };
            report = report.with_setting("base_two_shift", choice);
        }

        if matches!(
            options.exponential(),
            Exponential::FusedDifferences | Exponential::BaseTwoDifferences | Exponential::Mixed(_)
        ) {
            let name = "paired F32 multiply-add for base-two exponential arguments".into();
            let choice = if plan.as_ref().is_ok_and(Plan::can_fuse_differences) {
                KernelSetting::Applied(name)
            } else {
                KernelSetting::Ignored(name)
            };
            report = report.with_setting("fused_differences", choice);
        }

        if let Exponential::Mixed(cubic) = options.exponential() {
            let name = format!("coefficient bits {:08x?}, pair mask {:#018x}", cubic.coefficients(), cubic.pairs());
            let choice = if plan.as_ref().is_ok_and(Plan::can_mix_exp2) {
                KernelSetting::Applied(name)
            } else {
                KernelSetting::Ignored(name)
            };
            report = report.with_setting("mixed_exp2", choice);
        }

        if options.reassociated_rows() {
            let order = options.row_reduction();
            let name = if order == RowReduction::Four {
                "four partial accumulators per complete F32 row"
            } else {
                "eight partial accumulators per F32 row"
            }
            .into();
            let choice = if plan.as_ref().is_ok_and(|plan| plan.can_reassociate_rows(order)) {
                KernelSetting::Applied(name)
            } else {
                KernelSetting::Ignored(name)
            };
            report = report.with_setting("reassociated_rows", choice);
        }

        if options.precise_reciprocal() {
            let name = "round-to-nearest F32 reciprocal in sum * (1 / row)".into();
            let choice = if plan.as_ref().is_ok_and(Plan::has_row_reciprocal) {
                KernelSetting::Applied(name)
            } else {
                KernelSetting::Ignored(name)
            };
            report = report.with_setting("precise_reciprocal", choice);
        }

        if options.fused_log_add() {
            let name = "F32 LN_2 * fma(x, LOG2_E, lg2.approx.ftz(y))".into();
            let choice = if plan.as_ref().is_ok_and(Plan::can_fuse_log_add) {
                KernelSetting::Applied(name)
            } else {
                KernelSetting::Ignored(name)
            };
            report = report.with_setting("fused_log_add", choice);
        }

        report
    }
}

impl KernelCompilerConfiguration for Compiler {
    type Target = Target;
    type Options = Options;
    type Error = Error;

    fn configuration_key(
        &self,
        target: &Target,
        options: &Options,
        schedule: &KernelSchedule,
    ) -> Result<Vec<u8>, KernelCompilationError<Error>> {
        Ok(format!(
            "Mosaic GPU {}; lowering {}; analysis {}; xla {}; jax {}; serde {}; resource {}; {:?}; {:?}; \
             pipeline_stages={:?}; buffering_depth={:?}; producer_warps={:?}; persistent_workers={:?}; \
             maximum_scratch_bytes={:?}",
            COMPILER_SCHEMA_VERSION,
            LOWERING_SHA256,
            KERNEL_ANALYSIS_SHA256,
            XLA_COMMIT,
            JAX_COMMIT,
            MOSAIC_GPU_SERDE_VERSION,
            MOSAIC_GPU_RESOURCE_SCHEMA_VERSION,
            target,
            options,
            schedule.pipeline_stages(),
            schedule.buffering_depth(),
            schedule.producer_warps(),
            schedule.persistent_workers(),
            schedule.maximum_scratch_bytes(),
        )
        .into_bytes())
    }

    fn code_generation_key(
        &self,
        target: &Target,
        options: &Options,
        report: &KernelCompilerReport,
    ) -> Result<Vec<u8>, KernelCompilationError<Error>> {
        let mut options = options.clone();

        if matches!(report.settings().get("mma"), Some(KernelSetting::Ignored(_))) {
            options.mma = None;
        }

        if matches!(report.settings().get("tma"), Some(KernelSetting::Ignored(_))) {
            options.tma = false;
        }

        if matches!(report.settings().get("approximate_exp"), Some(KernelSetting::Ignored(_))) {
            options.exponential = Exponential::Default;
        } else if matches!(report.settings().get("fused_differences"), Some(KernelSetting::Ignored(_))) {
            options.exponential = Exponential::Approximate;
        } else if matches!(report.settings().get("mixed_exp2"), Some(KernelSetting::Ignored(_)))
            || matches!(report.settings().get("base_two_shift"), Some(KernelSetting::Ignored(_)))
        {
            options.exponential = Exponential::FusedDifferences;
        }

        if matches!(report.settings().get("reassociated_rows"), Some(KernelSetting::Ignored(_))) {
            options.row_reduction = RowReduction::Ordered;
        }

        if matches!(report.settings().get("precise_reciprocal"), Some(KernelSetting::Ignored(_))) {
            options.precise_reciprocal = false;
        }

        if matches!(report.settings().get("fused_log_add"), Some(KernelSetting::Ignored(_))) {
            options.fused_log_add = false;
        }

        // Tensor memory products can split their output channels to fit the scratch budget.
        options.maximum_instructions = Options::default().maximum_instructions;

        // A named requirement and automatic selection can produce the same code. Only the resolved decisions below
        // distinguish those trials. The configuration key used before admission retains the complete request.
        options.loop_schedule = LoopSchedule::Auto;
        options.launch = None;

        let mut schedule = report.effective_schedule();
        if options.mma != Some(Mma::Tmem) {
            schedule = schedule.without_maximum_scratch_bytes();
        }

        let mut key = self.configuration_key(target, &options, &schedule)?;

        // The report stores decisions in name order. Record every applied lowering decision, including individual
        // copy rings and product loops. The dense body settings describe the source program and can include source
        // locations. The normalized configuration above already covers effective options and portable hints.
        for (name, decision) in report.settings() {
            if name.starts_with("instruction[")
                || name.starts_with("layout[")
                || name.starts_with("element_type[")
                || name.starts_with("precision[")
                || name.starts_with("accumulator[")
                || name.starts_with("shared_buffer[")
                || name.starts_with("shared_scope[")
                || name == "shared_bytes"
                || name == "thread_roles"
                || name == "product_participants"
                || name == "product_registers"
                || name == "assembled_registers"
                || matches!(
                    name.as_str(),
                    "pipeline_stages"
                        | "buffering_depth"
                        | "producer_warps"
                        | "persistent_workers"
                        | "maximum_scratch_bytes"
                        | "mma"
                        | "tma"
                        | "approximate_exp"
                        | "reassociated_rows"
                        | "precise_reciprocal"
                        | "fused_log_add"
                        | "packed_store"
                )
            {
                continue;
            }

            match decision {
                KernelSetting::Applied(value) | KernelSetting::Emulated { effective: value, .. } => {
                    // Quote both strings so a separator within a value cannot introduce a second setting.
                    key.extend_from_slice(format!("; {name:?}={value:?}").as_bytes());
                }
                KernelSetting::Ignored(_) | KernelSetting::Rejected { .. } | KernelSetting::Unreported(_) => {}
            }
        }

        Ok(key)
    }
}

impl<Extension: GpuExtension> KernelCompiler<Extension> for Compiler {
    type Output = CompiledKernel;

    fn report(
        &self,
        kernel: &VerifiedKernel<'_, Extension>,
        target: &Target,
        options: &Options,
        schedule: &KernelSchedule,
    ) -> KernelCompilerReport {
        let original = |plan| Self::report_plan(kernel, target, options, schedule, plan, kernel, identity);
        if let Some(report) = ordered(kernel, options, |scheduled, options, order| {
            let plan = Plan::new(scheduled, target, options, schedule)?;
            let positions = order.positions();
            let report = Self::report_plan(scheduled, target, options, schedule, Ok(plan), kernel, |id| {
                if id.region() == order.body() { InstructionId::new(id.region(), positions[id.index()]) } else { id }
            });
            Ok(report.with_setting(
                format!("loop_order[{}]", order.body().index()),
                KernelSetting::Applied(format!("{:?}", order.indices())),
            ))
        }) {
            return report.unwrap_or_else(|error| original(Err(error)));
        }

        original(Plan::new(kernel, target, options, schedule))
    }

    #[inline]
    fn admit(
        &self,
        kernel: &VerifiedKernel<'_, Extension>,
        target: &Target,
        options: &Options,
        schedule: &KernelSchedule,
    ) -> Result<(), KernelCompilationError<Error>> {
        Self::plan(kernel, target, options, schedule)?;
        Ok(())
    }

    fn compile(
        &self,
        kernel: &VerifiedKernel<'_, Extension>,
        target: &Target,
        options: &Options,
        schedule: &KernelSchedule,
    ) -> Result<CompiledKernel, KernelCompilationError<Error>> {
        let mlir_context = Context::new();

        // Building the module checks admission before emitting MLIR and reuses the validated plan.
        let lowered = lowering::module(&mlir_context, kernel, target, options, schedule)?;

        let bytes = lowering::serialize(lowered.module())?;
        Ok(CompiledKernel {
            hash: Sha256::digest(&bytes).into(),
            #[cfg(feature = "xla")]
            source_hash: source_hash(kernel).map_err(Error::from)?,
            module: bytes,
            target: target.clone(),
            launch: lowered.launch(),
            buffer_types: lowered.buffer_types().to_vec(),
            parameter_slots: lowered.parameter_slots().to_vec(),
            shared_memory_bytes: lowered.shared_memory_bytes(),
            #[cfg(feature = "xla")]
            peers: options.peers.clone(),
        })
    }
}

impl From<Error> for KernelCompilationError<Error> {
    fn from(error: Error) -> Self {
        let (cause, location) = match &error {
            Error::Instruction { location, source } => (source.as_ref(), Some(location.clone())),
            error => (error, None),
        };

        if let Error::Unsupported { operation, reason } = cause {
            return Self::Unsupported {
                owner: "ryft_mosaic::kernels::gpu".to_owned(),
                operation,
                requested: reason.clone(),
                capability: "Mosaic GPU lowering".to_owned(),
                location: location.map(Box::new),
                source: Some(Box::new(error.into_cause())),
            };
        }

        Self::Compiler(error)
    }
}

/// Each WGMMA instruction consumes a 32-byte row from each of the two packed matrices.
fn wgmma_issue_width(data_type: DataType) -> usize {
    match data_type {
        DataType::I8 | DataType::F8E4M3FN | DataType::F8E5M2 => 32,
        _ => 16,
    }
}

/// Whether the matrix instructions can multiply matrices with these element types without block scales. Dense tensor
/// memory products also accept two `F32` matrices.
fn supports_product(left: DataType, right: DataType) -> bool {
    match left {
        DataType::I8 | DataType::F16 | DataType::BF16 => left == right,
        DataType::F8E4M3FN | DataType::F8E5M2 => matches!(right, DataType::F8E4M3FN | DataType::F8E5M2),
        _ => false,
    }
}

/// Returns the accumulator type for native products of `input` elements. This is `requested` if the matrix
/// instructions support it for these inputs and their default type otherwise.
fn accumulation_type(input: DataType, requested: Option<DataType>) -> DataType {
    match (input, requested) {
        (DataType::I8, _) => DataType::I32,
        (DataType::F16 | DataType::F8E4M3FN | DataType::F8E5M2, Some(DataType::F16)) => DataType::F16,
        _ => DataType::F32,
    }
}

/// Maximum number of committed WGMMA groups pending in one warpgroup.
const WGMMA_MAXIMUM_STAGES: usize = 8;

/// Maximum number of committed `cp.async` groups pending in one thread.
const MAXIMUM_COPY_GROUPS: usize = 8;

/// One warpgroup for the product ring and another for the preceding program's output.
const DEFERRED_STORE_THREADS: u32 = 2 * 128;

/// Four computation warps, one matrix issue warp and one copy warp.
const SPECIALIZED_THREADS: u32 = (4 + 1 + 1) * 32;

/// Two groups of four computation warps sharing the same matrix issuer and copy warp.
const PAIRED_ROW_THREADS: u32 = SPECIALIZED_THREADS + 128;

/// Maximum shared memory per block in bytes for a launch without shared memory opt-in.
pub(crate) const DEFAULT_SHARED_MEMORY_BYTES: usize = 48 * 1024;

/// Version of the Mosaic GPU compiler configuration key.
/// The lowering and analysis digests distinguish development builds that use the same schema.
const COMPILER_SCHEMA_VERSION: u32 = 1;

/// Hexadecimal SHA-256 digest of the production Rust tokens in this Mosaic GPU compiler.
const LOWERING_SHA256: &str = sources_sha256!(
    rust,
    include_str!("mod.rs"),
    include_str!("authoring/mod.rs"),
    include_str!("authoring/explicit.rs"),
    include_str!("authoring/matrices.rs"),
    include_str!("lowering/mod.rs"),
    include_str!("lowering/allocations.rs"),
    include_str!("lowering/arrays.rs"),
    include_str!("lowering/claims.rs"),
    include_str!("lowering/dimensions.rs"),
    include_str!("lowering/dual/mod.rs"),
    include_str!("lowering/dual/accumulation.rs"),
    include_str!("lowering/dual/contiguous.rs"),
    include_str!("lowering/dual/split_products/mod.rs"),
    include_str!("lowering/dual/split_products/barriers.rs"),
    include_str!("lowering/dual/split_products/protocol.rs"),
    include_str!("lowering/dual/whole_products.rs"),
    include_str!("lowering/dual/scaled.rs"),
    include_str!("lowering/dual/work.rs"),
    include_str!("lowering/epilogue.rs"),
    include_str!("lowering/fragments.rs"),
    include_str!("lowering/memory.rs"),
    include_str!("lowering/mma.rs"),
    include_str!("lowering/module.rs"),
    include_str!("lowering/nvfp4.rs"),
    include_str!("lowering/packed_store.rs"),
    include_str!("lowering/packing.rs"),
    include_str!("lowering/paired_ring.rs"),
    include_str!("lowering/pairs.rs"),
    include_str!("lowering/peers/mod.rs"),
    include_str!("lowering/peers/transfers.rs"),
    include_str!("lowering/pipeline.rs"),
    include_str!("lowering/placement.rs"),
    include_str!("lowering/products/mod.rs"),
    include_str!("lowering/products/paired.rs"),
    include_str!("lowering/quantization.rs"),
    include_str!("lowering/registers.rs"),
    include_str!("lowering/report.rs"),
    include_str!("lowering/rows.rs"),
    include_str!("lowering/scaled.rs"),
    include_str!("lowering/stores.rs"),
    include_str!("lowering/streams.rs"),
    include_str!("lowering/tiles.rs"),
    include_str!("lowering/transfers.rs"),
    include_str!("lowering/tmem.rs"),
    include_str!("lowering/validation.rs"),
    include_str!("native.rs"),
    include_str!("operations.rs"),
    include_str!("quantization.rs"),
    include_str!("scheduling/mod.rs"),
    include_str!("scheduling/split_products.rs"),
    include_str!("scheduling/explicit.rs"),
    include_str!("scheduling/groups.rs"),
    include_str!("scheduling/whole_products.rs"),
    include_str!("scheduling/issues.rs"),
    include_str!("scheduling/program.rs"),
    include_str!("scheduling/roles.rs"),
    include_str!("scheduling/single_block.rs"),
    include_str!("scheduling/placement.rs"),
    include_str!("scheduling/wgmma.rs"),
    include_str!("scheduling/work.rs"),
    include_str!("synchronization.rs"),
    include_str!("tmem.rs"),
);

/// Resources attributed to a loop body in a compiler report. Captures and nested loops own their own storage.
#[derive(Copy, Clone, Default)]
struct LoopResources {
    /// Maximum number of copy slots or product pipeline stages in this region.
    stages: usize,

    /// Maximum number of outstanding WGMMA groups, independent of any explicit copy depth.
    matrix_groups: usize,

    /// Shared bytes for the local arrays, matrix transports and transaction barriers before alignment.
    shared_bytes: usize,

    /// Physical columns of tensor memory live in the body.
    columns: usize,
}

/// A compiler assignment follows the semantic key, but its output must also match the loop settings.
fn source_hash<Extension: KernelExtension>(kernel: &VerifiedKernel<'_, Extension>) -> Result<[u8; 32], TypeError> {
    let mut hash = Sha256::new();
    hash.update(kernel.definition().semantic_key()?);
    for (index, stages) in kernel.definition().loop_pipeline_stages() {
        hash.update((index as u64).to_le_bytes());
        hash.update((stages.get() as u64).to_le_bytes());
    }
    Ok(hash.finalize().into())
}

/// Bounds pipeline and copy depth by the largest number of groups that can be outstanding in this kernel. Returns
/// the effective kernel-wide WGMMA group limit separately because a deeper copy ring can hide a change in waits.
fn effective_schedule<Extension: GpuExtension>(
    kernel: &VerifiedKernel<'_, Extension>,
    options: &Options,
    schedule: &KernelSchedule,
    plan: Result<&Plan, &Error>,
    loops: &mut [LoopResources],
) -> (KernelSchedule, usize) {
    let body = kernel.definition().body();
    let mut matrix_groups = 0;
    let mut ring_stages = 0;

    // Matrix prefetches issue in pairs between native operations, which drain all earlier groups.
    let prefetch = plan.is_ok_and(|plan| !plan.prefetches().is_empty());
    let mut maximum_groups = if prefetch { 2 } else { 0 };
    let mut pending_groups = Vec::new();
    for (id, instruction) in body.entry_region_ref().instructions_in_closure() {
        if !pending_groups.is_empty() && plan.is_ok_and(|plan| plan.drains_copy_groups(id, instruction)) {
            pending_groups.clear();
        }

        if let Some(index) = options.wgmma_lhs_index(instruction.operation()) {
            if plan.is_ok_and(|plan| plan.choices().wgmma().contains_key(&id)) {
                continue;
            }

            // A pair of independent products drains its groups together. A deeper pipeline cannot change
            // the waits once it can hold the longest sequence of issues in the kernel.
            if let Some(input) = instruction.inputs().get(index)
                && let ArrayIrType::Array(left) =
                    body.region(id.region()).unwrap().atoms()[input.index()].r#type().as_ref()
                && let [_, Dimension::Static(contraction)] = left.shape().dimensions()
            {
                let groups = plan
                    .ok()
                    .and_then(|plan| plan.wgmma_pair(id))
                    .unwrap_or_else(|| contraction / wgmma_issue_width(left.data_type()))
                    .min(WGMMA_MAXIMUM_STAGES);
                if let Some(usage) = loops.get_mut(id.region().index()) {
                    usage.matrix_groups = usage.matrix_groups.max(groups);
                } else {
                    matrix_groups = matrix_groups.max(groups);
                }
            }

            continue;
        }

        match instruction.operation() {
            KernelOperation::AsyncCopy(_) if !options.tma() && maximum_groups < MAXIMUM_COPY_GROUPS => {
                if issues_copy_group(kernel, id) {
                    pending_groups.push(ValueId::new(id.region(), instruction.outputs()[0]));
                    maximum_groups = maximum_groups.max(pending_groups.len());
                }
            }
            KernelOperation::Wait(_) => {
                // A wait completes the FIFO prefix through its token.
                let token = ValueId::new(id.region(), instruction.inputs()[0]);
                if let Some(position) = pending_groups.iter().position(|owner| *owner == token) {
                    pending_groups.drain(..=position);
                }
            }
            _ => {}
        }
    }

    // A local override cannot make the kernel-wide default effective. Bound the latter only by groups
    // actually scheduled from it, even if an annotated loop uses more stages.
    if !loops.is_empty() {
        for (index, region) in body.regions().iter().enumerate() {
            for instruction in region.instructions() {
                let nested = instruction.regions();
                if nested.is_empty() {
                    continue;
                }

                let stages = nested.iter().map(|id| loops[id.index()].stages).max().unwrap();
                let groups = nested.iter().map(|id| loops[id.index()].matrix_groups).max().unwrap();
                if let KernelOperation::Portable(ArrayIrOperation::While(operation)) = instruction.operation() {
                    if operation.pipeline_stages().is_none() {
                        matrix_groups = matrix_groups.max(groups);
                        ring_stages = ring_stages.max(stages);
                    }
                } else {
                    loops[index].stages = loops[index].stages.max(stages);
                    loops[index].matrix_groups = loops[index].matrix_groups.max(groups);
                }
            }
        }

        let entry = loops[body.entry().index()];

        ring_stages = ring_stages.max(entry.stages);
        matrix_groups = matrix_groups.max(entry.matrix_groups);
    }

    let mut effective = schedule.without_pipeline_stages().without_buffering_depth().without_persistent_workers();
    if let Ok(plan) = plan
        && let Some(workers) = plan.persistent_workers(schedule)
    {
        effective = effective.with_persistent_workers(workers);
    }

    if plan.is_ok_and(|plan| plan.has_copy_warp(maximum_groups)) {
        effective = effective.with_producer_warps(NonZeroUsize::MIN);
    } else if !prefetch {
        effective = effective.without_producer_warps();
    }

    // Two copy pipelines with the same rings can share a trial regardless of how their depths were requested.
    // A WGMMA loop also uses the default for its wait groups. Keep that limit separate from any pinned ring.
    let matrix_groups = schedule.pipeline_stages().unwrap_or(NonZeroUsize::MIN).get().min(matrix_groups);
    if let Some(stages) = NonZeroUsize::new(matrix_groups.max(ring_stages)) {
        effective = effective.with_pipeline_stages(stages);
    }

    let depth =
        plan.map_or_else(|_| schedule.buffering_depth().unwrap_or(NonZeroUsize::MIN), |plan| plan.copy_depth(schedule));
    if depth.get() <= MAXIMUM_COPY_GROUPS
        && let Some(maximum) = NonZeroUsize::new(maximum_groups)
    {
        effective = effective.with_buffering_depth(depth.min(maximum));
    }

    (effective, matrix_groups)
}

/// Returns whether an ordinary asynchronous copy commits a group. Empty windows issue no transfers and a lone
/// 16-bit value uses scalar cleanup only.
fn issues_copy_group<Extension: KernelExtension>(kernel: &VerifiedKernel<'_, Extension>, id: InstructionId) -> bool {
    let body = kernel.definition().body();
    let destination = body.instruction(id).unwrap().inputs()[1];
    let destination = body.region(id.region()).unwrap().atoms()[destination.index()].r#type();
    let ArrayIrType::Reference(reference) = destination.as_ref() else { return false };
    let array = reference.referent();
    let count = array.element_count().ok().flatten().unwrap_or(0);
    match array.data_type() {
        DataType::F16 | DataType::BF16 => count >= 2,
        data_type => count != 0 && matches!(data_type.bit_width(), 32 | 64),
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::collections::{BTreeSet, HashMap};
    use std::fmt::Debug;
    use std::fs::read_dir;
    use std::path::Path;
    use std::slice::from_ref;

    #[cfg(feature = "xla")]
    use std::path::PathBuf;

    use indoc::indoc;
    use pretty_assertions::assert_eq;

    use ryft_core::{
        Add, ArrayIrOperation, ArrayOperation, Compare, Context as CoreContext, ConvertElementType, DataType,
        DimensionBounds, DimensionFromScalarOperation, DimensionVariable, DotOperation, Instruction,
        LogAddExpOperation, Memory, Mul, Program, ReferenceRead, ReferenceWrite, Region, RegionId, bf16,
    };
    use ryft_kernels::KernelOperation::Extension;
    use ryft_kernels::{
        BoundaryPolicy, Grid, GridAxis, KernelCallOperation, KernelContextExtension, KernelParameter,
        KernelParameterAccess, MappingExpression, ParameterWindow,
    };
    use ryft_macros::kernel;
    use ryft_mlir::dialects::mosaic::gpu::mosaic_gpu_serde_version;
    use ryft_mlir::{Operation, OperationRef, OperationResultRef, Value, WalkOrder, WalkResult};

    #[cfg(feature = "xla")]
    use ryft_core::{CompilationTracer, MeshAxis, MeshAxisType, Reshape, StagedFunction};
    #[cfg(feature = "xla")]
    use ryft_kernels::KernelCallContext;
    #[cfg(feature = "xla")]
    use ryft_pjrt::{ClientOptions, GpuClientOptions, GpuMemoryAllocator, Value as PjrtValue, load_plugin};
    #[cfg(feature = "xla")]
    use ryft_xla::{
        Array as XlaArray, CompilationOptions, Error as XlaError, KernelCompilerBinding, Session, Value as XlaValue,
    };

    use crate::kernels::gpu::operations::GpuOperation::Tmem;
    use crate::kernels::gpu::scheduling::{LoopWork, Schedule, WarpRole};

    #[cfg(feature = "xla")]
    use crate::xla::MosaicGpuCustomCallAdapter;

    use super::*;

    /// Creates a session on the CUDA devices of this machine.
    #[cfg(feature = "xla")]
    pub(crate) fn gpu_session() -> Session {
        let path = ["PJRT_PLUGIN_CUDA_13_LIB", "PJRT_PLUGIN_CUDA_12_LIB"].into_iter().find_map(std::env::var_os);
        let path = PathBuf::from(path.expect("set `PJRT_PLUGIN_CUDA_13_LIB` or `PJRT_PLUGIN_CUDA_12_LIB`"));
        let options = ClientOptions::GPU(GpuClientOptions {
            allocator: GpuMemoryAllocator::CudaAsync { memory_fraction_to_preallocate: None },
            ..Default::default()
        });
        Session::builder().plugin(load_plugin(&path).unwrap()).client_options(options).build().unwrap()
    }

    /// Returns the target of the first GPU of `session` with the default shared memory.
    #[cfg(feature = "xla")]
    pub(crate) fn gpu_target(session: &Session) -> Target {
        let device = session.client().addressable_devices().unwrap().remove(0);
        let PjrtValue::String(capability) = device.attribute("compute_capability").unwrap() else { panic!() };
        let (major, minor) = capability.split_once('.').unwrap();
        Target::new(major.parse().unwrap(), minor.parse().unwrap()).unwrap()
    }

    /// Returns a compiler binding for the first GPU of `session`.
    #[cfg(feature = "xla")]
    pub(crate) fn gpu_binding(session: &Session, options: Options, schedule: KernelSchedule) -> KernelCompilerBinding {
        KernelCompilerBinding::new_with_extensions::<_, _, GpuOperation>(
            Compiler,
            gpu_target(session),
            options,
            schedule,
            MosaicGpuCustomCallAdapter,
            1024,
        )
        .unwrap()
    }

    /// Compiles a kernel with one output, runs it on the first GPU of `session` and returns the bytes of the output.
    #[cfg(feature = "xla")]
    pub(crate) fn run_gpu_kernel(
        session: &Session,
        definition: &KernelDefinition<GpuOperation>,
        binding: KernelCompilerBinding,
        inputs: &[Array],
    ) -> Vec<u8> {
        let mut outputs = run_gpu_kernel_outputs(session, definition, binding, inputs);
        assert_eq!(outputs.len(), 1);
        outputs.pop().unwrap()
    }

    /// Runs the kernel on the first GPU of `session` and returns the bytes of its arrays in output order.
    #[cfg(feature = "xla")]
    pub(crate) fn run_gpu_kernel_outputs(
        session: &Session,
        definition: &KernelDefinition<GpuOperation>,
        binding: KernelCompilerBinding,
        inputs: &[Array],
    ) -> Vec<Vec<u8>> {
        try_run_gpu_kernel(session, definition, binding, inputs).unwrap()
    }

    /// Runs the kernel like [`run_gpu_kernel_outputs`] but returns the error if the device rejects the launch or the
    /// kernel traps. The device can stay unusable for the rest of the process after a trap.
    #[cfg(feature = "xla")]
    pub(crate) fn try_run_gpu_kernel(
        session: &Session,
        definition: &KernelDefinition<GpuOperation>,
        binding: KernelCompilerBinding,
        inputs: &[Array],
    ) -> Result<Vec<Vec<u8>>, XlaError> {
        let mesh = session.mesh([MeshAxis::new("device", 1, MeshAxisType::Auto).unwrap()]).unwrap();
        let session = session.with_device_mesh(mesh.clone());
        let staged = StagedFunction::<Session, Vec<ArrayIrType>, Vec<ArrayIrType>>::stage(
            |_, _, inputs: Vec<CompilationTracer<Session>>| Ok(inputs[0].context().call_kernel(definition, &inputs)?),
            vec![],
            definition.operation().input_types(),
            CompilationOptions::new(mesh).with_kernel_compiler_binding(binding),
        )
        .unwrap();
        let compiled = staged.lower(&session).unwrap().compile(&session).unwrap();

        let arguments = inputs.iter().map(|input| {
            let r#type = input.r#type().into_owned();
            XlaValue::Array(XlaArray::from_host_buffer(&session, r#type, None, None, input.storage_bytes()).unwrap())
        });
        let outputs = compiled.executable().execute(&session, arguments.collect())?;
        outputs
            .into_iter()
            .map(|output| {
                let XlaValue::Array(output) = output else { panic!("expected an array") };
                output.copy_to_host_bytes()
            })
            .collect()
    }

    /// Returns `true` if `error` reports that a kernel trapped.
    #[cfg(feature = "xla")]
    pub(crate) fn is_trap(error: &XlaError) -> bool {
        let message = error.to_string();
        message.contains("CUDA_ERROR_LAUNCH_FAILED") || message.contains("CUDA_ERROR_ILLEGAL_INSTRUCTION")
    }

    /// Returns inputs for scaled dot-product attention with 16 elements in each query and key.
    #[cfg(feature = "xla")]
    pub(crate) fn attention_inputs(data_type: DataType, rows: usize, columns: usize) -> [Array; 3] {
        [(rows, 16, 7), (16, columns, 11), (columns, 16, 13)].map(|(rows, columns, period)| {
            let values = (0..rows * columns).map(|index| (index % period) as f32 * 0.125 - 0.5).collect();
            Array::matrix(rows, columns, values).unwrap().convert_element_type(data_type).unwrap()
        })
    }

    /// Runs `definition` on the first GPU of `session` and compares its `F32` outputs with the host interpreter. The
    /// absolute difference can be at most `tolerance`.
    #[cfg(feature = "xla")]
    pub(crate) fn check_gpu_kernel(
        session: &Session,
        definition: &KernelDefinition<GpuOperation>,
        binding: KernelCompilerBinding,
        inputs: &[Array],
        tolerance: f32,
    ) {
        let expected = definition.interpret(inputs.to_vec(), 1024).unwrap();
        let outputs = run_gpu_kernel_outputs(session, definition, binding, inputs);
        assert_eq!(outputs.len(), expected.len());
        for (output, expected) in outputs.iter().zip(&expected) {
            let (output, remainder) = output.as_chunks::<4>();
            assert!(remainder.is_empty());
            let expected = expected.elements::<f32>().unwrap();
            assert_eq!(output.len(), expected.len());
            for (index, (output, expected)) in output.iter().zip(&expected).enumerate() {
                let output = f32::from_ne_bytes(*output);
                assert!(
                    output.to_bits() == expected.to_bits()
                        || output.is_nan() && expected.is_nan()
                        || tolerance > 0.0 && (output - expected).abs() <= tolerance,
                    "element {index}: {output} differs from {expected}",
                );
            }
        }
    }

    /// Stages the extension through the same array helper boundary as ordinary kernel arithmetic.
    #[kernel(crate = "ryft_kernels", extension = self::GpuOperation)]
    fn dense(
        #[input(data_type = U8, rank = 2)] left: &Array,
        #[input(data_type = U8, rank = 2)] right: &Array,
        #[input(data_type = F8E4M3FN, rank = 2)] left_scales: &Array,
        #[input(data_type = F8E4M3FN, rank = 2)] right_scales: &Array,
        #[input(data_type = F32, rank = 2)] addend: &Array,
        #[input(data_type = F32, rank = 0)] tensor_scale: &Array,
        #[output(data_type = F32, shape = [left.shape()[0], right.shape()[0]])] output: &mut Array,
    ) {
        output.store(self::nvfp4_matmul(
            left.load(),
            right.load(),
            left_scales.load(),
            right_scales.load(),
            addend.load(),
            tensor_scale.load(),
        ));
    }

    /// Specializes the macro kernel for one native 16-by-8 tile.
    pub(crate) fn dense_definition() -> KernelDefinition<GpuOperation> {
        dense::definition(
            &ArrayType::new_static(DataType::U8, [16, 32]),
            &ArrayType::new_static(DataType::U8, [8, 32]),
            &ArrayType::new_static(DataType::F8E4M3FN, [16, 4]),
            &ArrayType::new_static(DataType::F8E4M3FN, [8, 4]),
            &ArrayType::new_static(DataType::F32, [16, 8]),
            &ArrayType::scalar(DataType::F32),
        )
        .unwrap()
    }

    /// Loads packed tiles in reverse product order. Multiple windows also carry a scale for each row.
    #[kernel(crate = "ryft_kernels")]
    fn projection<const AXIS: usize, const WIDTH: usize, const WINDOWS: usize>(
        #[input(data_type = BF16, rank = 2)] left: &Array,
        #[input(data_type = BF16, rank = 2)] projections: &Array,
        #[input(data_type = BF16, rank = 2)] weights: &Array,
        #[input(data_type = U32, rank = 0)] limit: &Array,
        #[output(data_type = F32, shape = [128, weights.shape()[1] / WIDTH])] output: &mut Array,
    ) {
        let matrix = left.load();
        let first = projections.tiles([1, projections.shape()[1]]).pad(0.0);
        let second = weights.tiles([1, weights.shape()[1]]).pad(0.0);
        let end = limit.load();
        let mut total = full::<f32>([128, weights.shape()[1] / WIDTH], 3.0);
        #[specialize]
        let mut scale = if WINDOWS > 1 { ones::<f32>([128, 1]) } else { ones::<f32>([]) };

        #[unroll]
        for _window in 0..WINDOWS {
            let mut index = 0u32;
            #[bound(3)]
            while index < end {
                let weight = second
                    .load([index, 0u32])
                    .reshape([weights.shape()[1] / WIDTH / 8, WIDTH / 8, 8, 8])
                    .transpose([1, 2, 0, 3])
                    .reshape([WIDTH, weights.shape()[1] / WIDTH]);
                let projection = first
                    .load([index, 0u32])
                    .reshape([WIDTH / 8, left.shape()[1] / 8, 8, 8])
                    .transpose([1, 2, 0, 3])
                    .reshape([left.shape()[1], WIDTH]);
                let values = matrix.dot::<f32>(projection);
                let peak = values.reduce_max_keep_dims([AXIS]);
                let shifted = (values - peak) as bf16;
                #[specialize]
                if WINDOWS > 1 {
                    total = total * scale + shifted.dot::<f32>(weight);
                    scale += peak;
                } else {
                    total += shifted.dot::<f32>(weight);
                }
                index += 1u32;
            }
        }

        #[specialize]
        let result = if WINDOWS > 1 { total / scale } else { total };
        output.store(result);
    }

    /// Varies the two contraction dimensions and the output width independently.
    pub(crate) fn projection_definition<const AXIS: usize, const WIDTH: usize, const WINDOWS: usize>(
        contraction: usize,
        channels: usize,
    ) -> KernelDefinition {
        projection::definition::<AXIS, WIDTH, WINDOWS>(
            &ArrayType::new_static(DataType::BF16, [128, contraction]),
            &ArrayType::new_static(DataType::BF16, [3, contraction * WIDTH]),
            &ArrayType::new_static(DataType::BF16, [3, WIDTH * channels]),
            &ArrayType::scalar(DataType::U32),
        )
        .unwrap()
    }

    /// Squares four tiles, recording the first event before the square and the rest after it. Each program's
    /// trace window has `words` entries between two guards that no marker may touch. Omit the trace parameter
    /// entirely for an empty `ids` slice.
    pub(crate) fn trace_events(words: usize, ids: &[u32]) -> KernelDefinition<GpuOperation> {
        let vector = ArrayType::new_static(DataType::F32, [512]);
        let tile = ParameterWindow::BlockIndices {
            block_shape: vec![128],
            boundary: BoundaryPolicy::InBounds,
            indices: vec![MappingExpression::GridCoordinate(0)],
        };
        let grid = Grid::new(vec![GridAxis::parallel(4)]).unwrap();
        let mut parameters = vec![
            (vector.clone(), KernelParameterAccess::ReadOnly, tile.clone()),
            (vector, KernelParameterAccess::WriteOnly, tile),
        ];
        if !ids.is_empty() {
            let stride = words + 2;
            let traces = ArrayType::new_static(DataType::U64, [4 * stride]);
            let start = MappingExpression::GridCoordinate(0) * MappingExpression::Constant(stride);
            let window = ParameterWindow::ElementStarts {
                block_shape: vec![words],
                boundary: BoundaryPolicy::InBounds,
                starts: vec![start + MappingExpression::Constant(1)],
            };
            parameters.push((traces, KernelParameterAccess::ReadWrite, window));
        }

        let call = KernelCallOperation::from_windows(grid, parameters, vec![]).unwrap();
        KernelDefinition::trace(call, |(references, _)| {
            let mut ids = ids.iter();
            if let Some(&id) = ids.next() {
                trace_event(&references[2], id)?;
            }

            let input = references[0].read()?;
            references[1].write(&input.mul(&input)?)?;

            for &id in ids {
                trace_event(&references[2], id)?;
            }
            Ok(())
        })
        .unwrap()
    }

    /// Returns the dynamic shared memory per block that the launch of `module` requests.
    fn requested_shared_memory(module: &Module<'_, '_>) -> usize {
        let [launch] = named_operations(module, "gpu.launch");
        let size = launch.operand_value(launch.operand_count() - 1).unwrap();
        let constant = size.cast::<OperationResultRef>().unwrap().operation().unwrap();
        constant.integer_attribute("value").unwrap().signless_value() as usize
    }

    /// Stages a product with both inputs loaded before allocating the tensor memory accumulator.
    pub(crate) fn tmem_definition() -> KernelDefinition<GpuOperation> {
        /// Uses one allocation, commit, wait and release.
        #[kernel(crate = "ryft_kernels", extension = self::GpuOperation)]
        fn product(
            #[input(data_type = BF16, rank = 2)] left: &Array,
            #[input(data_type = BF16, rank = 2)] right: &Array,
            #[output(data_type = F32, shape = [128, 32])] output: &mut Array,
        ) {
            output.store(tmem_matmul(left.load(), right.load()));
        }

        product::definition(
            &ArrayType::new_static(DataType::BF16, [128, 16]),
            &ArrayType::new_static(DataType::BF16, [16, 32]),
        )
        .unwrap()
    }

    /// Stages a program that adds the product of the first two inputs to the last one, or ignores the last one if the
    /// operation does not accumulate. The inputs in between are the two scale matrices of a block-scaled product or the
    /// selectors of a sparse product. With `shared`, the program doubles the sum in `F32` or its own integer type,
    /// which requires the sum in shared memory. A left input in tensor memory then arrives with a store instead of a
    /// copy. The kernel runs the program `programs` times and concatenates the equal results along the rows.
    ///
    /// A runtime choice replaces the initial sum on the first iteration and adds a second product on the next.
    /// Each iteration waits for its own token.
    ///
    /// The result is the last output of `load`, which reads the allocation of input `source`. With a constant choice,
    /// the program loads and writes a product input before the wait. With `shared`, a result with 8-bit elements
    /// stays unchanged but is written twice, which also requires shared memory.
    pub(super) fn tmem_product(
        operation: TmemOperation,
        inputs: &[Array],
        source: usize,
        load: TmemOperation,
        shared: bool,
        programs: usize,
    ) -> KernelDefinition<GpuOperation> {
        let types = inputs.iter().map(|input| input.r#type().into_owned()).collect::<Vec<_>>();
        let sum = types.last().unwrap().clone();
        let extents = |r#type: &ArrayType| [0, 1].map(|axis| r#type.dimension(axis).value().unwrap() as u16);
        let loaded = &types[source];
        let doubled = shared && loaded.data_type().bit_width() > 8;
        let output = match loaded.data_type() {
            DataType::F16 | DataType::BF16 if doubled => DataType::F32,
            data_type => data_type,
        };
        let mut shape = extents(loaded).map(usize::from).to_vec();
        if load != TmemOperation::Load {
            shape.truncate(1);
        }
        let mut indices = vec![MappingExpression::Constant(0); shape.len()];
        indices[0] = MappingExpression::GridCoordinate(0);
        let window =
            ParameterWindow::BlockIndices { block_shape: shape.clone(), boundary: BoundaryPolicy::InBounds, indices };
        shape[0] *= programs;
        let results = ArrayType::new_static(output, shape);
        let parameters = types
            .iter()
            .map(|r#type| (r#type.clone(), KernelParameterAccess::ReadOnly, ParameterWindow::WholeArray))
            .chain([(results, KernelParameterAccess::WriteOnly, window)]);
        let grid = Grid::new(vec![GridAxis::parallel(programs)]).unwrap();
        let call = KernelCallOperation::from_windows(grid, parameters.collect(), vec![]).unwrap();

        KernelDefinition::trace(call, |(references, _)| {
            let context = references[0].context();
            let tmem = |operation: TmemOperation, inputs: &[_]| {
                context.bind(Extension(Tmem(operation.into())), vec![], inputs)
            };
            let complete = |token: &[_]| {
                tmem(TmemOperation::Commit, token)?;
                tmem(TmemOperation::Wait, token)
            };

            let mut values =
                references[..types.len()].iter().map(ReferenceRead::read).collect::<Result<Vec<_>, _>>()?;
            let [rows, columns] = extents(&sum);
            let allocate = TmemOperation::Allocate { rows, columns, data_type: sum.data_type() };
            let accumulator = tmem(allocate, &[])?.remove(0);
            tmem(TmemOperation::Store, &[values.pop().unwrap(), accumulator.clone()])?;

            // Replace the inputs that the product reads from tensor memory by their allocations.
            let mut allocations = vec![accumulator.clone()];
            if operation.left_in_tmem() {
                let [rows, columns] = extents(&types[0]);
                let allocate = TmemOperation::AllocateInput { rows, columns, data_type: types[0].data_type() };
                let input = tmem(allocate, &[])?.remove(0);
                let write = [values[0].clone(), input.clone()];
                if shared {
                    tmem(TmemOperation::Store, &write)?;
                } else {
                    complete(&tmem(TmemOperation::Copy, &write)?)?;
                }
                allocations.push(input.clone());
                values[0] = input;
            }
            for (value, r#type) in values.iter_mut().zip(&types).skip(2) {
                let (allocate, copy) = if r#type.data_type() == DataType::U8 {
                    let contraction = 128 * extents(r#type)[1];
                    (TmemOperation::AllocateSparseMetadata { rows, contraction }, TmemOperation::CopySparseMetadata)
                } else {
                    let [rows, blocks] = extents(r#type);
                    let data_type = r#type.data_type();
                    (TmemOperation::AllocateScales { rows, blocks, data_type }, TmemOperation::CopyScales)
                };
                let allocation = tmem(allocate, &[])?.remove(0);
                complete(&tmem(copy, &[value.clone(), allocation.clone()])?)?;
                allocations.push(allocation.clone());
                *value = allocation;
            }

            values.push(accumulator);
            let pending = if operation.accumulation() == Some(Accumulation::Runtime) {
                values = context.for_loop(0..2, None, values, |step, mut inputs| {
                    let context = step.context();
                    let bind = |operation: TmemOperation, inputs: &[_]| {
                        context.bind(Extension(Tmem(operation.into())), vec![], inputs)
                    };
                    inputs.push(step.greater_than(&context.scalar::<i64>(0)?)?);
                    let token = bind(operation, &inputs)?;
                    bind(TmemOperation::Commit, &token)?;
                    bind(TmemOperation::Wait, &token)?;
                    inputs.pop();
                    Ok(inputs)
                })?;
                None
            } else {
                let token = tmem(operation, &values)?;
                tmem(TmemOperation::Commit, &token)?;

                // Only a load of the accumulator must wait for the product.
                if source + 1 < types.len() {
                    Some(token)
                } else {
                    tmem(TmemOperation::Wait, &token)?;
                    None
                }
            };

            // The compiler writes the result without a shared copy only if the write directly follows the load.
            let result = tmem(load, &values[source..=source])?.pop().unwrap();
            if doubled {
                let result = result.convert_element_type(output)?;
                references[types.len()].write(&result.add(&result)?)?;
            } else {
                references[types.len()].write(&result)?;
                if shared {
                    references[types.len()].write(&result)?;
                }
            }

            if let Some(token) = pending {
                tmem(TmemOperation::Wait, &token)?;
            }

            for allocation in allocations {
                tmem(TmemOperation::Release, &[allocation])?;
            }
            Ok(())
        })
        .unwrap()
    }

    /// Uses 64 contraction positions of one sparse metadata tile. Both halves reside in the same allocation.
    pub(super) fn sliced_sparse_product(start: u16) -> KernelDefinition<GpuOperation> {
        sparse_product(TmemSlice::new(start, 64).unwrap(), None)
    }

    /// Selects the metadata for a sparse product with a fixed start or a literal index.
    fn sparse_product(slice: TmemSlice, index: Option<u32>) -> KernelDefinition<GpuOperation> {
        let left = ArrayType::new_static(DataType::BF16, [128, 32]);
        let right = ArrayType::new_static(DataType::BF16, [64, 64]);
        let metadata = ArrayType::new_static(DataType::U8, [1, 1, 128, 16]);
        let allocate = TmemOperation::AllocateSparseMetadata { rows: 128, contraction: 128 };
        let product = TmemOperation::MmaSparse { accumulate: false.into(), left_in_tmem: false }
            .with_slice(2, slice)
            .unwrap();
        sliced_product([left, right, metadata], 64, allocate, TmemOperation::CopySparseMetadata, product, index)
    }

    /// Multiplies two FP8 matrices with the first and last four scales of one 132-scale row. Each scale covers
    /// 32 consecutive contraction elements.
    pub(super) fn sliced_scale_product() -> KernelDefinition<GpuOperation> {
        let input = ArrayType::new_static(DataType::F8E4M3FN, [128, 128]);
        let scales = ArrayType::new_static(DataType::F8E8M0FNU, [128, 132]);
        let allocate = TmemOperation::AllocateScales { rows: 128, blocks: 132, data_type: DataType::F8E8M0FNU };
        let product = TmemOperation::MmaBlockScaled { accumulate: false.into(), left_in_tmem: false }
            .with_slice(2, TmemSlice::new(0, 4).unwrap())
            .unwrap()
            .with_slice(3, TmemSlice::new(128, 4).unwrap())
            .unwrap();
        sliced_product([input.clone(), input, scales], 128, allocate, TmemOperation::CopyScales, product, None)
    }

    /// Multiplies packed `E2M1` matrices of 2,112 contraction elements, so that each row consumes 132 scales. Two
    /// allocations for these scales would fill tensor memory. The matrices therefore read overlapping columns of the
    /// same allocation, and the right matrix skips the first four.
    #[cfg(feature = "xla")]
    pub(super) fn long_scale_product() -> KernelDefinition<GpuOperation> {
        let [left, right] = [128, 32].map(|rows| ArrayType::new_static(DataType::U8, [rows, 1056]));
        let scales = ArrayType::new_static(DataType::F8E8M0FNU, [128, 136]);
        let allocate = TmemOperation::AllocateScales { rows: 128, blocks: 136, data_type: DataType::F8E8M0FNU };
        let product = TmemOperation::MmaNvfp4 { accumulate: false.into(), left_in_tmem: false }
            .with_slice(2, TmemSlice::new(0, 132).unwrap())
            .unwrap()
            .with_slice(3, TmemSlice::new(4, 132).unwrap())
            .unwrap();
        sliced_product([left, right, scales], 32, allocate, TmemOperation::CopyScales, product, None)
    }

    /// Copies a complete tile, uses selected columns for the product and releases the original allocation.
    fn sliced_product(
        types: [ArrayType; 3],
        columns: u16,
        allocate: TmemOperation,
        copy: TmemOperation,
        product: TmemAccess,
        index: Option<u32>,
    ) -> KernelDefinition<GpuOperation> {
        let mut parameters = types
            .into_iter()
            .map(|array| KernelParameter::whole_array(array, KernelParameterAccess::ReadOnly).unwrap())
            .collect::<Vec<_>>();
        let output = ArrayType::new_static(DataType::F32, [128, usize::from(columns)]);
        parameters.push(KernelParameter::whole_array(output, KernelParameterAccess::WriteOnly).unwrap());
        let call = KernelCallOperation::new(Grid::empty(), parameters).unwrap();

        KernelDefinition::trace(call, |(references, _)| {
            let context = references[0].context();
            let bind = |operation: TmemOperation, inputs: &[_]| {
                context.bind(KernelOperation::Extension(GpuOperation::Tmem(operation.into())), vec![], inputs)
            };
            // Allocate the wider of the two tiles first. The sum is wider than the metadata but narrower than
            // the scales.
            let accumulator = TmemOperation::Allocate { rows: 128, columns, data_type: DataType::F32 };
            let sparse = product.operation().sparse();
            let order = if sparse { [accumulator, allocate] } else { [allocate, accumulator] };
            let first = bind(order[0], &[])?;
            let second = bind(order[1], &[])?;
            let (sum, tile) = if sparse { (&first, &second[0]) } else { (&second, &first[0]) };
            let token = bind(copy, &[references[2].read()?, tile.clone()])?;
            bind(TmemOperation::Commit, &token)?;
            bind(TmemOperation::Wait, &token)?;

            let left = MatrixRef::new(&references[0])?;
            let right = MatrixRef::new(&references[1])?;
            let scales = product.operation().block_scaled().then_some([tile, tile]);
            let index = index.map(|index| context.lift(ArrayIrValue::Array(Array::scalar(index)?))).transpose()?;
            let indices = index.iter().collect::<Vec<_>>();
            let token = [product.issue(&left, &right, scales, sparse.then_some(tile), &sum[0], None, &indices)?];
            bind(TmemOperation::Commit, &token)?;
            bind(TmemOperation::Wait, &token)?;

            let result = bind(TmemOperation::Load, sum)?;
            bind(TmemOperation::Release, &second)?;
            bind(TmemOperation::Release, &first)?;
            references[3].write(&result[0])
        })
        .unwrap()
    }

    /// Stages an identity with a read-write alias, so the same logical parameter owns two native slots.
    pub(crate) fn copy_definition(r#type: ArrayType) -> KernelDefinition {
        let parameter = KernelParameter::whole_array(r#type, KernelParameterAccess::ReadWrite).unwrap();
        let operation = KernelCallOperation::new(Grid::empty(), vec![parameter]).unwrap();
        KernelDefinition::trace(operation, |(references, _)| references[0].write(&references[0].read()?)).unwrap()
    }

    /// Stages a checked scalar conversion whose ordered assertion changes the native buffer slots.
    pub(crate) fn checked_scalar_definition(data_type: DataType) -> KernelDefinition {
        let scalar = ArrayType::scalar(data_type);
        let parameter = KernelParameter::whole_array(scalar, KernelParameterAccess::ReadWrite).unwrap();
        let operation = KernelCallOperation::new(Grid::empty(), vec![parameter]).unwrap();
        KernelDefinition::trace(operation, |(references, _)| {
            let value = references[0].read()?;
            value.context().bind(
                ArrayIrOperation::DimensionFromScalar(DimensionFromScalarOperation::new(
                    DimensionVariable::new("extent", DimensionBounds::new(0, Some(8)).unwrap()).into(),
                )),
                vec![],
                from_ref(&value),
            )?;
            references[0].write(&value)
        })
        .unwrap()
    }

    /// Reads an accumulator and updates it in place with two steps along the contraction.
    pub(crate) fn accumulator_call(
        rows: usize,
        data_types: [DataType; 2],
        accumulator_type: DataType,
    ) -> KernelCallOperation {
        let contraction = 2 * wgmma_issue_width(data_types[0]);
        let accumulator = ArrayType::new_static(accumulator_type, [rows, 16]);
        let left = ArrayType::new_static(data_types[0], [rows, contraction]);
        let right = ArrayType::new_static(data_types[1], [contraction, 16]);
        let parameters = vec![
            KernelParameter::whole_array(accumulator, KernelParameterAccess::ReadWrite).unwrap(),
            KernelParameter::whole_array(left, KernelParameterAccess::ReadOnly).unwrap(),
            KernelParameter::whole_array(right, KernelParameterAccess::ReadOnly).unwrap(),
        ];
        KernelCallOperation::new(Grid::empty(), parameters).unwrap()
    }

    /// Stages a warp product with an initial accumulator.
    pub(crate) fn warp_mma_definition(data_types: [DataType; 2]) -> KernelDefinition<GpuOperation> {
        KernelDefinition::trace(accumulator_call(32, data_types, DataType::F32), |(references, _)| {
            let inputs = [references[0].read()?, references[1].read()?, references[2].read()?];
            let operation = KernelOperation::Extension(GpuOperation::WarpMma);
            let result = references[0].context().bind(operation, vec![], &inputs)?;
            references[0].write(&result[0])
        })
        .unwrap()
    }

    /// Stages a warpgroup product with an initial `F32` accumulator.
    pub(crate) fn wgmma_accumulate_definition(
        rows: usize,
        data_types: [DataType; 2],
    ) -> KernelDefinition<GpuOperation> {
        KernelDefinition::trace(accumulator_call(rows, data_types, DataType::F32), |(references, _)| {
            let left = MatrixRef::new(&references[1])?;
            let right = MatrixRef::new(&references[2])?;
            references[0].write(&left.wgmma(&right, Some(&references[0].read()?))?)
        })
        .unwrap()
    }

    /// Stages an explicit two-group product and optionally adds a portable dot with its own contraction length.
    fn wgmma_definition(portable_contraction: Option<usize>) -> KernelDefinition<GpuOperation> {
        let mut parameters = Vec::new();
        for contraction in [32].into_iter().chain(portable_contraction) {
            for shape in [[64, contraction], [contraction, 8]] {
                let input = ArrayType::new_static(DataType::BF16, shape);
                parameters.push(KernelParameter::whole_array(input, KernelParameterAccess::ReadOnly).unwrap());
            }
        }
        let output = ArrayType::new_static(DataType::F32, [64, 8]);
        parameters.push(KernelParameter::whole_array(output, KernelParameterAccess::WriteOnly).unwrap());

        let call = KernelCallOperation::new(Grid::empty(), parameters).unwrap();
        KernelDefinition::trace(call, |(references, _)| {
            let context = references[0].context();
            let inputs = [references[0].read()?, references[1].read()?];
            let operation = KernelOperation::Extension(GpuOperation::Wgmma { accumulate: false });
            let product = context.bind(operation, vec![], &inputs)?;
            if portable_contraction.is_some() {
                let dot = DotOperation::matmul().with_accumulation_type(DataType::F32);
                let inputs = [references[2].read()?, references[3].read()?];
                let other = context.bind(ArrayIrOperation::Array(ArrayOperation::Dot(dot)), vec![], &inputs)?;
                references[4].write(&(product[0].clone() + other[0].clone()))
            } else {
                references[2].write(&product[0])
            }
        })
        .unwrap()
    }

    /// Stages two products with identical input shapes but independent pipeline settings.
    pub(super) fn product_loops<const ROWS: usize>() -> KernelDefinition {
        /// The first product drains each group immediately. The second follows the kernel schedule.
        #[kernel(crate = "ryft_kernels")]
        fn sum<const ROWS: usize>(
            #[input(data_type = BF16, rank = 2)] left: &Array,
            #[input(data_type = BF16, rank = 2)] right: &Array,
            #[output(data_type = F32, shape = [ROWS, 64])] output: &mut Array,
        ) {
            let matrix = left.load();
            let weights = right.load();
            let mut total = zeros::<f32>([ROWS, 64]);
            let mut first = 0u32;
            #[bound(2)]
            #[pipeline(stages = 1)]
            while first < 2u32 {
                total += matrix.dot::<f32>(weights);
                first += 1u32;
            }

            let mut second = 0u32;
            #[bound(2)]
            while second < 2u32 {
                total += matrix.dot::<f32>(weights);
                second += 1u32;
            }
            output.store(total);
        }

        sum::definition::<ROWS>(
            &ArrayType::new_static(DataType::BF16, [ROWS, 32]),
            &ArrayType::new_static(DataType::BF16, [32, 64]),
        )
        .unwrap()
    }

    /// Stages the two loops of [`product_loops`] with a single predicate and body.
    pub(super) fn shared_product_loops() -> KernelDefinition {
        share_loops(&product_loops::<64>())
    }

    /// Attaches the predicate and body of the first of two entry loops to both of them. Their bindings stay distinct.
    pub(super) fn share_loops(definition: &KernelDefinition) -> KernelDefinition {
        // Tracing creates distinct regions. Reuse the first pair at both call sites.
        let body = definition.body();
        let mut instructions = body.instructions().to_vec();
        let mut loops = instructions.iter_mut().filter(|instruction| !instruction.regions().is_empty());
        let first = loops.next().unwrap();
        let second = loops.next().unwrap();
        *second = Instruction::new(
            second.operation().clone(),
            second.inputs().to_vec(),
            second.outputs().to_vec(),
            first.regions().to_vec(),
        );
        let mut regions = first.regions().iter().map(|&id| body.region(id).unwrap().clone()).collect::<Vec<_>>();
        let entry = RegionId::new(regions.len());
        regions.push(Region::new(
            body.atoms().to_vec(),
            body.input_ids().to_vec(),
            body.output_ids().to_vec(),
            instructions,
        ));
        let shared =
            Program::new(body.input_structure().clone(), body.output_structure().clone(), regions, entry).unwrap();
        KernelDefinition::new(definition.operation().clone(), shared).unwrap()
    }

    /// Valid kernel that adds a scalar to itself in logarithmic space, which has no baseline scalar lowering.
    fn log_add_exp_definition() -> KernelDefinition {
        let scalar = ArrayType::scalar(DataType::F32);
        let parameter = KernelParameter::whole_array(scalar, KernelParameterAccess::ReadWrite).unwrap();
        let operation = KernelCallOperation::new(Grid::empty(), vec![parameter]).unwrap();
        KernelDefinition::trace(operation, |(references, _)| {
            let value = references[0].read()?;
            let outputs = value.context().bind(
                ArrayIrOperation::from(ArrayOperation::LogAddExp(LogAddExpOperation::new())),
                vec![],
                &[value.clone(), value.clone()],
            )?;
            references[0].write(&outputs[0])
        })
        .unwrap()
    }

    /// Returns the operations in preorder so callers can inspect attributes outside the walk's context borrow.
    pub(super) fn operations<'o, 'c, 't>(module: &'o Module<'c, 't>) -> Vec<OperationRef<'o, 'c, 't>> {
        let mut operations = Vec::new();
        module.as_operation().unwrap().walk(WalkOrder::PreOrder, |operation| {
            operations.push(operation);
            WalkResult::Advance
        });
        operations
    }

    /// Returns whether an operation has the given name or calls an intrinsic whose name starts with it.
    pub(super) fn is_named(operation: &OperationRef<'_, '_, '_>, name: &str) -> bool {
        operation.name().as_str() == Ok(name)
            || operation.name().as_str() == Ok("llvm.call_intrinsic")
                && operation.string_attribute("intrin").unwrap().string().as_str().unwrap().starts_with(name)
    }

    /// Returns the expected number of operations that are [called](is_named) `name` in program order.
    #[track_caller]
    pub(super) fn named_operations<'o, 'c, 't, const N: usize>(
        module: &'o Module<'c, 't>,
        name: &str,
    ) -> [OperationRef<'o, 'c, 't>; N] {
        let mut matches = operations(module);
        matches.retain(|operation| is_named(operation, name));
        match matches.try_into() {
            Ok(operations) => operations,
            Err(matches) => panic!("expected {N} operations named `{name}`, found {}", matches.len()),
        }
    }

    /// Asserts that `result` reports the unsupported operation of [`log_add_exp_definition`].
    fn assert_unsupported_log_add_exp<T: Debug>(result: Result<T, KernelCompilationError<Error>>) {
        let error = result.unwrap_err();
        let KernelCompilationError::Unsupported {
            owner,
            operation: "log_add_exp",
            requested,
            capability,
            location: Some(location),
            source: Some(source),
        } = &error
        else {
            panic!("{error:?}");
        };
        assert_eq!(owner, "ryft_mosaic::kernels::gpu");
        assert_eq!(requested, "operation or its metadata has no baseline scalar implementation");
        assert_eq!(capability, "Mosaic GPU lowering");
        assert_eq!(location.instruction().index(), 1);
        assert!(location.provenance().is_unknown());
        assert_eq!(
            error.to_string(),
            "kernel compiler `ryft_mosaic::kernels::gpu` cannot implement `log_add_exp` contract `operation or its \
             metadata has no baseline scalar implementation`: missing Mosaic GPU lowering at ^0[1]",
        );
        assert!(matches!(
            source.as_ref(),
            Error::Unsupported { operation: "log_add_exp", reason } if reason == requested,
        ));
    }

    /// Checks that selecting WGMMA on an unsupported target reports an invalid configuration.
    fn assert_invalid_wgmma<T>(result: Result<T, KernelCompilationError<Error>>) {
        assert!(matches!(
            result,
            Err(KernelCompilationError::Compiler(Error::Invalid { message }))
                if message == "`wgmma` requires compute capability `9.0`",
        ));
    }

    #[test]
    fn test_target_new() {
        let target = Target::new(9, 0).unwrap();
        assert_eq!(target.compute_capability(), (9, 0));
        assert_eq!(target.ptx_version(), None);
        assert_eq!(target.maximum_shared_memory_bytes(), 48 * 1024);
        assert_eq!(target.multiprocessor_count(), None);
        assert_eq!(HashMap::from([(target.clone(), "hopper")]).get(&target), Some(&"hopper"));
        assert_ne!(target, Target::new(12, 1).unwrap());
        assert!(matches!(
            Target::new(8, 0),
            Err(Error::Invalid { message })
                if message == "unsupported compute capability `8.0`, expected 9.0 through 12.9",
        ));
    }

    #[test]
    fn test_target_with_ptx_version() {
        let target = Target::new(10, 0).unwrap().with_ptx_version(9, 4);
        assert_eq!(target.ptx_version(), Some((9, 4)));

        // Only the declared version tells whether a toolchain for 9.0 has these fences. 10.0 needs a newer one anyway.
        assert!(!Target::new(9, 0).unwrap().supports_one_sided_fences());
        assert!(!Target::new(9, 0).unwrap().with_ptx_version(8, 5).supports_one_sided_fences());
        assert!(Target::new(9, 0).unwrap().with_ptx_version(8, 6).supports_one_sided_fences());
        assert!(Target::new(10, 0).unwrap().supports_one_sided_fences());
    }

    #[test]
    fn test_target_with_maximum_shared_memory_bytes() {
        assert_eq!(
            Target::new(9, 0)
                .unwrap()
                .with_maximum_shared_memory_bytes(0)
                .unwrap()
                .maximum_shared_memory_bytes(),
            0,
        );
        assert!(matches!(
            Target::new(9, 0).unwrap().with_maximum_shared_memory_bytes(i32::MAX as usize + 1),
            Err(Error::Invalid { message }) if message == "shared memory capacity exceeds the native byte count range",
        ));
    }

    #[test]
    fn test_target_validate_tmem_launch() {
        let launch = Launch::new(128).unwrap();
        for (major, minor) in [(10, 0), (10, 1), (10, 3), (10, 7), (11, 0)] {
            Target::new(major, minor).unwrap().validate_tmem_launch(launch).unwrap();
        }
        for (major, minor) in [(9, 0), (10, 2), (10, 4), (10, 6), (10, 8), (12, 0), (12, 1)] {
            assert!(matches!(
                Target::new(major, minor).unwrap().validate_tmem_launch(launch),
                Err(Error::Unsupported { operation: "mosaic_gpu.tmem", reason })
                    if reason == "`tcgen05` requires compute capability 10.0, 10.1, 10.3, 10.7, or 11.0 in the pinned \
                                  compiler",
            ));
        }

        let target = Target::new(10, 0).unwrap();
        let specialized = Launch::new(192).unwrap();
        target.validate_tmem_launch(specialized).unwrap();
        target.validate_tmem_launch(specialized.with_blocks_per_cluster(2).unwrap()).unwrap();
        for launch in [Launch::new(32).unwrap(), Launch::new(448).unwrap().with_blocks_per_cluster(2).unwrap()] {
            assert!(matches!(
                target.validate_tmem_launch(launch),
                Err(Error::Unsupported { operation: "mosaic_gpu.tmem", reason })
                    if reason == "`tcgen05` requires 128 or 192 threads per block",
            ));
        }
        for blocks in [4, 8] {
            assert!(matches!(
                target.validate_tmem_launch(specialized.with_blocks_per_cluster(blocks).unwrap()),
                Err(Error::Unsupported { operation: "mosaic_gpu.tmem", reason })
                    if reason == "`tcgen05` requires 128 threads per block in a cluster of more than two blocks",
            ));
        }
    }

    #[test]
    fn test_target_validate_tmem_ptx_version() {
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
            target.clone().with_ptx_version(major, minor).validate_tmem_launch(launch).unwrap();
            assert!(matches!(
                target.with_ptx_version(older.0, older.1).validate_tmem_launch(launch),
                Err(Error::Unsupported { operation: "mosaic_gpu.tmem", reason })
                    if reason == format!("`tcgen05` on this target requires PTX {major}.{minor} or later"),
            ));
        }
    }

    #[test]
    fn test_target_validate_tmem_product() {
        for (major, minor, integer) in [(10, 0, true), (10, 1, true), (10, 3, false), (10, 7, false), (11, 0, true)] {
            let target = Target::new(major, minor).unwrap();
            target.validate_tmem_product(DataType::BF16).unwrap();
            assert_eq!(target.validate_tmem_product(DataType::I8).is_ok(), integer);
        }
    }

    #[test]
    fn test_target_validate_nvfp4() {
        let launch = Launch::new(32).unwrap();
        let wide = Launch::new(64).unwrap();
        for (target, launch, expected) in [
            (Target::new(12, 0).unwrap().with_ptx_version(8, 7), launch, None),
            (Target::new(12, 1).unwrap().with_ptx_version(8, 8), launch, None),
            (
                Target::new(12, 1).unwrap().with_ptx_version(8, 7),
                launch,
                Some("native block scaled warp MMA on this target requires PTX 8.8 or later"),
            ),
            (
                Target::new(12, 0).unwrap(),
                wide,
                Some("native block scaled warp MMA requires exactly 32 threads per block"),
            ),
            (
                Target::new(10, 0).unwrap(),
                wide,
                Some("native block scaled warp MMA requires compute capability 12.0 or 12.1"),
            ),
        ] {
            let error = target.validate_nvfp4(launch, "mosaic_gpu.nvfp4").err();
            assert_eq!(
                error.map(|error| error.to_string()),
                expected.map(|reason| format!("Mosaic GPU cannot lower `mosaic_gpu.nvfp4`: {reason}")),
            );
        }
    }

    #[test]
    fn test_target_selects_fragment_schedule() {
        let selected = |major, minor| Target::new(major, minor).unwrap().selects_fragment_schedule();
        assert!(selected(12, 0) && selected(12, 1));
        assert!([(9, 0), (10, 0), (10, 3), (11, 0)].into_iter().all(|(major, minor)| !selected(major, minor)));
    }

    #[test]
    fn test_target_supports_optional_instructions() {
        // Each row lists atomic `F32` addition, an early release of left inputs, `tcgen05.ld.red` and `setmaxnreg`.
        for (capability, version, expected) in [
            ((9, 0), (9, 3), [false, false, false, true]),
            ((9, 0), (9, 4), [true, false, false, true]),
            ((10, 0), (9, 4), [true, false, false, true]),
            ((10, 1), (8, 8), [false, false, true, true]),
            ((10, 1), (9, 0), [false, false, false, true]),
            ((10, 3), (8, 8), [false, false, true, false]),
            ((10, 7), (9, 3), [false, false, false, false]),
            ((10, 7), (9, 4), [true, true, true, false]),
            ((11, 0), (9, 0), [false, false, true, true]),
            ((12, 0), (7, 9), [false, false, false, false]),
            ((12, 1), (9, 4), [true, false, false, false]),
        ] {
            let target = Target::new(capability.0, capability.1).unwrap();
            let declared = target.clone().with_ptx_version(version.0, version.1);
            let supported = [
                declared.supports_atomic_f32_add(),
                declared.supports_early_tmem_release(),
                declared.supports_tmem_load_reduce(),
                declared.validate_register_redistribution().is_ok(),
            ];
            assert_eq!(supported, expected, "{capability:?} with PTX {version:?}");

            // The first three have an equivalent, so they need a declared version.
            assert!(!target.supports_atomic_f32_add());
            assert!(!target.supports_early_tmem_release());
            assert!(!target.supports_tmem_load_reduce());
        }

        let target = Target::new(9, 0).unwrap();
        assert!(target.supports_dependent_launch());
        assert!(target.clone().with_ptx_version(7, 8).supports_dependent_launch());
        assert!(!target.with_ptx_version(7, 7).supports_dependent_launch());
    }

    #[test]
    fn test_target_shared_memory_capacity() {
        for (major, minor, kibibytes) in [
            (9, 0, 227),
            (10, 0, 227),
            (10, 1, 1024),
            (10, 3, 1024),
            (10, 7, 1024),
            (11, 0, 1024),
            (12, 0, 99),
            (12, 1, 99),
        ] {
            let target = Target::new(major, minor).unwrap();
            assert_eq!(target.shared_memory_capacity(), DEFAULT_SHARED_MEMORY_BYTES);

            // The targets without a known hardware limit keep the declared one.
            let target = target.with_maximum_shared_memory_bytes(1024 * 1024).unwrap();
            assert_eq!(target.shared_memory_capacity(), kibibytes * 1024);

            let schedule = KernelSchedule::new().with_maximum_scratch_bytes(16);
            assert_eq!(target.shared_memory_limit(&schedule), 16);
        }
    }

    #[test]
    fn test_target_with_multiprocessor_count() {
        let target = Target::new(10, 0).unwrap().with_multiprocessor_count(NonZeroUsize::new(32).unwrap());
        assert_eq!(target.multiprocessor_count().unwrap().get(), 32);
        assert_eq!(target.processors(), Some(32));
    }

    #[test]
    fn test_launch_new() {
        assert_eq!(Launch::new(1024).unwrap().threads_per_block(), 1024);
        assert_eq!(Launch::new(1).unwrap().blocks_per_cluster(), 1);

        for threads in [0, 1025] {
            assert!(matches!(
                Launch::new(threads),
                Err(Error::Invalid { message }) if message == "threads per block must be between 1 and 1024",
            ));
        }
    }

    #[test]
    fn test_launch_with_blocks_per_cluster() {
        let launch = Launch::new(128).unwrap();
        let clustered = launch.with_blocks_per_cluster(2).unwrap();
        assert_eq!(clustered.blocks_per_cluster(), 2);
        assert_eq!(clustered.with_blocks_per_cluster(1).unwrap(), launch);

        for blocks in [2, 4, 6, 8] {
            let launch = launch.with_blocks_per_cluster(blocks).unwrap();
            assert_eq!(launch.blocks_per_cluster(), blocks);
            assert_eq!(launch.blocks_per_program(), 2);
            assert_eq!(launch.programs_per_cluster(), blocks / 2);
            assert!(!launch.shares_tiles());
        }

        for blocks in [0, 3, 7, 9, 10] {
            assert!(matches!(
                launch.with_blocks_per_cluster(blocks),
                Err(Error::Invalid { message })
                    if message == "blocks per cluster must be 1, 2, 4, 6 or 8",
            ));
        }
    }

    #[test]
    fn test_launch_with_blocks_per_program() {
        let block = Launch::new(128).unwrap();
        let pair = block.with_blocks_per_cluster(2).unwrap();
        let separate = pair.with_blocks_per_program(1).unwrap();
        assert_eq!(separate.blocks_per_cluster(), 2);
        assert_eq!(separate.blocks_per_program(), 1);
        assert_eq!(separate.programs_per_cluster(), 2);
        assert!(separate.shares_tiles());

        // A new cluster size discards the earlier choice.
        assert_eq!(separate.with_blocks_per_program(2).unwrap(), pair);
        assert_eq!(separate.with_blocks_per_cluster(2).unwrap(), pair);
        assert_eq!(separate.with_blocks_per_cluster(1).unwrap(), block);

        let clusters = [4, 6, 8].map(|blocks| block.with_blocks_per_cluster(blocks).unwrap());
        for cluster in clusters {
            assert_eq!(cluster.with_blocks_per_program(2).unwrap(), cluster);
        }

        let missing = "blocks per program require a cluster, so select two blocks per cluster first";
        for (launch, blocks, expected) in [
            (block, 1, missing),
            (block, 2, missing),
            (clusters[0], 1, "one block per program requires two blocks per cluster"),
            (clusters[2], 1, "one block per program requires two blocks per cluster"),
            (block, 0, "blocks per program must be 1 or 2"),
            (pair, 0, "blocks per program must be 1 or 2"),
            (pair, 3, "blocks per program must be 1 or 2"),
            (clusters[0], 4, "blocks per program must be 1 or 2"),
        ] {
            assert!(matches!(
                launch.with_blocks_per_program(blocks),
                Err(Error::Invalid { message }) if message == expected,
            ));
        }
    }

    #[test]
    fn test_cubic_exp2_new() {
        let coefficients = [1.0, 0.6875, 0.25, 0.0625];
        assert!(CubicExp2::new(coefficients, 1).is_ok());
        assert!(CubicExp2::new(coefficients, 0).is_err());
        for invalid in [
            [0.5, 1.0, 0.25, 0.25],
            [1.0, -0.25, 1.0, 0.25],
            [1.0, f32::INFINITY, 0.0, 0.0],
            [1.0, 1.0, f32::NAN, 0.0],
            [1.0, 0.25, 0.25, 0.25],
            [1.0, 0.75, 0.25, 0.25],
        ] {
            assert!(matches!(CubicExp2::new(invalid, 1), Err(Error::Invalid { .. })));
        }
        for direction in [-1.0, 1.0] {
            let at_limit = [1.0, 0.5, 0.25, 0.25 + direction / 1024.0];
            assert!(CubicExp2::new(at_limit, 1).is_ok());
            let outside = [1.0, 0.5, 0.25, 0.25 + direction / 512.0];
            assert!(CubicExp2::new(outside, 1).is_err());
        }
    }

    #[test]
    fn test_cubic_exp2_coefficients() {
        let coefficients = [1.0, 0.6875, 0.25, 0.0625];
        let cubic = CubicExp2::new(coefficients, 1).unwrap();
        assert_eq!(cubic.coefficients(), coefficients.map(f32::to_bits));
    }

    #[test]
    fn test_cubic_exp2_pairs() {
        for pairs in [1, 1 << 63, u64::MAX] {
            let cubic = CubicExp2::new([1.0, 0.6875, 0.25, 0.0625], pairs).unwrap();
            assert_eq!(cubic.pairs(), pairs);
        }
    }

    #[test]
    fn test_options_default() {
        assert_eq!(Options::default().maximum_instructions(), 16_384);
    }

    #[test]
    fn test_options_with_maximum_instructions() {
        assert_eq!(Options::default().with_maximum_instructions(0).maximum_instructions(), 0);
        assert_ne!(Options::default(), Options::default().with_maximum_instructions(1));
    }

    #[test]
    fn test_options_with_tma() {
        let options = Options::default().with_tma(true);
        assert!(options.tma());
        assert_eq!(options.with_tma(false), Options::default());
    }

    #[test]
    fn test_options_with_mma() {
        let options = Options::default().with_mma(Mma::Wgmma);
        assert_eq!(options.mma(), Some(Mma::Wgmma));
        assert_ne!(options, Options::default());
    }

    #[test]
    fn test_options_with_exponential() {
        let mut options = Options::default().with_reassociated_rows(true);
        let cubic = CubicExp2::new([1.0, 0.6875, 0.25, 0.0625], 1).unwrap();
        for policy in [
            Exponential::Approximate,
            Exponential::FusedDifferences,
            Exponential::BaseTwoDifferences,
            Exponential::Mixed(cubic),
            Exponential::Default,
        ] {
            options = options.with_exponential(policy);
            assert_eq!(options.exponential(), policy);
            assert!(options.reassociated_rows());
        }
        assert_eq!(options, Options::default().with_reassociated_rows(true));
    }

    #[test]
    fn test_options_with_reassociated_rows() {
        let options = Options::default().with_reassociated_rows(true);
        assert!(options.reassociated_rows());
        assert_eq!(options.exponential(), Exponential::Default);
        assert_eq!(options.row_reduction(), RowReduction::Eight);
        assert_eq!(options, Options::default().with_row_reduction(RowReduction::Eight));
        assert_eq!(options.with_reassociated_rows(false), Options::default());
        let four = Options::default().with_row_reduction(RowReduction::Four);
        assert!(four.reassociated_rows());
        assert_eq!(four.row_reduction(), RowReduction::Four);
        assert_eq!(four.with_row_reduction(RowReduction::Ordered), Options::default());
    }

    #[test]
    fn test_options_with_precise_reciprocal() {
        let options = Options::default().with_precise_reciprocal(true);
        assert!(options.precise_reciprocal());
        assert_eq!(options.row_reduction(), RowReduction::Ordered);
        assert_eq!(options.with_precise_reciprocal(false), Options::default());
    }

    #[test]
    fn test_options_with_fused_log_add() {
        let options = Options::default().with_fused_log_add(true);
        assert!(options.fused_log_add());
        assert!(!options.reassociated_rows());
        assert_eq!(options.exponential(), Exponential::Default);
        assert_eq!(options.with_fused_log_add(false), Options::default());
    }

    #[test]
    fn test_options_with_packed_store() {
        let options = Options::default().with_packed_store(64);
        assert_eq!(options.packed_store(), Some(64));
        assert_eq!(options.with_packed_store(512).packed_store(), Some(512));
    }

    #[test]
    fn test_options_with_loop_schedule() {
        let options = Options::default().with_loop_schedule(LoopSchedule::Products(ProductSchedule::WholeProducts));
        assert_eq!(options.loop_schedule(), &LoopSchedule::Products(ProductSchedule::WholeProducts));
        assert_eq!(options.with_loop_schedule(LoopSchedule::Ordinary).loop_schedule(), &LoopSchedule::Ordinary);
    }

    #[test]
    fn test_options_with_warp_layout() {
        let layout = WarpLayout::new(|roles| roles.assign(WarpRole::Work(0), 0..4)).unwrap();
        let options = Options::default().with_warp_layout(layout.clone());
        assert_eq!(options.warp_layout(), Some(&layout));
        assert_eq!(options.launch(), None);
    }

    #[test]
    fn test_options_warp_layout() {
        assert_eq!(Options::default().warp_layout(), None);
    }

    #[test]
    fn test_options_with_launch() {
        let launch = Launch::new(128).unwrap().with_blocks_per_cluster(2).unwrap();
        let options = Options::default();
        assert_eq!(options.launch(), None);
        assert_eq!(options.with_launch(launch).launch(), Some(launch));
    }

    #[test]
    fn test_options_with_native_grid() {
        let options = Options::default().with_grid_order([1, 0]).with_native_grid([8, 2, 1]);
        assert_eq!(options.native_grid(), Some([8, 2, 1]));
        assert_eq!(options.with_native_grid([4, 4, 1]).grid_order(), Some([1, 0].as_slice()));
    }

    #[test]
    fn test_options_native_grid() {
        assert_eq!(Options::default().native_grid(), None);
    }

    #[test]
    fn test_options_with_grid_order() {
        let options = Options::default().with_native_grid([8, 2, 1]).with_grid_order([1, 0]);
        assert_eq!(options.grid_order(), Some([1, 0].as_slice()));
        assert_eq!(options.with_grid_order([0, 1]).native_grid(), Some([8, 2, 1]));
    }

    #[test]
    fn test_options_grid_order() {
        assert_eq!(Options::default().grid_order(), None);
    }

    #[test]
    fn test_options_tma() {
        assert!(!Options::default().tma());
    }

    #[test]
    fn test_options_mma() {
        assert_eq!(Options::default().mma(), None);
    }

    #[test]
    fn test_options_exponential() {
        assert_eq!(Options::default().exponential(), Exponential::Default);
    }

    #[test]
    fn test_options_reassociated_rows() {
        assert!(!Options::default().reassociated_rows());
        assert!(!Options::default().with_exponential(Exponential::Approximate).reassociated_rows());
    }

    #[test]
    fn test_options_fused_log_add() {
        assert!(!Options::default().fused_log_add());
        assert!(
            !Options::default()
                .with_reassociated_rows(true)
                .with_exponential(Exponential::Approximate)
                .fused_log_add()
        );
    }

    #[test]
    fn test_options_packed_store() {
        assert_eq!(Options::default().packed_store(), None);
    }

    #[test]
    fn test_options_loop_schedule() {
        assert_eq!(Options::default().loop_schedule(), &LoopSchedule::Auto);
    }

    #[test]
    fn test_compiler_module() {
        let definition = copy_definition(ArrayType::scalar(DataType::I32));
        let verified = definition.verify().unwrap();
        let mlir_context = Context::new();
        let module = Compiler
            .module(
                &mlir_context,
                &verified,
                &Target::new(9, 0).unwrap(),
                &Options::default(),
                &KernelSchedule::default(),
            )
            .unwrap();
        assert_eq!(module.verify(), Ok(true));
        assert_eq!(mosaic_gpu_serde_version(&module), Ok(None));
        let [launch] = named_operations(&module, "gpu.launch");
        assert_eq!(launch.region_count(), 1);
    }

    #[test]
    fn test_compiler_configuration_key() {
        let target = Target::new(9, 0).unwrap();
        let options = Options::default();
        let schedule = KernelSchedule::default();
        let key = Compiler.configuration_key(&target, &options, &schedule).unwrap();
        assert_ne!(key, Compiler.configuration_key(&Target::new(12, 1).unwrap(), &options, &schedule).unwrap());
        assert_ne!(
            key,
            Compiler.configuration_key(&target.clone().with_ptx_version(9, 4), &options, &schedule).unwrap(),
        );
        assert_ne!(
            key,
            Compiler
                .configuration_key(
                    &target,
                    &options.clone().with_launch(Launch::new(32).unwrap().with_blocks_per_cluster(2).unwrap()),
                    &schedule
                )
                .unwrap(),
        );
        assert_ne!(key, Compiler.configuration_key(&target, &options.clone().with_tma(true), &schedule).unwrap());
        assert_ne!(key, Compiler.configuration_key(&target, &options.clone().with_mma(Mma::Wgmma), &schedule).unwrap());
        assert_ne!(
            key,
            Compiler
                .configuration_key(&target, &options.clone().with_exponential(Exponential::Approximate), &schedule)
                .unwrap(),
        );
        assert_ne!(
            key,
            Compiler
                .configuration_key(&target, &options.clone().with_reassociated_rows(true), &schedule)
                .unwrap(),
        );
        assert_ne!(
            key,
            Compiler.configuration_key(&target, &options.clone().with_packed_store(128), &schedule).unwrap()
        );
        assert_ne!(
            key,
            Compiler
                .configuration_key(&target, &options.clone().with_maximum_instructions(1), &schedule)
                .unwrap(),
        );

        // Configuration keys retain the request even when planning can prove that two depths are equivalent.
        assert_ne!(
            key,
            Compiler
                .configuration_key(&target, &options, &schedule.with_buffering_depth(NonZeroUsize::new(1).unwrap()))
                .unwrap(),
        );
        assert_ne!(
            key,
            Compiler
                .configuration_key(&target, &options, &schedule.with_buffering_depth(NonZeroUsize::new(2).unwrap()))
                .unwrap(),
        );
        assert_ne!(
            key,
            Compiler
                .configuration_key(&target, &options, &schedule.with_pipeline_stages(NonZeroUsize::new(2).unwrap()))
                .unwrap(),
        );
        assert_ne!(
            key,
            Compiler.configuration_key(&target, &options, &schedule.with_maximum_scratch_bytes(1024)).unwrap(),
        );
    }

    #[test]
    fn test_compiler_configuration_key_lowering() {
        let target = Target::new(9, 0).unwrap();
        let key = Compiler.configuration_key(&target, &Options::default(), &KernelSchedule::default()).unwrap();
        let peers = if cfg!(feature = "xla") { ", peers: None" } else { "" };
        assert_eq!(
            String::from_utf8(key).unwrap(),
            format!(
                "Mosaic GPU 1; lowering {LOWERING_SHA256}; analysis {KERNEL_ANALYSIS_SHA256}; xla {XLA_COMMIT}; \
                 jax {JAX_COMMIT}; serde {MOSAIC_GPU_SERDE_VERSION}; resource {MOSAIC_GPU_RESOURCE_SCHEMA_VERSION}; \
                 Target {{ compute_capability: (9, 0), ptx_version: None, maximum_shared_memory_bytes: 49152, \
                 multiprocessor_count: None }}; \
                 Options {{ maximum_instructions: 16384, tma: false, mma: None, exponential: Default, \
                 row_reduction: Ordered, precise_reciprocal: false, fused_log_add: false, packed_store: None, \
                 loop_schedule: Auto, warp_layout: None, launch: None, native_grid: None, grid_order: None{peers} }}; \
                 pipeline_stages=None; \
                 buffering_depth=None; producer_warps=None; persistent_workers=None; maximum_scratch_bytes=None",
            ),
        );
    }

    #[test]
    fn test_lowering_sha256_sources() {
        /// Adds the paths of all Rust files below `folder` relative to `root`.
        fn collect(root: &Path, folder: &Path, files: &mut BTreeSet<String>) {
            for entry in read_dir(folder).unwrap() {
                let path = entry.unwrap().path();
                if path.is_dir() {
                    collect(root, &path, files);
                } else if path.extension().is_some_and(|extension| extension == "rs") {
                    files.insert(path.strip_prefix(root).unwrap().to_str().unwrap().replace('\\', "/"));
                }
            }
        }

        // The host interpretation of the operations affects neither admission nor generated code.
        let excluded = ["interpretation.rs"];

        let source = include_str!("mod.rs");
        let (_, list) = source.split_once("const LOWERING_SHA256: &str = sources_sha256!(").unwrap();
        let (list, _) = list.split_once(");\n").unwrap();
        let included =
            list.lines().filter_map(|line| line.trim().strip_prefix("include_str!(\"")?.strip_suffix("\"),"));
        let listed = included.chain(excluded).map(str::to_owned).collect::<BTreeSet<_>>();

        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/kernels/gpu");
        let mut files = BTreeSet::new();
        collect(&root, &root, &mut files);

        // A new file belongs in the digest unless it can never change a compiled kernel.
        assert_eq!(files, listed);
    }

    #[test]
    fn test_compiler_code_generation_key() {
        let definition = copy_definition(ArrayType::scalar(DataType::I32));
        let kernel = definition.verify().unwrap();
        let target = Target::new(12, 1).unwrap();
        let schedule = KernelSchedule::new()
            .with_pipeline_stages(NonZeroUsize::new(3).unwrap())
            .with_buffering_depth(NonZeroUsize::new(2).unwrap())
            .with_producer_warps(NonZeroUsize::new(1).unwrap())
            .with_maximum_scratch_bytes(16);
        let options = Options::default();
        let default = Compiler.report(&kernel, &target, &options, &KernelSchedule::new());
        let key = Compiler.code_generation_key(&target, &options, &default).unwrap();
        let limited = Compiler.report(&kernel, &target, &options, &schedule);
        let limited_key = Compiler.code_generation_key(&target, &options, &limited).unwrap();
        assert_eq!(limited_key, key);
        assert_ne!(limited.tuning_key(limited_key).unwrap(), default.tuning_key(key.clone()).unwrap());

        // A redundant launch pin and serial copy hint identify the same trial.
        let serial = KernelSchedule::new().with_buffering_depth(NonZeroUsize::MIN);
        let pinned = options.clone().with_launch(Launch::new(32).unwrap());
        let report = Compiler.report(&kernel, &target, &pinned, &serial);
        let pinned_key = Compiler.code_generation_key(&target, &pinned, &report).unwrap();
        assert_eq!(report.tuning_key(pinned_key).unwrap(), default.tuning_key(key.clone()).unwrap());
        assert_eq!(report.settings()["threads_per_block"], KernelSetting::Applied("32".into()));
        assert_eq!(report.settings()["blocks_per_cluster"], KernelSetting::Applied("1".into()));
        assert_eq!(report.settings()["blocks_per_program"], KernelSetting::Applied("1".into()));

        // Neither arithmetic choice can affect this scalar copy.
        let request = options.clone().with_row_reduction(RowReduction::Four).with_precise_reciprocal(true);
        let hints = Compiler.report(&kernel, &target, &request, &schedule);
        for name in ["reassociated_rows", "precise_reciprocal"] {
            assert!(matches!(hints.settings()[name], KernelSetting::Ignored(_)));
        }
        assert_eq!(Compiler.code_generation_key(&target, &request, &hints).unwrap(), key);

        // The scalar copy uses none of the requested optimizations.
        let options = options.with_tma(true).with_exponential(Exponential::Approximate).with_reassociated_rows(true);
        let hints = Compiler.report(&kernel, &target, &options, &schedule.without_maximum_scratch_bytes());
        assert!(matches!(hints.settings()["reassociated_rows"], KernelSetting::Ignored(_)));
        let hints_key = Compiler.code_generation_key(&target, &options, &hints).unwrap();
        assert_eq!(hints_key, key);
        assert_eq!(hints.tuning_key(hints_key).unwrap(), default.tuning_key(key).unwrap());
    }

    #[test]
    fn test_compiler_code_generation_key_fused_log_add() {
        let definition = copy_definition(ArrayType::scalar(DataType::F32));
        let kernel = definition.verify().unwrap();
        let target = Target::new(10, 0).unwrap();
        let schedule = KernelSchedule::new();
        let options = Options::default();
        let request = options.clone().with_fused_log_add(true);
        assert_ne!(
            Compiler.configuration_key(&target, &request, &schedule).unwrap(),
            Compiler.configuration_key(&target, &options, &schedule).unwrap(),
        );
        let default = Compiler.report(&kernel, &target, &options, &schedule);
        let report = Compiler.report(&kernel, &target, &request, &schedule);
        assert!(!default.settings().contains_key("fused_log_add"));
        assert!(matches!(report.settings()["fused_log_add"], KernelSetting::Ignored(_)));
        assert_eq!(
            Compiler.code_generation_key(&target, &request, &report).unwrap(),
            Compiler.code_generation_key(&target, &options, &default).unwrap(),
        );
    }

    #[test]
    fn test_compiler_code_generation_key_mixed_exp2() {
        let definition = copy_definition(ArrayType::scalar(DataType::I32));
        let kernel = definition.verify().unwrap();
        let target = Target::new(10, 0).unwrap();
        let schedule = KernelSchedule::new();
        let options = Options::default();
        let mixed = |coefficients, pairs| {
            let cubic = CubicExp2::new(coefficients, pairs).unwrap();
            options.clone().with_exponential(Exponential::Mixed(cubic))
        };
        let coefficients = [1.0, 0.6875, 0.25, 0.0625];
        let request = mixed(coefficients, 1);
        let key = |options: &Options| Compiler.configuration_key(&target, options, &schedule).unwrap();
        assert_ne!(key(&request), key(&mixed(coefficients, 2)));
        assert_ne!(key(&request), key(&mixed([1.0, 0.625, 0.25, 0.125], 1)));

        let report = Compiler.report(&kernel, &target, &request, &schedule);
        for name in ["approximate_exp", "fused_differences", "mixed_exp2"] {
            assert!(matches!(report.settings()[name], KernelSetting::Ignored(_)));
        }
        let default = Compiler.report(&kernel, &target, &options, &schedule);
        assert_eq!(
            Compiler.code_generation_key(&target, &request, &report).unwrap(),
            Compiler.code_generation_key(&target, &options, &default).unwrap(),
        );
    }

    #[test]
    fn test_compiler_code_generation_key_blocks_per_program() {
        // The programs load the same tiles, so two blocks can cooperate on one program or run one program each.
        let source = ArrayType::new_static(DataType::F32, [24, 64]);
        let parameters = vec![(source, KernelParameterAccess::ReadOnly, ParameterWindow::WholeArray)];
        let grid = Grid::new(vec![GridAxis::parallel(2)]).unwrap();
        let call = KernelCallOperation::from_windows(grid, parameters, vec![]).unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
            let context = references[0].context();
            context.for_loop(0..3, None, references.clone(), |index, state| {
                let zero = index.context().scalar::<i64>(0)?;
                index.context().tile_load(&state[0], [8, 64], &[index.clone(), zero], Some(0f32))?;
                Ok(state)
            })?;
            Ok(())
        })
        .unwrap();

        let kernel = definition.verify().unwrap();
        let target = Target::new(9, 0).unwrap();
        let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(2).unwrap());
        let pair = Launch::new(128).unwrap().with_blocks_per_cluster(2).unwrap();
        let keys = [2, 1].map(|blocks| {
            let options = Options::default().with_launch(pair.with_blocks_per_program(blocks).unwrap());
            let report = Compiler.report(&kernel, &target, &options, &schedule);
            assert_eq!(report.settings()["blocks_per_cluster"], KernelSetting::Applied("2".into()));
            assert_eq!(report.settings()["blocks_per_program"], KernelSetting::Applied(blocks.to_string()));
            let copy = ["cp.async.bulk for both blocks", "cp.async.bulk"][blocks as usize - 1];
            assert_eq!(
                report.settings()["copy_ring[1,8]"],
                KernelSetting::Applied(format!("2 stages at byte 16 via {copy}")),
            );
            let key = Compiler.code_generation_key(&target, &options, &report).unwrap();
            assert!(String::from_utf8(key.clone()).unwrap().contains(&format!("\"blocks_per_program\"=\"{blocks}\"")));
            [key, Compiler.configuration_key(&target, &options, &schedule).unwrap()]
        });
        assert_ne!(keys[0][0], keys[1][0]);
        assert_ne!(keys[0][1], keys[1][1]);
    }

    #[test]
    fn test_compiler_code_generation_key_ignored_wgmma() {
        /// Reads and increments a tile when enabled and returns zeros otherwise.
        #[kernel(crate = "ryft_kernels")]
        fn conditional_tile(
            #[input(data_type = I32, rank = 1)] source: &Array,
            #[input(data_type = Boolean, rank = 0)] enabled: &Array,
            #[output(data_type = I32, shape = [4])] output: &mut Array,
        ) {
            let result = if enabled.load() {
                let tile = source.tiles([4]).pad(0);
                tile.load([0u32]) + 1
            } else {
                zeros::<i32>([4])
            };
            output.store(result);
        }

        // An unused matrix option must leave the deferred tile read in the branch intact.
        let source = ArrayType::new_static(DataType::I32, [4]);
        let enabled = ArrayType::scalar(DataType::Boolean);
        let definition = conditional_tile::definition(&source, &enabled).unwrap();
        let kernel = definition.verify().unwrap();
        let target = Target::new(9, 0).unwrap();
        let schedule = KernelSchedule::new();
        let options = Options::default().with_launch(Launch::new(128).unwrap());
        let wgmma = options.clone().with_mma(Mma::Wgmma);
        let default = Compiler.report(&kernel, &target, &options, &schedule);
        let report = Compiler.report(&kernel, &target, &wgmma, &schedule);
        assert_eq!(report.settings()["mma"], KernelSetting::Ignored("WGMMA".into()));
        let default_key = Compiler.code_generation_key(&target, &options, &default).unwrap();
        let key = Compiler.code_generation_key(&target, &wgmma, &report).unwrap();
        assert_eq!(report.tuning_key(key).unwrap(), default.tuning_key(default_key).unwrap());

        let baseline = kernel.compile(&Compiler, &target, &options, &schedule).unwrap();
        let compiled = kernel.compile(&Compiler, &target, &wgmma, &schedule).unwrap();
        assert_eq!(compiled.shared_memory_bytes(), baseline.shared_memory_bytes());
        assert_eq!(compiled.hash(), baseline.hash());
    }

    #[test]
    fn test_compiler_code_generation_key_explicit_wgmma() {
        let definition = wgmma_definition(None);
        let kernel = definition.verify().unwrap();
        let target = Target::new(9, 0).unwrap();
        let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(8).unwrap());
        let options = Options::default().with_launch(Launch::new(128).unwrap());
        let wgmma = options.clone().with_mma(Mma::Wgmma);

        // Only portable products consult the option. Both kinds of product bound the effective pipeline depth.
        let default = Compiler.report(&kernel, &target, &options, &schedule);
        let report = Compiler.report(&kernel, &target, &wgmma, &schedule);
        assert_eq!(default.settings().get("mma"), None);
        assert_eq!(report.settings()["mma"], KernelSetting::Ignored("WGMMA".into()));
        assert_eq!(report.settings()["instruction[2]"], KernelSetting::Applied("mosaic_gpu.wgmma".into()));
        assert_eq!(default.effective_schedule().pipeline_stages(), NonZeroUsize::new(2));
        assert_eq!(report.effective_schedule(), default.effective_schedule());

        let default_key = Compiler.code_generation_key(&target, &options, &default).unwrap();
        let key = Compiler.code_generation_key(&target, &wgmma, &report).unwrap();
        assert_eq!(key, default_key);
        assert_eq!(report.tuning_key(key).unwrap(), default.tuning_key(default_key).unwrap());

        let baseline = kernel.compile(&Compiler, &target, &options, &schedule).unwrap();
        let compiled = kernel.compile(&Compiler, &target, &wgmma, &schedule).unwrap();
        assert_eq!(compiled.hash(), baseline.hash());
    }

    #[test]
    fn test_compiler_code_generation_key_mixed_products() {
        let definition = wgmma_definition(Some(48));
        let kernel = definition.verify().unwrap();
        let target = Target::new(9, 0).unwrap();
        let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(8).unwrap());
        let options = Options::default().with_launch(Launch::new(128).unwrap());
        let wgmma = options.clone().with_mma(Mma::Wgmma);
        let default = Compiler.report(&kernel, &target, &options, &schedule);
        let report = Compiler.report(&kernel, &target, &wgmma, &schedule);

        // Only the explicitly selected product contributes two groups by default. Enabling WGMMA also makes
        // the three groups of the portable product relevant to the pipeline.
        assert_eq!(default.effective_schedule().pipeline_stages(), NonZeroUsize::new(2));
        assert_eq!(report.effective_schedule().pipeline_stages(), NonZeroUsize::new(3));
        assert_eq!(default.settings()["instruction[5]"], KernelSetting::Applied("scalar dot".into()));
        assert_eq!(report.settings()["instruction[5]"], KernelSetting::Applied("WGMMA".into()));
        assert_eq!(report.settings()["mma"], KernelSetting::Applied("WGMMA".into()));

        let default_key = Compiler.code_generation_key(&target, &options, &default).unwrap();
        let key = Compiler.code_generation_key(&target, &wgmma, &report).unwrap();
        assert_ne!(report.tuning_key(key).unwrap(), default.tuning_key(default_key).unwrap());

        let baseline = kernel.compile(&Compiler, &target, &options, &schedule).unwrap();
        let compiled = kernel.compile(&Compiler, &target, &wgmma, &schedule).unwrap();
        assert_ne!(compiled.hash(), baseline.hash());
    }

    #[test]
    fn test_compiler_code_generation_key_shared_loop_body() {
        let definition = shared_product_loops();
        let kernel = definition.verify().unwrap();

        let target = Target::new(9, 0).unwrap().with_maximum_shared_memory_bytes(96 * 1024).unwrap();
        let options = Options::default().with_launch(Launch::new(128).unwrap()).with_mma(Mma::Wgmma);
        let serial = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::MIN);
        let pipelined = serial.with_pipeline_stages(NonZeroUsize::new(2).unwrap());

        let first = Compiler.report(&kernel, &target, &options, &serial);
        let second = Compiler.report(&kernel, &target, &options, &pipelined);
        assert_eq!(second.effective_schedule(), pipelined);
        let first_key = Compiler.code_generation_key(&target, &options, &first).unwrap();
        let second_key = Compiler.code_generation_key(&target, &options, &second).unwrap();
        assert_ne!(first.tuning_key(first_key).unwrap(), second.tuning_key(second_key).unwrap());
    }

    #[test]
    fn test_compiler_code_generation_key_copy_ring_with_wgmma() {
        /// The copy ring stays two tiles deep while the number of outstanding matrix groups changes.
        #[kernel(crate = "ryft_kernels")]
        fn sum<const K: usize>(
            #[input(data_type = BF16, rank = 2)] left: &Array,
            #[input(data_type = BF16, rank = 2)] right: &Array,
            #[output(data_type = F32, shape = [64, 64])] output: &mut Array,
        ) {
            let tiles = left.tiles([64, K]).pad(0.0);
            let matrix = right.load();
            let mut total = zeros::<f32>([64, 64]);
            for row in 0..2 {
                total += tiles.load([row, 0]).dot::<f32>(matrix);
            }
            output.store(total);
        }

        let target = Target::new(9, 0).unwrap().with_maximum_shared_memory_bytes(128 * 1024).unwrap();
        let options = Options::default().with_launch(Launch::new(128).unwrap()).with_mma(Mma::Wgmma);
        for width in [16, 64] {
            let left = ArrayType::new_static(DataType::BF16, [128, width]);
            let right = ArrayType::new_static(DataType::BF16, [width, 64]);
            let definition = match width {
                16 => sum::definition::<16>(&left, &right).unwrap(),
                _ => sum::definition::<64>(&left, &right).unwrap(),
            };
            let kernel = definition.verify().unwrap();
            let work = LoopWork::new(&kernel).unwrap();
            let load = work.entry().only_loop().unwrap().body().load(0).unwrap();
            let copies = Schedule::ordinary(&work).with_copies(|copies| copies.stage(&load, 2, None)).unwrap();
            let explicit = options.clone().with_loop_schedule(LoopSchedule::Explicit(copies));
            let trial = |options: &Options, depth| {
                let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(depth).unwrap());
                let report = Compiler.report(&kernel, &target, options, &schedule);
                report.require_applied("loop_schedule").unwrap();
                let key = Compiler.code_generation_key(&target, options, &report).unwrap();
                report.tuning_key(key).unwrap()
            };
            assert_eq!(trial(&options, 2), trial(&explicit, 2));
            assert_eq!(trial(&explicit, 1) == trial(&explicit, 2), width == 16);
        }
    }

    #[test]
    fn test_compiler_code_generation_key_product_pipeline() {
        let rows = projection_definition::<1, 32, 1>(32, 32);
        let kernel = rows.verify().unwrap();
        let target = Target::new(10, 0).unwrap().with_maximum_shared_memory_bytes(227 * 1024).unwrap();
        let options = Options::default().with_launch(Launch::new(192).unwrap()).with_mma(Mma::Tmem);
        let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(5).unwrap());
        let report = Compiler.report(&kernel, &target, &options, &schedule);
        let key = Compiler.code_generation_key(&target, &options, &report).unwrap();

        // A request deeper than the loop uses the same code as the effective schedule.
        let effective = report.effective_schedule();
        let clipped = Compiler.report(&kernel, &target, &options, &effective);
        assert_eq!(Compiler.code_generation_key(&target, &options, &clipped).unwrap(), key);

        // A reduction across rows prevents pairing even when the two schedules have identical settings.
        let columns = projection_definition::<0, 32, 1>(32, 32);
        let unpaired = Compiler.report(&columns.verify().unwrap(), &target, &options, &schedule);
        assert_eq!(unpaired.effective_schedule(), effective);
        assert_ne!(Compiler.code_generation_key(&target, &options, &unpaired).unwrap(), key);
    }

    #[test]
    fn test_compiler_code_generation_key_product_stores() {
        /// Converts a product to the element type of its inputs.
        #[kernel(crate = "ryft_kernels", extension = self::GpuOperation)]
        fn product(
            #[input(data_type = BF16, rank = 2)] left: &Array,
            #[input(data_type = BF16, rank = 2)] right: &Array,
            #[output(data_type = BF16, shape = [128, 64])] output: &mut Array,
        ) {
            let rows = left.tiles([128, 64]).pad(0.0);
            let columns = right.tiles([64, 64]).pad(0.0);
            output.store(tmem_matmul(rows.load([0, 0]), columns.load([0, 0])) as bf16);
        }

        // The smaller budget has room for the matrix tiles but not for the slot of the store.
        let left = ArrayType::new_static(DataType::BF16, [128, 64]);
        let right = ArrayType::new_static(DataType::BF16, [64, 64]);
        let definition = product::definition(&left, &right).unwrap();
        let kernel = definition.verify().unwrap();
        let target = Target::new(10, 0).unwrap();
        let options = Options::default().with_launch(Launch::new(128).unwrap()).with_tma(true);
        let [streamed, direct] = [48 * 1024, 32 * 1024].map(|bytes| {
            let schedule = KernelSchedule::new().with_maximum_scratch_bytes(bytes);
            let report = Compiler.report(&kernel, &target, &options, &schedule);
            let key = Compiler.code_generation_key(&target, &options, &report).unwrap();
            let mut settings = report.settings().clone();
            settings.remove("maximum_scratch_bytes");
            let peak = settings.remove("shared_bytes").unwrap();
            settings.retain(|name, _| !name.starts_with("shared_buffer[") && !name.starts_with("shared_scope["));
            (settings, String::from_utf8(key).unwrap(), peak)
        });

        assert_eq!(streamed.2, KernelSetting::Applied("40984".into()));
        assert_eq!(direct.2, KernelSetting::Applied("24600".into()));

        // The keys omit the budget, so only the setting of the store distinguishes them.
        let entry = definition.body().entry_region_ref();
        let load = entry.instructions().iter().position(|instruction| {
            instruction.operation() == &KernelOperation::Extension(GpuOperation::Tmem(TmemOperation::Load.into()))
        });
        let name = format!("product_store[{},{}]", entry.id().index(), load.unwrap());
        let mut settings = streamed.0;
        assert_eq!(settings.remove(&name), Some(KernelSetting::Applied("cp.async.bulk.tensor".into())));
        assert_eq!(settings, direct.0);
        assert_ne!(streamed.1, direct.1);
        assert_eq!(streamed.1.replace(&format!("; {name:?}=\"cp.async.bulk.tensor\""), ""), direct.1);
    }

    #[test]
    fn test_compiler_code_generation_key_bulk_reductions() {
        /// Copies a short row through shared memory and adds a whole matrix atomically.
        #[kernel(crate = "ryft_kernels")]
        fn reduction(
            #[input(data_type = F32, rank = 1)] row: &Array,
            #[input(data_type = U32, rank = 2)] update: &Array,
            #[output(data_type = F32, shape = [4])] output: &mut Array,
            #[inout(data_type = U32, rank = 2)] total: &mut Array,
        ) {
            let scratch = scratch_aligned::<f32>([4], 16);
            row.copy_to(scratch).wait();
            output.store(scratch.load());
            let totals = total.tiles([16, 128]);
            totals.atomic_accumulate([0u32, 0u32], update.load());
        }

        let row = ArrayType::new_static(DataType::F32, [4]);
        let update = ArrayType::new_static(DataType::U32, [16, 128]);
        let definition = reduction::definition(&row, &update, &update).unwrap();
        let kernel = definition.verify().unwrap();
        let target = Target::new(9, 0).unwrap();
        let options = Options::default().with_tma(true);

        // The smaller budget has room for both arrays but not for the gap that aligns the matrix after the row.
        let [bulk, atomic] = [8 * 1024 + 128, 8 * 1024 + 64].map(|bytes| {
            let schedule = KernelSchedule::new().with_maximum_scratch_bytes(bytes);
            let report = Compiler.report(&kernel, &target, &options, &schedule);
            let key = Compiler.code_generation_key(&target, &options, &report).unwrap();
            let mut settings = report.settings().clone();
            settings.remove("maximum_scratch_bytes");
            let peak = settings.remove("shared_bytes").unwrap();
            settings.retain(|name, _| !name.starts_with("shared_buffer[") && !name.starts_with("shared_scope["));
            (settings, String::from_utf8(key).unwrap(), peak)
        });

        assert_eq!(bulk.2, KernelSetting::Applied("8320".into()));
        assert_eq!(atomic.2, KernelSetting::Applied("8240".into()));

        // The keys omit the budget, so only the setting of the reduction distinguishes them.
        let entry = definition.body().entry_region_ref();
        let store = entry
            .instructions()
            .iter()
            .position(|instruction| matches!(instruction.operation(), KernelOperation::TileStore(_)));
        let name = format!("bulk_reduction[{},{}]", entry.id().index(), store.unwrap());
        let mut settings = bulk.0;
        assert_eq!(settings.remove(&name), Some(KernelSetting::Applied("cp.async.bulk.tensor".into())));
        assert_eq!(settings, atomic.0);
        assert_ne!(bulk.1, atomic.1);
        assert_eq!(bulk.1.replace(&format!("; {name:?}=\"cp.async.bulk.tensor\""), ""), atomic.1);
    }

    #[test]
    fn test_compiler_report() {
        let definition = copy_definition(ArrayType::scalar(DataType::I32));
        let kernel = definition.verify().unwrap();
        let target = Target::new(12, 1).unwrap();
        let schedule = KernelSchedule::new()
            .with_pipeline_stages(NonZeroUsize::new(3).unwrap())
            .with_buffering_depth(NonZeroUsize::new(2).unwrap())
            .with_persistent_workers(NonZeroUsize::new(4).unwrap())
            .with_maximum_scratch_bytes(16);
        let options = Options::default();
        let report = Compiler.report(&kernel, &target, &options, &schedule);
        assert_eq!(report.effective_schedule(), KernelSchedule::new().with_maximum_scratch_bytes(16));
        assert_eq!(report.settings()["pipeline_stages"], KernelSetting::Ignored("3".into()));
        assert_eq!(report.settings()["buffering_depth"], KernelSetting::Ignored("2".into()));
        assert_eq!(report.settings()["persistent_workers"], KernelSetting::Ignored("4".into()));
        assert_eq!(report.require_applied("maximum_scratch_bytes"), Ok(()));

        // A smaller device limit can prevent admission even when the requested budget fits the kernel.
        let limited = target.clone().with_maximum_shared_memory_bytes(3).unwrap();
        let report = Compiler.report(&kernel, &limited, &options, &schedule);
        assert_eq!(report.require_applied("maximum_scratch_bytes"), Ok(()));
        assert!(matches!(
            Compiler.admit(&kernel, &limited, &options, &schedule),
            Err(KernelCompilationError::Compiler(Error::SharedMemory { required: 4, maximum: 3 })),
        ));

        let too_small = schedule.with_maximum_scratch_bytes(3);
        let report = Compiler.report(&kernel, &target, &options, &too_small);
        assert_eq!(
            report.settings()["maximum_scratch_bytes"],
            KernelSetting::Rejected {
                requested: "3".into(),
                reason: "Mosaic GPU requires 4 shared memory bytes, exceeding the limit 3".into(),
            },
        );
        assert_eq!(report.tuning_key(vec![1]), None);

        let too_deep = schedule.with_buffering_depth(NonZeroUsize::new(9).unwrap());
        let report = Compiler.report(&kernel, &target, &options, &too_deep);
        assert_eq!(
            report.settings()["buffering_depth"],
            KernelSetting::Rejected { requested: "9".into(), reason: "copy buffering depth must be in [1, 8]".into() },
        );

        let wgmma = options.with_mma(Mma::Wgmma);
        let report = Compiler.report(&kernel, &target, &wgmma, &schedule);
        let reason = "invalid Mosaic GPU configuration: `wgmma` requires compute capability `9.0`";
        assert_eq!(
            report.settings()["mma"],
            KernelSetting::Rejected { requested: "WGMMA".into(), reason: reason.into() },
        );
        assert_eq!(
            report.settings()["pipeline_stages"],
            KernelSetting::Rejected { requested: "3".into(), reason: reason.into() },
        );
    }

    #[test]
    fn test_compiler_report_assembly() {
        let estimate = KernelSetting::Applied("162 per thread estimated".into());
        let report = KernelCompilerReport::default().with_setting("product_registers", estimate.clone());
        let measure = |log: &str| Compiler.report_assembly(report.clone(), log);

        // The CUDA plugin wrote this log with `ptxas` 13.0.88 for a product pipeline of 128 rows on compute capability
        // 9.0. The warning repeats the spills, which must count once.
        let spilled = indoc! {"
            ptxas warning : Registers are spilled to local memory in function 'ryft_kernel_mosaic_gpu_kernel', 24 \
            bytes spill stores, 24 bytes spill loads
            ptxas info    : 0 bytes gmem
            ptxas info    : Compiling entry function 'ryft_kernel_mosaic_gpu_kernel' for 'sm_90a'
            ptxas info    : Function properties for ryft_kernel_mosaic_gpu_kernel
                24 bytes stack frame, 24 bytes spill stores, 24 bytes spill loads
            ptxas info    : Used 168 registers, used 16 barriers, 24 bytes cumulative stack size
            ptxas info    : Compile time = 41.176 ms
        "};
        let measured = measure(spilled).unwrap();
        assert_eq!(measured.settings()["product_registers"], estimate);
        assert_eq!(
            measured.settings()["assembled_registers"],
            KernelSetting::Emulated {
                requested: "no spills".into(),
                effective: "168 per thread measured by the assembler, 24 bytes of spill stores and 24 bytes of spill \
                            loads"
                    .into(),
            },
        );
        assert_eq!(
            measured.require_applied("assembled_registers").unwrap_err().to_string(),
            "kernel requires `assembled_registers` but the compiler used 168 per thread measured by the assembler, 24 \
             bytes of spill stores and 24 bytes of spill loads",
        );

        // A stack frame alone is not a spill.
        let used = "ptxas info    : Used 77 registers, used 3 barriers";
        let measured =
            measure(&format!("    8 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n{used}")).unwrap();
        assert_eq!(
            measured.settings()["assembled_registers"],
            KernelSetting::Applied("77 per thread measured by the assembler, no spills".into()),
        );
        assert_eq!(measured.require_applied("assembled_registers"), Ok(()));

        // Loads alone are spills as well, because the kernel can read a spilled constant more often than it writes it.
        let measured = measure(&format!("    0 bytes stack frame, 0 bytes spill stores, 8 bytes spill loads\n{used}"));
        assert_eq!(
            measured.unwrap().require_applied("assembled_registers").unwrap_err().to_string(),
            "kernel requires `assembled_registers` but the compiler used 77 per thread measured by the assembler, 0 \
             bytes of spill stores and 8 bytes of spill loads",
        );

        // An incomplete log or an unknown format must not look like a kernel without spills.
        for spills in [
            "",
            "    24 bytes stack frame, 24 bytes register spill writes, 24 bytes register spill reads",
            "    1,024 bytes stack frame, 1,024 bytes spill stores, many bytes spill loads",
            "    24 bytes stack frame, 24 bytes spill stores",
            "    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n24 bytes of spills",
        ] {
            assert_eq!(
                measure(&format!("{spills}\n{used}")).unwrap_err().to_string(),
                "invalid Mosaic GPU configuration: the assembler log must have readable spill counts",
            );
        }

        // A missing measurement and the log of several kernels are errors as well.
        let unreadable = format!("{spilled}ptxas info    : Used many registers");
        for log in ["", "ptxas info    : Used many registers", &unreadable, &format!("{spilled}{spilled}")] {
            assert_eq!(
                measure(log).unwrap_err().to_string(),
                "invalid Mosaic GPU configuration: the assembler log must have the register usage of exactly one \
                 kernel",
            );
        }
        assert_eq!(
            report.require_applied("assembled_registers").unwrap_err().to_string(),
            "kernel requires `assembled_registers` but the compiler did not report it",
        );

        // The measurement describes the same code, so it must not change the identity of the kernel.
        let target = Target::new(12, 0).unwrap();
        let options = Options::default();
        let key = Compiler.code_generation_key(&target, &options, &report).unwrap();
        for log in [spilled, &spilled.replace("24 bytes", "0 bytes")] {
            let measured = measure(log).unwrap();
            assert_eq!(Compiler.code_generation_key(&target, &options, &measured).unwrap(), key);
        }
    }

    #[test]
    fn test_compiler_report_capabilities() {
        /// Overlaps the copies of several tiles with their products.
        #[kernel(crate = "ryft_kernels", extension = self::GpuOperation)]
        fn product<const ROWS: usize>(
            #[input(data_type = BF16, rank = 2)] left: &Array,
            #[input(data_type = BF16, rank = 2)] right: &Array,
            #[output(data_type = F32, shape = [ROWS, 64])] output: &mut Array,
        ) {
            let rows = left.tiles([ROWS, 32]).pad(0.0);
            let columns = right.tiles([32, 64]).pad(0.0);
            let mut total = zeros::<f32>([ROWS, 64]);
            for index in 0..8 {
                total += rows.load([0u32, index as u32]).dot::<f32>(columns.load([index as u32, 0u32]));
            }
            output.store(total);
        }

        let [narrow, wide] = [64, 128].map(|rows| ArrayType::new_static(DataType::BF16, [rows, 256]));
        let right = ArrayType::new_static(DataType::BF16, [256, 64]);
        let narrow = product::definition::<64>(&narrow, &right).unwrap();
        let wide = product::definition::<128>(&wide, &right).unwrap();
        let nvfp4 = dense_definition();
        let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(2).unwrap());

        // The capacities of 9.0, 10.0, 12.0 and 12.1 are those of the hardware. The others use the default limit. The
        // PTX versions are those of CUDA 12.9 and CUDA 13.4 that know the target.
        let mut keys = HashMap::new();
        for (capability, kibibytes, versions, mma, accumulator) in [
            ((9, 0), 227, &[(8, 8), (9, 4)][..], Mma::Wgmma, "WGMMA in registers"),
            ((10, 0), 227, &[(8, 8), (9, 4)], Mma::Tmem, "tcgen05 in tensor memory"),
            ((10, 1), 48, &[(8, 8)], Mma::Tmem, "tcgen05 in tensor memory"),
            ((10, 3), 48, &[(8, 8), (9, 4)], Mma::Tmem, "tcgen05 in tensor memory"),
            ((10, 7), 48, &[(9, 4)], Mma::Tmem, "tcgen05 in tensor memory"),
            ((11, 0), 48, &[(9, 4)], Mma::Tmem, "tcgen05 in tensor memory"),
            ((12, 0), 99, &[(8, 8), (9, 4)], Mma::Warp, "mma.sync in registers"),
            ((12, 1), 99, &[(8, 8), (9, 4)], Mma::Warp, "mma.sync in registers"),
        ] {
            // A WGMMA product has 64 rows.
            let product = if mma == Mma::Wgmma { &narrow } else { &wide };
            let mut kernels = vec![(product, Options::default().with_mma(mma))];
            if mma == Mma::Warp {
                kernels.push((&nvfp4, Options::default()));
            }

            for (index, (definition, options)) in kernels.into_iter().enumerate() {
                for &(major, minor) in versions {
                    let target = Target::new(capability.0, capability.1)
                        .unwrap()
                        .with_ptx_version(major, minor)
                        .with_maximum_shared_memory_bytes(kibibytes * 1024)
                        .unwrap();
                    let kernel = definition.verify().unwrap();
                    let report = Compiler.report(&kernel, &target, &options, &schedule);
                    let compiled = Compiler.compile(&kernel, &target, &options, &schedule).unwrap();
                    let settings = report.settings();
                    assert_eq!(
                        settings["shared_bytes"],
                        KernelSetting::Applied(compiled.shared_memory_bytes().to_string()),
                    );
                    assert!(compiled.shared_memory_bytes() <= target.shared_memory_capacity());

                    // The module requests the same allocation from the CUDA runtime.
                    let context = Context::new();
                    let module = Compiler.module(&context, &kernel, &target, &options, &schedule).unwrap();
                    assert_eq!(requested_shared_memory(&module), compiled.shared_memory_bytes());
                    assert!(matches!(settings["thread_roles"], KernelSetting::Applied(_)));
                    assert!(!settings.keys().any(|name| name.starts_with("blocker[")));

                    // The largest end of any lifetime is the peak of the allocation.
                    let end = settings
                        .iter()
                        .filter(|(name, _)| name.starts_with("shared_scope["))
                        .map(|(_, setting)| {
                            let KernelSetting::Applied(setting) = setting else { panic!("expected a lifetime") };
                            setting.rsplit_once("..").unwrap().1.parse::<usize>().unwrap()
                        })
                        .max();
                    assert_eq!(end.unwrap_or(0), compiled.shared_memory_bytes());

                    if index == 0 {
                        let accumulators = settings
                            .iter()
                            .filter(|(name, _)| name.starts_with("accumulator["))
                            .map(|(_, setting)| setting)
                            .collect::<Vec<_>>();
                        assert_eq!(accumulators, [&KernelSetting::Applied(accumulator.into())]);
                    }

                    // Every capability and toolchain has its own entries in the compiler caches.
                    let key = Compiler.code_generation_key(&target, &options, &report).unwrap();
                    assert_eq!(keys.insert(key, (capability, major, minor, index)), None);
                }
            }
        }
    }

    #[test]
    fn test_compiler_report_reused_storage() {
        /// Adds two tiles per iteration in two successive loops, whose copy rings can use the same bytes.
        #[kernel(crate = "ryft_kernels")]
        fn sum(
            #[input(data_type = F32, rank = 1)] source: &Array,
            #[output(data_type = F32, shape = [4])] output: &mut Array,
        ) {
            let tiles = source.tiles([4]).pad(0.0);
            let mut total = zeros::<f32>([4]);
            #[unroll]
            for _window in 0..2 {
                for index in 0..3 {
                    total += tiles.load([index]) + tiles.load([index + 1]);
                }
            }
            output.store(total);
        }

        let definition = sum::definition(&ArrayType::new_static(DataType::F32, [16])).unwrap();
        let kernel = definition.verify().unwrap();
        let target = Target::new(9, 0).unwrap();
        let options = Options::default();
        let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(3).unwrap());
        let report = Compiler.report(&kernel, &target, &options, &schedule);
        let scopes = report
            .settings()
            .iter()
            .filter(|(name, _)| name.starts_with("shared_scope[") && *name != "shared_scope[fixed]")
            .map(|(_, setting)| {
                let KernelSetting::Applied(setting) = setting else { panic!("expected a lifetime") };
                let (bytes, range) = setting.split_once(" bytes in ").unwrap();
                let (start, end) = range.split_once("..").unwrap();
                [bytes, start, end].map(|value| value.parse::<usize>().unwrap())
            })
            .collect::<Vec<_>>();

        // Both lifetimes have the same range, so their sum exceeds the allocation of the module.
        let [first, second] = scopes[..] else { panic!("expected two lifetimes, got {scopes:?}") };
        assert_eq!(first, second);
        let context = Context::new();
        let module = Compiler.module(&context, &kernel, &target, &options, &schedule).unwrap();
        let requested = requested_shared_memory(&module);
        assert_eq!(report.settings()["shared_bytes"], KernelSetting::Applied(requested.to_string()));
        assert_eq!(first[2].max(second[2]), requested);
        assert!(first[0] + second[0] > requested);
    }

    #[test]
    fn test_compiler_report_rejected_products() {
        let rejected = |report: &KernelCompilerReport| {
            let instructions = report.settings().iter().filter(|(name, _)| name.starts_with("instruction["));
            instructions
                .map(|(_, setting)| match setting {
                    KernelSetting::Rejected { requested, .. } => requested.clone(),
                    setting => panic!("unexpected setting {setting:?}"),
                })
                .collect::<Vec<_>>()
        };

        // Every tensor memory instruction is missing on a GB10, not only the allocation that planning visits first.
        let definition = tmem_definition();
        let kernel = definition.verify().unwrap();
        let schedule = KernelSchedule::new();
        let options = Options::default();
        let report = Compiler.report(&kernel, &Target::new(12, 1).unwrap(), &options, &schedule);
        let requested = rejected(&report);
        assert_eq!(requested.len(), 6);
        assert!(requested.iter().all(|name| name.starts_with("mosaic_gpu.tmem")));

        // A block size rejects the product as a whole. The other instructions are not applied either.
        let narrow = options.clone().with_launch(Launch::new(64).unwrap());
        let report = Compiler.report(&kernel, &Target::new(10, 0).unwrap(), &narrow, &schedule);
        assert_eq!(rejected(&report).len(), 1);

        // Both portable products need the missing matrix family.
        let definition = projection_definition::<1, 32, 1>(32, 32);
        let kernel = definition.verify().unwrap();
        for (major, minor, mma) in [(9, 0, Mma::Tmem), (12, 0, Mma::Tmem), (10, 0, Mma::Wgmma)] {
            let target = Target::new(major, minor).unwrap();
            let report = Compiler.report(&kernel, &target, &options.clone().with_mma(mma), &schedule);
            let products = report
                .settings()
                .iter()
                .filter(|(name, setting)| {
                    name.starts_with("instruction[") && matches!(setting, KernelSetting::Rejected { .. })
                })
                .count();
            assert_eq!(products, 2);
        }
    }

    #[test]
    fn test_compiler_report_rejected_instructions() {
        /// Adds to two arrays whose element type has no atomic tile addition.
        #[kernel(crate = "ryft_kernels")]
        fn updates(
            #[input(data_type = BF16, rank = 2)] update: &Array,
            #[inout(data_type = BF16, rank = 2)] first: &mut Array,
            #[inout(data_type = BF16, rank = 2)] second: &mut Array,
        ) {
            let value = update.load();
            let first_tiles = first.tiles([2, 2]);
            let second_tiles = second.tiles([2, 2]);
            first_tiles.atomic_accumulate([0u32, 0u32], value);
            second_tiles.atomic_accumulate([0u32, 0u32], value);
        }

        let array = ArrayType::new_static(DataType::BF16, [2, 2]);
        let definition = updates::definition(&array, &array, &array).unwrap();
        let kernel = definition.verify().unwrap();
        let target = Target::new(9, 0).unwrap();
        let report = Compiler.report(&kernel, &target, &Options::default(), &KernelSchedule::new());
        let rejected = report
            .settings()
            .iter()
            .filter(|(_, setting)| matches!(setting, KernelSetting::Rejected { .. }))
            .map(|(name, _)| name.as_str())
            .collect::<Vec<_>>();
        assert_eq!(rejected, ["blocker[kernel]", "instruction[1]", "instruction[2]", "loop_schedule"]);
    }

    #[test]
    fn test_compiler_report_rejects_excessive_stages() {
        let definition = copy_definition(ArrayType::scalar(DataType::I32));
        let kernel = definition.verify().unwrap();
        let target = Target::new(9, 0).unwrap();
        let options = Options::default().with_launch(Launch::new(128).unwrap()).with_mma(Mma::Wgmma);
        let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(9).unwrap());

        // The request must be valid even if this kernel would ignore it.
        assert!(matches!(
            Compiler.admit(&kernel, &target, &options, &schedule),
            Err(KernelCompilationError::Compiler(Error::Invalid { message }))
                if message == "`wgmma` stages must be in [1, 8]",
        ));
        let report = Compiler.report(&kernel, &target, &options, &schedule);
        assert_eq!(
            report.settings()["pipeline_stages"],
            KernelSetting::Rejected {
                requested: "9".into(),
                reason: "invalid Mosaic GPU configuration: `wgmma` stages must be in [1, 8]".into(),
            },
        );
    }

    #[test]
    fn test_compiler_report_wgmma_order() {
        let call = accumulator_call(64, [DataType::BF16; 2], DataType::F32);
        let definition = KernelDefinition::<GpuOperation>::trace(call, |(references, _)| {
            let inputs = vec![references[0].read()?, references[1].read()?, references[2].read()?];
            let state = references[0].context().for_loop(0..2, None, inputs, |_, mut state| {
                let context = state[0].context();
                let operation = KernelOperation::Extension(GpuOperation::Wgmma { accumulate: false });
                let first = context.bind(operation, vec![], &state[1..])?;
                let operation = KernelOperation::Extension(GpuOperation::Wgmma { accumulate: true });
                let second = context.bind(operation, vec![], &state)?;
                state[0] = first[0].clone() + second[0].clone();
                Ok(state)
            })?;
            references[0].write(&state[0])
        })
        .unwrap();

        // Move the first product after the second. Its two issues must share the last commit, but
        // the report still names the original instruction selected by the caller.
        let kernel = definition.verify().unwrap();
        let work = LoopWork::new(&kernel).unwrap();
        let step = work.entry().only_loop().unwrap();
        let first = step.body().product(0).unwrap();
        let second = step.body().product(1).unwrap();
        let choice = Schedule::ordinary(&work)
            .with_groups(&step, |groups| groups.issue(&[&second, &first]))
            .unwrap()
            .with_wgmma(&first, |groups| {
                groups.issue()?;
                groups.issue()?;
                groups.commit()?;
                groups.wait(0)
            })
            .unwrap();
        let options = Options::default().with_launch(Launch::new(128).unwrap()).with_loop_schedule(choice);
        let target = Target::new(9, 0).unwrap();
        let schedule = KernelSchedule::new();
        let report = Compiler.report(&kernel, &target, &options, &schedule);
        let id = first.instruction();
        let setting = format!("wgmma_order[{},{}]", id.region().index(), id.index());
        assert_eq!(report.settings()[&setting], KernelSetting::Applied("commit after issue 1, wait(0)".into()));

        let context = Context::new();
        let module = Compiler.module(&context, &kernel, &target, &options, &schedule).unwrap();
        let mut issues = 0;
        let mut commits = Vec::new();
        for operation in operations(&module) {
            match operation.name().as_str().unwrap() {
                "nvvm.wgmma.mma_async" => issues += 1,
                "nvvm.wgmma.commit.group.sync.aligned" => commits.push(issues),
                _ => {}
            }
        }
        assert_eq!(commits, [1, 2, 4]);
    }

    #[test]
    fn test_compiler_report_explicit_wgmma_rejection() {
        let definition = wgmma_definition(None);
        let kernel = definition.verify().unwrap();
        let target = Target::new(10, 0).unwrap();
        let options = Options::default().with_launch(Launch::new(128).unwrap());
        let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(2).unwrap());
        let report = Compiler.report(&kernel, &target, &options, &schedule);
        let reason = "`wgmma` requires compute capability `9.0`";
        assert_eq!(report.settings().get("mma"), None);
        assert_eq!(
            report.settings()["instruction[2]"],
            KernelSetting::Rejected {
                requested: "mosaic_gpu.wgmma".into(),
                reason: format!("Mosaic GPU cannot lower `mosaic_gpu.wgmma`: {reason}"),
            },
        );
        assert!(matches!(
            Compiler.admit(&kernel, &target, &options, &schedule),
            Err(KernelCompilationError::Unsupported {
                operation: "mosaic_gpu.wgmma", requested, location: Some(location), ..
            })
                if requested == reason && location.instruction().index() == 2,
        ));
    }

    #[test]
    fn test_compiler_native_options() {
        /// Computes a product for comparing explicit and automatically selected launch options.
        #[kernel(crate = "ryft_kernels")]
        fn product(
            #[input(data_type = BF16, rank = 2)] left: &Array,
            #[input(data_type = BF16, rank = 2)] right: &Array,
            #[output(data_type = F32, shape = [128, 32])] output: &mut Array,
        ) {
            output.store(left.load().dot::<f32>(right.load()));
        }

        let left = ArrayType::new_static(DataType::BF16, [128, 16]);
        let right = ArrayType::new_static(DataType::BF16, [16, 32]);
        let definition = product::definition(&left, &right).unwrap();
        let kernel = definition.verify().unwrap();
        let target = Target::new(10, 0).unwrap();
        let schedule = KernelSchedule::new();
        let options = Options::default();
        let families = Compiler.native_options(&kernel, &target, &options, &schedule);
        assert_eq!(families.iter().filter_map(Options::mma).collect::<Vec<_>>(), [Mma::Tmem, Mma::Warp]);
        assert_eq!(options.mma(), None);

        let pinned = Options::default().with_launch(Launch::new(128).unwrap()).with_mma(Mma::Tmem);
        let stage = schedule.with_pipeline_stages(NonZeroUsize::MIN);
        assert_eq!(Compiler.native_options(&kernel, &target, &pinned, &stage), from_ref(&pinned));
        let limited = stage.with_maximum_scratch_bytes(0);
        assert!(Compiler.native_options(&kernel, &target, &pinned, &limited).is_empty());
        let incompatible = options.with_mma(Mma::Wgmma);
        assert!(Compiler.native_options(&kernel, &target, &incompatible, &schedule).is_empty());

        let explicit = tmem_definition();
        let kernel = explicit.verify().unwrap();
        assert!(Compiler.native_options(&kernel, &target, &pinned, &schedule).is_empty());
    }

    #[test]
    fn test_compiler_report_incompatible_dot() {
        /// The shape fits one WGMMA instruction but the input precision is unsupported.
        #[kernel(crate = "ryft_kernels")]
        fn product(
            #[input(data_type = F32, rank = 2)] left: &Array,
            #[input(data_type = F32, rank = 2)] right: &Array,
            #[output(data_type = F32, shape = [64, 8])] output: &mut Array,
        ) {
            output.store(left.load().dot(right.load()));
        }

        let left = ArrayType::new_static(DataType::F32, [64, 16]);
        let right = ArrayType::new_static(DataType::F32, [16, 8]);
        let definition = product::definition(&left, &right).unwrap();
        let kernel = definition.verify().unwrap();
        let target = Target::new(9, 0).unwrap();
        let options = Options::default().with_launch(Launch::new(128).unwrap()).with_mma(Mma::Wgmma);
        let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::MIN);
        let report = Compiler.report(&kernel, &target, &options, &schedule);

        let provenance = definition.body().instructions()[2].provenance();
        let reason = format!(
            "Mosaic GPU cannot lower `dot`: `wgmma` requires ordinary `F16` or `BF16` matmul with explicit `F32` \
             accumulation at ^0[2] ({provenance})",
        );
        assert_eq!(
            report.settings()["mma"],
            KernelSetting::Rejected { requested: "WGMMA".into(), reason: reason.clone() },
        );
        assert_eq!(report.settings()["pipeline_stages"], KernelSetting::Rejected { requested: "1".into(), reason });
        assert_eq!(report.effective_schedule().pipeline_stages(), None);
    }

    #[test]
    fn test_compiler_report_loop_copies() {
        /// The first load uses the loop counter. The second depends on the running sum.
        #[kernel(crate = "ryft_kernels")]
        fn sum(
            #[input(data_type = U32, rank = 2)] source: &Array,
            #[input(data_type = U32, rank = 0)] limit: &Array,
            #[output(data_type = U32, shape = [])] output: &mut Array,
        ) {
            let tiles = source.tiles([1, 16]).pad(0u32);
            let count = limit.load();
            let mut index = 0u32;
            let mut total = 0u32;
            #[bound(3)]
            while index < count {
                let direct = tiles.load([index, 0u32]);
                let dependent = tiles.load([total, 0u32]);
                total += (direct + dependent).sum([0, 1]);
                index += 1u32;
            }
            output.store(total);
        }

        let source = ArrayType::new_static(DataType::U32, [3, 16]);
        let limit = ArrayType::scalar(DataType::U32);
        let definition = sum::definition(&source, &limit).unwrap();
        let kernel = definition.verify().unwrap();
        let target = Target::new(10, 0).unwrap();
        let options = Options::default().with_launch(Launch::new(128).unwrap());
        let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(3).unwrap());
        let report = Compiler.report(&kernel, &target, &options, &schedule);
        assert_eq!(report.effective_schedule(), schedule);
        kernel.compile(&Compiler, &target, &options, &schedule).unwrap();

        // Preserve the source location of the second load even though the loop uses all three stages.
        let loads = definition
            .body()
            .entry_region_ref()
            .instructions_in_closure()
            .enumerate()
            .filter(|(_, (_, instruction))| matches!(instruction.operation(), KernelOperation::TileLoad(_)))
            .collect::<Vec<_>>();
        let [(first, _), (second, (id, load))] = loads.as_slice() else { panic!("expected two tile loads") };
        let location = KernelInstructionLocation::new(*id, load.provenance().clone());
        assert!(!location.provenance().is_unknown());
        assert_eq!(report.settings()[&format!("instruction[{first}]")], KernelSetting::Applied("cp.async".into()));
        assert_eq!(
            report.settings()[&format!("instruction[{second}]")],
            KernelSetting::Emulated {
                requested: "cp.async".into(),
                effective: format!("ordinary tile load at {location}"),
            },
        );

        // A deeper request cannot change the code once the ring covers the entire loop.
        let deeper = schedule.with_pipeline_stages(NonZeroUsize::new(9).unwrap());
        let deeper = Compiler.report(&kernel, &target, &options, &deeper);
        let key = Compiler.code_generation_key(&target, &options, &report).unwrap();
        assert_eq!(deeper.effective_schedule(), schedule);
        assert_eq!(Compiler.code_generation_key(&target, &options, &deeper).unwrap(), key);

        let serial = schedule.with_pipeline_stages(NonZeroUsize::MIN);
        let baseline = Compiler.report(&kernel, &target, &options, &serial);
        assert_eq!(baseline.effective_schedule(), KernelSchedule::new());
        assert_ne!(Compiler.code_generation_key(&target, &options, &baseline).unwrap(), key);

        // A failed ring allocation must not share the serial trial's tuning key.
        let bytes = kernel.compile(&Compiler, &target, &options, &serial).unwrap().shared_memory_bytes();
        let limited = target.with_maximum_shared_memory_bytes(bytes).unwrap();
        let report = Compiler.report(&kernel, &limited, &options, &schedule);
        let error = Compiler.admit(&kernel, &limited, &options, &schedule).unwrap_err();
        assert_eq!(
            report.settings()["pipeline_stages"],
            KernelSetting::Rejected { requested: "3".into(), reason: error.to_string() },
        );
        assert_eq!(report.tuning_key(vec![1]), None);
    }

    #[test]
    fn test_compiler_report_loop_pipeline_stages() {
        /// The short loop inherits the default. The longer loop owns its schedule even when lookahead is disabled.
        #[kernel(crate = "ryft_kernels")]
        fn sum<const STAGES: usize>(
            #[input(data_type = F32, rank = 1)] source: &Array,
            #[input(data_type = U32, rank = 0)] limit: &Array,
            #[output(data_type = F32, shape = [4])] output: &mut Array,
        ) {
            let tiles = source.tiles([4]).pad(0.0);
            let count = limit.load();
            let mut total = zeros::<f32>([4]);
            let mut first = 0u32;
            #[bound(2)]
            while first < count {
                total += tiles.load([first]);
                first += 1u32;
            }

            let mut second = 0u32;
            #[bound(4)]
            #[pipeline(stages = STAGES)]
            while second < count {
                total += tiles.load([second]);
                second += 1u32;
            }
            output.store(total);
        }

        let source = ArrayType::new_static(DataType::F32, [16]);
        let limit = ArrayType::scalar(DataType::U32);
        let definition = sum::definition::<3>(&source, &limit).unwrap();
        let kernel = definition.verify().unwrap();
        let target = Target::new(10, 0).unwrap();
        let options = Options::default();
        let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(2).unwrap());
        let report = Compiler.report(&kernel, &target, &options, &schedule);
        assert_eq!(report.effective_schedule(), schedule);

        let loops = definition
            .body()
            .entry_region_ref()
            .instructions_in_closure()
            .enumerate()
            .filter(|(_, (_, instruction))| {
                matches!(instruction.operation(), KernelOperation::Portable(ArrayIrOperation::While(_)))
            })
            .collect::<Vec<_>>();
        assert_eq!(loops.len(), 2);
        let (_, (second, _)) = loops[1];
        let setting = format!("pipeline_stages[{},{}]", second.region().index(), second.index());
        assert_eq!(report.settings()[&setting], KernelSetting::Applied("3".into()));
        for ((index, (id, instruction)), stages) in loops.into_iter().zip([2, 3]) {
            let location = KernelInstructionLocation::new(id, instruction.provenance().clone());
            assert!(!location.provenance().is_unknown());
            assert_eq!(
                report.settings()[&format!("instruction[{index}]")],
                KernelSetting::Applied(format!(
                    "{stages} stages, {} shared bytes, 0 tensor memory columns at {location}",
                    16 * stages,
                )),
            );
        }

        // The second ring cannot grow beyond the iteration bound.
        let clamped = sum::definition::<5>(&source, &limit).unwrap();
        let clamped = Compiler.report(&clamped.verify().unwrap(), &target, &options, &schedule);
        assert_eq!(
            clamped.settings()[&setting],
            KernelSetting::Emulated { requested: "5".into(), effective: "4".into() },
        );

        let serial = sum::definition::<1>(&source, &limit).unwrap();
        let serial = serial.verify().unwrap();
        let other = Compiler.report(&serial, &target, &options, &schedule);
        assert_eq!(other.effective_schedule(), schedule);
        #[cfg(feature = "xla")]
        assert!(!kernel.compile(&Compiler, &target, &options, &schedule).unwrap().matches(&serial).unwrap());
        assert_ne!(
            Compiler.code_generation_key(&target, &options, &other).unwrap(),
            Compiler.code_generation_key(&target, &options, &report).unwrap(),
        );

        // Each loop owns a separate group queue. Disabling the second leaves just the first loop's two issues.
        let context = Context::new();
        let module = Compiler.module(&context, &serial, &target, &options, &schedule).unwrap();
        let [_, _] = named_operations(&module, "nvvm.cp.async.commit.group");
    }

    #[test]
    fn test_compiler_report_loop_pipeline_rejection() {
        /// Only the second load needs a value produced during this iteration.
        #[kernel(crate = "ryft_kernels")]
        fn gather(
            #[input(data_type = U32, rank = 1)] source: &Array,
            #[output(data_type = U32, shape = [4])] output: &mut Array,
        ) {
            let tiles = source.tiles([4]).pad(0u32);
            let mut index = 0u32;
            let mut total = zeros::<u32>([4]);
            #[bound(3)]
            #[pipeline(stages = 2)]
            while index < 3u32 {
                let offsets = tiles.load([index]);
                total += tiles.load([offsets.sum([0])]);
                index += 1u32;
            }
            output.store(total);
        }

        let definition = gather::definition(&ArrayType::new_static(DataType::U32, [12])).unwrap();
        let kernel = definition.verify().unwrap();
        let (id, load) = definition
            .body()
            .entry_region_ref()
            .instructions_in_closure()
            .filter(|(_, instruction)| matches!(instruction.operation(), KernelOperation::TileLoad(_)))
            .nth(1)
            .unwrap();
        let target = Target::new(10, 0).unwrap();
        let error = Compiler.admit(&kernel, &target, &Options::default(), &KernelSchedule::new()).unwrap_err();
        let KernelCompilationError::Unsupported { location: Some(location), requested, .. } = error else {
            panic!("expected a load rejection")
        };
        assert_eq!(*location, KernelInstructionLocation::new(id, load.provenance().clone()));
        assert!(!location.provenance().is_unknown());
        assert!(requested.contains("cannot run ahead"));
    }

    #[test]
    fn test_compiler_report_conditional_loop_copy() {
        /// Reads only the tiles selected by a runtime condition.
        #[kernel(crate = "ryft_kernels")]
        fn selected(
            #[input(data_type = I32, rank = 1)] source: &Array,
            #[input(data_type = U32, rank = 1)] conditions: &Array,
            #[inout(data_type = I32, rank = 1)] output: &mut Array,
        ) {
            let flags = conditions.tiles([1]).pad(0u32);
            let mut index = 0u32;
            #[bound(3)]
            while flags.load([index]).sum([0]) > 0u32 {
                let result = if index < 2u32 {
                    let tiles = source.tiles([4]).pad(0);
                    tiles.load([index])
                } else {
                    zeros::<i32>([4])
                };
                output.store(result);
                index += 1u32;
            }
        }

        let source = ArrayType::new_static(DataType::I32, [12]);
        let output = ArrayType::new_static(DataType::I32, [4]);
        let definition = selected::definition(&source, &ArrayType::new_static(DataType::U32, [3]), &output).unwrap();
        let kernel = definition.verify().unwrap();
        let target = Target::new(9, 0).unwrap();
        let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(3).unwrap());
        let report = Compiler.report(&kernel, &target, &Options::default(), &schedule);
        assert_eq!(report.effective_schedule(), KernelSchedule::new());

        // Both the predicate and the nested branch retain their original loads.
        let ordinary = report
            .settings()
            .values()
            .filter(|setting| matches!(setting, KernelSetting::Emulated { requested, .. } if requested == "cp.async"));
        assert_eq!(ordinary.count(), 2);
    }

    #[test]
    fn test_compiler_report_async_copy() {
        let array = ArrayType::new_static(DataType::F32, [128]);
        let input = KernelParameter::whole_array(array.clone(), KernelParameterAccess::ReadOnly).unwrap();
        let output = KernelParameter::whole_array(array, KernelParameterAccess::WriteOnly).unwrap();
        let call = KernelCallOperation::new(Grid::empty(), vec![input, output]).unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
            let context = references[0].context();
            let scratch = context.scratch::<f32>([128], 16)?;
            let token = context.async_copy(&references[0], &scratch)?;
            context.wait(&token)?;
            references[1].write(&scratch.read()?)
        })
        .unwrap();
        let kernel = definition.verify().unwrap();
        let target = Target::new(9, 0).unwrap();
        let schedule = KernelSchedule::new().with_buffering_depth(NonZeroUsize::new(2).unwrap());
        let options = Options::default();

        // An immediate wait leaves no opportunity for overlap. Both depths emit the same code.
        let serial = KernelSchedule::new().with_buffering_depth(NonZeroUsize::MIN);
        let report = Compiler.report(&kernel, &target, &options, &schedule);
        assert_eq!(report.effective_schedule(), serial);
        assert_eq!(report.settings()["instruction[1]"], KernelSetting::Applied("cp.async".into()));
        let baseline = Compiler.report(&kernel, &target, &options, &serial);
        let key = Compiler.code_generation_key(&target, &options, &report).unwrap();
        let serial_key = Compiler.code_generation_key(&target, &options, &baseline).unwrap();
        assert_eq!(report.tuning_key(key).unwrap(), baseline.tuning_key(serial_key).unwrap());

        let compiled = kernel.compile(&Compiler, &target, &options, &schedule).unwrap();
        let baseline = kernel.compile(&Compiler, &target, &options, &serial).unwrap();
        assert_eq!(compiled.hash(), baseline.hash());

        let tma = options.with_tma(true);
        Compiler.admit(&kernel, &target, &tma, &schedule).unwrap();
        let report = Compiler.report(&kernel, &target, &tma, &schedule);
        assert_eq!(report.settings()["buffering_depth"], KernelSetting::Ignored("2".into()));
        assert_eq!(report.settings()["tma"], KernelSetting::Applied("TMA".into()));
        assert_eq!(report.settings()["instruction[1]"], KernelSetting::Applied("TMA".into()));
    }

    #[test]
    fn test_compiler_report_overlapping_copies() {
        /// A single `BF16` element has a token but does not occupy a copy group.
        #[kernel(crate = "ryft_kernels")]
        fn double_buffer(
            #[input(data_type = F32, rank = 1)] input: &Array,
            #[input(data_type = BF16, rank = 1)] scalar: &Array,
            #[output(data_type = F32, shape = [4])] output: &mut Array,
        ) {
            let left = scratch_aligned::<f32>([4], 16);
            let right = scratch_aligned::<f32>([4], 16);
            let tail = scratch_aligned::<bf16>([1], 16);
            let first = input.copy_to(left);
            let cleanup = scalar.copy_to(tail);
            let snapshot = input.load();
            let second = input.copy_to(right);
            cleanup.wait();
            first.wait();
            second.wait();
            output.store(snapshot + left.load() + right.load());
        }

        let input = ArrayType::new_static(DataType::F32, [4]);
        let scalar = ArrayType::new_static(DataType::BF16, [1]);
        let definition = double_buffer::definition(&input, &scalar).unwrap();
        let kernel = definition.verify().unwrap();
        let target = Target::new(9, 0).unwrap();
        let options = Options::default();
        let schedule = KernelSchedule::new().with_buffering_depth(NonZeroUsize::new(3).unwrap());
        let report = Compiler.report(&kernel, &target, &options, &schedule);
        let serial = Compiler.report(&kernel, &target, &options, &KernelSchedule::new());
        assert_eq!(report.effective_schedule().buffering_depth(), NonZeroUsize::new(2));
        assert_ne!(
            Compiler.code_generation_key(&target, &options, &report).unwrap(),
            Compiler.code_generation_key(&target, &options, &serial).unwrap(),
        );

        // In a cluster, publishing the snapshot drains the first copy before issuing the second.
        let options = options.with_launch(Launch::new(32).unwrap().with_blocks_per_cluster(2).unwrap());
        let report = Compiler.report(&kernel, &target, &options, &schedule);
        assert_eq!(report.effective_schedule().buffering_depth(), Some(NonZeroUsize::MIN));
        let compiled = kernel.compile(&Compiler, &target, &options, &schedule).unwrap();
        let serial = kernel.compile(&Compiler, &target, &options, &KernelSchedule::new()).unwrap();
        assert_eq!(compiled.hash(), serial.hash());

        // TMA counts all three pending tokens, including the scalar transfer.
        let report = Compiler.report(&kernel, &target, &options.with_tma(true), &schedule);
        let provenance = definition.body().instructions()[6].provenance();
        assert_eq!(
            report.settings()["tma"],
            KernelSetting::Rejected {
                requested: "TMA".into(),
                reason: format!(
                    "Mosaic GPU cannot lower `async_copy`: at most two TMA copies may be pending at ^0[6] \
                     ({provenance})",
                ),
            },
        );
    }

    #[test]
    fn test_compiler_report_copy_before_prefetch() {
        /// The explicit copy has completed before the next pair of matrix inputs is prefetched.
        #[kernel(crate = "ryft_kernels", extension = self::GpuOperation)]
        fn product(
            #[input(data_type = BF16, rank = 2)] left: &Array,
            #[input(data_type = BF16, rank = 2)] right: &Array,
            #[output(data_type = F32, shape = [128, 32])] output: &mut Array,
        ) {
            let scratch = scratch_aligned::<bf16>([16, 32], 16);
            let token = right.copy_to(scratch);
            token.wait();
            output.store(tmem_matmul_sum([&left, &left], [&right, &right]));
        }

        let left = ArrayType::new_static(DataType::BF16, [128, 16]);
        let right = ArrayType::new_static(DataType::BF16, [16, 32]);
        let definition = product::definition(&left, &right).unwrap();
        let kernel = definition.verify().unwrap();
        let target = Target::new(10, 0).unwrap();
        let schedule = KernelSchedule::new().with_buffering_depth(NonZeroUsize::new(3).unwrap());
        let report =
            Compiler.report(&kernel, &target, &Options::default().with_launch(Launch::new(128).unwrap()), &schedule);
        assert_eq!(report.effective_schedule().buffering_depth(), NonZeroUsize::new(2));
    }

    #[test]
    fn test_compiler_report_product_pipeline() {
        let definition = projection_definition::<1, 32, 1>(32, 32);
        let kernel = definition.verify().unwrap();
        let target = Target::new(10, 0).unwrap().with_maximum_shared_memory_bytes(227 * 1024).unwrap();
        let options = Options::default().with_launch(Launch::new(192).unwrap()).with_mma(Mma::Tmem);
        let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(5).unwrap());
        let report = Compiler.report(&kernel, &target, &options, &schedule);
        assert_eq!(report.effective_schedule().pipeline_stages(), NonZeroUsize::new(3));
        assert_eq!(report.effective_schedule().producer_warps(), Some(NonZeroUsize::MIN));
        assert_eq!(report.settings()["product_pipeline"], KernelSetting::Applied("tcgen05".into()));

        let settings = report.settings();
        let names = definition
            .body()
            .entry_region_ref()
            .instructions_in_closure()
            .enumerate()
            .filter(|(_, (_, instruction))| {
                matches!(
                    instruction.operation(),
                    KernelOperation::TileLoad(_)
                        | KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Dot(_)))
                )
            })
            .map(|(index, _)| format!("instruction[{index}]"))
            .collect::<Vec<_>>();
        let [weights, projection, first, second] = names.as_slice() else {
            panic!("expected two loads and two products")
        };
        let bulk = KernelSetting::Applied("cp.async.bulk".into());
        assert_eq!(settings[weights], bulk);
        assert_eq!(settings[projection], bulk);
        assert_eq!(
            settings[first],
            KernelSetting::Applied(
                "tcgen05, paired products, 32 channels alternating between tensor memory columns 32..64 and 64..96"
                    .into(),
            ),
        );
        assert_eq!(
            settings[second],
            KernelSetting::Applied("tcgen05, paired products, resident sum in tensor memory columns 0..32".into()),
        );

        // Changing only the parameter access leaves the instruction positions unchanged.
        let writable = definition.with_parameter_access(0, KernelParameterAccess::ReadWrite).unwrap();
        let report = Compiler.report(&writable.verify().unwrap(), &target, &options, &schedule);
        assert!(matches!(report.settings()["product_pipeline"], KernelSetting::Ignored(_)));
        assert_eq!(
            report.settings()[first],
            KernelSetting::Applied(
                "tcgen05, left in tensor memory, 1 × 32 output channels, \
                 unpaired (a read-write parameter can change a staged input)"
                    .into(),
            ),
        );
    }

    #[test]
    fn test_compiler_report_loop_schedule() {
        let definition = projection_definition::<1, 32, 1>(32, 32);
        let kernel = definition.verify().unwrap();
        let target = Target::new(10, 0).unwrap().with_maximum_shared_memory_bytes(227 * 1024).unwrap();
        let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(2).unwrap());
        let options = Options::default().with_launch(Launch::new(192).unwrap()).with_mma(Mma::Tmem);
        let required = options.clone().with_loop_schedule(LoopSchedule::Products(ProductSchedule::SingleBlock));
        let automatic = Compiler.report(&kernel, &target, &options, &schedule);
        let report = Compiler.report(&kernel, &target, &required, &schedule);
        assert_eq!(report.settings()["loop_schedule"], KernelSetting::Applied("single_block".into()));
        assert_eq!(report, automatic);
        assert_ne!(
            Compiler.configuration_key(&target, &options, &schedule).unwrap(),
            Compiler.configuration_key(&target, &required, &schedule).unwrap(),
        );
        let key = Compiler.code_generation_key(&target, &options, &automatic).unwrap();
        let required_key = Compiler.code_generation_key(&target, &required, &report).unwrap();
        assert_eq!(automatic.tuning_key(key.clone()).unwrap(), report.tuning_key(required_key).unwrap());

        let ordinary = options.clone().with_loop_schedule(LoopSchedule::Ordinary);
        let report = Compiler.report(&kernel, &target, &ordinary, &schedule);
        assert_eq!(report.settings()["loop_schedule"], KernelSetting::Applied("ordinary".into()));
        assert!(report.require_applied("product_pipeline").is_err());
        assert_ne!(Compiler.code_generation_key(&target, &ordinary, &report).unwrap(), key);
        Compiler.compile(&kernel, &target, &ordinary, &schedule).unwrap();

        let split_products = options.with_loop_schedule(LoopSchedule::Products(ProductSchedule::SplitProducts));
        let report = Compiler.report(&kernel, &target, &split_products, &schedule);
        let message = "`Products(SplitProducts)` requires `Mma::Tmem`, 2 blocks per cluster and 448 threads per block";
        assert_eq!(
            report.settings()["loop_schedule"],
            KernelSetting::Rejected {
                requested: "Products(SplitProducts)".into(),
                reason: format!("invalid Mosaic GPU configuration: {message}"),
            },
        );
        assert_eq!(report.tuning_key(Vec::new()), None);
        assert!(matches!(
            Compiler.admit(&kernel, &target, &split_products, &schedule),
            Err(KernelCompilationError::Compiler(Error::Invalid { message: reason })) if reason == message,
        ));

        let writable = definition.with_parameter_access(0, KernelParameterAccess::ReadWrite).unwrap();
        let kernel = writable.verify().unwrap();
        assert!(matches!(
            Compiler.compile(&kernel, &target, &required, &schedule),
            Err(KernelCompilationError::Unsupported { requested, location: Some(_), .. })
                if requested
                    == "cannot apply `Products(SingleBlock)` (a read-write parameter can change a staged input)",
        ));
    }

    #[test]
    fn test_compiler_report_tensor_memory_prefetch() {
        /// Reads the next pair of inputs before waiting on the previous matrix product.
        #[kernel(crate = "ryft_kernels", extension = self::GpuOperation)]
        fn products(
            #[input(data_type = BF16, rank = 2)] left: &Array,
            #[input(data_type = BF16, rank = 2)] right: &Array,
            #[output(data_type = F32, shape = [128, 32])] output: &mut Array,
        ) {
            output.store(tmem_matmul_sum([&left, &left, &left], [&right, &right, &right]));
        }

        let left = ArrayType::new_static(DataType::BF16, [128, 16]);
        let right = ArrayType::new_static(DataType::BF16, [16, 32]);
        let definition = products::definition(&left, &right).unwrap();
        let kernel = definition.verify().unwrap();
        let target = Target::new(10, 0).unwrap();
        let options = Options::default().with_launch(Launch::new(128).unwrap());
        let schedule = KernelSchedule::new().with_buffering_depth(NonZeroUsize::new(2).unwrap());
        let report = Compiler.report(&kernel, &target, &options, &schedule);
        let key = Compiler.code_generation_key(&target, &options, &report).unwrap();

        assert_eq!(
            report
                .settings()
                .iter()
                .filter(|(name, value)| {
                    name.starts_with("accumulator[")
                        && matches!(value, KernelSetting::Applied(storage) if storage == "tcgen05 in tensor memory")
                })
                .count(),
            3,
        );

        // The products can also run in joint pairs, but these have no copies that the requested depth could apply to.
        report.require_applied("buffering_depth").unwrap();
        let joint = Compiler.report(&kernel, &target, &options, &KernelSchedule::new());
        assert_ne!(Compiler.code_generation_key(&target, &options, &joint).unwrap(), key);

        // Each pair drains at the next wait. TMA applies only to explicit copies.
        let tma = options.clone().with_tma(true);
        let deeper = schedule.with_buffering_depth(NonZeroUsize::new(4).unwrap());
        let report = Compiler.report(&kernel, &target, &tma, &deeper);
        assert_eq!(report.settings()["tma"], KernelSetting::Ignored("TMA".into()));
        assert_eq!(report.effective_schedule(), schedule);
        assert_eq!(Compiler.code_generation_key(&target, &tma, &report).unwrap(), key);

        let invalid = schedule.with_producer_warps(NonZeroUsize::new(4).unwrap());
        let report = Compiler.report(&kernel, &target, &options, &invalid);
        assert_eq!(
            report.settings()["producer_warps"],
            KernelSetting::Rejected {
                requested: "4".into(),
                reason: "tensor memory prefetch requires one to three producer warps, got 4".into(),
            },
        );
        assert!(matches!(
            Compiler.admit(&kernel, &target, &options, &invalid),
            Err(KernelCompilationError::Compiler(Error::ProducerWarps { requested: 4 })),
        ));

        let both = invalid.with_buffering_depth(NonZeroUsize::new(9).unwrap());
        let rejected = Compiler.report(&kernel, &target, &options, &both);
        assert_eq!(rejected.settings()["producer_warps"], report.settings()["producer_warps"]);
        assert!(matches!(rejected.settings()["buffering_depth"], KernelSetting::Rejected { .. }));
        assert!(matches!(
            Compiler.admit(&kernel, &target, &options, &both),
            Err(KernelCompilationError::Compiler(Error::CopyDepth)),
        ));

        // A specialized block has one copy warp regardless of the requested count.
        let specialized = options.clone().with_launch(Launch::new(192).unwrap());
        let report = Compiler.report(&kernel, &target, &specialized, &invalid);
        assert_eq!(report.effective_schedule().producer_warps(), Some(NonZeroUsize::MIN));
        assert_eq!(
            report.settings()["producer_warps"],
            KernelSetting::Emulated { requested: "4".into(), effective: "1".into() }
        );

        // Eager snapshots have no work for a separate producer warp.
        let eager = tmem_definition();
        let report = Compiler.report(&eager.verify().unwrap(), &target, &options, &invalid);
        assert_eq!(report.settings()["producer_warps"], KernelSetting::Ignored("4".into()));
        assert_eq!(report.effective_schedule(), KernelSchedule::new());
    }

    #[test]
    fn test_compiler_admit() {
        let definition = copy_definition(ArrayType::scalar(DataType::I32));
        let verified = definition.verify().unwrap();
        let target = Target::new(9, 0).unwrap();
        Compiler.admit(&verified, &target, &Options::default(), &KernelSchedule::default()).unwrap();

        let (blackwell, wgmma) = (Target::new(12, 1).unwrap(), Options::default().with_mma(Mma::Wgmma));
        assert_invalid_wgmma(Compiler.admit(&verified, &blackwell, &wgmma, &KernelSchedule::default()));

        let unsupported = log_add_exp_definition();
        let verified = unsupported.verify().unwrap();
        assert_unsupported_log_add_exp(Compiler.admit(
            &verified,
            &target,
            &Options::default(),
            &KernelSchedule::default(),
        ));
    }

    #[test]
    fn test_compiler_admit_wgmma_ptx_version() {
        let definition = wgmma_definition(None);
        let kernel = definition.verify().unwrap();
        let target = Target::new(9, 0).unwrap();
        let options = Options::default().with_launch(Launch::new(128).unwrap());
        let schedule = KernelSchedule::new();

        Compiler.admit(&kernel, &target, &options, &schedule).unwrap();
        Compiler.admit(&kernel, &target.clone().with_ptx_version(8, 0), &options, &schedule).unwrap();

        let older = target.with_ptx_version(7, 8);
        let reason = "`wgmma` requires PTX 8.0 or later";
        assert!(matches!(
            Compiler.admit(&kernel, &older, &options, &schedule),
            Err(KernelCompilationError::Unsupported {
                operation: "mosaic_gpu.wgmma", requested, location: Some(location), ..
            }) if requested == reason && location.instruction().index() == 2,
        ));

        // Selecting WGMMA is an invalid configuration even when the kernel has no matrix products.
        let copy = copy_definition(ArrayType::scalar(DataType::I32));
        let options = options.with_mma(Mma::Wgmma);
        assert!(matches!(
            Compiler.admit(&copy.verify().unwrap(), &older, &options, &schedule),
            Err(KernelCompilationError::Compiler(Error::Invalid { message })) if message == reason,
        ));
    }

    #[test]
    fn test_compiler_admit_shared_memory_limit() {
        let target = Target::new(12, 1).unwrap();
        let options = Options::default();
        let schedule = KernelSchedule::default();

        // One `U32` tile needs no padding on either side of the default limit.
        let below = copy_definition(ArrayType::new_static(DataType::U32, [12_284]));
        let kernel = below.verify().unwrap();
        assert_eq!(Compiler.compile(&kernel, &target, &options, &schedule).unwrap().shared_memory_bytes(), 49_136);

        let exact = copy_definition(ArrayType::new_static(DataType::U32, [12_288]));
        let kernel = exact.verify().unwrap();
        assert_eq!(Compiler.compile(&kernel, &target, &options, &schedule).unwrap().shared_memory_bytes(), 49_152);
        assert!(matches!(
            Compiler.admit(&kernel, &target, &options, &schedule.with_maximum_scratch_bytes(49_151)),
            Err(KernelCompilationError::Compiler(Error::SharedMemory { required: 49_152, maximum: 49_151 })),
        ));

        let above = copy_definition(ArrayType::new_static(DataType::U32, [12_289]));
        let kernel = above.verify().unwrap();
        assert!(matches!(
            Compiler.admit(&kernel, &target, &options, &schedule),
            Err(KernelCompilationError::Compiler(Error::SharedMemory { required: 49_156, maximum: 49_152 })),
        ));
    }

    #[test]
    fn test_compiler_admit_shared_memory_hardware_limit() {
        let target = Target::new(10, 0).unwrap().with_maximum_shared_memory_bytes(256 * 1024).unwrap();
        let schedule = KernelSchedule::new();
        let options = Options::default();
        let limit = 227 * 1024;
        let exact = copy_definition(ArrayType::new_static(DataType::U32, [limit / 4]));
        let kernel = exact.verify().unwrap();
        Compiler.admit(&kernel, &target, &options, &schedule).unwrap();
        let report = Compiler.report(&kernel, &target, &options, &schedule);
        assert_eq!(report.settings()["shared_bytes"], KernelSetting::Applied(limit.to_string()));

        let above = copy_definition(ArrayType::new_static(DataType::U32, [limit / 4 + 1]));
        let kernel = above.verify().unwrap();
        assert!(matches!(
            Compiler.admit(&kernel, &target, &options, &schedule),
            Err(KernelCompilationError::Compiler(Error::SharedMemory { required, maximum }))
                if required == limit + 4 && maximum == limit
        ));
    }

    #[test]
    fn test_compiler_admit_unsupported_arrays() {
        // Callers can try another compiler for a well-formed but unsupported array. Malformed requests are invalid.
        let target = Target::new(9, 0).unwrap();
        let (options, schedule) = (Options::default(), KernelSchedule::default());

        let definition = copy_definition(ArrayType::scalar(DataType::I16));
        let verified = definition.verify().unwrap();
        assert!(matches!(
            Compiler.admit(&verified, &target, &options, &schedule),
            Err(KernelCompilationError::Unsupported { owner, operation: "array", requested, capability, .. })
                if owner == "ryft_mosaic::kernels::gpu"
                    && requested == "unsupported array element type `i16`"
                    && capability == "Mosaic GPU lowering",
        ));

        let definition = copy_definition(ArrayType::scalar(DataType::I32).with_memory(Memory::Host { pinned: false }));
        let verified = definition.verify().unwrap();
        assert!(matches!(
            Compiler.admit(&verified, &target, &options, &schedule),
            Err(KernelCompilationError::Unsupported { owner, operation: "array", requested, capability, .. })
                if owner == "ryft_mosaic::kernels::gpu"
                    && requested == "requires device-resident arrays"
                    && capability == "Mosaic GPU lowering",
        ));
    }

    #[test]
    fn test_compiler_compile() {
        let definition = copy_definition(ArrayType::scalar(DataType::I32));
        let verified = definition.verify().unwrap();
        let target = Target::new(9, 0).unwrap();
        let launch = Launch::new(64).unwrap();
        let options = Options::default().with_launch(launch);

        let compiled = Compiler.compile(&verified, &target, &options, &KernelSchedule::default()).unwrap();

        assert_eq!(compiled.buffer_types(), &[ArrayType::scalar(DataType::I32), ArrayType::scalar(DataType::I32)]);
        assert_eq!(compiled.parameter_slots(), &[1]);
        assert_eq!(compiled.shared_memory_bytes(), 4);
        assert_eq!(compiled.target(), &target);
        assert_eq!(compiled.launch(), launch);
        assert_eq!(compiled.hash(), &<[u8; 32]>::from(Sha256::digest(compiled.module())));

        let mlir_context = Context::new();
        mlir_context.allow_unregistered_dialects();
        let module = mlir_context.parse_module_from_bytes(compiled.module()).unwrap();
        assert_eq!(module.verify(), Ok(true));
        assert_eq!(mosaic_gpu_serde_version(&module), Ok(Some(i64::from(MOSAIC_GPU_SERDE_VERSION))));
    }

    #[test]
    fn test_compiler_compile_empty_array() {
        // The unused suffix stride would overflow even though the array has no elements.
        let extent = 1 << 22;
        let definition = copy_definition(ArrayType::new_static(DataType::F32, [0, extent, extent, extent]));
        let verified = definition.verify().unwrap();
        let target = Target::new(9, 0).unwrap();
        let compiled = Compiler.compile(&verified, &target, &Options::default(), &KernelSchedule::default()).unwrap();
        assert_eq!(compiled.shared_memory_bytes(), 0);
    }

    #[test]
    fn test_compiler_compile_errors() {
        // Direct compilation must classify failures the same way as admission.
        let target = Target::new(9, 0).unwrap();
        let definition = copy_definition(ArrayType::scalar(DataType::I32));
        let verified = definition.verify().unwrap();
        let schedule = KernelSchedule::default().with_maximum_scratch_bytes(3);
        assert!(matches!(
            Compiler.compile(&verified, &target, &Options::default(), &schedule),
            Err(KernelCompilationError::Compiler(Error::SharedMemory { required: 4, maximum: 3 })),
        ));

        let (blackwell, wgmma) = (Target::new(12, 1).unwrap(), Options::default().with_mma(Mma::Wgmma));
        assert_invalid_wgmma(Compiler.compile(&verified, &blackwell, &wgmma, &KernelSchedule::default()));

        let unsupported = log_add_exp_definition();
        let verified = unsupported.verify().unwrap();
        assert_unsupported_log_add_exp(Compiler.compile(
            &verified,
            &target,
            &Options::default(),
            &KernelSchedule::default(),
        ));
    }

    #[test]
    fn test_compiler_compile_assertion_slots() {
        let definition = checked_scalar_definition(DataType::I32);
        let verified = definition.verify().unwrap();
        let compiled = Compiler
            .compile(&verified, &Target::new(9, 0).unwrap(), &Options::default(), &KernelSchedule::default())
            .unwrap();
        assert_eq!(compiled.buffer_types(), &[ArrayType::scalar(DataType::I32), ArrayType::scalar(DataType::I32)]);
        assert_eq!(compiled.parameter_slots(), &[2]);
    }

    #[test]
    fn test_kernel_definition_verify_sparse_metadata_index() {
        // Both halves reserve the same physical tile, but only indices zero and one name a logical half.
        let slice = TmemSlice::new(0, 64).unwrap().with_index(64, 2).unwrap();
        sparse_product(slice, Some(1)).verify().unwrap();
        assert!(matches!(
            sparse_product(slice, Some(2)).verify(),
            Err(KernelInitializationError::InvalidExtension { message, .. })
                if message == "kernel reference slice index 2 is outside 0..2",
        ));
    }

    #[test]
    fn test_kernel_compilation_error_from() {
        assert!(matches!(
            KernelCompilationError::from(Error::Unsupported { operation: "dot", reason: "precision".into() }),
            KernelCompilationError::Unsupported { owner, operation: "dot", requested, capability, .. }
                if owner == "ryft_mosaic::kernels::gpu"
                    && requested == "precision"
                    && capability == "Mosaic GPU lowering",
        ));
        assert!(matches!(
            KernelCompilationError::from(Error::from(SynchronizationError::CopyAlignment)),
            KernelCompilationError::Compiler(Error::Synchronization(SynchronizationError::CopyAlignment)),
        ));
    }

    #[cfg(feature = "xla")]
    #[test]
    #[ignore = "requires a CUDA GPU and PJRT_PLUGIN_CUDA_13_LIB"]
    fn test_compiler_compile_gpu() {
        /// Adds tiles of 256 elements, of which the last one can be partial.
        #[kernel(crate = "ryft_kernels", extension = GpuOperation, requires = left.shape()[0] == right.shape()[0])]
        fn tiled_sum(
            #[input(data_type = F32, rank = 1)] left: &Array,
            #[input(data_type = F32, rank = 1)] right: &Array,
            #[output(data_type = F32, shape = [left.shape()[0]], tile = [256], boundary = masked)] output: &mut Array,
        ) {
            let [block] = output.tile_index();
            let left_tiles = left.tiles([256]).pad(0.0);
            let right_tiles = right.tiles([256]).pad(0.0);
            output.store(left_tiles.load([block]) + right_tiles.load([block]));
        }

        /// Accumulates tiled products in a loop with partial tiles on every axis.
        #[kernel(crate = "ryft_kernels", extension = GpuOperation, requires = left.shape()[1] == right.shape()[0])]
        fn product(
            #[input(data_type = F32, rank = 2)] left: &Array,
            #[input(data_type = F32, rank = 2)] right: &Array,
            #[output(
                data_type = F32,
                shape = [left.shape()[0], right.shape()[1]],
                tile = [32, 32],
                boundary = masked,
            )]
            output: &mut Array,
        ) {
            let [row, column] = output.tile_index();
            let left_tiles = left.tiles([32, 32]).pad(0.0);
            let right_tiles = right.tiles([32, 32]).pad(0.0);
            let mut accumulator = zeros::<f32>([32, 32]);
            for depth in 0..left.shape()[1].div_ceil(32) {
                accumulator += left_tiles.load([row, depth]).dot(right_tiles.load([depth, column]));
            }
            output.store(accumulator);
        }

        /// Every program sums its own block and adds the result to `total` atomically.
        #[kernel(crate = "ryft_kernels", extension = GpuOperation, grid(i = input.shape()[0].div_ceil(128)))]
        fn atomic_sum(
            #[input(data_type = F32, rank = 1, block = [128], index = [i])] input: &Array,
            #[inout(data_type = F32, rank = 0)] total: &mut Array,
        ) {
            total.atomic_accumulate(input.load().sum([0]));
        }

        /// Copies the input into aligned scratch storage asynchronously and sums the copy.
        #[kernel(crate = "ryft_kernels", extension = GpuOperation)]
        fn copied_sum(
            #[input(data_type = F32, rank = 1)] input: &Array,
            #[output(data_type = F32, shape = [])] output: &mut Array,
        ) {
            let staging = scratch_aligned::<f32>([input.shape()[0]], 16);
            input.copy_to(staging).wait();
            output.store(staging.load().sum([0]));
        }

        /// Computes scaled dot-product attention with a stable softmax.
        #[kernel(crate = "ryft_kernels", extension = GpuOperation)]
        fn attention(
            #[input(data_type = F32, rank = 2)] query: &Array,
            #[input(data_type = F32, rank = 2)] key: &Array,
            #[input(data_type = F32, rank = 2)] value: &Array,
            #[output(data_type = F32, shape = [query.shape()[0], value.shape()[1]])] output: &mut Array,
        ) {
            let scores = query.load().dot(key.load()) * 0.25f32;
            let exponentials = (scores - scores.reduce_max_keep_dims([1])).exp();
            output.store((exponentials / exponentials.sum_keep_dims([1])).dot(value.load()));
        }

        let session = gpu_session();
        let check = |definition: &KernelDefinition<GpuOperation>, inputs: &[Array], tolerance| {
            let binding = gpu_binding(&session, Options::default(), KernelSchedule::default());
            check_gpu_kernel(&session, definition, binding, inputs, tolerance);
        };
        let vector = |extent: usize, period: usize| {
            Array::vector((0..extent).map(|index| ((index * 17) % period) as f32 - 5.0).collect()).unwrap()
        };

        // The extents surround the warp and tile boundaries.
        for extent in [1, 31, 32, 33, 255, 256, 257, 1003] {
            let inputs = [vector(extent, 37), vector(extent, 29)];
            check(&tiled_sum::definition(&inputs[0].r#type(), &inputs[1].r#type()).unwrap(), &inputs, 0.0);
        }

        // Batching adds a leading axis to every parameter.
        let r#type = ArrayType::new_static(DataType::F32, [1003]);
        let batched = tiled_sum::definition(&r#type, &r#type).unwrap();
        let batched = batched.batched(2, &[Some(0), Some(0), Some(0)], 1024).unwrap();
        check(&batched, &[37, 29].map(|period| vector(2006, period).reshape([2, 1003]).unwrap()), 0.0);

        // The second pair of inputs gives a product that `TF32` operands would round to one.
        for inputs in [
            [vector(33 * 35, 7).reshape([33, 35]).unwrap(), vector(35 * 34, 11).reshape([35, 34]).unwrap()],
            [
                Array::matrix(33, 1, vec![1.0f32 + 1.0 / 4096.0; 33]).unwrap(),
                Array::matrix(1, 34, vec![1.0f32 + 1.0 / 8192.0; 34]).unwrap(),
            ],
        ] {
            check(&product::definition(&inputs[0].r#type(), &inputs[1].r#type()).unwrap(), &inputs, 0.0);
        }

        // Start from a non-zero total, so overwriting it is observable. Repeat the additions under contention.
        let total = Array::scalar(10.0f32).unwrap();
        for programs in [3, 29, 29, 29] {
            let input = vector(128 * programs, 13);
            let definition = atomic_sum::definition(&input.r#type(), &total.r#type()).unwrap();
            check(&definition, &[input, total.clone()], 0.0);
        }

        let input = vector(257, 13);
        check(&copied_sum::definition(&input.r#type()).unwrap(), &[input], 0.0);

        let inputs = attention_inputs(DataType::F32, 8, 8);
        let [query, key, value] = inputs.each_ref().map(|input| input.r#type());
        check(&attention::definition(&query, &key, &value).unwrap(), &inputs, 2e-6);
    }

    #[cfg(feature = "xla")]
    #[test]
    #[ignore = "requires a GPU with compute capability 9.0 or newer and PJRT_PLUGIN_CUDA_13_LIB"]
    fn test_compiler_compile_cluster_gpu() {
        /// Each program increments its tile twice, so the second load must see the first store.
        #[kernel(crate = "ryft_kernels", extension = GpuOperation, grid(i = values.shape()[0].div_ceil(128)))]
        fn increment(#[inout(data_type = F32, rank = 1, block = [128], index = [i])] values: &mut Array) {
            values.store(values.load() + 1.0f32);
            values.store(values.load() + 1.0f32);
        }

        let session = gpu_session();
        for (programs, blocks) in [(1, 1), (1, 2), (4, 2)] {
            let launch = Launch::new(32).unwrap().with_blocks_per_cluster(blocks).unwrap();
            let options = Options::default().with_launch(launch);
            let values = Array::vector((0..128 * programs).map(|index| index as f32 - 64.0).collect()).unwrap();
            let definition = increment::definition(&values.r#type()).unwrap();
            let binding = gpu_binding(&session, options, KernelSchedule::default());
            check_gpu_kernel(&session, &definition, binding, &[values], 0.0);
        }
    }

    #[cfg(feature = "xla")]
    #[test]
    #[ignore = "traps on a CUDA GPU, so run it alone in its process with PJRT_PLUGIN_CUDA_13_LIB"]
    fn test_compiler_compile_failed_assertion_gpu() {
        /// Loads the element of `values` that a runtime index selects.
        #[kernel(crate = "ryft_kernels", extension = GpuOperation)]
        fn select(
            #[input(data_type = F32, rank = 1)] values: &Array,
            #[input(data_type = I32, rank = 0)] index: &Array,
            #[output(data_type = F32, shape = [1])] output: &mut Array,
        ) {
            let tiles = values.tiles([1]).pad(0.0);
            output.store(tiles.load([index.load()]));
        }

        let session = gpu_session();
        let values = Array::vector(vec![3.0f32, 7.0]).unwrap();
        let definition = select::definition(&values.r#type(), &ArrayType::scalar(DataType::I32)).unwrap();
        let binding = gpu_binding(&session, Options::default(), KernelSchedule::default());
        let inputs = [values.clone(), Array::scalar(1i32).unwrap()];
        check_gpu_kernel(&session, &definition, binding.clone(), &inputs, 0.0);

        let inputs = [values, Array::scalar(-1i32).unwrap()];
        assert!(is_trap(&try_run_gpu_kernel(&session, &definition, binding, &inputs).unwrap_err()));
    }
}
