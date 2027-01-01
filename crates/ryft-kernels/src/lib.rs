#![cfg_attr(docsrs, feature(doc_cfg))]
#![doc(
    html_logo_url = "https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-kernels.svg",
    html_favicon_url = "https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-kernels.svg"
)]

//! Portable kernels independent of any backend, which express a computation over blocks of arrays as an ordinary Ryft
//! program that runs once per point of a logical grid.
//!
//! For a step-by-step introduction, read [The Kernel Language][guide-kernel-language] in the [Ryft guide][guide].
//!
//! This crate defines what a kernel means, checks that a kernel is well formed, and interprets kernels on the host. It
//! compiles nothing itself. Compilers (e.g., `ryft-mosaic`, `ryft-triton`, and cuTile in `ryft-cuda`) implement
//! [`KernelCompiler`], and execution integrations (e.g., the `kernels` module of `ryft-xla`) embed the outputs of those
//! compilers into executable programs. Using this crate therefore requires no XLA, CUDA, PJRT, or Python installation.
//! Compiler APIs and extensions specific to a target remain experimental, and this documentation promises neither a
//! stable upstream Application Binary Interface (ABI) nor that every kernel lowers on every target.
//!
//! # Kernels
//!
//! A kernel call is a [`KernelCallOperation`], which consists of a [`Grid`] and a list of [`KernelParameter`]s. Each
//! point of the grid runs one program of the kernel. Each parameter is a full array with a declared
//! [`KernelParameterAccess`] (i.e., read-only, write-only, or read-write) and a [`BlockMapping`], which maps the grid
//! coordinates of a program to the window of that array that the program accesses. The [`BoundaryPolicy`] of a mapping
//! states whether every window must lie within its array or whether windows may extend past it, in which case the
//! program must mask the invalid elements. A call may also take scalar prefetch values, which are rank-0 integer arrays
//! that its mappings receive as dimensions after the grid coordinates. At its outer boundary, a call takes the
//! read-only and read-write arrays followed by the scalar prefetch values, and it returns the write-only and
//! read-write arrays.
//!
//! The body of a kernel is an ordinary Ryft program over [`KernelOperation`], which extends the canonical array,
//! dimension, reference, and control flow operations of `ryft-core` with operations specific to kernels. The body
//! receives one block reference per parameter, the grid coordinates of its program, and the scalar prefetch values, and
//! it returns nothing, because its stores into the block references of the write-only and read-write parameters produce
//! the outputs of the call.
//!
//! # Lifecycle
//!
//! Start with the [`kernel`](ryft_macros::kernel) attribute macro to describe the grid, parameter windows and
//! operations of each program in one function. For direct control over the call and tracing context, construct a
//! [`KernelCallOperation`] and pass it to [`KernelDefinition::trace`] with a closure over the body inputs. Both paths
//! construct a [`KernelDefinition`] after checking the traced body against the declared parameter accesses with
//! [`RegionRefKernelValidationExtension::validate_kernel_body`]. For each portable or masked swap, this check verifies
//! that its only output has the type of the selected view. If the region neither uses nor returns the previous value,
//! the swap can lower to a [`store`](KernelSwapLowering::Store). [`KernelDefinition::verify`] checks that the
//! definition initializes every output completely, accesses only valid windows, and has no conflicting writes. It
//! returns a [`VerifiedKernel`] that borrows the definition. Call [`VerifiedKernel::compile`] with a [`KernelCompiler`]
//! to compile it. Compiler options never rewrite the definition, so different compilers can compile the same verified
//! definition. For host execution, [`KernelDefinition::interpret`] performs the same verification before running the
//! kernel.
//!
//! ```rust
//! # use ryft_core::{Array, ArrayType, DataType};
//! # use ryft_macros::kernel;
//!
//! // This example depends on `ryft-kernels` directly rather than through the `ryft` facade and thus the `crate =`.
//! #[kernel(crate = "ryft_kernels", requires = left.shape()[0] == right.shape()[0])]
//! fn add(
//!     #[input(data_type = F32, rank = 1)]
//!     left: &Array,
//!     #[input(data_type = F32, rank = 1)]
//!     right: &Array,
//!     #[output(data_type = F32, shape = [left.shape()[0]])]
//!     output: &mut Array,
//! ) {
//!     output.store(left.load() + right.load());
//! }
//!
//! let left = Array::vector(vec![1.0f32, 2.0]).unwrap();
//! let right = Array::vector(vec![3.0f32, 5.0]).unwrap();
//! assert_eq!(add(&left, &right), Ok(Array::vector(vec![4.0f32, 7.0]).unwrap()));
//!
//! let vector = ArrayType::new_static(DataType::F32, [2]);
//! let definition = add::definition(&vector, &vector).unwrap();
//! let verified = definition.verify().unwrap();
//! assert_eq!(verified.definition().semantic_key().unwrap(), definition.semantic_key().unwrap());
//! ```
//!
//! By default, the [`kernel`](ryft_macros::kernel) macro replaces the annotated function with a callable of the same
//! name and a module with `definition`, `specialize` and `prepare`. The callable accepts any [`KernelCall`] type. It
//! interprets concrete host [`Array`](ryft_core::Array)s through [`KernelDefinition::interpret`] with
//! [`DEFAULT_KERNEL_VERIFICATION_MAXIMUM_PROGRAMS`] as its qualification bound, and it binds or executes the call
//! together with its body in any [`KernelCallContext`] (e.g., values traced over [`KernelOperation`] or arrays and
//! tracers in `ryft-xla`, where the compilation options of the XLA session select the kernel compiler). Use
//! [`KernelCallContext::call_projected_kernel`] to stage a zero-input kernel in an explicit context. The `definition`
//! function takes the logical types of the inputs, checks them against the input annotations and the `requires`
//! constraint, and returns the inspectable [`KernelDefinition`] that the body traces into.
//!
//! A kernel with [peer bindings](peers) generates only a definition module. Its `definition` function takes the types
//! of the local inputs and returns a [`PeerKernel`]. All devices run the same body. Use `#[input(gather = local)]` to
//! read the inputs in rank order and receive the combined array as the first output on each device. By default, a
//! gather copies each remote input before the first program that needs it. Independent local work can overlap the copy.
//! The group defaults to two devices. Set `ranks` on the gathered input to use up to eight devices.
//!
//! Use `#[input(sum = local, ranks = 4)]` to read the elementwise sum across four devices. Each load includes the local
//! contribution and wraps modulo 2³² for both `I32` and `U32`. The sum has the same shape as `local`. It must be the
//! only peer binding and adds no output to the kernel.
//!
//! Use `#[output(multicast, ranks = 4, ...)]` to write one shard of an [output](PeerKernel::multicast_output) received
//! by all four devices. The declared shape describes one shard. Every device gets all the rows in rank order after all
//! devices finish. A multicast output must be the only peer binding.
//!
//! A pair of devices can also use `#[input(peer = local)]` to read the other device's `local` array directly. Add
//! `chunk_elements` to one or more peer inputs or to a single gather to request [bounded staging](PeerStaging) during
//! execution. The program reads the copies only when all of its staged windows are ready. An `#[output(peer, ...)]`
//! reference writes a complete output for the other device in a pair. The macro body can only write this array.
//! [`PeerKernel::verify_protocol`] checks that [signals](PeerSignal) and [waits](PeerStep::Wait) order conflicting
//! [transfers](PeerTransfer) and make incoming outputs visible before each rank reads its results. Use
//! [`PeerProtocol::interpret`] to evaluate the verified steps on the host. The body of a compiler-specific kernel can
//! also pause at [exchange points](PeerKernel::exchange_points) while the protocol exchanges values. A single exchange
//! can publish and receive the same [peer output](PeerBinding::Output). The body then reads the local array that the
//! preceding rank wrote.
//!
//! The `prepare` function takes the same arguments as the ordinary callable. It returns the definition, the owned
//! inputs in binding order and a function for checking and packing the outputs. This allows a caller to choose how to
//! execute a definition while retaining its signature checks.
//!
//! To reuse an executable, call `specialize` once with the placed input types in declaration order. Keep the
//! returned binder with the executable. Its `bind` method accepts fresh values without tracing the kernel again. It
//! checks the exact input types and returns the inputs in binding order and a new output checker for each call. A
//! [`KernelContract`] describes a versioned computation, its [`KernelEnvironment`], placed input and output types,
//! permitted updates and required [`KernelNumerics`]. A [`KernelCatalog`] matches the full contract and selects a
//! warmed implementation for the current occupancy, weight generation, scratch budget and replay mode. See
//! [`contracts`] for selection, cancellation and retirement.
//!
//! Use `#[kernel(batch(...))]` to declare read-only inputs that travel together. The binder's [`KernelInputBatch`]
//! packs dense host arrays into one byte vector. Unpack that vector in the staged program to recover the typed
//! inputs. Use [`KernelPagePool`] to bind independently versioned pages before them. Read shared pages
//! directly and return private replacement pages as outputs. The caller can publish them together after completion or
//! reject the entire update.
//!
//! To reuse host storage, pass an exact byte slice to `binder.pack_into` or provide [`KernelInputBuffers`] to
//! `binder.try_pack`. The latter returns a shared packet that the transport can retain until its upload completes. When
//! all buffers are busy it returns `Ok(None)`. Queue work such as asynchronous readback with [`KernelSubmission::then`]
//! or [`KernelPageSubmission::then`]. The resulting submission keeps the program and any page reservations alive until
//! every stage completes. Use [`KernelReadback`] to recover a reusable destination from a single-use transfer event.
//! [`KernelReadbackBuffers`] bounds the number of simultaneous destinations.
//!
//! To overlap work across independent requests, pass a [`KernelPipeline`] to `binder.try_submit` and give each request
//! a key. The pipeline limits outstanding submissions and upload buffers. Collect results by key, since independent
//! requests can finish out of order. Use a shared [`KernelPagePool`] for conflicting page accesses. For concurrent host
//! submission, use [`KernelPipeline::dispatcher`] with `binder.try_dispatch`. See the [pipeline example](pipeline) for
//! a complete scoped call.
//!
//! To submit several compatible requests together, use a [group](KernelInputBatch::group) and a program specialized for
//! that many requests. [Submit the group](KernelPagePool::submit_group) with one set of page accesses per request and a
//! shared packet. A [single wait](KernelPageSubmission::await_group) returns independent updates, so the caller can
//! publish one result even if another request was canceled.
//!
//! A [`composite`](ryft_core::composite) can supply derivative or batching rules for the ordinary callable.
//! To bind a [`KernelDefinition`] directly, use [`KernelCallContext::call_kernel`] or, for projected arrays,
//! [`KernelCallContext::call_projected_kernel`]. Both support any extension family the context can represent.
//!
//! Forward mode, linearization and reverse mode derive new kernels automatically for eligible portable calls with
//! separate inputs and outputs, both in programs over [`KernelOperation`] and in those of `ryft-xla`. The
//! [`differentiation`] module describes these kernels. Supply an explicit derivative for a kernel that updates an input
//! in place. [`composite`](ryft_core::composite) attaches one in both kinds of programs. In programs of `ryft-xla`, the
//! `ryft_xla::KernelStagingContext` functions `stage_kernel_with_jvp`, `stage_kernel_with_vjp`,
//! `stage_kernel_with_rules`, and `stage_kernel_with_fallback` attach explicit derivative rules
//! or a pure fallback program.
//!
//! This crate does not re-export the `#[kernel]` macro, which is `ryft_macros::kernel` and is also available as
//! `ryft::kernel` through the facade. The code that it generates names this crate through the `ryft` facade path
//! `::ryft::kernels` by default, so `#[ryft::kernel]` needs no arguments. Crates that depend on `ryft-kernels`
//! directly, as the example above does, pass `crate = "ryft_kernels"`, and other paths are passed the same way, as in
//! `#[ryft_macros::kernel(crate = "kernels_alias")]` for a renamed dependency. The macro cannot infer this path because
//! a procedural attribute cannot see the paths through which its caller reaches other crates. The override always names
//! this kernel namespace and never `ryft-core`, because generated code reaches core items through a hidden macro
//! support re-export of this crate.
//!
//! # Authoring
//!
//! The macro admits a deliberate subset of Rust, so an expression that Rust accepts outside a kernel is not
//! automatically admitted inside one. Parameter annotations declare `#[input(...)]` (i.e., read-only `&Array`),
//! `#[output(...)]` (i.e., write-only `&mut Array`), `#[inout(...)]` (i.e., read-write `&mut Array`), and
//! `#[prefetch(...)]` (i.e., rank-0 integer `&Array` prefetched into mappings and the body), and a kernel with several
//! `output` or `inout` parameters returns their values as a tuple in declaration order. Annotations support every
//! scalar and complex [`DataType`](ryft_core::DataType) (e.g., `BF16`, `F16`, and `F8E4M3FN`), named integer constants,
//! and shape arithmetic. In a tiled kernel, the statement `let [row, column] = output.tile_index();` outside loops and
//! conditions binds the coordinates of the current tile. A tile view is declared as a `let` initializer such as
//! `let tiles = input.tiles([width]).pad(0.0);` and loaded with `tiles.load([index])`, where the index counts tiles.
//! Such a load stages a [`TileLoadOperation`] whose elements outside the input take the padding value. Without `pad`,
//! every index must select a complete tile, and an index that may not do so is checked at runtime. For a writable view,
//! `let tiles = state.tiles([width]);` and `tiles.store([index], value);` stage a [`TileStoreOperation`] that clips the
//! tile at the edge. Use `tiles.atomic_accumulate([index], value);` to add each valid element atomically. When the
//! kernel only adds contributions to an `F32` parameter, use `tiles.reduce_sum([index], value);` or its alias
//! `tiles.sum([index], value);` to allow the compiler to defer additions until kernel completion.
//!
//! To operate on a subarray, compose `slice`, `index` and `dynamic_index` before selecting tiles. Dynamic stores can
//! update an initialized `inout` array but cannot establish output coverage. `output.store(value)` writes the window
//! of the current program. Use `window_mask()` on a reference or view to identify its valid elements. The functions
//! `load_where`, `store_where`, `swap_where` and `atomic_accumulate_where` take explicit masks. Allocate local storage
//! with `scratch` or `scratch_aligned`. To copy between views, write
//! `let token = input.slice([0..2]).copy_to(buffer.slice([2..4]));` and call `token.wait();` in the same region before
//! accessing the destination or modifying the source. The [initialization analysis](initialization) tracks the selected
//! storage through aliases. A compiler can impose further restrictions on copies.
//!
//! `left.dot(right)` uses [`Dot`](ryft_core::Dot) with
//! [`DotDimensionNumbers::matmul`](ryft_core::DotDimensionNumbers::matmul). It contracts axis 1 of `left` with axis 0
//! of `right`, preserving all other axes in input order. For example, `[M, K, B] × [K, N]` produces `[M, B, N]`. Use
//! `left.dot::<T>(right)` to specify the accumulation and output element type (e.g., `f32` for `bf16` inputs). For a
//! batch of matrix products, `left.dot(right, contracting = ([2], [1]), batch = ([0], [0]))` maps
//! `[B, M, K] × [B, K, N]` to `[B, M, N]`. The optional `precision` argument selects a
//! [`DotPrecision`](ryft_core::DotPrecision) independently of the output type, as in
//! [`Dot::dot_with_configuration`](ryft_core::Dot::dot_with_configuration).
//!
//! For `bf16` inputs and default precision, `left.dot::<f32>(right, cotangent = bf16)`
//! [rounds the output cotangent](ryft_core::DotOperation::with_cotangent_type) before each adjoint product.
//! Both products accumulate in `f32`. This approximation affects only reverse mode.
//!
//! For a portable block-scaled product, use `left.scaled_dot(right, left_scales, right_scales)`. The macro pairs
//! each element tile with its scales in a [`BlockQuantizedValue`](ryft_core::BlockQuantizedValue) and calls
//! [`ScaledDot::scaled_dot`](ryft_core::ScaledDot::scaled_dot). For `[M, K] × [K, N]`, scale tiles of shape
//! `[M, L]` and `[R, N]` specify block sizes `K / L` and `K / R`. Both must be integers of at least two. By default,
//! the product batches all leading axes and accumulates in `F32`. [`ScaledDotOperation`](ryft_core::ScaledDotOperation)
//! converts the elements and expanded scales to `BF16` before multiplying them, even with `F32` accumulation. As with
//! `dot`, use `scaled_dot::<T>` to specify the accumulation and output element type and `contracting` and `batch` to
//! specify the axis pairs.
//!
//! `zeros`, `ones`, `full`, `iota`, reductions (e.g., `sum`, `reduce_max`, and `*_keep_dims` variants), and shape
//! operations (e.g., `reshape`, `transpose`, `broadcast`, `concatenate`, and `reverse`) stage canonical array
//! operations. Axis lists can include `usize` const parameters. Bounded `for` loops and `if` statements and expressions
//! stage canonical control flow. Each region takes the bindings it needs, including those used by nested regions and
//! view selections. A branch forwards the previous value of any updated local it leaves untouched. The macro rejects
//! unsupported syntax at the offending tokens. Some other mistakes (e.g., a `tile_index` pattern whose binding count
//! differs from the rank of the grid) are reported when the definition is built.
//!
//! To select a branch while tracing, use `#[specialize]` on an `if` statement or on a `let` binding initialized by an
//! `if` expression. To emit one sequence of operations per iteration, use `#[unroll]` on a bounded `for` loop. Both
//! forms take static metadata such as argument extents, const parameters and enclosing unrolled indices. Only the
//! selected branch and the entered iterations run their helpers. The definition shares a limit of 1,024 unrolled
//! iterations across loops, regions and inline helpers.
//!
//! ## Specializing a Kernel
//!
//! A kernel can specialize on a Rust [`ArrayElement`](ryft_core::ArrayElement) type and a constant tile width. Supply
//! both arguments to the callable and to `definition`. The callable takes one additional type argument for the
//! [`KernelCall`] value, inferred here with `_`. With 5 elements and a tile width of 2, the last of the 3 programs
//! loads one padding element from each input and publishes only the first element of its output tile.
//!
//! ```rust
//! # use std::num::NonZeroUsize;
//! # use ryft_core::{Array, ArrayElement, ArrayType, DataType, Dimension};
//! # use ryft_kernels::KernelSchedule;
//! # use ryft_macros::kernel;
//!
//! // This example depends on `ryft-kernels` directly rather than through the `ryft` facade and thus the `crate =`.
//! #[kernel(crate = "ryft_kernels", requires = left.shape()[0] == right.shape()[0])]
//! fn tiled_add<T: ArrayElement, const WIDTH: usize>(
//!     #[input(data_type = T, rank = 1)]
//!     left: &Array,
//!     #[input(data_type = T, rank = 1)]
//!     right: &Array,
//!     #[output(data_type = T, shape = [left.shape()[0]], tile = [WIDTH], boundary = masked)]
//!     output: &mut Array,
//! ) {
//!     let [block] = output.tile_index();
//!     let left_tiles = left.tiles([WIDTH]).pad(0);
//!     let right_tiles = right.tiles([WIDTH]).pad(0);
//!     output.store(left_tiles.load([block]) + right_tiles.load([block]));
//! }
//!
//! const fn schedule(stages: NonZeroUsize) -> KernelSchedule {
//!     KernelSchedule::new().with_pipeline_stages(stages).with_maximum_scratch_bytes(4096)
//! }
//!
//! # fn main() {
//! let left = Array::vector(vec![1.0f32, 2.0, 3.0, 4.0, 5.0]).unwrap();
//! let right = Array::vector(vec![10.0f32, 20.0, 30.0, 40.0, 50.0]).unwrap();
//! let expected = Array::vector(vec![11.0f32, 22.0, 33.0, 44.0, 55.0]).unwrap();
//! assert_eq!(tiled_add::<f32, 2, _>(&left, &right), Ok(expected));
//!
//! let vector = ArrayType::new_static(DataType::F32, [5]);
//! let definition = tiled_add::definition::<f32, 2>(&vector, &vector).unwrap();
//! assert_eq!(definition.operation().grid().axes()[0].extent(), &Dimension::Static(3));
//!
//! let wider = tiled_add::definition::<f32, 4>(&vector, &vector).unwrap();
//! assert_eq!(wider.operation().grid().axes()[0].extent(), &Dimension::Static(2));
//! assert_ne!(definition.semantic_key().unwrap(), wider.semantic_key().unwrap());
//!
//! const ONE_STAGE: KernelSchedule = schedule(NonZeroUsize::new(1).unwrap());
//! const EIGHT_STAGES: KernelSchedule = schedule(NonZeroUsize::new(8).unwrap());
//! assert_ne!(ONE_STAGE, EIGHT_STAGES);
//! # }
//! ```
//!
//! Both [schedules](KernelSchedule) allow up to 4,096 bytes of scratch and request different pipeline stage counts.
//! Pass either to [`VerifiedKernel::compile`] for the same definition. A compiler can require shared memory even
//! without an explicit `scratch` allocation. Changing the schedule leaves the semantic key unchanged. The compiler's
//! [configuration key](KernelCompilerConfiguration::configuration_key) identifies the configuration for artifact reuse.
//! For this addition, Mosaic GPU ignores the stage count and returns the same
//! [code generation key](KernelCompilerConfiguration::code_generation_key) for both schedules. Passing that key to each
//! report's [`tuning_key`](KernelCompilerReport::tuning_key) gives the same identity, so one measurement suffices.
//! Changing `WIDTH` above changes the grid and the semantic key.
//!
//! ## Declaring a Grid
//!
//! A `grid(...)` argument declares the grid explicitly. An ordinary axis is parallel by default. For example,
//! `grid(row = grouped(6, 3), column = 4)` places three neighboring rows of a column next to each other in the physical
//! grid. For each coordinate `[group, column, offset]` in the parallel grid of shape `[2, 4, 3]`, the mappings and the
//! body use `row = group * 3 + offset`. Grouping requires an exact division of the static extent by a positive group
//! size. A group size of one preserves the ordinary grid.
//!
//! Use `sequential(extent)` to run programs in order or `cyclic(workers, rounds)` to distribute independent tasks
//! over parallel workers in sequential rounds. Each parameter declares its window with `block` and either `index`,
//! whose entries are block indices over the grid axes, or `start`, whose entries are element starts, and optionally
//! with `boundary = masked`. Inside the body, the axis names are the grid coordinates of the current program. The
//! programs along a sequential axis run in order and may carry a write-only output window from one step to the next, so
//! a body that initializes its window when the coordinate of that axis is zero (e.g., `if k == 0`) and accumulates into
//! it at every step computes a sequentially carried reduction. A masked window is loaded with `load_or(fill)`, which
//! fills its padding elements, and `accumulate` publishes only its valid elements. The following kernel multiplies a 3
//! by 3 matrix with a 3 by 2 matrix in blocks of 2 by 2 elements, so both the output blocks and the blocks of the
//! contraction axis are partial at the edges.
//!
//! ```rust
//! # use ryft_core::{Array, ArrayType, DataType};
//! # use ryft_kernels::GridExecution;
//! # use ryft_macros::kernel;
//!
//! // This example depends on `ryft-kernels` directly rather than through the `ryft` facade and thus the `crate =`.
//! #[kernel(
//!     crate = "ryft_kernels",
//!     grid(
//!         i = left.shape()[0].div_ceil(2),
//!         j = right.shape()[1].div_ceil(2),
//!         k = sequential(left.shape()[1].div_ceil(2)),
//!     ),
//!     requires = left.shape()[1] == right.shape()[0],
//! )]
//! fn matmul(
//!     #[input(data_type = F32, rank = 2, block = [2, 2], index = [i, k], boundary = masked)] left: &Array,
//!     #[input(data_type = F32, rank = 2, block = [2, 2], index = [k, j], boundary = masked)] right: &Array,
//!     #[output(
//!         data_type = F32,
//!         shape = [left.shape()[0], right.shape()[1]],
//!         block = [2, 2],
//!         index = [i, j],
//!         boundary = masked,
//!     )]
//!     output: &mut Array,
//! ) {
//!     if k == 0 {
//!         output.store(zeros::<f32>([2, 2]));
//!     }
//!     output.accumulate(left.load_or(0.0).dot(right.load_or(0.0)));
//! }
//!
//! let left = Array::matrix(3, 3, vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]).unwrap();
//! let right = Array::matrix(3, 2, vec![1.0f32, 0.0, 0.0, 1.0, 1.0, 1.0]).unwrap();
//! assert_eq!(matmul(&left, &right), Ok(Array::matrix(3, 2, vec![4.0f32, 5.0, 10.0, 11.0, 16.0, 17.0]).unwrap()));
//!
//! let definition = matmul::definition(
//!     &ArrayType::new_static(DataType::F32, [3, 3]),
//!     &ArrayType::new_static(DataType::F32, [3, 2]),
//! )
//! .unwrap();
//!
//! let executions = definition.operation().grid().axes().iter().map(|axis| axis.execution()).collect::<Vec<_>>();
//! assert_eq!(executions, [GridExecution::Parallel, GridExecution::Parallel, GridExecution::Sequential]);
//! ```
//!
//! ## Specializing a Grid After Tracing
//!
//! A symbolic extent lets one definition cover different numbers of blocks over the same arrays. For example, the
//! following kernel doubles a prefix of a vector and retains the other elements. Its `inout` parameter supplies those
//! original values. The [`DimensionVariable`](ryft_core::DimensionVariable) admits extents from 0 through 4 because its
//! upper bound is exclusive. The `double` helper contributes an addition to the body at trace time.
//!
//! ```rust
//! # use ryft_core::{Array, DimensionBounds, DimensionVariable, Typed};
//! # use ryft_macros::kernel;
//!
//! #[kernel(inline, crate = "ryft_kernels")]
//! fn double(values: &Array) -> Array {
//!     values + values
//! }
//!
//! #[kernel(crate = "ryft_kernels", grid(i = symbolic(count)))]
//! fn double_prefix(
//!     #[inout(data_type = F32, rank = 1, block = [1], index = [i])]
//!     values: &mut Array,
//! ) {
//!     values.store(double(values.load()));
//! }
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let input = Array::vector(vec![1.0f32, 2.0, 3.0, 4.0])?;
//! let count = DimensionVariable::new("count", DimensionBounds::non_negative(Some(5))?);
//! let definition = double_prefix::definition(&input.r#type(), &count)?;
//! let prefix = definition.specialize_grid(&[2])?;
//! assert_eq!(prefix.interpret(vec![input], 4)?, [Array::vector(vec![2.0f32, 4.0, 3.0, 4.0])?]);
//! # Ok(())
//! # }
//! ```
//!
//! A symbolic grid generates only the definition module. Pass one variable per distinct symbolic name in order of first
//! use. [`KernelDefinition::specialize_grid`] takes one concrete extent per axis, including repeated or fixed axes.
//! It checks bounds and shared extents without retracing. Use [`KernelDefinition::specialize_prefetch`] to bind any
//! prefetched values before verification or compilation. The [host interpreter](KernelDefinition::interpret) binds
//! them from the trailing inputs of each call.
//!
//! ## Reusing Rust Functions
//!
//! A kernel can call a Rust function on staged arrays and dimensions, passing each value as a borrowed
//! [`ProjectedValue`](ryft_core::ProjectedValue). A helper can return one value or a flat tuple of values and propagate
//! [`ProgramError`](ryft_core::ProgramError)s. A helper used as a statement can return unit, an array or a dimension
//! inside the `Result`. The macro checks even discarded values against the current trace.
//!
//! Use generic capability bounds to call the same helper inside and outside a loop or condition. The Rust code runs
//! while tracing, including in both branches of a staged condition. The operations it stages run when the corresponding
//! branch executes.
//!
//! Use `#[kernel(inline)]` to express a helper in kernel syntax, as in `double` above. Declare its inputs as `&Array`
//! or `&Dimension` and its outputs as `Array`, `Dimension` or a flat tuple of either kind. The helper shares the
//! caller's staging context and operation family. Calling another kernel would stage a separate launch, which
//! verification rejects inside a kernel.
//!
//! Both kinds of helpers can compute a tile index. Use a returned dimension directly as an index, or write
//! `let tile: Dimension = helper(group);` to use it in dimension arithmetic. The macro needs the annotation because it
//! cannot inspect the helper's return type.
//!
//! To let a helper read or write a view, pass it by reference. Here `mean` receives a row selected at runtime through
//! [`KernelRead`], a scalar destination through [`KernelWrite`], and an array containing the row length.
//! `scalar::<f32>` converts the static length into the rank-0 array used in the division. An index of `-1` selects the
//! final row.
//!
//! ```rust
//! # use ryft_core::{Array, Div, ProgramError, Reduce, ReductionKind};
//! # use ryft_kernels::{KernelRead, KernelWrite};
//! # use ryft_macros::kernel;
//!
//! fn mean<V: Div + Reduce>(
//!     row: &impl KernelRead<V>,
//!     result: &mut impl KernelWrite<V>,
//!     length: &V,
//! ) -> Result<(), ProgramError> {
//!     let total = row.load()?.reduce(&[0], ReductionKind::Sum)?;
//!     result.store(&total.div(length)?)
//! }
//!
//! #[kernel(crate = "ryft_kernels", requires = matrix.shape()[1] > 0)]
//! fn row_mean(
//!     #[input(data_type = F32, rank = 2)]
//!     matrix: &Array,
//!     #[input(data_type = I32, rank = 0)]
//!     index: &Array,
//!     #[output(data_type = F32, shape = [])]
//!     result: &mut Array,
//! ) {
//!     let row = matrix.dynamic_index(0, index.load());
//!     mean(&row, &mut result, scalar::<f32>(matrix.shape()[1]));
//! }
//!
//! # fn main() -> Result<(), ProgramError> {
//! let matrix = Array::matrix(2, 2, vec![1.0f32, 2.0, 3.0, 5.0])?;
//! assert_eq!(row_mean(&matrix, &Array::scalar(-1i32)?)?, Array::scalar(4.0f32)?);
//! # Ok(())
//! # }
//! ```
//!
//! A helper borrows the selected view for the duration of the call. If it takes two views of the same storage and at
//! least one borrow is mutable, the views must be statically disjoint. The verifier still checks the staged accesses
//! for initialization, outstanding copies and conflicts between programs.
//!
//! ## Explicit Tracing and Extensions
//!
//! [`KernelDefinition::trace`] gives explicit control over the [`Grid`], the [`KernelParameter`]s, and their
//! [`BlockMapping`]s, and [`KernelContextExtension`] stages the same operations that the macro uses.
//! [`KernelCallOperation::from_windows`] constructs a call from a grid and one [`ParameterWindow`] per parameter. It
//! builds the mapping programs from block indices or element starts expressed as [`MappingExpression`]s over the grid
//! coordinates and scalar prefetch values. For read-only inputs and a single tiled output,
//! [`KernelCallOperation::from_tiled_output`] derives a parallel grid from the output shape and tile shape. Each grid
//! point can read the full input arrays and writes one output tile.
//!
//! Within a body, [`WindowMaskOperation`] identifies the valid elements of a window. A [`MaskedStoreOperation`] under
//! that mask initializes a masked output window completely. The [`indexing`] and [`memory`] modules also provide
//! dynamically positioned tile loads and stores, scratch storage, masked loads, swaps, atomic updates, and asynchronous
//! copies. The tile and memory functions of [`KernelContextExtension`] accept both root references and
//! [`ReferenceView`](ryft_core::ReferenceView)s. [`KernelReferenceTarget::slice_ranges`] selects a static subwindow
//! of either.
//!
//! A compiler can use [`VerifiedKernel::private_scratch`] to identify whole scratch allocations whose values can stay
//! local to one program. It must still check target support, alignment and the scratch budget. For repeated lookups
//! in a loop body, [`VerifiedKernel::producers`] indexes instructions by output and identifies direct additions to
//! loop carries. Include [`KERNEL_ANALYSIS_SHA256`] in the compiler's configuration key when relying on these or other
//! shared kernel analyses, such as [`VerifiedKernel::counted_loop`] and the [block mapping proofs](BlockMapping).
//!
//! A [`KernelExtension`] adds target-specific operations whose semantics a compiler owns. The family `E` in
//! [`KernelOperation<E>`](KernelOperation) must implement this trait and defaults to [`NoKernelExtension`]. An inline
//! helper infers the caller's family unless `#[kernel(inline, extension = E)]` fixes it. Use `#[kernel(extension = E)]`
//! on a kernel to generate only the definition module. A helper can then bind a [`KernelOperation::Extension`] in the
//! trace. Verify the resulting [`KernelDefinition`] and compile it with a compatible compiler. For `ryft-xla`, use
//! [`KernelCallContext::call_kernel`] and select the compiler with `KernelCompilerBinding::new_with_extensions`. The
//! ordinary [`KernelCall`] interface uses the portable family. Asynchronous producers, commits, and waits declare a
//! [`KernelExtensionCompletionProtocol`] in their [`KernelExtensionMemorySemantics`]. For example,
//! `ryft_mosaic::kernels::gpu::tmem_matmul` allocates tensor memory, waits for multiplication to complete and releases
//! the allocation before returning a staged array. Use explicit tracing for custom protocols that span several
//! computations. An extension can use [`KernelExtension::reference_slice`] to access part of a local allocation
//! at a fixed offset or at one of a bounded set of offsets. The slices share the allocation's lifetime.
//!
//! # Qualification and Execution Bounds
//!
//! [`KernelDefinition::verify`] and host interpretation both check the body and launch through
//! [`RegionRefKernelInitializationExtension::validate_kernel_initialization`]. The default verification budget is
//! [`DEFAULT_KERNEL_VERIFICATION_MAXIMUM_PROGRAMS`]. Use [`KernelDefinition::verify_with_limit`] to set a different
//! `maximum_programs` for one verification. It limits grid enumeration and the number of carry axis cases, and is
//! independent of kernel identity.
//!
//! After prefetch specialization, a parameter qualifies at any budget if [`BlockMapping::tiling_axes`] recognizes its
//! mapping and each grid coordinate supplies at most one block axis. [`BlockMapping::has_mixed_radix_tiling`] also
//! qualifies disjoint blocks indexed by multiple coordinates, such as `worker + workers * step`. A read-only or
//! read-write parameter qualifies when its starts are each affine in at most one input (i.e., built from `Constant`,
//! `Add`, and `Mul` without dead instructions) and its non-atomic mutations leave at most one varying grid axis
//! unseparated, which must then be sequential. For example, diagonal element starts `(i, i)` yield
//! `Some(vec![Some(0), Some(0)])`. That mapping qualifies without enumeration on a read-only input at every budget,
//! whereas it requires enumeration on a write-only output because both block axes use coordinate `i`. When any
//! parameter requires enumeration, exceeding `maximum_programs` raises
//! [`KernelInitializationError::QualificationLimit`]. When every parameter qualifies without enumeration, the grid may
//! exceed `maximum_programs`. The body is also analyzed once for every combination of a first and a later case of the
//! sequential grid axes that carry a window (refer to [`initialization`]), and a launch with more than one such case
//! and more cases than `maximum_programs` raises the same error, whatever the size of its grid.
//!
//! Execution has separate bounds. [`KernelDefinition::interpret`], which the [`kernel`](ryft_macros::kernel) callable
//! uses for host arrays and which ordinary [`Program::interpret`](ryft_core::Program::interpret) of a
//! [`KernelCallOperation`] uses with [`DEFAULT_KERNEL_VERIFICATION_MAXIMUM_PROGRAMS`], replays every grid point without
//! a step limit, because kernel bodies admit only bounded loops. [`KernelDefinition::interpret_with_options`] and
//! [`KernelDefinition::interpret_with_trace`] cap the number of grid points before qualification, whether or not a
//! parameter is enumerated, and optionally cap the replay steps (i.e., operation bindings and region entries) of the
//! whole invocation. The schedule explorers [`KernelDefinition::interpret_interleavings`] and
//! [`KernelDefinition::interpret_random_interleavings`] apply the same cap on grid points and check an upper bound on
//! replay steps per interleaving against any step cap before replay. They either bound the exhaustive count of
//! interleavings or sample a requested number of schedules deterministically. Under the same limits,
//! [`KernelDefinition::interpret_interleaving`] validates and replays a specific [`KernelInterleaving::order`].
//!
//! # Transforms, Identity, and Debugging
//!
//!   - [`KernelDefinition::batched`] adds a parallel grid axis for a batch and maps each batched parameter along it,
//!     supporting conditional and loop regions, window masks, shared read-only inputs, and shared read-write parameters
//!     whose mutations are exclusively atomic updates.
//!   - When batching a staged call, a shared scalar prefetch value can serve all grid points. A mapped scalar prefetch
//!     input uses a [scan](KernelBatch::scan) that calls the original kernel once per item and stacks the outputs along
//!     a leading axis.
//!   - [`VerifiedKernel::jvp`] returns a kernel's outputs together with their tangents, and
//!     [`VerifiedKernel::pushforward`] returns only the tangents. [`VerifiedKernel::pullback`] maps cotangents of the
//!     outputs to cotangents of the inputs, and [`VerifiedKernel::transpose`] does so for a kernel that is already
//!     linear. Both return a [`KernelTranspose`], which can consist of several kernels because grid points that share
//!     an input element add up their cotangents. Refer to the [`differentiation`] module for how these transforms
//!     relate to each other.
//!   - [`KernelDefinition::specialize_grid`] replaces dynamic grid extents with static ones, and
//!     [`KernelDefinition::specialize_prefetch`] binds scalar prefetch values to constants. For different launch
//!     extents per item, specialize each call on the host. Transforms never read device buffers back to the host.
//!   - [`KernelDefinition::semantic_key`] returns a versioned structural key of a definition, which excludes compiler
//!     options and schedules, so caches can combine it with the configuration key of a compiler.
//!   - [`KernelDefinition::to_source`] and [`KernelDefinition::from_source`] convert a definition to and from a
//!     versioned [`KernelSource`], and decoding validates the reconstructed definition again.
//!   - [`KernelDefinition::interpret_with_options`] and [`KernelDefinition::interpret_with_trace`] interpret a
//!     definition under explicit [`KernelDebugOptions`] (e.g., `NaN`, `Inf`, and grid coordinate filters) and record
//!     the operations and reference accesses of every step. [`KernelDefinition::interpret_interleavings`] and
//!     [`KernelDefinition::interpret_random_interleavings`] explore the instruction orders of its programs that
//!     preserve the order within each program and along sequential grid axes.
//!
//! A successful interpretation proves only the interpreted case, and it implies neither target support nor native
//! performance. A kernel call that the `kernels` module of `ryft-xla` stages keeps its complete call through batching,
//! control flow, and rematerialization.
//!
//! [guide]: https://platanios.ai/ryft/
//! [guide-kernel-language]: https://platanios.ai/ryft/kernels/kernel-language.html

pub mod authoring;
pub mod calls;
pub mod compilation;
pub mod contracts;
pub mod differentiation;
pub mod grids;
pub mod indexing;
pub mod initialization;
pub mod inputs;
pub mod interpretation;
pub mod mappings;
pub mod memory;
pub mod operations;
pub mod pages;
pub mod peers;
pub mod pipeline;
pub mod readback;
pub mod scheduling;
pub mod serialization;
pub mod transforms;
pub mod validation;

mod normalization;
mod transposition;

pub use authoring::{
    ImageWindows, KernelCall, KernelCallContext, KernelCallOperationFamily, KernelContextExtension, KernelFill,
    KernelRead, KernelReferenceTarget, KernelWrite, MappingExpression, ParameterWindow, TileRead, TileStep, TileStream,
    TileWrite,
};
pub use calls::{
    KERNEL_CALL_OPERATION_NAME, KernelCallOperation, KernelCallOperationKey, KernelDefinition, KernelError,
    KernelParameter, KernelTracer,
};
pub use compilation::{
    KERNEL_ANALYSIS_SHA256, KernelCompilationError, KernelCompiler, KernelCompilerConfiguration, KernelCompilerReport,
    KernelInstructionLocation, KernelProducers, KernelSchedule, KernelSetting, KernelTuningKey, VerifiedKernel,
};
pub use contracts::{
    KernelCatalog, KernelContract, KernelContractError, KernelEffects, KernelEnvironment, KernelExecutionKey,
    KernelNumerics, KernelReplay, KernelRequest, KernelSelection, KernelSubmission, KernelVariant,
};
pub use grids::{Grid, GridAxis, GridError, GridExecution, GridPoints};
pub use indexing::{
    TILE_LOAD_OPERATION_NAME, TILE_STORE_OPERATION_NAME, TileLoadOperation, TileLoadWindowError, TileStoreOperation,
};
pub use initialization::{
    DEFAULT_KERNEL_VERIFICATION_MAXIMUM_PROGRAMS, KernelInitializationError, RegionRefKernelInitializationExtension,
};
pub use inputs::{KernelInputBatch, KernelInputBuffers, KernelInputGroup, KernelPreparedInputs};
pub use interpretation::{
    DEFAULT_KERNEL_INTERPRETATION_MAXIMUM_STEPS, KernelDebugOptions, KernelInterpretationError, KernelTraceAccess,
    KernelTraceEntry,
};
pub use mappings::{BlockMapping, BlockMappingError, BlockWindow, BoundaryPolicy};
pub use memory::{
    ASYNC_COPY_OPERATION_NAME, AsyncCopyOperation, KernelMemoryError, MASKED_ATOMIC_ADD_UPDATE_OPERATION_NAME,
    MASKED_LOAD_OPERATION_NAME, MASKED_STORE_OPERATION_NAME, MASKED_SWAP_OPERATION_NAME,
    MaskedAtomicAddUpdateOperation, MaskedLoadOperation, MaskedStoreOperation, MaskedSwapOperation,
    SCRATCH_OPERATION_NAME, ScratchOperation, SerializedScratchOperation, WAIT_OPERATION_NAME,
    WINDOW_MASK_OPERATION_NAME, WaitOperation, WindowMaskOperation,
};
pub use operations::{
    KernelExtension, KernelExtensionCompletionProtocol, KernelExtensionMemorySemantics, KernelOperation,
    KernelOperationKey, KernelReferenceSlice, KernelSliceIndex, NoKernelExtension, SerializedKernelOperation,
};
pub use pages::{KernelPageAccess, KernelPageError, KernelPagePool, KernelPageSubmission, KernelPageUpdate};
pub use peers::{
    PeerAccess, PeerBinding, PeerBuffer, PeerKernel, PeerProtocol, PeerReduction, PeerSignal, PeerStaging, PeerStep,
    PeerTransfer, PeerWindow,
};
pub use pipeline::{KernelDispatch, KernelDispatcher, KernelPacket, KernelPending, KernelPipeline};
pub use readback::{KernelReadback, KernelReadbackBuffer, KernelReadbackBuffers};
pub use scheduling::{KernelInterleaving, KernelSchedulingError};
pub use serialization::{KERNEL_KEY_VERSION, KERNEL_SOURCE_VERSION, KernelSerializationError, KernelSource};
pub use transforms::{KernelBatch, KernelTransformError};
pub use transposition::KernelTranspose;
pub use validation::{
    KernelBoundaryContract, KernelParameterAccess, KernelParameterSummary, KernelReferenceSummary, KernelSwapLowering,
    KernelValidationError, RegionRefKernelValidationExtension,
};

/// Macro support re-exports used by the code that [`kernel`](ryft_macros::kernel) generates, which are not public API.
/// The generated code needs the core crate at a path derived from the kernel namespace, because a procedural attribute
/// cannot see which path its caller uses to reach other crates. Generated kernel bodies use
/// [`ScalarLiteral`](authoring::ScalarLiteral) to convert unsuffixed numeric literals to the inferred element type.
/// Calls to Rust helpers use [`kernel_input`](authoring::kernel_input) for staged arrays,
/// [`kernel_dimension_input`](authoring::kernel_dimension_input) for dimensions and
/// [`kernel_output`](authoring::kernel_output) for results of both kinds.
/// [`KernelStatementResult`](authoring::KernelStatementResult) checks discarded results.
/// [`KernelReference`](authoring::references::KernelReference) preserves the selected view and access permissions of
/// each borrowed reference. Static branches and unrolled loops use
/// [`kernel_static_output`](authoring::kernel_static_output) to allow only arrays and dimensions to leave their scope.
/// Each unrolled iteration calls [`kernel_unroll_iteration`](authoring::kernel_unroll_iteration) to enforce the
/// definition's tracing budget. [`trace_kernel`](calls::trace_kernel) removes unused region inputs after static
/// decisions have been made. [`KernelSignature`](authoring::KernelSignature) checks new bindings against a kernel
/// specialization. [`CyclicAxis`](authoring::CyclicAxis) and [`GroupedAxis`](authoring::GroupedAxis) compute the same
/// logical index in block mappings and the kernel body.
#[doc(hidden)]
pub mod __private {
    pub use ryft_core as core;

    pub use crate::authoring::references::KernelReference;
    pub use crate::authoring::{
        CyclicAxis, GroupedAxis, KernelSignature, KernelStatementResult, ScalarLiteral, kernel_dimension_input,
        kernel_input, kernel_output, kernel_static_output, kernel_unroll_iteration,
    };
    pub use crate::calls::trace_kernel;
}
