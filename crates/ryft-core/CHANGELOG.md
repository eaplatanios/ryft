# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/)
and this project adheres to [Semantic Versioning](https://semver.org/).

<!-- next-header -->
## [Unreleased] - Release Date

## [0.0.7] - 2027-01-02

### Fixed

- A lookup that cannot reach the remote directory of a `DiskCache` no longer sends its failed request a second time,
  which doubled the wait.

## [0.0.6] - 2027-01-01

### Added

- Added `FileSystemPath::parse`, which opens local paths and URLs. `hf://datasets/owner/name@revision/path` is a path
  on the Hugging Face Hub, and `s3://bucket/path` is a path on Amazon S3. The new `s3` feature adds the client for S3.
- Added `HuggingFaceFileSystem::blob_id`, which returns the Git hash of a file without downloading it.
- Added `DiskCache::with_remote_directory`, which shares compiled programs between machines through a directory such
  as `s3://bucket/compilations`. `DiskCache::from_env` reads it from `RYFT_COMPILATION_CACHE_REMOTE_DIR`.
- Added `DiskCache::with_key_file`, which gives a backend the file with the secret that authenticates entries.
  `DiskCache::from_env` reads its path from `RYFT_COMPILATION_CACHE_KEY_FILE`.
- `ArrayIrOperation` now implements `MemberDifferentiableOperation` and `MemberTransposableOperation`. An operation type
  that contains it next to other operations can use them to differentiate its array operations. Composites in
  `ArrayIrOperation` return an error there, because their rules only support array operations.
- `CompositeOperation` and `CompositeTransposeOperation` now implement `ReferenceAccessOperation` for array IR, so an
  operation type with these variants can derive it.

### Changed

- The differentiation rules of `GuardOperation` and `ScanOperation` now need an operation type that implements
  `OperationProvider` for `GuardOperation` instead of `From<GuardOperation>`. `#[derive(Operation)]` implements it.
- `HuggingFaceFileSystem::compare_and_swap` no longer returns `FileSystemError::Conflict` if someone else has only
  changed other files on the branch. It continues from the latest commit and compares the file again.

## [0.0.5] - 2026-12-30

### Added

- Exposed `Region::instruction_by_output` for looking up the producers of values in nested regions.
- Added `Triangle` for keeping the lower or upper triangle of each matrix, with an optional diagonal offset.
- Added `TriangularSolve` and `TriangularSolveOperation` for solving batches of `f32` and `f64` triangular systems,
  with derivative and batching rules.
- Added `Cholesky` and `CholeskyOperation` for factoring batches of symmetric positive definite `f32` and `f64`
  matrices, with derivative and batching rules.
- Added `Qr`, `QrOperation` and `FactorKind` for the reduced and full QR decompositions of batches of `f32` and `f64`
  matrices with any shape, with derivative and batching rules.
- Added `HermitianEigendecomposition` and `HermitianEigendecompositionOperation` for the eigenvalues and, optionally,
  the eigenvectors of batches of symmetric `f32` and `f64` matrices, with derivative and batching rules.
- Added `SingularValueDecomposition` and `SingularValueDecompositionOperation` for the singular values and, optionally,
  the reduced or full factors of batches of `f32` and `f64` matrices with any shape, with derivative and batching rules.
- Added `MatrixNorm` and `MatrixNormKind` for the Frobenius, induced 1, induced infinity, spectral and nuclear norms of
  batches of `f32` and `f64` matrices.
- Added the `LinearAlgebraOperations` bundle which bundles together `Triangle`, `TriangularSolve`, `Cholesky`, `Qr`,
  `HermitianEigendecomposition`, `SingularValueDecomposition`, and `MatrixNorm`, and which `ArrayOperations` includes.
- Added `Shift` and `ShiftOperation` for left, logical right and arithmetic right shifts of integers, and
  `CountLeadingZeros` and `CountLeadingZerosOperation`. A shift amount that is negative or at least the bit width shifts
  every bit out. Arrays and tracers also support `<<` and `>>`, where `>>` is arithmetic for signed and logical for
  unsigned elements. `ArrayOperations` includes both capabilities through the new `BitManipulationOperations` bundle.
- Added the `filesystems` module, which `ryft-checkpoints` contained previously. `FileSystemPath` reads and
  writes files through a `FileSystem`, which can be a `LocalFileSystem` or, with the new `object-store` feature, an
  `ObjectStoreFileSystem`. `TransferContext` applies `MemoryLimits` and cancellation to the transfers of one operation
  and reports them to a `TransferObserver`. `MemoryBudget` reserves space for temporary buffers.
- Added `Publication` and `FileSystemPath::publication` for making several files visible together. Local disks rename
  a directory, and the Hugging Face Hub creates one commit.
- Added the `hugging-face` feature with `HuggingFaceFileSystem`, which reads the files of a model or dataset repository
  on the Hugging Face Hub at one commit. It can also write files, upload large ones with Xet, open a pull request and
  create a repository with a given `RepositoryVisibility`.
- Added `RandomState<P>`, a single-parameter generator state with `from_seed` for host arrays and `split` for a fixed
  number of independent streams.
- Added `CompilationDomain::prepare_dispatch_inputs`, with which a backend adapts the inputs of each dispatched call to
  the types that it staged for them.
- Added `WhileOperation::with_pipeline_stages` to request a pipeline stage count for one loop, which is only relevant
  for loops that appear within kernel implementations. Portable programs preserve the hint and semantic keys omit it.
  Binary formats reserve a field for the optional stage count.
- Added `BlockScaleRule::Nvfp4` to choose global scaling and block scale selection independently. Use
  `Nvfp4ScaleSelection::Six` to skip the comparison with four. With `Nvfp4GlobalScaling::PerGroup`, pass each group's
  largest magnitude to `BlockQuantize` or `BlockScaledDot::call` to round its encoder and scale independently.
  The portable recipe requires `f64` division to match the checkpoint codec's rounding of `f32` scale factors.
- Added `parallel_block_scaled_dot` for row-sharded `NVFP4` weights. Each device packs complete tiles with a shared
  maximum before gathering their elements and scales. The backward pass sums and scatters weight gradients at the
  precision of the original weight cotangents.
- Added `BlockScaledDotConfiguration::with_rhs_precision` to round the right-hand side input of a block-scaled dot
  product (e.g., `f32` weights to `bf16`) before measuring its maximum, including across shards, and quantizing it.
  The input and its gradient keep their data types, and the gradient is not rounded.
- Added `BlockScaledDotConfiguration::with_quantizer` for specializing block scaling, stochastic rounding and packing.
  A `BlockQuantizer` can declare the precision at which it reads weights, read the measured maximum through
  `BlockGlobalScale` and prepare both orientations together. A quantizer that supports `bf16` inputs can widen their
  values during packing. It can also specialize each contraction, whose result must preserve the placement inferred by
  `BlockQuantizedValue::scaled_dot_output_type`. A declined contraction uses the portable implementation directly.
- `UpdateSlice` now accepts a dynamic update dimension when it matches the input dimension and starts at zero.
  For example, an update of shape `[n, 2]` can replace two columns across all `n` rows.
- `DynamicSlice` and `DynamicUpdateSlice` now accept windows that span whole dynamic axes. Starts along those
  axes always clamp to zero. The single-axis helpers also preserve dynamic dimensions on the other axes.
- Added `DotOperation::with_cotangent_type` to opt into rounding the output cotangent to `BF16` before both adjoint
  products of a `BF16` contraction with `F32` accumulation and default precision.
- Added reverse mode differentiation through traced `r#while` loops without an iteration bound when their changing
  tangents accumulate sums and their predicate is scalar.

### Changed

- Random draws, key splitting and folding now consume a `RandomState`. Pass the returned state to the next draw or
  explicitly clone the input to replay it. Dropout, attention and stochastic gradient rounding also take owned states.
  Existing generator arrays can be wrapped with `RandomState::new`. The key and counter layout is unchanged.
- Residual planning and reverse mode can replay known calls with private reference state. Calls with atomic
  accumulations, nested derivative rules or additional effects retain their previous replay restrictions.
- Eager `ArrayReference` accesses now combine nested views into one slice when placement permits. Reads then copy only
  the selected elements, and partial writes copy the root once. Dense slices copy contiguous ranges in bulk. Whole
  slices and complete replacements share storage when their types match.
- Use `BlockScaleRule::four_over_six(Nvfp4GlobalScaling::PerSlice)` for the original four-over-six rule.
- With `BlockScaledDotResidualPolicy::Inputs`, tiled block-scaled products reuse the quantized right input for
  the input gradient and retain one scale per tile.
- `BlockQuantize` now packs pairs of `NVFP4` elements directly for batched `f32` matrices with an even number
  of unsharded columns. Both nearest-even and stochastic rounding keep the same element grid.
- With linear `f8e4m3fn` block scales, the portable `f32` recipe now uses `f64` division to preserve rounding
  at the global and block scales. Combining both divisors could change the packed elements at a midpoint.
- `ScaledDotOperation` now accounts for the placement of block scales even when only a scale carries a mesh.
- `DynamicSliceOperation::new` now accepts sizes that convert into `Dimension`, and `DynamicSliceOperation::sizes`
  returns `&[Dimension]`. For a scalar slice, use `DynamicSliceOperation::new(Vec::<usize>::new())`.
- `DynamicSliceOperation` no longer implements Serde's `Serialize` and `Deserialize` directly. Array programs store
  each size as a `SerializedDimension` in `SerializedDynamicSliceOperation`. Mixed array IR programs supply sizes as
  operands, so `SerializedArrayIrDynamicSliceOperation` stores only strides, bounds and the runtime assertion flag.
  Regenerate programs serialized with either previous dynamic slice format.
- Added `cotangent_type` between `accumulation_type` and `output_sharding` in `Dot::dot_with_configuration`.
  Pass `None` to keep the original output cotangent type or `Some(DataType::BF16)` to round it in reverse mode.

### Fixed

- Cumulative products, maxima, minima, and logarithmic sums of exponentials now have derivatives in programs over
  `ArrayIrType`, which include all programs of `ryft-xla` and the bodies of kernels. Differentiating them returned an
  error before.
- Programs over `ArrayIrType` can now differentiate slices that keep dynamically sized axes whole, including slices that
  take a fixed or strided window along another dynamically sized axis.

## [0.0.4] - 2026-12-21

### Added

- Added borrowed operands and numeric scalars on either side of `+`, `-`, `*`, `/`, and `%` on arrays and tracers.
- Added `sum`, `product`, `mean`, `log_sum_exp`, `max`, `min`, `any`, and `all` to `Reduce` for reductions with inferred
  output sharding.
- Added `CompilationCacheDomain` hooks for encoding fresh `LocalCompilation`s, verifying disk entries before
  deserialization, and restricting artifact exchange independently of local caching. Exchange leaders share the
  serialized program without its local disk envelope.
- Added support for unquantized backward contractions with `BlockScaledDotResidualPolicy::Quantized`.
  They use `bf16` operands reconstructed from the saved forward values and accumulate in `f32` or `f64`.

### Changed

- Renamed the elementwise capabilities `Max::max` and `Min::min` to `Maximum::maximum` and `Minimum::minimum`.
  The corresponding dimension capabilities are now `DimensionMaximum::dimension_maximum` and
  `DimensionMinimum::dimension_minimum`. Traced and serialized programs keep the original operation names.

## [0.0.3] - 2026-12-14

### Added

- Added `Parameterized::try_map_parameters`, `Parameterized::try_map_named_parameters`,
  `Parameterized::broadcast_to_parameter_structure`, and the required `Parameterized::paths`, which returns the
  paths of all nodes of a tree (i.e., its containers, including those without leaves, as well as its leaves, whose
  paths `Parameterized::parameter_paths` returns). `Parameterized::broadcast_to_parameter_structure` uses these paths
  to match the nodes of a tree prefix and of the target structure by path, including the containers without leaves.
  It, `Parameterized::from_broadcasted_named_parameters`, and `Parameterized::from_named_parameters` reject distinct
  nodes with the same path (e.g., the entries of two map keys with the same `Debug` text) with the new
  `ParameterError::DuplicateParameterPaths`.
- Added a backend-neutral, typed program representation (i.e., an intermediate representation or IR) in
  `ryft_core::programs`:
  - `Program`s are immutable graphs of `Instruction`s over typed `Atom`s, organized into sealed `Region`s that model
    nested computations (e.g., branches, loop bodies, callees, and custom derivative rules), and are constructed and
    validated with `ProgramBuilder`s. `TypedProgram` exposes the flat type signature of programs and of the artifacts
    derived from them.
  - Operations declare their type inference and their effects (i.e., `Effects`, including `ReferenceEffect`s), types
    support dynamic type identities and refinements, and instructions carry source `Provenance`.
  - Mutable references with alias analysis and discharge into pure, state-passing programs.
  - Structural `ProgramStatistics`, a bounded `SpecializationCache` for retained artifacts (e.g., traced, lowered, or
    compiled programs), and per-region caching of structural transform results (i.e., `Transform` and
    `TransformCache`).
- Added `Domain`s and `Context`s in `ryft_core::contexts` as the shared protocol through which eager execution,
  staging, and transforms bind operations, along with:
  - Tracing of Rust closures into `Program`s in `ryft_core::tracing` via `trace` and `Trace::trace`, including nested
    tracing and named-axis bindings.
  - Captured runtime values in `ryft_core::captures` that are kept out of the IR through `CaptureReference`s and
    `ClosedProgram`s.
  - Interpretation in `ryft_core::interpretation` that replays programs eagerly via `Program::interpret` or through
    any other context (e.g., for restaging or transformation) via `Program::interpret_in_context`.
- Added composable program transforms driven by operation-owned rules:
  - **Batching** (i.e., vectorization) in `ryft_core::batching` via `batch` and `Batch::batch`, supporting mapped and
    replicated axes, named batch axes, and pluggable `BatchingPolicy`s.
  - **Differentiation** in `ryft_core::differentiation` via `differentiate_at`, which supports forward mode (i.e.,
    `jvp` and `linearize`), reverse mode via program transposition (i.e., `vjp`, `gradient`, and `value_and_gradient`),
    full `Jacobian` and `Hessian` materialization, holomorphic differentiation, auxiliary outputs, and
    non-differentiated captured inputs. Rematerialization (i.e., gradient checkpointing) is supported via
    `rematerialize` with configurable residual-saving and offloading policies.
  - **Partial Evaluation** in `ryft_core::partial` via `Program::partially_evaluate` and `Program::partition`,
    splitting known work from a residual program.
  - **Reference Discharge** via `Program::discharge_references`.
  - **Parent Context Transforms** via `batch_in_parent` and `differentiate_in_parent_at`, which batch and differentiate
    functions over projected values (e.g., the array views of array IR values) using the rules of the parent context.
- Added backend-neutral Just-In-Time (JIT) compilation in `ryft_core::compilation`, which backends plug into by
  implementing `CompilationDomain`:
  - Staging via `stage` and `Compile::stage`, followed by lowering, compilation, and execution through the
    `StagedFunction`, `LoweredFunction`, `CompiledFunction`, and `ExecutableFunction` lifecycle handles. Runtime
    captures are lifted into leading program inputs, and staged functions can be embedded as nested calls in enclosing
    traces through `CallOperation`s, on which `CompilationDomain::call_operation` lets a backend record the facts about
    the boundary of the called function that only its options hold. `CallOperation` provides rules for interpretation
    and all of the above transforms, so that calls of staged functions can be transformed without inlining them.
  - Retained JIT dispatch via `jit` and `Compile::jit`, which return `CompiledFunctionDispatcher`s that keep the
    compiled executables of their specializations in a bounded LRU cache.
  - A shared `CompilationCache` that deduplicates backend compilation, with caching in memory, optional persistent
    caching via `DiskCache`, and optional artifact exchange among processes via `CompilationArtifactExchange`, and
    which reports `CompilationCacheStatistics` and `CompilationEvent`s.
  - Execution with transactional external state through the same `CompilationDomain::execute` and
    `CompilationDomain::execute_async` that run every other program, where `execute_async` returns an `Execution`
    that carries the completion of the whole invocation.
- Added arrays and array programs in `ryft_core::arrays`. `ArrayType`s model data types, shapes with static or symbolic
  bounded `Dimension`s, layouts, memory spaces, and shardings over `LogicalMesh`es and `DeviceMesh`es, which are
  defined in `ryft_core::arrays::sharding` and support unreduced axes (i.e., `UnreducedKind`). A `Placement` names
  where an array concretely lives (i.e., a `DeviceMesh`, a sharding over it, and optionally a memory space and a
  layout). `Array` is an eager reference implementation, `ArrayReference` provides mutable array references with
  indexed and sliced views, and `ArrayIrValue` unifies arrays, dimensions, and references within one program.
- Added operations along with value capability traits in `ryft_core::operations`, which can be applied uniformly to
  eager values and to traced values, and which provide rules for interpretation and all of the above transforms.
  Related capabilities are also bundled for generic code (e.g., `ArithmeticOperations`, `ManipulationOperations`,
  `CollectiveOperations`, and `ArrayOperations`). The supported operations are:
  - **Constants:** `Constant`, `Zero`, `One`, `Fill`, `Iota`, `ZeroLike`, `OneLike`, `FillLike`, and `IotaLike`, along
    with the dynamic-shape `DynamicZero`, `DynamicOne`, `DynamicFill`, and `DynamicIota`.
  - **Arithmetic:** `Sign`, `Neg`, `Abs`, `Add`, `Sub`, `SaturatingSub`, `Mul`, `Div`, `Rem`, `Pow`, `Sqrt`, and
    `Rsqrt`.
  - **Exponential, Trigonometric, & Special Functions:** `Exp`, `ExpM1`, `Log`, `Ln1p`, `LogAddExp`, `Logistic`, `Sin`,
    `Cos`, `Tan`, `Tanh`, `Atan2`, and `Erf`.
  - **Rounding & Extrema:** `Floor`, `Ceil`, `Round`, `Min`, `Max`, and `Clamp`.
  - **Comparisons & Logical:** `Compare`, `Not`, `And`, `Or`, and `Xor`.
  - **Complex Numbers:** `Complex`, `Real`, `Imaginary`, and `Conjugate`.
  - **Manipulation:** `Transpose`, `Reverse`, `Reshape`, `Broadcast`, `BroadcastLike`, `Pad`, `Concatenate`, `Slice`,
    `UpdateSlice`, `DynamicSlice`, `DynamicUpdateSlice`, `Gather`, `Scatter`, `Diagonal`, `Indexing`,
    `ConvertElementType`, `Cast`, `ReducePrecision`, and `TransferToMemory`, along with the dynamic-shape
    `DynamicReshape`, `DynamicBroadcast`, `DynamicPad`, `DynamicConcatenate`, `DynamicSliceWithDimensions`,
    `DynamicGather`, and `DynamicScatter`.
  - **Contractions, Reductions, & Sorting:** `Dot`, `RaggedDot`, `Einsum`, `Reduce`, `ArgMax`, `ArgMin`, `Cumulative`,
    `Softmax`, `Sort`, and `TopK`. Dot products accept a `DotPrecision`, which requests a precision for each input or
    a specific algorithm (e.g., a `DotAlgorithmPreset`). Einstein summation is decomposed into existing operations
    along a contraction path that is selected by an `EinsumPathStrategy`, and `einsum` creates functions that plan
    once for each input type signature and call the contraction as one named composite.
  - **Quantization:** `BlockQuantize`, `BlockDequantize`, and `ScaledDot` for block-scaled (i.e., microscaling) formats
    such as NVFP4 and MXFP8, along with `block_scaled_dot`, which creates a differentiable block-scaled dot product for
    training. `BlockScaleRule` selects the block scale rule (i.e., the standard rules, power of two scales that are
    rounded up, or the four-over-six rule of NVFP4), global scales can be grouped (e.g., one scale per row), and
    `BlockScaledDotResidualPolicy::Quantized` makes the backward pass of `block_scaled_dot` keep only the quantized
    forward inputs and quantize them again in the gradient format.
  - **Attention:** Scaled dot-product attention via `dot_product_attention` and `differentiable_dot_product_attention`,
    which is staged as calls of named composites that backends can replace with their own implementations.
  - **Random Number Generation:** `RngBitGenerator`, `DynamicRngBitGenerator`, `Random`, and `Dropout`.
  - **Control Flow:** `Select`, `Condition`, `While`, and `Scan`.
  - **Dimensions:** `DimensionSize`, `DimensionFromScalar`, `DimensionToScalar`, `DimensionMin`, `DimensionMax`,
    `DimensionPow`, and `DimensionConstant`, with the remaining dimension arithmetic provided via the arithmetic
    capabilities.
  - **References:** `ReferenceNew`, `ReferenceRead`, `ReferenceWrite`, `ReferenceSwap`, `ReferenceAddUpdate`,
    `ReferenceAtomicAddUpdate`, and `ReferenceFreeze`.
  - **Sharding & Collectives:** `Reshard`, `ConstrainSharding`, `Place`, `ShardMap`, `AxisIndex`, `ParallelReduce`,
    `ParallelVary`, `ParallelCast`, `ParallelArgExtrema`, `ParallelAllGather`, `ParallelSumScatter`, `ParallelPermute`,
    `ParallelBroadcast`, `ParallelAllToAll`, and `ParallelRaggedAllToAll`, along with `shard_map` for manual Single
    Program Multiple Data (SPMD) computations and `auto_axes` and `explicit_axes` for switching the types of mesh
    axes within a function. `Place` moves a value to a `Placement`, possibly on the devices of another mesh, and values
    report where they concretely live via `Placed`, so that reverse mode differentiation moves cotangents back to where
    their primals came from.
  - **Differentiation:** `StopGradient`, along with operations that support rematerialization and linear calls.
  - **Extensibility & Debugging:** `CustomCall`, `Assert`, `Print`, and `Tag`, along with composite operations that
    are created via `composite` and support custom JVP, VJP, and batching rules. Composites can also be named (i.e.,
    `NamedComposite`s identified by `CompositeKey`s), so that backends can recognize and replace their calls.
- Introduced more fine-grained error types like `ParameterError`, `DataTypeError`, `DimensionError`, `LayoutError`,
  `BroadcastingError`, `ShardingError`, `BatchingError`, and `DifferentiationError`.
- Added support for the `DataType::F6E3M2FN` and `DataType::F6E2M3FN` 6-bit microscaling floating-point data types.

## [0.0.2] - 2026-03-02

### Changed

- Significantly enhanced the `Parameterized` trait.

## [0.0.1] - 2026-02-22

### Added

- Initial release.

<!-- next-url -->
[0.0.1]: https://github.com/eaplatanios/ryft/compare/v0.0.1...HEAD
