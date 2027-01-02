# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/) and this project adheres to
[Semantic Versioning](https://semver.org/).

<!-- next-header -->
## [Unreleased] - Release Date

## [0.0.7] - 2027-01-02

### Added

- `#[kernel]` generates `inline_pullback_for_accumulation` for portable kernels over a single tile. It infers the
  definition from the primal tiles and returns cotangents in the requested input order.

## [0.0.6] - 2027-01-01

### Changed

- Repackaged the macros for Ryft 0.0.6 without changes to macro expansion.

## [0.0.5] - 2026-12-30

### Added

- Direct `peer` inputs and outputs now accept `ranks = N` to read from the previous rank and write to the next rank in a
  ring of two to eight devices.
- Peer kernels now accept `extension = Family` to run the same typed operations on each device.
- Kernel grids can take an extent from a prefetched scalar with `grid(i = prefetch(count, maximum))`. The maximum is
  inclusive.
- Rust helpers in `#[kernel]` can take qualified constants by value alongside staged inputs.
- Added `left.scaled_dot(right, left_scales, right_scales)` in `#[kernel]` with the same optional accumulation type,
  `contracting`, and `batch` arguments as `dot`.
- Added support for `tiles.load([indices])` without `pad` in `#[kernel]` when every index selects a complete tile.
- Kernel dimensions now support arithmetic and comparisons with constants, const parameters, array extents and unrolled
  indices, as in `group * N + window`. Tracing reports negative or overflowing static expressions.
- A `Dimension` declaration now applies inside branch results and arithmetic on helper results. Later assignments
  preserve it, including when assigning a tuple. The `dynamic_index` method also accepts dimensions.
- Specialized branches and unrolled iterations can now update dimensions in the enclosing scope.
- Rust helpers and inline kernels now accept and return dimensions. Use `let tile: Dimension = value;` to declare the
  result of a helper or a static expression as a dimension.
- Added `#[pipeline(stages = N)]` to override the kernel's pipeline stage count on a bounded `while` loop. The hint can
  appear before or after `#[bound(...)]`.
- Added `tiles.atomic_accumulate([indices], value)` for element-wise atomic additions through a writable tile view and
  `tiles.reduce_sum([indices], value)` (alias `tiles.sum`) for `F32` sums observed only at kernel completion.
- Added `<<`, `>>`, `<<=`, `>>=`, `shift_left`, `shift_right`, `shift_right_logical`, `shift_right_arithmetic` and
  `count_leading_zeros` for integer arrays in `#[kernel]`. `>>` is arithmetic for signed and logical for unsigned
  elements.
- Added `left.dot::<f32>(right, cotangent = bf16)` in `#[kernel]` to round the output cotangent of a product of two
  `BF16` inputs before computing their gradients.
- Added `value.stop_gradient()` in `#[kernel]` to treat an array as a constant during differentiation.

### Changed

- Static tile indices such as `tiles.load([0, N])` now stage constant dimensions instead of scalar arrays, so compilers
  can prove that they select complete tiles. This changes the semantic keys of kernels with literal tile indices.
- The `inline_helpers(...)` argument of `#[kernel]` is now `inline(...)`. It accepts the same helper paths and
  `extension(...)` entries. Without a list, `inline` still declares an inline helper.

## [0.0.4] - 2026-12-21

### Added

- Added `sources_sha256!(rust, ...)` to hash Rust tokens while ignoring comments and whitespace between tokens.
- Enhanced the `#[kernel]` macro:
  - Added the reduction methods `sum`, `product`, `mean`, `log_sum_exp`, `max`, `min`, `any`, and `all` and their
    `_keep_dims` variants.
  - Added `name::Binder::contract` to check alternative implementations against a versioned reference using the
    specialization's placed signature and `inout` aliases.
  - Added `Binder::prepare_inputs` on batched kernels to borrow validated inputs across dispatch attempts.
  - Added `Binder::group` to pack a fixed number of prepared requests into one reusable transfer buffer and recover
    their typed inputs in request order.
  - Added `Binder::unpack_group` to recover a fixed array of typed arguments in lane order, including any padding
    supplied for inactive lanes.
  - Added `#[pipeline(limit)]` to process a bounded sequence of tiles from a read-only input. The loop issues copies
    into alternating scratch buffers and waits for each tile before making it available to the body. Set `stages` to
    choose the number of buffers and `window` to trace a compact loop with a staged tile index. Group inputs with a
    tuple. Static pipelines can select `chunks(axis, width)` and buffer the first binding with `results`.
  - Rust helpers can take arrays of shared references in calls such as `combine([&first, &second], &mut output)`. Each
    element participates in the same alias checks as the other arguments.
  - Added `#[input(peer = local)]` to read an input on the other device of a pair and `#[output(peer, ...)]` to write a
    result for that device. The generated `definition` function takes only local input types and returns a `PeerKernel`.
  - Added `#[input(peer = local, chunk_elements = N)]` to stage immutable peer inputs in chunks of `N` elements. Each
    input can use a different chunk size. If any required chunk is missing, the program reads all staged inputs directly
    from the peer.
  - Added `#[input(gather = local, ranks = N)]` to read inputs from two to eight devices in rank order. Each device
    receives the gathered array as its first result, followed by the declared outputs. The default group has two
    devices. Copies run before the kernel by default. A pair can use `chunk_elements` to stage a copy during execution.
  - Added `#[input(sum = local, ranks = N)]` to read the elementwise sum of `I32` or `U32` inputs on two to eight
    devices. Addition wraps modulo `2^32`. The sum keeps the local shape and adds no extra result.
  - Added `#[output(multicast, ranks = N, ...)]` to write one `I32` or `U32` shard on each of two to eight devices.
    Every device receives the shards in rank order after all writes complete.
  - Added `#[unroll(N)]` to group consecutive iterations of a staged `for` loop in kernels and inline helpers. The index
    stays a scalar array through the final group. Bare `#[unroll]` still expands the whole range.
  - Added `grid(row = grouped(rows, size), ...)` to place adjacent rows together in a parallel launch. The group size
    must be positive and evenly divide the row count. A group size of one leaves the grid unchanged.
  - Added `grid(task = cyclic(workers, rounds))` to distribute independent tasks over a bounded number of workers. An
    optional third argument sets the number of consecutive tasks per worker per round.

### Changed

- Renamed elementwise `max` and `min` in kernel bodies to `maximum` and `minimum`. Static shapes and grid mappings
  still use `max` and `min`.
- The operation family of a kernel or inline helper must now implement `ryft_kernels::KernelExtension`. This applies
  both to the family inferred by `#[kernel(inline)]` and to a family selected with `extension = E`.

## [0.0.3] - 2026-12-14

### Added

- Added the `#[derive(Operation)]` macro, which implements `Operation` for enums whose variants each wrap one operation
  payload, so that the enum behaves like the payload of its active variant. Along with `Operation`, it generates the
  interpretation, partial evaluation, and projection implementations and the payload conversions (i.e., owned
  `From<Payload>` and borrowed `TryFrom<&Enum>`). `#[ryft(dispatch(...))]` additionally opts into identity
  implementations that delegate to the payload (i.e., `PartialEq`, `Eq`, and `Hash`) and into reference discharge,
  batching, differentiation, and transposition dispatchers. `#[ryft(projected(...))]` and `#[ryft(mixed(...))]`
  declare how each variant relates to the member universes of the operation family.
- Added the `#[capability]` attribute macro, which validates the conventions of capability traits and, for each
  `projection(Family => Member)` argument, implements the capability for values of the `Family` universe by
  projecting them onto their `Member` values.
- Added `#[kernel]` for tracing kernels over array references. Portable kernels generate a definition and a
  `name::prepare` helper that returns the definition, arguments in binding order and a function to check and pack custom
  call results. With `extension = E`, the macro generates only the definition module.
  - Added `name::specialize` and `name::Binder::bind` to bind new values to a portable kernel without retracing.
    The binder checks the complete placed signature and gives each call an independent result checker.
  - Added `#[kernel(batch(...))]` to pack selected read-only arguments into one byte vector. The binder exposes the
    input batch and can unpack the vector into typed values on the host or in a staged program. Use `Binder::pack_into`
    to reuse a byte slice or `Binder::try_pack` to reuse buffers across asynchronous transfers. With
    `Binder::try_submit`, independent requests can share a bounded `KernelPipeline` and complete out of order.
    `Binder::try_dispatch` can also run the upload, launch and readback callbacks on scoped host workers.
  - Kernels can specialize on `ArrayElement` types and `usize` constants, select branches with `#[specialize]`, unroll
    loops with `#[unroll]` and limit runtime `while` loops with `#[bound(limit)]`. A grid declared with `symbolic(name)`
    accepts bounded dimension variables so callers can specialize it without retracing the body.
  - Kernel bodies support `scalar::<T>` for static extents, dynamic tile loads and stores, configurable dot products,
    complex construction and conjugation, and `argmax`. Const parameters can select axes in reductions, permutations,
    broadcasts, reversals and dot products.
  - Reference views support composed slices and indices, `window_mask` and `copy_to`, both inline and through named
    bindings. The macro diagnoses unborrowed references, writes through read-only inputs and attempts to use tokens
    or grid dimensions as arrays.
  - Rust helpers can borrow reference views and return one or several arrays. Calls used as statements can return unit
    or one array inside a `Result`. Helpers written with `#[kernel(inline)]` share the caller's staging context and
    operation family. Use `#[kernel(inline, extension = E)]` to fix the family and
    `inline(scale, extension(product))` on the caller to supply only the helpers' declared generic arguments.
- Added the `#[mermaid]` attribute macro, which renders the [Mermaid](https://mermaid.js.org/) diagrams written in
  `mermaid` code fences in rustdoc comments, choosing a light or dark diagram theme to match the rustdoc theme. It is
  meant to be applied as `#[cfg_attr(doc, mermaid)]`. It loads a vendored Mermaid bundle that it writes into the
  rustdoc output directory and falls back to a CDN when that bundle is unavailable.

### Fixed

- Avoided a spurious unused assignment warning for a kernel `for` loop whose state is needed only between iterations.
- Fixed static metadata referring to a hidden constant when a local binding has the same name.
- Fixed inactive static branches and empty unrolls adding captures to surrounding staged conditions and loops.
- Fixed staged conditions and loops capturing unrelated bindings, including copy tokens that had already been consumed.
  Assignments now update the corresponding locals through nested regions.
- Fixed invalid integer suffixes being accepted in ranks, shape axes, dimension arithmetic and comparisons.
- Fixed `#[derive(Parameterized)]` for types containing optional parameter fields alongside other parameterized fields.

## [0.0.2] - 2026-03-02

### Changed

- Updated the `#[derive(Parameterized)]` macro to be compatible with the updated trait in `ryft-core`.

## [0.0.1] - 2026-02-22

### Added

- Initial release.

<!-- next-url -->
[0.0.1]: https://github.com/eaplatanios/ryft/compare/v0.0.1...HEAD
