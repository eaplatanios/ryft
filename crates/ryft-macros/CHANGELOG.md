# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/)
and this project adheres to [Semantic Versioning](https://semver.org/).

<!-- next-header -->
## [Unreleased] - Release Date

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
- TODO(eaplatanios): Reorganize the `#[kernel]` items under a single cohesive item.
- Added `#[kernel]` for tracing kernels over array references. Kernels can specialize on `ArrayElement` types and
  `usize` constants, call Rust helpers that return one or several arrays, and borrow reference views. The macro supports
  `scalar::<T>` for static extents, composed slices and indices, dynamic tile loads and stores, configurable dot
  products, complex construction and conjugation, and `argmax`. Selecting an explicit operation family with
  `extension = E` generates the definition module alone.
- Added `#[kernel(inline)]` to express reusable array computations in kernel syntax. Inline helpers share the caller's
  staging context and operation family. A Rust helper used as a statement can now return unit or one array inside its
  `Result`, whether or not it borrows a reference view.
- Added `#[specialize]` for static branch selection and `#[unroll]` for bounded loops. Kernel const parameters can also
  select axes in reductions, permutations, broadcasts, reversals and dot products.
- Added `symbolic(name)` to grid declarations. The generated definition accepts bounded dimension variables, so a caller
  can specialize the grid without tracing the body again.
- Added `window_mask` and `copy_to` on named and inline reference views, including indexed and sliced windows.
- Added `#[bound(limit)]` on `while` to stop at a runtime predicate or a static iteration limit.
- Added `#[kernel(inline, extension = E)]` for inline helpers that use a specific operation family. Callers can list
  `inline_helpers(scale, extension(product))` to provide just the helpers' declared generic arguments.
- Added `name::prepare` for ordinary portable kernels. It returns the definition, the arguments in binding order
  and a function that checks and packs the results of a custom call.
- Added diagnostics for unborrowed references, tokens and grid dimensions passed as arrays and for writes through
  read-only input views.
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
