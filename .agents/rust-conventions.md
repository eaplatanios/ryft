# Rust Conventions

Read this reference when adding, changing, or reviewing Rust code, including its imports, APIs, error handling,
ownership, and synchronization. These shared rules also apply to test code; detailed testing conventions live in
[unit-testing-guidelines.md](unit-testing-guidelines.md).

## Code Style

- Prioritize correctness and clarity first. Optimize performance only when needed and explicit.
- Prefer extending existing modules over creating new small files. When a module gains its first submodule in a
  separate file, move the parent from `name.rs` to `name/mod.rs` and place its children in the same directory.
  Keep crate roots such as `lib.rs` and `main.rs` in place.
- Order inherent functions as constructors, `with_*` builder functions, field accessors, mutators, extraction or
  consuming functions, then private helpers. Place `with_*` functions immediately after constructors. Keep private
  constructors with constructors, merge adjacent inherent impl blocks with identical bounds, and order the corresponding
  tests by the public functions while keeping edge cases together.
- For paired functions and their tests, put `read` before `write` and `encode` before `decode`. This also applies to
  helpers such as `read_json` and `write_json`.
- Order the private items of a module as the private types (each followed by its implementation blocks), then the
  private helper functions, at the end of the module and before its tests. Keep both groups in the same order of the
  areas that they serve (e.g., boundary, interpretation, partial evaluation, batching, differentiation, transposition).

## Inlining

- Leave inlining to the compiler by default. Use `#[inline]` on a small, frequently called function when exposing its
  body to the caller can eliminate meaningful work, especially across crates. For example, a known axis and rank can
  let the compiler evaluate axis normalization at compile time. A getter, generic signature or short body alone is
  insufficient reason to add a hint.
- Avoid hints on configuration builders, formatting, diagnostics, error-only paths, I/O and test helpers. Consider
  the expanded body of a generated function. A short macro template can emit a large dispatcher. A hint can make
  downstream crates compile another copy even when the call remains.
- Keep existing hints that improve runtime. When a path may be performance-sensitive and representative measurements
  are unavailable or inconclusive, keep its hints until the effect is understood.
- Reserve `#[inline(always)]` for measured cases where the ordinary hint is insufficient. For broad changes, compare
  representative optimized callers with and without the hints, checking runtime, executable code size and downstream
  compilation time. Check generated code when the expected benefit depends on a particular optimization. Identical
  assembly for an isolated getter does not establish that removing its hint is free in a larger caller.

## API Design

- Keep unsafe boundaries explicit and small.
- Prefer explicit ownership and lifetime modeling over implicit behavior.
- Use the narrowest visibility that reaches actual callers; keep module-internal helpers private.
- Write visibility only as `pub`, `pub(crate)`, `pub(super)` or private. Never use a path, as in
  `pub(in crate::kernels)`. When `pub(super)` does not reach a caller, use `pub(crate)`.
- Keep struct fields private, including from sibling modules of the same crate. Expose construction through
  constructors and `with_*` builder functions and reads through accessor functions instead of marking fields `pub`,
  `pub(crate)`, or `pub(super)`. Structs that mirror a C layout in an `ffi` module are the exception.
- Give trait function arguments descriptive names without a leading underscore. When a default implementation does
  not use them, start its body with `let _ = (...);` to mark the unused arguments explicitly.
- For small `Copy` types, prefer passing values directly to functions instead of borrowing them unnecessarily.
- For a function that queries or validates a particular instance, including a type descriptor, use a receiver such as
  `&self` rather than a named first argument of type `&Self`. Prefer normal method-call syntax for receiver-based calls
  (for example, `self.name()`, `operation.result(0)`, or `attribute.cast::<TypeAttributeRef>()`), and avoid
  UFCS/static-like syntax such as `crate::Operation::name(self)` or
  `crate::Attribute::cast::<TypeAttributeRef>(&attribute)` unless disambiguation is actually required.
- When replacing a bespoke cross-cutting capability with something more general, prefer a small named trait over a
  higher-order helper function when the call sites need one reusable semantic contract (for example, broadcasting).
- When centering a capability on a trait, move the whole API surface onto that trait instead of keeping a split between
  inherent methods and trait methods, to the extent possible.
- For module moves and path migrations, do not introduce compatibility shims or re-export bridges unless the user
  explicitly asks for them. Default to updating all in-repo use sites to the new canonical path.
- For enums with straightforward tuple or unit variants, prefer using the variants directly instead of adding redundant
  constructor methods unless those constructors add validation or the user explicitly asks for them.
- Follow enum declaration order in `match` arms, variant-specific helper groups, and variant coverage tables where
  semantics permit. Keep overlapping cases in their required precedence and explain exceptions. Preserve existing
  serialization tags when reordering arms.
- Match workspace enums exhaustively. Do not mark workspace types `#[non_exhaustive]` unless the user explicitly
  requests it for published API compatibility. Wildcard arms can hide new variants in downstream crates (e.g., an
  `ArrayReferenceTransform` that needs lowering).
- Keep items used only by their own crate private or `pub(crate)`. Never expose a type solely to name it as a
  `Deref` target or in a public signature when the owner can expose the functions directly. See the
  [rustdoc rules](documentation-guidelines.md#rustdoc) for cross-crate hooks and `#[doc(hidden)]`.

### Local Helpers

- For small, one-off data-shaping logic used in only one or two nearby methods, prefer inlining the conversion at the
  call site instead of extracting a helper that adds indirection without meaningful reuse. A RustRover duplicate code
  warning alone does not warrant a new abstraction.
- Inline trivial closures at their use sites, including in tests and benchmarks. Avoid naming a local closure just
  to wrap a call, construct a value, convert data, or check a simple predicate, even when used several times. Prefer
  direct expressions or pass a function or inline closure to the consuming API. Keep a named closure when it captures
  substantial shared logic that inlining would obscure.
- Define bookkeeping types used only within one function at the beginning of that function.

## Generic Parameters and Bounds

- Prefer putting short and simple type bounds directly in generic type declarations typically including the primary
  identifying bound for each parameter (e.g., `T: Type`, `V: Value<Type = T>`, `O: Operation<T>`, etc.). Move long or
  structurally complex bounds, especially associated type constraints and bounds that wrap poorly under `rustfmt`, into
  `where` clauses.
- Do not nest a bound on a trait that has a `Self`-referential default type parameter inside an associated-type
  binding of a generic parameter. This concerns the value capability traits (`Reshape<T = <Self as
  Capability>::Universe>` and every other `$capability<T = …>` trait) and `PartialEq`/`PartialOrd`/the arithmetic
  operator traits: write `where C::Value: Reshape`, not `C: Domain<Value: Reshape>`. Both forms mean the same thing to
  `rustc`, but RustRover cannot resolve `Self` inside the nested form and then reports a false "type does not implement
  trait" error at every call that must prove such an implementation. Nested bindings on traits without such defaults
  (`Context<Type: DifferentiableType>`), equalities (`Domain<Type = ArrayType>`), and the supertrait or associated-type
  declarations of trait definitions (`trait X: Domain<Type: ScanType>`, `type Value: Value<Type = Self::Type>`) are
  unaffected and stay as they are.
- Declare the type-descriptor parameter before the value parameter in generic parameter lists (e.g.,
  `<T: Type, V: Value<Type = T>>`, not `<V, T>`). Likewise, declare a parameter type before the structure that is
  parameterized by it (e.g., `Parameterwise<P, S>` and `impl<P: Parameter, S: Parameterized<P>>`).
- Use `C` for generic parameters whose semantic role is a context or domain (e.g., `Context`, `StagingContext`,
  `BatchingContext`, `DifferentiationContext`, `Domain`, or `CompilationDomain`), and `D` for driver parameters. When
  a function accepts a driver, reserve `D` for that driver and use `C` for its context or domain; do not rename the
  driver to `Driver` to free `D` for a domain. If `C` or `D` would collide with an existing payload, constant, or
  capture parameter, rename that payload, constant, or capture parameter to a specific name such as `Constant`,
  `Capture`, or `Payload`.
- Within a bound list put lifetimes first (e.g., `T: 'static + Send + Sync`). Prefer standard traits in the order
  `Clone`, `Debug`, `Display`, `PartialEq`, `Eq`, `PartialOrd`, `Ord`, `Hash`, followed by `Type`, `Value`, `Typed`,
  `Parameter`, operation and transform traits, then capabilities. See the `PowOperation` derivative in
  [arithmetic.rs](../crates/ryft-core/src/operations/arithmetic.rs) for `ZeroLike + OneLike + Add + Sub + Mul`.
- `Type` requires `Clone + Debug + Display + PartialEq + Parameter`, so a `T: Type` bound already implies all of those.
  Never write `T: Parameter + PartialEq + Type` (or any subset). Just write `T: Type`.

## Ryft Types and Capabilities

- When an existing `ryft` abstraction already encodes a concept (for example, mesh axis types), do not introduce a
  parallel ad-hoc representation of the same concept in a new module. Derive semantics from the canonical abstraction
  and keep one source of truth. For type-member classification, check `ArrayMemberType`, `DimensionMemberType`,
  `ReferenceMemberType`, and conversion into `ArrayIrType` before adding an operation-specific enum or projection hook.
  Do not add an always-error projection implementation for a family merely to satisfy a generic operation bound.
- Do not add inherent type accessors that duplicate `Typed::r#type` (e.g., an inherent `r#type()` or `array_type()`
  returning `&T` on a concrete `Value`): call the `Typed`-provided `r#type()` directly. It returns `Cow::Borrowed` for
  concrete values, so it is a zero-cost borrow wrap; expression-position uses work through `Deref`, and a longer-lived
  reference is obtained by binding the `Cow` and calling `.as_ref()`.
- When a helper semantically belongs to an existing core type such as `Program`, prefer an associated function in the
  relevant `impl` block over a free function unless there is a clear reuse reason that truly spans multiple owners.
- Define context-dependent frontend APIs on the corresponding context or domain capability. Global convenience
  functions should recover the context from input values instead of taking an explicit context argument. Keep the
  explicit functions available for empty inputs and deliberate context selection.
- When a generic API is centered on a parameterized input or output family, prefer using that family's canonical
  reparameterized form (e.g., `Input::To<T>`) instead of introducing a separate generic metadata type that is
  only coupled by matching `ParameterStructure`s.

## Formatting & Naming

- Follow workspace formatting (i.e., `rustfmt.toml`): `max_width = 120`.
- Use a blank line between distinct steps of a function, including in tests and examples. For instance, separate
  setup, submission, and cleanup in a longer function, or independent scenarios in a test. Put the blank line before
  the comment that introduces the next step. Keep short, closely related statements together. Check this spacing
  when reviewing the diff, since `rustfmt` preserves most existing blank lines.
- Name a context or callable handle's shared implementation `<Owner>State`, using the owner's full type name
  (e.g., `PartialEvaluationContextState`), and use `state` for a named field holding it. State may include immutable
  configuration as well as mutable resources and execution bookkeeping. Use `<Owner>Payload` for the shared backing
  data of a value or descriptor (e.g., `ArrayTypePayload`) and `payload` for a named field holding it. Payloads may use
  copy-on-write updates while preserving value semantics. Status enums such as `TracerState` also appropriately use
  `State`.
- In `ryft-models`, name parent modules after model families (e.g., `inkling` and `gemma`). Throughout the workspace,
  separate model versions in snake case names (e.g., `inkling_2` and `gemma_4`), including experiment modules, Cargo
  targets, tests and environment variables. Preserve external spellings in checkpoint formats and URLs.
- Write numeric type suffixes without a separating underscore (e.g., `0f32`, `1.0f64`, and `2usize`, instead of `0_f32`,
  `1.0_f64`, or `2_usize`). Keep underscores used as digit separators where useful.
- Name types and functions after the values they handle or the work they do (e.g., `XlaArrayHandler`). Use `parameter`
  for a value visited by `Parameterized` and reserve `leaf` for explaining tree structures.
- Use full words for variable names and avoid abbreviations or shortened versions of words. Canonical mathematical
  function names that Rust's own standard library uses (e.g., `abs` as in `f64::abs`) count as full names and are
  preferred over spelled-out variants such as `absolute_value`. This also applies to names borrowed from external APIs:
  spell out abbreviations such as JAX's `prevent_cse` (e.g., as `optimization_barrier`, named for the mechanism, or
  `prevent_common_subexpression_elimination`), and mention the external name only in documentation.
- When a function-like call or macro invocation argument list spans multiple lines, include a trailing comma after the
  final argument.
- For canonical conversion helpers in `ryft`, prefer `from_*` naming even when the conversion is fallible and returns
  `Result<_, Error>`; reserve `try_from_*` for trait-based conversions or when an infallible `from_*` already exists.
- Use `require_*` for accessors that return an input or an error if it is absent. For example, `value()` returns an
  `Option` and `require_value(...)` returns a `Result`.
- Use `validate_*` for functions that check semantic or structural constraints and return an error on failure. On
  success, they can return `()` or the validated input. Reserve `check_*` for assertion-style macros and test oracles
  (e.g., `check_count!`, `check_gradient!`, and `check_operation_*!`).
- Always name the formatter argument `formatter` in `Display` and `Debug` implementations; do not use `f` or any other
  shorthand.
- When writing indentation into `std::fmt::Formatter`, prefer inline width-based formatting like
  `write!(formatter, "{:indentation$}", "")` over per-space loops or one-off helper functions.
- Use `r#type`, `r#await`, etc. when a reserved Rust keyword must be used as an identifier.
- Prefer just `size_of::<T>()` instead of `std::mem::size_of<T>()` and do not `use std::mem::size_of` as it is built in.
- In derive lists that include both `Copy` and `Clone`, list `Copy` before `Clone` and keep those two traits before
  any other derived traits.
- Place `#[allow(...)]` and `#[expect(...)]` attributes before the other attributes of their item (e.g.,
  `#[derive(...)]`, `#[cfg(...)]`, `#[inline]`, and `#[test]`), directly below the item's documentation comment.
  A code comment that explains the attribute stays directly above it.
- Precede every non-trivial declarative-macro branch with a concise code comment explaining the accepted public form
  or the internal generation role.

## Imports

Import items with `use` at the top of the module that uses them and refer to them by name in code, including in derives
and tests. Use an alias when names collide. Keep the sealing and macro hygiene exceptions below.

Group imports in the following order, with a blank line between groups. Use `std`, third-party crates, `crate::...`,
then `super::...`. The first segment after `crate` identifies the top-level module that owns an item. When
two facades have the same shortest path length, use the owning module (e.g., `Tag` from `crate::operations`).

- **Same Top-Level Module:** Use the full accessible defining path, even if a shorter facade exists. For example,
  `crate::arrays::addressing` imports `crate::arrays::types::arrays::ArrayType`. Import items defined directly in the
  shared module from that module. For a sibling's private submodule, use its nearest accessible intentional facade
  instead of widening visibility.
- **Different Top-Level Module:** Use the shortest re-export path by segment count. Named and glob re-exports in
  `mod.rs` both count. Prefer `crate::arrays::ArrayType` and `crate::programs::Typed`. Use the defining path only when
  no facade exports the item. Inside `ryft-core` and `ryft-kernels`, exclude crate-root re-exports, which serve
  downstream users. In crates with a named public root API such as `ryft-xla`, use `crate::{...}` where available.
- **Other Workspace Crate:** Use root re-exports when available (e.g., `ryft_core::Typed`, `ryft_pjrt::Event`),
  otherwise the shortest facade.
- **Tests:** Use `use super::*` for the owning module's items. Import other items by the same rules at the top of
  the test module and refer to them by name. Use an alias when names collide. Never write a top-level
  `#[cfg(test)] use`. An import or re-export that only tests need goes inside the owning `tests` module, and other
  test modules import shared helpers from there (e.g., `crate::lowering::tests::producer`).
- **Sealing Traits:** Keep `sealed::Sealed` or `private::Sealed` inline in bounds and implementations outside the
  sealing module. Do not import the sealing trait.
- **Enum Variants:** Qualify variants of locally defined enums with the enum name or `Self`. In state machines,
  qualify both the state and the input in patterns (e.g., `(GlmResponseState::Content, ResponsePiece::Text(text))`).
  This keeps the two roles clear when several enums have similarly named variants.

Group leaf imports from the same exact module, including aliases, in one brace group. Never nest brace groups
or combine imports across visibility or attribute boundaries (including `#[cfg]`). Keep variant imports such as
`use crate::arrays::DataType::{F32, F64};` separate beside the owning type's group. Nightly rustfmt enforces
`imports_granularity = "Module"`. Stable ignores it. Neither chooses the owning path. Do not add
`group_imports = "StdExternalCrate"` because it merges the `crate` and `super` groups.

Public API facades such as `ryft_core::compilation` and `ryft_xla::sessions` declare owned API submodules with
`pub mod` and re-export their public items through relative paths (e.g., `pub use types::{...}` in `arrays/mod.rs`).
Keep internal helpers and fields at their narrowest visibility.

### Macros

- Import crate-wide declarative macros from `crate::macros`. Keep a macro used only within one
  module and its descendants in that module. When a child needs it, import it from the owning module (e.g.,
  `use crate::renderers::impl_render_methods;`). A private `use` in the owner can make the macro available by path
  to its descendants.
- Invoke imported macros unqualified. Reserve `$crate::...` paths for hygienic references inside macro definitions.
- For macros that generate per-type implementations, accept one type per invocation and invoke the macro separately
  for each supported type instead of accepting a list of types.

## Error Handling

- For ordinary error enums with declarative variant messages, derive `thiserror::Error` instead of writing manual
  `Display` and `std::error::Error` implementations. Keep manual formatting only when the message requires genuinely
  procedural rendering.
- Do not silently discard fallible operations (e.g., `let _ = ...` on `Result`-returning code is disallowed).
- Use `?` for error propagation when the caller should decide what to do with the error.
- Use explicit `match`/`if let` when mapping to domain-specific errors.
- Construct errors inline at the failure site. Where practical, combine checks that share an error into one failure
  path. Keep formatting and backtrace capture lazy (e.g., with an inline closure in `ok_or_else` or `map_err`).
- Use `Result<_, Error>` with the crate-specific `Error` type as the return type for functions that can return errors.
- Colocate domain-specific error types with the module that owns the corresponding API and define those error enums
  immediately after the imports in that file. Use crate-level umbrella error types only for aggregation/wrapping.
- Error messages must start with lowercase text and must not end with trailing punctuation.
- In diagnostics, surround operation names, identifiers, types, attributes, command-line flags, and other literal code
  fragments with backticks, following Rust compiler conventions. Do not use single quotes for code references; reserve
  them for syntax that actually contains single quotes, such as character literals, lifetimes, or serialized formats.
- Use "compilation" or "JIT compilation" in diagnostic prose. Reserve lowercase `jit` for a backticked function name.
- Custom error variants typically carry a `message` and sometimes a `backtrace` via `Backtrace::capture().to_string()`.
- `unwrap()`/`expect()` are allowed only:
  - in tests, or
  - when enforcing internal invariants that were already validated or are contractually guaranteed.
- For invariants that can never fail by design (e.g., extraction right after a `check_count!`, a `NonZeroUsize` built
  from a clamped value, or lookups guaranteed by construction), use bare `unwrap()`. Reserve `expect(...)` with a
  message for conditions that are possible but unrecoverable (e.g., mutex poisoning).
- `Drop` implementations may use `expect(...)` when a cleanup failure is unrecoverable.

## Ownership & Lifetimes

- Preserve established lifetime roles like:
  - `'o`: owner/object lifetime,
  - `'c`: context/client lifetime in `ryft-mlir` and `ryft-pjrt`,
  - `'t`: thread pool lifetime in `ryft-mlir`, and
  - `'s`: store lifetime in `ryft-pjrt`.
- Name the lifetime of a borrow of an operation, object, or other owner `'o` (e.g., `ResidualProducer<'o, T>`, which
  borrows its producing operation), including in the types and higher-ranked bounds that carry it along. Do not use a
  generic `'a`.
- Use `PhantomData` to encode ownership/lifetime relationships explicitly.
- Follow the [code comment guidelines](documentation-guidelines.md#code-comments) for explicit `drop(...)` calls and
  bindings that keep guards alive.

## Concurrency & Caching

- Use `Once`, `OnceLock`, `LazyLock`, and `Mutex` for one-time initialization and thread-safe caching.
- Keep global registration operations idempotent and thread-safe.
