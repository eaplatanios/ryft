# Ryft Unit Testing Guidelines

Use these conventions when adding, changing or reviewing tests. Follow the [Rust conventions](rust-conventions.md)
for test code and the [root verification rules](../AGENTS.md#verification) for scope, command timeouts and resource
limits. Choose the sections for the behavior under test.

## Test Ownership and Order

- Prefer unit tests whenever they can cover the behavior. Add an integration test under a crate's `tests/` directory
  only for what a unit test cannot reach, such as a derive macro used from another crate. Device tests are unit tests
  too, with an `#[ignore = "requires ..."]` reason and the feature gate that their dependencies need.
- Keep unit tests colocated in the owning module under `#[cfg(test)] mod tests`. Make colocated module tests primarily
  cover behavior implemented in that module; move incidental downstream behavior coverage to the operation, transform,
  or helper module that owns it. When moving an implementation, move its owning tests and any exclusive fixtures with
  it, and update their names and order to follow the destination API. Keep shared integration fixtures with their owner.
  When splitting production modules, put their tests in each owning source file's inline `tests` module rather than
  creating a parallel `tests/` subtree. Keep helpers shared by those modules in the inline `tests` module of their
  parent's `mod.rs`, with the narrowest visibility needed by actual consumers.
- Order a module's unit tests by the production API surface they cover, following the production definitions' order.
  Give each public function a primary test named `test_<owning_type>_<function>` (e.g.,
  `test_program_discharge_references`). Place additional edge-case tests immediately after that primary test and suffix
  their names with the behavior they cover. Do not replace API-oriented primary tests with broad scenario-oriented
  tests, and do not combine several public functions into one test merely because they share setup.
- Cover every new or changed behavior with deterministic tests and explicit assertions.
- Use the `test_` prefix for all unit tests. Follow the [specialized test order](#operations-types-and-attributes)
  for core operations and dialect wrappers.
- When replacing a directly tested helper with another helper, retain direct owner-module coverage for the replacement
  instead of relying only on downstream tests that exercise it incidentally.
- Keep test-only instrumentation out of production types and functions. Prefer observing existing behavior through
  test fixtures (e.g., counting operation queries) and inspecting actual caches in colocated tests instead of adding
  conditional counter fields or increments to production analysis. Do not add `cfg(test)` execution hooks solely to
  count function calls, allocations, or internal work. Define shared test-only types, state, and injection
  setters directly in the owning inline `tests` module, and let any required `cfg(test)` execution hooks call those
  helpers. Keep test support out of production facade re-exports and inherent APIs.

## Structure

- Keep setup local and explicit. A single test may cover a normal path plus nearby edge cases when they share the same
  setup and read better together.
- In a test that covers several related behavior groups, use concise comments to identify what each group verifies.
  Explain the semantic contract or edge case rather than restating individual assertions.
- Use `pub(crate) mod tests` only when the module intentionally exposes shared test helpers to sibling modules.
  When only the module's own descendants (e.g., the submodules of a `mod.rs`) use its helpers, keep `mod tests`
  private and mark the helpers `pub(super)`, which is the narrowest visibility that reaches those descendants.
- Put local test helpers near the top of the test module, before the first `#[test]`.
- Define test-only types inside the single test that uses them; keep module-level test types for shared test fixtures.
- Inline a type alias used by only one test. When the same alias is used by multiple tests, define it once near the top
  of the owning test module. Use a more specific name when `TestValue` or `TestOperation` would collide with another
  test fixture in that module.
- Prefer one focused test per behavior family. Avoid broad omnibus tests unless the setup cost is high and the behavior
  is naturally exercised as one scenario.
- Prefer flat sequences of explicit assertions over local helper closures or loops. Compact table or array loops are
  acceptable for exhaustive enum and conversion roundtrips when every case uses the same assertion shape.
- Inline trivial type constructors or one-line setup expressions when a helper would only hide simple test intent.

## Imports

Import dependencies at the top of the test module, following [Rust import ownership](rust-conventions.md#imports).
Keep imports out of individual tests and helpers. Use only the helpers and types the module needs.

## Assertions

- Prefer exact values with `assert_eq!` and `assert_ne!`. Use `pretty_assertions::assert_eq` for strings, rendered IR,
  maps, vectors and larger structs where readable diffs matter. Use `indoc::indoc` for multiline expected text,
  including programs, StableHLO and HLO. Reserve `.contains(...)` for unstable context added by a dependency or backend.
- For `Result` success paths, prefer `assert_eq!(operation(), Ok(expected))` when the expected value is stable.
- For tests that exercise downstream validation or projection logic, construct inputs that satisfy upstream builder
  invariants. Use malformed input programs only in tests that assert those malformed-program errors directly.
- Assert the concrete error variant and exact Ryft-owned message with a guard. Follow the
  [diagnostic conventions](rust-conventions.md#error-handling).

  ```rust
  assert!(matches!(
      operation(),
      Err(Error::InvalidArgument { message, .. }) if message == "precise lowercase message",
  ));
  ```

- Assert both `Display` and `Debug` for user-facing wrappers when those implementations are part of the public surface.
- For equality and hashing behavior, test self-equality, inequality against distinct handles or values, and map lookup
  behavior when `Hash` is implemented.
- For collection-returning APIs, assert collection order with `collect::<Vec<_>>()` when order is part of the contract.
- For fallible backend-dependent APIs, assert the acceptable error variants with `matches!` and only run success-path
  assertions after checking the result is `Ok`.

## Operations, Types, and Attributes

### Core Operations

- Use `ryft_core::arrays::Array` as the concrete eager value for operation, program, and transform coverage.
  Use rank-0 arrays when testing scalar-shaped behavior. Introduce a narrower test-only value family only when a
  test genuinely verifies universe-neutral machinery and using arrays would obscure that contract. `Array` owns checked
  physical bytes and exposes typed logical decoding, so value-level tests can and should assert exact element data
  types, complex values, and exact low-precision floating-point encodings rather than `f64` approximations.
- Use the `check_gradient!` macro from `ryft_core::macros` as the finite-difference oracle for array-valued gradient
  rules, including functions over rank-0 arrays.
- Use `TestRegionOperation` for tests that specifically isolate region-carrying program machinery.
- For simple operations, order primary tests as `test_<operation>`, `test_<operation>_type_inference`,
  `test_<operation>_interpretation` using `Array` values, `test_<operation>_partial_evaluation`,
  `test_<operation>_batching`, `test_<operation>_differentiation`, and `test_<operation>_transposition`, where those
  behaviors apply. Use `operations/arithmetic.rs` as the reference layout. Keep substantial edge cases beside the
  corresponding primary test, including specialized sharding behavior, dynamic-index transforms, backend kernels,
  and nested transformation composition, and test independently useful public helper types separately.
- Use default or unknown locations for ordinary operation tests. Use specific file locations only when location
  behavior itself matters.
- For operation constructor tests, verify the containing operation or module, then compare the complete rendered
  output with `indoc!` and `pretty_assertions::assert_eq`.
- Test operations individually where possible. Prefer full-string equality assertions over partial `.contains(...)`
  checks for rendered IR.
- When a test stages or transforms a program, assert its complete rendering (i.e., `program.to_string()` against an
  `indoc!` string) rather than lists of operation names, individual instructions, or the payload of one found
  instruction. The full rendering also pins types, shardings, and any dead or extra instructions that partial
  checks miss.
- Use our operation testing macros wherever possible/applicable: `check_operation_type_inference!`,
  `check_operation_partial_evaluation!`, `check_operation_batching!`, `check_operation_differentiation!`,
  and `check_operation_transposition!`.
- When the inputs identify the execution domain, prefer `batch` and the builder returned by `differentiate_at(input)`.
  Use its `jvp`, `vjp`, `linearize`, `value_and_gradient`, `jacobian_forward` and `jacobian_reverse` functions as
  appropriate. See `test_jacobian_forward` in the [Jacobian tests](../crates/ryft-core/src/differentiation/jacobian.rs).
  Keep explicit contexts for custom domains, context-specific state, empty inputs, direct operation rules and
  program transformations.
- Use `check_operation_differentiation!` only when the operation's declared derivative must agree with a finite
  difference estimate of its primal semantics. Keep explicit transform tests for gradient barriers, discrete outputs,
  custom derivatives, and other intentionally overridden differentiation rules.
- Use `check_operation_type_inference!` for exact regionless operation type-inference cases. Keep explicit assertions
  for field-level metadata projections and operations whose inference contract depends on attached region interfaces.
- Use the `@elementwise @unary` and `@elementwise @binary` selectors of `check_operation_type_inference!` for
  operation-owned element-data-type cases. Keep shared broadcasting, layout, and metadata behavior in the central
  `ElementwiseOperation` tests, and keep specialized reduction-state behavior beside the operation that owns it.
- Keep per-operation tests focused on semantics selected or implemented by that operation. Test shared declarative
  macro rendering, arity validation, and generated formatting centrally rather than repeating those checks for every
  macro-generated operation.

### MLIR Wrappers

For dialect-specific coverage, follow the [dialect skill](skills/add-mlir-dialect/SKILL.md#tests-and-verification).

- Create the smallest valid context/module/function/block that exercises the behavior under test.
- Load MLIR dialects before constructing dialect-specific entities when the dialect is required for parsing,
  construction, or verification.
- When testing operation accessors, assert operands, results, attributes, properties, and collection lengths before
  inserting the operation into a final block if detached-operation behavior matters.
- For wrapper hierarchies, cover construction, context ownership, accessor values, equality within one context,
  inequality for different values, inequality across contexts, display/debug rendering, and upcast/downcast behavior.
- For parsing APIs, include one valid parse and one invalid parse when the API exposes a fallible parser.
- Dump-style tests may only assert that `dump()` runs without crashing when stderr capture is not available. Add a
  short comment explaining that limitation.

## Backend and Platform Behavior

- Use shared platform helpers for platform/backend-specific tests. In crates with a macro like `test_for_each_platform!`
  for PJRT, for example, use that macro for behavior that should work across enabled backends.
- Match on explicit platform identifiers for documented backend differences instead of hiding them behind broad
  `.is_ok()` assertions.
- Keep backend expectations concrete. For example, one backend may return `Unimplemented` for an API while another
  returns concrete metadata; assert those differences directly.
- Use CPU-only helpers for CPU-specific behavior and broader platform helpers for cross-backend behavior.
- Do not manually load backend plugins or clients when a crate-level test helper already exists.

## FFI, Unsafe, and Asynchronous Behavior

- For C API wrapper constructors, include null-pointer coverage next to successful construction tests.
- For unsafe wrapper APIs, make the unsafe call visible in the assertion and pair it with a safe API assertion
  when possible.
- For serialization, deserialization, proto, C API, and string conversions, test roundtrips with stable expected values.
- For asynchronous operations, await the returned event, future or completion handle before asserting final state or
  output contents or invoking dependent callbacks.
- For transfer tests, assert both data movement and completion state. Verify failure paths by injecting a concrete
  `Error` and matching the resulting variant and message.
- For callback tests, use deterministic counters or flags and bounded waits; avoid sleeps without an explicit deadline.

## Test Data

- Keep data small and literal unless the behavior requires a larger payload, such as a long-running execution
  used to test cancellation or poisoning.
- Use concrete byte arrays for host/device transfer tests so that the expected contents are unambiguous.
- Use `to_ne_bytes()` when constructing typed device buffers from scalar values consumed as native-endian bytes.
- Use `HashMap::from([...])` for small expected maps.
- Sort generated vectors before comparison when the API being tested does not guarantee a stable ordering.
- Colocate constants with the local test type that owns their semantics, such as associated constants on test-only
  operation structs.
- Use OS-assigned loopback ports for local networking or distributed-runtime tests instead of hardcoded ports.

## Helper Extraction

- Reuse existing helpers for clients, plugins, contexts, backends and fixtures. Extract helpers for repeated semantic
  contracts and keep simple setup inline.
- Add reusable helpers to the crate root `tests` module when they are broadly useful across the crate.
- Add narrow helpers to the local `tests` module when they only support one module or closely related sibling modules.
- Prefer helper functions or declarative macros when similar test patterns repeat meaningfully.
- Do not extract a helper just to shorten two nearby assertions if the helper would hide simple test intent.

## Verification

- For test-only changes, run `cargo fmt --check` and the scoped crate test command that covers the changed tests.
- Prefer targeted tests first when iterating, then run the affected crate `--lib` suite before handoff when behavior or
  shared helpers changed.
- For dependency, FFI, OpenXLA, PJRT, MLIR, or runtime-attribute upgrade work, do not stop at smoke tests once core
  crate code has changed. Run the full affected crate `--lib` unit suites so printer-format churn, runtime-attribute
  drift, and environment-sensitive assumptions are caught before handoff.
- Use enabled backend features only when the changed behavior depends on them.
- When changing what `ryft-core` transforms (e.g., batching, differentiation, tracing) stage into programs (e.g.,
  operand shapes, inserted or elided operations) also run the backend crate test suites (at least
  `cargo test -p ryft-xla --lib`), not just `ryft-core`. Backend lowerings impose stricter contracts than `ryft-core`
  type inference. For example, StableHLO elementwise operations require shape-congruent operands with no implicit
  broadcasting, so an "optimization" that elides a staged `BroadcastInDim` can pass every `ryft-core` test and still
  break XLA lowering.
