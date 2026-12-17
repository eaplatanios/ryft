---
name: add-mlir-dialect
description: >-
  Add, extend or review typed MLIR dialect wrappers, registration, passes and native shims in Ryft.
  Use for the dialect surface of an upgrade. Core operation rules have their own skill.
---

# MLIR Dialect Support

Work under `crates/ryft-mlir/src/dialects/`. Follow the [MLIR rules](../../../crates/ryft-mlir/AGENTS.md) for
ownership, context guards and collection APIs, the [FFI conventions](../../ffi-conventions.md) for native wrappers
and the applicable [shared conventions](../../../AGENTS.md#shared-conventions).

## Establish the Pinned Surface

- For a focused extension or review, inspect the requested definitions and their dependencies. For a new dialect
  or a claim of complete coverage, inventory all pinned attributes, types, concrete operations and passes. Expand
  includes and exclude only abstract or base operation classes from the concrete count. Record implemented items,
  deliberately unsupported items and concrete blockers. A working subset establishes only partial support.
- Inspect `stable_hlo` and `gpu` for existing attribute/type wrappers, operation traits, constructors, registration,
  and tests. Use current conventions when an older example is incomplete; examples do not override the requirements.
- Identify the actual upstream revision used by the repository and inspect that dialect's TableGen definitions,
  implementation, C API, and official documentation. Follow the dialect's owning project when it lives outside LLVM.
  Do not infer the pinned contract from current upstream documentation alone.
- For operations, audit arguments, results, regions, attributes/properties, segment-size traits, builders and typing
  constraints before selecting the Rust API. In a coverage inventory, include registration, wrapper exports, native
  availability and tests. Declarations alone do not establish support.

## Module and Wrapper Design

- Use a dialect directory with `mod.rs`, `attributes.rs`, `types.rs`, `operations.rs`, and `passes.rs` as applicable.
  Large operation families may use an `operations/` module like StableHLO. Do not leave a non-trivial dialect as a
  flat one-off module or add empty files for surfaces the dialect does not have.
- Prefer the existing `mlir_subtype_trait_impls!`, `mlir_op!`, `mlir_op_trait!`, operation helper, and pass macros.
  Keep paired owned/reference operation types consistent. Write each operation trait and its `mlir_op!` and
  `mlir_op_trait!` declarations explicitly; do not create dialect-local macros that generate wrapper traits.
- Define a special-purpose trait for every operation, exposing its specific attributes, operands, results, and
  regions. Do not stop at a generic wrapper or empty marker trait when the pinned definition provides named APIs.
- Add `DialectHandle::<dialect>()` and dialect-level registration/loading tests whenever a native C API handle exists
  or a small native shim can provide one. Prefer that typed handle over by-name registry fallbacks. Load the dialect
  before constructing dialect-specific entities where required for safety, parsing, or verification.
- Put `location` last in operation constructors and use `L: Location<'c, 't>`.
- Colocate public operation attribute-name constants immediately above the first operation trait, constructor, or
  macro-generated operation group using them. A shared constant belongs before its first user, not in a block of
  unrelated attribute names at the top of the file.
- Inline operation-specific attribute, segment, and async-token access logic in the owning trait or constructor
  unless a helper is genuinely shared across dialect modules. Avoid tiny helpers for attribute casts or extraction,
  segment-size extraction, operand slicing, scalar/array attribute construction, or generic builder setup.
- For a single operand/result in a segment, use `dense_integer_32_array_attribute_segment_range(...)` and validate
  the returned range length explicitly. `dense_integer_32_array_attribute_usize_value(...)` returns the segment
  length, not its start, and must not serve as a flat operand/result index.
- Prefix remaining dialect-local declarative macros with the dialect/module prefix, such as `gpu_`, unless they are
  intentionally shared across dialect modules.

When a native C API is missing or text rendering/parsing would otherwise implement a custom attribute/type, read
[Native Dialect Shims](references/native-shims.md). Follow the existing GPU implementation for direct native
construction and access rather than adding round-trip parsing overhead.

## Documentation

Explain each operation's semantics, include a `# Example` with its MLIR rendering, and link to the precise official
operation documentation. Constructor documentation links back to the operation semantics and explains non-obvious
arguments using the repository's `# Parameters` style. Use lists for operands/results rather than Markdown tables.
Do not add boilerplate Rust constructor examples unless calling the API is non-obvious. Document dialect scope and
concrete unsupported surfaces accurately rather than claiming support from the existence of wrapper declarations.

## Tests and Verification

Use the [shared wrapper checks](../../unit-testing-guidelines.md#mlir-wrappers) for construction, ownership, detached
accessors, equality, rendering, casts and parser coverage. Follow definition order and keep each item's tests together.

- Group attribute and type tests by behavior as in StableHLO and GPU. Reuse shared helpers and cover the dialect's
  own accessors. Include parsing for types. Add edge cases beside the primary coverage.
- Give each concrete operation a focused primary test. Build the smallest valid containing module with typed
  constructors. Verify the module and compare the complete canonical `module.to_string()` with `indoc!` and
  `pretty_assertions::assert_eq`. Parse and walk a module only when no constructor exists or parsing itself is under
  test. Inline trivial context and registry setup.
- For dialect registration, check the typed namespace, registry insertion, context registration, loading and
  repeated-load identity.

For behavior changes, run scoped dialect tests and the [affected suites](../../unit-testing-guidelines.md#verification)
against final source. Apply [root verification](../../../AGENTS.md#verification) for timeouts, prose and mechanical
edits. For a new symbol, [link a consumer](references/native-shims.md#verify-the-native-boundary) against the rebuilt
artifact. A type check against an old binary cannot verify a new symbol. For OpenXLA, PJRT or MLIR upgrades follow
[upgrade-xla](../upgrade-xla/SKILL.md). Adding a wrapper alone grants no upgrade or publication authority.

Compare the requested surface against wrappers, exports, tests and native symbols. Report coverage, evidence,
unsupported pieces and blocked checks.
