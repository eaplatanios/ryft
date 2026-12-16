---
name: add-or-review-core-operation
description: >-
  Add, change, or review ryft-core operations, value capabilities, providers, and transform rules, including their
  backend integration. Use for operation correctness, JAX parity, and conventions; not for MLIR dialect wrappers.
---

# Add or Review Core Operations

Implement or review the requested `ryft-core` operation surface, including its public capability APIs, transforms,
and affected backends. Aim for at least the corresponding JAX primitive's functionality and correctness; record
unsupported behavior or unverified parity explicitly rather than treating the goal as a verified result.

## Start Here

Read repository [AGENTS.md](../../../AGENTS.md) for workflow and safeguards, the
[Rust conventions](../../rust-conventions.md) for code and imports, and the
[documentation guidelines](../../documentation-guidelines.md) for API documentation. Read the
[unit-testing guidelines](../../unit-testing-guidelines.md) before writing or revising tests. This skill owns the
additional core operation conventions; keep future operation-specific corrections here or in its references. Apply
the shared conventions to module documentation, public APIs, implementation comments, and tests alike.

Inspect the current source before choosing an implementation pattern. The useful starting points below are paths
relative to the repository root, not a requirement to read every file for every task:

| Concern                                                 | Source                                                                       |
|---------------------------------------------------------|------------------------------------------------------------------------------|
| Operation, provider, member, and projection contracts   | `crates/ryft-core/src/programs/operations.rs`                                |
| Interpretation and reference discharge                  | `crates/ryft-core/src/interpretation.rs`, `src/programs/references/`         |
| Capability universes and value dispatch                 | `crates/ryft-core/src/operations/mod.rs`, `src/programs/values.rs`           |
| Families, bundles, array IR values, and batch extents   | `crates/ryft-core/src/arrays/{operations,ir,batching}.rs`                    |
| Simple operations and tests                             | `crates/ryft-core/src/operations/arithmetic.rs`, especially `AddOperation`   |
| Construction and shape changes                          | `crates/ryft-core/src/operations/constants/`, `src/operations/manipulation/` |
| Shared production and testing macros                    | `crates/ryft-core/src/macros.rs`, `src/arrays/macros.rs`                     |
| Derives and capability projection generation            | `crates/ryft-macros/src/{operations,capabilities}.rs`                        |
| Transform contracts and replay                          | `crates/ryft-core/src/partial/`, `src/batching.rs`, `src/differentiation/`   |
| Backend conversion and lowering                         | `crates/ryft-xla/src/operations/`, `src/lowering/`                           |

In a row with a shortened `src/...` path, use the same crate as the first path. Confirm paths and contracts in the
current checkout; examples are implementation references, not permission to perpetuate a defect or stale convention.

Load the references that apply before editing:

- [Capabilities and Providers](references/capabilities.md): Used for capability APIs, universe bounds, providers,
  array IR projections, dispatch, generic transform-policy bounds, or backend value integration, including work
  outside operation modules.
- [Transform Invariants](references/transforms.md): Used for operation replay, reference validation, partial evaluation,
  batching, differentiation, transposition, sharding/manual variation, dynamic extents, or explicit dense-buffer kernel
  contracts.
- [Coverage and Final Review](references/review.md): Used for every operation addition or review, and for the affected
  behaviors of a scoped follow-up. Full operation reviews require the complete inventory, not just the reported bug.

## Operation Layout and Construction

Group each operation in this order, omitting only implementations that do not apply:

1. Its type-family contract trait (e.g., `ConditionType`, `ScanType`, or `WhileType`), if any, and built-in
   implementations, followed by any runtime domain or value contract that its rules require, if any (e.g.,
  `ScanInterpretationDomain` or `WhilePredicate`) and its implementations.
2. Its `*_OPERATION_NAME` constant.
3. Its operation type, inherent functions, and formatting implementations, followed by `Operation`,
   `ReferenceDischargeableOperation`, `InterpretableOperation` using the appropriate capability bound,
   `PartiallyEvaluatableOperation`, `BatchableOperation`, `DifferentiableOperation`, `TransposableOperation`,
   `MemberOperation`, and `MemberInterpretableOperation` implementations.
4. Its operation provider trait and implementations where relevant.
5. Its capability or frontend trait and implementations, preceded by its options types (e.g., `ScanOptions` or
   `WhileOptions`) and followed by its global function where one exists (e.g., `scan()` or `r#while()`). Order
   explicit context implementations as `EagerContext` for `Array`, `EagerContext` for `ArrayIrValue`,
   `ProjectedContext`, `StagingContext`, `PartialEvaluationContext`, `BatchingContext`, `DifferentiationContext`, and
   `TranspositionContext`.
6. The private machinery of its rules: `BatchingContext` implementations, private rule structs (e.g., `ScanJvp`), and
   free helper functions in call order.

Downstream customization points that bound public rule implementations (e.g., `ScanInterpretationDomain` and
`ResidualStorageOperation`) must be public, documented with what their blanket implementations cover and the coherence
limit that those impose, and re-exported through the module facades.

Keep shared blanket implementations and substantial helper submodules shared; do not duplicate them to reproduce
this ordering. Keep additional universe-specific implementations of a shared operation type and their tests in its
defining module rather than introducing a separate module solely for those implementations. Reuse existing production
and testing macros from `crate::macros` where applicable, following their current contracts and importing them
unqualified as required by the Rust conventions. For example, elementwise operations can use
`define_elementwise_operation!` and `define_elementwise_capability!` rather than restating shared boilerplate.

Keep operation-specific composition helpers private to their eager interpretation implementations. Reusable numerical
functionality with an independent contract belongs in a capability that makes choices such as axes and precision
explicit. Nest helpers owned by one rule at the beginning of that rule's function body. When a backend needs to trace
the same decomposition, reuse the interpretation rule rather than exposing a public composition helper. Use
`MemberInterpretableOperation` when the composition needs the parent array IR domain's dimension values internally,
even if its instruction boundary contains only arrays.

Prefer validated builders such as `ArrayType::with_sharding` over direct metadata field assignments when constructing
or updating operation output types, and propagate validation errors through existing conversions.

Keep operation payload fields private when constructors, builders, and accessors cover their callers. For a single
type-universe `PhantomData` marker, use the standard field documentation (adapted as needed):
``[`PhantomData`] marker tying this [`Operation`] to the [`Type`] universe in which it is valid.``

Interpolate operation names from their `*_OPERATION_NAME` constants in diagnostics and expected diagnostic messages.

## Terminology

Use "input" and "output" for values consumed and produced by Ryft operations, instructions, regions and programs,
including portable kernels and their handling in backend crates. Follow `Instruction::inputs`, `Instruction::outputs`,
`Operation::infer_output_types(.., input_types)` and `InputRegionProvenance::Input` in names, documentation, comments,
diagnostics and tests. Qualify the boundary when several appear together (e.g., "instruction input" and "region
input"). Use `input_ids` for identifiers when `inputs` holds the corresponding values.

Distinguish a declared kernel parameter from the inputs and outputs of the call. A read-write parameter contributes
both an input and an output. Use "buffer" for the storage and "slot" for a position in a particular calling convention.
Name lists by what each entry represents (e.g., `parameter_types` for one type per parameter and `buffer_types` for
one type per array buffer). Use "argument" for values passed to a function or native launch.

Keep established terminology for MLIR block arguments, MLIR operation operands and results, and native instruction
operands. Preserve specific roles and attributes defined by a specification (e.g., the `operand` input of StableHLO
`gather`, `scatter` and `ragged_all_to_all`, and `operand_batching_dims`). When describing the Ryft operation, use
"input" even if the underlying specification calls every input an operand. This includes XLA custom calls.

## Integration and Verification

For a new operation, trace the nearest analogous operation through exports, operation families, providers,
capability bundles, array IR lifting/projection, backend conversions, and lowering dispatch. Update the pieces
needed by the requested operation; a leaf implementation alone does not establish support. Keep explicit unsupported
paths and document their actual technical blockers. Review backend contracts as well as core type inference.

Follow the canonical primary test order, macros, and full-program rendering assertions in the
[Operations, Types, And Attributes testing guidance](../../unit-testing-guidelines.md#operations-types-and-attributes).
Use `arithmetic.rs` for simple operation layout and the nearest relevant operation for specialized cases. Keep
reference discharge, region contracts, sharding, and nested-transform regressions beside the behavior they verify.
Choose finite-difference oracles only where they express the derivative's intended contract.

Run source-matched verification appropriate to the change, starting with focused tests and the required affected
crate suites. Follow the testing guidelines' backend requirement when staged programs change (at least the
`ryft-xla --lib` suite) and the repository's macro integration requirement when a core contract consumed by derives
changes. Use the repository's 600-second command limits and memory/concurrency safeguards. Do not substitute a
successful type check or an earlier binary for execution of the final changed behavior.

Finish with the independent review in [Coverage and final review](references/review.md). Report the implemented or
reviewed surface, verification evidence, and remaining limitations without claiming exhaustive correctness.
