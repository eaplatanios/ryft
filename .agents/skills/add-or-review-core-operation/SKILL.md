---
name: add-or-review-core-operation
description: >-
  Add, change or review Ryft core operations, capabilities, providers, transform rules and their backend integration.
  Use for primitive semantics and JAX parity. MLIR dialect wrappers have their own skill.
---

# Add or Review Core Operations

Follow the [repository conventions](../../../AGENTS.md#shared-conventions) for the affected code, docs and tests.
For operations with a JAX counterpart, aim for at least the primitive's functionality and correctness.
Distinguish verified parity, deliberate extensions, unsupported cases and unverified behavior.

## Choose the Scope

- **New Operation or Full Review:** Start with the [coverage inventory](references/review.md#coverage-inventory).
  Check [layout and construction](references/construction.md), integration, transforms, documentation and tests.
  Finish with the [independent final pass](references/review.md#independent-final-pass).
- **Focused Change or Review:** Trace the affected invariant through its producers and consumers. Apply the relevant
  [coverage checks](references/review.md) to those paths. Use the construction reference for changes to operation
  layout, constructors, composition, diagnostics or public customization points. Keep the review within scope.
- **Mechanical Rename, Move or Prose Edit:** Follow [root verification](../../../AGENTS.md#verification) and the
  conventions for the affected surface. No coverage inventory or independent operation review is needed.
- **Terminology Only:** For program, instruction or portable kernel wording in any backend, use
  [terminology](#terminology) directly.

Read the matching references even when the implementation lives outside `operations/`.

- [Capabilities and Providers](references/capabilities.md) covers capability APIs, universe bounds, providers,
  array IR projections, dispatch, generic transform-policy bounds and backend value integration.
- [Transform Invariants](references/transforms.md) covers operation replay, reference validation, partial evaluation,
  batching, differentiation, transposition, sharding/manual variation, dynamic extents, or explicit dense-buffer kernel
  contracts.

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

For tests, follow the [core operation conventions](../../unit-testing-guidelines.md#core-operations) for primary test
order, macros and full-program assertions. Keep reference discharge, region contracts, sharding and nested transforms
beside the behavior they verify. Use finite differences only when they express the intended derivative.

For behavior changes, run focused tests and the [affected suites](../../unit-testing-guidelines.md#verification)
against the final source. Changes to staged programs require backend tests, including `ryft-xla --lib`. Follow the
[root rules](../../../AGENTS.md#verification) for derive integration tests, command limits and memory use. Report
the surface covered, verification evidence and remaining limitations.

## Source Map

Start in `crates/ryft-core/src/` for the following contracts. Check current definitions before copying a pattern.

| Concern                                              | Source                                               |
|------------------------------------------------------|------------------------------------------------------|
| Operations, providers, members and projections       | `programs/operations.rs`                             |
| Interpretation and reference discharge               | `interpretation.rs`, `programs/references/`          |
| Capability universes and value dispatch              | `operations/mod.rs`, `programs/values.rs`            |
| Families, bundles, array IR values and batch extents | `arrays/{operations,ir,batching}.rs`                 |
| Simple operations and tests                          | `operations/arithmetic.rs`, especially `AddOperation` |
| Construction and shape changes                       | `operations/constants/`, `operations/manipulation/`  |
| Shared production and testing macros                 | `macros.rs`, `arrays/macros.rs`                      |
| Transform contracts and replay                       | `partial/`, `batching.rs`, `differentiation/`        |

For derives and capability projections, see `crates/ryft-macros/src/{operations,capabilities}.rs`. For backend
conversion and lowering, see `crates/ryft-xla/src/operations/` and `crates/ryft-xla/src/lowering/`.
