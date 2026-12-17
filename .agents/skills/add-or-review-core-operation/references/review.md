# Coverage and Final Review

For a new operation or a full operation review, record the complete coverage inventory in the task plan before
implementation or fixing findings. For a focused change or review, use the applicable checks for affected contracts and
consumers. A focused task needs neither a full inventory nor a separate reviewer. In read-only reviews, report findings
and needed verification without editing implementation code or tests.

## Coverage Inventory

Use an inventory with entries for the inspected implementation, its invariants, verification evidence, and remaining
uncertainty. Mark a case inapplicable only with a reason. Include:

- Payload, constructors/accessors, formatting, and public capability/provider APIs.
- Input/output type inference, region signatures, effects, placement, and validation contracts.
- Interpretation and eager/staged dispatch, including array IR members.
- Reference discharge, identity preservation, and aliasing/access contracts where applicable.
- Partial evaluation, known/unknown values, residuals, and deferred work.
- Batching, differentiation, and transposition, including their interactions.
- Family/bundle integration, backend conversions, lowering, and execution where present.
- Module/API documentation, implementation comments, and tests against repository conventions.

Read the repository's testing guidelines and identify the existing operation and capability patterns that apply. Do not
restrict the inventory to changed lines or previously reported issues. Choose meaningful cases for each rule rather than
mechanically testing every combination.

### Regions and Transform Boundaries

For region-carrying operations, include known, symbolic, and unknown inputs; eager and staged execution; selected and
unselected regions; observable effects and deferred work; zero outputs and structural zeros; static and bounded dynamic
extents; references and identity-bearing values; placement and manual variation; and nested transform
composition where supported.

Trace information across every transform boundary: values and types, region signatures, runtime extents, reference
identities, effects, derivative activity, and validation evidence. Verify both their producers and consumers; a locally
correct rule can still lose information at a boundary. Check direct context binding as well as validated program replay:
rewriting an operation must not bypass its original primitive contract. Matching primal signatures do not guarantee
matching compact derivative slots, and replaying separate regions into one scope must preserve local type identities.
Inspect supported and rejected cases, including empty, singleton, and disconnected inputs or outputs where meaningful.
Evaluate documented limitations and optimizations against their semantic consequences and the requested JAX parity;
their presence in comments is not justification for accepting them.

### Dynamic Extents and Ordered Checks

For changes to dynamic extents, verify shared runtime sizes and their nominal identities across calls, nested regions,
partial evaluation, differentiation, and lowering. Include empty axes, symbolic singleton sizes, repeated identities,
static refinements, and rejected incompatible signatures. Verify that mapped shape computations are rejected before
staging, while rectangular values with shared dynamic extents remain supported. Explicit dense-buffer kernels retain
separate size-array contracts; test their numerical and lowering behavior without introducing implicit ragged carriers.

For ordered validation dependencies, exercise both batching-before-differentiation and differentiation-before-batching,
then partially evaluate with unknown extents and known payloads or tangents. A guard whose own relationships are proven
can still transport earlier assertions; proof of its local types does not make that ordering dependency redundant.

### Shared Invariants and Evidence

After a finding exposes a shared invariant, audit all producers, consumers, and sibling implementations of that
invariant in the same pass. Add regressions at the owning boundary, not only at the operation that revealed the failure.

Compare the relevant rules with official JAX implementation sources and distinguish frontend conveniences from primitive
contracts. Validate deliberate extensions on their own semantics. Use existing tests as evidence, then identify
adversarial cases those tests do not exercise. Add focused regressions for changed behavior and material coverage gaps.
Tests involving non-termination or expensive execution must fail deterministically without running an unbounded
computation.

Passing tests or repairing discovered issues does not establish review completeness. Check off a behavior only after
inspecting its code and assessing the adequacy of its evidence. After edits, verify the actual final source and affected
backend behavior; an earlier compiled binary is evidence for the source it contains, not for later changes. Report
blocked verification and intentionally unsupported behavior explicitly instead of claiming exhaustive correctness or
complete parity.

## Independent Final Pass

For new operations and full reviews, independently check the complete requested surface after verification for
correctness, relevant JAX parity, and all repository conventions, including module/API documentation and tests. Use a
separate reviewer against the coverage inventory and final source. Provide the requirements and evidence, without
supplying prior conclusions when they would bias the review. For complex operations, delegate focused investigation to
separate subagents while keeping one shared inventory.

Resolve confirmed findings within the authorized scope, update their verification evidence, and revisit affected
inventory entries after every fix. Repeat the affected review and verification until the requested requirements are
satisfied, or report a concrete remaining blocker. In a read-only review, report confirmed findings and the needed
verification instead of applying fixes.

The final report must state verified outcomes and remaining limitations. Passing tests, repairing known issues, or a
final pass that finds nothing further does not establish that no undiscovered defects exist. Distinguish verified JAX
parity, deliberate extensions, unsupported behavior, and unavailable verification.
