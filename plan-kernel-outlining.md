# General-purpose kernel outlining in Ryft

[Stages](#delivery-sequence) · [Qualification](#qualification-and-adoption) · [Estimates](#size-estimate) ·
[Files](#estimates-by-file) · [Inference readiness](#inference-readiness-and-open-qualification)

**Goal.** Let an author write an ordinary Ryft computation once and ask Ryft to generate, check and measure
implementations of useful parts of it. Keep the original program available for execution. An author can still supply a
`#[kernel]` implementation, pin a compiler, limit search or disable discovery. The unit of selection is the complete
caller-visible computation, including any operations that stay in XLA.

**First delivery.** Replace a product inside a larger program, then generate a kernel for a new pointwise
expression. These two steps exercise the two new compiler capabilities independently. Stages 3 and 4 extend what a
single kernel can compute. Prioritize Stages 5 and 6 when traces show expensive intermediate arrays,
launches or communication. The [inference work](plan-inference.md#single-worker-service-prerequisites) can proceed in
parallel with all six stages.

## Starting point

[Discovery](crates/ryft-xla/src/kernels/selection.rs) currently stages the ordinary function once. A request through
`KernelRegion::discover("automatic", binding)` occupies one alternative slot. The recognizer examines the entire
final flat program. It can select either `KernelPattern::MatrixProduct` or `KernelPattern::ScaledScores`. Both lead
to existing, hand-authored portable definitions. The matcher checks a pure static region with default placement and
precision, `BF16` operands, `F32` accumulation, complete 32 × 64 output tiles and depth 16, 32, 64 or 128. Scaled
scores accept a transpose of the keys or the equivalent contraction, followed by an `F32` scalar multiply.

The B200 comparison gives a useful control. In 192 pairs of searches the explicit and discovered alternatives shared
executable keys and had distinct selection identities. The ordinary implementation won 372 of 384 searches. The other
12 wins were all for 1,024 × 1,024 products at depth 128. Discovery passed the comparison against the explicit kernel
in 60 of 64 cases, including all eight primary depth-64 comparisons with fixed CPU placement. The inputs had exactly
representable products, sums and scales. Neither general numerical equivalence nor a general speed advantage follows.

### Running example

Take `Q[64,32]` and `K[128,32]` in `BF16`, a scalar scale and a length-128 bias in `F32`. The dot accumulates into
`F32`. The notation below abbreviates ordinary operations. The reduction dimension is the last dimension.

```text
scores = dot(Q, transpose(K)) * scale
logits = scores + broadcast(bias)
weights = exp(logits - broadcast(max(logits)))
probabilities = weights / broadcast(sum(weights))
```

| Stage | What the compiler can propose for this example                                                            |
|------:|-----------------------------------------------------------------------------------------------------------|
|     1 | Replace just the scaled scores. Keep the bias and normalization in the enclosing program.                 |
|     2 | Generate the bias addition or the subtraction and exponential as one pointwise expression per tile.       |
|     3 | Apply the scale and bias after accumulation in the matrix kernel.                                         |
|     4 | Generate row softmax, preserving the two reductions and their data dependencies.                          |
|     5 | Compare a row kept by one worker with a split that writes logits and a second kernel that reads them.     |
|     6 | Give persistent workers independent rows. Separately test a program with an explicit gather before a dot. |

Add a second return of `scores`. Stage 1 can still supply both users. Stage 3 must return the original scores as well
as logits, leave the bias outside, or decline. Recomputing an intermediate, silently dropping a use or deriving scores
by subtracting the bias would change the cost or the semantics. An outlining decision must account for every use.

## Ownership and contracts

- **`ryft-xla` owns the caller.** Work on the final `FlatProgram<Session>` from `lifted_program()` after ordinary
  transformations. Rewrite a fresh copy before lowering each candidate. Keep the source trace and any already
  lowered reference immutable. Preserve the public signature, the logical boundary including captures and hidden
  state, and the mapping to executable slots. Reject unsupported boundaries before rewriting. No global optimization
  pass runs on unrelated XLA compilations.
- **`ryft-kernels` owns portable generation.** Project supported operations, attributes, array types and operand
  positions into a checked computation using existing Ryft operation payloads. Keep tile mappings, storage and
  scheduling separate from its mathematical meaning. Emit an ordinary `KernelDefinition` through
  [`KernelDefinition::trace`](crates/ryft-kernels/src/calls.rs) and the same capabilities used by `#[kernel]`.
  Reuse the verifier, interpreter, serialization and compiler interfaces. Keep `KernelPattern` for the named forms.
  New compositions need neither a variant per expression nor a Rust source generator.
- **The backend owns feasibility.** Ask for the actual target, supported operations, resource limits and applied
  settings. Qualify cuTile first, then the supported Triton subset and applicable Mosaic GPU paths. A backend may
  reject a proposal. Keep CUDA, XLA, Python and benchmark dependencies out of the portable production crate.
- **The selector owns publication.** Use the existing [contract and catalog](crates/ryft-kernels/src/contracts.rs).
  Preserve the current whole-region behavior by default. Let `KernelSelectionOptions` constrain discovery to named
  subgraphs or enable generation with explicit limits. Keep one proposal per discovery request initially. Charge every
  compiled whole program against the same budget. Admit the reference and explicit alternatives first and preserve
  declaration order for ties. Never retrace the user's closure to try another schedule.
- **Reports must explain the choice.** Preserve `KernelCandidateReport::pattern()` for the single named pattern.
  Add ordered details for each proposed region, including source locations, input and output positions, operations,
  tile choices, applied settings, storage, cost estimates, budget consumption and a specific reason for each rejection.
  Bound report size and count omitted proposals. Distinguish a missed pattern, a failed proof, an unsupported target,
  a numerical failure, an exhausted search and a measured loss.
- **Separate identities.** Include the original semantic key, ordered boundary maps, constants, proof and generator
  versions, numerical contract, search policy, target and applicable group facts in selection records. Validate them
  against live facts on reload. Key executable reuse by the complete rewritten program and effective compilation
  settings. The direct-kernel shortcut only applies to an entire direct call with the same ordered arguments.
  Invalidate old evidence on schema or proof changes. Keep executable sharing when emitted programs agree.

Start with static dense arrays and pure, straight-line entry computations. A length or mask in a fixed buffer is data.
An unbound extent, hidden reference, updated input, guard dependency, unsupported placement, user-defined derivative
region, nested control flow or unresolved transform obligation is a reason to decline. Do not move operations through
an assertion or silently drop an effect. Stage 4 admits specific reductions. Stage 6 admits a narrowly specified
collective boundary. Arbitrary stateful programs, dynamic allocation, recursive control flow and multi-host protocols
remain outside this estimate.

## Delivery sequence

| Stage | Deliverable                         | Requires           | First comparison                                  |
|------:|-------------------------------------|--------------------|---------------------------------------------------|
|     1 | Subgraph extraction and replacement | Existing discovery | Embedded scaled scores versus explicit call       |
|     2 | Generic pointwise fusion            | 1                  | Broadcast, activation and residual                |
|     3 | Matrix multiplication fusion        | 1–2                | Transformed inputs and a product with an epilogue |
|     4 | Reduction synthesis                 | 1–2                | Normalization and softmax                         |
|     5 | Multi-operation scheduling          | 3–4                | Split versus fused score normalization            |
|     6 | Automatic megakernel formation      | 5                  | Persistent local chain, then gather and product   |

Stages 3 and 4 can proceed independently once the pointwise representation and boundary checks are stable. Each stage
has a functional exit and a separate [adoption decision](#qualification-and-adoption). Record an unsupported
combination or a performance loss explicitly. A skipped hardware run leaves the corresponding exit open.

### Stage 1. Subgraph extraction and replacement

- [ ] Index each atom's defining instruction, users, type dependencies, program output positions and provenance.
      Include repeated operands, constants, repeated results and unused inputs. Walk backward from candidate sinks in
      a stable order. Restrict the first matches to the two existing patterns and keep their current proof rules.
- [ ] Compute the ordered external inputs and all values used outside a proposed set of instructions. Preserve operand
      multiplicity through an explicit map. Define a legal insertion point after every external producer and before
      every outside user. Reject an empty interval or a dependency that leaves the set and re-enters it. Allow
      unrelated interleaved pure instructions. Reject an escaping internal result the replacement cannot return.
- [ ] Extract a validated local signature and match the local computation against it. The outer contract may have a
      different arity and operand order. Use [liveness](crates/ryft-core/src/programs/programs.rs) as a check.
      `Program::into_filtered` preserves observable work and can prune inputs, so it cannot by itself prove a cut.
- [ ] Rebuild a fresh entry with checked [`ProgramBuilder` operations](crates/ryft-core/src/programs/builders.rs).
      Use [`kernel_program`](crates/ryft-xla/src/kernels/staging.rs) and `splice_program` to bind the local arguments
      and freshen internal type identities. Remap untouched instructions, constants, provenance and outputs. Validate
      the rebuilt signature, effects, reference accesses, aliases and donation flags before lowering. Reuse ordinary
      tracer replay where a staged function is needed. Keep this policy local to XLA.
- [ ] Start with one replacement per candidate. Order overlapping matches deterministically, recording alternatives
      skipped for budget or interference. Compare the entire rewritten program to the reference, including operations
      after the kernel call. Retain the existing whole-region path as a regression control.
- [ ] Exercise an embedded product, both key orientations, intervening independent work, a permuted caller signature,
      two consumers of a result, a second use of an internal product, overlapping matches, a cycle and an unchanged
      sibling result. Mutate precision, effects, guards, aliases, captures, layouts and type identities one at a time.
      Verify no reference mutation on failure and no accidental deduplication of different surrounding programs.

**Exit.** Run both named patterns inside larger programs on the host and on B200, with explicit and ordinary controls.
Show the replacement at the intended position, unchanged outputs after reload and exactly one ordinary trace. Include
a case where replacing the product could prevent XLA from fusing a subsequent operation. Report any loss.

### Stage 2. Generic pointwise fusion

- [ ] Translate eligible straight-line dataflow to a typed, ordered expression graph. Store existing operation
      attributes, literal bits, input indices and types. Validate every edge, result and constant before generation.
      Begin with addition, subtraction, multiplication, division, negation, extrema, comparison, selection, conversion,
      exponential and explicit broadcasting. Add square root and reciprocal square root for normalization. Publish
      the accepted type and operation combinations per backend.
- [ ] Grow connected subgraphs in both directions under instruction, live-value, parameter and output limits. Support
      shared intermediates, same-domain outputs and arbitrary legal compositions within the limits. Keep shared nodes
      single unless a schedule explicitly pays for duplication. Prove disjoint writes for every result.
- [ ] Map each output tile back through broadcast dimensions, scalar inputs and singleton dimensions. Prove a common
      iteration domain, checked index arithmetic and legal block mappings. Mask loads and stores on tails and keep
      inactive values out of operations for which evaluating a padded lane would be invalid. Decline empty grids or
      unsupported strides until the emitted semantics are defined.
- [ ] Trace the tile body with typed values in dependency order. Preserve conversions, operation order, comparison
      modes, NaNs and signed zeros. Exercise both eager interpretation and the emitted backend program. Report
      rejected operations by source location. Do not approximate an operation to make it lower.
- [ ] Generate small random supported graphs with reproducible seeds. Independently evaluate them with ordinary Ryft
      operations. Include repeated operands, diamonds, rank-0 inputs, nontrailing broadcasts, atypical tail sizes,
      extreme values and malformed maps. Round-trip generated kernels through existing serialization.

**Exit.** An unseen composition with broadcast, activation and residual runs without a new named pattern. Demonstrate
a second example with two outputs and a shared producer. Compare against an authored kernel and ordinary XLA on a
short and a bandwidth-bound workload. Count actual launches and device bytes because XLA may already fuse the chain.

### Stage 3. Matrix multiplication fusion

- [ ] Anchor a candidate at a typed dot. Normalize supported free, batch and contracting dimensions and explicit
      permutations by index mapping. Begin with rank-2 products, then matching static batch dimensions. Retain input
      precision, accumulator type, result type and contraction order. Reject unsupported dot algorithms and layouts.
- [ ] Use Stage 2 for independent input transformations and post-accumulation expressions. Distinguish a cast on a
      loaded input from a cast on a completed accumulator. Preserve the position of scaling, bias, residual, activation
      and output rounding. Compute the cost of repeating an input transformation across output tiles.
- [ ] Generate a bounded set of row, column and contraction tiles. Start with a serial accumulator loop and then
      consider target-supported matrix operations. Mask partial rows and columns. Prove neutral handling of a partial
      contraction, including nonfinite operands and transforms of padded zeros. Decline unsafe padding.
- [ ] Check effective accumulator precision and actual lowering. Keep the existing specialized dense product eligible
      only when its operand and output contracts match. Avoid forcing custom epilogues through a fixed native product.
      Include any packing, alignment copies, reuse assumptions and lost library selection in the comparison.
- [ ] Test a transposed right-hand side input, a pre-conversion, batched products, skinny and square outputs, a
      contraction spanning several tiles, awkward tails, a reused product and a residual of a different precision.
      Include inputs that force rounding during accumulation, cancellation and overflow. Vary contraction dimensions
      on square inputs so shape checks alone cannot pass a wrong product.

**Exit.** Generate at least one product with transformed inputs and one with a composed epilogue beyond scaled scores.
Show valid fallback for a live intermediate and for incompatible precision. Compare ordinary XLA, an explicit tiled
kernel and an eligible vendor product including its surrounding operations. Record each result by shape and precision.

### Stage 4. Reduction synthesis

- [ ] Recognize supported reduction operations, dimensions, initial values and combiner semantics. Limit any inspection
      of nested computations to a proved pure, closed reducer. Start with sum and maximum over a trailing dimension.
      Extend to equivalent static dimension mappings only when element order and placement are accounted for.
- [ ] Build a row or tile reduction with explicit identity, mask, accumulator type, reduction tree and final conversion.
      Handle empty and fully masked rows according to the source computation. Keep exact reductions on the source
      order when required. A parallel tree needs a compatible numerical policy. Avoid adding fast math implicitly.
- [ ] Compose the same machinery into sum of squares, RMS normalization, layer normalization and stable softmax.
      Preserve epsilon placement, subtraction, intermediate conversions, broadcasts and observable statistics.
      Keep a source two-pass variance calculation intact. Treat a different variance or online softmax algorithm as a
      distinct numerical proposal requiring separate permission and validation.
- [ ] Start with one worker owning a complete row, possibly traversing several tiles. Let Stage 5 split long rows
      through explicit partial results. Require ordered visibility between passes. Reject a plan that needs unproved
      synchronization across workers.
- [ ] Exercise short, long, odd and empty axes, multiple partial tiles, masks, all-negative-infinity rows, subnormals,
      NaNs, ties, cancellation, zero variance, overflow and low-precision inputs. Check multiple outputs against the
      ordinary graph and a separately implemented reference for the requested precision.

**Exit.** Generate a normalization and a masked softmax from their constituent operations on hardware. Check the graph
after batching and differentiation, retaining ordinary execution when the final graph is outside the supported set.
Prove that an incompatible tree, output policy or reducer leaves the original graph available.

### Stage 5. Multi-operation scheduling

- [ ] Build a dependency graph over the legal regions and the intervening ordinary operations. Mark overlapping
      instruction sets, competing output ownership and cuts that would form a cycle. Enumerate compatible plans with
      a deterministic bounded search. Include no replacement, one region, several disjoint regions, a combined kernel
      and a split at each supported expensive intermediate. Keep the best simpler plan as a control.
- [ ] Estimate eliminated loads, writes and launches against recomputation, packing, synchronization, live values,
      scratch, register pressure and reduced occupancy. Account for external users, device copies and any existing XLA
      fusion. Record cost components and prediction errors. Use estimates to prune candidates and measurements to
      choose the implementation.
- [ ] Compute each intermediate's size, alignment, owner, first definition and last possible consumer. Include
      asynchronous reads and writes. Use private values, shared storage or explicit intermediate arrays according to
      the proven scope. Reuse storage only after retirement on every path. Check byte arithmetic and peak aggregate
      scratch across concurrently live work. Preserve public buffers and donation semantics.
- [ ] Generate a serial schedule first. Add bounded loops and rotating tile buffers only where supported. Check
      prologue, steady state and drain, buffer generations, copy completion, uniform participation, visibility before
      reads and reuse after the last consumer. Honor the target's outstanding group limits. Emit separate ordered
      kernel calls when a dependency cannot be satisfied within a launch.
- [ ] Validate generated plans by replaying small host interleavings, including delayed copies, stale waits, fan-out,
      zero and one iteration, partial final windows and excess resource use. Compare predicted limits with compiler
      reports, actual scratch, spills and launch traces. Test cancellation during search and failure while compiling
      the last of several replacements. A partially built alternative never reaches the catalog.

**Exit.** For score normalization and a second independent chain, run fused, split and ordinary alternatives. Show
both a valid storage reuse and a forced split. Verify all observable results after reload and produce a trace that
accounts for each intermediate and launch. Revisit the cost model if the search prunes the measured winner on small
cases where exhaustive enumeration is feasible.

### Stage 6. Automatic megakernel formation

#### Local persistent execution

- [ ] Select a bounded region with multiple dependent operations whose data can remain with one worker. Start with
      row-wise score computation and normalization. Add a second workload such as a pair of projections followed by
      gating. Derive tile ownership and independent tasks from the graph. Require finite work, disjoint outputs,
      bounded scratch and a serial reference for each worker.
- [ ] Generate direct, cyclic and chunked static schedules using [Ryft grids](crates/ryft-kernels/src/grids.rs).
      Compare a grid with one block per tile, Stage 5's best schedule and an explicitly authored persistent kernel.
      Test fewer tasks than workers, oversubscription, highly uneven masks, last rounds and register spills. Prior
      B200 and Spark comparisons favored static assignment. Keep dynamic queues and cross-worker waits out of scope.
- [ ] Reject a schedule whose progress requires another block to become resident. Split the program when intermediate
      ownership crosses workers without an available synchronization guarantee. Check the actual device trace before
      calling the result a megakernel. One host invocation, a graph replay or an executable containing several launches
      does not establish a single device kernel.

#### Communication-aware execution

- [ ] Start with an explicit all-gather followed by a local matrix product in a staged, sharded computation. Recover
      the exact participant groups, device order, axis, shard offsets, materialization uses, placement, collective
      ordering and result ownership. Never infer a collective from coincident shapes. Reject conflicting order,
      mixed groups, extra consumers of a removed gather and implicit changes to reductions.
- [ ] Introduce an opt-in group preparation path alongside the single-device tuner. Keep its one-device check intact.
      Reuse contract validation, candidate limits, evidence and ranking. Admit a complete rank group atomically with
      one generation, one agreed plan and per-rank executable and scratch checks. Bind topology, ordered devices,
      software versions, peer capability, communication schedule and replay constraints into its identity.
- [ ] Compare ordinary XLA collectives, a materialized gather with a local kernel and a generated
      [`PeerKernel`](crates/ryft-kernels/src/peers.rs). Use the existing single-process
      [CUDA peer launcher](crates/ryft-cuda/src/collectives/peers.rs) and its supported cuTile contracts. Preserve
      its explicit trust and context requirements. Keep the adapter in `ryft-cuda`. Do not turn the host-array
      distributed coordinator into a device pointer exchange or add direct peer access to Mosaic.
- [ ] Prove buffer ownership, upload readiness, read visibility and last-consumer completion across ranks. Include
      any copies into launcher-owned buffers in the comparison. Pin owners through drain. Handle a partial launch,
      cancellation, lost completion, stale generations, reset and rank failure consistently. Quarantine allocations
      until completion is known. Never retry a submitted computation through another implementation.
- [ ] Start with two NVLink-connected B200s. Exercise reordered ordinals, topology refusal and additional rank counts
      where supported. Use a matched NCCL/cuBLAS control and time completion on the slowest rank. Distinguish one
      compute launch per rank with separate transfer work from a kernel that performs the communication itself.
      Report synchronization, staging bytes and auxiliary kernels separately.

**Exit.** Demonstrate a generated, persistent single launch for a multi-operation local region and a generated,
correct two-rank gather and product. Show a split or ordinary fallback on a deliberately inadmissible case. Confirm
rank-wide replay and safe failure handling. Keep automatic promotion scoped to winning signatures. A missing peer
qualification leaves this part of Stage 6 open even if the local kernel wins.

## Qualification and adoption

### Correctness and failure behavior

1. Stage the ordinary program once. Keep exact comparison as the default, including signed zero and NaN payloads.
   Honor caller-declared per-output policies without loosening them during search. An output tolerance alone gives
   no error budget to an internal value that might change a comparison, index or mask. Require an explicit legality
   rule for any changed evaluation order and check all final outputs. Decline unsupported custom comparators.
2. Check the extracted computation, the generated kernel in the host interpreter and the complete rewritten candidate.
   Compare with ordinary execution, an independent reference and an explicit kernel where available. Use at least two
   qualification seeds and a held-out set after selection and reload. Include roundoff-sensitive values,
   boundary sizes and exceptional inputs. A finite sample cannot substitute for legality checks.
3. Exercise partial evaluation, batching, forward mode, reverse mode, transpose and manual sharding on the original
   computation. Discover only on the resulting graph. Preserve axis variation, reference identities, dynamic extent
   dependencies, ordered checks and residuals. Require unchanged execution or a precise rejection when unsupported.
   Existing transform rules stay authoritative.
4. Bound the number of inspected instructions, subgraphs, schedules, compiled programs, bytes of constants, report
   entries, temporary bytes, total samples, wall time and cancellation latency. Include all alternatives under one
   preparation deadline. Test budget exhaustion before and during compilation. Check invalid bindings, modified
   records, stale catalogs, changed devices and unsupported features before submission.
5. Run scoped library tests, doctests, formatting, Clippy and downstream compilation for each affected crate. Include
   generated-versus-authored checks without adding redundant macro parser fixtures. Verify portable builds without
   GPU features. Exercise fresh-process serialization and reuse, stale evidence, interrupted publication and a
   second request against the previously published generation.

### Measurement protocol

Use the [benchmark suite](crates/ryft-kernels/tools/benchmarks/USAGE.md) and its
[collective controls](crates/ryft-kernels/tools/benchmarks/collective/USAGE.md). Keep workloads, independent answers,
fingerprints and offline analysis in the suite. A clean copy without experimental crates or model examples must
reproduce host checks and saved-result analysis. Record the exact revision including local changes, toolchain,
device topology, clocks, CPU affinity, compiler options, seeds, shapes, precision, budgets and cache state.

- Run the ordinary, explicit, previously best and generated implementations on identical inputs. Include tuned
  libraries where eligible. Time the enclosing program and separately measure the proposed region. Use dedicated
  devices, balanced order, independent processes, warmed resident buffers and separate cold caches. Repeat on a
  DGX Spark for applicable local paths and on B200 for local and peer paths. Report each target separately.
- Start with three pairs of fresh processes in opposite orders, eight warmups and 96 timed calls per variant per
  process. Include same-build controls. Retain every sample and increase repetitions when controls are noisy.
  Report median, p95 and paired uncertainty. Separate unrestricted and pinned runs. Collect counters and traces
  in separate runs. Report actual launches, allocations, physical traffic where available, spills and peak memory.
- Record graph analysis, proposal count, rejected candidates, compilation, startup, artifact bytes, cache load,
  repeated preparation, warm invocation and completion. Compute break-even calls as additional preparation cost
  divided by the positive saving per invocation, rounded up. A nonpositive saving cannot repay preparation.
  Keep search, compilation and renewed qualification outside the request path.
- For identical authored and generated programs, verify executable reuse and retain the earlier parity screen of
  at most 10% higher median and 5% higher p95. Investigate any miss. For a new optimization, propose a separate
  promotion rule in advance. Require at least 5% lower median end-to-end time versus the fastest eligible control,
  a paired uncertainty interval excluding zero benefit, at most 5% higher p95, and break-even within the expected
  call count. Honor stricter caller limits. These are proposed engineering gates, independent of service targets.
- Keep only individually qualified choices in the deployment catalog. Preserve losing cases and missed matches as
  evidence. A correct slower implementation can complete a feasibility experiment. Promote it only after it meets
  the adoption criteria. If no workload exposes a material gap, defer the next optimization and publish the result.

## Size estimate

**Plan for about 77,000 incremental nonblank lines across 72 files** if all six stages run to completion. The
December 15, 2026 working tree at `abee55b7c`, including the local whole-region discovery changes, is the baseline.
The figures allocate work to files and stages so the totals reconcile. They are planning estimates. The largest
uncertainties are backend support for generated bodies, the number of distinct scheduling failures to test and
group execution across devices.

| Stage                         | Files | Production |  Tests |  Docs |  Total |          Range |
|-------------------------------|------:|-----------:|-------:|------:|-------:|---------------:|
| 1. Subgraph replacement       |    20 |      1,496 |  4,980 |   767 |  7,243 |   4,700–10,900 |
| 2. Pointwise fusion           |    34 |      2,482 |  6,765 |   996 | 10,243 |   6,600–15,400 |
| 3. Matrix fusion              |    39 |      2,402 |  6,665 |   819 |  9,886 |   6,400–14,900 |
| 4. Reduction synthesis        |    35 |      2,017 |  6,395 |   762 |  9,174 |   5,900–13,800 |
| 5. Multi-operation scheduling |    52 |      4,567 | 12,115 | 1,585 | 18,267 |  10,000–33,800 |
| 6. Automatic megakernels      |    54 |      5,357 | 14,720 | 1,997 | 22,074 |  12,100–40,900 |
| All six                       |    72 |     18,321 | 51,640 | 6,926 | 76,887 | 45,900–129,500 |

The first delivery comprises Stages 1 and 2. It is included in Stages 1–4. Stages 5 and 6 account for about 52% of
the full effort. A path touched by multiple stages counts once in each relevant scope and once in the grand total.

| Scope          | Files | Production |  Tests |  Docs |  Total |         Range |
|----------------|------:|-----------:|-------:|------:|-------:|--------------:|
| First delivery |    40 |      3,978 | 11,745 | 1,763 | 17,486 | 11,300–26,300 |
| Stages 1–4     |    53 |      8,397 | 24,805 | 3,344 | 36,546 | 23,700–54,900 |
| Stages 5–6     |    66 |      9,924 | 26,835 | 3,582 | 40,341 | 22,100–74,700 |

### Counting and scope

- Count added or substantially rewritten handwritten lines. Production includes compiler, planner and adapter logic.
  Tests include colocated Rust tests, hardware probes, independent oracles, benchmarks, negative cases and Python
  analysis. Documentation includes rustdoc, explanatory comments, examples in docs, guides and changelogs.
- Count each line once. Exclude unchanged moves, deletions, generated code, fixture data, compiler output, saved
  traces, lockfiles and planning documents. The full budget includes the qualifying experiments even when a
  schedule loses. A decision to skip an entire implementation branch reduces the scope.
- Allow 65–150% of the estimates for Stages 1–4 and 55–185% for Stages 5–6. Sum the unrounded bounds for each scope
  and round outward to hundreds. These ranges reflect engineering uncertainty. They have no statistical interpretation
  and exclude waiting for hardware.
- Assume existing core program builders, operation capabilities, IR, kernel verification, native toolchains and
  launcher contracts. No macro syntax change, shared core trait, new MLIR dialect, compiler fork, runtime crate or
  production accelerator dependency in `ryft-kernels` is budgeted. Extend a backend only for a demonstrated
  lowering, admission or reporting gap. Re-estimate if existing abstractions cannot express a required operation.
- Budget local synthesis on NVIDIA hardware, a second backend for portable comparisons, and bounded single-process
  peer work on one NVLink node. Include rejection tests for unavailable paths. Full backend parity, new interconnects,
  arbitrary distributed synchronization, model integration and service qualification have separate costs.

### Allocation by owner

| Owner           | Files | Production |  Tests |  Docs |  Total |
|-----------------|------:|-----------:|-------:|------:|-------:|
| ryft-xla        |    15 |      6,099 | 13,990 | 2,003 | 22,092 |
| ryft-kernels    |    21 |      8,727 | 21,175 | 2,786 | 32,688 |
| ryft-cuda       |    10 |      2,460 |  5,835 |   683 |  8,978 |
| ryft-triton     |     4 |        605 |  1,550 |   165 |  2,320 |
| ryft-mosaic     |     5 |        430 |  1,480 |   125 |  2,035 |
| Benchmark suite |    17 |          0 |  7,610 | 1,164 |  8,774 |
| All six         |    72 |     18,321 | 51,640 | 6,926 | 76,887 |

## Estimates by file

Paths are relative to each heading. The tables cover 49 existing files, 20 proposed files and three module moves.
For a row marked `Move`, replace the final `/mod.rs` with `.rs` to obtain the current path. Count only the changes
after moving the existing contents. Each row totals all listed stages. `Prod` means production code. Benchmark rows
are separate from the portable crate subtotal. File boundaries are proposed and can be refined during implementation.

### `crates/ryft-xla`

| Path                                   | Change | Stages           | Prod | Tests | Docs | Total |
|----------------------------------------|--------|------------------|-----:|------:|-----:|------:|
| `src/kernels/outlining/mod.rs`         | Move   | 1, 2, 3, 4, 5, 6 |  425 |   755 |  108 | 1,288 |
| `src/kernels/outlining/graph.rs`       | New    | 1, 2, 4, 5       |  615 | 1,250 |  154 | 2,019 |
| `src/kernels/outlining/rewrite.rs`     | New    | 1, 2, 5          |  665 | 1,630 |  176 | 2,471 |
| `src/kernels/outlining/operations.rs`  | New    | 2, 3, 4, 6       |  690 | 1,485 |  174 | 2,349 |
| `src/kernels/outlining/search.rs`      | New    | 1, 2, 3, 4, 5, 6 |  870 | 1,810 |  236 | 2,916 |
| `src/kernels/outlining/collectives.rs` | New    | 6                |  510 | 1,160 |  138 | 1,808 |
| `src/kernels/selection.rs`             | Edit   | 1, 2, 3, 4, 5, 6 |  740 | 1,990 |  235 | 2,965 |
| `src/kernels/staging.rs`               | Edit   | 1, 2, 4, 5, 6    |  295 | 1,185 |   85 | 1,565 |
| `src/kernels/tuning.rs`                | Edit   | 1, 5, 6          |  230 |   535 |   74 |   839 |
| `src/kernels/compilation.rs`           | Edit   | 3, 5, 6          |  225 |   550 |   53 |   828 |
| `src/kernels/groups.rs`                | New    | 6                |  810 | 1,640 |  245 | 2,695 |
| `src/kernels/mod.rs`                   | Edit   | 1, 2, 5, 6       |   17 |     0 |  109 |   126 |
| `src/lib.rs`                           | Edit   | 1, 5, 6          |    7 |     0 |   19 |    26 |
| `README.md`                            | Edit   | 1, 2, 3, 4, 5, 6 |    0 |     0 |  169 |   169 |
| `CHANGELOG.md`                         | Edit   | 1, 2, 3, 4, 5, 6 |    0 |     0 |   28 |    28 |

### `crates/ryft-kernels`

| Path                           | Change | Stages        |  Prod | Tests | Docs | Total |
|--------------------------------|--------|---------------|------:|------:|-----:|------:|
| `src/outlining/mod.rs`         | Move   | 2, 3, 4, 5, 6 |   380 |   755 |  139 | 1,274 |
| `src/outlining/expressions.rs` | New    | 2, 3, 4       |   670 | 1,450 |  226 | 2,346 |
| `src/outlining/tiles.rs`       | New    | 2, 3, 4, 5    |   955 | 2,040 |  264 | 3,259 |
| `src/outlining/pointwise.rs`   | New    | 2, 3, 4, 5    |   595 | 1,280 |  148 | 2,023 |
| `src/outlining/products.rs`    | New    | 3, 5, 6       | 1,060 | 2,185 |  268 | 3,513 |
| `src/outlining/reductions.rs`  | New    | 4, 5          |   940 | 2,070 |  256 | 3,266 |
| `src/outlining/storage.rs`     | New    | 5, 6          |   670 | 1,360 |  188 | 2,218 |
| `src/outlining/pipelines.rs`   | New    | 5, 6          |   880 | 1,755 |  222 | 2,857 |
| `src/outlining/workers.rs`     | New    | 6             |   630 | 1,380 |  185 | 2,195 |
| `src/outlining/peers.rs`       | New    | 6             |   570 | 1,130 |  152 | 1,852 |
| `src/compilation.rs`           | Edit   | 2, 3, 4, 5, 6 |   525 | 1,205 |  157 | 1,887 |
| `src/contracts.rs`             | Edit   | 1, 4, 5, 6    |   265 |   980 |  120 | 1,365 |
| `src/mappings.rs`              | Edit   | 2, 3, 4, 5    |   180 |   580 |   50 |   810 |
| `src/initialization.rs`        | Edit   | 2, 3, 4, 5, 6 |   185 | 1,140 |   58 | 1,383 |
| `src/serialization.rs`         | Edit   | 2, 3, 4, 5, 6 |     0 |   740 |    0 |   740 |
| `src/scheduling.rs`            | Edit   | 5, 6          |     0 |   590 |    0 |   590 |
| `src/grids.rs`                 | Edit   | 6             |    70 |   195 |   25 |   290 |
| `src/peers.rs`                 | Edit   | 6             |   135 |   340 |   47 |   522 |
| `src/lib.rs`                   | Edit   | 2, 3, 4, 5, 6 |    17 |     0 |  102 |   119 |
| `README.md`                    | Edit   | 2, 3, 4, 5, 6 |     0 |     0 |  155 |   155 |
| `CHANGELOG.md`                 | Edit   | 2, 3, 4, 5, 6 |     0 |     0 |   24 |    24 |

### `crates/ryft-cuda`

| Path                                        | Change | Stages        | Prod | Tests | Docs | Total |
|---------------------------------------------|--------|---------------|-----:|------:|-----:|------:|
| `src/kernels/cutile/compiler.rs`            | Edit   | 3, 4, 5, 6    |  300 |   690 |   86 | 1,076 |
| `src/kernels/cutile/lowering/memory.rs`     | Edit   | 2, 3, 5       |  230 |   550 |   60 |   840 |
| `src/kernels/cutile/lowering/mod.rs`        | Edit   | 2, 3, 4, 5, 6 |  345 |   820 |   89 | 1,254 |
| `src/kernels/cutile/lowering/reductions.rs` | Edit   | 4             |  160 |   390 |   40 |   590 |
| `src/kernels/cutile/lowering/staging.rs`    | Edit   | 5, 6          |  275 |   670 |   76 | 1,021 |
| `src/kernels/cutile/products.rs`            | Edit   | 3, 5, 6       |  240 |   630 |   54 |   924 |
| `src/collectives/peers.rs`                  | Edit   | 6             |  310 |   740 |   87 | 1,137 |
| `src/collectives/storage.rs`                | Edit   | 6             |  115 |   290 |   32 |   437 |
| `src/xla/cutile.rs`                         | Edit   | 3, 5, 6       |  485 | 1,055 |  138 | 1,678 |
| `CHANGELOG.md`                              | Edit   | 2, 3, 4, 5, 6 |    0 |     0 |   21 |    21 |

### `crates/ryft-triton`

| Path                             | Change | Stages     | Prod | Tests | Docs | Total |
|----------------------------------|--------|------------|-----:|------:|-----:|------:|
| `src/kernels/compiler.rs`        | Edit   | 2, 3, 4, 5 |  210 |   520 |   58 |   788 |
| `src/kernels/lowering/arrays.rs` | Edit   | 2, 3, 4    |  245 |   615 |   58 |   918 |
| `src/kernels/lowering/memory.rs` | Edit   | 2, 3, 5    |  150 |   415 |   37 |   602 |
| `CHANGELOG.md`                   | Edit   | 2, 3, 4, 5 |    0 |     0 |   12 |    12 |

### `crates/ryft-mosaic`

| Path                                     | Change | Stages     | Prod | Tests | Docs | Total |
|------------------------------------------|--------|------------|-----:|------:|-----:|------:|
| `src/kernels/gpu/mod.rs`                 | Edit   | 3, 5, 6    |  110 |   380 |   32 |   522 |
| `src/kernels/gpu/lowering/mma.rs`        | Edit   | 3, 5       |  135 |   325 |   37 |   497 |
| `src/kernels/gpu/lowering/validation.rs` | Edit   | 3, 4, 5, 6 |  120 |   460 |   34 |   614 |
| `src/kernels/gpu/synchronization.rs`     | Edit   | 5, 6       |   65 |   315 |   15 |   395 |
| `CHANGELOG.md`                           | Edit   | 3, 5       |    0 |     0 |    7 |     7 |

### `crates/ryft-kernels/tools/benchmarks`

| Path                              | Change | Stages           | Prod | Tests | Docs | Total |
|-----------------------------------|--------|------------------|-----:|------:|-----:|------:|
| `kernels/outlining/mod.rs`        | Move   | 1, 2, 3, 4, 5, 6 |    0 | 1,170 |  140 | 1,310 |
| `kernels/outlining/pointwise.rs`  | New    | 2                |    0 |   510 |   67 |   577 |
| `kernels/outlining/products.rs`   | New    | 3                |    0 |   710 |   83 |   793 |
| `kernels/outlining/reductions.rs` | New    | 4                |    0 |   720 |   88 |   808 |
| `kernels/outlining/pipelines.rs`  | New    | 5, 6             |    0 | 1,130 |  132 | 1,262 |
| `kernels/execution.rs`            | Edit   | 1, 5, 6          |    0 |   355 |   43 |   398 |
| `collective/peer.rs`              | Edit   | 6                |    0 |   520 |   57 |   577 |
| `collective/provider.py`          | Edit   | 6                |    0 |   140 |   15 |   155 |
| `collective/summarize.py`         | Edit   | 6                |    0 |   120 |   14 |   134 |
| `collective/test_collective.py`   | Edit   | 6                |    0 |   175 |   10 |   185 |
| `collective/USAGE.md`             | Edit   | 6                |    0 |     0 |   52 |    52 |
| `outlining.py`                    | New    | 1, 2, 3, 4, 5, 6 |    0 |   625 |   79 |   704 |
| `workloads.py`                    | Edit   | 1, 2, 3, 4, 5, 6 |    0 |   235 |   24 |   259 |
| `run.py`                          | Edit   | 1, 5, 6          |    0 |   215 |   27 |   242 |
| `analyze.py`                      | Edit   | 1, 5, 6          |    0 |   285 |   35 |   320 |
| `test_analyze.py`                 | Edit   | 1, 2, 3, 4, 5, 6 |    0 |   700 |   38 |   738 |
| `USAGE.md`                        | Edit   | 1, 2, 3, 4, 5, 6 |    0 |     0 |  260 |   260 |

## Inference readiness and open qualification

**Start the inference work now.** Authored kernels, ordinary XLA, warmed selection, bounded tile pipelines, persistent
workers, page ownership, asynchronous submission and selected peer operations are enough to build and profile a
real engine. Outlining can reduce the amount of handwritten code and expose new schedules. It is optional for
bringing up that engine. None of these mechanisms establishes competitive throughput or latency for a full model.

One two-rank B200 experiment illustrates the distinction. With resident inputs, the explicitly scheduled persistent
gather and product took 242.7–243.2 µs from submission through both completions, against 249.7–250.0 µs for the
overlapping NCCL/cuBLAS provider across two builds and two process orders. The comparison used exact integer-valued
fixtures. It excludes compilation, setup and uploads. Local results on the DGX Spark used floating expert projections
and contiguous caches. Neither result qualifies mixed-precision, paged inference.

### Independent hardware checks

These three outstanding checks carry forward from earlier kernel work. They are outside the six-stage estimate.
Any claim that depends on one of them remains open until there is suitable evidence.

- [ ] Execute WGMMA on a compatible Hopper GPU. Check native lowering, actual execution and numerical results.
      A rejection on a different architecture establishes only the rejection path.
- [ ] Run the Triton/ROCm launcher and artifact test on a supported AMD GPU. Check load, execution and reuse.
- [ ] Measure cycles in which global-to-shared copies and arithmetic actually overlap within the same execution
      scope. Record the counter definition, architecture and controls. B200 reports separate activity counters.
      A legal asynchronous schedule or a timeline of concurrent streams cannot supply the missing cycle count.

### What the inference work must establish

Use the [kernel subsystem](plan-inference.md#11-kernel-subsystem) and
[physical feasibility work](plan-inference.md#p0--physical-feasibility-and-first-competitive-profiles) to qualify
the shapes, layouts, precision and state transitions a real checkpoint needs. Start with packed `NVFP4` and `MXFP8`
routed experts at one and four decode rows, paged attention with real masks, bias and sink semantics, and selected-row
scoring and sampling. Check mixed prefill and decode, changing membership, state writes, copies, reusable workspaces,
replay, host synchronization and communication under the intended topology. Prefer a qualified existing provider
when it wins. Feed measured compiler limitations back into the relevant stage.

Both remaining service steps belong to the
[service comparison](plan-inference.md#service-qualification-for-the-kernel-comparison). After S1–S3, bind the selected
kernel and ordinary implementation to one profile and check routing, aliases, outputs, page contents and generations.
Then replay matched full-checkpoint traces and compare with validated, tuned serving baselines. Measure latency to
the first accepted token, inter-token tails, goodput, memory and quality at the same resource limits. Keep serving
policy, engine state and model support in the inference work. No stage here requires writing a serving runtime.
