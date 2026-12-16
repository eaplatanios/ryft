# Kernel Outlining in Ryft

Keep ordinary Ryft programs visible to XLA. When a workload needs more control, compare the complete program with an
explicitly authored alternative. Introduce outlining only when an author needs to substitute a chosen part of a larger
program and maintaining separate implementations of the surrounding code has become a real problem.

A full attention boundary qualified for one small resident workload on B200. Use the [measured conditions][boundary-run]
when considering it. General-purpose kernel synthesis remains deferred. Inference work can proceed independently.

## Why the Scope Changed

On B200, the earlier experiment recognized two complete computations and supplied the same tiled kernels that an
author could pass explicitly. The two paths shared executable keys in all 192 paired searches. Ordinary XLA won 372
of the 384 searches. The other 12 wins all came from a 1,024 × 1,024 matrix product with contraction extent 128.
The inputs had exactly representable products, sums and scales. This establishes neither a general performance
advantage nor numerical equivalence on arbitrary inputs.

Those results justify retaining the explicit comparison. The recognizer added a second way to request the same
executable. It could neither replace part of a larger program nor generate a new implementation. The production API
now accepts caller-supplied alternatives. The [selection benchmark][benchmark] owns both example kernels.

XLA can fuse ordinary operations, choose library calls and generate tiled kernels, including through Triton. A Ryft
custom call limits what XLA can fuse across that boundary. The selected kernel compiler sees the operations inside
the call. An isolated kernel speedup can disappear when the caller must write an intermediate, launch another kernel
or convert a layout. Time the whole caller before deciding where to put the boundary.

## What to Use Today

- Use [`KernelRegion::new`][selection] for the ordinary reference and for explicit alternatives containing ordinary
  operations, one or more kernel calls and private intermediates. Use `KernelRegion::kernel` for a direct call to a
  portable definition. A known unavailable alternative can report its reason through `KernelRegion::unsupported`.
- Use [schedule tuning][tuning] to compare a bounded set of schedules for a verified kernel. Check the compiler's
  effective settings and rejections. When comparing complete regions, supply a separate region and compiler binding
  for each schedule that should compete. Keep the reference first and use declaration order to break ties.
- Use [`KernelContract`][contracts] to specify the computation, environment, types, state updates and numerical policy.
  Call `KernelTuner::prepare_contract` before serving requests. Inspect the measurements and rejection reasons.
  Use `KernelCatalog::select` to dispatch a warmed implementation. A failed preparation preserves the previous catalog.
- Keep compiler-specific choices in the adapters. Give Triton and cuTile room to select physical layouts and map tile
  operations to hardware. Use explicit Mosaic GPU resources and synchronization where the implementation needs them.
  Keep portable semantics, reference checks and schedule requests in `ryft-kernels`.

## Work and Results

### 1. Establish the Cost of an Explicit Boundary

- [x] Reproduce the matrix and scaled score controls with the [selection benchmark][benchmark]. Separate preparation,
      cold compilation, cache reload and warm submission through completion. Check a fresh session and held-out inputs.
- [x] Select a real workload where profiling shows avoidable launches, transfers or intermediate storage. Start with
      a small decode batch using paged attention if the measurements support it. Record the actual shapes, masks,
      precision, layouts, state transitions and expected number of invocations.
- [x] Compare ordinary XLA, the best applicable library or provider and an authored `#[kernel]` using the same inputs.
      Inspect optimized HLO and the device trace for extra copies, fusion boundaries and materialized intermediates.
      Compare requested and effective compiler settings before modifying the portable representation.
- [x] Record a decision for that workload. If XLA or a provider wins, keep it. If the authored implementation wins,
      publish the qualified variant and document the precise conditions under which it won. If the remaining problem
      is submission or completion cost, investigate the runtime path before changing kernel generation.

#### B200 Controls

With explicit alternatives only, ordinary XLA won 82 of 96 matrix products and 93 of 96 scaled score searches.
These covered square outputs of 256 and 1,024, contraction depths of 16, 32, 64 and 128, and six fresh processes
per depth with both adapters. All 192 searches passed the cold, reload and held-out checks. No explicit control
passed the adoption screen across all six processes for its case.

For the 1,024 × 1,024 product at depth 128, the same ordinary program took 41–43 µs with no temporary storage
in two processes and 210–215 µs with 33,554,688 temporary bytes in four. Separate optimized HLO dumps reproduced
the two choices. XLA's Triton GEMM fusion needed no temporary storage. A cuBLASLt call reserved just over 32 MiB.
Both authored versions lost to the fast ordinary executable. Compare the actual prepared implementations on the
deployment machine.

#### B200 Decision for Two-Row Decode

Prefer the [bounded fused kernel][boundary] on cuTile for this resident, read-only call when the same executable will
serve enough requests. In a sizing example of 100,000 calls it amortizes the complete search. With fewer than 87,605
calls and a cold cache, keep ordinary XLA unless a separate measurement supports switching. This example is a
planning assumption. An actual service must establish its own reuse count. The benchmark publishes the winner in
a local catalog, reloads it in a fresh session and checks it on held-out data. No framework default changes.

The [reproduction procedure][boundary-run] compares identical row-major BF16 queries `[2,32,128]` and K/V pools
`[8,4,16,128]`. The two rows have a shared prefix and separate tails. Only the BF16 query result escapes. Each
32-token row uses two page indices, dynamic lengths, F32 accumulation and a BF16 value dot. There are no writes
to the cache. Exclude append, publication and transfers from this result. The host oracle checks relative error
at most 1/128, exact zero for an inactive row, NaN padding, a change in page maxima and large held-out logits.

On one B200 with CUDA 13.4, uncaptured execution and CPU 80 on the local NUMA node, six fresh process pairs each
used eight warmups and 96 calls per candidate. Three pairs ran Ryft first. The other three ran JAX first. The
ordinary reference ran first within every tuner search. For each process take the median of the repeated ordinary
controls. Use the fastest eligible control across processes, ordinary Ryft XLA here. The intervals below give
the full range of paired median improvements. Negative numbers mean a slowdown.

| Whole caller | Median µs | p95 µs | Paired median gain | Observed range | PJRT temporary bytes |
|---|---:|---:|---:|---:|---:|
| Ordinary Ryft XLA | 68.81 | 87.90 | — | — | 270,352 |
| JAX XLA | 68.84 | 88.81 | — | — | 262,160 |
| JAX cuDNN | 87.24 | 107.72 | — | — | 262,784 |
| Triton scores | 74.15 | 97.99 | −7.53% | −42.2% to −5.9% | 270,352 |
| cuTile scores | 74.24 | 96.18 | −7.28% | −9.2% to −5.8% | 270,352 |
| Triton fused | 52.44 | 83.98 | 23.83% | −15.9% to 29.6% | 0 |
| cuTile fused | 50.95 | 82.43 | 25.84% | 12.2% to 29.9% | 0 |
| Triton unrolled | 52.99 | 81.12 | 22.78% | 15.8% to 27.8% | 0 |
| cuTile unrolled | 48.75 | 80.03 | 28.98% | 9.9% to 30.1% | 0 |

The bounded cuTile search took 1.555 s cold, including 0.733 s of backend compilation. Reload and requalification
took 0.807 s, including 4.9 ms for persistent executable lookup. Its median artifact was 54,107 bytes. Charging
the full search against the paired savings gives the conservative break-even count above. The median paired p95
improvement was 6.82%. The CPU placement affected absolute times. Keep the slow processes in the comparison.

Optimized HLO and a separate Nsight Systems trace show five launches for ordinary XLA and scores-only, with both
gathered pools and the score result materialized. Replacing only the score dot leaves four fusions and one custom
call. Fusing the caller leaves a single custom call. These Ryft paths needed no separate layout copy or timed
host transfer. The JAX HLO confirmed a cuDNN call for the library comparison. PJRT temporary bytes exclude
on-chip storage. The trace cannot measure physical HBM traffic.

### 2. Improve Explicit Megakernels Where Measurements Justify It

- [x] For a demonstrated bottleneck, try one scheduling change at a time. Candidates include retaining a tile across
      operations, bounding scratch lifetimes, overlapping independent copies and arithmetic, or reusing a persistent
      worker across adjacent tiles. Compare with the best existing compiler schedule first.
- [ ] Expose a portable control only when the author needs to express a reusable constraint. Define its semantics,
      verifier checks and reference behavior. Have each adapter report whether it applied, adjusted or rejected the
      request. Leave instruction scheduling and physical allocation to the compiler whenever it can decide them.
- [ ] For peer work, specify ownership, participants, progress, synchronization bounds and completion explicitly.
      Compare against the best overlapping collective and local computation using the [collective controls][peers].
      Measure all participating devices through completion. The current region tuner admits a single device. Keep
      distributed qualification separate until a coordinated search can safely admit, cancel and drain every rank.

The [two-page experiment][boundary-run] used the adapters' default requests. Triton reported four warps and two
pipeline stages. cuTile reported optimization level 3 and left staging to its compiler. Unrolling visits both
addressable slots and masks inactive lanes. It reduced cuTile device time from 4.93 to 4.16 µs in the separate
trace. Its median paired gain over the bounded loop was 3.15% on cuTile and 1.04% on Triton. Both ranges included
losses. Retain the bounded loop. The unrolled cuTile search would need 133,496 calls to recover its cost against XLA.

The traced cuTile loop spent about 12 µs between kernel completion and the host callback, 2 µs inside the callback
and 46 µs from callback return to the next kernel start. These intervals include profiler overhead. Investigate
completion and resubmission before extending the compiler. This single-device case supplies no evidence for
a new portable scheduling constraint, peer protocol or subgraph replacement.

A successful specialization can remain an authored kernel. Stop here when callers can express it cleanly and reuse it
through the existing selection and tuning APIs.

### 3. Consider Opt-In Subgraph Replacement

Start this work only after an explicit alternative wins and multiple callers need to reuse it without duplicating
surrounding code. First try factoring the shared computation into an ordinary function with an explicit implementation
choice. If that solves the problem, no graph rewrite is needed.

- [ ] In `ryft-xla`, prototype one author-designated, pure, single-entry region with static array inputs and outputs
      and a supplied replacement definition. Work on a fresh copy of the final staged program after transformations.
      Leave the reference and unrelated compilations untouched. Do not search the graph for operation names.
- [ ] Enumerate all incoming values and all results used outside the region. Preserve operand order, repeated values,
      public results, precision, layouts and placement. Account for captures and hidden reference state in the enclosing
      logical boundary. Initially reject crossings involving aliases, effects, nested control flow, unresolved
      transformations or unsupported sharding. Explain every rejection before execution.
- [ ] Reuse normal kernel verification and compiler admission. Compare the rewritten whole program with both the
      untouched reference and the equivalent hand-composed region under the same budget. Include the complete caller,
      replacement, boundary, compiler configuration and workload in cache validation. Never reuse a result by name.
- [ ] Test shared intermediates, multiple results, invalid replacements, cache invalidation, cancellation and failed
      publication. Verify transformation behavior and the unchanged public signature. Require a reduction in repeated
      caller code and evidence that the rewrite preserves the performance of the hand-composed alternative before
      exposing a public API.

## Deferred Compiler Work

| Direction | Evidence Needed to Reopen It |
|---|---|
| Generic pointwise fusion | Repeated materialization or launch costs that ordinary XLA fusion cannot eliminate. |
| Matrix and epilogue synthesis | A repeatable gap after tuning library calls, XLA and explicit tiled alternatives. |
| Reduction synthesis | A common reduction whose required numerics or data reuse defeat the existing options. |
| Automatic multi-operation scheduling | Several authored kernels need the same schedule and the backend misses it. |
| Automatic megakernel formation | Repeated wins across workloads plus a sound model for ownership and progress. |

Reopen each direction independently. Require a concrete workload, a measured gap and an explanation of why a smaller
backend or authoring improvement is insufficient. Estimate files and implementation effort for that bounded proposal
once its interface and qualification cases are known. The previous estimate for building all six stages is retired.

## Qualification and Adoption

1. Compare every output with an independent reference on representative and held-out inputs. Check state updates bit
   for bit. Include boundary tiles, empty or masked rows, extreme values and changed request membership where relevant.
   Apply the contract's numerical policy to other results. Finite testing cannot establish equivalence for every input.
2. Pin the revision, compiler versions, device topology, placement, seeds, budgets and cache state. Use fresh processes
   in balanced order and retain every sample. Start with three pairs of processes, eight warmups and 96 measured calls
   per variant. Repeat noisy comparisons. Collect profiling data separately. Report median, p95, paired uncertainty,
   artifact size, peak scratch, launches and physical traffic where measurable.
3. Compare the complete caller against the fastest eligible control. As an initial engineering screen, require at least
   a 5% median improvement, a paired interval excluding zero benefit and at most a 5% p95 regression. Honor stricter
   workload limits. Divide extra preparation time by the positive saving per call and round up. Require that many
   calls within the deployment lifetime. These screens guide adoption and do not change the tuner's ranking policy.
4. Verify cold preparation, cache reload, requalification and selection after a generation change. Keep the ordinary
   implementation available when an alternative fails qualification. Drain submitted work and never retry an uncertain
   submission. Preserve failed trials and losing cases in the evidence.

## Independent Qualification

- [ ] Run native WGMMA on compatible Hopper hardware and check numerical results.
- [ ] Check Triton artifact loading, execution and reuse on a supported AMD GPU.
- [ ] Quantify overlap of global-to-shared copies and arithmetic within the same execution scope on hardware with
      suitable counters. Separate B200 activity counters cannot establish the number of overlapping cycles.

The [inference plan][inference] owns checkpoint integration, realistic mixed precision workloads, continuous batching
and serving policy. Its [service comparison][service] covers matched full-model traces, latency, goodput, memory and
quality against tuned serving baselines. Kernel-level results alone do not qualify an inference engine.

[boundary]: crates/ryft-kernels/tools/benchmarks/kernels/attention.rs
[boundary-run]: crates/ryft-kernels/tools/benchmarks/USAGE.md#measure-the-paged-attention-boundary
[benchmark]: crates/ryft-kernels/tools/benchmarks/USAGE.md#compare-explicit-kernels-with-ordinary-xla
[selection]: crates/ryft-xla/src/kernels/selection.rs
[tuning]: crates/ryft-xla/src/kernels/tuning.rs
[contracts]: crates/ryft-kernels/src/contracts.rs
[peers]: crates/ryft-kernels/tools/benchmarks/collective/USAGE.md
[inference]: plan-inference.md#11-kernel-subsystem
[service]: plan-inference.md#service-qualification-for-the-kernel-comparison
