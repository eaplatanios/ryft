# Kernel Outlining in Ryft

Keep ordinary Ryft programs visible to XLA. When a workload needs more control, compare the complete program with an
explicitly authored alternative. Introduce outlining only when an author needs to substitute a chosen part of a larger
program and maintaining separate implementations of the surrounding code has become a real problem.

A full attention boundary qualified for one small resident workload on B200. Use the [measured conditions][boundary-run]
when considering it. Steps 1 and 2 are complete for these workloads. Step 3 stopped at the caller review. No measured
winner requires graph replacement. The remaining [hardware checks](#independent-qualification) are independent of
outlining and inference work.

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
- When the same resident inputs are used repeatedly, call `PreparedKernel::bind` or `LoadedKernel::bind` once and
  reuse the [binding][binding]. Use a [resident pipeline][pipeline] to bound the number of independent submissions.
  Pass new inputs to the ordinary call when they change. A binding always reads its original snapshot.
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
- [x] Measure submission, completion and output release. Test reuse of prepared arguments, a bounded number of
      independent calls and a short polling budget. Charge the final drain and report request latency separately.
- [x] Check whether an author lacks a portable scheduling control. The tested changes use existing loop, unroll,
      pipeline, grid and schedule settings. Publication belongs to the runtime. Keep physical instruction choice,
      packing and occupancy in the adapters. Revisit a portable constraint when multiple kernels need it, with a
      verifier, reference behavior and reports of applied, adjusted or rejected requests.
- [x] For peer work, specify ownership, participants, progress, synchronization bounds and completion explicitly.
      Compare against the best overlapping collective and local computation using the [collective controls][peers].
      Measure all participating devices through completion. The current region tuner admits a single device. Keep
      distributed qualification separate until a coordinated search can safely admit, cancel and drain every rank.

The [two-page experiment][boundary-run] used the adapters' default requests. Triton reported four warps and two
pipeline stages. cuTile reported optimization level 3 and left staging to its compiler. Unrolling visits both
addressable slots and masks inactive lanes. It reduced cuTile device time from 4.93 to 4.16 µs in the separate
trace. Its median paired gain over the bounded loop was 3.15% on cuTile and 1.04% on Triton. Both ranges included
losses. Retain the bounded loop. The unrolled cuTile search would need 133,496 calls to recover its cost against XLA.

#### Host Completion and Resubmission

The traced cuTile loop spent about 12 µs between kernel completion and the host callback, 2 µs inside the callback
and 46 µs from callback return to the next kernel start. These intervals include profiler overhead. A callback can
even complete before the launch API returns. Measure the whole stream through the final drain.

The [resubmission experiment][resubmit] used the same two tuning snapshots and checked all three snapshots against
the host reference outside timing. All six fresh processes on CPU 80 reloaded fused cuTile on one B200. Each
measured eight cases on that same executable, with 32 warmups and 512 calls per case. Three reversed the order.
Binding all three snapshots took 34.6 µs once. The table gives medians across processes, with no active polling.
The last column compares elapsed time per result within each process against unbound serial submission.

| Resident inputs | In flight | Submit µs | Elapsed µs/result | Request median µs | Request p95 µs | Paired gain |
|---|---:|---:|---:|---:|---:|---:|
| Unbound | 1 | 28.9 | 71.1 | 65.3 | 87.1 | — |
| Bound | 1 | 25.0 | 68.7 | 61.2 | 84.8 | 4.9% |
| Unbound | 2 | 30.4 | 53.3 | 105.5 | 124.7 | 25.0% |
| Bound | 2 | 26.1 | 49.6 | 97.6 | 116.0 | 30.5% |
| Unbound | 4 | 29.2 | 43.4 | 174.2 | 208.8 | 37.3% |
| Bound | 4 | 24.6 | 37.0 | 146.3 | 185.7 | 45.0% |

At fixed depths of one, two and four, binding reduced elapsed time per result by a paired median of 4.9%, 7.3%
and 12.5%. Each comparison improved in all six processes. Serial collection still took about 35 µs with or without
binding. Polling for up to 25 µs increased bound serial time per result by 12.8%. Keep blocking waits as the default.
Four independent calls can hide much of the wait, at the cost of longer individual latency. Dependent steps cannot
use this overlap.

The serial wait varied substantially between processes. Compare within a process, separately from the earlier
boundary timings. With CPUs 80 and 81 available, five of six additional processes selected fused cuTile and one
selected ordinary XLA. The five fused runs showed a 4.9% paired serial gain and a 44.0% gain at depth four against
unbound serial submission. These measurements supply no evidence for a new portable scheduling constraint, peer
protocol or subgraph replacement.

#### Single-Request Completion

The [single-request experiment][completion] fixed the bounded fused cuTile definition and schedule. It compared
`LoadedKernel::bind` through PJRT with `ryft_cuda::xla::CuTileBinding` on a private stream using the same resident
XLA inputs. Both returned independent XLA arrays. For each of the three snapshots, the two paths produced identical
bytes and passed the host check. One B200 ran 32 warmups and 512 timed calls per path in each fresh process, alternating
path order between processes. Each request finished and released its output before the next one began.

The table reports medians across processes. Waiting includes any remaining device execution and publishing results.
Each latency percentile and elapsed time per result includes output release. The columns summarize the samples
separately, so adding the medians need not give the median total.

| CPU affinity | Path | Submit µs | Wait µs | Request median µs | Request p95 µs | Elapsed µs/result |
|---|---|---:|---:|---:|---:|---:|
| 80 | PJRT | 26.0 | 19.3 | 47.2 | 79.5 | 55.9 |
| 80 | Direct | 3.6 | 14.4 | 18.4 | 19.6 | 18.8 |
| 80–81 | PJRT | 24.7 | 50.2 | 76.3 | 84.3 | 77.1 |
| 80–81 | Direct | 3.6 | 14.4 | 18.5 | 19.5 | 18.8 |

Direct execution reduced elapsed time per result by a paired median of 66.3% across six one-CPU runs and 75.4%
across four two-CPU runs. The earlier 35 µs wait varied with the process and CPU affinity. On one CPU most of
the improvement came from submission. Binding all three snapshots cost 2.14 ms directly versus 41 µs through PJRT.
The extra binding cost took about 57 calls to recover on one CPU, excluding compilation and upload.

In a separate Nsight Systems run, the 511 intervals between timed launches contained 511 PJRT host callbacks and
none on the direct path. Neither path copied data in those intervals. The direct path synchronized its private
stream without a context-wide wait. Median traced kernel duration was 4.91 µs through PJRT and 5.36 µs directly.
The gain came from host work. Treat the trace as a diagnostic and use the uninstrumented results for latency.

The direct binding pins the inputs, loads a trusted standalone image and retains one allocation per output. Only
after CUDA finishes does it publish a new PJRT view. If a previous view or alias is still live, the next submission
allocates separate storage. These results apply to repeated, independent calls on one device with immutable inputs,
local effects and separate outputs. Use whole-execution PJRT completion for surrounding XLA programs. The experiment
does not establish the same gains for changing inputs, retained outputs or an end-to-end service.

#### Publication of Completed Results

The 14.4 µs column includes the remaining device work. Separate instrumentation on the bounded loop put the
private stream wait at 11.5 µs and publication at 3.0 µs. Reusing placement metadata alone reduced publication
to 2.2 µs. Active polling made elapsed time 1.5–2.2% worse. Unrolling alone saved 1.4–1.8% under direct execution.
Neither change qualified. Keep the blocking stream wait and bounded loop.

The direct binding now imports the completed view through [`Array::with_addressable_buffers`][arrays]. The
allocation already has the correct type, mesh and shard descriptors. Buffer validation uses the placement's
device index and compares dimensions with the shard extents directly. It constructs diagnostic types only on a
mismatch. Each result still owns a fresh PJRT view with its own deletion callback. No input fence, cached placement
or storage from a previous result is inherited. No preparation step, device launch or copy was added.

The following [paired comparison][completion] used eight pairs of fresh processes per CPU setting, reversing both
binary order and the order of the PJRT and direct paths independently. Each process used the same 32 warmups,
512 complete calls and three reference checks as above. The endpoints are the range of paired elapsed gains.
The wait includes publication. The other times include release.

| CPU affinity | Wait µs before → after | Elapsed µs/result | Request p95 µs | Median gain | Range |
|---|---:|---:|---:|---:|---:|
| 80 | 14.28 → 13.33 | 18.87 → 17.54 | 19.58 → 18.21 | 7.00% | 5.04–14.86% |
| 80–81 | 14.31 → 13.34 | 18.70 → 17.54 | 19.56 → 18.20 | 6.15% | 5.51–7.66% |

Four more pairs per affinity with the final build gave 7.04% and 6.40% median gains, respectively. Every one
of the 24 pairs improved. Binding three snapshots still took about 2.1–2.2 ms. In the first comparison the paired
median setup differences were +1.2 µs and −0.03 µs. The positive difference takes one call to recover at the
median saving.
These are warm measurements of this resident program. The remaining wait includes GPU execution and the time
between submitting work and observing completion. Do not extrapolate it to removable CPU work.

#### Peer Ownership and Completion

For the [gathered product][peers], each rank owns one immutable `BF16` input shard and one local weight shard.
Each GPU contributes a 4,096 × 4,096 shard, receives every other shard into a distinct slice, and returns the
complete gather and its own `F32` product. All ranks start local work before the [CUDA launcher][copies] submits
copies. In a full group of `N` ranks, destination `r` receives from `(r + d) % N` in round `d` for `1 ≤ d < N`.
Each consumer waits for its own incoming copy. No source needs to wait for a consumer. The [submission][collectives]
owns all participants until every rank completes. Cancellation drains the same work. After a 30-second polling
timeout or uncertain completion, retain the resources and discard the session. The timeout starts after enqueue.

The separate [two-rank staged path][staging] gives each outgoing chunk one producer. Both ranks record their
flag resets before either waits. A consumer checks each required flag once and uses the immutable source on a miss.
The verifier rejects unsafe shard crossings and dependencies on a peer's progress. This protocol requires no
simultaneous grid residency.

Offline replay reproduced the timings and timelines of the two-rank controls and the transfer-order comparison.
At two ranks the overlapping Ryft NCCL/cuBLAS provider took 251.87 µs through completion, standalone NCCL/cuBLAS
253.85 µs and persistent PTX 240.96 µs. The 4.3% difference from the faster provider falls below the adoption
screen. The reduction orders can also differ. Keep the provider available. The tested Tile IR schedules remained
slower even after grouping and packing. The remaining matrix performance problem is specific to the backend.

At eight ranks, rotating sources reduced median latency from 1,189.2 to 962.4 µs for PTX and from 1,674.8 to
1,498.2 µs for tuned Tile IR. The corresponding p95s fell from 1,201.1 to 974.0 µs and 1,685.9 to 1,506.8 µs.
At four ranks PTX improved 7.5%. Four-rank Tile IR and both two-rank paths changed by less than 1 µs.
These compare transfer orders within each implementation. They do not establish an eight-rank provider win.

### 3. Consider Opt-In Subgraph Replacement

- [x] Check whether multiple callers must duplicate surrounding code to use a winning replacement. The [decode
      comparison][callers] already shares gathering, masking, normalization and the value product through one
      function that accepts the score calculation. Replacing scores alone regressed by 7.28% on cuTile and 7.53%
      on Triton. The winning complete boundary is a reusable definition shared with the [cache benchmark][cache].
      Keep the explicit calls. No graph rewrite or new public selection API is justified.

Reopen this step only for a winning subregion that multiple real callers cannot share through ordinary functions.
If that happens, use the following acceptance criteria.

- In `ryft-xla`, prototype one author-designated, pure, single-entry region with static array inputs and outputs
  and a supplied replacement definition. Work on a fresh copy of the final staged program after transformations.
  Leave the reference and unrelated compilations untouched. Do not search the graph for operation names.
- Enumerate all incoming values and all results used outside the region. Preserve operand order, repeated values,
  public results, precision, layouts and placement. Account for captures and hidden reference state in the enclosing
  logical boundary. Initially reject crossings involving aliases, effects, nested control flow, unresolved
  transformations or unsupported sharding. Explain every rejection before execution.
- Reuse normal kernel verification and compiler admission. Compare the rewritten whole program with both the
  untouched reference and the equivalent hand-composed region under the same budget. Include the complete caller,
  replacement, boundary, compiler configuration and workload in cache validation. Never reuse a result by name.
- Test shared intermediates, multiple results, invalid replacements, cache invalidation, cancellation and failed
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

- [x] Add [product artifact checks][artifacts] that compile, serialize, reload in a fresh session and reuse the
      executable across three exact input pairs and a repeated first pair. Verify the Hopper lowering and interpreter
      on the host. Verify the shared executable path using Triton on B200.
- [ ] Run the native WGMMA check on a compute capability 9.0 Hopper GPU. The host check verified two WGMMA
      instructions for the 64 × 64 product with contraction depth 32. It cannot validate execution.
- [ ] Run the Triton artifact check with the ROCm 10 plugin and a supported `gfx90a` or `gfx942` GPU.
- [ ] Quantify overlap of global-to-shared copies and arithmetic within the same execution scope on hardware with
      suitable counters. Rechecking the GB100 metric inventory with Nsight Compute 2026.1 found separate activity
      counters. None identified cycles with both LDGSTS and arithmetic active. Follow the [counter protocol][overlap].

The [inference plan][inference] owns checkpoint integration, realistic mixed precision workloads, continuous batching
and serving policy. Its [service comparison][service] covers matched full-model traces, latency, goodput, memory and
quality against tuned serving baselines. Kernel-level results alone do not qualify an inference engine.

[boundary]: crates/ryft-kernels/tools/benchmarks/kernels/attention.rs
[boundary-run]: crates/ryft-kernels/tools/benchmarks/USAGE.md#measure-the-paged-attention-boundary
[resubmit]: crates/ryft-kernels/tools/benchmarks/USAGE.md#measure-resident-kernel-resubmission
[completion]: crates/ryft-kernels/tools/benchmarks/USAGE.md#measure-single-request-completion
[binding]: crates/ryft-xla/src/execution.rs
[arrays]: crates/ryft-xla/src/arrays/mod.rs
[callers]: crates/ryft-kernels/tools/benchmarks/kernels/boundary.rs
[cache]: crates/ryft-kernels/tools/benchmarks/kernels/cache.rs
[artifacts]: crates/ryft-kernels/tools/benchmarks/USAGE.md#check-matrix-artifacts-on-hopper-and-amd
[overlap]: crates/ryft-kernels/tools/benchmarks/USAGE.md#worker-control
[copies]: crates/ryft-cuda/src/collectives/peers.rs
[collectives]: crates/ryft-cuda/src/collectives/mod.rs
[staging]: crates/ryft-kernels/src/peers.rs
[pipeline]: crates/ryft-kernels/src/pipeline.rs
[benchmark]: crates/ryft-kernels/tools/benchmarks/USAGE.md#compare-explicit-kernels-with-ordinary-xla
[selection]: crates/ryft-xla/src/kernels/selection.rs
[tuning]: crates/ryft-xla/src/kernels/tuning.rs
[contracts]: crates/ryft-kernels/src/contracts.rs
[peers]: crates/ryft-kernels/tools/benchmarks/collective/USAGE.md
[inference]: plan-inference.md#11-kernel-subsystem
[service]: plan-inference.md#service-qualification-for-the-kernel-comparison
