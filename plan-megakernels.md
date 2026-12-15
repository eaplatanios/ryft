# Completing Ryft's kernel authoring and compilation surface

[Sequence](#sequence-and-decisions) · [Estimates](#estimates) · [Files](#file-estimates) ·
[Prior Spark measurements](#2-what-ran-on-the-spark) · [Contracts](#3-contracts-to-preserve)

**[Phases 1–4 have working implementations](#implementation-status).** A kernel author can qualify several
definitions against one ordinary implementation and deploy the measured choice. Hardware coverage and
direct measurement of copy and compute overlap remain open.
[Phase 5](#phase-5--rotating-buffers-and-warp-specialization) now has bounded tile loops and a verified
Mosaic copy path. The [B200 qualification](#b200-qualification) adds fixed series of tensor memory products,
bounded shared storage and optional producer warps. [Phase 6](#phase-6--bounded-persistent-workers) adds
checked cyclic grids and exact schedule replay. Both machines favor static assignment.
[Phase 8](#phase-8--one-native-device-communication-path) has a two-rank CUDA provider,
[direct peer access](#phase-8a--immutable-peer-inputs-in-cutile) and optional
[bounded staging in cuTile](#checked-staging-and-matrix-lowering-on-b200). On B200, [grouped rows
and mixed matrix loads](#input-tile-reuse-on-b200) cut the resident product to 335 µs. A
[gathered input](#gathered-inputs-on-b200) lets the matrix kernel read the result directly after
one stream copy. The full operation fell from 548 to 389 µs. [Packing reused inputs](#packed-matrices-on-b200)
reduced the resident product to 319 µs and the full operation to 380 µs. A
[three-stage panel product](#three-stage-panel-products-on-b200) takes about 250 µs when both
operands are resident. [Overlapping the gather with the local product](#overlapping-a-dense-product-on-b200)
brings the full operation to about 267 µs with ordinary dense inputs.
[Persistent workers](#persistent-dense-products-on-b200) reuse the pipeline across output tiles.
They take about 243 µs including completion on both ranks,
ahead of the overlapping NCCL/cuBLAS provider on this workload. The schedule is opt-in.
[Gathers and integer sums](#group-operations-on-b200) work on two through eight local
B200s. [Multicast outputs](#publishing-peer-results-on-b200) replicate disjoint result shards.
XLA can materialize peer inputs and results around a local Mosaic kernel. The
[fixed-algorithm replay](#fixed-algorithm-replay-on-b200) covers warm and cold caches.
Hardware qualification still needs Hopper and AMD GPUs.
The [Phase 7 kernel checks](#kernel-prerequisites-for-phase-7) pass on the Spark with
full F32 operand precision for ordinary F32 dots. The service comparison remains open.
Keep Inkling 2 Mini as a benchmark workload.

The original budget was **23,783 lines across 97 files** for Phases 1–4. Funding every kernel branch
including the benchmark side of service qualification brings the estimate to **68,250 lines across 161 files**.
The [scope table](#estimates) gives ranges for the existing crates.

Of the prior plan's 29 items through Stage 4, 28 now have results on at least one target. Phase **2A**
measured physical traffic and warp stalls on B200. Full-checkpoint service qualification belongs to
**7**. The three optional Stage 5 items map to **8** and **9**.
This plan numbers new work independently. It does not reset any completed stage.

## Sequence and decisions

| Phase | Outcome                                    | Dependency                           |
|-------|--------------------------------------------|--------------------------------------|
| 1     | Typed alternatives, tuning and deployment  | Begin here                           |
| 2     | Dispatch cost, physical traffic and replay | 2A now, 2B after 1 and 2A            |
| 3     | Pallas, Triton and hardware comparisons    | Start with 1, repeat after changes   |
| 4     | Finite native tile pipeline                | Use the controls from 3              |
| 5     | Rotating tile loop and warp roles          | Bounded warp roles tested on B200    |
| 6     | Persistent workers within a launch         | Static workers, dynamic claims gated |
| 7     | Full-checkpoint service qualification      | 1–3, selected profile and service    |
| 8     | Native device communication                | Direct access and bounded staging    |
| 9     | Automatic outlining                        | Conditional on recurring regions     |

- **First milestone.** Build 1–4. Start 2A and 3A alongside 1A so the baseline precedes optimization. Measure
  unprofiled performance and collect profiles in separate runs on an otherwise idle device.
- **Evidence-dependent work.** Keep the compact loop for the scaling limits measured in 5. Require evidence
  of useful overlap before extending the lifetime of asynchronous work. Reopen dynamic claims in 6 only for a
  new payload with demonstrated imbalance. Assess 8 and 9 independently. Stop and retain a negative result when
  a gate fails. Do not spend the rest of a conditional budget to complete a checklist.
- **Service.** Phase 7 needs a qualified bounded profile and the
  [inference work](plan-inference.md#single-worker-service-prerequisites).
  It can run without 5, 6, 8 or 9. The service uses the existing static path until another one qualifies.

A phase is complete when its code, evidence, failure cases, limitations, examples and documentation are
reviewed. A negative experiment can settle an adoption decision. An unexecuted hardware test remains open.
Keep measured performance, unsupported combinations and untested hardware separate.

## Phase 1 — Select and deploy an implementation

### 1A — Typed contracts and eligibility

- [x] Derive a shared contract for interchangeable implementations from an ordinary `#[kernel]` binder.
      Use the existing [specialization and binding code](crates/ryft-macros/src/kernels/mod.rs).
      Keep ordinary calls, `#[kernel(inline)]` helpers and lower-level builders available. Extension-only
      definitions keep explicit compiler selection. Do not introduce another expression language.
- [x] Put the contract and eligibility checks in `ryft-kernels`. Start from an explicit, versioned
      reference, public array signature, placement, allowed mutations, aliases and per-output numerical policy.
      Keep ordinary execution available. A split attention region can have private intermediates while a fused
      one returns the same public results. Compare external state transitions too.
- [x] Use [KernelContract](crates/ryft-kernels/src/contracts.rs) for qualification and selection. Keep each definition's
      own semantic key, scheduled compiler configuration, binding, artifact and target identity. A common
      signature or label alone never proves equivalence. Specialize symbolic bounds before admission. Never
      reuse one definition's serialized artifact as another's.
- [x] Reject unsupported layouts, dynamic extents, missing transformations, scratch limits, modes and aliases
      with the reason and source location. Keep explicit derivative, batching and pure fallback rules.
      Cover independently authored helpers, swapped inputs, generics, renamed crates, incompatible outputs
      and same-shaped computations with different semantics in the integration suite.

**Exit.** One example using a generated binder can prepare the ordinary implementation and two different
kernel definitions, report why one was excluded and run the correct fallback. No XLA dependency enters
the macro or portable crate. A second example or fixture exercises a region spanning several launches.

### 1B — Session tuning and publication

- [x] Reuse [KernelTuner](crates/ryft-xla/src/kernels/tuning.rs) for the schedule search within a verified
      definition. Reuse its seed identity, cooperative deadline, cancellation, device gate and sample validation.
      Add one coordinator for different definitions and regions. One budget bounds the combined search,
      compilation count, retained bytes and warmup. Do not restart the clock or recursively lock the tuner.
- [x] Verify the ordinary result first. Use an identical, fresh snapshot for every mutable trial. Include the
      cost of deterministic resets when measuring mutable work. Check every output and proposed write before
      timing, including rejected speculation, masks, routing, signed zero, non-finite values and rounding.
      Preserve exact state and declared bitwise results. Recheck the ordinary dot algorithm and toolchain.
- [x] Fingerprint the reference, ordered candidate set, precision contract, workload and seeds, profile bounds,
      hardware, software, replay mode and measurement method. Persist validated complete records. Recheck live
      eligibility before [artifact reload](crates/ryft-xla/src/kernels/compilation.rs). Expose compile
      time, cache hit, artifact size, temporary storage, effective options, measured samples and rejection reasons.
- [x] Rank only qualified candidates. Filter by deadlines, memory and tail limits before using median, tail
      and a stable tie break. For short deployments include preparation amortized over the declared call count.
      Build a fresh catalog and replace the prior generation only after successful preparation. Retain old
      executable, buffers and weights through the final dependent event.
- [x] Distinguish unsupported candidates and numerical mismatches from execution failures. Abort a failed
      measurement, drain submitted work and leave the previous record intact. Never rerun an uncertain write.
      Test cancellation, corrupt records, cache misses, target drift, duplicate identities and replacement
      under load, including a search with only the reference.

**Exit.** Run ordinary, split and fused attention and ordinary versus direct routed projection through the
same selection API. Reload in a fresh process. Repeated eligible requests do no tracing, compilation or
search. Reproduce the ordinary fallback on unsupported hardware and on a performance miss. For Mini, retain
ordinary down unless a new comparison clears the [existing gate](#projection-boundaries).

## Phase 2 — Short requests and physical measurements

### 2A — Attribute the cost first

- [x] Extend the [short comparison](#dispatching-short-kernels-concurrently) at fixed
      depth. Preserve identical arrivals, warmed masks, input packets, prefix sharing, replacements, generations,
      cancellations and speculative rejections. Keep the long vector control and a dependent single stream.
- [x] Timestamp arrival, packing, admission, handoff, worker start, allocation, upload, submission, dependent
      copy, completion, wakeup, publication and drain. Track slot starvation, queue occupancy and bytes.
      Use paired controls to isolate device unpacking and dense result assembly. Correlate device events to
      requests. Report CPU and GPU intervals separately and count overlapping intervals once.
- [x] Measure [B200 physical traffic](#b200-qualification), L2 hit rates, occupancy and warp stalls for
      the ordinary and fused controls with separate timing runs. Keep the exact launch and replay records.
- [x] Repeat on [B200 with a fixed XLA algorithm](#fixed-algorithm-replay-on-b200) and warm-cache controls.
      Measure physical reads and writes, cache behavior,
      occupancy and warp stalls for the ordinary step and selected kernels. Record metric definitions,
      replay passes and launch identities. Use a separate unprofiled run for latency. Keep the original
      Stage 0 item open if Spark permissions still prevent access. Qualify another target separately.

### 2B — Shorten the measured path

- [x] [Measure host completion](#b200-qualification) separately from launch and output checks. Publish the
      PJRT fence result once after cleanup and reuse a resident input's layout after every local buffer agrees.
- [x] Reuse validated placement, checks, packet offsets, binding layout and destination slots where lifetime
      permits. Keep per-request key and generation checks. Compare inline, scoped workers and a prepared path.
      Bound host allocations and completion bookkeeping. Reclaim each slot after the last transport user.
- [x] Compare direct results with dense assembly and fixed row groups with independent launches. Admit only
      arrived work, impose a maximum batching delay, account for padding and scatter results by key. Preserve
      independent cancellation and prevent a slow or rejected row from publishing another row's state.
- [x] Measure the native submission boundary. Compare inline and worker calls with one invocation for
      several ready requests at the same generation. Keep the explicit kernels, typed copies and page
      versions fixed. Check field alignment, rejection, independent publication and failure during readback.
- [x] Qualify uncaptured, segmented and whole replay separately on compatible regions. Charge graph creation,
      private module retention, rebinding and invalidation. Test changing metadata, addresses, weights and
      delayed errors. Keep unsupported capture modes explicit and keep the ordinary launcher restrictions.
- [x] Reproduce typed and verified raw copies. Test full queues, callback failure, stale pages, shared prefix
      contention, oversubscription, silent retention after device completion and drop during dispatch.

**Exit.** Account for latency from arrival and service from admission, p50/p95/p99, throughput, startup,
retained bytes, copy intersections and time outside recorded GPU work. The previous typed comparison won
11 of 12 pairs yet increased service p95 from 3.19 to 4.14 ms. Packet and result copies occupied only
0.24–0.44% of those profiled windows. Require improvement over the best applicable existing policy on held-out
traffic. Keep inline available when tail latency or contention outweighs the gain.

## Phase 3 — Comparable performance and target coverage

### 3A — Matched independent implementations

- [x] Freeze shared input bytes and expected results for a tiled product, paged attention with short and
      skewed lengths, and a routed projection. Include tails, empty work, hidden state and awkward layouts.
      Use Python only in the comparison fixtures. Write independent Pallas and Triton implementations and
      include ordinary Ryft/XLA, explicit Ryft kernels and an applicable vendor control.
- [x] Pin tool versions, hardware, precision, dot algorithm where controllable, launch shapes, workspaces,
      cache state and warmup. Match useful work, masks, accumulation, rounding and output materialization.
      Allocate comparable search budgets. Publish both straightforward and tuned variants. Mark unmatched
      semantics or unavailable combinations explicitly. Keep timing on different machines in different rows.
- [x] Record author-written kernel and glue lines, variants compiled, first valid result, cold compilation,
      executable bytes, reload time where supported, resident kernel time, host latency, transfer-inclusive
      delivery, peak memory and numerical deviations. Separate compilation from asynchronous submission.
      Validate the measurement parser against incomplete runs, wrong output, reordered samples and cache hits.
- [x] Use [Triton's tuning interface](https://triton-lang.org/main/python-api/generated/triton.autotune.html)
      as a usability comparison. A run of Ryft through its Triton compiler is a separate competitor in the
      table from a hand-written Triton program.

### 3B — Admission and hardware qualification

- [x] Emit a `KernelCompilerReport` for each requested stage count, buffering depth, memory budget, layout, precision
      and instruction choice. Distinguish applied, ignored, emulated and rejected settings. Reject unmet
      mandatory requirements. Pass the report to `KernelCompilerConfiguration::code_generation_key`, then pass
      the result to `KernelCompilerReport::tuning_key` to avoid ranking equivalent trials for the same kernel
      as independent wins.
- [x] Cover the first missing precision case with a dense F16 Triton path for the comparison tiles, including
      conversion, masked loads, reductions and F32 accumulation. Reject unqualified mixed layouts. Test
      replicated and manually sharded inputs, extension-only definitions and cross-target artifact rejection.
- [x] Repeat the [existing matrix](crates/experimental/README.md#checking-gpu-results) on GB10 and count
      verified lowering, execution and reload separately. Exercise CUDA Triton, cuTile and Mosaic where
      supported. Include required rejection of WGMMA and tensor memory on GB10.
- [ ] Run the Triton/ROCm launcher and artifact test on an AMD device.
- [ ] Run WGMMA on a compatible Hopper target.
- [x] Run tensor memory on [B200](#b200-qualification). Check the matrix instructions, completion, reload,
      exact results, input preservation and the unsupported WGMMA path.

**Exit.** A reader can reproduce every comparison and identify unsupported rows. Report device spans and
whole-call results even when they disagree. Hardware availability controls qualification. Do not infer a
framework-wide speed ranking from a single profile.

## Phase 4 — Finite device tile pipeline

- [x] Start with a fixed, small double buffer inside a single program and region. Use private scratch,
      existing copy and wait operations, and ordinary inline helpers. Keep unrolling within a declared budget.
      The [host pipeline](crates/ryft-kernels/src/pipeline.rs) continues to submit whole requests.
- [x] Teach [Mosaic memory lowering](crates/ryft-mosaic/src/kernels/gpu/lowering/memory.rs) to admit
      independent cooperative work between issue and wait. Track pending groups, every alias and participating
      thread. Wait for the required prefix of issued groups. Preserve full drains where independence is unknown.
      Prevent access before visibility and reuse before the last consumer.
- [x] Start with aligned F32. Qualify BF16 with checked vector packing or a supported descriptor path,
      including alignment, byte extent, masked tails and scalar cleanup. Model barrier generations, scratch,
      padding, resource limits and maximum outstanding groups in the synchronization checker. Make consumed
      buffering choices part of the compiler configuration key. Retest reload and retuning.
- [x] Exercise zero, one, two and many tiles, overlapping views, conditional participation, stale waits,
      short tails, excess storage and failed admission. Compare scalar, single-buffered and double-buffered
      forms on the host and hardware. Check emitted instructions, register use, memory and device spans.
- [ ] Measure cycles of actual copy and computation overlap with the hardware counters in 2A. Partial waits
      establish the allowed ordering. The [B200 counters](#fixed-algorithm-replay-on-b200) confirm the issued
      copies but lack a count of simultaneous copy and computation cycles. The GB100 inventory lists
      separate counters for the tensor, tensor memory and TMA pipelines. None identifies simultaneous
      arithmetic and global-to-shared copy activity on an SM. Keep this open for a suitable measurement.

**Exit.** Ship one documented bounded helper with a serial reference and one verified native implementation
where supported. No outstanding user token escapes its region. Keep the optimization opt-in if the same
workload does not improve. Record why any native path failed rather than reporting a hint as evidence.

## Phase 5 — Rotating buffers and warp specialization

**Bounded rotation and warp specialization.** The [matrix experiment](#matrix-scaling-on-the-spark) showed
that the storage required by full unrolling grows with the number of tiles. After [improving ordinary
loops](#ordinary-loops-and-matrix-accumulation), all measured shapes fit, including the four previously
rejected 32-tile variants. A compact loop keeps storage independent of the reduction length. Use ordinary
loops as the first comparison for explicit scheduling.

- [x] Add a bounded tile loop with an explicit bound, window, stage count and carry. Use the canonical
      `WhileOperation`, scratch, copy and wait operations and their existing interpreters. A full window
      issues the first copies, consumes in order, refills each released slot and drains before the backedge.
      A shorter final window handles the remainder. User tokens retain their lexical wait rule.
- [x] Verify the active slots, wraparound, per-tile carry types and reference identity, uniform participation,
      read-only source mappings, scratch use and drains for a single cooperating block. Reject unsupported
      storage, shapes and control flow before launch. Lower eligible F32, F16 and BF16 copies to Mosaic `cp.async`.
- [x] Round-trip definitions, exercise batching and check rejection by the entry-only scratch paths in
      Triton and cuTile. The existing semantic key covers the operations and regions that actually run.
      Mosaic's configuration digest includes the modified lowering sources. No serialized operation changed.
      Compare numerical output, instructions, compile time, storage and latency with Phase 4 on the Spark.
- [x] Prove counted ranges over the ordinary staged loop, preserve separate dot and sum rounding, and
      avoid redundant shared copies for single-use products and exclusive accumulators. Check grouped
      BF16 loads against the original compiler, including short loops and the largest admitted shapes.
- [x] Separate [synchronous host costs](#kernel-uploads-and-completion-on-the-spark) from device time.
      Compare upload order and bounded polling on the same executable. Keep blocking waits available.
- [x] [Test the window boundary](#ragged-workers-on-b200) with a new imbalanced workload. Keep transfers
      inside the window while direct loads win. Reopen only for a competitive workload limited by drains.
      A group that survives a backedge needs explicit generation and phase tracking, producer and consumer
      sets, uniform barriers and delayed release through the last asynchronous matrix read.
- [x] Lower one eligible Mosaic path with asynchronous global-to-shared transfers, pipelined matrix work and
      distinct producer and consumer warps. Check descriptor lifetimes, phase advancement and cleanup on
      short loops. Compare a shared-work schedule against specialized warps on the same hardware. Use the
      [Pallas Mosaic GPU pipeline](https://docs.jax.dev/en/latest/pallas/gpu/pipelining.html) as a control.

**Decision.** The [Mosaic comparison](#b200-qualification) qualifies bounded accumulation within each block.
The portable tile loop drains outstanding groups inside each window. The separate
[cuTile schedule](#persistent-dense-products-on-b200) advances the barrier phase across output tiles
inside a block. No user token escapes its window. Keep dedicated producer warps opt-in.

## Phase 6 — Bounded persistent workers

**Static workers qualified on December 14.** The [Spark tests](#bounded-workers-on-the-spark) cover
a finite launch with independent tasks. A device service accepting an unbounded stream of new requests
would require a separate protocol.

- [x] **6A. Independent claims.** Repeat the [original CUDA comparison](#independent-task-scheduling)
      and compare a second, stateful workload using the same computation for direct, cyclic, chunked,
      bucketed and ticket assignments in Triton. Include planning, reset, transfers and completion.
      Neither experiment supports a returned-value atomic. Keep the existing accumulation contract.
- [x] **6A. Static assignment.** Bind the checked task index in the body and block mappings with
      `grid(task = cyclic(workers, rounds, chunk))`. Check empty grids, overflow, tails, coverage,
      conflicting writes, batching, specialization and source identity. Use the same tiling proof for
      native copy bounds and BF16 alignment.
- [x] **6B. Publication.** Exercise a producer and consumer sharing private scratch, a matching wait and
      an observable update. Replay a complete instruction order under the host scheduler's existing
      limits and reproduce a failed run. Inputs are ready before launch. No task reads another task's
      output. Completion publishes the results, so cross-worker release and acquire would buy nothing here.
- [x] **6C. Progress.** Exercise serialized workers and an oversubscribed ordinary launch. The bound
      is explicit and no block waits for another to become resident. No cooperative launch is required.

**Conditions for further work.** The [B200 comparison](#ragged-workers-on-b200) resolves the current
adoption decisions. Each extension still needs its own qualifying workload.

- [x] Compare tickets with the best eligible static policy on changing, imbalanced work. Keep static
      assignment. Reopen dynamic claims only for a repeatable end-to-end gain.
      Define a dedicated bounded counter with explicit type, storage, scope and ordering. Verify alignment,
      ownership, empty work, terminal claims and overflow. Qualify one CUDA path through Triton, check
      rejection elsewhere and compare with host interleavings.
- [x] Check whether one worker consumes results from another. Neither workload does. Add cross-worker
      release and acquire only for a further measured benefit. Separate claims from
      publication. Specify initialization, participants, visibility, retirement after the last asynchronous
      consumer and generation rollover. Model delayed producers, stale observations, divergent participants
      and exhaustion. Require bounded replay before admitting more patterns.
- [x] Check the need for simultaneous residency. Independent workers can run in any order. A paired
      matrix experiment also lost to independent blocks. Qualify a cluster mode only when required.
      Validate resources, geometry and support before submission. Include the requirements in cache identity,
      artifact loading and graph eligibility. Never launch a known unsafe grid to test rejection.

## Phase 7 — Qualify the selected region in service

**Dependency.** The [inference plan](plan-inference.md#single-worker-service-prerequisites) owns the
engine, model integration, learner, transport, external baselines and service acceptance criteria.
Keep this work in the existing crates. Do not add a serving runtime to qualify a kernel.

- [x] Exercise changing membership in a fixed-width packet, one compact readback and independent
      decisions for each page. Require exact agreement on published bytes and generations, including
      cancellation, and check lane and weight changes with the same compiled program.
- [x] Check two-row BF16 append against serial decoding and independently replay the reduced F32
      predictions. Preserve exact token IDs, exact cache bytes against the ordinary decoder and the
      `2e-5` absolute log probability tolerance. Record operand precision with the results.
- [x] Exercise both choices of a [routed profile](crates/ryft-kernels/tools/benchmarks/kernels/profile.rs)
      under one kernel contract. Check mixed membership, clipped routes, independent cancellation and
      a weight change without using a serving runtime. Reload the direct kernel on Triton and cuTile
      and the ordinary gather and dot on XLA. Compare both choices at every step.
- [ ] Once the service is available, supply the selected kernel and ordinary fallback under one
      contract. Start with direct gate/up and ordinary down where the precision and compiler match.
      Verify routing, outputs, aliases and state before collecting paired traces.
- [ ] Use the [service comparison](plan-inference.md#service-qualification-for-the-kernel-comparison)
      to attribute measured differences to the kernel. Keep failed signatures on the ordinary path.

**Exit.** Stage 4 stays open until the registered comparison passes. The
[kernel checks](#kernel-prerequisites-for-phase-7) alone cannot establish service performance.

## Phase 8 — One native device communication path

**Qualified for [one local B200 pair](#b200-qualification).** The optional
[CUDA provider](crates/ryft-cuda/src/collectives/mod.rs) owns both ranks and issues NCCL and cuBLAS
calls from one host thread. One ordered pair of distinct devices, one width and one input generation
describe every participant. Upload completes before either rank can submit. Each submission holds
exclusive access until both completion events succeed or both ranks are quarantined.
[Pipeline cancellation](crates/ryft-kernels/src/pipeline.rs) drains work without publishing either result.

Keep ordinary XLA as the baseline. The [distributed wrapper](crates/ryft-xla/src/kernels/distributed.rs)
still coordinates host transfers. Direct device access uses a separate group definition and launcher.
Ordinary local-mesh admission is unchanged. Both GPU paths require a single process.

- [x] Pick one supported CUDA topology, two local ranks and one tiled all-gather plus product. Compare
      explicit XLA communication, separate communication and compute, and overlapped execution. Include a
      [Pallas collective comparison](https://docs.jax.dev/en/latest/pallas/gpu/collective_matmul.html)
      only with compatible hardware and semantics.
- [x] Keep registration, context ownership and release in the CUDA provider. Agree on participants,
      transport, generation, shape, ordering and collective sequence before touching peer storage. Verify
      remote visibility, progress and explicit completion. Keep device pointers out of persistent artifacts.
- [x] Test mismatched ranks, skew, missing participants, cancellation, failure during issue, unknown
      completion, replay rebuild and coordinated teardown. Quarantine uncertain resources until reclamation
      is safe. Keep native local-mesh checks intact for ordinary kernels.

**Exit.** Verify peer activity, overlap, received values and end-to-end gains including communication,
initialization and retained storage. Require a real multi-GPU run. Single-device Spark results cannot
close this phase.

### Phase 8A — Immutable peer inputs in cuTile

**Verified on two B200s.** The [macro](crates/ryft-macros/src/kernels/mod.rs) accepts
`#[input(peer = local)]` on an immutable reference. Supply only local input types to `definition`.
The resulting [PeerKernel](crates/ryft-kernels/src/peers.rs) retains the physical body and a binding
for every peer parameter. Run it with `interpret` on the host or compile it with
[`Compiler::compile_peer`](crates/ryft-cuda/src/kernels/cutile/compiler.rs). The
[paired launcher](crates/ryft-cuda/src/collectives/peers.rs) requires 64-bit Linux, CUDA 13, an NVLink pair
and matching SM 100 or 103 targets. SM 103 has no hardware qualification yet.

- [x] Give a kernel a checked read-only view of an input on the other rank of a local pair. Bind the
      two ranks and their local inputs together. Keep normal local calls and dispatch independent.
      Reject aliases with writable parameters, stale bindings and unsupported targets before launch.
- [x] Use [Tile IR 13.5](https://docs.nvidia.com/cuda/tile-ir/13.5/sections/prog_model.html#multi-gpu-communication)
      unicast views for peer loads. Preserve 13.3 for ordinary kernels. Serialize the bindings beside the versioned
      kernel source, validate them on decode and check them against the artifact on reload. Keep physical
      addresses and CUDA resources out of the definition and serialized artifacts.
- [x] Map the inputs on two NVLink peers, complete both uploads before issue and retain storage through
      both completions. Check reversed device order, distinct shards, reuse, host interpretation and
      failure paths. Verify direct reads on B200 without a host gather or a separate communication kernel.

### Phase 8B — Remote writes and synchronization

- [x] Support `#[output(peer, ...)]` for a complete result written into a separate buffer on the receiving
      device. Check initialization and disjoint writes. Reject reads, swaps and accumulation. Use one writer
      per result. Publish only after both completion events and drain cancellation before reusing storage.
- [x] Test a [bounded publication protocol](#bounded-publication-experiment) in isolation on B200.
      Publish a copy with system-scoped release, check it with system-scoped acquire and fall back to
      immutable inputs when the copy is unavailable. Exercise skew, cancellation and partial issue.
- [x] Derive [copy and flag bounds](crates/ryft-kernels/src/peers.rs) from one immutable peer input
      and its aligned, complete row windows. Accept `chunk_elements` on that input. Check the physical
      grid, scratch layout, resource limits and binding on compilation and replay. Order both flag
      resets before either launch. Use one virtual address for each shared allocation.
- [x] Check [system release and acquire](crates/ryft-cuda/src/kernels/cutile/lowering/staging.rs)
      separately from local instruction order. Exercise repeated readers, reversed device order,
      a withheld launch, cancelled work, replacement inputs and failures during issue on B200.
- [x] Prove the exact set of chunks for [aligned windows covering parts of several rows](#staged-windows-on-b200)
      and multiple staged inputs. Bound total storage and flag checks, then measure joint publication.
- [x] Reject ragged windows, arbitrary element strides, shard crossings and physical grids that could
      duplicate or omit a writer. Recheck the combined producer and consumer count on replay. Bind the
      original, copy and signal storage through a single address each. A grid never writes through one
      alias and reads through another. Any future exception needs a visibility proof and an alias fence.
- [x] Verify progress without requiring a producer to become resident. Chain the bounded acquires into
      one decision, use the original inputs if any flag is missing and never poll a peer. The two clears
      precede both grids. No author-visible wait or reusable barrier is admitted by this protocol.

### Phase 8C — Fused collective computation

- [x] Express a two-rank gather and matrix product inside `#[kernel]`. Check gathered values and F32
      products independently for both ranks and generations. Measure remote traffic and repeated loads.
- [x] Compare with the [qualified provider](#b200-qualification) and ordinary XLA using matched work,
      resident inputs, both execution orders, startup, completion, teardown and retained memory.
      Keep the explicit provider available when the fused path loses.
- [x] Lower proven counted loops and complete matrix tiles directly. Measure the compiler change on
      the original fixture, then compare direct and staged bindings of the same program. Preserve
      separate dot and addition rounding. Check partial tiles, masks and fractional inputs.
- [x] Isolate the [resident matrix product](#local-matrix-computation-on-b200) with the same tiles and
      precision. Measure register pressure, stalls and tensor pipeline activity. Support bounded partial
      unrolling in `#[kernel]` and qualify separate schedules for the local and fused kernels.
- [x] Test [input tile reuse](#input-tile-reuse-on-b200) across output blocks and ways to issue loads
      alongside independent products. Check generated code, cold compilation, traffic and numerical
      results on both workloads. Keep the existing dot and addition rounding contract.
- [x] Isolate the cost of materializing the gathered output and selecting between local and peer inputs.
      Check register use and the dependencies between the gather store and independent reads. Keep
      publication and alias checks. Compare copying [gathered inputs](#gathered-inputs-on-b200)
      before and during the kernel while keeping the same contraction loop.
- [x] Compare [packed inputs](#packed-matrices-on-b200), independent pairs of products, load hints,
      operand orientation and tile sizes. Preserve separate dot and addition rounding. Include preparation,
      transfers and completion when deciding whether to reuse the packed layout.
- [x] Recover the roughly 69 µs gap in the [resident product](#three-stage-panel-products-on-b200).
      Preserve independent dot rounding, paired completion and explicit layout and schedule selection.
- [x] [Overlap publication with the faster product](#overlapping-a-dense-product-on-b200) while returning
      the complete row-major gather.
      Measure conversion, publication, remote fallback, buffer reuse and completion against the same
      library provider. Require additional compute savings if communication cannot be fully hidden.
- [x] Separate submission cost from dense tile loading. Reuse [workers across tiles](#persistent-dense-products-on-b200)
      and compare with the original grid and NCCL/cuBLAS. Check both orders, independent builds, partial
      waves, fractional inputs, artifact replay and completion on both ranks.

The [gather cases](crates/ryft-kernels/tools/benchmarks/collective/peer.rs) match both generations
exactly. [Staging](#checked-staging-and-matrix-lowering-on-b200) removes almost all repeated peer
traffic in the measured run. With two launches per device the dense product overlaps the entire peer
copy with the local rows. Prefer the qualified persistent schedule for repeated calls with these
dimensions, devices and precision. Keep the provider available and measure other shapes independently.

### Phase 8D — Broader communication support

- [x] Extend [single-process gathers](#group-operations-on-b200) to two through eight GPUs. Check
      every rank count on NVLink, nonconsecutive ordinals, generation replacement and teardown.
- [x] Verify multicast stores and integer load-reduce in isolation. Support a single read-only
      `#[input(sum = local, ranks = N)]` in cuTile. Require complete partition loads and an immutable
      local contribution from every rank. Check wrapping arithmetic, capability, replay and cleanup.
- [x] Give each rank one disjoint shard of a [multicast output](#publishing-peer-results-on-b200).
      Check completion and cancellation before publication. Keep reductions limited to the existing
      wrapping integer sum until another reduction has a numerical contract and reference tests.
- [x] Execute peer programs with XLA collectives around a local Mosaic kernel. Check axis size and
      placement, order, buffer lifetime, replay, partial evaluation and batching. Direct peer pointers
      remain unavailable to Mosaic because its launch barrier does not protect readers after launch.
- [x] Qualify [rendezvous and lifetime](#publishing-peer-results-on-b200) for a trusted pair of Linux
      processes using a direct peer input. Exercise cancellation, lost completion and replacement.
      Keep the public launcher single-process. Other protocols and fabrics need separate qualification.

## Phase 9 — Conservative automatic outlining

**Start when** at least two explicit, qualified regions share a stable pattern whose repeated authoring
cost or missed optimization is measurable.

- [ ] Begin with one pure, fixed-shape pattern, then one additional independently qualified form. Make
      recognition opt-in. Match normalized operations and typed boundaries. Prove effects, aliasing, shapes,
      placement, numerical policy, ordered checks, control flow and transform legality before replacement.
- [ ] Preserve the original reference program and use the same Phase 1 qualification flow. Include pass
      version, pattern, selected implementation and configuration in cache keys. Explain positive, rejected
      and missed matches to the user. Fall back before dispatch on any inconclusive proof.
- [ ] Compare original, explicit and outlined variants on held-out inputs. Perturb precision, layouts,
      aliases, hidden state, dynamic bounds and control flow. Exercise staging, transformations, serialization,
      reload and compiler-budget exhaustion.

**Exit.** Demonstrate the same correctness and performance as the explicit implementation within the
declared bounds, including compilation cost and cache reuse. Retain explicit author control.

## Verification and adoption

- [x] Reuse existing operations. Check construction, signatures, effects, references, aliasing, discharge,
      interpretation, partial evaluation, batching, differentiation, transposition, placement, serialization,
      lowering, execution, rejected cases and documentation. Cover direct binding and replay. Test nested
      transformations and manual variation. Preserve existing unsupported behavior unless deliberately extended.
- [x] Keep tests with each owner. Run focused cases, affected library suites, macro integration and UI tests,
      kernel doctests, strict Clippy and rustdoc. Run the XLA library suite for staging or transformation
      changes. Run affected adapters, Python analyzer tests and examples. Use a 600-second timeout per
      potentially expensive command. Record skips, failures, exact feature sets and builds.
- [x] Freeze tuning and holdout shapes, arrivals, seeds, tolerances, startup and memory budgets before tuning.
      Run paired orders in fresh processes, with unrestricted and fixed CPU placement on Spark. Record clocks,
      power and utilization at process boundaries. Compare unprofiled elapsed times within the same target and process.
      Report variation across runs. Do not pool different hardware into one speedup.
- [x] For adoption, propose the existing Mini screen of at least 10% repeatable median improvement with
      at most 5% p95 regression on controls for new kernel optimizations. Apply the original absolute Mini
      limits only to those registered profiles. An interval that includes no gain warrants further measurement.
      Phase 7 uses the different service criteria above. Correctness and resource limits take precedence.
- [x] Reproduce tables from retained samples and reduced traces, retain source and artifact identities,
      document counter availability, and refresh the [implementation status](#implementation-status) only for
      evidence obtained. Re-estimate the remaining phases after 1, 3 and 4 and after each conditional gate.

## Estimates

These are incremental handwritten **nonblank lines added or substantially rewritten** from the December 13
working tree at `0f7088346`, including the short-request changes already present. Existing changes to the
XLA tuner are baseline work. Files can appear in several phases. Within each scope the count of paths is
distinct and each line has one owner. Amounts are planning estimates, not predictions of patch size.

| Scope                       | Files | Production |   Tests |   Docs |   Total |           Range |
|-----------------------------|------:|-----------:|--------:|-------:|--------:|----------------:|
| First milestone             |    97 |      4,815 |  16,418 |  2,550 |  23,783 |   15,400–35,700 |
| Service comparison only     |     6 |          5 |     875 |     80 |     960 |       600–1,500 |
| First milestone and service |   101 |      4,820 |  17,293 |  2,630 |  24,743 |   16,000–37,200 |
| Conditional work only       |   122 |     12,012 |  26,672 |  4,823 |  43,507 |   23,900–80,500 |
| All kernel work             |   161 |     16,832 |  43,965 |  7,453 |  68,250 |  40,000–117,700 |

The first four phases stand alone. Adding 7 assumes an available service. The full kernel estimate
includes every gated branch. Count each shared path once and do not sum the cumulative rows.

### Estimates by phase

| Phase | Files | Production |  Tests |  Docs |  Total |
|-------|------:|-----------:|-------:|------:|-------:|
| 1     |    32 |      1,927 |  4,650 |   914 |  7,491 |
| 2     |    33 |        765 |  3,900 |   464 |  5,129 |
| 3     |    40 |        570 |  4,024 |   540 |  5,134 |
| 4     |    31 |      1,553 |  3,844 |   632 |  6,029 |
| 5     |    41 |      2,666 |  5,192 |   927 |  8,785 |
| 6     |    85 |      5,226 | 12,150 | 2,231 | 19,607 |
| 7     |     6 |          5 |    875 |    80 |    960 |
| 8     |    55 |      2,860 |  6,030 | 1,166 | 10,056 |
| 9     |    30 |      1,260 |  3,300 |   499 |  5,059 |

### Allocations by task

| Item | Deliverable                        | Files | Production |  Tests |  Docs |  Total |
|------|------------------------------------|------:|-----------:|-------:|------:|-------:|
| 1A   | Typed contracts and eligibility    |    15 |        875 |  1,840 |   478 |  3,193 |
| 1B   | Session tuning and publication     |    19 |      1,052 |  2,810 |   436 |  4,298 |
| 2A   | Host attribution and counters      |    10 |          0 |  1,115 |    82 |  1,197 |
| 2B   | Prepared dispatch and row grouping |    27 |        765 |  2,785 |   382 |  3,932 |
| 3A   | Matched Pallas and Triton runs     |    14 |          0 |  2,096 |   140 |  2,236 |
| 3B   | Target support and diagnostics     |    30 |        570 |  1,928 |   400 |  2,898 |
| 4    | Finite tile pipeline               |    31 |      1,553 |  3,844 |   632 |  6,029 |
| 5    | Rotating stages and warp roles     |    41 |      2,666 |  5,192 |   927 |  8,785 |
| 6A   | Independent work claims            |    62 |      1,758 |  4,300 |   776 |  6,834 |
| 6B   | Publication and progress           |    56 |      2,613 |  5,865 | 1,055 |  9,533 |
| 6C   | Residency and launch contracts     |    27 |        855 |  1,985 |   400 |  3,240 |
| 7    | Service qualification              |     6 |          5 |    875 |    80 |    960 |
| 8    | Device peer communication          |    55 |      2,860 |  6,030 | 1,166 | 10,056 |
| 9    | Automatic outlining                |    30 |      1,260 |  3,300 |   499 |  5,059 |

### Counting and uncertainty

- Production includes Rust outside tests, generated-code templates, manifests, runtime adapters and the
  executable portions of examples. Count a macro template once. Tests include colocated tests, UI fixtures
  and expected diagnostics, benchmarks, Python comparisons and analyzers, GPU probes and fault injection.
  Documentation includes rustdoc, explanatory implementation comments, guides and changelogs.
- Exclude completed changes, deletions, unchanged moves, macro expansions, generated bindings, lockfiles,
  binary artifacts, traces, model weights and these planning documents. Reuse the original estimates
  by item for the still-relevant pieces of G–I, O and P. Reassign the queue
  fixture, staging rules and current owners. Replace the old M allowance with Phase 7. Do not sum old and new.
- The authoring work used 12,188 lines against 7,880 estimated. The
  follow-up used 15,556 against 10,635. The
  composition work used 10,118 against 20,027. Test reuse, diagnostic
  coverage and backend admission account for considerable uncertainty. Do not apply a uniform test ratio.
- Allow 65–150% on 1–4, 55–185% on 5, 6, 8 and 9, and 65–155% on 7.
  Sum the corresponding bounds and round outward to hundreds. These are planning ranges. Individual file
  estimates are less certain than aggregates. Hardware access, profiler permissions, numerical mismatches,
  unsuccessful experiments and platform bring-up can dominate elapsed time with little surviving code.
- Assume the current native toolchain, one implementation per new hardware mechanism, reuse of existing
  typed MLIR wrappers and no upstream compiler fork. Revisit the budget if new native interfaces or a
  different provider become necessary. Full parity with every JAX or Triton operation is outside this plan.

## File estimates

Each table uses paths relative to the indicated crate.
A bare phase number in the Items column includes all its tasks. Phase 7 covers the kernel comparison
in the existing benchmark crate. `Existing` includes files already in the working tree and `New`
indicates a proposed file. Preserve module ownership and use `mod.rs` for modules with children.

### Kernel work by file

<details>
<summary>crates/ryft-kernels · 23 files · 21,002 lines</summary>

| Path                            | Status   | Items                     |  Prod |  Tests |  Docs |  Total |
|---------------------------------|----------|---------------------------|------:|-------:|------:|-------:|
| `CHANGELOG.md`                  | Existing | 1A, 2B, 3B, 4, 5, 6, 8, 9 |     0 |      0 |    49 |     49 |
| `README.md`                     | Existing | 1A, 2B, 3B, 4, 5, 6, 8, 9 |     0 |      0 |   546 |    546 |
| `src/authoring/control_flow.rs` | Existing | 4, 5, 6A, 6B              |   465 |    750 |   142 |  1,357 |
| `src/authoring/mod.rs`          | Existing | 5, 6A, 6B                 |    90 |    170 |    35 |    295 |
| `src/authoring/references.rs`   | Existing | 5, 6A, 6B, 8              |   225 |    460 |    79 |    764 |
| `src/calls.rs`                  | Existing | 1A, 5, 6A, 6B, 9          |   222 |    480 |    65 |    767 |
| `src/compilation.rs`            | Existing | 1A, 3B, 4, 5, 6, 8        |   510 |    965 |   170 |  1,645 |
| `src/contracts.rs`              | Existing | 1, 2B, 6A, 8, 9           |   671 |  1,460 |   210 |  2,341 |
| `src/grids.rs`                  | Existing | 6B                        |    45 |    105 |    15 |    165 |
| `src/initialization.rs`         | Existing | 4, 5, 6A, 6B              |   435 |  1,010 |   120 |  1,565 |
| `src/inputs.rs`                 | Existing | 2B                        |   150 |    295 |    32 |    477 |
| `src/interpretation.rs`         | Existing | 4, 5, 6A, 6B              |   335 |    770 |    90 |  1,195 |
| `src/lib.rs`                    | Existing | 1A, 2B, 5, 6A, 6B, 8, 9   |    51 |      0 |   114 |    165 |
| `src/memory.rs`                 | Existing | 5, 6A, 6B                 |   505 |    840 |   158 |  1,503 |
| `src/operations.rs`             | Existing | 5, 6A, 6B, 8              |   370 |    535 |   115 |  1,020 |
| `src/pages.rs`                  | Existing | 2B, 6B                    |    70 |    245 |    15 |    330 |
| `src/pipeline.rs`               | Existing | 2B                        |   185 |    395 |    55 |    635 |
| `src/readback.rs`               | Existing | 2B                        |    50 |    110 |    18 |    178 |
| `src/scheduling.rs`             | Existing | 5, 6A, 6B                 |   440 |    830 |   113 |  1,383 |
| `src/serialization.rs`          | Existing | 4, 5, 6A, 6B, 8           |   275 |    590 |    60 |    925 |
| `src/tasks.rs`                  | New      | 6A, 6B                    |   440 |    710 |   150 |  1,300 |
| `src/transforms.rs`             | Existing | 4, 5, 6A, 6B, 9           |   170 |    560 |    52 |    782 |
| `src/validation.rs`             | Existing | 4, 5, 6A, 6B, 8, 9        |   485 |  1,000 |   130 |  1,615 |
| Total                           |          |                           | 6,189 | 12,280 | 2,533 | 21,002 |

</details>

<details>
<summary>crates/ryft-macros · 8 files · 2,072 lines</summary>

| Path                          | Status   | Items                   | Prod | Tests | Docs | Total |
|-------------------------------|----------|-------------------------|-----:|------:|-----:|------:|
| `CHANGELOG.md`                | Existing | 1A, 2B, 4, 5, 6A, 6B    |    0 |     0 |   29 |    29 |
| `README.md`                   | Existing | 1A, 4, 6A, 6B           |    0 |     0 |  128 |   128 |
| `src/kernels/capabilities.rs` | Existing | 6A, 6B                  |   40 |    85 |   10 |   135 |
| `src/kernels/control_flow.rs` | Existing | 4, 5                    |  235 |   295 |   39 |   569 |
| `src/kernels/generics.rs`     | Existing | 1A                      |   12 |    35 |    4 |    51 |
| `src/kernels/mod.rs`          | Existing | 1A, 2B, 4, 5, 6A, 6B    |  248 |   410 |   57 |   715 |
| `src/kernels/views.rs`        | Existing | 6A, 6B                  |   65 |   140 |   15 |   220 |
| `src/lib.rs`                  | Existing | 1A, 2B, 4, 5, 6A, 6B, 8 |    0 |     0 |  225 |   225 |
| Total                         |          |                         |  600 |   965 |  507 | 2,072 |

</details>

<details>
<summary>crates/ryft-macros-tests · 8 files · 1,521 lines</summary>

| Path                                | Status   | Items        | Prod | Tests | Docs | Total |
|-------------------------------------|----------|--------------|-----:|------:|-----:|------:|
| `tests/kernels/bounded_loops.rs`    | Existing | 6B           |    0 |    90 |    0 |    90 |
| `tests/kernels/control_flow.rs`     | Existing | 4, 5         |    0 |   305 |    0 |   305 |
| `tests/kernels/error_bodies.rs`     | Existing | 4, 5, 6A, 6B |    0 |   146 |    0 |   146 |
| `tests/kernels/error_bodies.stderr` | Existing | 4, 5, 6A, 6B |    0 |   175 |    0 |   175 |
| `tests/kernels/mod.rs`              | Existing | 6A           |    0 |     5 |    0 |     5 |
| `tests/kernels/specialization.rs`   | Existing | 1A           |    0 |   105 |    0 |   105 |
| `tests/kernels/tasks.rs`            | New      | 6A, 6B       |    0 |   325 |    0 |   325 |
| `tests/kernels/transforms.rs`       | Existing | 1A, 2B       |    0 |   370 |    0 |   370 |
| Total                               |          |              |    0 | 1,521 |    0 | 1,521 |

</details>

<details>
<summary>crates/ryft-xla · 18 files · 11,365 lines</summary>

| Path                             | Status   | Items                          |  Prod | Tests |  Docs |  Total |
|----------------------------------|----------|--------------------------------|------:|------:|------:|-------:|
| `CHANGELOG.md`                   | Existing | 1B, 3B, 6B, 6C, 8, 9           |     0 |     0 |    29 |     29 |
| `README.md`                      | Existing | 1B, 6B, 8, 9                   |     0 |     0 |   203 |    203 |
| `src/compilation/analysis.rs`    | Existing | 9                              |    85 |   220 |    25 |    330 |
| `src/compilation/functions.rs`   | Existing | 9                              |    45 |   100 |    15 |    160 |
| `src/compilation/keys.rs`        | Existing | 1B, 8, 9                       |   115 |   310 |    35 |    460 |
| `src/compilation/options.rs`     | Existing | 9                              |    40 |    80 |    10 |    130 |
| `src/compilation/persistence.rs` | Existing | 8, 9                           |    50 |   190 |    20 |    260 |
| `src/execution.rs`               | Existing | 8                              |    45 |   120 |    15 |    180 |
| `src/kernels/compilation.rs`     | Existing | 1B, 2B, 3B, 4, 5, 6B, 6C, 8, 9 |   445 | 1,135 |   132 |  1,712 |
| `src/kernels/distributed.rs`     | Existing | 8                              |    95 |   210 |    35 |    340 |
| `src/kernels/mod.rs`             | Existing | 1B, 6B, 8, 9                   |    66 |   120 |    85 |    271 |
| `src/kernels/outlining.rs`       | New      | 9                              |   480 |   900 |   125 |  1,505 |
| `src/kernels/peers.rs`           | New      | 8                              |   215 |   375 |    75 |    665 |
| `src/kernels/selection.rs`       | New      | 1B, 2B, 3B, 8, 9               |   765 | 1,430 |   165 |  2,360 |
| `src/kernels/staging.rs`         | Existing | 1B, 5, 6B, 6C, 8, 9            |   405 |   890 |   110 |  1,405 |
| `src/kernels/tuning.rs`          | Existing | 1B, 4, 9                       |   260 |   690 |    68 |  1,018 |
| `src/lib.rs`                     | Existing | 1B, 8, 9                       |    14 |     0 |    18 |     32 |
| `src/sessions/runtimes.rs`       | Existing | 8                              |    95 |   175 |    35 |    305 |
| Total                            |          |                                | 3,220 | 6,945 | 1,200 | 11,365 |

</details>

<details>
<summary>crates/ryft · 4 files · 601 lines</summary>

| Path                           | Status   | Items  | Prod | Tests | Docs | Total |
|--------------------------------|----------|--------|-----:|------:|-----:|------:|
| `CHANGELOG.md`                 | Existing | 1A, 6A |    0 |     0 |   10 |    10 |
| `Cargo.toml`                   | Existing | 1B, 6A |    8 |     0 |    0 |     8 |
| `examples/bounded_workers.rs`  | New      | 6A, 6B |  125 |   110 |   45 |   280 |
| `examples/kernel_selection.rs` | New      | 1      |  165 |    80 |   58 |   303 |
| Total                          |          |        |  298 |   190 |  113 |   601 |

</details>

<details>
<summary>crates/ryft-core · 15 files · 2,077 lines</summary>

| Path                                    | Status   | Items     | Prod | Tests | Docs | Total |
|-----------------------------------------|----------|-----------|-----:|------:|-----:|------:|
| `CHANGELOG.md`                          | Existing | 6A, 6B, 9 |    0 |     0 |   15 |    15 |
| `src/arrays/references.rs`              | Existing | 6A        |   25 |    80 |    8 |   113 |
| `src/lib.rs`                            | Existing | 6A        |    3 |     0 |    4 |     7 |
| `src/operations/control_flow/while.rs`  | Existing | 6A        |   10 |    45 |    5 |    60 |
| `src/programs/builders.rs`              | Existing | 6A        |   15 |    45 |    5 |    65 |
| `src/programs/effects.rs`               | Existing | 6A, 6B    |  115 |   255 |   70 |   440 |
| `src/programs/operations.rs`            | Existing | 6A        |   15 |    35 |    5 |    55 |
| `src/programs/references/analysis.rs`   | Existing | 6A, 6B    |  100 |   230 |   30 |   360 |
| `src/programs/references/discharge.rs`  | Existing | 6A, 6B    |   45 |   125 |   15 |   185 |
| `src/programs/references/mod.rs`        | Existing | 6A        |    3 |     0 |    6 |     9 |
| `src/programs/references/operations.rs` | Existing | 6A, 6B    |   35 |   100 |   10 |   145 |
| `src/programs/references/transforms.rs` | Existing | 6A        |   25 |    60 |    8 |    93 |
| `src/programs/regions.rs`               | Existing | 9         |   40 |    85 |   15 |   140 |
| `src/programs/serialization.rs`         | Existing | 6A, 6B    |   40 |   115 |   15 |   170 |
| `src/programs/transforms.rs`            | Existing | 9         |   60 |   145 |   15 |   220 |
| Total                                   |          |           |  531 | 1,320 |  226 | 2,077 |

</details>

<details>
<summary>crates/ryft-mosaic · 11 files · 7,357 lines</summary>

| Path                                     | Status   | Items            |  Prod | Tests | Docs | Total |
|------------------------------------------|----------|------------------|------:|------:|-----:|------:|
| `CHANGELOG.md`                           | Existing | 3B, 4, 5         |     0 |     0 |   14 |    14 |
| `README.md`                              | Existing | 3B, 4, 5         |     0 |     0 |  142 |   142 |
| `src/kernels/gpu/authoring.rs`           | Existing | 5                |    70 |   125 |   30 |   225 |
| `src/kernels/gpu/lowering.rs`            | Existing | 4, 5             |   400 |   665 |   90 | 1,155 |
| `src/kernels/gpu/lowering/memory.rs`     | Existing | 4, 5             |   490 |   730 |  100 | 1,320 |
| `src/kernels/gpu/lowering/mma.rs`        | Existing | 5                |   165 |   250 |   45 |   460 |
| `src/kernels/gpu/lowering/module.rs`     | Existing | 4, 5             |   230 |   280 |   55 |   565 |
| `src/kernels/gpu/lowering/validation.rs` | Existing | 4, 5, 6A, 6B, 8  |   285 |   545 |   65 |   895 |
| `src/kernels/gpu/mod.rs`                 | Existing | 3B, 4, 5, 6A, 6B |   201 |   465 |   62 |   728 |
| `src/kernels/gpu/operations.rs`          | Existing | 5                |    95 |   165 |   25 |   285 |
| `src/kernels/gpu/synchronization.rs`     | Existing | 4, 5, 6A, 6B     |   498 |   940 |  130 | 1,568 |
| Total                                    |          |                  | 2,434 | 4,165 |  758 | 7,357 |

</details>

<details>
<summary>crates/ryft-triton · 8 files · 4,594 lines</summary>

| Path                             | Status   | Items            |  Prod | Tests | Docs | Total |
|----------------------------------|----------|------------------|------:|------:|-----:|------:|
| `CHANGELOG.md`                   | Existing | 3B, 6, 8         |     0 |     0 |   24 |    24 |
| `README.md`                      | Existing | 3B, 6, 8         |     0 |     0 |  139 |   139 |
| `src/kernels/compiler.rs`        | Existing | 3B, 6, 8         |   190 |   395 |   52 |   637 |
| `src/kernels/lowering/arrays.rs` | Existing | 3B               |    85 |   145 |   18 |   248 |
| `src/kernels/lowering/memory.rs` | Existing | 3B, 6A, 6B, 8    |   550 |   865 |  150 | 1,565 |
| `src/kernels/lowering/mod.rs`    | Existing | 3B, 5, 6A, 6B, 8 |   309 |   595 |   87 |   991 |
| `src/kernels/mod.rs`             | Existing | 3B, 6, 8         |   150 |   330 |   52 |   532 |
| `src/xla.rs`                     | Existing | 3B, 6C, 8        |   125 |   295 |   38 |   458 |
| Total                            |          |                  | 1,409 | 2,625 |  560 | 4,594 |

</details>

<details>
<summary>crates/ryft-cuda · 18 files · 6,845 lines</summary>

| Path                                    | Status   | Items             |  Prod | Tests | Docs | Total |
|-----------------------------------------|----------|-------------------|------:|------:|-----:|------:|
| `CHANGELOG.md`                          | Existing | 3B, 6C, 8         |     0 |     0 |   14 |    14 |
| `README.md`                             | Existing | 2B, 3B, 6A, 6C, 8 |     0 |     0 |  156 |   156 |
| `src/artifacts.rs`                      | Existing | 6C, 8             |   155 |   325 |   50 |   530 |
| `src/drivers.rs`                        | Existing | 6C, 8             |   365 |   625 |   95 | 1,085 |
| `src/errors.rs`                         | Existing | 6C, 8             |    40 |    80 |   15 |   135 |
| `src/ffi.rs`                            | Existing | 6C, 8             |   175 |   100 |   50 |   325 |
| `src/graphs.rs`                         | Existing | 2B, 6C, 8         |   150 |   400 |   52 |   602 |
| `src/kernels/cutile/compiler.rs`        | Existing | 3B                |    47 |   105 |   15 |   167 |
| `src/kernels/cutile/lowering/memory.rs` | Existing | 6A, 6B            |    30 |    85 |   10 |   125 |
| `src/kernels/cutile/lowering/mod.rs`    | Existing | 5, 8              |    59 |   140 |   17 |   216 |
| `src/kernels/mod.rs`                    | Existing | 8                 |     5 |     0 |    5 |    10 |
| `src/kernels/peers.rs`                  | New      | 8                 |   240 |   285 |   60 |   585 |
| `src/launchers.rs`                      | Existing | 2B, 6C, 8         |   190 |   460 |   65 |   715 |
| `src/launches.rs`                       | Existing | 6C, 8             |   115 |   260 |   40 |   415 |
| `src/lib.rs`                            | Existing | 6C, 8             |    20 |     0 |   35 |    55 |
| `src/peers.rs`                          | New      | 8                 |   310 |   450 |   95 |   855 |
| `src/xla/mod.rs`                        | Existing | 6C, 8             |   170 |   370 |   50 |   590 |
| `src/xla/pjrt.rs`                       | Existing | 6C, 8             |    75 |   165 |   25 |   265 |
| Total                                   |          |                   | 2,146 | 3,850 |  849 | 6,845 |

</details>

<details>
<summary>crates/ryft-rocm · 4 files · 283 lines</summary>

| Path               | Status   | Items | Prod | Tests | Docs | Total |
|--------------------|----------|-------|-----:|------:|-----:|------:|
| `README.md`        | Existing | 3B    |    0 |     0 |   35 |    35 |
| `src/launchers.rs` | Existing | 3B    |    0 |   125 |    0 |   125 |
| `src/lib.rs`       | Existing | 3B    |    0 |     0 |    8 |     8 |
| `src/xla.rs`       | Existing | 3B    |    0 |   115 |    0 |   115 |
| Total              |          |       |    0 |   240 |   43 |   283 |

</details>

<details>
<summary>crates/experimental · 38 files · 9,193 lines</summary>

| Path                                       | Status   | Items                   | Prod | Tests | Docs | Total |
|--------------------------------------------|----------|-------------------------|-----:|------:|-----:|------:|
| `Cargo.toml`                               | Existing | 3B, 8                   |    0 |    18 |    0 |    18 |
| `README.md`                                | Existing | 1B, 2, 3, 4, 5, 6, 8, 9 |    0 |     0 |  504 |   504 |
| `src/kernels/comparison.rs`                | New      | 3, 4, 5, 6B, 8, 9       |    0 | 1,055 |    0 | 1,055 |
| `src/kernels/execution.rs`                 | Existing | 1B, 2B, 3               |    0 |   385 |    0 |   385 |
| `src/kernels/mod.rs`                       | Existing | 3, 4, 6, 8, 9           |    0 |   115 |    0 |   115 |
| `src/kernels/outlining.rs`                 | New      | 9                       |    0 |   190 |    0 |   190 |
| `src/kernels/overlap.rs`                   | Existing | 2                       |    0 |   280 |    0 |   280 |
| `src/kernels/page_program.rs`              | Existing | 2                       |    0 |   185 |    0 |   185 |
| `src/kernels/pages.rs`                     | Existing | 2                       |    0 |   245 |    0 |   245 |
| `src/kernels/peers.rs`                     | New      | 8                       |    0 |   515 |    0 |   515 |
| `src/kernels/projections.rs`               | Existing | 1B, 3A                  |    0 |   220 |    0 |   220 |
| `src/kernels/qualification.rs`             | Existing | 1B, 3B, 6C              |    0 |   400 |    0 |   400 |
| `src/kernels/queue.rs`                     | Existing | 6                       |    0 |   600 |    0 |   600 |
| `src/kernels/readback.rs`                  | Existing | 2B                      |    0 |    55 |    0 |    55 |
| `src/kernels/replay.rs`                    | Existing | 2B                      |    0 |   160 |    0 |   160 |
| `src/kernels/sweep.rs`                     | Existing | 1B, 9                   |    0 |   265 |    0 |   265 |
| `src/kernels/tiles.rs`                     | New      | 4, 5, 6B                |    0 |   725 |    0 |   725 |
| `src/kernels/timeline.rs`                  | Existing | 2A                      |    0 |   155 |    0 |   155 |
| `src/kernels/traffic.rs`                   | Existing | 2B                      |    0 |    85 |    0 |    85 |
| `src/kernels/workers.rs`                   | Existing | 6A                      |    0 |    85 |    0 |    85 |
| `src/kernels/workloads.rs`                 | Existing | 3A                      |    0 |   100 |    0 |   100 |
| `tools/kernel_baseline.md`                 | Existing | 3A                      |    0 |     0 |   55 |    55 |
| `tools/kernel_baseline.py`                 | Existing | 3A                      |    0 |    50 |    0 |    50 |
| `tools/kernel_baseline_test.py`            | Existing | 3A                      |    0 |    65 |    0 |    65 |
| `tools/kernel_comparison.py`               | New      | 3A, 8                   |    0 |   470 |    0 |   470 |
| `tools/kernel_comparison_requirements.txt` | New      | 3A                      |    0 |    16 |    0 |    16 |
| `tools/kernel_comparison_test.py`          | New      | 3A, 8                   |    0 |   415 |    0 |   415 |
| `tools/kernel_pallas.py`                   | New      | 3A, 8                   |    0 |   500 |    0 |   500 |
| `tools/kernel_triton.py`                   | New      | 3A                      |    0 |   320 |    0 |   320 |
| `tools/megakernel_counters.py`             | New      | 2A                      |    0 |   150 |    0 |   150 |
| `tools/megakernel_counters_test.py`        | New      | 2A                      |    0 |   160 |    0 |   160 |
| `tools/megakernel_overlap.py`              | Existing | 2A                      |    0 |   115 |    0 |   115 |
| `tools/megakernel_overlap_test.py`         | Existing | 2A                      |    0 |   155 |    0 |   155 |
| `tools/megakernel_queue.cu`                | Existing | 6A                      |    0 |   125 |    0 |   125 |
| `tools/megakernel_replay.py`               | Existing | 2B                      |    0 |    55 |    0 |    55 |
| `tools/megakernel_replay_test.py`          | Existing | 2B                      |    0 |    70 |    0 |    70 |
| `tools/megakernel_sweep.py`                | Existing | 6A                      |    0 |    60 |    0 |    60 |
| `tools/megakernel_sweep_test.py`           | Existing | 6A                      |    0 |    70 |    0 |    70 |
| Total                                      |          |                         |    0 | 8,634 |  559 | 9,193 |

</details>

<details>
<summary>crates/ryft-experiments · 6 files · 1,340 lines</summary>

| Path                               | Status   | Items        | Prod | Tests | Docs | Total |
|------------------------------------|----------|--------------|-----:|------:|-----:|------:|
| `Cargo.toml`                       | Existing | 7            |    5 |     0 |    0 |     5 |
| `README.md`                        | Existing | 1B, 7        |    0 |     0 |  105 |   105 |
| `src/bin/inkling2_decode.rs`       | Existing | 7            |    0 |    90 |    0 |    90 |
| `src/inkling2_decode/benchmark.rs` | Existing | 1B, 2A, 7, 9 |    0 |   535 |    0 |   535 |
| `src/inkling2_decode/mod.rs`       | Existing | 7            |    0 |     5 |    0 |     5 |
| `src/inkling2_decode/service.rs`   | New      | 7            |    0 |   600 |    0 |   600 |
| Total                              |          |              |    5 | 1,230 |  105 | 1,340 |

</details>

## Implementation status

### Kernel prerequisites for Phase 7

The [host profile](crates/ryft-kernels/tools/benchmarks/kernels/profile.rs) checks six two-lane calls,
three with the direct BF16 gate/up kernel and three with the ordinary fallback. Both use ordinary down.
The test checks the selected rows against a clipped gather and dot, retains issued work through a
weight change and checks publication on cancellation and retry. It uses small exact inputs.

On B200 the [device check](crates/ryft-kernels/tools/benchmarks/kernels/qualification.rs) compiled
the same projection through Triton and cuTile. The route clamp uses signed minimum and maximum before
converting to unsigned tile coordinates. Both reloaded implementations and the separately compiled
ordinary XLA gather and dot matched both output arrays on all six packets and left all five inputs
unchanged. The host still owns the down projection, cancellation and page updates in this check. The
[service comparison](plan-inference.md#service-qualification-for-the-kernel-comparison) still requires
the full checkpoint, a serving engine, client and learner traces and external baselines.

On December 14 the [kernel fixture](crates/experimental/src/kernels/service.rs) ran six submissions on
the Spark with one compiled Triton program, one or two active lanes and two weight generations. Each
submission reused a single 16-byte readback for both IDs and scores. Canceling one lane left its page
unchanged while its peer committed. The retry, page generations, page contents and IDs matched the scalar
control. The selected log probabilities agreed within `1e-6`. The existing 39-tick page trace also
passed with direct, batched and paged updates on Triton, cuTile and Mosaic GPU in both trial orders.

The [Mini experiment](crates/ryft-experiments/README.md#checking-greedy-feedback) ran two literal prompts
on the pinned BF16 text checkpoint with contiguous caches. With selection compiled into the decoder,
one selected token matched but its log probability differed by 0.095. A separate device call now consumes
the logits so the ordinary batch and serial control share the decoder executable. Three predictions per
row before and after replacing the output projection matched all 12 IDs and every cache byte. The maximum
absolute log probability error was below `1.38e-7`. Each run downloaded 64 bytes of predictions, excluding the
independent control and final cache snapshots. This checks correctness with an extra call per step.

#### Matching the ordinary reference

The two reduced discrepancies reproduced on GB10. For F32 and cuTile append comparisons, the
[decoder](crates/ryft-experiments/README.md) uses the
[XLA compilation option](crates/ryft-xla/src/compilation/options.rs)
`with_default_f32_dot_precision(DotInputPrecision::Highest)` on both sides. It applies to dense dots
with two F32 inputs and default precision. The compiled kernel still owns its operand precision.
The comparisons left the GPU math libraries enabled and disabled command buffers for the custom call.

- **BF16 with cuTile append.** With two rows and eight slots the first score differed by 0.0128.
  Requesting full F32 products in attention alone fixed it. Rounding the stored values explicitly,
  changing the ordinary update to a scatter and disabling excess precision each failed in isolation.
  The compiled candidate retained all 12 cuTile calls. Before and after replacing the output projection,
  all 12 IDs and every cache byte matched serial decoding. Maximum score error was below `2.04e-7`.
  The one-row and four-row controls also passed.
- **F32 with independent NeMo replay.** The original six IDs matched with a maximum score error of
  0.0122. Raising precision in the linear layers and experts together brought it below `5.81e-6`.
  The integrated runs matched all six IDs. The maximum absolute error varied from `4.68e-6` to
  `5.81e-6` across builds. The tolerance remains `2e-5`.

On the pinned BF16 text checkpoint, the ordinary batched decoder with this setting again matched all
12 serial IDs and every cache byte. Maximum score error was below `1.87e-7`. This control uses the
two literal prompts above. The independent NeMo check and the new cuTile comparisons use reduced weights.

Two- and four-row one-step append comparisons passed with identical bits in every usable logit and cache
leaf against an independently populated ordinary prefix. Separately, the four-row diagnostic with prefixes
0, 1, 7 and 15 compared each incremental path to full-sequence evaluation at its own precision.

| Compute type | F32 dot inputs  | Matching greedy choices | Maximum total variation |
|--------------|-----------------|------------------------:|------------------------:|
| BF16         | Backend default |                     3/4 |                   0.290 |
| BF16         | Highest         |                     1/4 |                   0.560 |
| F32          | Highest         |                     4/4 |              0.00000137 |

The independent NeMo F32 and BF16 controls both selected token 10 after the seven-token prefix.
The ordinary BF16 decoder selected 10 at the backend default and 34 at highest precision. Each external
control agreed with three of four predictions at the default and two of four at highest precision.
The intermediate `High` setting reproduced the original two-row failure. Keep the backend default for
standalone BF16 and projection runs. Use `--f32-dot-precision highest` for a separate ordinary control
against the paired append run. Keep the four-row signature out of service until the first divergent
intermediate value is understood. Requalify performance at matching precision before choosing a variant.

The Triton reload control exposed a separate crash on the unchanged revision while destroying the first
executable. The PJRT type registration record now keeps the deleter alive through the call. All 15
cases, including the `#[kernel]` F32 dot with explicit highest precision, matched their oracles after
reload, preserved their inputs and released their executables.

The local archives `.tasks/phase7_prerequisites_spark.zip` and `.tasks/kernel_numerics_spark.zip` hold
the original results and follow-up comparisons, respectively. The service comparison remains open.

### What changed

The December 13 run used a DGX Spark with GB10, compute capability 12.1, CUDA 13 and driver 580.173.02.
The [experimental guide](crates/experimental/README.md#checking-gpu-results) gives the commands and opt-in flags.
The measurements below use synthetic inputs. The [historical baseline](#historical-baseline) retains the original
stage numbers and earlier experiments.

**1. Selection.** Start with the [CPU example](crates/ryft/examples/kernel_selection.rs).
A generated binder creates a [contract](crates/ryft-kernels/src/contracts.rs). Each implementation supplies its own
program and binding. [Preparation](crates/ryft-xla/src/kernels/selection.rs) checks the reference and candidates
under one budget, then publishes a catalog generation. Qualification covers a concrete forward signature on
one fixed device with uncaptured submission. Qualify transformed signatures separately. For a mutable trial
the updated arrays are public results and each run starts from the same snapshot.

All five [fresh-process reloads](crates/experimental/README.md#selecting-and-reloading-an-implementation) reused their
measurement records and passed live validation. In the repeated run attention selected split on Triton,
ordinary on cuTile and fused on Mosaic. The cuTile gate/up comparison selected direct at both reduced and
Mini dimensions. Earlier preparations chose differently for two attention adapters and the small projection.
Keep the ordinary fallback and ordinary down projection. No model default changed.

**2. Dispatch.** The [prepared path](crates/experimental/README.md#measuring-prepared-dispatch) checks fixed
inputs and packet layout once and retains bounded slots until the last transport user releases them.
Keys, generations, cancellation and publication remain per request. Grouping has zero admission delay and
uses only active rows already under the same key. Worker callbacks and device buffers can still allocate.
Each of four processes ran eight policies on three adapters with 156 requests per policy, including rejected
and cancelled work. The fixed runs used CPUs 5–9 and 15–19.

With the same four workers and typed copies, prepared submission improved throughput in 5 of 12 paired
comparisons. Median service p95 across these runs fell from 4.33 to 4.07 ms. Median arrival-to-delivery
p50/p95/p99 went from 2.12/4.35/5.14 to 2.10/4.08/4.98 ms. Even choosing the fastest new path after
each run would win only 6 of 12 throughput comparisons against the fastest existing path. These are
descriptive medians across runs. No replacement met the adoption screen.

In a separate trace, packet and result copies occupied 0.27–0.54% of the measured windows. The median fraction
of copy time intersecting an explicit kernel was 1.54%. The median fraction of the window outside recorded
GPU work was 97.58%. Those gaps include runtime and scheduling delays. The analyzer linked 4,514 of 6,012
explicit launches and inferred unique owners for 364 of 3,744 uploads and 337 of 3,780 readbacks. Ambiguous
events remain in the window totals. Nsight Compute returned `ERR_NVGPUCTRPERM` on the ordinary step twice.
The [counter workflow](crates/experimental/tools/megakernel_counters.py) needs an authorized runner.

[Graph traces](crates/experimental/README.md#checking-graph-replay) showed whole replay for ordinary XLA and
Mosaic, and segmented replay for Triton and cuTile. The native control also recaptured after replacement.
Only cuTile improved the unprofiled median in this single pair of XLA processes. Keep replay eligibility
separate from selection and leave automatic capture disabled in these comparisons.

**2B follow-up on December 14.** In a disposable build, timers around 512 small, resident Mosaic calls
placed the median native PJRT execute call at 78 µs with Rust backtraces enabled and 33 µs in a separate
process with them disabled. Resource and input preparation each took about 1–3 µs. Logging perturbs the
enclosing interval and the two processes had different scheduling. This identified a boundary worth
sharing. It does not establish a benefit from changing backtrace settings or skipping checks.

The [group comparison](crates/experimental/README.md#sharing-a-submission-across-requests) used four
already available requests with independent page updates. Each process ran three policies on three
adapters. Forward and reverse orders with normal and fixed CPU placement gave 12 comparisons, each with
156 requests per policy. The table gives medians across those trials. The submission column divides the
median time for one invocation by its request count. Concurrent worker intervals can overlap.

| Policy         | Submission per request   | Requests/s   | Arrival to delivery p50 / p95 / p99  | Service p95   |
|----------------|-------------------------:|-------------:|-------------------------------------:|--------------:|
| Inline         |                   387 µs |        1,306 |                2.26 / 4.01 / 4.67 ms |       2.81 ms |
| Four workers   |                   503 µs |        2,111 |                1.59 / 3.47 / 4.10 ms |       3.46 ms |
| Group of four  |                   130 µs |        1,758 |                2.26 / 3.40 / 3.60 ms |       3.40 ms |

Grouped submission improved throughput against inline in 11 of 12 pairs, with a median paired gain of
21.6%. Against the faster control in each pair it won only twice, both unpinned, with a median paired
loss of 16.0%. With fixed placement all six comparisons favored workers. A group shares one completion
and cannot deliver an early request independently. Retain this option for callers with limited host
concurrency. Keep the existing default and submit isolated requests immediately.

The median combined startup of three mask programs through first execution rose from 1.40 to 4.91 s.
Maximum reported device scratch per invocation rose from 16,912 to 67,856 bytes. Reusable host packet
and readback storage grew from 163,904 to 164,624 bytes. The extra 720 bytes align input slices for
Mosaic. The original densely packed layout failed its pointer alignment check.

The separate Nsight Systems trace confirmed 264 explicit attention launches per trial on each adapter.
Grouping reduced submissions and packet uploads from 156 to 39 and readbacks from 144 to 36. Each policy
also uploaded two weight replacements. The grouped windows still spent 98.7% on Triton, 97.3% on cuTile
and 90.0% on Mosaic outside recorded device work. These gaps include runtime and scheduling delays.

**3. Coverage.** The original 18 definitions lowered, reloaded and executed twice on each of three adapters
(54/54 at each step). All 24 additional lowering checks passed. Triton compiled the masked F16 product
and reductions for SM 12.1 and gfx942. CUDA execution and reload passed, including rejection of a different
target. GB10 correctly rejected WGMMA and the tensor-memory path. Neither rejection counts as execution.

The [matched comparison](crates/experimental/README.md#comparing-independently-written-kernels) checked 49
Ryft/XLA, 14 Pallas, 14 handwritten Triton and two PyTorch configurations. All 79 had zero maximum absolute
error on the seven fixtures. The independent autotuner selected four warps for the square product and eight
for its tail, then reused both. The table reports microseconds for one run of the skewed four-row workload.
The first five synchronized calls chose a variant. The remaining ten supplied the medians. Kernel spans
come from a separate profiled process. Delivery includes fresh input transfers and output readback.

| Implementation      | GPU span | Resident call |  Delivery |
|---------------------|---------:|--------------:|----------:|
| Ordinary XLA        |    52.69 |        979.61 |  9,005.41 |
| Ryft through Mosaic |    40.06 |        769.42 |  7,260.81 |
| Ryft through Triton |     4.10 |      1,328.98 | 11,375.38 |
| Ryft through cuTile |     6.24 |        878.84 |  7,674.94 |
| Pallas via Triton   |     3.04 |        879.84 |  4,786.82 |
| Handwritten Triton  |     2.72 |         15.25 |     47.94 |

These are different host runtimes. A short GPU span did not predict a short synchronized call. The
comparison used JAX 0.12.0.1, PyTorch 2.15.0 and Triton 3.9.0. Counting nonblank source lines excluding
comments, the three explicit kernels used 147 Rust lines including shared helpers, 40 Pallas and 48 Triton.
The Rust kernels support multiple splits and page sizes. Python specializes to the fixture. The new Rust
comparison driver uses another 194 lines including fixtures and the ordinary control. The Pallas and Triton
adapters use 42 and 60 lines respectively, plus 249 shared Python lines for validation, timing and analysis.
These counts exclude the existing generic Ryft runner and the libraries themselves.

**4. Tile pipeline.** The [finite loop](crates/experimental/src/kernels/tiles.rs) expands to existing scratch,
copy and wait operations. The two-slot controls differ in the number of pending groups allowed. Both can issue
a copy before computing the preceding tile. For eight tiles the two-group PTX issued seven partial waits and
one final drain. The assembler reported no spills. Median GPU durations below are in microseconds over 64
balanced samples per configuration, using 128 elements per tile.

| Input | Rows | Direct | One slot | Two slots with drains | Two pending groups |
|-------|-----:|-------:|---------:|----------------------:|-------------------:|
| F32   |   64 |   5.18 |     4.93 |                  4.10 |               4.03 |
| BF16  |   64 |   5.98 |     5.47 |                  4.74 |               4.72 |
| F32   | 8192 | 238.77 |   185.89 |                168.59 |             160.91 |
| BF16  | 8192 | 278.50 |   209.22 |                139.84 |             137.71 |

At 8,192 rows partial waits improved on the drained control by 4.6% for F32 and 1.5% for BF16.
Both two-slot forms used 32 registers and 13,952 shared bytes for F32, or 40 registers and 15,488
shared bytes for BF16. With fixed CPU placement the two pending groups took 195 and 192 µs for BF16
versus 202 and 193 µs with drains. F32 p95 rose from 417 to 479 µs and from 456 to 563 µs. Keep the
helper opt-in. The matrix comparison below tests whether longer sequences justify a different representation.

### Matrix scaling on the Spark

The [experiment](crates/experimental/src/kernels/matrix.rs) runs 1,024 independent BF16 matrix products with
F32 accumulation per launch. Each output has shape `[8, 16]`. The contracting dimension is 16 times the tile
count. Only the left operand is prefetched. Small signed integer inputs keep every result exactly representable.
After restoring each executable in a fresh session, the test checks all results and original inputs before
and after timing. It then changes both operands, padding the last five contracting positions with zeros on
the left. Separate Spark checks cover 1, 2, 3, 7 and 9 tiles with both BF16 samples and a weighted F32
reduction with 7 and 1,025 rows. The last case exceeds the limit for a fully unrolled definition.

The initial experiment preceded the new loop. At 24 tiles the fully unrolled two-slot kernel used 44,560
shared bytes. Partial waits took 474–475 µs and forced drains took about 475 µs. Repeating a four-tile
window on a sequential grid reduced those numbers to 8,720 bytes and 167–168 µs. At 32 tiles all four
fully unrolled variants exceeded the target's 49,152-byte limit, including the one with direct loads.

The new [authoring surface](crates/ryft-kernels/README.md#carrying-state-across-tile-windows) keeps the
accumulator in a bounded loop and supports a staged absolute index. The table gives the range of median GPU
durations in µs from four independent profiles on GB10, two per order. Each median uses 32 calls after
four warmups with rotating variant order. The grid control stores the accumulator after every two tiles.
The unrolled and two-tile pipeline columns use partial waits. The last column has one tile per iteration
and waits immediately after each copy.

| Tiles |    Unrolled |   Grid pair | Pair, drained | Pair, partial |  Plain loop | One tile, one slot |
|------:|------------:|------------:|--------------:|--------------:|------------:|-------------------:|
|     2 |     6.5–7.6 |           — |       7.3–9.0 |       7.7–9.7 |     5.9–7.1 |            7.2–7.4 |
|     4 |   24.1–26.3 |   21.2–22.2 |     22.2–22.7 |     22.5–22.9 |   17.8–18.1 |          17.2–17.8 |
|     8 |   63.5–63.9 |   44.1–44.3 |     42.3–42.7 |     42.3–42.8 |   34.1–35.0 |          33.1–34.5 |
|    16 | 229.7–230.1 |   84.9–85.3 |     81.1–81.9 |     80.9–81.7 |   66.4–68.5 |          63.6–65.8 |
|    24 | 474.9–475.7 | 125.3–126.2 |   120.6–122.0 |   120.7–122.2 |  98.5–100.6 |          95.1–96.0 |
|    32 |    rejected | 164.9–167.6 |   160.9–162.2 |   159.4–161.5 | 130.5–134.3 |        126.1–126.3 |

At 24 tiles the one-tile pipeline has 14 instructions across the portable regions, 3,232 shared bytes
and 61 registers per thread. The two-tile pipeline has 22 instructions, 5,312 bytes and 77 registers.
Those counts stay fixed through 32 tiles. The fully unrolled version has 152 instructions at 24 tiles
and cannot launch at 32. The assembler reported no spills. The two-tile body commits two groups and
waits for one remaining group, then zero. With three slots in a four-tile window the waits leave 2, 2, 1
and 0 groups. The emitted sequence alone does not measure cycles of useful overlap.

With fixed CPU placement, producer staging, lowering and compilation at 24 tiles took 392–398 ms for the
unrolled two-slot program and 54–56 ms for one tile per iteration with one slot. Serialized size fell from
129,843 to 35,157 bytes and PTX from 142,518 to 13,895 bytes. The plain staged loop still compiled fastest
at 50–52 ms and serialized to 32,698 bytes. These measurements exclude separate eligibility checks.

The one-slot loop improved on plain loads by 3.2–4.6% on the GPU at 24 tiles, below the 10% screen.
It lost at two tiles. Synchronized host times also changed order. Without CPU pinning the median at 24
tiles went from 1,126 to 1,061 µs in one order and from 1,101 to 1,189 µs in the other. Partial waits on
the two-tile loop moved GPU time by less than 1% in either direction at 24 tiles. Keep ordinary loops in
the candidate set. Compact code and bounded storage are the demonstrated benefits.

See [reproduction commands](crates/experimental/README.md#scaling-a-matrix-reduction) and the
[trace analyzer](crates/experimental/tools/megakernel_matrix.py). The local evidence files are
`.tasks/matrix_scaling_spark.csv` and `.tasks/matrix_scaling_spark.zip`.

### Ordinary loops and matrix accumulation

The [ordinary source](crates/ryft-kernels/README.md#accumulating-matrix-products) uses a Rust range and
`total += a.dot::<f32>(b)`. It needs no schedule attribute. The verified kernel identifies the induction
variable from the comparison, even when references precede it. Mosaic uses a counted loop and keeps
uniform I64 index calculations in registers. A dynamic or effectful predicate retains the bounded
`scf.while` path. Updating a sum in place requires an exclusive use of the old accumulator. If the body
also returns the old value, lowering preserves it before updating any carries.

A dot with one immediately following, same-shaped addition can feed it directly. The reduction starts
from zero. A separate test adds one to a tile whose first two products are 2²⁴ and −2²⁴. Using one as
the seed of the second reduction would round it away. Both the interpreter and the Spark return one.

The compiler groups global reads of dynamically indexed BF16 matrices when all lanes read the same
number of elements, from two through eight. Expanding the independent dot products per lane instead
raised the plain loop's PTX size at 24 tiles from 7,751 to 13,880 bytes without a consistent gain.
The final compiler keeps that loop compact.

We reran the same GB10 workload with the previous and revised compilers, twice in each order per binary.
The table gives the range of four median GPU durations per build in µs. Each median covers 32 launches
per variant. The four-tile loop uses two buffers and partial waits.

| Tiles | Plain before |   Plain now | One slot now | Two-tile loop now | Four-tile loop now |
| ----: | -----------: | ----------: | -----------: | ----------------: | -----------------: |
|     2 |      6.0–6.9 |     4.1–4.6 |      4.6–4.8 |           5.3–5.9 |            5.1–5.6 |
|     4 |    18.0–18.6 |   14.6–15.5 |    14.3–15.2 |         15.9–16.5 |          14.6–16.3 |
|     8 |    34.0–37.1 |   28.6–29.4 |    28.4–29.7 |         31.1–32.2 |          29.2–30.4 |
|    16 |    66.9–72.0 |   54.8–58.0 |    55.2–58.7 |         60.9–63.1 |          56.6–59.2 |
|    24 |   99.1–101.2 |   84.3–86.0 |    84.0–88.3 |         91.5–93.1 |          87.1–88.8 |
|    32 |  129.7–133.7 | 111.6–117.5 |  111.3–118.0 |       121.9–126.8 |        113.3–119.7 |

At 24 tiles the median of the four plain GPU medians fell 15.1%. The four p95s went from
102.6–106.5 to 85.5–93.6 µs. Compilation fell from 51.1–52.7 to 44.2–47.8 ms and the executable
shrank from 32,698 to 31,117 bytes. Shared storage fell from 2,912 to 1,792 bytes. The generated PTX
shrank from 11,760 to 8,702 bytes and has six static barrier instructions, down from 16. Registers per
thread rose from 56 to 62. The assembler reported no spills across the measured programs. The four-tile
loop fell from 153.2–154.2 to 87.1–88.8 µs, a 42.8% reduction by the same measure. Its register count
rose from 98 to 121. The one-slot pipeline and ordinary loop have overlapping times at 24 and 32 tiles.

The GPU improvement did not produce a reliable synchronized host gain. With the same CPU affinity the
24-tile plain medians ranged from 586 to 930 µs before and 722 to 908 µs after. The median of those
medians rose 13.4% and the median of the p95s rose 13.2%. Without pinning, the corresponding medians
were 416–911 and 440–603 µs in two additional orders. Treat these as device and compilation improvements.
Keep end-to-end qualification separate.

The new runs admitted all 81 configurations. At 32 tiles the four fully unrolled schedules use 42,000
to 42,512 bytes. Their storage still grows with the number of tiles. Use ordinary loops first and measure
an explicit schedule against them. The measurements do not isolate a cost at the boundary between
windows. The native product test still confirms the expected WGMMA and TCGen05 rejections on GB10.

The local files `.tasks/counted_kernel_loops_spark.csv` and `.tasks/counted_kernel_loops_spark.zip` contain
the measurements and supporting logs, reduced traces, PTX, assembler reports, build manifests and checks.
The archive also includes separate results for the exploratory variants and the runs without CPU pinning.

### Kernel uploads and completion on the Spark

In an instrumented 24-tile run without CPU pinning, median submission took 110 µs, waiting for the
execution fence took 722 µs and checking the output buffer took 8 µs. The fence includes device work
and host notification. It does not isolate a compiler regression. The cost of putting the caller to
sleep and waking it varied enough to change the ordering of the original binaries.

For [independent inputs](crates/ryft-xla/README.md#uploading-inputs-for-a-prepared-kernel), queue all uploads
of one call before waiting. XLA's `PreparedKernel::upload` and `submit_host` now do this. Each input
still has its own buffer. Wait for every submitted transfer and report the first failure in input
order before launching. For [short calls](crates/ryft-kernels/README.md#waiting-for-a-short-kernel),
the caller can also poll with a budget and yield between checks. The final wait still drains all work.
Neither choice changes the macro, executable, numerical policy or number of launches.

The [comparison](crates/experimental/README.md#comparing-completion-waits) uses one reloaded plain loop
per size per process on GB10. Two processes used CPUs 5–9 and 15–19 and two were unrestricted, one in each
order. Each measured 384 resident calls per wait policy and 48 fresh calls per combination of upload
order and wait policy. A balanced Latin square varies the six fresh combinations. Each fresh request
includes allocating device inputs, uploading both matrices, execution, synchronization and host readback.
Exact output and unchanged input checks follow outside the interval. No requests overlap.

The table shows the median of the four process medians and the median of their nearest-rank p95s in ms.
Ordinary execution checks the output buffers. The blocking and polling columns submit asynchronously,
wait on the entire execution, then check the same buffers. The polling budget is 1 ms per execution.

| Tiles | Inputs | Ordinary median / p95 | Blocking median / p95 | Polling median / p95 |
| ----: | :----- | --------------------: | --------------------: | -------------------: |
| 2 | Resident | 0.425 / 0.828 | 0.427 / 0.799 | 0.323 / 0.508 |
| 2 | Serial uploads | 3.339 / 5.172 | 3.388 / 5.183 | 3.468 / 4.980 |
| 2 | Queued uploads | 2.720 / 4.163 | 2.692 / 3.936 | 2.375 / 4.238 |
| 24 | Resident | 0.657 / 1.080 | 0.652 / 1.107 | 0.551 / 0.816 |
| 24 | Serial uploads | 7.443 / 9.486 | 7.420 / 9.348 | 7.104 / 8.282 |
| 24 | Queued uploads | 4.051 / 5.389 | 4.024 / 5.161 | 3.928 / 4.842 |

At 24 tiles the ordinary upload phase fell from 5.29 to 2.04 ms. Queuing alone reduced the median
total by 45.6%. With polling too, it fell 47.2% and p95 fell 49.0%. The resident median fell 16.1%.
All four processes improved in these comparisons. At two tiles, polling on top of queued asynchronous
submission reduced the median but increased p95 by 7.7% over blocking. It can also occupy a CPU core.
Keep it opt-in and qualify each workload and host.

Separate processes ran the entire scaling experiment with ordinary execution and with polling, four
pinned pairs and two unrestricted pairs. Polling improved 427 of 486 resident medians but lost in two
of the six 24-tile plain comparisons. Across six separate GPU traces all 81 configurations ran, all
78 PTX images per order matched the previous optimized build byte for byte, and no registers spilled.
The plain loop's 24-tile GPU medians were 83.9–87.8 µs, still below 99.1–101.2 µs before counted loops.
These results cover this matrix workload. They do not measure an entire model step.

The local files `.tasks/kernel_host_latency_spark.csv` and `.tasks/kernel_host_latency_spark.zip`
contain the final comparison and the raw measurements, reduced traces, compiler output, manifests and
replay checks. The archive separates earlier probes and the first, less balanced upload comparison.

### Ragged workers on B200

The [CUDA control](crates/ryft-kernels/tools/benchmarks/USAGE.md#worker-control) computes per-channel
sums and sums of squares over segments of 0 to 255 rows. Segment lengths and inputs change between
generations. The busiest cyclic worker can have 2,031 rows while the median worker has 49. The
[authored cyclic and chunked kernels](crates/ryft-kernels/tools/benchmarks/kernels/workers.rs) matched
the CPU reference in the interpreter and after compilation and reload through Triton. These timings
come from the separate native control, including preparation, counter reset and completion.

| Tasks | Input    | Best static | Tickets | Drain every 2 | Drain every 8 | Drain at end |
|------:|----------|------------:|--------:|--------------:|--------------:|-------------:|
|   605 | Resident |       17.15 |   22.77 |         40.58 |         38.18 |        34.02 |
|   605 | Fresh    |      328.81 |  338.13 |        358.88 |        363.89 |       357.29 |
| 9,485 | Resident |       27.59 |   43.30 |         62.90 |         62.57 |        58.31 |
| 9,485 | Fresh    |    4,119.58 |4,141.25 |      4,158.75 |      4,155.68 |     4,150.71 |

Entries are medians of four process medians in µs. Two runs used each process order, with 40 timed
samples per case. Tickets lost to the best static policy in all 16 comparisons. Moving the final wait
to the end of the segment helped the two-slot pipeline in every resident comparison, but direct loads
still won by about a factor of two. Neither result calls for a new synchronization primitive. Every
worker can retire independently and no task consumes another worker's output.

### Bounded workers on the Spark

The December 14 comparison used a DGX Spark with 48 GB10 SMs and CUDA 13. The
[reproduction commands](crates/experimental/README.md#comparing-independent-task-schedulers)
cover the CUDA control, the macro tests and a second stateful workload. The timing comparison
isolates the assignment policy within each harness. It does not compare Ryft runtime latency with Python.

**Assignment and progress.** The [producer and consumer](crates/experimental/src/kernels/persistent.rs)
use `#[kernel(grid(task = cyclic(WORKERS, rounds)))]`. For a chunk size C, worker w processes
`(round * WORKERS + w) * C + offset`. Integer division and remainder recover the unique owner, round
and offset of every live task. The last round runs in full. A partial window needs a mask. Round and
offset are separate sequential axes, so the start of a new round cannot depend on the preceding
round's last offset. There is no barrier across workers.

Each producer copies one 128-element F32 row into private scratch. The consumer reads the previous
state, waits for the copy, stores half the previous state plus the row and returns the squared row.
The last read precedes slot reuse. All inputs are initialized before the launch. Every worker can
finish its finite set of tasks alone and the host reads the results only after successful completion.
The [replay API](crates/ryft-kernels/src/scheduling.rs) checks every instruction choice before running
a flat, in-bounds body. With two workers and three rounds, we replayed one whole worker before the
other, eight sampled interleavings per input and a failed numerical check with its original trace.
The masked sequence loop uses ordinary interpretation. It remains outside instruction-level replay.

**GPU verification.** After serialization and reload, Triton, Mosaic and cuTile matched both the updated
state and the squared row bit for bit for two workers processing six rows and 2,048 workers processing
4,096 rows. The latter oversubscribes the device even at 32 resident blocks per SM. Both inputs changed
between calls. Original input buffers were unchanged after readback. The
[shared tiling proof](crates/ryft-kernels/src/mappings.rs) now supplies per-axis block counts for Mosaic
to check complete copy windows and BF16 pair alignment. A missing final row or a misaligned stride
still fails qualification.

An independent Nsight Systems run captured all 18 launches. The local copy used 128 threads and
18 registers per thread on Triton and cuTile, without shared memory. Mosaic used 32 threads,
40 registers and 3,088 shared bytes. The three ragged Triton configurations used 128 threads,
30–34 registers and no shared memory. Each grid matched its requested worker count.

**Assignment measurements.** The [CUDA control](#independent-task-scheduling) again had zero of 19
cases where tickets improved on the fastest static median by even 1% in both orders. The closest
case, 4,097 equal tasks on 192 workers, improved by 0.3% and 0.6%.

The [Triton control](crates/experimental/tools/megakernel_workers.py) adapts the
[grid-stride traversal](https://triton-lang.org/main/getting-started/tutorials/09-persistent-matmul.html)
to the macro's packed sequence recurrence. Each of 128 channels starts from its own F32 state.
For each live row, halve the state and add the row. Return both the new state and its difference
from the original. The Ryft Triton implementation ran the skewed inputs for 257 and 1,536 tasks
with 192 workers, including a two-task chunk for 257. Every result matched the scalar oracle exactly.

The comparison ran PyTorch 2.15.0+cu132 and Triton 3.9.0. Equal tasks have 16 rows. Skewed tasks
repeat lengths 64, 5, 5, 5, 0, 0, 0, 0. Clustered tasks group the same lengths in descending order.
Compare 257 tasks on 192 workers and 1,536 tasks on 192 and 768 workers. Also audit empty work and
17 tasks on 768 workers. The shared ticket is an aligned global U32 with a relaxed device-scope
fetch-add. Exactly N + W claims cover N tasks and one terminal claim per worker. The reset, claims
and completion are timed. The separate audit checks unique visits, ownership, final counter, original
inputs and both results with poisoned storage.

Two pairs of fresh processes reversed the order, rotating the five policies within each process.
The GPU process samples saw only the benchmark. Exclude two additional pairs with overlapping GPU
activity. Each policy gets ten warmups and 40 synchronized measurements per configuration. Resident
calls use prepared inputs. Fresh calls alternate requests, prepare and upload the work, including
any sort and index transfer, and read both results back. Both modes reuse buffers and check results
outside the timer. No fresh or resident case improved by 1% in both orders in either pair.

For 1,536 skewed tasks with 192 workers, cyclic assignment left 96 workers with no live rows and
gave one worker 512 rows. The busiest ticket holder processed 143–197 rows. Stable bucketing
reduced that to 79. Both eliminated idle workers. Direct assignment still won all four comparisons
at this shape. The queue used 21 registers, four shared bytes and no spills.

The table gives the median of the four process medians and the median of their nearest-rank p95s
in µs for skewed inputs. Each process selects its static control by the lowest median and reports
that same policy's p95. In the four 1,536-task, 192-worker runs tickets added 29.3–31.2% to the
resident median and 0.9–1.5% to the fresh median.

| Tasks | Workers | Inputs | Best static median / p95 | Tickets median / p95 |
| ----: | ------: | :----- | -----------------------: | -------------------: |
| 257 | 192 | Resident | 17.36 / 17.70 | 20.15 / 20.64 |
| 257 | 192 | Fresh | 62.53 / 69.18 | 65.91 / 71.82 |
| 1,536 | 192 | Resident | 24.04 / 24.70 | 31.31 / 32.02 |
| 1,536 | 192 | Fresh | 204.94 / 206.48 | 206.92 / 208.12 |
| 1,536 | 768 | Resident | 22.48 / 23.11 | 27.50 / 28.52 |
| 1,536 | 768 | Fresh | 203.58 / 205.09 | 204.07 / 206.09 |

**Diagnostics.** Compute Sanitizer passed memory, synchronization and shared-memory race checks for
the CUDA control. The new Ryft programs and the Python Triton smoke suite passed the device checks
with CUDA API reporting disabled.
With API reporting enabled, memcheck reported 14 `cuGetProcAddress_v2` invalid arguments during
XLA FFI state destruction. The existing buffering test reproduced eight of these errors on both the
original and updated builds. Keep this runtime diagnostic open. No timing comes from a profiler or
sanitizer run.

The local files `.tasks/persistent_workers_spark.csv` and `.tasks/persistent_workers_spark.zip` contain
the comparisons and supporting evidence. The archive separates the excluded runs, early probes,
compiler and sanitizer logs, source manifests and launch records. Static assignments remain explicit.
No model default, accumulation operation or device publication contract changed.

### B200 qualification

On December 14 we used an exclusive eight-GPU host with B200s (SM100, 148 SMs), driver 595.91.07 and
the CUDA 13 PJRT plugin. Rust 1.100.1 built the release binaries. The
[kernel suite](crates/ryft-kernels/tools/benchmarks/USAGE.md) pins one visible physical device by index or
UUID. Run `--workloads matrix tensor_memory --profile` on an idle B200 with command buffers disabled.
Run the [Pallas controls](crates/ryft-kernels/tools/benchmarks/pallas/USAGE.md) on that same device.
The [two-rank control](crates/ryft-kernels/tools/benchmarks/collective/USAGE.md) needs two peer-accessible
GPUs. All three reports support offline analysis.

**Admission.** All 18 definitions in the CUDA matrix ran through Mosaic, Triton and cuTile after reload
(54 combinations). SM100 admits tensor memory and rejects WGMMA. The native MMA uses a typed LLVM
intrinsic with an explicit CTA group. This avoids losing the group in the pinned Mosaic serialization path.
A separate failure in Triton’s maximum reduction came from selecting a target-specific instruction for generic
SM100. The explicit combiner passed F16 and F32 tests with NaNs on either side and both signs of zero.
Hopper WGMMA, ROCm and execution of block-scaled products remain separate qualifications.

**cuTile matrix selection.** On SM100, ordinary `.dot::<f32>` on BF16 inputs lowers to Tile IR
`mmaf`. With matching CUDA 13.3 and 13.4 assembler, NVVM and PTX assembler packages, disassembly
showed one `UTCHMMA` for [128, 16] × [16, 32], two for [128, 32] × [32, 128] and four for
[128, 64] × [64, 128]. The [32, 32] square case used `HMMA` instead. With 13.3, a single product
and the sum of two products at the first shape passed the same integer reference after reload and
input replacement. Profiled median device spans were 2.99 and 3.60 µs over 32 calls each.
The compiler selected the instructions. Ryft's cuTile lowering does not expose Mosaic's explicit
accumulator lifetime, transfer barriers or producer warp assignment. Keep these controls distinct
when comparing schedules. Installing NVVM 13.5 alongside either older assembler failed at PTX assembly.

**Authoring and storage.** A helper can take fixed arrays of shared references in an ordinary Rust call.
The macro checks each element against every other borrow in the call. For example, the
[Mosaic helper](crates/ryft-mosaic/README.md) accepts
`output.store(tmem_matmul_sum([&a, &c], [&b, &d]))`. It commits the first product before reading the
next inputs. Eligible programs prefetch the pair, drain its copy groups and wait for the preceding matrix
operation before repacking. Reuse the barrier only after invalidation. Two input pairs suffice for an
arbitrary fixed series of equal shapes. The staged program still grows with the number of products.

The suite checked seven products on a two-by-three grid under a 16 KiB shared memory budget per block.
Each of the three producer warp counts passed with F16 and BF16 inputs, two distinct generations and a
return to the first generation. These integer-valued samples fit exactly in F32. A separate sweep covered
contractions of 16, 32 and 48, columns up to 256 and a 256-row product with two cooperating blocks.
The copy probe preserved input bits at widths 1, 3, 126, 127, 128 and 129, including odd scalar tails.

**Single-block controls.** One product uses BF16 matrices of shapes `[128, 16]` and `[16, 32]`.
The pair adds two distinct products. Every variant matched the independent integer reference and preserved
both input sets. The Pallas and Ryft sample digests matched. Each process ran four warmups and 32 timed
calls per variant in rotating order. The table reports medians in microseconds. The host columns measure
synchronized resident calls across 12 Ryft processes or two JAX processes. Device spans run from the first
launch start to the last finish in two separate Ryft traces or one JAX trace, including inter-launch gaps.
Both Ryft builds in each run used the same sources. Compare variants within a run. A/B measures noise here.

| Implementation               | One GPU span | One host | Pair GPU span | Pair host |
|------------------------------|-------------:|---------:|--------------:|----------:|
| Ryft ordinary XLA            |        1.440 |    37.38 |         6.072 |     42.48 |
| Ryft serial tensor memory    |        2.752 |    37.98 |         3.600 |     39.19 |
| Ryft shared copies           |            — |        — |         3.440 |     39.06 |
| Ryft three producer warps    |            — |        — |         3.440 |     38.94 |
| JAX ordinary XLA             |        1.440 |    62.74 |         7.760 |     55.64 |
| Pallas serial tensor memory  |        2.080 |    66.22 |         2.480 |     51.19 |
| Pallas pipeline              |            — |        — |         2.416 |     51.73 |
| Pallas warp specialization   |            — |        — |         2.320 |     51.82 |

XLA wins the single product. The Ryft pair saves one launch over XLA, while Pallas has the shortest
single-kernel pair span. Pallas uses TMA and a different warp assignment. The difference cannot be assigned
to either change alone. The shared pair beat XLA’s host median in all 12 processes, but its median p95 was
69.19 µs versus XLA’s 48.65 µs. Keep shared work as the default and qualify the complete caller before
deploying a schedule.

The initial Ryft trace took 4.368 µs for one product and 5.360 µs for the shared pair. Simply removing
snapshots made both slower. Grouping adjacent operand reads, transposing four right-hand elements per lane
and grouping tensor memory loads recovered the cost. Shared storage fell from 26,880 to 5,376 bytes for a
single product and from 37,120 to 10,496 bytes for the pair. A separate comparison against ordinary
Mosaic dots on another B200 measured 5.232 → 3.136 µs for one product and 9.136 → 3.840 µs for two.

**Mapped products.** Complete tiles can use the global origin and physical row stride directly. The B200 also
passed a 95-column output with the final tile clipped through a separate buffer. Compare the same two-product definition
before and after forwarding across a two-dimensional grid. Every row and column offset contributed to the
exact reference. Both encodings and both schedules passed on grids of 6, 128 and 1,024 programs.
For 1,024 programs (`[8192, 16] × [16, 512]` twice) the BF16 shared-work median fell from 30.960 to
21.536 µs on device and from 99.28 to 89.33 µs through host readiness. The latter uses four interleaved
process pairs. F16 went from 30.960 to 21.569 µs and 99.01 to 87.91 µs. Per-block shared memory fell
from 32,000 to 10,496 bytes and registers per thread from 43 to 40. These figures measure the compiler
change on the same authored grid.

A separate four-process comparison on that GPU put the BF16 shared pair at 21.568 µs on device and
88.23 µs on the host. Ordinary XLA took 12.608 µs and 77.12 µs despite using two launches. The small
product result does not generalize to the full grid.

The follow-up kept the same full matrices and varied the width computed by each 128-thread block. Six
processes alternated forward and reverse order. Each rotated all four implementations over 32 measured
calls. A separate trace checked all 624 calls including warmup and validation. Each XLA row repeats the
same ordinary computation. All medians below are in microseconds.

| Columns | Blocks | Serial GPU | Shared GPU | Three producers GPU | XLA GPU | Shared host | XLA host |
|--------:|-------:|-----------:|-----------:|--------------------:|--------:|------------:|---------:|
|      32 |  1,024 |     22.688 |     21.600 |              21.232 |  12.208 |       91.04 |    78.84 |
|      64 |    512 |     16.848 |     15.776 |              15.712 |  12.336 |       82.11 |    77.34 |
|     128 |    256 |     13.632 |     12.944 |              12.992 |  12.224 |       80.23 |    77.73 |
|     256 |    128 |     11.089 |     10.593 |              10.640 |  12.224 |       78.34 |    77.33 |

The widest tile used 24,832 shared bytes per block. It reduced the shared-work device span by 13% against
XLA. XLA still finished sooner on the host in five of six processes. Include tile width in tuning and
retain ordinary XLA as a candidate.

A separate comparison used the 256-column definition and the ordinary control. Each of six processes
reused both reloaded executables across all policies. After six warmup rounds, 96 calls per combination
rotated in balanced order. The table gives medians of per-process host medians and p95s in microseconds.
Each path checked output readiness. Readback and input validation ran outside the measured interval.

| Implementation | Ordinary median / p95 | Async blocking median / p95 | Async polling median / p95 |
|----------------|----------------------:|----------------------------:|---------------------------:|
| Shared copies  |         77.87 / 87.77 |               78.64 / 86.95 |              75.69 / 86.84 |
| Ordinary XLA   |         76.71 / 84.68 |               76.49 / 85.33 |              74.97 / 82.99 |

With a 1 ms polling budget, the shared program submitted in 24.33 µs and waited 48.83 µs. XLA submitted
in 27.51 µs and waited 45.26 µs. The wait ends when the execution returns its outputs. Total time includes
checking each output buffer. Both benefit from bounded polling, which can occupy a CPU core. Keep it
optional. A lower device span alone does not justify switching the caller to the authored kernel.

**Host completion follow-up.** A [PJRT fence](crates/ryft-pjrt/src/programs.rs) now publishes one
immutable result after the last dependency and native cleanup. Polling no longer takes the callback
lock. This change alone did not reliably shorten device calls. The measurements below combined the fence
change with an experimental cache of input layouts verified across local buffers. The small combined
gain did not justify keeping extra state on every array. [Execution](crates/ryft-xla/src/execution.rs)
again checks local buffers on each submission when an input has no declared layout and the executable
requires one.

Twelve before/after process pairs alternated build order and program order on one B200. Each used the
same 256-column test, 96 calls per policy after warmup and the same reference checks as above.
Medians and p95s below are medians across processes in µs. Compare within each row.

| Implementation and policy | Median before → after | p95 before → after | Pairs with lower median |
|---------------------------|----------------------:|-------------------:|------------------------:|
| Shared, ordinary          |         75.07 → 73.59 |      84.64 → 83.33 |                   10/12 |
| Shared, blocking          |         75.47 → 73.84 |      84.77 → 85.00 |                   10/12 |
| Shared, polling           |         72.85 → 71.03 |      81.34 → 79.30 |                   11/12 |
| XLA, ordinary             |         74.52 → 73.05 |      83.00 → 81.77 |                    9/12 |
| XLA, blocking             |         74.54 → 72.81 |      83.48 → 82.24 |                   10/12 |
| XLA, polling              |         72.92 → 70.66 |      81.38 → 78.16 |                   11/12 |

Shared polling submission fell from 23.62 to 22.85 µs in the aggregate and improved in every pair.
Waiting moved from 46.72 to 46.59 µs and improved in seven pairs. Keep the polling budget optional.
The device-to-host notification cost remains open.

**Physical counters.** Nsight Compute replayed validation launches with cold caches and unmodified clocks.
Use the separate unprofiled calls for timing. For page size 16 the two complete length cases gave the
following ranges over two validations. DRAM writes count only writebacks during the profiled launch.

| Lengths   | XLA DRAM read bytes | Fused DRAM read bytes | XLA host µs | Fused host µs |
|-----------|--------------------:|----------------------:|------------:|--------------:|
| 19, 0     |     584,448–584,960 |               175,104 |     112.536 |       128.454 |
| 32, 21    |     585,216–588,800 |       240,384–240,640 |     114.173 |       157.709 |

The fused launch had 1.56% achieved occupancy, 48.62–54.31% L2 hits and 34.66–34.91% long scoreboard
stalls. Reducing reads alone did not improve latency. One autotuned XLA GEMM differed between the counter
and Systems traces. The [fixed-algorithm replay](#fixed-algorithm-replay-on-b200) below resolved that mismatch.

The eight-tile copy test issued 33,554,432 F32 or 16,777,216 BF16 bytes through LDGSTS per launch.
Increasing depth from one to two lowered long scoreboard stalls and raised short scoreboard stalls.
The host ranking reversed with program order. For a pair of tensor memory products the serial path issued
zero LDGSTS bytes and both pipelined schedules issued 5,120. These counters verify transfers. They cannot
determine how many cycles overlapped arithmetic. Compact loops won the 2–32 tile sweep, with the direct
loop ahead for two and four tiles. No result isolated a dominant drain at the loop backedge.

**Workers and communication.** The best static schedule beat dynamic claims in both orders for all 19
native queue cases and all 18 stateful Triton cases. Keep Phase 6 static. No case justified a new device
claim or publication primitive. Phase 9 still lacks two independently qualified recurring regions with a
measured reason to automate outlining.

On a local NVLink pair, each rank contributed a `[4096, 4096]` BF16 shard. Both ranks returned the
gathered matrix and its F32 product with a local column shard. Two generations matched the independent
reference. With 36 rotated resident calls per order, NCCL and cuBLAS took 254.56 and 255.19 µs with
overlap, 294.13 and 294.14 µs in tiled serial order and 271.52 and 271.69 µs as a whole gather followed by
one product. JAX/XLA took 383.29 and 373.01 µs together or 479.41 and 469.18 µs separately.
The trace placed 70.57% of NCCL kernel time inside a concurrent product interval on another stream,
including any waiting inside NCCL. The serial control had zero intersection. Native setup took 2.22–3.83 s,
first use another 102 ms and teardown 180–233 ms, with 288 MiB of explicit resident buffers per rank.

The standalone experiment established a scheduling opportunity. The
[provider comparison](crates/ryft-kernels/tools/benchmarks/collective/USAGE.md#run-the-ryft-provider)
then used the same physical pair, operands and NumPy references across fresh processes. Both ranks
checked every gathered value and product element for both generations before and after timing. The
Rust path reuses one resident generation during timing. XLA and the C++ controls alternate generations.
This difference can affect caching. Each process rotated the order of its schedules for 36 timed calls
per schedule after six warmup pairs or rounds. Medians below are in µs, including host completion.

| Path                                    | Forward | Reverse |
|-----------------------------------------|--------:|--------:|
| XLA, one compiled collective and product |  379.86 |  398.50 |
| XLA, separate calls                     |  481.32 |  513.39 |
| NCCL then one cuBLAS product            |  271.40 |  271.37 |
| NCCL and cuBLAS, two serial products    |  293.78 |  293.72 |
| NCCL and cuBLAS, local product overlaps |  253.90 |  254.40 |
| Ryft, two serial products               |  291.25 |  291.22 |
| Ryft, local product overlaps            |  250.91 |  250.57 |

The provider retained 256 MiB of explicit buffers per rank plus library workspaces. Setup and the first
upload took 1.81–1.83 s, first execution 102–209 ms and coordinated teardown 447–535 ms.
XLA setup took 2.28–2.84 s and first execution 1.03–1.04 s. XLA teardown was outside the measurements.
Use resident timings for repeated work, keeping startup and teardown separate for short runs.

A separate Nsight Systems run of the same provider binary had one NCCL ring gather and two products per
rank per submission. Every timed remote product followed its receive. The local product intersected
72.85% of NCCL kernel time across the 72 overlapped rank calls and zero in the serial control.
The intersection includes waiting inside NCCL. Each rank needs 32 MiB of peer data per call.

The [two-GPU test](crates/ryft-cuda/src/collectives/mod.rs) also covered reversed rank order, cancellation,
stale generations and replacement. The host tests in the same module covered partial submission, failed uploads,
delayed progress, polling errors, forgotten submissions, timeouts and teardown errors.
Failure to establish completion quarantines both ranks until process exit. The 30-second polling limit
does not interrupt a blocking vendor call. No live GPU or network fault was injected.

The hardware test passed with NCCL 2.29.7, 2.30.7, 2.31.2 and 2.32.7. Selecting each rank's CUDA context
before issue cleared the stream context reports. Compute Sanitizer on CUDA 13.2 reported zero memory
errors with API reporting disabled. With API reporting enabled, NCCL 2.32.7 produced 42 diagnostics in
both the provider and the standalone C++ control. These concerned queries for newer driver entry points
and a DMA handle probe. With NCCL 2.30.7 both paths reported peer access already enabled 254 times.
Keep these API diagnostics separate from the memory check.

**Verification limits.** Compute Sanitizer found no races or synchronization errors in the tensor memory
tests. Memory checks passed with the platform allocator. With the CUDA async allocator, memcheck flagged
358 allocation-order errors during host transfers. A PJRT-only transfer control reproduced five. A separate
CUDA-only test used two streams and handed off each dependency through an event, a stream synchronization or
a host callback publishing an atomic flag. All nine combinations returned the right bytes. Only the five
using callbacks produced reports. A callback after allocation reproduced the early-access warning and one
before release reproduced the late-access warning. This narrows the issue to ordering across streams and
host threads. Keep the PJRT path open until its complete dependency chain has been verified.

#### Direct peer access on B200

The [hardware test](crates/ryft-cuda/src/collectives/peers.rs) ran on two NVLink-connected B200s
with CUDA driver 595.91.07 and `tileiras` 13.5.79. Each device read its peer's immutable input,
subtracted it from the local input, and wrote the local input directly into a result owned by its peer.
Results matched the host interpreter in both device orders after reloading the serialized definition
and compiled artifact and after replacing the inputs. A failed validation preserved the previous
generation. Cancellation discarded both results. Compute Sanitizer 13.2 memcheck reported zero
errors with API checking enabled.

The [fused comparison](crates/ryft-kernels/tools/benchmarks/collective/USAGE.md#run-the-ryft-provider)
used the same shapes, generation policy and independent NumPy references as the provider comparison
above. All gathered values and every product element matched on both devices before and after timing.
The Rust processes ran in provider then peer order and then peer then provider order. Both peer processes
produced the same cubin. Each column reports median host time in µs over 36 resident calls after warmup.

| Path                                    | Forward | Reverse |
|-----------------------------------------|--------:|--------:|
| XLA, one compiled collective and product |  378.83 |  376.83 |
| XLA, separate calls                     |  477.73 |  472.15 |
| NCCL then one cuBLAS product            |  272.79 |  272.54 |
| NCCL and cuBLAS, two serial products    |  295.81 |  295.33 |
| NCCL and cuBLAS, local product overlaps |  255.72 |  254.50 |
| Ryft, two serial products               |  293.88 |  293.65 |
| Ryft, local product overlaps            |  251.66 |  252.90 |
| Ryft, one cuTile kernel per device      | 2565.92 | 2565.23 |

The cuTile path took 1.79–1.80 s to define and compile, 646–657 ms to initialize and upload,
2.61 ms for its first call and 272–278 ms to release. It used 256 MiB plus a four-byte rank per GPU
before allocation rounding. The paired launcher checks 16-byte base alignment before launch. This
enabled vector loads and stores. The initial 128 × 64 × 32 schedule took 7.77 ms. The best of the
tested schedules used 128 × 128 × 128 tiles.

A separate Nsight Systems trace of the same binary and cubin showed one kernel per GPU for all 47
submissions, with no additional transfers or fills in the resident interval. NVLink data counters
across all 18 links increased by 1,056 MiB per rank per call in each direction. The fused kernel reads
the 32 MiB peer shard once for the gather and again for each of 32 product column tiles. The overlapped
provider transfers it once and remains about ten times faster.

#### Bounded publication experiment

A separate cuTile prototype assigned 2,048 extra blocks per device to copy the local input into the
other GPU's storage. Each block wrote 16 KiB, then released one flag at system scope. The consumer
checked all 64 flags for its 128 rows once with system-scoped acquire. It used the copy only when
all flags were set. Otherwise it read the immutable peer input. Writers and readers used one virtual
address per allocation. The host cleared both flag arrays before either launch, after both previous
completions. The extra storage per rank included a 32 MiB copy and 8 KiB of active flags.
The prototype requested a 32 KiB flag allocation before CUDA page rounding.

The two process orders gave 2,246.19 and 2,249.99 µs with staging against 2,565.82 and 2,565.23 µs
with direct reads. The staged timing included flag reset. NVLink counters fell from 1,056 to 32.06 MiB
per rank per call in each direction. Delaying the second launch by 10 ms raised the first GPU's incoming
traffic to 1,088.06 MiB as it used the fallback. Both generations still matched on both devices.
The first GPU also completed with the second launch deliberately withheld. An injected submission error
then prevented publication and reuse. Cancellation drained both ranks and discarded the results.
Compute Sanitizer memcheck reported zero errors. No real hardware failure was induced.

The prototype assumed this exact grid, tile coverage and scratch layout. A separate trial used
regular partition views and allowed contraction into the matrix accumulator. It reached 2,018 µs
on the integer-valued inputs. This does not establish that arbitrary windows can omit masks or that
changing accumulation preserves rounding for general inputs. None of these variants beat the
overlapped provider. The implementation below derives the publication bounds from the program and
keeps the original arithmetic.

#### Checked staging and matrix lowering on B200

The [cuTile lowering](crates/ryft-cuda/src/kernels/cutile/lowering/mod.rs) uses the exact trip count
and native index for verified counted loops. Other loops keep their predicate. Aligned matrix tiles
use partition views when the mapping and offset ranges prove the entire tile fits. Uncertain accesses
retain their masks. The compiler omits padding masks on full dot operands and preserves the separate
F32 addition. With the **unchanged** direct gather and product fixture, median latency fell from
2,564.86 to 1,820.00 µs on the same B200 pair. Traffic stayed at 1,056 MiB per GPU in each direction.

The [staged comparison](crates/ryft-kernels/tools/benchmarks/collective/USAGE.md#run-the-ryft-provider)
uses one program with two peer bindings tested separately. Each GPU contributes a 4,096 × 4,096
BF16 shard. Each of 2,048 consumers owns one 128 × 128 output tile and uses depth 128. Staging adds
1,024 producer blocks in the same launch. Each copies 16,384 BF16 elements to the other rank and
publishes one flag. A consumer checks all 32 flags covering its 128 rows once. A missing flag selects
direct reads. The [Tile IR memory model](https://docs.nvidia.com/cuda/tile-ir/13.5/sections/memory_model.html)
requires ordering the copy before publication and the local read after acquisition. Both devices use
the same virtual address for each allocation.

The table gives median host times in µs for 36 resident calls after six warmups, including completion
and any flag reset. The Rust processes ran in provider, direct, staged order and then in reverse.
The repeat used the original executable, device pair, input and reference hashes and XLA controls.
Each cuTile variant produced the same cubin across orders and runs. On both ranks every gathered
element and F32 product matched the NumPy reference for two generations before and after timing.

| Path                                | Forward | Reverse |
|-------------------------------------|--------:|--------:|
| XLA, one collective and product      |  385.56 |  378.12 |
| Ryft, overlapped NCCL and cuBLAS     |  252.85 |  252.71 |
| Ryft, cuTile with direct reads       | 1820.46 | 1821.22 |
| Ryft, cuTile with staged reads       |  858.25 |  859.12 |

The first run gave 856.11–858.64 µs with staging and 1,821.58–1,821.66 µs with direct reads.
In the repeat, compilation took 713 ms for direct reads and 1.21–1.22 s with staging. Setup and
upload took 647–661 ms, the first call 1.86–1.87 ms direct or 0.92–0.93 ms staged, and teardown
272–290 ms. Staging adds a 32 MiB replica and 4 KiB of flags to the 256 MiB and four-byte rank
on each GPU before allocation rounding.

Separate Nsight Systems traces showed one kernel per GPU on each of 47 submissions. The timed
intervals had no additional copies. Staging cleared 4 KiB per GPU per call. NVLink counters over
18 links measured 32.03 MiB per GPU per direction and call with staging and 1,056 MiB direct.
This depends on producer progress. Skew can still cause repeated remote reads.

With the same matrix tiles, 4, 8, 16, 32 and 64 KiB copy chunks took 1,105, 991, 902, 857 and
901 µs respectively in a separate sweep. The 128 KiB copy crashed `tileiras` 13.5.79 during assembly.
The backend limits both copy and flag tiles to 64 KiB each. Some larger matrix geometries also
failed assembly and have no timing. A running matrix accumulator gained about 2% in two exploratory
grid orders. Keep it outside the default lowering until its rounding contract is explicit.

The hardware tests also matched the host interpreter on fractional BF16 inputs with cancellation.
The first rank completed with the second launch withheld. A separate fault injection after both
resets and again after one launch prevented publication and reuse of either rank. No hardware fault
was induced. Compute Sanitizer memcheck reported zero errors for both staged tests and the full
staged workload. Offline analysis reproduced both reports byte for byte.

#### Local matrix computation on B200

The [resident control](crates/ryft-kernels/tools/benchmarks/collective/peer.rs) starts both GPUs
with all 8,192 × 4,096 BF16 values of the left matrix and a local 4,096 × 4,096 BF16 right shard.
Each returns a full 8,192 × 4,096 F32 product. The 128 × 128 × 128 tiles, paired launcher and host
timing boundaries match the gather cases. The control uses 224 MiB per rank and skips the gather
output, resets and cross-device waits. Subtracting its latency from staged latency cannot isolate
communication time.

The [paired runs](crates/ryft-kernels/tools/benchmarks/collective/USAGE.md#run-the-ryft-provider)
used one release executable on the same two B200s. Each Rust case ran in a fresh process in forward
and reverse case order. Each process checked both input generations on both devices before and after
timing. The table reports median host time through completion in µs for 36 resident calls after
six warmups. The provider is an unchanged control. The shared XLA control took 374.43 and 375.31 µs.

| Work per GPU                  | Default forward | Default reverse | Tuned forward | Tuned reverse |
|-------------------------------|----------------:|----------------:|--------------:|--------------:|
| Resident product only         |          796.53 |          798.28 |        411.25 |        411.28 |
| Gather and product, staged    |          859.79 |          858.30 |        547.40 |        547.72 |
| Gather and product, direct    |         1820.14 |         1820.02 |       1805.75 |       1805.89 |
| Overlapped NCCL and cuBLAS    |          252.26 |          252.60 |        252.82 |        253.02 |

The resident product sustained about 668 TFLOP/s per rank, up from 344–345 TFLOP/s, counting two
operations per multiply-add over the host interval. Local compilation went from 0.48–0.49 to 2.69–2.70 s.
Staged compilation fell from 1.21–1.22 to 1.08 s.

Requesting two resident blocks per multiprocessor alone took 0.47 s to compile and 453 µs per call
in a separate local run. Adding `#[unroll(2)]` reduced this to 411 µs. At 42 µs saved per call, it
takes about 53,000 calls to recover the extra 2.22 s of compilation if the binary is not cached.

The macro stages pairs of consecutive steps with an absolute `I64` index and a separate short
final group when needed. The cuTile proof checks both endpoints of `step * stride + offset`,
including intermediate overflow before any upper clamp.
Partial tiles retain their masks. Each dot rounds separately before addition. A 371 µs exploratory
variant fed the running total into the next dot. That can change fractional results, so it remains
outside the lowering.

For a single profiled launch on GPU 0 with cold caches and unmodified clocks, Nsight Compute
measured 801 and 414 µs. The tuned version used 128 registers per thread instead of 255. Static
shared memory rose from 82,068 to 114,916 bytes per block. Active warps increased from 10.86% to
21.26% of peak and tensor pipeline activity from 15.70% to 31.35%. Long scoreboard stalls remained
near 90.5% per active warp. The tuned kernel hid more of the latency with concurrent work.

The two gather cases use `Compiler::compile_peer_with_options` to request the same occupancy
and disable TMA for partition stores. Input loads and system release/acquire flags keep their
original lowering. Both cases retain the ordinary loop. Pairing the steps increased staged
compilation to 20.2 s with no execution benefit. Some combinations with TMA stores enabled crashed
`tileiras` 13.5.79 before launch. These options remain explicit and the default compiler policy
is unchanged.

The repeat ran the default schedule first, then the tuned schedule. Both case orders gave 411.28 µs
for the tuned local product and 547.50–548.27 µs for the tuned staged case. The same six cubins
recurred across both runs. In separate measurements over 47 calls, NVLink traffic per rank in each
direction was zero for the local product, 32.03 MiB per call for staging and 1,056 MiB for direct
reads. Compute Sanitizer memcheck found no errors in the tuned local and staged workloads or the
fractional cancellation test. The latter matched the host interpreter across both schedules and both
bindings with an odd number of contraction tiles. Offline analysis reproduced all four reports.

#### Input tile reuse on B200

The [matrix benchmark](crates/ryft-kernels/tools/benchmarks/collective/USAGE.md#run-the-ryft-provider)
compares `--local --tuned` with `--local --tuned --reuse`. The resident product keeps the shape,
occupancy, `#[unroll(2)]`, accumulator type and addition order of the prior run. Two choices change.

- `grid(row = grouped(2 * ROW_TILES, 2), column = WIDTH / COLUMNS)` puts two blocks that need the
  same weight tile next to each other in the launch grid. A group of one leaves the grid unchanged.
  Both the body and its block mappings see the logical row. A shared row window can be in bounds
  even if several blocks read it. The disjointness proof still accounts for every varying axis.
- `Options::with_pointer_loads([1])` uses element pointers for the right matrix. The left matrix
  retains partition loads. The four loads across the two independent products share a common
  predecessor token. The assembler can issue them without waiting for the preceding dot or addition.
  The cuTile manifest includes this selection in its configuration key. Recompile older artifacts.

One release executable ran the new schedule first, then the previous schedule. A second run
reversed that order. Each cell gives the forward and reverse process medians in µs over 36 resident
calls through completion on both ranks. Each process checked every output against both input
generations before and after timing. The staged and direct cases kept their existing cubins.

| Work per GPU    |          Previous |             Reuse |   Previous repeat |      Reuse repeat |
|-----------------|------------------:|------------------:|------------------:|------------------:|
| Resident only   |   410.59 / 410.55 |   334.99 / 334.86 |   411.79 / 411.32 |   334.68 / 334.53 |
| Staged product  |   547.66 / 548.07 |   547.23 / 547.85 |   546.04 / 547.04 |   548.04 / 547.65 |
| Direct product  | 1808.49 / 1803.62 | 1805.52 / 1806.84 | 1805.59 / 1805.67 | 1805.21 / 1804.93 |
| Library overlap |   252.31 / 252.67 |   252.29 / 252.26 |   251.66 / 251.98 |   253.12 / 252.40 |

Local compilation including definition fell from 2.69 s to 1.06 s. Median latency fell by 18–19%,
with p95 at 337–340 µs, down from 415 µs. The shared XLA controls took 370.17 and 375.11 µs for
the full gather and product. The resident control omits communication and the gather output.

A separate comparison varied the row group and right operand load path independently. For width `W` each
rank multiplied `[2W, W]` by `[W, W]`. Both target sizes used the same benchmark kernel, input
generator and full validation. A temporary test target selected each combination in one order and
then in reverse, keeping the two-product loop, tile dimensions and occupancy request fixed. Each
entry gives the two median times through completion in µs.

| Width | Partition loads | Group two rows only | Right pointers only |    Both changes |
|------:|----------------:|--------------------:|--------------------:|----------------:|
| 4,096 |   410.8 / 411.0 |       412.2 / 411.0 |       334.9 / 334.8 |   333.7 / 335.0 |
| 8,192 | 3879.1 / 3879.6 |     3805.4 / 3807.6 |     2929.3 / 2929.8 | 2879.0 / 2876.6 |

At width 4,096 the mixed load paths accounted for nearly all the gain. At width 8,192 a group
of two saved a further 50–53 µs with the same load paths. With right pointers, groups of 4, 8,
16 and 32 took about 2,790, 2,782, 2,797 and 2,837 µs respectively in both orders. Eight was the
fastest group tested for this larger product, about 28% below the original 3,879 µs. Both settings
remain explicit.

Nsight Compute profiled one cold-cache launch per variant on GPU 0 with clocks unchanged. At
width 4,096, GPU time fell from 412 to 343 µs. Both cubins used 128 registers per thread. The
previous cubin had eight static `UTMALDG` instructions. The new one had four and 32 `LDGSTS`
instructions. The local stack frame fell from eight bytes to zero. Tensor pipeline activity rose
from 31.53% to 38.58% of peak. Long scoreboard stalls fell from 90.29% to 78.51% per active warp.
DRAM reads rose from 130.5 to 140.0 MB and the L2 sector hit rate changed from 85.32% to 84.87%.
These counters measure utilization and traffic. They do not time overlap between individual loads
and matrix instructions.

At width 8,192 we held right operand addressing fixed and compared groups of one and eight.
Grouping reduced DRAM reads from 4.06 GB to 2.85 GB and increased the L2 sector hit rate from
65.58% to 73.61%. The profiled launches took 2,948 and 2,801 µs. Active warp occupancy was 21.42%
in both. The larger workload benefits from reuse across blocks even with identical register and
shared memory use.

In separate exploratory runs at width 4,096, explicitly loading both pairs before either product
took 478 µs with right pointers. Carrying the next two tiles across loop iterations took 764 µs.
Computing two output tiles per block with a shared left tile took 497 µs. None displaced the
ordinary partially unrolled loop. Larger row groups slowed the staged product. Some staged
experiments enabling TMA stores crashed `tileiras` 13.5.79 before launch.

The resident product generated no NVLink traffic. Staging transferred 32.03 MiB per rank per
direction over each of 47 calls on average. Direct reads took 1,056 MiB. Compute Sanitizer memcheck
found no errors in the resident or staged case, or in the fractional cancellation test. The latter
checked both bindings against the interpreter with two consumers per window, groups of three rows
and a one-step final contraction group. Offline analysis reproduced all four reports from the
same executable. The four-way load and grid comparison and the wider group sweep used separate
test binaries. Neither change qualifies the fused path to replace the library provider.

#### Gathered inputs on B200

The [kernel](crates/ryft-kernels/tools/benchmarks/collective/peer.rs) can now read a single rank-ordered
window with `#[input(gather = left, block = [ROWS, WIDTH], index = [row, 0])]`. Each device supplies its
own shard. The [portable definition](crates/ryft-kernels/src/peers.rs) doubles the first extent and
returns this array before the declared outputs. The product body needs one contraction loop, no rank
scalar and no store of the gathered tile.

The [paired launcher](crates/ryft-cuda/src/collectives/peers.rs) uploads the local input directly into
its half of the result. The default copies the missing 32 MiB from the peer on the launch stream before
the product **on every submission**. Adding `chunk_elements = 16384` makes producers in the same kernel
publish that half instead. The local flags start ready. Each incoming window is contained in one shard
and either passes the acquire check or reads the immutable rows at the same offset on the peer. The
two schedules use the same input mapping and arithmetic. Both publish results after both completions.

The [runner](crates/ryft-kernels/tools/benchmarks/collective/USAGE.md#run-the-ryft-provider) with
`--gather` checked both generations on both ranks before and after timing. Each timing is the median
of 36 resident submissions in µs through completion on the same pair of B200 GPUs. Storage is per rank
before allocation rounding and library workspaces. The resident control omits communication and returns
only the product. The two new cases use its row groups of two, two-step unroll and right pointer loads.

| Case                                     | Forward | Reverse | Registers per thread | Logical storage |
|------------------------------------------|--------:|--------:|---------------------:|----------------:|
| Direct peer reads and explicit store      | 1811.48 | 1814.14 |                      |   256 MiB + 4 B |
| Staged peer reads and explicit store      |  548.26 |  547.60 |                  194 | 288 MiB + 4100 B |
| Gathered input, chunked in the kernel     |  572.25 |  571.92 |                  248 | 224 MiB + 8 KiB |
| Gathered input, stream copy before launch |  388.47 |  388.95 |                  128 |         224 MiB |
| Resident product only                     |  336.25 |  337.04 |                  128 |         224 MiB |
| Ordinary XLA                              |  384.69 |  380.05 |                      |                 |
| Ryft overlapped NCCL and cuBLAS           |  247.59 |  248.59 |                      |         256 MiB |

The stream copy reduced completion time by 29% relative to the explicit staged kernel. Its p95 was
391.5 and 392.2 µs. Definition and compilation took 1.03–1.04 s versus 1.06 s for the explicit staged
program and 9.90–9.92 s for the chunked gather. A separate run of the same binary measured 389.25 and
571.70 µs for the stream and chunked cases. NVLink traffic per rank in each direction averaged 32.00
and 32.03 MiB respectively over 47 submissions. The stream copy and resident cases produced the same
static instruction counts, including four `UTMALDG` and 32 `LDGSTS` instructions.

**What changed the timing.** Separate experiments kept the original three-axis grid, 128 × 128 tiles,
depth 128, occupancy request of two, partition loads, ordinary loop and TMA stores disabled. The
first two controls used only local reads. One indexed the full matrix. The other selected between
two resident shards using the rank scalar. The last used the original staged communication. Each
cell gives forward and reverse medians in µs. Only the cases with the store returned the gather.

| Input to the product        | Without gather store | With gather store |
|-----------------------------|---------------------:|------------------:|
| One resident matrix          |      517.79 / 518.13 |   491.41 / 492.01 |
| Two resident shards          |      500.16 / 498.05 |   479.29 / 479.87 |
| Local and staged peer shards |      569.52 / 571.79 |   550.14 / 550.69 |

The original Tile IR made matrix loads consume the preceding gather store's token in both paths.
Removing the store shortened the program but made each case slower. Eliminating the branch between
two resident shards alone also failed to help. With a chunked gather, both local and fallback matrix
loads still consume the system acquire token. With a stream copy, all four loads in each pair of
steps share the entry token. The gain came from using the resident product schedule on a complete
array and moving communication out of that kernel. No ordering or alias rule was relaxed.

Changing the chunk size, worker warp count, occupancy, row grouping or pointer loads did not make
the chunked case faster than the stream copy. Some exploratory smaller tiles failed on this toolchain.
For the one-step loop with pointer loads on the right and TMA stores disabled, `tileiras` rejected
64 × 128 and the 128 × 64 and 64 × 64 launches exceeded the 30-second completion limit. These shapes
remain unqualified. Compute Sanitizer reported zero errors on both retained 128 × 128 gathers,
the delayed-peer and reversed-device test, and the fractional cancellation test. The saved report
replayed byte for byte. The library provider won this comparison with ordinary Tile IR.

#### Packed matrices on B200

On December 15, two B200s each computed the same `[8192, 4096] × [4096, 4096]` BF16 product as
above. Each contraction of 128 elements starts at zero and rounds to F32 before the next ordered addition.
We kept the two-row grouping, two-step unroll, occupancy request of two, right pointer loads, left
partition loads and TMA stores. [Host packing](crates/ryft-kernels/src/inputs.rs) places the 128-column
panels of B consecutively. The resident case also packs A in 128 × 128 tiles. The gathered case keeps
A in ordinary row order so the first output needs no conversion.

Run [the collective comparison](crates/ryft-kernels/tools/benchmarks/collective/USAGE.md) with `--packed`.
Each column below represents a fresh process order with six warmups and 36 timed submissions through
host completion. Values are in µs. The XLA and library controls use the same inputs as the authored kernels.

| Program                       | Median forward | Median reverse | p95 forward | p95 reverse |
|-------------------------------|---------------:|---------------:|------------:|------------:|
| Resident                      |        340.080 |        337.675 |     349.612 |     343.316 |
| Resident, packed A and B      |        319.097 |        318.676 |     321.886 |     323.065 |
| Gather then product           |        390.022 |        389.438 |     393.920 |     393.313 |
| Gather then product, packed B |        379.619 |        379.935 |     382.314 |     382.332 |

Repeated measurements of those binaries gave 337.05, 318.10, 389.26 and 378.24 µs respectively. Both
gathers moved 32 MiB per device in each direction per submission. Neither resident case moved peer data.
All four cubins used 128 registers, 115,948 shared bytes and zero stack bytes. Static counts remained
32 `UTCHMMA`, 128 `FADD2`, four `UTMALDG` and 32 `LDGSTS` instructions. Each device retained 224 MiB
of logical arrays. The offline summary reproduced byte for byte.

The two B shards took 31.62–31.80 ms to pack. With one shared A the cost rose to 62.58–64.89 ms.
At the measured savings, preparation alone takes roughly 3,000–3,420 calls to recover. Count it again
when inputs change. Definition and compilation took about 1.06 s per packed kernel. XLA measured
368.10 and 374.27 µs and the overlapping NCCL/cuBLAS provider measured 249.71 and 249.80 µs. Keep
packing explicit. Even hiding communication would leave this packed product behind the provider.

The search included tile sizes, unroll factors, occupancy, load hints, transposed operands and two
independent products per iteration. A transposed B reached 329 µs. Explicit pairs took at least 386 µs.
Larger tiles and deeper unrolling incurred spills. The
[cuTile proof](crates/ryft-cuda/src/kernels/cutile/lowering/mod.rs) now checks bounded expressions such
as `1 + 2 * step` and `3 - step` at both ends of the induction range.
Every intermediate must fit its type. This permits explicit independent dots without changing the reduction.

Both generations passed complete output checks on both GPUs before and after timing. A separate full-size
test used positive and negative fractions, cancellation of terms scaled by 2²⁸ and a contribution of 1/8
that disappears only when the second dot rounds separately. All four matching cubins passed both
generations against the analytic result. Compute Sanitizer reported zero errors in both packed cases.

**Independent comparison.** A clean rebuild after the group changes produced the same four cubin hashes.
The [Pallas control](crates/ryft-kernels/tools/benchmarks/collective/USAGE.md#compare-the-pallas-gather)
uses JAX 0.12.1's Mosaic GPU multicast gather and an XLA F32 product. Its compiled HLO contained
`mosaic_gpu_v2` and a cuBLASLt matrix call. The supplied Pallas collective matrix kernel supports F16 or
BF16 output and does not return the gathered array, so it cannot serve as this comparison. The controls
below used identical operand and reference hashes, devices and output checks. Times are medians through
completion in µs. The packed rows exclude preparation, as above.

| Program                           | Forward | Reverse |
|-----------------------------------|--------:|--------:|
| Resident                          | 338.113 | 337.054 |
| Resident, packed A and B          | 318.792 | 318.632 |
| Gather then product               | 388.654 | 389.037 |
| Gather then product, packed B     | 378.680 | 378.446 |
| XLA, one compiled call            | 375.268 | 374.624 |
| XLA, separate calls               | 473.784 | 472.462 |
| Pallas gather and XLA product     | 432.477 | 434.737 |
| Pallas and XLA, separate calls    | 526.582 | 530.879 |
| Ryft, overlapping NCCL and cuBLAS | 249.807 | 248.559 |

Preparation took 32.33–33.39 ms for the two B shards and 64.49–64.86 ms including A. The runner now
copies the built executable into a private directory before hashing and launching it. This keeps other
builds using the same Cargo target directory from replacing the binary between process orders.

#### Three-stage panel products on B200

The [resident control](crates/ryft-kernels/tools/benchmarks/collective/USAGE.md#run-the-ryft-provider)
accepts `--panels`. Each GPU starts with the entire `[8192, 4096]` BF16 left operand and one
`[4096, 4096]` BF16 right shard. The [host packer](crates/ryft-kernels/src/inputs.rs) stores each
128 × 128 tile as 16 groups of 128 rows of eight consecutive contraction elements. It transposes
the right operand during packing. A kernel loads two tiles, calls the inline `panel_dot` helper and
adds each independent F32 result to the running total. Both ranks retain 224 MiB apiece.

On SM 10.0, request three stages with the other compiler options at their defaults. The
[compiler](crates/ryft-cuda/src/kernels/cutile/products.rs) checks the complete verified program,
including the grid, both tile indices, operand order, rounding and output mapping. It also checks
the binding of the unused peer input in the paired control. It assembles the matching program with
`ptxas` for `sm_100a`. Other programs keep their ordinary Tile IR lowering. The benchmark restores
the manifest, checks the launch dimensions and executes the restored binary.

One warp issues bulk copies, one issues matrix products and four add the results in contraction order.
Each of three slots has separate input storage and a tensor-memory result. The copy warp can recycle
the inputs once the matrix instructions finish. The matrix warp needs acknowledgements from all four
readers before it can overwrite the result. Each block uses 196,688 bytes of dynamic shared memory.
The measured kernel used 234 registers per thread without spills. Pairs of adjacent F32 values stay
together through the additions and stores. Changing only the pointer arithmetic in the older kernel
saved about 6 µs. The new panel layout alone took about 717 µs through ordinary Tile IR.

Both orders below measured 36 resident submissions after six warmups, from submit until both devices
completed. All times are medians in µs. The library provider returns the gathered array as well as the
product. The resident cases return only the product.

| Work per GPU                         | Forward | Reverse |
|--------------------------------------|--------:|--------:|
| Resident, original inputs            | 337.761 | 337.841 |
| Resident, packed tiles               | 319.178 | 318.931 |
| Resident, three-stage panels         | 250.653 | 250.229 |
| Gather then product, packed B        | 379.955 | 379.127 |
| Ryft, overlapping NCCL and cuBLAS     | 249.584 | 250.985 |
| XLA, one compiled call               | 367.089 | 370.452 |

The panel product saved 68.53 and 68.70 µs over packed tiles. An independent rebuild reproduced
all eight kernel hashes. It took 250.293 and 250.616 µs for panels, 319.266 and 319.266 µs for
packed tiles, and 249.727 and 249.138 µs for the overlapping provider. Across both runs and orders
the panel product's p95 was 253.94–256.73 µs. Neither run established a lead over the provider.

Packing A and both B shards took 14.19–15.54 ms with up to eight host threads per matrix, including
worker creation and joins. The earlier single-threaded tile packer took 62.86–65.41 ms. Relative to
unpacked inputs, the panel preparation alone takes about 163–179 calls to recover. Charge it again
when the operands change. Compilation took 299–301 ms, restoration about 2 ms, setup and upload
676–686 ms, the first call 301–305 µs and teardown 270–274 ms.

Both generations passed the complete reference checks on both ranks before and after timing.
The separate cancellation test retained the 1/8 contribution only where the second dot preserved it.
A second full-size comparison used signed BF16 inputs spanning 44 exponents. The F32 output bytes
matched on each rank across ordinary inputs, packed tiles and panels with and without the pipeline.
The short tests covered one, two, three, seven and eight contraction tiles. Compute Sanitizer reported
no memory errors on the full problem and no synchronization errors or race hazards on the short tests.
Both saved summaries reproduced byte for byte offline.

#### Overlapping a dense product on B200

Use [`--overlap`](crates/ryft-kernels/tools/benchmarks/collective/USAGE.md#run-the-ryft-provider)
to compare the two schedules of [`shared_product`](crates/ryft-kernels/tools/benchmarks/collective/peer.rs).
Each rank supplies a dense `[4096, 4096]` BF16 shard of A and one of B. Each returns the whole
`[8192, 4096]` BF16 gather in rank order and its `[8192, 4096]` F32 product. The definition uses
`#[input(gather = left)]` with a row window, pairs of row tiles and a loop over 128-element contractions.
It adds each separately rounded F32 tile in order. Neither operand needs host packing.

On SM 10.0, request three pipeline stages with the other options at their defaults. The
[compiler](crates/ryft-cuda/src/kernels/cutile/products.rs) checks the full definition, including the
gather binding and the disjoint output mapping. Each shard needs complete pairs of 128-row tiles and
the other dimensions must be multiples of 128. Each block loads two 128 × 64 pieces per operand into
shared memory with a 128-byte swizzle. The matrix unit reads B in the transposed layout. This keeps
the three-stage pipeline and the original dot order. The grid has 1,024 blocks per launch. Restoration
rechecks the source digest and physical grid. A full-size grid would overrun the second output range.

[Both schedules](crates/ryft-cuda/src/collectives/peers.rs) use the same restored cubin and retain
224 MiB plus three 128-byte tensor maps per GPU, excluding allocation rounding and runtime storage.
The upload writes the local rows in place. Each call copies the other 32 MiB over NVLink. Serial execution
copies first. Overlapped execution starts the local products on both ranks, then copies each peer shard
on a separate stream. The second launch waits for that rank's copy event. The final event covers both
streams. No kernel polls the peer or needs a fallback load. Unmatched programs keep ordinary Tile IR.

Each entry below is the median time in µs from submission through completion on both GPUs over 36
calls after six warmups. The resident product returns only the product. All other cases return both
outputs. The two columns reverse the process order.

| Work per GPU                              | Forward | Reverse |
|-------------------------------------------|--------:|--------:|
| Resident, packed three-stage panels       | 250.629 | 250.763 |
| Gather then product, packed B             | 379.382 | 380.139 |
| Dense three-stage product, serial         | 321.797 | 321.629 |
| Dense three-stage product, overlapped     | 266.513 | 266.566 |
| Ryft, overlapping NCCL and cuBLAS         | 250.462 | 250.453 |
| XLA, one compiled call                    | 382.986 | 375.121 |

The first run saved 55.28 and 55.06 µs versus the same binary in serial order. A fresh build
reproduced all nine distinct cuTile kernel hashes and took 265.87 and 266.19 µs with overlap,
318.85 and 319.30 µs in serial order and 250.46 and 249.15 µs with the provider. Across both
builds and orders the overlapped kernel's p95 was 268.79–271.26 µs.

In separate Nsight Systems runs, all 72 timed peer copies ran entirely inside the corresponding
local product. Serial execution showed no overlap. Median copy times were 51.02 and 50.22 µs in
the overlapped run. The remote product always started after receipt, with median margins
of 64.45 and 62.05 µs. Neither schedule uses a host-side wait between the two launches.

The overlapped GPU spans were 249.84 and 251.62 µs. Separate traces measured 234.96 and 235.70 µs
for the packed resident control and 221.63 and 232.30 µs for the overlapping provider. The latter
spent 203.92 and 186.82 µs in the two cuBLAS products. The new kernel preserves the specified
128-element dot boundaries. The cuBLAS control matches the integer-valued fixtures but makes no
such rounding guarantee. These GPU intervals come from separate profiling runs. They do not
partition the host timings in the table.

The two overlapped processes took 302 ms to compile, 17 ms to restore and 647–651 ms to initialize
and upload. First calls took 310–311 µs and shutdown took 280 ms. Both schedules checked the two
generations on both ranks before and after timing. A separate numerical test checked whether the
second dot rounded away an eighth before the large terms cancelled. On non-square inputs spanning
44 exponents, both outputs matched ordinary Tile IR byte for byte with reversed device order, delayed
peer submission, cancellation and reuse. Compute Sanitizer reported no memory errors on the full
workload and no synchronization errors or race hazards on the short tests.

#### Persistent dense products on B200

Use [`--persistent`](crates/ryft-kernels/tools/benchmarks/collective/USAGE.md#run-the-ryft-provider)
to add both serial and overlapped persistent schedules to the preceding comparison. The same two-rank
`#[kernel]` returns the complete gathered A and both products. Each GPU retains its dense operands,
output and tensor maps. Neither schedule packs the matrices or changes the order of F32 additions.

**Submission.** The [launcher](crates/ryft-cuda/src/collectives/peers.rs) loads the module once in each
retained context. Each final event covers both launches on that rank and its incoming copy. A failed
submission still retains the entire group. In four alternating runs of the original 1,024-block grid,
the same cubin took 18.00–18.07 µs to submit through the shared launcher and 14.72–14.83 µs through
the per-rank module. Times through completion were 266.31–266.48 µs and 264.56–265.33 µs respectively.
Most of the remaining cost was on the device.

**Tile loading.** Splitting the tensor map loads between lanes and changing their order did little for
one shard. A two-block matrix cluster took 273.47 µs against 128.06 µs for independent blocks in the
isolated probe. Keeping the three pipeline slots alive across output tiles cut that to 115.84 µs with
148 workers. The same cyclic traversal with 128, 296 and 1,024 workers took 128.38, 119.78 and
128.13 µs. These are exploratory device measurements, separate from the complete call.

**Schedule.** Request three stages and [`with_persistent_workers`](crates/ryft-kernels/src/compilation.rs)
with a bound of 148 for this B200 workload. Each block walks forward by the physical grid size. The
first 136 blocks process seven tiles each and the last twelve process six each. Copy and matrix issue
continue across output boundaries. The readers reset the accumulator after each tile. All warps advance
through the same number of contraction steps, carrying the barrier phase across tiles. The compiler
checks the longest traversal before narrowing the step count. The physical grid is part of artifact
validation. Omitting the bound keeps the original one-block-per-tile launch. Mosaic and Triton report
the hint as ignored.

#### Staged windows on B200

Each window partitions its shard exactly. The [publication map](crates/ryft-kernels/src/peers.rs)
collapses just the contiguous suffix into chunks, preserving gaps between rows. A `[2, 4]` window at
the origin of a `[4, 8]` shard with two-element chunks checks flags 0, 1, 4 and 5. Independent inputs
have independent flags. The consumer checks all required flags once with system acquire and uses either
all local copies or all immutable sources. This bounds the implementation to two copies of the body.
Each producer tile and the combined flags per consumer must each fit in 64 KiB.

Two F32 inputs per rank had shape `[1024, 4096]`. Eight reads of `[4, 2048]` windows produced 128 MiB
of results per rank. The following medians include completion over 36 calls in each order. All values
were checked. The first input used 2,048 elements per chunk.

| Second chunk size | Both direct µs  | First staged µs | Both staged µs  |
|------------------:|----------------:|----------------:|----------------:|
|             1,024 | 413.38 / 414.41 | 333.23 / 333.93 | 397.10 / 397.53 |
|             2,048 | 415.07 / 412.88 | 336.43 / 334.25 | 335.82 / 333.12 |

Staging both inputs did not consistently beat staging one. Keep the choice per input. Delayed launches,
cancelled work, changed generations, partial rows and the fractional matrix case passed under Compute
Sanitizer. No producer depends on a consumer running concurrently.

#### Publishing peer results on B200

Use `#[output(multicast, ranks = N, ...)]` for a complete dense `I32` or `U32` shard. Its declared shape
is the amount written by one rank. Every device receives all shards concatenated along dimension zero
in the original output slot. The [portable contract](crates/ryft-kernels/src/peers.rs) requires a single
peer binding and exclusive initialized stores. The [CUDA launcher](crates/ryft-cuda/src/collectives/peers.rs)
assigns disjoint offsets in the multicast mapping. No grid reads a unicast alias of that storage.
Readback uses the local alias only after every writer finishes. The tests exercised pairs, three
nonconsecutive devices and all eight in reverse order, including delayed issue, cancellation, changed
generations and restored artifacts.

Inside a checked manual mesh, [`stage_peer_kernel`](crates/ryft-xla/src/kernels/staging.rs) materializes
peer inputs with XLA collectives and routes completed local outputs through the corresponding collective.
XLA owns the placement and lifetime of these arrays. The local compiler sees ordinary buffers. CPU
tests exercised two and three devices, repeated immutable sources, wrapping sums, multicast, invalid axes,
transforms and executable replay. The [Mosaic check](crates/ryft-kernels/tools/benchmarks/kernels/gather.rs)
ran a gather and a bidirectional exchange on two B200s, including reversed device order.

The [two-process check](crates/ryft-kernels/tools/benchmarks/collective/rendezvous.py) starts trusted
workers with an inherited Unix socket pair. They agree on the program, device order and generation
before using read-only peer mappings. Both ranks checked two generations and cancelled the intervening
generation together. With one completion deliberately withheld the other worker discarded the result
and retained storage until exit. A new pair completed successfully. This qualifies a direct-read
protocol on one host. It does not expose cross-process groups through `CudaPeerKernel`.

#### Group operations on B200

The [peer launcher](crates/ryft-cuda/src/collectives/peers.rs) supports two to eight local devices.
Each group runs the same `#[kernel]` on all devices. With `#[input(gather = local, ranks = N)]` each
stream copies its missing shards in logical order before launching. With `#[input(sum = local, ranks = N)]`
the kernel reduces corresponding elements on load through a read-only multicast mapping. The sum
keeps the original shape. Its rank count is part of the artifact identity even for identical code.
One group can use one such sum, with no additional peer bindings. The local source remains readable.

For the gather, each device contributed 8 MiB of F32 and returned the gathered matrix and twice that
matrix. For the sum, each contributed 8 MiB of I32 and returned twice the elementwise sum. All ranks
checked every element. These are different output volumes. The numbers below measure scaling within
each operation. Each cell gives the median in µs through host completion over 36 submissions after six
warmups in forward and reversed orders.

| GPUs | Gather and double | Sum and double |
|-----:|------------------:|---------------:|
|    2 |     37.46 / 37.41 |  46.43 / 46.88 |
|    4 |   110.91 / 111.33 |  71.27 / 70.86 |
|    8 |   287.62 / 291.52 | 121.93 / 122.42 |

Three, five, six and seven GPUs passed separately, including nonconsecutive ordinals. Rotating the copy
order by rank slowed the eight-device gather to 350.96 and 343.48 µs. A separate probe verified multicast
stores in both directions and system-scoped load-reduce on two, four and eight GPUs with 2 MiB mapping
granularity. The generated reduction used `LDGMC.E.ADD.32.STRONG.SYS`.

The supported sum accepts I32 or U32 addition modulo 2³² on complete, aligned power-of-two partitions.
All local uploads finish before any grid reads the [multicast alias][cuda-aliases].
No grid writes those allocations. The launcher checks multicast support and binds every device before
launch. Changed inputs, overflow, manifest reload and reverse order matched the interpreter. Compute
Sanitizer found no errors on the gather or sum tests. Ordinary launches do not require multicast symbols.
Scalar, vector and rank-three sums also passed after cancellation and resubmission. The store probe
had a single writer and separate readback. It does not qualify concurrent writers.

[cuda-aliases]: https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/virtual-memory-management.html

#### Fixed algorithm replay on B200

The page-size-16 validation replay used CUDA 13.4.92 and disabled XLA command buffers. Load the same
autotune cache with `--xla_load_autotune_cache_from` and fail on misses with
`--xla_fail_on_autotune_cache_miss=true`. The cache SHA-256 was
`79a88e9dc46a8ffab588950106ffe315b6cbbc8366172597c3a5814bf7414e00`. Nsight Compute application
replay used three passes per case, unmodified clocks and either no cache flush or a full flush. All
48 launch records matched the Systems trace by short name, grid, block, registers and both shared memory
sizes. Positions 60–71 and 900–911 each contained seven XLA launches, two parallel launches, one fused
launch and two sequential launches. The XLA GEMM `gemm_fusion_dot_8` used eight blocks of 128 threads,
25 registers and 13,848 dynamic shared bytes.

DRAM columns sum bytes read and written during the launches. L2 columns sum read and write sectors.
The final column gives median host time over 64 separate unprofiled calls.

| Lengths | Program    | Cold DRAM R / W | Warm DRAM R / W | Warm L2 R / W   | Host µs |
|---------|------------|----------------:|----------------:|----------------:|--------:|
| 19, 0   | XLA        |     588,288 / 0 |       0 / 2,048 | 33,949 / 17,098 |  84.174 |
|         | Parallel   |     232,192 / 0 |       0 / 1,792 |  15,573 / 3,376 | 117.329 |
|         | Fused      |     174,336 / 0 |           0 / 0 |  14,690 / 1,790 | 116.009 |
|         | Sequential |     211,456 / 0 |           0 / 0 |  13,018 / 3,402 | 121.069 |
| 32, 21  | XLA        |     588,544 / 0 |           0 / 0 | 34,060 / 17,063 |  85.865 |
|         | Parallel   |     275,200 / 0 |           0 / 0 |  17,697 / 3,327 | 120.261 |
|         | Fused      |     239,872 / 0 |           0 / 0 |  16,199 / 2,075 | 145.478 |
|         | Sequential |     276,992 / 0 |           0 / 0 |  16,086 / 4,000 | 150.619 |

With warm caches the fused kernel had 64.19% and 90.29% L2 sector hits and 1.56% of peak active warps.
Long scoreboard, short scoreboard and barrier stalls per active warp were 27.29%, 16.34%, 1.55% and
29.39%, 12.46%, 1.38% respectively. XLA still won both cases. Zero writebacks during a launch do not
establish zero stores. Preserve the ordinary fallback and keep Spark counter qualification separate.

Four-pass kernel replay on the eight-tile copy test confirmed 262,144 F32 or 131,072 BF16 LDGSTS
instructions and 33,554,432 or 16,777,216 bytes respectively. The serial controls issued none.
The B200 metric set exposes separate activity and transfer counts. Neither those counts nor periodic
samples identify the cycles during which both engines were active. Phase 4 still needs that evidence.

### Verification and remaining scope

On December 15, the B200 suite passed all 557 active tests and the ten hardware tests with `cutile`.
The kernel, macro and kernel integration suites passed 1,522, 241 and 208 tests. The XLA library passed
3,286 with 18 ignored. The local CUDA suite passed serially and in parallel after one intermittent
failure in the compiler's diagnostic capture test. Strict scoped Clippy, rustdoc and the collective
decoder tests passed. The rebuilt matrix reports replayed offline with and without the Pallas controls.

For Phase 8D, Mosaic's existing cluster barriers coordinate blocks on one GPU. A peer launch would
need the global device mapping, output ownership and generation retained across every participating
call. The current [XLA coordinator](crates/ryft-xla/src/kernels/distributed.rs) routes host arrays.
Before enabling device pointers there, define how each participant joins, orders work, drains after
failure and retains its buffers through every peer's completion. Keep ordinary XLA admission unchanged.

The original local suites passed for the macro (233), macro integration (189), kernels (1,427), XLA (3,266),
CUDA (485), Mosaic (221), Triton (122), experimental fixtures (178), focused Inkling decode (19),
kernel doctests (16) and Python tools (88). The Rust library suites skipped 22 tests and the doctests
skipped 26. XLA needed local socket access. Rustdoc with warnings denied and ordinary Clippy passed.
Strict Clippy found existing warnings. The broader Inkling suite passed 23 of 24. The checkpoint
round-trip changed the last bit of the stored loss on both the initial snapshot and this checkout.

For the submission follow-up, 1,440 kernel tests, 233 macro tests, 190 macro integration tests,
181 experimental tests, 16 doctests and 93 Python tests passed. Three experimental tests and 26 doctests
were ignored. Local analysis reproduced all 45 Spark trial records, including nine from the separate trace.

For the bounded loop, 1,441 kernel, 235 macro, 194 macro integration, 215 Mosaic, 186 experimental,
3,266 XLA, 19 documentation and 100 Python tests passed. The experimental suite enabled `triton`, `cutile`
and `mosaic-gpu`. The Spark builds also enabled `cuda-13`. Three experimental tests, 18 XLA tests and
26 doctests were ignored. One XLA CPU ordering test hit its timeout in the first parallel run. It passed
in isolation and in the full four-thread rerun. Strict library Clippy and rustdoc passed for the three
production crates. Test Clippy retained existing warnings. The local archive reproduced 356 measurement
rows, including the initial controls, and matched shared memory and register counts to assembler reports.

For bounded workers, the local suites passed 1,469 kernel, 236 macro, 198 macro integration, 220 Mosaic,
223 CUDA, 115 Triton, 194 experimental, 3,281 XLA, 24 documentation and 103 Python tests. Three experimental
tests, 18 XLA tests and 26 doctests were ignored. Strict library Clippy and rustdoc passed for kernels,
macros and Mosaic. Test Clippy retained existing warnings. The Spark passed all 23 tests in the worker,
queue, persistent and tile suites with all three CUDA paths enabled.

The original Phase 5 allowance included new operations, interpretation and serialization. Existing regions,
borrowed references and tensor memory operations cover bounded rotation and warp roles. Re-estimate only
the unimplemented cross-window work if the performance gate opens.
The original budgets for Phases 6, 8 and 9 total 34,722 lines. The conditional Phase 6 budgets include
device protocols that the measurements did not justify. Re-estimate them if a workload opens those gates.
Keep 960 lines for the Phase 7 kernel comparison once the service is available.

## Historical baseline

Keep XLA in charge of the surrounding program. Let a selected region own its internal work distribution, storage
and synchronization. Preserve one ordinary Ryft implementation as the semantic reference and fallback. Choose
an implementation explicitly when compiling or warming a profile. Use the [inference plan](plan-inference.md)
for worker ownership, serving policy and full-model acceptance.

**Ryft can already run a useful bounded region in one GPU launch.** The
[paged decode example](crates/ryft/examples/paged_decode/kernels.rs) assigns a worker to each row and KV head.
That worker visits its splits, runs a bounded loop over live pages, merges the split results locally and writes
four normalized query heads. It shares no mutable state with any other worker. The same `#[kernel]` definition
ran on the host and on a DGX Spark through Triton, cuTile and Mosaic GPU.

Keep `--fused` and `--append-kernel` opt-in. The [host timeline](#where-the-host-time-goes) shows why a
shorter GPU interval alone cannot predict single-call latency. A [full Mini step](#incremental-inkling-2-mini)
now runs on one Spark with bounded dense state. A [separate paged comparison](#stateful-paged-attention-and-completion)
qualifies cache mutation and dependent attention across three adapters. The
[warmed catalog and replay tests](#warmed-contracts-and-replay) now cover changing assignments, in-flight
weight replacement and bounded CUDA graphs. [Concurrent dispatch](#dispatching-short-kernels-concurrently)
lets independent requests overlap short kernels with packet uploads on all three adapters. General
cross-worker synchronization, a serving allocator and client and learner qualification remain open.
The [static assignment](#flat-workers-and-resource-use) now runs through all three adapters even for
more than 10,000 tasks. The [queue comparison](#independent-task-scheduling)
stopped at the first performance gate. The
[revised gate and up projection](#matching-the-ordinary-gate-and-up-projection) matches the ordinary
Mini step on the measured Spark profile and removes the selected weight gather.
The [grouped down projection](#matching-the-ordinary-grouped-down-projection) also matches. It
preserved a 27% median gain over ordinary but cost more than keeping XLA's fused down projection
with direct gate and up. Keep both direct variants opt-in because the numerical result depends on
the compiled program. Preparing the vocabulary once is an independent control.

| Mechanism                  | What it controls                               | Status here                |
|----------------------------|------------------------------------------------|----------------------------|
| XLA fusion                 | Compiler groups ordinary operations.           | Measured reference         |
| Command-buffer replay      | Host resubmits recorded device operations.     | Measured by region         |
| Bounded static workers     | Each worker processes a finite list of tasks.  | Measured for paged decode  |
| Dynamic device scheduling  | Workers claim independent tasks.              | CUDA experiment only       |
| Long-lived serving workers | Workers accept new requests across steps.      | Separate future protocol   |

A logical worker need not correspond to a reserved SM. This experiment requires neither simultaneous residency
nor cooperative launch. More general designs must prove progress for their actual launch and waiting rules.

## 2. What ran on the Spark

### Reproduction and numerical contract

Use the [comparison commands](crates/experimental/README.md#comparing-single-gpu-decode-regions) and the
[experiment](crates/experimental/src/kernels/megakernel.rs). The December 13, 2026 run used one NVIDIA GB10
(compute capability 12.1), driver 580.173.02, CUDA 13.4, `tileiras` 13.3.36, Rust 1.100.1 and release builds.
XLA was `81e0dbf11b269cffad51cfc546dab6f078249227` and Triton was `5155a9a3901a8243f36b6af3377d8260c6e8405a`.
The source snapshot overlays the kernel work on `f6af43d7390fbe698fd2b77c6c2ccfd1d9560af4` and excludes
concurrent participant-validation edits. Its 1,020-file SHA-256 manifest has digest
`d5a6a00a5d62a39916a96c62147076c534f69bb2cee89a4a3d6344f35c2328d4`.

The five inputs are queries, keys, values, a page table and split lengths. Each implementation returns only
the final BF16 array of shape `[1, 32, 128]`. The test uses eight KV heads, four queries per KV head, two
splits, two page slots per split and page sizes `S` of 16, 32 and 64 tokens. The four length pairs are
`[S + 3, 0]`, `[2S, S + 5]`, `[0, 0]` and `[0, S]`. They cover partial pages, empty splits, repeated physical
pages, changing lengths and NaNs in unused storage.

Preserve BF16 inputs and rounded weights, F32 dot accumulation, running maxima, normalizers and weighted sums.
Reset page state at each split. Carrying a previous split's maximum into the next page would change BF16 rounding.
Rescale each split's F32 contribution before combining. Mask logits and padded values and return zeros for an
empty row. More than two splits can change F32 addition order. The three-split host test does not establish
numerical equivalence for arbitrary reductions.

| Program      | Work distribution for one row                                 | Observed launches |
|--------------|---------------------------------------------------------------|-------------------|
| `xla`        | Batched array operations over both slots, with masked results | 7                 |
| `parallel`   | 16 split programs, then a merge with 32 programs              | 2                 |
| `sequential` | 8 programs visit both splits, then the same merge             | 2                 |
| `fused`      | 8 programs visit both splits and normalize locally            | 1                 |

The [ordinary XLA body](crates/experimental/src/kernels/attention_xla.rs) gathers both slots and masks dead
lanes. The explicit kernels skip dead pages. Compare the two split schedules to isolate work distribution.
Compare sequential with fused to study local merging, including changed code generation. At two splits the
three F32 intermediates occupy `32 × 2 × (128 + 2) × 4 = 33,280` bytes per row. Eliminating a write and read
removes 65 KiB of logical traffic. Cache behavior, spills and physical memory traffic require separate measurements.
The example defaults to the original guarded split loop. The measured split controls use bounded loops.

For each adapter and page size, the runner compiled each program once and reloaded it in a fresh session.
Before and after timing, the runner checked the result type, shape and all 4,096 values against the
[scalar oracle](crates/experimental/src/kernels/qualification.rs) and read back every input to detect mutation.
All 576 output checks across the two initial processes had zero maximum absolute error. The fixture permits
relative error up to 1/128 for nonzero BF16 results and requires exact zero otherwise. These are synthetic inputs.

### Timings and decision

Two fresh processes ran uncaptured with `XLA_FLAGS=--xla_gpu_enable_command_buffer=`. Each case used four
warmups and 64 paired rounds per program with balanced order, for 18,432 timed calls in total. The
[runner](crates/experimental/src/kernels/execution.rs) timed host dispatch, result allocation and the wait
for output readiness. Input upload and readback were outside the timer. Compile costs were separate. Across
the two runs, fused lowering took 175–227 ms on Triton, 340–547 ms on cuTile and 11–12 ms on Mosaic.
Subsequent XLA compilation took 4–5, 5–6 and 139–154 ms respectively. Cache state and autotuning affect startup.

The registered screen required at least 10% lower median latency than `parallel` on `[19, 0]` in both runs
on the same adapter and at most a 5% regression on `[32, 21]`. Both use 16-token pages. The table shows
percentage changes in synchronized host latency for `fused` relative to `parallel`. Negative values are faster.

| Adapter    | Short, run 1 | Short, run 2 | Busy, run 1 | Busy, run 2 | Initial screen      |
|------------|-------------:|-------------:|------------:|------------:|---------------------|
| Triton     |      −16.47% |      −10.13% |      +2.65% |     +15.67% | Missed busy bound   |
| cuTile     |      −15.67% |      −14.32% |      +3.26% |      −3.50% | Passed on medians   |
| Mosaic GPU |       −8.05% |       −5.34% |      −1.49% |      −5.31% | Missed short target |

For the short cuTile case, the medians in µs were 45.06 and 58.02 for XLA, 38.45 and 52.46 for parallel,
38.57 and 52.51 for sequential, and 32.42 and 44.94 for fused. Fused p95 was 34.11 and 46.88 µs. Busy
fused medians were 743.53 and 307.46 µs. Resampling the 16 paired four-round cycles 2,000 times gave
descriptive 95% intervals of [−23.34%, +22.67%] and [−44.83%, +19.25%] for the busy change. Both include
regressions beyond the limit. Two additional processes restricted to CPUs `5-9,15-19` saw short cuTile
changes of −16.77% and **+6.03%**. Keep these sensitivity checks separate from the original runs.

### Launch and resource evidence

An untimed Nsight Systems 2025.3.2 CUDA trace showed the launch counts above in all 72 invocations per
program. Group by the output and five input readbacks to exclude initialization and autotuning. No graph
launch appeared. A separate profiled run matched 9,216 timed calls to their kernel intervals by round and
execution order. The medians below measure the span from first kernel start to last kernel end in µs,
including gaps. Profiling can perturb submission. Compare within the trace and keep host timings separate.

| Adapter and lengths   | Page size | XLA   | Parallel | Sequential | Fused  |
|-----------------------|----------:|------:|---------:|-----------:|-------:|
| Triton, [19, 0]       |        16 | 39.31 |    14.38 |      14.21 |   3.30 |
| cuTile, [19, 0]       |        16 | 37.25 |    16.03 |      15.86 |   4.35 |
| cuTile, [32, 21]      |        16 | 37.15 |    14.21 |      14.18 |   7.07 |
| cuTile, [128, 69]     |        64 | 21.57 |    14.29 |      23.70 |  19.07 |
| Mosaic GPU, [32, 21]  |        16 | 40.78 |    31.14 |      56.22 |  56.42 |
| Mosaic GPU, [128, 69] |        64 | 40.80 |   133.78 |     261.84 | 262.61 |

For short cuTile, the parallel kernels themselves summed to a median 5.15 µs with a 10.90 µs median gap.
The fused kernel took 4.35 µs. For busy 64-token pages the parallel kernels summed to 12.26 µs and the
fused kernel took 19.07 µs. Much of the short-case opportunity lies between launches. Serializing two live
splits can cost more than the saved merge. The follow-up below measures the wait outside these spans.

The trace reported 184, 219 and 255 registers per thread for fused cuTile at increasing page sizes. Mosaic
reported 37,504, 39,056 and 42,160 bytes of static shared memory per block. The compiler's shared-memory
estimates were 43,808, 45,360 and 48,464 bytes, leaving just 688 bytes at the largest size under the
[Mosaic XLA limit](crates/ryft-mosaic/src/xla.rs) of 48 KiB. Keep tile-local temporaries in their narrowest
scope. Check emitted resource use as well as compiler admission before enlarging the region.

### Where the host time goes

The [timeline experiment](crates/experimental/README.md#timing-submission-and-completion) added a control
that doubles the query. All five programs return 8,192 bytes. Each of four fresh processes exercised the
three adapters on both lengths at page sizes 16 and 64, with ten warmup rounds and 60 measured rounds per
case. The 14,400 measured calls use resident inputs. Reversing the adapter order and restricting the process
to CPUs 5–9 and 15–19 changed latency. They did not establish a single cause for that variation.

These are pooled host times in µs, with equal weight for each case. The last column pairs fused and XLA
observations from the same round. Its 95% interval resamples ten-round blocks within each case 2,000 times.
This describes uncertainty within one process. Use the range across processes to assess reproducibility.

| Placement and order    | Double p50 | Fused p50 | Fused p95 | Fused wait p50 | Median paired difference vs XLA |
|------------------------|-----------:|----------:|----------:|---------------:|--------------------------------:|
| Default, forward       |     883.56 |    993.29 |  1,952.03 |         850.12 |        −13.90 [−16.04, 10.18] |
| Default, reverse       |     800.70 |    858.76 |  1,970.12 |         720.25 |          16.23 [−14.90, 45.55] |
| Restricted, forward    |     687.97 |    876.85 |  1,504.41 |         728.70 |         119.91 [99.55, 150.00] |
| Restricted, reverse    |     674.72 |    747.30 |  1,567.82 |         604.20 |           24.95 [−2.74, 41.58] |

The extra callback observer changes the measurement protocol. In a separate forward process Nsight Systems
matched 3,600 measured calls by readback boundaries, caller and launch sequence. Median fused latency was
823.23 µs. Between the last driver launch and the next allocation the submitting thread spent 662.10 µs
in observed waits, close to the 668.74 µs fence wait. That window can also include output release and
joining the callback observer. The doubling control spent 526.11 µs blocked for 0.86 µs of GPU activity. In the
unprofiled processes, the median fused interval from return of submission to the callback ranged from
506 to 652 µs. The median signed time from the callback to the caller waking ranged from 90 to 109 µs.
The caller sometimes won that race. A fence wait includes device work and notification latency.

| Program      | Allocations   | Allocation µs | Launch API µs | First launch to GPU µs | GPU active µs | GPU gaps µs |
|--------------|--------------:|--------------:|--------------:|-----------------------:|--------------:|------------:|
| XLA          |             2 |          8.21 |         40.62 |                  15.54 |          8.93 |       25.31 |
| Parallel     |             2 |          8.24 |         24.56 |                  15.55 |         11.81 |        2.75 |
| Sequential   |             2 |          8.19 |         24.22 |                  15.42 |         10.62 |        2.48 |
| Fused        |             1 |          2.24 |         20.83 |                  15.99 |         10.43 |        0.00 |
| Double       |             1 |          2.24 |         20.80 |                  16.09 |          0.86 |        0.00 |

These are medians of overlapping intervals. First launch to GPU includes driver work. The trace cannot
separate scheduler delay from the cost of the runtime's notifications. Sampling before the repeat processes
showed load averages of 1.40–1.77, GPU temperatures of 38–42 °C and GPU clocks of 208–2,489 MHz. These
snapshots describe initial conditions. We changed neither power policy nor clocks. These tests use the CUDA
asynchronous allocator. Mini uses BFC, so the isolated allocation cost does not transfer. Removing a small launch
changes only a fraction of the observed interval. Avoid synchronizing after each operation in the real step.
A separate monitored repeat after the completion changes observed P0 and 2,411–2,476 MHz. Across 3,600 more
calls, fused p50 was 740.52 µs, of which the fence wait had a median of 603.64 µs. This run is separate
from the four initial processes because monitoring adds host work.

### Incremental Inkling 2 Mini

The [decoder](crates/ryft-models/src/inkling2/decoder.rs) now exposes `decode_step` and
`decode_step_with_append`. The ordinary body uses Ryft operations throughout. Each row holds one document
with a signed 32-bit length, a dense cache and four convolution histories per layer visit. Repeated visits
share weights and have independent state. Paused, full and invalid rows keep their previous state and
return zero logits. Attention masks unused slots but still scores the fixed capacity. One-row Mini decode
gathers the eight selected experts in expert order. Larger batches and full sequences evaluate all experts.

The [benchmark](crates/ryft-experiments/README.md#profiling-a-resident-inkling-2-step) uses deterministic
teacher-forced text tokens, floating BF16 expert projections and F32 master weights for the other parameters.
It verifies the release file and loads one leaf at a time. This differs from packed NVFP4/MXFP8 execution.
The Mini checkpoint and tokenizer revision is `ed40e7da625f594fc9c4990f5f66be24873c22d7`.
Synthetic IDs bypass tokenization and sampling.
The device and compiler versions above apply, with PJRT API 0.120, disabled graph capture and a single rank.

The initial preflight budgeted 65,536 MiB for weights and two caches. This is an estimate. PJRT's allocator
limit was 91.27 GiB. The paired benchmark also budgets a third cache during validation. A 1 Hz monitor
terminates the workload if available host memory falls below 12 GiB. The exploratory
budget is 100 ms p95 for a single row and 250 ms for packed controls. Pursue specialization only with at
least 10% repeatable median step improvement, at most 5% p95 regression on controls, finite logits, matching
greedy tokens and matching state. These limits apply to resident model calls. They exclude import,
compilation, uploads, prefix construction, sampling, output transfer and serving queueing.

For one row at capacity eight, one prefix token and 48 layer visits, the ordinary step took **99.85 ms
p50 and 102.20 ms p95** across 16 calls. It missed the exploratory p95 target. Every call reused the same
immutable prefix without donation. Submission p50 was 58.00 ms and additional wait p50 was 41.85 ms.
Device work can overlap submission. With 16 samples the nearest-rank p95 is the maximum.
The warmup and last logits were identical. The greedy token matched full-sequence evaluation over 200,058
logits with maximum absolute error 0.08552 and RMS error 0.02008. Import took 295.49 s, compilation 26.72 s.
The weights used 55,359,178,752 bytes and each cache 3,489,796 bytes. PJRT reported a resident measurement
peak of 56,508,381,184 bytes. The monitor saw at least 41 GiB available throughout the run.

The [cuTile update](crates/ryft-experiments/src/inkling2_decode/mod.rs) is an explicit alternative for
`[batch, capacity, KV heads, head width]` dense BF16 keys and values. New vectors have one token. One
program owns both updates for a row and head, using its pre-step length and Boolean mask. XLA passes
contiguous arrays with the last dimension minor. The kernel requires only element alignment, has no
caller scratch and permits only the corresponding key and value aliases. It runs on the supplied stream
without capture. Select the ordinary body before staging for other numeric modes, transformations and
unsupported layouts. A pending or failed update cannot fall back by resubmitting the old donated handles.

#### Numerical gates

The earlier one-row baseline selected the new vector by broadcasting it over the entire cache. A traced
comparison with the released weights rejected cuTile because the two incremental paths first differed at
`visits[41].values`. The trace is useful for diagnosis only. It cannot support a speedup claim or identify
which calculation produced the first differing value. The ordinary one-row body now selects at token width
and performs a single contiguous dynamic update. The batched body retains the per-row mask. The paired benchmark
rebuilds the ordinary prefix independently, checks the cache bytes and compares all logits.

In the **final unprofiled Mini comparison**, the ordinary and cuTile steps produced identical cache bytes
and logits. cuTile ran first. The ordinary baseline used a contiguous update. Both started from empty
storage with the same weights, position and tokens. Each timed series reused its own prefix 16 times.

| Body             | Submission p50 | Wait p50 | Total p50 | Total p95 | Peak bytes in use |
|------------------|---------------:|---------:|----------:|----------:|------------------:|
| cuTile           |       59.54 ms | 43.06 ms | 102.50 ms | 104.08 ms |    56,508,406,016 |
| Ordinary         |       61.10 ms | 42.36 ms | 103.82 ms | 104.70 ms |    56,511,861,760 |

The 1.27% median advantage falls short of 10% and both p95s exceed 100 ms. The shift between ordinary
runs exceeds the measured advantage. The baseline changed between runs, so they cannot isolate process
variance. The final greedy choice again matched full-sequence evaluation, but the maximum absolute logit
error was 1.4223, RMS error 0.2380 and total variation 0.0511. This is larger than the first run's logit
discrepancy. Exact agreement between incremental implementations does not qualify either for serving.

The following BF16 controls used 16 resident calls per implementation in one process per row of the table.
The first three used an eight-layer test checkpoint. They include skew, a paused row during prefix construction,
common token prefixes and a full final slot. Identical tokens in dense state do not imply physical page sharing.
The last used the deterministic reduced model with 48 visits and the original one-row baseline. Timings are
nearest-rank p50/p95 in ms. The last two columns compare against the **full-sequence** reference.

| Batch × slots | Prefix lengths | Shared | Ordinary     | cuTile       | Greedy matches | Max TV |
|---------------|----------------|-------:|-------------:|-------------:|---------------:|-------:|
| 4 × 16        | 0, 1, 7, 15    |      0 | 4.760/5.394  | 2.870/2.963  |            3/4 | 0.290  |
| 4 × 64        | 4, 7, 31, 63   |      4 | 3.762/4.899  | 2.972/3.745  |            1/4 | 0.347  |
| 8 × 64        | All 63         |      3 | 3.395/4.416  | 2.897/3.203  |            4/8 | 0.383  |
| 1 × 16        | 3              |      0 | 12.244/13.073| 10.722/12.923|            0/1 | 0.301  |

Both incremental implementations agreed exactly on the state and logits in each control. Full-sequence
greedy disagreement and the maximum total variation distance at unit temperature rule out treating the
observed differences as harmless. The runs used fixed implementation order. Reversing order and repeating
would be necessary before adopting a winner even if all numerical checks passed.
Repeating the two 64-slot controls with ordinary F32 steps on the Spark restored all 12 greedy matches.
Maximum total variation fell to 0.00877 for four rows and 0.01891 for eight rows.

On CPU the reduced one-row case reproduced the greedy change. F32 gave maximum absolute error 0.0000613
and matched the greedy token. Disabling the YNN reduction fusion in a diagnostic BF16 process reduced
total variation from 0.30045 to 0.00305. Separate controls also showed differences between single-row and
batched projections. These tests isolate a sensitivity to reduction and contraction shapes on CPU. They
do not establish the cause of any GPU difference. The experiment leaves the backend settings unchanged.

#### Cost of the whole step

The rejected Mini trace bracketed each 16-call series with two 800,232-byte logits downloads. All launches
ran on one stream. The following intervals are nearest-rank p50s in ms. Summed driver time overlaps device
work. The gaps between kernels include copies and the inter-call interval includes the host benchmark loop.

| Body     | Launches | First start to last end | GPU kernels | Gaps  | Driver calls | Between calls |
|----------|---------:|------------------------:|------------:|------:|-------------:|--------------:|
| Ordinary |    3,079 |                  96.587 |      96.034 | 0.556 |       30.759 |         5.100 |
| cuTile   |    3,031 |                  97.217 |      96.569 | 0.644 |       34.756 |         5.223 |

The 48 custom appends together took 0.074 ms p50. Keeping the prefix immutable added 96 copies of
16,384 bytes each, or 1.5 MiB per step. Total copy time rose from 0.087 to 0.198 ms. Eliminating **all**
ordinary gaps would remove only about 0.6% of a 100 ms step with kernel times held fixed. Even removing the
whole inter-call interval would recover about 5% in this benchmark. CUDA graph capture is unsupported for the
custom launcher used here. [Stage 4](#warmed-contracts-and-replay) tests a separate graph owner and
command buffers around unsupported calls. Hardware counter profiling requires admin access on
this Spark. Nsight Systems measures launch gaps and explicit transfers, leaving DRAM traffic and warp stalls
unresolved.

The largest measured cost is **materializing the selected expert weights**. XLA's optimized HLO and launch
list for both implementations map `loop_gather_fusion_23` to a gather from `BF16[128, 2304, 2304]` by
eight sorted route IDs. The output is `BF16[8, 1, 2304, 2304]`, or 81 MiB of gate and up-projection weights
per visit. The trace matches the 82,944-block grid 48 times, for 3.797 GiB of logical outputs per token.
This gather alone averaged 31.76 ms per ordinary step. A second launch, `loop_slice_fusion`, slices and
converts the vocabulary projection from `F32[201024, 2304]` to `BF16[200058, 2304]`. It averaged 11.65 ms.
The projection itself runs separately. Actual savings depend on the cost of the replacement.

**Stage 3 hypothesis.** Compare the existing sorted gather followed by the shared projection against a projection
that reads selected expert rows directly, starting with the same one-token Mini profile. Preserve route IDs,
expert order, BF16 rounding and the independent ordinary body. Price any repacking, extra reads, synchronization
and loss of matrix multiplication throughput. A 10% step improvement requires saving about 10 ms net, or
roughly a third of the observed gather time if nothing else changes. As a smaller independent control, prepare
the vocabulary projection once per immutable weight generation and charge its storage and refresh costs. Do
not extend a megakernel across either boundary until the numerical and repeated timing gates pass.

### Projection boundaries

#### Routed experts

The [model](crates/ryft-models/src/experts.rs) passes sorted I32 indices to the projector for a one-row
step. The defaults gather with clipping and keep the same ordinary contractions.
Gradients follow the existing gather and dot rules. Training, full sequences and packed steps retain
the dense path. [Direct execution](crates/ryft-experiments/src/inkling2_decode/experts.rs) is an
explicit alternative for a single device and contiguous BF16 inputs. It has no transformation rule.
Keep the ordinary body for differentiation, other precisions and unsupported shapes.

The first implementation projected eight rows of a matrix selected by a runtime route in each block.
It accumulated 128 partial sums per row in F32 across successive tiles, reduced within each row and
rounded each output once to BF16. The revised [gate and up](#matching-the-ordinary-gate-and-up-projection)
and [down](#matching-the-ordinary-grouped-down-projection) reductions retain the same interface.
The shared projection uses one activation vector. The grouped projection uses one per selected slot.
The original activation, routing weights and final expert sum remain in the model. No host routing,
packing, input donation or waiting between blocks is required.

For Mini the eight selected gate and up matrices contain 81 MiB, and the down matrices 40.5 MiB per
visit. Over 48 visits that is 3.797 and 1.898 GiB respectively. The 384 route IDs occupy 1,536 bytes.
Each original direct projection had 2,304 blocks reading an ID and reusing the input tile across eight rows.
Logical size omits repeated reads, caching and transaction granularity. Removing the gather still
requires reading the selected weights. Hardware counters remain unavailable.

The [isolated benchmark](crates/ryft-experiments/src/inkling2_decode/benchmark.rs) uses two sorted
routes on the original stack layout. Both backends check each row against independent integer sums.
An initial wider fixture found that the ordinary small dot can round products before reduction.
Its first sum was 631, or 625 after BF16 product rounding, giving BF16 outputs 632 and 624
respectively. Keeping the product magnitude at most 240 makes both products and F32 partial sums
exact. The checkpoint comparison below retains the original weights and numerical gates.

| Mini projection | Ordinary GPU span | Direct GPU span | Ordinary temporary bytes | Direct temporary bytes |
|-----------------|------------------:|----------------:|-------------------------:|-----------------------:|
| Gate and up     |         988.64 µs |       390.21 µs |              118,489,344 |                      0 |
| Down            |         185.12 µs |       198.08 µs |                        0 |                      0 |

These are medians of 32 measured pairs in a separate Nsight Systems process. The ordinary gate and
up projection launches a gather and a contraction. The down projection already fuses the gather,
BF16 product and conversion to F32 into a single reduction. The direct gate and up kernel used 55
registers per thread and the direct down kernel used 56. Both used 76 bytes of static shared memory,
128 threads and no reported local memory. CUDA's occupancy model gives 75% for both. Native entry
points occupied 4,992 and 5,120 bytes.

In two unprofiled processes the ordinary shared call took 2.523 and 2.182 ms at the median. Direct
reads took 1.771 and 1.267 ms. The grouped control fell short of a repeatable 10% improvement
(0.228 and 0.638 ms ordinary versus 0.242 and 0.626 ms direct). Each process alternated call order
within pairs and balanced which call first read a new route. Both processes used the same fixture
order. Host submission, completion and process variance matter at these timescales.

#### Complete step

The [comparison](crates/ryft-experiments/README.md#comparing-projections) loads Mini once per process.
Each variant rebuilds its own prefix from zero. It warms up, reuses the prefix for 16 resident calls,
then compares the warmup and final logits and state. It checks every prefix and next-state byte against
the ordinary step. A cancellation trial drops the result only after the call completes. Prefix storage
must remain unchanged. Publication of the entire next state is the only commit point. A cancellation
can still incur the rest of a step. The benchmark neither interrupts work nor exposes partial results.

Two processes tested the original kernels on one row with one prefix token and capacity eight.
The table reports resident p50/p95 in ms, compilation in seconds and one post-submission cancellation drain in
ms per process. Read the paired values in forward then reverse process order. Both processes loaded
and verified the release independently (287 and 283 s). The minimum available memory was 30.8 GiB.
No GPU profiling overlapped these resident comparisons. The first process dumped optimized programs
during compilation. Only that process ran the full-sequence reference.

| Projection          | Forward p50/p95 | Reverse p50/p95 | Compile      | Cancel drain | State vs ordinary |
|---------------------|----------------:|----------------:|-------------:|-------------:|-------------------|
| Ordinary            |   100.30/102.69 |   101.05/102.59 |  33.40/35.24 |  42.07/42.15 | Reference         |
| Direct gate and up  |     71.06/71.99 |     71.28/72.17 |  37.35/37.45 |  31.41/32.42 | 278 leaves differ |
| Direct through down |     70.54/72.14 |     70.88/72.21 |  44.21/46.25 |  31.39/32.12 | 283 leaves differ |
| Prepared vocabulary |     87.87/89.52 |     88.19/91.49 |  34.42/32.07 |  31.46/28.30 | Identical         |

For the original direct gate and up, one byte already differed in the first visit's expert history in the first
prefix. The final step had maximum absolute logit error 1.5144 against ordinary. Both direct variants
retained the greedy token in both processes. The speedups fail the state gate. In the 48-visit reduced
model, replacing both projections also changed the greedy choice. The optimized Mini programs contained
48 and 96 direct calls respectively and no gate and up gather launch. The grouped version also removed
the BF16 product rounding in all 48 grouped contractions. These observations do not identify the
exact source of each error.

The independent vocabulary control keeps the F32 master and produces a contiguous BF16 matrix for
the 200,058 usable rows once per immutable generation. Replacing the decoder requires another preparation.
This costs 921,867,264 extra bytes of persistent storage. The optimized temporary allocation fell from
922,087,608 to 119,017,656 bytes. The original gate and up gather remains. Both representations are
resident throughout the comparison, so the measured peak difference alone overstates the saving
against a process that only loads ordinary weights. The prepared series peaked at 56,627,178,496 bytes
and ordinary at 57,430,248,448 bytes in both processes.

Preparing the matrix took 14.44 and 14.29 ms after 42.69 and 31.35 ms of compilation. The measured
savings would cover preparation in two calls, or four to five calls including its compilation, assuming
no extra step compilation. The median gain was **12.4% and 12.7%**. Both prepared series met
100 ms p95 and exactly matched ordinary logits and state. The first process's ordinary and prepared
logits had 0.1284 maximum absolute error and 0.0052 total variation against full-sequence evaluation,
with matching greedy tokens. Sixteen samples put p95 at the maximum. Two runs on one prefix cannot
establish a serving latency distribution or general numerical agreement.

#### Packed controls

Six separate, unprofiled processes measured the small 12-visit checkpoint with dense routing. Each
cell shows ordinary and prepared p95 in ms. Reversing the order changes which program runs first.

| Rows × slots | Prefix lengths | Shared | Forward p95 | Reverse p95 | Full-sequence greedy matches |
|--------------|----------------|-------:|------------:|------------:|-----------------------------:|
| 4 × 16       | 0, 1, 7, 15    |      0 |   3.46/5.07 |   4.75/4.54 |                          3/4 |
| 4 × 64       | 4, 7, 31, 63   |      4 |   4.69/4.24 |   5.18/4.59 |                          1/4 |
| 8 × 64       | All 63         |      3 |   4.82/5.06 |   5.15/4.72 |                          4/8 |

All six prepared series matched ordinary logits and state and finished within 250 ms p95. In forward
order, the first and third profiles regressed by 46.5% and 5.1% respectively. Neither regression
repeated in reverse order. This fails the 5% limit without establishing a stable slowdown. Keep the
prepared matrix as a **single-row candidate**. A profile-specific comparison needs longer series on
representative contexts and a separate check of incremental versus full-sequence quality.

The empty-prefix, three-token and 127-token controls also matched ordinary with prepared weights.
The original direct projections changed the returned state in each. In a separate three-token trace, ordinary
and prepared each launched 510 kernels and copied 6,352 bytes device to device per step. Direct gate
and up launched 518 kernels, including 12 custom calls. Direct through down launched 542, including 24
custom calls. No host transfer occurred in those intervals.

#### Matching the ordinary gate and up projection

The ordinary one-row BF16 step is the reference. The
[focused comparison](crates/ryft-experiments/README.md#comparing-projections) uses `--compare-gate-up`
in place of `--compare-projections`. It leaves the grouped down projection and vocabulary unchanged.
Every logit bit, prefix and returned cache byte must match. It also checks
repeatability, finite state, lengths, greedy choice and prefix preservation after cancellation.

On this Spark, XLA selected cuBLASLt algorithm 13 with custom option 75 for each of Mini's 48
gate and up products. Each multiplies a BF16 matrix with 18,432 rows and 2,304 columns by a single
vector. To distinguish different addition orders, put +2³⁰ and −2³⁰ in two columns and a unit in
a third. In F32 the unit survives when the large terms cancel first.
Moving the unit across the row for 252 pairs of columns identified a compatible order. Each of
32 partial sums accumulates every 32nd product in increasing column order. Pair partials at distances
16, 8, 4, 2 and 1, then convert to BF16. Each two-element reduction fixes one addition.

For the tiny and reduced profiles XLA fused the multiply and reduction. It rounded individual
products to BF16, then accumulated groups of two or four adjacent products from left to right in
F32. Copying just the product precision matched a reduced decode step but failed 437 cancellation
rows in an earlier probe. The [kernel](crates/ryft-experiments/src/inkling2_decode/experts.rs)
specializes on the number of selected experts, output rows and input columns. This comparison kept
the ordinary grouped projection.

On Mini, four rows per block and four consecutive loads per iteration preserved the addition order
and improved on the first exact kernel. A separate Nsight Systems run measured **379.66 µs** for
the direct kernel against **1,020.61 µs** for the gather through the ordinary product, using the median
of 32 alternating pairs. The direct kernel used 4,608 blocks of 128 threads, 36 registers per thread,
no shared or local memory and zero executable temporary bytes. The ordinary executable needed
118,489,344 temporary bytes. The reduced projection took 2.42 µs direct versus 1.17 µs ordinary.

The isolated unprofiled run, the trace and a separate resource run each matched all 36,864 Mini
and 2,048 reduced BF16 outputs across two runtime route sets. Half the rows test cancellation and
half use dense products with mixed signs and exponents. One earlier run overlapping other GPU work
differed on 5,344 Mini cancellation rows and zero dense rows. That run lacked an algorithm dump.
Of the eight cuBLASLt candidates tested separately, algorithm 21 with tile 11 reproduced the count
and first differing row. A different choice of ordinary algorithm can therefore invalidate a match.
Capturing and replaying the isolated XLA autotuning result preserved algorithm 13, option 75 and
passed the strict check in a fresh process.

The tiny model matched every logit and state byte for prefix lengths 0, 3 and 127. The reduced
48-visit model also matched at length 1. These controls ran during checkpoint import. Use the
isolated projection timings for the small shapes and the separate resident series for Mini.

The tuned Mini comparison used two fresh processes, one prefix token, capacity eight and 16 resident
calls per variant. Each built its own prefix and checked all 200,058 F32 logits against the ordinary
step. Neither run prepared the vocabulary or ran the separate full-sequence diagnostic. Both optimized
programs replaced all 48 gate and up gathers with 48 direct calls. No other GPU experiment overlapped
the resident measurements.

| First variant | Ordinary p50/p95 (ms) | Direct p50/p95 (ms) | Median gain | Differing logits | Differing cache bytes |
|---------------|----------------------:|--------------------:|------------:|-----------------:|----------------------:|
| Ordinary      |         100.32/102.87 |         71.18/73.51 |      29.05% |                0 |                     0 |
| Direct        |         100.71/103.37 |         71.49/73.05 |      29.01% |                0 |                     0 |

Both runs passed the 10% median and 100 ms p95 screens. The greedy token matched and cancellation
preserved the prefix. The direct step took 40.30 and 38.09 s to compile versus 29.87 and 34.05 s
for ordinary. These resident timings exclude compilation. The agreement applies to the measured
checkpoint, input and compiled algorithms. Repeat the checks before reusing the profile elsewhere.

#### Matching the ordinary grouped down projection

Use [`--compare-down`](crates/ryft-experiments/README.md#comparing-projections) to run three variants.
`ordinary` supplies the reference bits. `direct_shared` replaces only gate and up. `direct_grouped`
also replaces down. Comparing the last two isolates the effect of the down kernel. All three keep
the original vocabulary and use one activation vector per selected slot for down.

XLA fused the grouped gather, BF16 multiply and F32 reduction on the Spark. Rounding each product to
BF16 is necessary. The order of the F32 additions matters too. Moving a unit past two cancelling
terms identified the following order for all 301 pairs of columns tested on Mini.

1. Assign four adjacent products to each of 96 partial sums. Add them from left to right, then
   continue the same sum 384 and 768 columns later. This covers all 1,152 columns.
2. Reduce three groups of 32 partial sums independently. Pair lanes at distances 16, 8, 4, 2 and 1.
3. Add the first and third group totals, then the second. Return the F32 sum to XLA.

The tiny and reduced profiles need one group. Tiny assigns one product per lane and reduced assigns
four, with the unused lanes zeroed. The same probe matched 119 and 126 pairs respectively.
These groups describe the addition order. cuTile chooses the physical thread layout.

As a negative control, the original Mini reduction differed from the ordinary result on 8,366 of
18,432 cancellation rows and 5,838 of 18,432 dense rows. The revised reduction matched at one,
two, four and eight rows per block. In a preliminary trace their median GPU durations were 184.48,
181.60, 216.56 and 184.80 µs. Compiling two rows cost 3.72 s versus 0.41 s for one row.
At 48 call sites, the two-row step took 221 s just to compile and reached the run limit before
validation finished. Use one row per block for Mini down.

The first version rounded the final sum to BF16 inside the kernel. It passed the isolated BF16
tests but changed all 500 logits and 283 state leaves in the reduced step. The standalone projection
returns BF16. In the decoder, the next operation converts back to F32 for the sum over experts.
The optimized ordinary Mini program removed this round trip at all 48 sites.

Widening without summing produced a third behavior. XLA kept the rounding on the ordinary path
but discarded it when the direct projection already returned token-first data. This changed 986
reduced and 18,395 Mini outputs even though the step matched. The
[kernel](crates/ryft-experiments/src/inkling2_decode/experts.rs) now stores the F32 sums in
`[expert, token, row]` order. XLA sees the same BF16 conversion followed by a singleton transpose
as in the ordinary grouped dot. It can keep or remove the rounding for the same consumers.

The unprofiled test, the trace and a separate resource run each matched **38,912 BF16 results**,
**38,912 widened F32 results** and **4,864 F32 sums** across two routes on reduced and Mini.
The integer controls and the gate and up rounding checks also passed. The latter used cuBLASLt
algorithm 13, custom option 75.

For standalone Mini down the median GPU interval across 32 alternating pairs was 178.32 µs ordinary
and 187.98 µs direct, including a separate conversion to BF16. The direct kernel used 18,432 blocks
of 128 threads, 45 registers per thread, 140 bytes of shared memory and no local memory. The CUDA
occupancy estimate was 83.3%. The standalone direct executable used 73,728 temporary bytes for the
F32 sums versus zero ordinary. The reduced comparison took 1.02 µs ordinary and 11.55 µs direct,
including the gap between the kernel and the conversion.

Tiny matched the ordinary step at prefix lengths 0, 3 and 127. The 48-visit reduced model matched at
length 1. These comparisons overlapped checkpoint import. Use them only for correctness.

The pinned Mini checkpoint ran in two fresh processes with opposite execution orders, one prefix
token, capacity eight and 16 resident calls per variant. Each built its own prefix. Neither prepared
the vocabulary or ran the separate full-sequence diagnostic. No other benchmark overlapped the
resident timings. The table gives p50/p95 in ms, compilation in seconds and one cancellation drain
in ms per process. Forward runs ordinary first and reverse runs direct through down first.

| Projection          | Forward p50/p95 | Reverse p50/p95 | Compile     | Cancel drain |
|---------------------|----------------:|----------------:|------------:|-------------:|
| Ordinary            |   100.81/103.11 |   101.37/103.15 | 33.03/34.63 |  42.94/41.36 |
| Direct gate and up  |     71.83/73.28 |     70.95/72.81 | 36.46/38.62 |  31.40/31.69 |
| Direct through down |     73.01/74.48 |     73.69/74.60 | 53.38/55.12 |  34.24/34.27 |

Both direct variants matched all **200,058 F32 logits**, the greedy choice and every prefix and
returned state byte. Cancellation preserved the prefix. The ordinary programs each used algorithm 13,
option 75 for all 48 gate and up products. The combined programs each had 96 direct calls, including
48 F32 down results. Recheck exactness if the selected algorithms or precision policy change.

Direct through down reduced median latency by **27.57% and 27.30%** against ordinary. It passed the
10% median and 100 ms p95 screens in both orders. Relative to direct gate and up alone, adding direct
down **increased** the median by 1.65% and 3.86% and added about 17 s of compilation. The gains
come from replacing gate and up. Keep XLA's fused down projection for this profile.

#### Paged attention and output projection

The [comparison](crates/experimental/README.md#projecting-the-attention-output) keeps the output weight
resident in the model's `[hidden, context]` orientation. The ordinary implementation and three smaller
attention programs leave the dot to XLA. In the one-row fused control XLA emitted `input_reduce_fusion`.
Multi-row controls used GEMM fusions. The [extended kernel](crates/ryft/examples/paged_decode/kernels.rs)
computes the context again for each 16-column output tile. It rounds the context to BF16 before
projecting each of the four query heads. A second launch combines the F32 partials across KV groups
and rounds the output to BF16. No block waits for another block. Splitting the weight reads by head
reduced Mosaic's estimated shared memory from 88,704–93,360 to 32,544–37,200 bytes per block.

This is a paged proxy. Mini has three queries per KV head, relative scores, a sink and output gating.
Six groups match its 3,072 context channels. Eight match its KV head count. Neither represents the
entire Mini calculation. Independent host calculations check the F32 partials and the BF16 output.
GPU comparisons check the final result before and after each series with the attention tolerance
(exact zero, otherwise 1/128 relative) and verify the inputs byte for byte.

The Spark trace covered five shapes, five length and page patterns and three adapters. Each of the
75 series ran five implementations for 40 measured rounds after warmup. Compared with the best smaller
alternative in each series, the projected version used more active GPU time in **75 of 75** cases.
The median ratio was 8.42×. Only four GPU spans improved and none improved by 10%. No explicit transfers
occurred in the resident loops. In two unprofiled processes, reversing adapter, shape, pattern and
call order, the median ratios of host p50 were 1.44× and 1.44×. One case improved by 10% in the first
process and none in the second.

For one row, eight groups, two splits, two pages per split, 16 tokens per page and 61 live tokens,
the cuTile fused control plus XLA dot spanned 17.95 µs at the median. The projected variant took
153.36 µs. Both launched twice. At hidden width 2,304, the former assigns eight blocks to attention.
The latter assigns 1,152 blocks to attention and projection, repeating page and length reads 144 times
and writing 73,728 bytes of partials. The merge reads those partials in 144 blocks. Both read the
18 MiB weight logically once for this row. The projected first launch used 211 registers per thread
and 9,388 bytes of static shared memory, up from 184 and 5,292. Both allow two 128-thread blocks per
SM under CUDA's default occupancy model. The cuTile entry code grew from 31,616 bytes to 48,000 plus
1,152 for the merge. In the traced process, staging, lowering and compilation together took 368 ms for
the smaller control and 535 ms for the projected version. This excludes session setup, binding admission,
weight preparation and upload. Preserve the smaller boundary.

### Stateful paged attention and completion

The [paged experiment](crates/experimental/README.md#appending-and-reading-a-paged-cache) exercises
the physical cache contract separately from dense Mini. It uses two rows, eight KV heads, four physical
pages of 16 BF16 tokens and width 128, with one read-only prefix page. The two `[8, 4, 16, 128]` arrays
use head-major layout. An append owns a complete page per head and writes at most one token. The following
attention consumes both replacements on the same stream. Nsight confirmed this order for all 21 append and
attention pairs, including the calls submitted concurrently. The four-step comparison covers a page boundary,
a paused row and a new request reusing a retired tail. Each restored executable checks every cache byte
and compares attention against a scalar calculation. Both ordinary XLA and the three kernel adapters passed.

With sole ownership, both device addresses survived every donation. Retaining both input handles at step
one moved both outputs and preserved the inputs. Across the six executable runs the trace recorded exactly
12 device-to-device transfers of 131,072 bytes, consistent with one copied pair per retained step. Compiled
input, output and alias bytes were 286,800, 278,552 and 262,144. Device temporary storage was 306,272 bytes
for ordinary XLA and 16 bytes for the kernel path. The allocator's cumulative high water mark included
compilation (302,139,904 bytes). Bytes in use returned to zero after cancellation and concurrent calls.

The [lease tests](crates/experimental/src/kernels/leases.rs) require a matching generation, exclude
overlapping writers and permit shared reads. A failed or unwound submission quarantines uncertain pages.
Cancellation drains the submitted call and suppresses publication. When it discards the only replacements,
the entire donated pool retires. Concurrent calls use independent physical allocations. The experiment
does not grant simultaneous writers to disjoint pages of one donated PJRT buffer.

[PJRT submission](crates/ryft-pjrt/src/programs.rs) distinguishes rejection from an accepted execution
whose output handles could not be converted. [XLA](crates/ryft-xla/src/execution.rs) preserves joined
completion for post-submission failures with and without external references. Interfaces that cannot
return a pending error drain before returning it. Await the execution when retiring external leases.
An unresolved producer can delay that wait indefinitely. A timeout never establishes safe reuse.

### Flat workers and resource use

The [worker comparison](crates/experimental/README.md#sweeping-static-workers-and-page-schedules) uses
`task = worker + workers * step`. On a specialized grid the low digit varies over the parallel workers
and the high digit over sequential steps. A [checked proof](crates/ryft-kernels/src/mappings.rs) requires
each varying coordinate exactly once and each successive stride to equal the span of the preceding digits.
The maximal point bounds all accesses. [Initialization](crates/ryft-kernels/src/initialization.rs) still
checks full output coverage and masking. Unknown strides, omitted digits, holes and collisions get no
such exemption from enumeration. Triton uses the same proof when deciding where values can stay local.

With 320,017 elements, 32-element blocks and 128 workers, the grid covers 10,112 program points in 79 steps.
Only 17 lanes of task 10,000 are live and the final 111 tasks are entirely masked. The staging test
round-trips the symbolic definition, specializes it and verifies it with zero enumeration budget.
Triton, cuTile and Mosaic each ran a direct launch and three worker counts for each of three input
geometries, plus two buffering controls. The controls change the relative order of the first store and
the second load on independent streams. Triton rejects the generic buffering hint. The other two
adapters ignore it. Changing source order alone does not guarantee a different native instruction order.
With 128 workers and 128-element tiles, loading both streams first changed median host time by −8.5%
and +1.2% on Triton, −2.6% and −1.2% on cuTile and −8.4% and +7.3% on Mosaic across two runs.

[Mosaic](crates/ryft-mosaic/src/kernels/gpu/lowering/mod.rs) now borrows region inputs and snapshots an
old array only when the body forwards it to another carry position. It preserves swaps, snapshots
a repeated source once and synchronizes all readers of the predicate before storage reuse, even on a
false exit. The table compares the same eight-group, two-split definitions before and after lowering
changes. Counts are static MLIR sites. Bytes include alignment in the compiler's admission estimate.

| Program | Shared bytes at 16 tokens | At 32 tokens | At 64 tokens | Barriers | Loads | Stores |
|---------|--------------------------:|-------------:|-------------:|---------:|------:|-------:|
| Guarded | 32,336 → 19,664 | 33,888 → 21,216 | 36,992 → 24,320 | 85 → 74 | 99 → 87 | 85 → 73 |
| Bounded | 23,872 → 17,536 | 25,424 → 19,088 | 28,528 → 22,192 | 76 → 65 | 90 → 78 | 76 → 64 |
| Fused   | 43,808 → 31,200 | 45,360 → 32,752 | 48,464 → 35,856 | 116 → 98 | 139 → 119 | 116 → 96 |

This leaves 13,296 bytes below Mosaic's 48 KiB limit at 64 tokens. Test both sides of the limit and
respect target-specific accounting. The Triton native test compiles a matrix product with the exact
dynamic shared memory budget and rejects one byte less. cuTile bounds tile and source sizes and has
no user-controlled dynamic scratch budget.

For the skewed three-row, two-group case with four single-page splits of 64 tokens, a separate CUDA
profiler run recorded the loaded ELF modules. The table combines native allocations from the trace with
the entry point's text section size. Blocks per SM are theoretical limits from the CUDA occupancy model
at the default carveout. They exclude grid size and scheduling. Only six fused blocks launch in this case.

| Fused configuration | Threads | Registers per thread | Shared bytes | Blocks per SM | Text bytes |
|---------------------|--------:|---------------------:|-------------:|--------------:|-----------:|
| Triton, four warps | 128 | 254 | 18,432 | 2 | 27,520 |
| Triton, eight warps | 256 | 250 | 18,432 | 1 | 17,280 |
| cuTile, level three | 128 | 255 | 17,996 | 2 | 64,896 |
| Mosaic, one warp | 32 | 114 | 35,856 | 2 | 36,224 |
| Mosaic, two warps | 64 | 115 | 35,856 | 2 | 37,376 |

Disassembly of 343 loaded modules found local load and store instructions in nine cuTile modules for
the 64-token case. The other cases had none. Nsight reported zero local bytes per thread throughout.
Count static instruction sites separately from executed instructions, spill bytes and memory traffic.
The fused cuTile entry had 60 `LDL` and 60 `STL` sites. The sequential control had 131 of each, 73,292
shared bytes and 235,392 text bytes. Reducing the optimization level to two left the fused counts unchanged.

In a separate cuTile build for this shape, replace the alternate optimization level with
[`with_worker_warps(Some(8))`](crates/ryft-cuda/src/kernels/cutile/mod.rs), keeping level three.
The fused block grew from 128 to 256 threads. Registers fell from 255 to 228, shared bytes rose from
17,996 to 31,884 and theoretical capacity fell from two blocks to one per SM with the same number of
resident warps. Text shrank from 64,896 to 42,368 bytes. The fused, bounded and guarded variants had
no remaining `LDL` or `STL` sites. For the skewed fused case, median GPU time fell from 19.25 to
13.68 µs in the trace. Host medians in two unprofiled processes improved by only 0.8% and 5.7%.
The second p95 regressed by 6.1%. Keep the existing example policy.

### Static attention sweep

The [sweep](crates/experimental/src/kernels/sweep.rs) ran on the same GB10 with command buffers disabled,
using the source tree at `f51e460e6` plus local changes. The 1,029-file build manifest has SHA-256 digest
`015c86f5e8aa2905f2acfbbbcf015d38c822eaa9472ee20fcdbec42c71d02db6`. The seven shapes cover one to
eight rows, one to eight KV heads, two to four physical splits, one to four slots per split and page
sizes of 16, 32 and 64. The single-split control visits the same tokens but resets the running maximum
less often. Its BF16 rounding reference is separate. Exclude it from decisions requiring the original
split semantics.

[Inputs](crates/experimental/src/kernels/workloads.rs) include empty and full tables, shared prefixes,
permuted physical pages, partial tails, NaNs in unused storage, rising maxima and logits near BF16
weight rounding boundaries. Each program returns only the normalized BF16 output. The scalar reference
requires exact zeros and allows 1/128 relative error elsewhere. Read back and check all five inputs and
the output outside each series of resident calls. Reload each program before measurement.

Each of two independent processes measured 45,920 calls across 105 series and 1,260 combinations of
workload and variant. The second reversed adapter, shape, pattern and within-round order. Each program ran
in every position in a balanced cycle. Triton used four or eight warps and one, two or three pipeline stages.
cuTile used optimization levels two and three. Mosaic used 32 or 64 threads per block. Both processes saw
exact agreement in 2,358 of 2,520 checks. The other 162 checks had a maximum absolute error of 0.0078125.
All zeros matched exactly. The host also checked the F32 intermediates for the split kernels.

For each case, select the fastest guarded or bounded implementation and the fastest fused implementation
by median in the forward run. Freeze those choices and compare them again in the reverse run. Only one
case cleared 10% lower median latency in both processes. At four rows, three groups, three splits and
three 32-token slots on skewed inputs, cuTile fusion beat guarded level two by 17.5% and 26.7%. The first
process had a 17.2% p95 regression. The second improved the median over ordinary XLA by only 5.9%.
No candidate cleared the complete screen. These are exploratory comparisons. Even an isolated win would
need confirmation on a separate workload using only information available at dispatch.

A separate Nsight Systems process matched 167,760 launches including warmups. The 45,920 measured
calls accounted for 99,680 launches. No copy appeared inside a measurement window. The table reports
median spans in µs from first kernel start to last completion, including gaps, on skewed inputs.
Each shape lists rows, KV groups, splits, slots per split and tokens per page. The last two columns
use the best measured span among the guarded or bounded schedules and among the fused schedules.
These are descriptive minima. The host screen above freezes its first-process choices.

| Adapter | Shape | XLA | Single | Guarded | Bounded | Sequential | Fused | Best split | Best fused |
|---------|-------|----:|-------:|--------:|--------:|-----------:|------:|-----------:|-----------:|
| Triton | 1 × 8 × 2 × 2 × 16 | 46.72 | 4.67 | 14.96 | 14.80 | 14.62 | 4.86 | 14.77 | 4.86 |
| Triton | 4 × 8 × 4 × 4 × 32 | 64.30 | 21.76 | 13.17 | 14.30 | 24.03 | 20.24 | 13.17 | 20.19 |
| cuTile | 1 × 8 × 2 × 2 × 16 | 45.46 | 6.85 | 16.37 | 16.00 | 15.95 | 7.14 | 16.00 | 7.14 |
| cuTile | 4 × 8 × 4 × 4 × 32 | 71.65 | 28.29 | 17.97 | 17.62 | 41.12 | 28.48 | 17.34 | 28.48 |
| Mosaic | 1 × 8 × 2 × 2 × 16 | 61.18 | 50.35 | 30.50 | 28.80 | 52.83 | 52.06 | 19.12 | 31.54 |
| Mosaic | 4 × 8 × 4 × 4 × 32 | 72.64 | 503.52 | 139.41 | 137.98 | 514.13 | 510.77 | 93.55 | 280.59 |

With two short splits on Triton and cuTile, removing the merge saves more than serial execution costs.
With four busy splits, lost parallelism dominates. On the larger Mosaic case even the best split
schedule trails ordinary XLA. A shorter device span alone cannot establish a benefit at the host.

The trace labeled the last of nine ordinary XLA launches `ryft_kernel` during the one-row, eight-group,
four-split cuTile series at 32 tokens per page. The other two adapters matched the complete ordered
sequence of launch geometries and allocations and reported `fusion_87`. An isolated cuTile trace also
reported `fusion_87` at that position for all five patterns, with the same 32 blocks, 64 threads,
72 registers and 1,024 dynamic shared bytes. Some earlier matrix products changed configuration between
processes. Keep the original label and the warning. All explicit entry names and grids matched.

Two additional runs repeated the original 16-token screen against the default bounded parallel control.
On `[19, 0]`, fused median changes were −2.9% and −3.2% on Triton, +15.0% and −3.6% on cuTile and
−5.9% and +19.6% on Mosaic. On `[32, 21]`, they were −3.7% and −11.0%, −21.8% and −1.8%, and −4.8%
and +8.9% respectively. All twelve descriptive 95% intervals from 2,000 resamples of paired four-round
cycles included zero. Preserve explicit selection and the ordinary fallback.

### Independent task scheduling

The [bounded queue](crates/experimental/tools/megakernel_queue.cu) is a standalone CUDA 13.0 experiment
on the GB10. It isolates scheduling from compiler differences. Each task owns a contiguous token range
and 128 output channels. One block of 128 threads computes a weighted BF16 value reduction with F32
accumulation. The inputs use exact dyadic weights and small integers, so every output can be compared
exactly with the host. This models the value reduction in attention. It omits score computation, page
indirection and the rest of the decode step.

Compare five assignments with identical payloads. Launch one block per task, cycle through tasks by
worker, assign descending lengths round-robin with stable ties, distribute two-task chunks cyclically,
or take tickets. The ticket is a relaxed device-scope fetch-add by lane zero on a private global U32.
A full block reads the returned index after a barrier and joins before scratch reuse. The last claim of
each block is out of range. For N tasks and W blocks there are exactly N + W fetch-adds, including W
terminal claims. Each valid claim removes one task and each terminal claim removes one worker. No block
waits for another to become resident.

Inputs are immutable before launch and only the host consumes the results, after successful completion.
The [deterministic model](crates/experimental/src/kernels/queue.rs) enumerated 23,358 interleavings.
It checks descriptor capacity, counter wraparound, divergent participation, missed and duplicate writes,
stale generations, failed completion and premature reuse. The device audit checks owners, visit counts,
terminal counters and exact output. Repeated plain launches start with poisoned output. The smoke suite
passed Compute Sanitizer memory, synchronization and shared-memory race checks, including empty work
and oversubscription.

Two processes reversed the order of policies within cases. Each rotated schedules for ten warmup and 50
measured rounds. CUDA events bracket batches of eight launches including reset, block synchronization
and any submission gaps. Compare resident static plans and report sorting plus upload separately.
An instrumented launch measures work distribution outside the timer. It adds a visit counter that can
change ownership. Claim counts measure logical operations. Physical traffic and stall counters remain
unavailable. All five plain kernels used 40 registers per thread and admitted 12 blocks per SM. The queue
adds four shared bytes per block. A grid of 768 blocks exceeds the 576-block residency bound.

Median µs per invocation at 192 workers are shown as forward / reverse. Direct launches always use
one block per task. The skewed layout interleaves long, short and empty splits. The clustered layout
places the same work in decreasing order. The full case assigns four pages to every task.

| Workload | Direct | Cyclic | Bucketed | Pairs | Queue |
|----------|-------:|-------:|---------:|------:|------:|
| 256 full | 6.18 / 6.27 | 6.29 / 6.28 | 6.18 / 6.28 | 6.28 / 6.28 | 7.97 / 8.22 |
| 256 skewed | 26.59 / 26.74 | 28.81 / 28.80 | 16.26 / 16.26 | 16.52 / 16.52 | 17.04 / 17.16 |
| 4,097 skewed | 286.08 / 303.60 | 689.80 / 699.39 | 307.31 / 317.30 | 413.30 / 421.87 | 297.61 / 312.06 |
| 4,097 clustered | 283.90 / 290.66 | 307.07 / 326.52 | 306.44 / 325.22 | 322.23 / 336.94 | 301.94 / 319.10 |

In the 4,097-task skewed audit, cyclic assignment left 96 workers without live tokens. The busiest
processed 11,264 of the 282,624 tokens. Bucketing reduced the maximum to 1,640 and the queue to 1,692,
with zero idle workers in each. Bucketing cost 42–44 µs to prepare and upload 16,388 bytes of indices.
The queue used 4,289 fetch-adds, including 192 terminal claims. The direct launch still finished sooner.
For 256 skewed tasks, even two-task chunks beat the queue without sorting or extra metadata.

Across 19 cases at 48, 192 and 768 workers, the queue never improved on the best resident static
control by even 1% in both processes. The comparison included 17 tasks on 768 blocks and a separate
empty-work correctness check. Retain direct and static assignments. This result applies to this payload
and hardware. A different region would need its own comparison.

### Warmed contracts and replay

A portable [`#[kernel]`](crates/ryft-macros/src/lib.rs) can trace once and bind multiple sets of values
with `name::specialize` and `binder.bind`. Each binding owns a separate result checker. This amortizes
tracing while leaving verification, compilation and the choice of program explicit. The
[`KernelCatalog`](crates/ryft-kernels/src/contracts.rs) holds already warmed implementations of a
verified kernel or a multi-kernel region. Static identity includes the computation, reference version,
aliases, placed input and output types, execution environment and numerical policy. Bind occupancy, scratch and p95
limits, membership changes, graph permissions and weight generation separately. A graph request must
match the published mode exactly, including for fallback. An implementation that requires fixed
addresses must check them again at launch.

The Spark trials used one GB10, driver 580.173.02, CUDA 13 and Nsight Systems 2025.3.2.
The frozen source manifest has SHA-256
`24781bfccb1af3f25784f5340d11dbbbcd8da2900918d2ee5ced01b646f2ed73`.
[Reproduction instructions](crates/experimental/README.md#selecting-warmed-kernels-under-changing-load)
cover both the timed and profiled processes. These tests qualify kernel contracts independently of any
model. Mini provides a separate check on how a faster region affects a full decoder step.

#### Changing assignments

The [traffic fixture](crates/experimental/src/kernels/traffic.rs) compiles and reloads two executables
once per adapter. Both weight the queries, append to two BF16 pools and read the updated values.
One uses ordinary XLA and the other uses two explicit kernels. Each publishes a measured startup cost,
scratch usage and nine warm completion samples. Both admit one or two active rows in the same physical
shape. A third policy reserves the pair for full batches with stable membership. It chose the pair on
nine calls and ordinary XLA on the other 30. A validation pass checks the whole cache including untouched
bytes, the original inputs and every attention output against a scalar oracle. The measured pass checks
the resulting streams and final pools. All variants use private replacements so cancellation and rejected
speculation can discard their results without rolling back shared writes.

Three 13-step cohorts use a shared prefix, private tails and a changing per-head weight vector. The
trace mixes single-token prefill and decode, replaces prefixes, pauses a stream, rejects one speculative
step, cancels a sibling and retries it. Each policy submits 66 active rows and masks 12 of 78 physical
slots. Of the 66, it discards 21 including abandoned attempts and stale work. The local consumer takes
two complete pairs and 12 distinct actions at a maximum lag of one update. It excludes six stale actions
and three duplicates. Jobs wait at most four ticks. Success requires the first local delivery and every
subsequent gap within 100 ms and the whole session within 250 ms. The host clocks include selection,
upload, execution, waits, publication and local streaming. Arrivals follow step boundaries.

Across two fresh orders, all 18 trials completed, with 107 of 108 local sessions meeting all three
deadlines. The reverse cuTile direct run missed first delivery at 101.28 ms. Local session rates
ranged from 12.36 to 335.92 per worker-second and accepted actions from 25.86 to 671.84 per second.
Jain's index on interactive delivery rates ranged from 0.818 to 0.972. There were no waits beyond four
ticks. At 32 of 36 policy updates the old call was still pending. The largest observed cancellation
drain was 1.59 ms and publication took up to 2.46 ms. All 648 attention tensors checked during
validation had zero observed error. The contract allows relative BF16 error up to 1/128 for
nonzero outputs and requires exact cache bytes and masked zeros.

| Policy    | Step p50 ms | Step p95 ms | Step p99 ms | First p95 ms | Gap p95 ms | End p95 ms |
|-----------|------------:|------------:|------------:|-------------:|-----------:|-----------:|
| Ordinary  |  0.45–10.90 |  0.49–16.37 |  0.85–16.70 |   3.12–89.29 | 0.93–29.87 | 4.50–116.15 |
| Direct    |  4.27–12.38 | 11.02–19.94 | 11.53–20.98 | 52.29–101.28 | 21.64–30.23 | 81.47–141.02 |
| Mixed     |  7.25–10.86 | 11.30–16.81 | 11.60–17.29 |  55.92–88.38 | 18.19–26.60 | 81.09–123.13 |

These are ranges of within-trial percentiles across adapters and orders. Selection and seven blocking
input uploads per step took 68–76% of the timed interval. The two orders restricted to the ten faster
CPU cores met all 108 local deadlines but retained substantial variability. For example, direct cuTile
had step medians of 0.44 and 8.96 ms in those orders. The ordering is too unstable to select a default.

Startup through first completion ranged from 215 to 2,196 ms. Temporary storage fell from 306,528 to
16,640 bytes with the explicit pair. The shared client reported 262,208 bytes after each trial and a
cumulative peak of 302,139,904 bytes. In the [independent trace](crates/experimental/tools/megakernel_traffic.py)
the ordinary, direct and mixed policies issued 546, 117 and 447 kernels per 39 steps, respectively.
All explicit kernel choices matched the catalog. However, each direct call added two 131,072-byte
device copies to preserve both input pools. Across the nine trials, 98.23–99.82% of each profiled
window had no traced GPU kernels, transfers or fills. Those intervals include host and profiler overhead.
The setup misses the idle and copy budgets. These measurements motivate the following comparison.

#### Batched inputs and independent pages

The [page comparison](crates/experimental/src/kernels/pages.rs) repeats the same trace on the Spark.
The three adapters each run three policies in forward and reverse order, with a fresh process per order.
Repeat on cores `5-9,15-19` to check sensitivity to host scheduling. A fifth process collects the
[CUDA trace](crates/experimental/tools/megakernel_pages.py) with graph capture disabled. The timed build
uses source manifest `8b183c11db759594d75eaf9f05b781a0b695d6180d9ed4398a1f8183f927dc97`.
See [reproduction instructions](crates/experimental/README.md#batching-inputs-and-replacing-pages).

- **Direct** retains seven blocking uploads and both whole-pool kernels.
- **Batched** uses [`KernelInputBatch`](crates/ryft-kernels/src/inputs.rs) to upload the same seven
  arrays in one 24,656-byte vector, unpacked during staged execution. The kernels and pools stay the same.
- **Paged** uses [`#[kernel(batch(key, value, queries, lengths))]`](crates/experimental/src/kernels/page_kernel.rs)
  to pack 24,592 bytes. The host resolves page numbers and selects one of three warmed row masks.
  A [`KernelPagePool`](crates/ryft-kernels/src/pages.rs) supplies one immutable prefix pair and one
  replaceable tail pair per active row. A fused append and attention kernel returns complete private
  tails. This changes both ownership and device work. It measures the combined effect.

Each measured trial follows a separate validation pass. All 1,620 validation attention results across
the five processes had zero observed error. Cache bytes, including poison and stale lanes, matched
exactly. Shared, inactive and rolled back pages retained their addresses and generations. New tails
were disjoint from the previous live pages. Cancellation drained the call without reading the output.
Each policy starts from the same state and carries the cost of both weight replacements inside the trace.
A separate confirmation after tightening the staging and result checks passed on all three adapters with
324 further exact attention comparisons. Its observations are excluded from the timing ranges below.

| Policy  | H2D calls | H2D bytes | Whole-pool copies | D2D bytes  | GPU launches | Scratch bytes |
|---------|----------:|----------:|------------------:|-----------:|-------------:|--------------:|
| Direct  |       275 |   961,712 |                78 | 10,223,616 |          117 |        16,640 |
| Batched |        41 |   961,712 |                78 | 10,865,712 |          117 |        16,912 |
| Paged   |        41 |   959,216 |                 0 |    639,600 |          144 |  8,464–16,912 |

Counts per 39 steps agreed across adapters. H2D includes two 64-byte weight uploads. All policies read
back 589,824 bytes in 36 transfers. The remaining paged D2D copies were 16 and 16,384 bytes per step,
reducing explicit device copy volume by 93.7% relative to Direct.
The paged path launched 66 explicit row kernels and 78 other kernels. The whole-pool paths launched 78
explicit kernels and 39 others. Copy counts cover explicit CUDA operations only. The profiler still saw
no kernel, transfer or fill during 97.99–99.90% of the windows, including host and profiler overhead.

| Policy  | Unrestricted trace ms | Restricted trace ms | Restricted step p50 ms | Restricted step p95 ms |
|---------|----------------------:|--------------------:|-----------------------:|-----------------------:|
| Direct  |          34.67–508.27 |       255.28–354.93 |              6.54–8.90 |            10.16–12.75 |
| Batched |         136.64–158.77 |       111.36–140.37 |              2.80–3.39 |              4.23–5.83 |
| Paged   |          96.11–208.56 |       115.40–128.44 |              2.91–3.27 |              4.49–5.59 |

Ranges span six trials per policy and CPU setting. On the restricted cores, batching alone sped up
the trace by 1.96–2.93× in matched comparisons. Median packing took 4.72–7.68 µs across both packed
paths. Each beat Direct in 11 of 12 unprofiled comparisons. The exception was reverse Triton with
unrestricted scheduling. Paged beat Batched in four of 12. Its three specializations cost 0.45–2.49 s
through first completion in total. Prewarming every possible mask does not scale to large batches.

Keep both features opt-in. Use private pages for isolation and bounded copy volume. The single synchronous
stream still misses the idle budget.

#### Asynchronous transfers and reusable host buffers

The [transfer comparison](crates/experimental/README.md#reusing-host-buffers-for-asynchronous-transfers)
keeps the paged kernels, cache ownership and traffic fixed. All three modes share one set of warmed
executables per adapter. Each step waits for the preceding publication. The two weight uploads remain
blocking and inside the measured interval.

- **Paged** allocates a fresh packet and waits for upload, then for execution, then for readback.
- **Upload** uses [`binder.try_pack`](crates/ryft-macros/src/kernels/mod.rs) with two 24,592-byte
  [host buffers](crates/ryft-kernels/src/inputs.rs). PJRT retains a reference until it releases the
  source. Dispatch consumes the pending array. When all slots are busy the binder returns `Ok(None)`.
- **Readback** also uses [`KernelPageSubmission::then`](crates/ryft-kernels/src/pages.rs) to enqueue a
  copy into one 16,384-byte vector. [`KernelReadback`](crates/ryft-kernels/src/readback.rs) returns the
  same allocation on success. Both the producer and the copy must drain before reservations can be
  released. An error from either prevents publication. Known cancellations skip readback entirely.

The main Spark runs used source manifest `03c3e2a9bcb211fe26605e1de35343c7bbf3ff389b39e9d253755a2b310e4047`.
They repeated both orders once without CPU restrictions and three times on cores `5-9,15-19`.
The table shows medians across the 24 unprofiled trials per mode. Step percentiles are calculated
within each trial. The upload and dispatch columns sum host intervals over 39 steps before taking
the median. Dispatch includes submitting the queued readback where applicable.

| Mode     | Trace ms | Step p50 ms | Step p95 ms | Upload ms | Dispatch ms | Faster than Paged |
|----------|---------:|------------:|------------:|----------:|------------:|------------------:|
| Paged    |   117.12 |        2.94 |        5.19 |     35.02 |        8.60 |                 — |
| Upload   |   101.67 |        2.59 |        4.27 |      2.60 |       24.45 |          21 of 24 |
| Readback |    87.22 |        2.17 |        3.84 |      2.49 |       23.69 |          24 of 24 |

For the same adapter and process, the median speedup over Paged was 1.22× for Upload and 1.41× for
Readback. Readback beat Upload in 22 of 24 trials. The median paired speedup over Paged was 1.35×
on Triton, 1.55× on cuTile and 1.48× on Mosaic. Some of the host work shifted from upload to dispatch.
Queued readback moved waiting for the copy from publication into the combined wait. Compare whole
steps because individual host intervals change meaning. In validation, all 1,872 asynchronous packet
uploads in these eight processes were pending when first queried.

After adding cleanup for panicking event observers, the confirmation build used source manifest
`48a0c6f587afeec8edb27d76abf2545a3e1932dd231e05358419777b4ebdb4f9`. Both orders ran again with and
without CPU restrictions. Median trace times were 123.32 ms for Paged, 98.38 ms for Upload and
88.66 ms for Readback. Readback beat Paged in 11 of 12 comparisons with a median paired speedup
of 1.41×. Reverse Triton without CPU restrictions took 134.13 ms versus 119.85 ms for Paged.

Across these two builds, including a separate forward profile of each, all 4,536 validation
attention results had zero observed error. Cache bytes, host allocation reuse, generations, rollback
and final state passed on all adapters. Both [CUDA traces](crates/experimental/tools/megakernel_pages.py)
showed the same 144 launches, 41 uploads, 78 device copies and 36 readbacks per mode and adapter.
The respective transfer volumes were 959,216, 639,600 and 589,824 bytes. No whole pool was copied.
None of the 216 queued readbacks overlapped any running kernel. The profiler still saw no kernel,
copy or fill in 78.46–99.73% of the windows, including host and profiler overhead.

An earlier pilot with the event adapter in the fixture had much higher variability. Readback beat
Paged in eight of 12 trials, with ratios from 0.33× to 4.51×. Keep the policies selectable. These
comparisons include both the host storage change and a different PJRT submission path. They cannot
isolate the benefit of buffer reuse alone or establish a serving throughput improvement.

#### Overlapping independent requests

The generated `#[kernel(batch(...))]` binder can submit directly to a bounded
[`KernelPipeline`](crates/ryft-kernels/src/pipeline.rs). An outstanding key serializes a chain of
dependent steps. The caller commits or rejects the previous update before issuing a dependent step.
Shared page reservations enforce the actual access constraints across keys. A full queue, duplicate
key or unavailable upload slot prevents enqueue. Ready results and failures can pass a pending request.
Cancellation drains one key and rejects its update. Dropping the queue drains the remaining work.

The [Spark comparison](crates/experimental/README.md#overlapping-independent-requests) uses the same
warmed executable at depths one and four. Both include packing, waiting for capacity, submission,
completion, consumption and drain. Only validation copies intermediate state back to the host.

- **Pages** admits four requests together at each of 39 ticks. They share two read-only prefixes and
  keep eight separate writable tails. A tick drains before the next one arrives. Each trial includes
  two policy updates, 12 cancellations without readback and 12 rejected speculative results.
- **Vector** admits 24 independent requests at once. Each uploads and reads back four MiB and runs one
  [macro-authored kernel](crates/experimental/src/kernels/overlap.rs) with 8,192 dependent arithmetic
  steps. The host checks every result bit against an integer reference before reusing the destination.
  This workload probes sustained overlap independently of the model and the short attention kernels.

The [analyzer](crates/experimental/tools/megakernel_overlap.py) checks queue depth, markers, transfer
sizes, explicit symbols, grids and counts. A request's own explicit kernels consume its upload and
produce its readback. Any intersection with an explicit kernel therefore involves another request.
Combined overlap divides the time spent copying packets or results during explicit kernels by the
total time spent on those copies. Each interval counts once even when copies run concurrently.
Both weight updates count toward total traffic and elapsed time but stay out of the overlap fraction.

The first two profiles used individual uploads. The host submitted ahead of execution, yet no upload
overlapped a kernel. Reserving groups of device inputs with PJRT's transfer manager changed that.
On the same 2,048-step vector control, seven cuTile and 18 Mosaic uploads out of 24 overlapped an
explicit kernel. The shorter Triton calls still finished first. Extending the arithmetic chain exposed
upload overlap on Triton too. Allocate destinations in groups of up to the pipeline depth for this
control. Keep one upload per attention call. Both paths reuse host allocations and both charge
device allocation and transfer completion to the trial.

For the 24,592-byte attention packets, the median depth-four trial across the first 12 unprofiled
comparisons took 122.80 ms with individual uploads. A separate build reserving destinations together
took 251.87 ms. Neither of its two profiles showed any packet upload or readback overlapping an
explicit attention kernel. The first build had 49 such readbacks across the same 864 copies. These
are separate process sets. Keep the allocation choice in the callback and measure it on the intended
workload before choosing a policy.

The final build used source manifest `60b3db871f88f34850d3e19fcf10392a97a4336a9c5e95c70a15247e87158a33`.
It ran both depth orders on all three adapters, once with unrestricted CPU placement and once on
cores `5-9,15-19`. The table shows medians of 12 unprofiled trials at each depth. Request latency
begins at arrival, including backpressure. Service begins just before packing the admitted request.
Each trial computes its own percentiles. Speedup uses paired elapsed times within an adapter and
process. Depth four was faster in all 24 pairs.

| Workload | Depth | Trial ms | Requests/s | Latency p50 ms | Latency p95 ms | Service p95 ms | Speedup |
|----------|------:|---------:|-----------:|---------------:|---------------:|---------------:|--------:|
| Pages    |     1 |   343.70 |     454.74 |           4.85 |          10.36 |           3.38 |       — |
| Pages    |     4 |   124.43 |   1,253.70 |           2.27 |           4.51 |           3.35 |   2.63× |
| Vector   |     1 |   299.37 |      80.17 |         151.33 |         286.04 |          14.35 |       — |
| Vector   |     4 |   167.91 |     142.94 |          90.36 |         161.32 |          29.61 |   1.76× |

Two separate CUDA profiles covered both depth orders and CPU settings. Depth one showed no overlap.
At depth four, 92 of 144 vector uploads and 96 of 144 readbacks overlapped explicit kernels.
Together they spent 13.28 of 21.13 ms copying during compute (62.85%). Both directions overlapped on
every adapter. Median paired vector speedups ranged from 1.07× on Mosaic to 2.33× on Triton. The
backlog cleared sooner, but p95 service time more than doubled once admitted.

For Pages, no packet upload and just 34 of 864 readbacks overlapped explicit kernels. The combined
intersection was 24.48 µs out of 2.16 ms (1.14%). The GPU had no recorded kernel, copy or fill for
89.70–98.56% of these depth-four windows, including host and profiler overhead. The queue reduced
waiting on the host. The attention speedup cannot be attributed to hiding transfers alone.
All profiled page trials retained the same 264 explicit launches, 156 packet uploads, two weight uploads,
312 device copies and 144 readbacks. None copied the whole pool.

Across the six processes, attention readbacks matched byte for byte between depths, including rejected
speculation. Of 5,184 comparisons with the scalar oracle, 5,148 had zero error and 36 had maximum
absolute error 0.015625, within the existing BF16 relative tolerance of 1/128. Page bytes, generations,
rollback, streamed outputs and all 864 vector results passed their exact checks.

#### Dispatching short kernels concurrently

A short kernel can finish while the caller is still submitting its successor. The generated
`#[kernel(batch(...))]` binder now exposes `try_dispatch`. The caller validates and packs the packet.
A bounded set of [scoped workers](crates/ryft-kernels/src/pipeline.rs) runs independent callbacks.
Each can start another callback as soon as it returns a pending submission. The pipeline retains the
key until collection or cancellation and drains both the callback and device work. Bind the intended
program generation before handing off the request. Workers can start in any order.

The [Spark comparison](crates/experimental/README.md#dispatching-short-kernels-concurrently) holds the
page workload at depth four. Each process compares zero and four workers with ordinary typed readback,
then repeats both with a raw copy of the same dense result. Reverse order flips all four policies.
The measured source manifest was `7a2483d9a578db684ded8e08966f921e4f2bb9131aa9020d529c916abf15b025`.
Each adapter uses the same three warmed programs across policies. The clock includes host packing,
dispatch, both policy replacements, publication and drain. Worker creation is timed separately.

Each timing row gives the median across 12 unprofiled trials, covering all three adapters and both
orders with unrestricted CPU placement and with affinity to cores `5-9,15-19`. Latency starts at arrival.
Service starts just before packing. Compute percentiles per trial and speedups within each adapter and
process relative to inline typed readback. Throughput counts all requests, including discarded work.

| Readback | Workers | Trial ms | Requests/s | Latency p50 ms | Latency p95 ms | Service p95 ms | Speedup |
|----------|--------:|---------:|-----------:|---------------:|---------------:|---------------:|--------:|
| Typed    |       0 |   126.49 |   1,233.96 |           2.35 |           4.69 |           3.19 |       — |
| Typed    |       4 |    89.30 |   1,747.10 |           1.86 |           4.14 |           4.14 |   1.43× |
| Raw      |       0 |   121.64 |   1,282.56 |           2.37 |           4.33 |           3.07 |   1.02× |
| Raw      |       4 |    85.49 |   1,825.58 |           1.85 |           4.09 |           4.08 |   1.58× |

With typed copies, workers reduced elapsed time in 11 of 12 pairs. Median paired speedups were
1.48× on Triton, 1.63× on cuTile and 1.22× on Mosaic. The unrestricted reverse cuTile trial took
30.19 ms inline and 91.21 ms with workers. Keep this loss in the comparison. Worker creation took
87 µs at the median. Median queue time fell from 675 to 11 µs. Latency p95 improved in eight pairs
while service p95 improved in only two. Earlier admission moves some waiting into service.

The direct readback required a full static shard in dense row-major order with no extra storage.
All 144 raw transfers per trial met the layout check. Compared with typed copies on four workers,
raw copies improved eight of 12 pairs with a median speedup of 1.04× and a range of 0.53–2.45×.
Keep this experiment in the fixture and leave the readback choice with the application.

Two separate Nsight Systems profiles covered forward order without affinity and reverse order with
affinity. The table pools six windows per policy. Counts indicate a nonempty intersection with an
explicit kernel. The fraction uses the union of copy intervals in each window, as above.

| Readback | Workers | Uploads / 936 | Readbacks / 864 | Shared µs |  Copy µs | Overlap |
|----------|--------:|--------------:|----------------:|----------:|---------:|--------:|
| Typed    |       0 |             0 |              38 |     29.89 | 2,187.17 |   1.37% |
| Typed    |       4 |            44 |              31 |     80.22 | 2,169.41 |   3.70% |
| Raw      |       0 |             0 |              28 |     19.90 | 2,278.98 |   0.87% |
| Raw      |       4 |            29 |              16 |     49.02 | 2,229.34 |   2.20% |

With four workers and typed copies, packet uploads overlapped execution in all six windows. Nine
uploads overlapped on Triton, nine on cuTile and 26 on Mosaic. Fewer readbacks overlapped overall.
Even together, packet and result copies occupied just 0.24–0.44% of the profiled typed windows.
Hiding the transfers alone cannot explain the host gain. No kernel, fill or transfer appeared in
89.33–98.46% of the typed worker windows, which also include host work and profiler overhead.

Each of the 24 profiled trials retained 576 launches including 264 explicit kernels, 156 packets, two
weight uploads, 312 device copies and 144 readbacks. None copied the whole pool. All six processes
matched attention bytes across policies, including rejected speculation. Of 10,368 validation readbacks,
10,296 matched the scalar reference exactly. The other 72 had maximum absolute error 0.015625 within
the BF16 relative tolerance of 1/128. Page contents, generations, rollback and delivered streams passed.

Keep concurrent dispatch opt-in. Prioritize host submission, packet unpacking and dense result assembly
before increasing worker count. Compare fixed groups of rows for larger batches.

#### Replay by execution path

The [two-pool test](crates/experimental/src/kernels/replay.rs) ran with command buffers disabled
and enabled in separate processes. Each run uses four initial calls, four warmups and 32
measured calls with changing pages, lengths, weights and addresses. It retains all 96 outputs through
the measured window, checks every result and the original inputs, rejects an incomplete input set and
drops the program before waiting for the final call. The extra retained outputs occupy 8,912,896 bytes.
Only ordinary fusions can enter graphs around Triton or cuTile. The native Mosaic handler uses its own
command-buffer support in a session without the Ryft CUDA provider.

| Region      | Control p50 µs | Replay p50 µs | Control p95 µs | Replay p95 µs | Verified per call     |
|-------------|---------------:|--------------:|---------------:|--------------:|-----------------------|
| XLA         |      752–1,118 |       623–891 |    1,480–2,021 |   1,031–1,614 | One graph, 8 kernels  |
| Triton      |      936–1,076 |     418–1,498 |    1,650–1,717 |   1,207–2,257 | Graph, kernel, graph  |
| cuTile      |      856–1,509 |     104–1,115 |    1,421–2,196 |     229–2,082 | Graph, kernel, graph  |
| Mosaic      |    1,396–1,422 |       644–671 |    1,678–2,357 |   1,223–1,755 | One graph, 3 kernels  |

These are resident host completion intervals across two unprofiled process orders. Only Mosaic improved
in both orders. The other three comparisons changed direction. A [separate Nsight
analysis](crates/experimental/tools/megakernel_replay.py) matched successful graph submissions to GPU
node IDs and launch correlations. The controls had no graph nodes. Mosaic ran its first validation call
uncaptured, then replayed the other 40 calls. It still copied both pools on each call. The measured
regions had no host transfers. Recorded graph instantiation calls took 75–112 µs in aggregate per
replay process. The ordinary process reported a 101.06 MB cumulative allocator peak and the three
explicit variants reported 9.64 MB each. These totals include preparation and retained outputs.
PJRT did not expose a graph-only byte count.

The [driver test](crates/ryft-cuda/src/launchers.rs) separately captured two macro-authored cuTile kernels
with fixed buffers and changing row indices. It validated the full integer state, queued three dependent
updates, evicted the ordinary module cache, replaced the weights and addresses, and retired the prior graph.
Each mode used 20 calls with 16 timed completions. In two unprofiled runs, median latency was 7.69–7.91 µs
uncaptured, 7.80–8.12 µs with one node captured and 6.29–6.30 µs with both captured. The latter saved
18–20% at the median. Its p95 ranged from 7.01 to 9.20 µs versus 8.51 to 11.73 µs uncaptured and regressed
in one run. Recording both after the first capture cost 75–83 µs through upload and synchronization.
Replacement took 123–154 µs. The first, single-node graph cost 280–299 µs and device free memory fell
by 2,293,760 bytes. The subsequent whole graph showed no additional decrease at the reported resolution.
Replacement used up to 909,312 additional bytes. These deltas include module and allocator effects.
Both sets of bindings together use 12,320 logical bytes. The trace showed no CUDA allocation or context
synchronization inside the capture intervals. Driver failure tests cover rollback, uncertain submissions,
asynchronous errors, repeated shutdown and failed destruction. No graph can retain ordinary cache entries.

#### Evolving full-checkpoint control

A separate temporary diagnostic used the pinned [Mini release](#incremental-inkling-2-mini) with BF16,
one row, capacity 40, three prefix tokens, command buffers off and both complete executables warmed.
It advanced the cache at every position. The first stream used 32 preloaded continuation tokens and
no per-step readback. The second copied all logits to the host, chose a greedy token and uploaded it
before the next step for eight positions. Both orders agreed exactly at all 40 positions on all logits,
cache bytes, lengths and greedy choices. Each program also cancelled one step without changing the
prefix. Both ordinary programs again used cuBLASLt algorithm 13, option 75 for the 48 products.
The direct programs replaced those gathers and products with 48 explicit calls.

| Stream   | Program        | First ms      | Ready p50 ms  | Ready p95 ms  | Gap p95 ms    | Total ms    |
|----------|----------------|--------------:|--------------:|--------------:|--------------:|------------:|
| Resident | Ordinary       | 411.13–412.67 | 101.67–101.70 | 102.36–102.62 | 102.59–102.89 | 3,571–3,572 |
| Resident | Direct gate/up | 292.31–292.57 |   71.66–72.01 |   73.43–73.94 |   73.64–74.16 | 2,523–2,540 |
| Feedback | Ordinary       | 414.04–422.59 | 101.02–102.62 | 102.95–103.86 | 109.32–109.84 | 1,166–1,173 |
| Feedback | Direct gate/up | 301.10–301.62 |   73.04–74.20 |   73.61–74.87 |   82.75–83.27 |     857–860 |

Ranges span two fresh processes in opposite orders. First delivery and elapsed time include prefix
execution. Ready times run from submission through device completion. The feedback gaps additionally
charge readback, selection and upload. The resident median gain was 29.2–29.5%. Every direct step
completed within 100 ms. Neither path delivered the first result within 100 ms. Cancellation drained in 31.9–33.2 ms
for direct and 41.4–42.4 ms for ordinary. The client reported 55.60 GB committed and 56.85 GB peak
including retained comparison buffers. This is the existing gate/up improvement on a longer stream.
The diagnostic uses one fixed generation and no graph. It provides no evidence for a graph speedup.

## 3. Contracts to preserve

- **Authoring.** Use [`#[kernel]`](crates/ryft-macros/README.md), ordinary capability-based helpers and
  `#[kernel(inline)]` for shared tile code. Use explicit references, views, shape requirements, specialization,
  sequential axes, tuple carries and bounded loops. Keep [portable definitions](crates/ryft-kernels/src/lib.rs)
  interpretable. Introduce target-specific operations through the owning extension only where needed.
- **Identity and legality.** [Verification](crates/ryft-kernels/src/initialization.rs) checks modeled bounds,
  initialization, full output coverage and races. [Grid order](crates/ryft-kernels/src/grids.rs) is partial.
  Different parallel coordinates are unordered. Sequential coordinates must agree in direction. Overlapping
  unordered mutations require exclusively atomic accumulations. A serial interpreter run cannot prove progress.
- **Variants.** A [`KernelSchedule`](crates/ryft-kernels/src/compilation.rs) may hint at buffering, pipeline
  depth or scratch budgets. Changes to worker membership, synchronization, atomics or precision require explicit
  semantics, a distinct definition and fresh verification. Admit each variant before artifact lookup. Include
  lowering, target, options, schedule, ABI and execution requirements in the appropriate configuration keys.
- **Deployment.** A portable kernel's `specialize` takes placed types in declaration order. Keep the binder
  with the executable. Its `bind` method validates values and moves prefetch inputs to the end without tracing.
  Use [`KernelContract::from_kernel`](crates/ryft-kernels/src/contracts.rs) with the verified definition, reference
  version, environment, numerical policy and input types in binding order. Regions need both signatures and aliases.
  Publication certifies the implementation against that contract. The caller owns numerical qualification,
  resource measurements and checks on data-dependent metadata. A catalog miss must be resolved before enqueue.
  Do not retry an uncertain write on the fallback.
- **Staging.** [XLA](crates/ryft-xla/src/kernels/mod.rs) retains the body until lowering to a custom call.
  Keep the reference for fallback, transformations and diagnostics. Supply explicit
  [projected composites](crates/ryft-core/src/operations/composites/projections.rs) or a pure fallback. Reject
  unsupported transformations. A serving specialization need not supply its own training implementation.
- **Execution.** Put both ends of a tile dependency in the same region when overlap requires it. XLA sees
  only declared effects, aliases and dependencies at its boundary. Host-launched binaries cannot be joined into
  a device schedule without compatible device code, storage, synchronization and calling conventions. External
  [CUDA artifacts](crates/ryft-cuda/src/lib.rs) must satisfy the same ABI, trust and lifetime checks.

[xla]: crates/ryft-xla/src/kernels/mod.rs

## Further reading

These references motivate experiments. Only the recorded Ryft runs above support the local measurements.
Pin each implementation revision and reproduce the relevant behavior before selecting a provider.

- [Mirage persistent-kernel compiler and runtime](https://arxiv.org/abs/2512.22219)
- [Mirage implementation](https://github.com/mirage-project/mirage)
- [Hazy Research low-latency megakernel](https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles)
- [Hazy Research tensor-parallel megakernel](https://hazyresearch.stanford.edu/blog/2025-09-28-tp-llama-main)
- [Hazy Research implementation](https://github.com/HazyResearch/Megakernels)
- [XLA custom-call and GPU-stream integration](https://openxla.org/xla/custom_call)
- [XLA command-buffer tuning](https://openxla.org/xla/command_buffer_tutorial)
- [CUDA graph execution model](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html)
