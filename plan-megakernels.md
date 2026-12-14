# Ryft megakernels

[Spark results](#2-what-ran-on-the-spark) · [Stages](#4-implementation-sequence-and-gates) ·
[Size estimates](#6-implementation-size-estimate) · [Files](#files-and-ownership)

## 1. Decision and current status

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
[warmed catalog and replay tests](#warmed-profiles-and-replay) now cover changing assignments, in-flight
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
custom launcher used here. [Stage 4](#warmed-profiles-and-replay) tests a separate graph owner and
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

[Mosaic](crates/ryft-mosaic/src/kernels/gpu/lowering.rs) now borrows region inputs and snapshots an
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

### Warmed profiles and replay

A portable [`#[kernel]`](crates/ryft-macros/src/lib.rs) can trace once and bind multiple sets of values
with `name::specialize` and `binder.bind`. Each binding owns a separate result checker. This amortizes
tracing while leaving verification, compilation and the choice of program explicit. The
[`KernelCatalog`](crates/ryft-kernels/src/profiles.rs) holds already warmed implementations of a
verified kernel or a multi-kernel region. Static identity includes the computation, complete placed
input and output types, target environment and numerical contract. Bind occupancy, scratch and p95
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
  Use [`KernelProfile::from_kernel`](crates/ryft-kernels/src/profiles.rs) with the verified definition and
  types in binding order. For several kernels, name the whole computation and supply both signatures.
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

## 4. Implementation sequence and gates

The bounded experiments cover Stages 0, 1 and 2A, the independent scheduling gate in Stage 2B and
the [projection comparisons](#projection-boundaries) in Stage 3. [Stage 4](#warmed-profiles-and-replay)
covers kernel deployment and replay on a single GPU. A check mark records evidence for the stated workload.
Distribution and outlining each need a separate measured reason. Neither blocks the inference plan's minimal engine.

### Stage 0 — locate a bottleneck in an actual decode step

- [x] Register and run the isolated comparison above, including a separate scheduling control and device traces.
- [x] In [`ryft-experimental`](crates/experimental/src/kernels/timeline.rs), instrument host submission,
      queueing, allocation, driver launches, GPU start/end, completion callbacks and host wakeup. Compare a
      minimal operation, the four programs, repeated resident calls and a whole step. Record CPU placement,
      clocks, contention and power state. Vary process and adapter order. Reconcile host and device timelines
      with unprofiled repeats. Preserve raw paired samples, percentiles, independent runs and uncertainty.
- [x] Register the [Mini workload](plan-inference.md#18-benchmark-and-acceptance-strategy) before tuning.
      Pin device, checkpoint, tokenizer, compiler and plugin revisions, numerical and sampling policy, traffic,
      state layout, memory budget, SLOs and minimum worthwhile gain and regression limits. Include one row,
      packed batches, short and long contexts, skewed lengths, shared prefixes and saturated controls.
- [x] Trace the ordinary single-rank XLA step and compare the smaller cuTile update. Attribute major
      kernels, measure launch gaps and explicit copies, account for logical traffic and bound the possible
      full-step gain. No qualified graph variant is available for this launcher.
- [ ] Where counters are available, measure physical traffic and warp stalls.

**Decision.** Stop expanding the KV update. The [whole-step profile](#cost-of-the-whole-step) identifies
the next region and its budget. Qualify longer released contexts, packed release workloads and production
precision before making a serving decision. The reduced controls are insufficient for that decision.

### Stage 1 — establish a stateful region boundary

- [x] Stage an explicit, pure five-input region. Verify, compile, reload, change lengths without recompiling,
      compare all outputs and validate that inputs remain unchanged on three adapters.
- [x] Bind the selected region to its ordinary body in the model. Describe dtype, precision, masks, inactive
      lanes, alignment, physical layout, capacities, scratch, allowed aliases, effects, launch requirements
      and unsupported modes. Reuse [kernel staging](crates/ryft-xla/src/kernels/staging.rs) and explicit
      compiler bindings. Test transformations, direct execution, restored artifacts and rejection before launch.
- [x] Exercise a real cache update under the [physical ABI](plan-inference.md#static-physical-abi). Append KV,
      read it in a dependent operation, then reuse pages after completion. Prove buffer identity or account for
      copies. Test donation, read-only shared prefixes, partial tails, stale generations, rejected indices,
      inactive rows, concurrent disjoint writes and a rejected overlap. Check actual bytes and stream ordering.
- [x] Audit [execution completion](crates/ryft-xla/src/execution.rs) with PJRT. Inject late failures on both
      pure and stateful paths. Return joined completion or drain the submission before reporting failure.
      Test delayed devices, zero outputs, dropped handles, failed callbacks and teardown.
- [x] Keep metadata, modules, scratch, donated buffers, weights and state leases alive through the last use.
      Suppress publication and further launches on cancellation. Drain submitted work or quarantine uncertain
      state. A timeout cannot establish quiescence. Allow fallback only before submission or after recovery
      to a known committed generation.

**Exit met for the bounded experiment.** Repeated stateful runs matched the reference and preserved unrelated
bytes. The measurements above account for copies, peak memory and release after cancellation. Delayed and
failed completions were injected in local tests. Shared-slab scheduling, general recovery and arbitrary
serving traffic still belong to the inference plan.

### Stage 2A — improve static workers and their proofs

- [x] Map a bounded split list to independent workers, carry local state and compare parallel, sequential
      and fused schedules with matched final outputs. Validate empty and uneven inputs on device.
- [x] Sweep rows, head groups, one through four physical splits, live splits, slot counts, tails, shared
      pages, permutations and skew. Check extreme logits, repeated rescaling and BF16 rounding. Compare
      guarded, bounded, sequential, fused, single-split and ordinary XLA with balanced measurements.
      [Stage 4](#warmed-profiles-and-replay) qualifies replay separately on a fixed stateful region.
- [x] Prove flat assignments with a masked tail beyond the default 10,000-program enumeration budget.
      Share the [block proof](crates/ryft-kernels/src/mappings.rs) between
      [initialization](crates/ryft-kernels/src/initialization.rs) and
      [Triton](crates/ryft-triton/src/kernels/lowering/memory.rs). Test holes, collisions, empty work,
      overflow, specialization and incomparable points. Keep the existing grid syntax.
- [x] Vary worker count, tile width, input buffering and adapter settings. Check scratch budgets, alignment,
      resource diagnostics and native code on the GB10. Reduce redundant Mosaic copies and preserve
      synchronization on loop exit. See [resources](#flat-workers-and-resource-use) and
      [schedule comparisons](#static-attention-sweep).

**Decision.** Keep static workers available through the existing adapters and preserve the ordinary path.
Require repeatable end-to-end evidence before installing a dispatch rule. No measured case requires an
asynchronous transfer or a multi-CTA protocol. The
[pinned tensor-memory path](crates/ryft-mosaic/src/kernels/gpu/lowering/tmem.rs) requires compute capability
10.0, 10.1 or 11.0. The GB10 cannot qualify that path.

### Stage 2B — add dynamic scheduling only for demonstrated imbalance

- [x] Compare a bounded queue with direct launches, cyclic assignment, stable bucketing and fixed chunks
      on skewed and uniform inputs. Account for reset, terminal claims, idle workers, lost parallelism,
      plan construction and storage. See the [scheduling results](#independent-task-scheduling).
- [x] Specify typed input descriptors, exclusive outputs, block membership, counter bounds, local scratch,
      completion generations and retirement. Check deterministic interleavings, zero work and oversubscription.
      Validate each result, claim count and owner on hardware. Run memory, barrier and race checks.

**Stop at independent tasks.** The measured benefit does not warrant a portable ticket operation or
inter-worker dependencies. Keep the following requirements for reopening this stage.

1. Require a repeatable gain over the strongest applicable static control. [Atomic accumulation][atomic]
   returns no old value. A ticket needs a distinct returned value with a specified dtype, address space,
   scope and ordering. Add effects, verification, interpretation, serialization, adapter admission and
   hardware tests together. Keep all mutable state explicit.
2. Add dependencies only for further measured overlap. Specify release and acquire at the actual CTA,
   cluster or device scope. Model participants, initialization, wraparound and retirement after the last
   asynchronous consumer. Extend the verifier and interleaving tests to delayed publication, stale reads,
   early reuse, exhaustion and divergent barriers. A claim alone cannot publish a payload.
3. Prove forward progress under oversubscription. If progress requires simultaneous residency, extend
   [CUDA launch validation](crates/ryft-cuda/src/drivers.rs) and artifact identity before relying on a
   cooperative launch or runtime cluster configuration. Reject unsupported geometry and resources before
   submission and stress adversarial schedules with bounded failure handling.

### Stage 3 — grow one region at a time

- [x] Follow the measured dependency chain. Compare direct routed gate and up projections and the grouped
      down projection against the model. Test the independent vocabulary control. Compare paged attention
      plus an output projection against the smaller implementations using XLA's selected dots. Reduce
      within the worker where possible and combine partials in a separate launch otherwise.
- [x] Check rounding, transforms on the ordinary path, numerical quality, state aliases, temporary storage,
      code size, startup, logical reads, resource limits and cancellation latency. Use the Stage 0 counter
      follow-up for physical bandwidth and stalls. Preserve the measurements of rejected candidates.
- [x] Match the ordinary gate and up reduction on the Spark. Require exact projection bits in the
      isolated tests and exact logits and cache bytes in both execution orders of the Mini step.
- [x] Match grouped down for standalone, widened and summed results. Measure the incremental cost
      against direct gate and up with ordinary down. Keep both controls in the step comparison.
- [x] Apply the stop rule. Keep the decode step as the publication boundary. Qualify this projection
      before extending through residuals, normalization, loop control, whole blocks or more layers.
      Keeping workers alive across steps would require separate admission, backpressure and shutdown rules.

**Decision.** Take the direct gate and up projection forward for profile qualification on one-row
Mini. Record the ordinary algorithm with the device and software versions, recheck exactness when
any changes and measure more contexts and routing decisions before enabling it in serving. The
direct grouped projection passes the numerical checks but adds latency in both orders. Keep the
ordinary down projection. Repeating attention for each projection tile still loses the smaller
decomposition's advantage.

### Stage 4 — deploy by profile and qualify replay independently

The [Spark measurements](#warmed-profiles-and-replay) cover a bounded workload on one device.
The [inference plan](plan-inference.md#profile-selection-for-serving-and-rollouts) owns fleet scheduling,
client transport, full policy lifecycles and external comparisons.

- [x] Publish verified kernel or region profiles, occupancy ranges, graph modes, scratch, startup and
      measured costs in a [warmed catalog](crates/ryft-kernels/src/profiles.rs). Select compatible variants
      by median and then tail latency. Validate the placed bindings before dispatch. Test misses, fallback,
      invalidation and generation changes without per-token compilation.
- [x] Start uncaptured. Compare ordinary XLA command buffers, replay around unsupported Triton and cuTile
      calls, native Mosaic and a [direct CUDA graph](crates/ryft-cuda/src/graphs.rs). The ordinary CUDA
      launcher still rejects capturing streams. Its cached modules never belong to the graph.
- [x] Preload private modules and prepare fixed bindings. Verify capture, repeated mutation, new metadata,
      changed addresses and weights, module eviction, teardown and failure. Check the emitted commands
      and charge capture, storage and uncovered time. Whole replay applies only to the profiled region.
- [x] Exercise mixed prefill and decode, changing arrivals and membership, speculative rollback, prefix
      reuse and turnover, streaming, cancellation, retries and publication. Pin old resources until completion.
      Count useful and discarded work, separate waiting from service time and check fairness and starvation.
- [x] Compare [batched submission and independent page replacement](#batched-inputs-and-independent-pages)
      with the same whole-pool kernels. Check input transfers, copy volumes, unchanged generations and
      private outputs on all three GPU adapters.
- [x] Compare [asynchronous transfers](#asynchronous-transfers-and-reusable-host-buffers) on the same
      warmed programs with reusable host storage. Check ownership, backpressure, failure propagation,
      exact output and measured overlap on all three adapters.
- [x] [Overlap transfers and execution](#overlapping-independent-requests) across independent requests.
      Check actual copy intervals separately from host queue depth. Include cancellation, policy replacement,
      backpressure and drain in the comparison. Verify identical results across depths on all three adapters.
      At fixed depth, [compare concurrent dispatch](#dispatching-short-kernels-concurrently) with inline
      submission on short paged kernels. Check upload and readback overlap separately.
- [ ] Meet the [full-checkpoint service criteria](plan-inference.md#18-benchmark-and-acceptance-strategy).
      Compare the same sessions and policy updates on the same hardware, including the external baselines.
      Measure delivery at the client and acknowledged complete groups and distinct actions at the learner.
      Include serving allocation, transport, model turnover, grading, retries and drain in the budgets.

**Decision.** Keep selection explicit and retain the ordinary fallback. The kernel tests qualify a path
for further measurement. A local sink, per-head weight changes and a short single-stream Mini benchmark
cannot establish service goodput, rollout throughput, model quality or an engine win.

### Stage 5 — optional distribution and automatic outlining

- [ ] Start from a topology-specific communication bottleneck. [Native XLA kernels][xla] require a fully
      addressable mesh and local inputs. The experimental distributed wrapper exchanges data through the
      host. Neither provides device-side peer synchronization. Keep surrounding XLA collectives as the baseline.
- [ ] For an explicit device communication provider, specify peer registration, rank and transport ownership,
      remote visibility, compatible collective order, overlap and progress. Test skew, absent ranks, failed
      peers, cancellation, graph rebuilds and coordinated recovery. A host collective cannot run inside a
      device task. Require measured gains including communication and retained resources.
- [ ] Consider automatic outlining only after several explicit regions show common boundaries. Prove legality
      from shapes, aliases, effects, precision, control flow and transformations. Retain semantic identity,
      inspectable selection reasons and the original program. Test missed and rejected matches, compilation
      cost, cache behavior and fallback. Compare against the explicit implementations.

**Exit.** Adopt each mechanism independently only if its incremental benefit survives end-to-end measurement.
Neither distributed scheduling nor automatic rewriting is required to author bounded single-GPU kernels.

[xla]: crates/ryft-xla/src/kernels/mod.rs

## 5. Further reading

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

## 6. Implementation size estimate

These are the **original planning estimates** before Stages 0 and 1. The 28,620 lines across 106 files
for one static single-GPU serving variant include the first timing study and the shared work described below.
Re-estimate the next region after applying the [measurement gates](#4-implementation-sequence-and-gates).
Do not treat the cumulative estimates as remaining work.

### Cumulative estimates

These rows include shared work and overlap with one another. Each row counts a destination file once.
The last row assumes every conditional branch proceeds, including distributed execution and automatic outlining.

| Scope                       | Files | Production | Tests  | Docs  | Total  | Range          |
|-----------------------------|------:|-----------:|-------:|------:|-------:|---------------:|
| Immediate timing study      |    16 |        170 |  1,010 |   135 |  1,315 |      800–2,000 |
| Stage 0 including Mini      |    24 |        250 |  1,730 |   260 |  2,240 |    1,400–3,300 |
| Through Stage 2A            |    95 |      4,170 | 12,895 | 2,215 | 19,280 |  12,500–28,000 |
| One static serving variant  |   106 |      6,305 | 19,070 | 3,245 | 28,620 |  18,600–41,500 |
| Stages 0–4 with all options |   152 |     15,640 | 39,240 | 7,265 | 62,145 | 37,000–103,600 |
| All branches                |   164 |     19,045 | 46,685 | 8,695 | 74,425 | 43,700–126,300 |

The static variant includes A–F, J, L and M below. It extends paged attention through one projection and
qualifies it under traffic without requiring dynamic queues or capture. Stage 0 may identify a different first
region. Re-estimate J against that region before implementation. The other seven items add **45,805 lines**.

### Overlap with the inference plan

The [inference budget](plan-inference.md#21-implementation-size-estimate) covers the general submission and
reclamation contract and the profile that hosts a megakernel. Reserve C and L against that work once. The
5,355-line overlap is an estimate of the relevant changes under this plan's counting convention. The inference
plan uses different rules for examples and blank lines.

| Scope                           | Files | Production | Tests  | Docs  | Total  | Range          |
|---------------------------------|------:|-----------:|-------:|------:|-------:|---------------:|
| Shared work, C and L            |    27 |      1,290 |  3,465 |   600 |  5,355 |    3,400–7,800 |
| Static variant beyond inference |   100 |      5,015 | 15,605 | 2,645 | 23,265 |  15,100–33,800 |
| All branches beyond inference   |   162 |     17,755 | 43,220 | 8,095 | 69,070 | 40,300–118,500 |

These estimates assume that the ordinary incremental Mini decoder, state pools, engine, general benchmark
harness and traffic generators come from the [inference plan](plan-inference.md). Stage 0 supplied the bounded
incremental decoder and a single-rank benchmark. There is no `ryft-inference` crate yet. M uses the planned
engine to test membership changes, rollback, cancellation and weight churn. Building those facilities from
scratch would exceed this estimate.

### Work by stage

File counts overlap across stages and items. Each line belongs to one item. A–P identify the items in the
[file table](#files-and-ownership).

| Stage | Items | Files | Production | Tests  | Docs  | Total  |
|-------|-------|------:|-----------:|-------:|------:|-------:|
| 0     | A B   |    24 |        250 |  1,730 |   260 |  2,240 |
| 1     | C D   |    48 |      2,010 |  5,865 |   970 |  8,845 |
| 2A    | E F   |    52 |      1,910 |  5,300 |   985 |  8,195 |
| 2B    | G–I   |    62 |      4,780 | 10,410 | 2,075 | 17,265 |
| 3     | J K   |    45 |      3,895 |  8,110 | 1,540 | 13,545 |
| 4     | L–N   |    61 |      2,795 |  7,825 | 1,435 | 12,055 |
| 5     | O P   |    60 |      3,405 |  7,445 | 1,430 | 12,280 |
| Total | A–P   |   164 |     19,045 | 46,685 | 8,695 | 74,425 |

| Item | Stage | Work                                              | Files | Production | Tests | Docs  | Total |
|------|-------|---------------------------------------------------|------:|-----------:|------:|------:|------:|
| A    | 0     | Trace dispatch, GPU execution and wakeup          |    16 |        170 | 1,010 |   135 | 1,315 |
| B    | 0     | Profile the Mini step and set budgets             |    13 |         80 |   720 |   125 |   925 |
| C    | 1     | Shared submission, leases and completion          |    20 |        815 | 2,330 |   370 | 3,515 |
| D    | 1     | Bind the region and prove safe cache updates      |    39 |      1,195 | 3,535 |   600 | 5,330 |
| E    | 2A    | Prove flat worker mappings and tails              |    25 |        670 | 1,860 |   365 | 2,895 |
| F    | 2A    | Tune and qualify three static adapters            |    43 |      1,240 | 3,440 |   620 | 5,300 |
| G    | 2B    | Claim independent tasks and model a bounded queue |    47 |      1,555 | 3,620 |   705 | 5,880 |
| H    | 2B    | Publish dependencies and verify progress          |    49 |      2,495 | 5,220 | 1,010 | 8,725 |
| I    | 2B    | Support cooperative or cluster launch             |    23 |        730 | 1,570 |   360 | 2,660 |
| J    | 3     | Fuse one projection with attention                |    32 |      1,135 | 2,660 |   510 | 4,305 |
| K    | 3     | Extend through experts, blocks and a decode step  |    38 |      2,760 | 5,450 | 1,030 | 9,240 |
| L    | 4     | Shared decode profile and fallback selection      |    15 |        475 | 1,135 |   230 | 1,840 |
| M    | 4     | Qualify the variant under serving traffic         |    21 |        525 | 2,380 |   290 | 3,195 |
| N    | 4     | Retain resources for graph replay                 |    49 |      1,795 | 4,310 |   915 | 7,020 |
| O    | 5     | Qualify one peer communication provider           |    44 |      2,275 | 4,715 |   960 | 7,950 |
| P    | 5     | Outline a small set of proven regions             |    27 |      1,130 | 2,730 |   470 | 4,330 |

- F covers static execution on Triton, cuTile and Mosaic GPU. G and H assume one CUDA implementation through
  Triton with explicit rejection elsewhere. G covers independent claims. H adds ordering, task dependencies,
  interleaving tests and progress. I is needed only for a design that depends on a special launch mode.
- K budgets for a single Mini configuration, including residuals, normalization, routed experts, loop control
  and block composition through an attempted bounded step. It assumes reusable projection and expert operations.
  N includes one capture-capable CUDA path and separate qualification or rejection of other paths.
- O covers one topology and one existing device communication mechanism. P covers a few explicit patterns with
  legality checks. Neither allowance covers a general-purpose compiler or communication stack. A cross-request
  device service, new backends, upstream XLA changes and toolchain upgrades remain outside the plan.

### Counting and uncertainty

Estimates count additions and substantial rewrites against the working tree after the Spark experiment on
`f6af43d73`. Exclude completed work, unchanged moves, deleted lines, generated code and profiles, unrelated
changes and planning files. Production includes handwritten code, macro templates, manifests and executable
examples. Tests include colocated tests, device qualification, benchmarks, fixtures and expected diagnostics.
Documentation includes rustdoc, comments on production invariants, guides and changelogs.

The preceding kernel composition project used 10,118 lines against an estimate of 20,027. Shared fixtures
and existing lowerings accounted for much of the difference. These estimates assume we reuse the existing
runner, operation families, adapters and PJRT fences. The largest uncertainties are device synchronization,
native launch and replay lifetime, the final region boundary and peer communication. Allow 65–145% of each
static-path item and 55–185% of each conditional item, sum the bounds and round outward to hundreds. These are
planning ranges. Profiling, access to compatible hardware and failed experiments can dominate elapsed time
even when they leave little code. Revisit the estimates after Stages 0 and 1.

### Files and ownership

<details>
<summary>All branches by crate</summary>

| Owner             | Files | Production | Tests  | Docs  | Total  |
|-------------------|------:|-----------:|-------:|------:|-------:|
| Repository root   |     1 |          0 |      0 |    30 |     30 |
| ryft              |     5 |        305 |    250 |   145 |    700 |
| ryft-core         |     9 |        490 |  1,235 |   215 |  1,940 |
| ryft-cuda         |    20 |      3,105 |  5,555 | 1,265 |  9,925 |
| ryft-experimental |    18 |          0 |  5,355 |   415 |  5,770 |
| ryft-experiments  |     5 |         15 |  1,675 |   190 |  1,880 |
| ryft-inference    |    19 |      3,845 |  8,020 | 1,385 | 13,250 |
| ryft-kernels      |    24 |      4,855 |  9,060 | 1,995 | 15,910 |
| ryft-macros       |     6 |        145 |    300 |   145 |    590 |
| ryft-macros-tests |     4 |          0 |    495 |     0 |    495 |
| ryft-models       |     6 |        540 |    995 |   255 |  1,790 |
| ryft-mosaic       |    12 |        945 |  2,515 |   445 |  3,905 |
| ryft-pjrt         |     6 |        340 |    750 |   150 |  1,240 |
| ryft-triton       |     8 |      1,345 |  2,775 |   590 |  4,710 |
| ryft-xla          |    21 |      3,115 |  7,705 | 1,470 | 12,290 |
| Total             |   164 |     19,045 | 46,685 | 8,695 | 74,425 |

</details>

<details>
<summary>Production, test and documentation lines for each of the 164 destination files</summary>

Crate paths are relative to `crates/`. The standalone `README.md` is at the repository root.
**Existing** identifies 120 files in this checkout. **New** marks 30 proposed files. **Planned** marks 14
future destinations owned by the inference plan. For those files, only the changes needed here count. Names and
module boundaries are provisional, especially in later stages. Each letter identifies a [work item](#work-by-stage).

| Destination                                           | Status   | Items             | Prod. | Tests | Docs | Total |
|-------------------------------------------------------|----------|-------------------|------:|------:|-----:|------:|
| `README.md`                                           | Existing | D E J M           |     0 |     0 |   30 |    30 |
| `ryft/CHANGELOG.md`                                   | Existing | E–G               |     0 |     0 |   15 |    15 |
| `ryft/Cargo.toml`                                     | Existing | E                 |     5 |     0 |    0 |     5 |
| `ryft/examples/bounded_workers.rs`                    | New      | E G H             |   200 |   165 |   90 |   455 |
| `ryft/examples/paged_decode/kernels.rs`               | Existing | F                 |    65 |     0 |   20 |    85 |
| `ryft/examples/paged_decode/main.rs`                  | Existing | F                 |    35 |    85 |   20 |   140 |
| `ryft-core/CHANGELOG.md`                              | Existing | C G H P           |     0 |     0 |   20 |    20 |
| `ryft-core/src/compilation/functions.rs`              | Existing | C                 |    55 |   180 |   25 |   260 |
| `ryft-core/src/programs/effects.rs`                   | Existing | G H               |   115 |   255 |   70 |   440 |
| `ryft-core/src/programs/references/analysis.rs`       | Existing | G H               |   100 |   230 |   30 |   360 |
| `ryft-core/src/programs/references/discharge.rs`      | Existing | G H               |    45 |   125 |   15 |   185 |
| `ryft-core/src/programs/references/operations.rs`     | Existing | G H               |    35 |   100 |   10 |   145 |
| `ryft-core/src/programs/regions.rs`                   | Existing | P                 |    40 |    85 |   15 |   140 |
| `ryft-core/src/programs/serialization.rs`             | Existing | G H               |    40 |   115 |   15 |   170 |
| `ryft-core/src/programs/transforms.rs`                | Existing | P                 |    60 |   145 |   15 |   220 |
| `ryft-cuda/CHANGELOG.md`                              | Existing | F I N O           |     0 |     0 |   20 |    20 |
| `ryft-cuda/README.md`                                 | Existing | E–G I N O         |     0 |     0 |  225 |   225 |
| `ryft-cuda/src/artifacts.rs`                          | Existing | I N O             |   195 |   420 |   65 |   680 |
| `ryft-cuda/src/drivers.rs`                            | Existing | I N O             |   505 |   915 |  150 | 1,570 |
| `ryft-cuda/src/errors.rs`                             | Existing | I N O             |    60 |   120 |   20 |   200 |
| `ryft-cuda/src/ffi.rs`                                | Existing | I N O             |   230 |   135 |   70 |   435 |
| `ryft-cuda/src/graphs.rs`                             | New      | N                 |   250 |   355 |   85 |   690 |
| `ryft-cuda/src/kernels/cutile/compiler.rs`            | Existing | F                 |    25 |    75 |   10 |   110 |
| `ryft-cuda/src/kernels/cutile/lowering/memory.rs`     | Existing | E–H               |   105 |   285 |   35 |   425 |
| `ryft-cuda/src/kernels/cutile/lowering/mod.rs`        | Existing | F J K             |   160 |   350 |   40 |   550 |
| `ryft-cuda/src/kernels/cutile/mod.rs`                 | Existing | F J               |    20 |   130 |   10 |   160 |
| `ryft-cuda/src/kernels/mod.rs`                        | Existing | O                 |     5 |     0 |    5 |    10 |
| `ryft-cuda/src/kernels/peers.rs`                      | New      | O                 |   240 |   285 |   60 |   585 |
| `ryft-cuda/src/launchers.rs`                          | Existing | I N O             |   335 |   690 |  110 | 1,135 |
| `ryft-cuda/src/launches.rs`                           | Existing | I N O             |   160 |   355 |   55 |   570 |
| `ryft-cuda/src/lib.rs`                                | Existing | I N O             |    30 |     0 |   55 |    85 |
| `ryft-cuda/src/peers.rs`                              | New      | O                 |   310 |   450 |   95 |   855 |
| `ryft-cuda/src/xla/cutile.rs`                         | Existing | N                 |    25 |    85 |   10 |   120 |
| `ryft-cuda/src/xla/mod.rs`                            | Existing | A I N O           |   380 |   750 |  120 | 1,250 |
| `ryft-cuda/src/xla/pjrt.rs`                           | Existing | N O               |    70 |   155 |   25 |   250 |
| `experimental/Cargo.toml`                             | Existing | B O               |     0 |    20 |    0 |    20 |
| `experimental/README.md`                              | Existing | A B D–K N–P       |     0 |     0 |  415 |   415 |
| `experimental/benchmarks/megakernel_trace.py`         | New      | A B F N           |     0 |   380 |    0 |   380 |
| `experimental/src/kernels/attention_xla.rs`           | Existing | F                 |     0 |    75 |    0 |    75 |
| `experimental/src/kernels/benchmarks.rs`              | Existing | A F               |     0 |   165 |    0 |   165 |
| `experimental/src/kernels/blocks.rs`                  | New      | K                 |     0 |   510 |    0 |   510 |
| `experimental/src/kernels/cache.rs`                   | New      | D                 |     0 |   415 |    0 |   415 |
| `experimental/src/kernels/execution.rs`               | Existing | A D F N           |     0 |   375 |    0 |   375 |
| `experimental/src/kernels/megakernel.rs`              | Existing | A B F N           |     0 |   365 |    0 |   365 |
| `experimental/src/kernels/mod.rs`                     | Existing | A D–K N–P         |     0 |    60 |    0 |    60 |
| `experimental/src/kernels/outlining.rs`               | New      | P                 |     0 |   190 |    0 |   190 |
| `experimental/src/kernels/peers.rs`                   | New      | O                 |     0 |   515 |    0 |   515 |
| `experimental/src/kernels/projections.rs`             | New      | J                 |     0 |   285 |    0 |   285 |
| `experimental/src/kernels/qualification.rs`           | Existing | D F               |     0 |   255 |    0 |   255 |
| `experimental/src/kernels/queues.rs`                  | New      | G–I               |     0 |   740 |    0 |   740 |
| `experimental/src/kernels/replay.rs`                  | New      | N                 |     0 |   360 |    0 |   360 |
| `experimental/src/kernels/timeline.rs`                | New      | A B N             |     0 |   300 |    0 |   300 |
| `experimental/src/kernels/workers.rs`                 | New      | E F               |     0 |   345 |    0 |   345 |
| `ryft-experiments/Cargo.toml`                         | Existing | B M               |    10 |     0 |    0 |    10 |
| `ryft-experiments/README.md`                          | Existing | B J K M O         |     0 |     0 |  190 |   190 |
| `ryft-experiments/src/bin/inkling2_decode.rs`         | New      | B J K M           |     0 |   440 |    0 |   440 |
| `ryft-experiments/src/inkling2_decode/mod.rs`         | New      | B D J K M–O       |     0 | 1,235 |    0 | 1,235 |
| `ryft-experiments/src/lib.rs`                         | Existing | B                 |     5 |     0 |    0 |     5 |
| `ryft-inference/CHANGELOG.md`                         | Planned  | C D L–O           |     0 |     0 |   30 |    30 |
| `ryft-inference/Cargo.toml`                           | Planned  | D N O             |    20 |     0 |    0 |    20 |
| `ryft-inference/README.md`                            | Planned  | C D L–O           |     0 |     0 |  215 |   215 |
| `ryft-inference/src/conformance.rs`                   | Planned  | C L M O           |     0 |   740 |    0 |   740 |
| `ryft-inference/src/engines.rs`                       | Planned  | M                 |    20 |   155 |   10 |   185 |
| `ryft-inference/src/executors.rs`                     | Planned  | C L–O             |   240 |   520 |   85 |   845 |
| `ryft-inference/src/rollouts.rs`                      | Planned  | M                 |    10 |   105 |    5 |   120 |
| `ryft-inference/src/scheduling.rs`                    | Planned  | L M               |   115 |   325 |   30 |   470 |
| `ryft-inference/src/speculation.rs`                   | Planned  | M                 |    10 |   120 |    5 |   135 |
| `ryft-inference/src/states.rs`                        | Planned  | C D K M           |   155 |   465 |   55 |   675 |
| `ryft-inference/src/xla/execution.rs`                 | Planned  | C D L–O           |   410 |   905 |  125 | 1,440 |
| `ryft-inference/src/xla/megakernels/attention.rs`     | New      | D F J             |   465 |   660 |  140 | 1,265 |
| `ryft-inference/src/xla/megakernels/blocks.rs`        | New      | K                 |   345 |   440 |   85 |   870 |
| `ryft-inference/src/xla/megakernels/experts.rs`       | New      | K                 |   285 |   370 |   70 |   725 |
| `ryft-inference/src/xla/megakernels/mod.rs`           | New      | D J K M–P         |   625 | 1,095 |  195 | 1,915 |
| `ryft-inference/src/xla/megakernels/steps.rs`         | New      | K                 |   315 |   405 |   80 |   800 |
| `ryft-inference/src/xla/mod.rs`                       | Planned  | B–D L–O           |   180 |   270 |   65 |   515 |
| `ryft-inference/src/xla/profiles.rs`                  | Planned  | B L–P             |   380 |   750 |  110 | 1,240 |
| `ryft-inference/src/xla/states.rs`                    | Planned  | C D K M           |   270 |   695 |   80 | 1,045 |
| `ryft-kernels/CHANGELOG.md`                           | Existing | D–K P             |     0 |     0 |   45 |    45 |
| `ryft-kernels/README.md`                              | Existing | D–K P             |     0 |     0 |  390 |   390 |
| `ryft-kernels/src/authoring/mod.rs`                   | Existing | G H               |    55 |   115 |   20 |   190 |
| `ryft-kernels/src/authoring/references.rs`            | Existing | G H               |   115 |   225 |   45 |   385 |
| `ryft-kernels/src/calls.rs`                           | Existing | D G H P           |   145 |   345 |   45 |   535 |
| `ryft-kernels/src/compilation.rs`                     | Existing | D F–I O           |   265 |   580 |   90 |   935 |
| `ryft-kernels/src/grids.rs`                           | Existing | E H               |    85 |   220 |   30 |   335 |
| `ryft-kernels/src/indexing.rs`                        | Existing | E                 |    40 |   110 |   15 |   165 |
| `ryft-kernels/src/initialization.rs`                  | Existing | E G H             |   415 |   955 |  115 | 1,485 |
| `ryft-kernels/src/interpretation.rs`                  | Existing | G H               |   235 |   470 |   70 |   775 |
| `ryft-kernels/src/lib.rs`                             | Existing | D E G H J P       |    40 |     0 |   65 |   105 |
| `ryft-kernels/src/mappings.rs`                        | Existing | E                 |   180 |   345 |   60 |   585 |
| `ryft-kernels/src/memory.rs`                          | Existing | G H               |   325 |   600 |  100 | 1,025 |
| `ryft-kernels/src/operations.rs`                      | Existing | G H               |   220 |   310 |   75 |   605 |
| `ryft-kernels/src/regions/attention.rs`               | New      | D F J             |   395 |   630 |  115 | 1,140 |
| `ryft-kernels/src/regions/experts.rs`                 | New      | K                 |   305 |   390 |   95 |   790 |
| `ryft-kernels/src/regions/mod.rs`                     | New      | D J K             |   190 |   305 |   60 |   555 |
| `ryft-kernels/src/regions/normalization.rs`           | New      | J K               |   185 |   325 |   50 |   560 |
| `ryft-kernels/src/regions/projections.rs`             | New      | J K               |   295 |   400 |   95 |   790 |
| `ryft-kernels/src/scheduling.rs`                      | Existing | G H               |   405 |   740 |  105 | 1,250 |
| `ryft-kernels/src/serialization.rs`                   | Existing | G H               |   135 |   280 |   35 |   450 |
| `ryft-kernels/src/tasks.rs`                           | New      | G H               |   440 |   710 |  150 | 1,300 |
| `ryft-kernels/src/transforms.rs`                      | Existing | D G H P           |   100 |   330 |   35 |   465 |
| `ryft-kernels/src/validation.rs`                      | Existing | D E G H P         |   285 |   675 |   90 | 1,050 |
| `ryft-macros/CHANGELOG.md`                            | Existing | G H               |     0 |     0 |   10 |    10 |
| `ryft-macros/README.md`                               | Existing | G H               |     0 |     0 |   55 |    55 |
| `ryft-macros/src/kernels/capabilities.rs`             | Existing | G H               |    40 |    85 |   10 |   135 |
| `ryft-macros/src/kernels/mod.rs`                      | Existing | G H               |    40 |    75 |   10 |   125 |
| `ryft-macros/src/kernels/views.rs`                    | Existing | G H               |    65 |   140 |   15 |   220 |
| `ryft-macros/src/lib.rs`                              | Existing | G H               |     0 |     0 |   45 |    45 |
| `ryft-macros-tests/tests/kernels/error_bodies.rs`     | Existing | G H               |     0 |    80 |    0 |    80 |
| `ryft-macros-tests/tests/kernels/error_bodies.stderr` | Existing | G H               |     0 |    85 |    0 |    85 |
| `ryft-macros-tests/tests/kernels/mod.rs`              | Existing | G                 |     0 |     5 |    0 |     5 |
| `ryft-macros-tests/tests/kernels/tasks.rs`            | New      | G H               |     0 |   325 |    0 |   325 |
| `ryft-models/CHANGELOG.md`                            | Existing | D J K             |     0 |     0 |   15 |    15 |
| `ryft-models/README.md`                               | Existing | D J K             |     0 |     0 |   70 |    70 |
| `ryft-models/src/experts.rs`                          | Existing | K                 |    95 |   190 |   30 |   315 |
| `ryft-models/src/inkling2/decoder.rs`                 | Existing | D J K             |   315 |   610 |   90 | 1,015 |
| `ryft-models/src/inkling2/mod.rs`                     | Existing | D K               |    20 |     0 |   20 |    40 |
| `ryft-models/src/layers.rs`                           | Existing | J K               |   110 |   195 |   30 |   335 |
| `ryft-mosaic/CHANGELOG.md`                            | Existing | F J K N           |     0 |     0 |   20 |    20 |
| `ryft-mosaic/README.md`                               | Existing | E F J K N         |     0 |     0 |  115 |   115 |
| `ryft-mosaic/src/kernels/gpu/authoring.rs`            | Existing | K                 |    45 |    95 |   15 |   155 |
| `ryft-mosaic/src/kernels/gpu/lowering.rs`             | Existing | F J K             |   165 |   385 |   55 |   605 |
| `ryft-mosaic/src/kernels/gpu/lowering/arrays.rs`      | Existing | F J               |   100 |   220 |   25 |   345 |
| `ryft-mosaic/src/kernels/gpu/lowering/memory.rs`      | Existing | E F               |    80 |   195 |   25 |   300 |
| `ryft-mosaic/src/kernels/gpu/lowering/mma.rs`         | Existing | J K               |   125 |   250 |   40 |   415 |
| `ryft-mosaic/src/kernels/gpu/lowering/tmem.rs`        | Existing | K                 |    65 |   165 |   20 |   250 |
| `ryft-mosaic/src/kernels/gpu/lowering/validation.rs`  | Existing | F–H               |   130 |   315 |   40 |   485 |
| `ryft-mosaic/src/kernels/gpu/mod.rs`                  | Existing | E–H J K           |   105 |   435 |   35 |   575 |
| `ryft-mosaic/src/kernels/gpu/synchronization.rs`      | Existing | F K               |    85 |   265 |   30 |   380 |
| `ryft-mosaic/src/xla.rs`                              | Existing | F N               |    45 |   190 |   25 |   260 |
| `ryft-pjrt/CHANGELOG.md`                              | Existing | A C N O           |     0 |     0 |   20 |    20 |
| `ryft-pjrt/src/buffers.rs`                            | Existing | C                 |    35 |   100 |   15 |   150 |
| `ryft-pjrt/src/events.rs`                             | Existing | A C               |    40 |   100 |   15 |   155 |
| `ryft-pjrt/src/extensions/ffi/handlers.rs`            | Existing | N                 |    40 |   100 |   15 |   155 |
| `ryft-pjrt/src/extensions/profiler.rs`                | Existing | A                 |    20 |    35 |   10 |    65 |
| `ryft-pjrt/src/programs.rs`                           | Existing | A C N O           |   205 |   415 |   75 |   695 |
| `ryft-triton/CHANGELOG.md`                            | Existing | E–I N             |     0 |     0 |   30 |    30 |
| `ryft-triton/README.md`                               | Existing | E–I N             |     0 |     0 |  145 |   145 |
| `ryft-triton/src/kernels/compiler.rs`                 | Existing | F–I               |   125 |   300 |   35 |   460 |
| `ryft-triton/src/kernels/lowering/arrays.rs`          | Existing | F J K             |   230 |   440 |   65 |   735 |
| `ryft-triton/src/kernels/lowering/memory.rs`          | Existing | E–H               |   500 |   865 |  145 | 1,510 |
| `ryft-triton/src/kernels/lowering/mod.rs`             | Existing | E–H J K           |   295 |   660 |   90 | 1,045 |
| `ryft-triton/src/kernels/mod.rs`                      | Existing | E–I               |   120 |   310 |   50 |   480 |
| `ryft-triton/src/xla.rs`                              | Existing | I N               |    75 |   200 |   30 |   305 |
| `ryft-xla/CHANGELOG.md`                               | Existing | A C D F H I L N–P |     0 |     0 |   50 |    50 |
| `ryft-xla/README.md`                                  | Existing | A C D F H L N–P   |     0 |     0 |  355 |   355 |
| `ryft-xla/src/compilation/analysis.rs`                | Existing | P                 |    85 |   220 |   25 |   330 |
| `ryft-xla/src/compilation/functions.rs`               | Existing | C D P             |   130 |   310 |   45 |   485 |
| `ryft-xla/src/compilation/keys.rs`                    | Existing | L N–P             |   110 |   310 |   40 |   460 |
| `ryft-xla/src/compilation/options.rs`                 | Existing | L N P             |   105 |   225 |   30 |   360 |
| `ryft-xla/src/compilation/persistence.rs`             | Existing | D N–P             |    95 |   440 |   35 |   570 |
| `ryft-xla/src/compilation/profiling.rs`               | Existing | A B               |    60 |   125 |   25 |   210 |
| `ryft-xla/src/distributed.rs`                         | Existing | O                 |    75 |   160 |   20 |   255 |
| `ryft-xla/src/execution.rs`                           | Existing | A C D M–O         |   370 | 1,095 |  110 | 1,575 |
| `ryft-xla/src/kernels/compilation.rs`                 | Existing | D F H I L N–P     |   335 |   830 |  110 | 1,275 |
| `ryft-xla/src/kernels/distributed.rs`                 | Existing | O                 |    95 |   210 |   35 |   340 |
| `ryft-xla/src/kernels/mod.rs`                         | Existing | D H L N–P         |   135 |   265 |   75 |   475 |
| `ryft-xla/src/kernels/outlining.rs`                   | New      | P                 |   385 |   730 |  120 | 1,235 |
| `ryft-xla/src/kernels/peers.rs`                       | New      | O                 |   215 |   375 |   75 |   665 |
| `ryft-xla/src/kernels/staging.rs`                     | Existing | D J K P           |   250 |   580 |   75 |   905 |
| `ryft-xla/src/kernels/tuning.rs`                      | Existing | F K–M             |   205 |   445 |   70 |   720 |
| `ryft-xla/src/lib.rs`                                 | Existing | N–P               |    15 |     0 |   15 |    30 |
| `ryft-xla/src/lowering/programs.rs`                   | Existing | C D N             |    95 |   355 |   35 |   485 |
| `ryft-xla/src/operations/composites.rs`               | Existing | D J K P           |   105 |   515 |   40 |   660 |
| `ryft-xla/src/sessions/runtimes.rs`                   | Existing | C N O             |   250 |   515 |   85 |   850 |

</details>
