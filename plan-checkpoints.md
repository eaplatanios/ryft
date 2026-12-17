# Ryft Checkpointing Roadmap

**Start with Phase A.** A training job should be able to react to a preemption notice on one process, save one
consistent step within a host memory budget and resume from the last complete checkpoint after an interruption. I
estimate **5,450 additional lines** for this milestone, including tests and documentation.

Covering the full roadmap takes about **32,400 additional lines**. The native features through Phase D account for
**20,450 lines**. Multi-tier recovery adds **4,700** and Orbax interchange adds **7,250**. Choose those two
independently based on deployment and migration needs.

[Size](#implementation-size) · [Coordination](#a-coordination-and-memory) · [Background](#b-background-operations) ·
[Restore](#c-restore-and-editing) · [Storage](#d-storage-and-throughput) · [Recovery](#e-multi-tier-recovery) ·
[Orbax](#f-orbax-interchange) · [Verification](#verification)

## Scope and Starting Point

This plan covers the capability gaps identified against [Orbax Checkpoint 0.12.13][release] and its [V1 API][v1],
including selected legacy transformations and deployment features. Use the same model, optimizer and loader state to
compare observable behavior. Keep Ryft's typed handlers, Rust ownership rules and explicit placement. Python object
reconstruction, cloud control planes and an independent implementation of TensorStore fall outside this estimate.

The [current crate](crates/ryft-checkpoints/README.md) already publishes checkpoints atomically, loads selected
parameters, converts data types, saves distributed shards and restores them on a different mesh. Both `Context` and
`Checkpointer` support background saves and loads of `state`. The [`test_inkling2_trainer_save` test][trainer] compares
two updates after restoration with an uninterrupted run. Reuse those paths and extend their tests.

Keep `safetensors` as the default format. Preserve the existing `zarr`, `object-store` and `xla` feature boundaries and
the host-only build. Keep ordinary saves independent of a coordination service, compression library, Python installation
or TensorStore build. Add public configuration only where callers have a meaningful choice.

## Implementation Size

These are **cumulative** estimates. Choose a row to see the size of stopping there. The range covers all three
categories combined.

| Through phase                | Production | Docs  | Tests  | Total  | Total range   |
|------------------------------|-----------:|------:|-------:|-------:|--------------:|
| A · First milestone          |      1,850 |   700 |  2,900 |  5,450 |   4,400–7,100 |
| A–B · Training workflow      |      3,050 | 1,175 |  4,675 |  8,900 |  7,100–11,700 |
| A–C · Restore and editing    |      4,950 | 1,900 |  7,275 | 14,125 | 11,000–19,300 |
| A–D · Native features        |      7,300 | 2,675 | 10,475 | 20,450 | 15,500–28,800 |
| A–E · With recovery tiers    |      9,000 | 3,275 | 12,875 | 25,150 | 18,500–37,300 |
| A–F · With Orbax interchange |     11,850 | 4,225 | 16,325 | 32,400 | 22,900–51,800 |

### What the Counts Include

Count nonblank lines, following the [inference plan](plan-inference.md#21-implementation-size-estimate). Count each line
once. Estimate additional maintained lines after replacing existing code. Exclude moved lines, deleted code, generated
bindings, lockfiles, vendored dependencies, binary fixtures and this plan.

- **Production** includes implementation, public exports, supporting runtime changes, build glue, native wrappers and
  the optional conversion tool. Include ordinary code comments with their surrounding code.
- **Documentation** includes `///` and `//!` lines outside tests, including doctests, plus changes to READMEs, guides
  and operating instructions.
- **Tests** include colocated `#[cfg(test)]` modules, integration tests, fixtures created in code, executable examples,
  benchmarks and verification scripts. The baseline below covers the crate only. The estimates include affected
  workspace callers.

At commit `814492a202`, I counted the following lines in `crates/ryft-checkpoints/src` and the crate README. Classify
each file from its top-level `#[cfg(test)]` marker onward as tests. The component rows are included in the total. The
[facade example](crates/ryft/examples/checkpoints/hugging_face.rs) adds 81 test lines outside this baseline.

| Existing code                      | Production | Docs  | Tests |
|------------------------------------|-----------:|------:|------:|
| Whole crate including README       |      6,679 | 3,448 | 7,035 |
| Management                         |        874 |   495 | 1,255 |
| Saving and loading                 |        375 |   260 |   674 |
| XLA handler and distributed shards |        644 |   138 |   645 |
| File systems                       |        903 |   288 |   671 |
| Zarr                               |        977 |   226 |   703 |
| Safetensors                        |        497 |   136 |   432 |

With 360 nonblank README lines included, the crate has about 1.05 test lines and 0.52 documentation lines per production
line. The plan allows about 1.38 test lines and 0.36 documentation lines per production line. More work now involves
failure injection, multiple processes and independent readers. Existing guides and public abstractions cover much of the
explanation.

### Incremental Estimates

Add the phase rows to get the total. The next table breaks the same figures down by work item. Treat the item counts as
planning estimates rounded to 25 lines. The low and high percentages apply to each category in that phase. Sum the
unrounded results before rounding to the nearest 100 lines. The full range is roughly 8,300–19,100 production lines,
3,000–6,700 documentation lines and 11,600–26,000 test lines. The endpoints reflect uncertainty in scope and
implementation choices.

| Phase                       | Production | Docs | Tests | Total | Low | High |
|-----------------------------|-----------:|-----:|------:|------:|----:|-----:|
| A · Coordination and memory |      1,850 |  700 | 2,900 | 5,450 | 80% | 130% |
| B · Background operations   |      1,200 |  475 | 1,775 | 3,450 | 80% | 135% |
| C · Restore and editing     |      1,900 |  725 | 2,600 | 5,225 | 75% | 145% |
| D · Storage and throughput  |      2,350 |  775 | 3,200 | 6,325 | 70% | 150% |
| E · Multi-tier recovery     |      1,700 |  600 | 2,400 | 4,700 | 65% | 180% |
| F · Orbax interchange       |      2,850 |  950 | 3,450 | 7,250 | 60% | 200% |

| ID  | Work                                      | Production | Docs | Tests | Total |
|-----|-------------------------------------------|-----------:|-----:|------:|------:|
| A1  | Statistics and recovery benchmarks        |        250 |  100 |   450 |   800 |
| A2  | Shared decisions and preemption           |        450 |  175 |   700 | 1,325 |
| A3  | Collective errors and restart             |        350 |  125 |   600 | 1,075 |
| A4  | Retention policies                        |        200 |  100 |   300 |   600 |
| A5  | Shared byte budgets and streaming         |        600 |  200 |   850 | 1,650 |
| B1  | Owned named saves and grouped loads       |        400 |  175 |   550 | 1,125 |
| B2  | Cooperative cancellation                  |        350 |  125 |   550 | 1,025 |
| B3  | Background step deletion                  |        250 |  100 |   400 |   750 |
| B4  | Lazy history and read-only discovery      |        200 |   75 |   275 |   550 |
| C1  | Restore from metadata and placement       |        400 |  175 |   500 | 1,075 |
| C2  | Shape changes and transformations         |        550 |  200 |   750 | 1,500 |
| C3  | Staged partial saves                      |        500 |  175 |   650 | 1,325 |
| C4  | Individual entry deletion and replacement |        450 |  175 |   700 | 1,325 |
| D1  | Chunk layout and Zstandard                |        450 |  175 |   650 | 1,275 |
| D2  | Indexed Zarr shards                       |        700 |  200 |   900 | 1,800 |
| D3  | Replica balancing and process subsets     |        650 |  200 |   900 | 1,750 |
| D4  | Transfer scheduling and pinned memory     |        550 |  200 |   750 | 1,500 |
| E1  | Local snapshots and replication           |        850 |  275 | 1,150 | 2,275 |
| E2  | Durable promotion and recovery            |        850 |  325 | 1,250 | 2,425 |
| F1  | Orbax conversion and reference fixtures   |        400 |  175 |   550 | 1,125 |
| F2  | Optional TensorStore and OCDBT backend    |      1,500 |  450 | 1,650 | 3,600 |
| F3  | Native Orbax metadata and interchange     |        950 |  325 | 1,250 | 2,525 |

The production estimates use the existing implementations as size comparisons. B1 is about the size of today's save and
load code together. D1 and D2 combined are slightly larger than the Zarr implementation. E assumes an existing
replication transport. F assumes a supported TensorStore library and a narrow set of Orbax layouts. The low estimates
assume existing interfaces suffice. The high estimates allow for changes to storage contracts, transfer ownership,
distributed recovery and native packaging. They exclude building a replication service or database.

### Delivery Order

Each work item can be reviewed separately and includes a check for completion. The first item that needs shared code
covers its cost. Ship A first. B and C can then overlap with D. Start F1 as soon as an actual interchange fixture is
available.

| Work | Prerequisites      | Decision before expanding scope                                     |
|------|--------------------|---------------------------------------------------------------------|
| A    | Current crate      | Start with A1, then A2 before A3. A4 and A5 can proceed separately. |
| B    | A2, A3, A5         | Retain the existing synchronous and borrowed entry points.          |
| C    | A3, A5             | Grouped inspection needs B1. C4 needs B3 and C3.                    |
| D    | A                  | D2 builds on D1. D3 and D4 can proceed separately.                  |
| E    | A, B1–B3, D3       | Confirm a replication transport and a recovery target.              |
| F    | F1 can start alone | F2 needs A5. F3 needs C1, C2, F1 and F2.                            |

## A. Coordination and Memory

### A1. Measure Checkpoint Costs

Add opt-in statistics at the existing [save][saving], [load][loading], publication and retention boundaries. Record the
step, outcome, blocking time on the caller, completion time, time waiting at barriers, bytes read and written, request
counts, temporary storage and peak bytes held by Ryft. Distinguish a skipped step from a failed save. Collect once per
operation and keep callbacks outside locks.

**Verify** with a fake clock and the existing recording file system. Reconcile byte counts with actual ranges, including
a failed upload. Benchmark the current implementation on the [workload matrix](#verification) before enabling new
behavior. Publish the measurement recipe with the counters.

### A2. Make One Save Decision Across Processes

Extend [process coordination][processes] with the smallest operation needed to exchange proposals and return a shared
outcome. Reuse the local barrier and the [XLA runtime's key-value store][xla]. A wait alone cannot carry a decision.
Scope keys by run, attempt and monotonically increasing round, including skipped steps. Reject mismatched step numbers
and participant sets before touching the destination.

For a shared run, all participants propose a step. Combine preemption notices from any participant, use the primary's
clock and evaluate the policy once. Distribute the decision and, after publication, the same retention result. Keep
`should_save` a local advisory query. Document why using it to skip a collective save on just one process can strand
peers. Let the scheduler call `PreemptionSignal::notify` without performing I/O in a signal handler. Show how to enable
`PreemptionCheckpointingPolicy`, wait for the last save and stop before the scheduler deadline. Preserve independent
runs and single-process decisions.

**Verify** with two participants whose clocks disagree, just one preemption notice, a nonzero primary, a pending save,
forced and duplicate steps, and repeated skips. Every participant observes the same outcome. Surviving processes report
a missing peer within the configured timeout. Compare with Orbax's [continuous policy][decisions] and [preemption
support][preemption].

### A3. Propagate Failures and Recover Safely

Use A2's rounds to report preparation, write, publication, finalization and pruning failures. Record the first cause and
any cleanup error. A failure before publication must leave the previous finalized step usable when saving to a fresh
path. A failure after publication can leave the new step visible. Reload the finalized history before reporting that
outcome. Preserve the warning that an explicit overwrite can remove the previous checkpoint before a failed save.

If a participant disappears, stop the shared attempt after a bounded wait. Reopen under a fresh attempt identifier and
reconcile from storage. Do not retry a barrier round with uncertain membership.

**Verify** by interrupting each phase in both publication modes, killing a writer, failing the primary after publication
and restarting with stale coordination keys. Check visible files and history on every surviving participant. Repeat the
next two training updates from the recovered state.

### A4. Complete the Retention Policies

In [management][management], add explicit step selection (`CustomSteps`), a trailing time window (`LatestDuration`) and
selection nearest to periodic targets (`EveryNStepsClosest`). Add interval limits and a minimum spacing mode to
`EveryNSteps`. Allow `BestN` to rank by a derived metric. Reuse the existing policy composition to offer the target
steps plus the two newest recovery steps as an explicit preset. Keep `PreserveAll` as the default.

**Verify** exact boundaries, ties, sparse steps, duplicate nearest selections, clock reversal, missing or nonfinite
metrics, zero limits and composition. Document the time source and tie rule for each policy. Keep the newest step
regardless of policy output. Compare survivor lists with [Orbax's retention policies][retention] on shared inputs.

### A5. Bound Temporary Host Memory

Introduce shared limits for reads, writes and device transfers on the [context][contexts]. Account for simultaneous
buffers across workers, including conversion, multipart uploads, staged reads and codec scratch space. Reserve the full
working set of one unit of work before holding its buffers. Split oversized units where possible and reject impossible
limits before waiting. Release reservations on success, error, cancellation and panic.

Extend the independent [XLA save path][xla] to stream bounded pieces using the existing [format interfaces][formats].
Keep the whole-array fallback when it fits. Separate temporary host allocations from model memory, final outputs and
storage owned by third-party libraries. Preserve the [buffer donation guidance][background].

**Verify** under a limit smaller than one array with parallel loads, a concurrent save, strided ranges and data type
conversion. Exercise backends without partial transfers. Assert the accounted high-water mark and zero outstanding
reservations after failure. Measure actual host and device peaks separately. See [Orbax memory options][options].

## B. Background Operations

### B1. Save and Restore Named Values Together

Keep [`Checkpointables`][saving] available for borrowed values. Add an owned form for background work that moves each
handler and value into the worker. Reuse the same validation, ordering and single publication path for both forms.
Expose `save_checkpointables_async` on `Context` and `Checkpointer` without imposing `Send` or `'static` on synchronous
callers. Match the [Orbax grouped operations][checkpointer] where ownership permits.

For grouped loads, resolve one finalized step and its metadata once. Use typed requests or a scoped reader so that a
model, configuration and loader cursor can each use a different handler. Offer `load_checkpointables` and an
asynchronous variant for owned requests. Keep `load_checkpointable` for a single entry. Keep in-place restoration of
borrowed loaders synchronous. Validate all requested names before mutating a loader and document which changes a handler
cannot roll back.

**Verify** that a worker can outlive the calling scope, mixed handlers run in order, duplicate names fail before writes
and a failed entry prevents publication. Load two entries while a newer step becomes available and prove both came from
the same step. Check a per-process loader against the original process count.

### B2. Cancel Work Before Publication

Add cooperative cancellation to the existing [worker][worker] and save protocol. Let `AsyncResponse` cancel its own
operation and `Checkpointer` cancel a pending save by step. For a canceled load, discard an incomplete owned output.
Check at bounded chunk and phase boundaries. For a shared save, agree on cancellation before anyone leaves a collective.
Give the primary one final decision before publishing. Preserve `Checkpointer`'s `Sync` implementation. An accepted
cancellation removes only this attempt's temporary files. Once publication wins, return a distinct too-late outcome and
leave the checkpoint intact.

**Verify** cancellation before the first write, during upload, while waiting for memory, on either side of publication
and during cleanup failure. Check the cached history, resource release and one-time result delivery. A timeout still
permits a later wait. Dropping a handle still joins its worker. Document how an uninterruptible custom handler affects
latency.

### B3. Delete Steps in the Background

Reuse the [reader tracking and deletion barriers][management] for an explicit background deletion and retention cleanup.
Exclude new readers once deletion starts, wait for existing readers and prevent reuse of that step until cleanup
completes. Remove the publication marker before payload data. Initially serialize mutations with one worker per
checkpointer. Surface failures through the owning handle or `wait` and `close`.

**Verify** a blocked reader, simultaneous retention, an interrupted marker removal, a failed final barrier and reopening
after a crash. Ensure a queued deletion cannot remove a replacement at the same path. State clearly that independent
readers need separate coordination.

### B4. Discover Steps Without Loading Every Record

Extend [step discovery][paths] to find the latest finalized step in descending numeric order, including padded and
prefixed names. Offer read-only inspection without creating the root or cleaning it. Let callers defer the full history
scan until a policy or query needs it. Keep the current eager behavior as the default. Preserve the meaning of
`checkpoints()` by exposing lazy access separately through a fallible query.

**Verify** that incomplete newer steps are skipped, errors reading published metadata are reported and listing a missing
root performs no writes. Count storage requests for a long history. Before the first history-dependent save, compare the
resulting survivor list with an eager checkpointer.

## C. Restore and Editing

### C1. Restore From Metadata

Extend [parameter metadata][metadata] and [loading][loading] to return arrays keyed by their original `ParameterPath`
when the caller has no Rust model definition. Preserve typed loading for callers with a parameterized structure. Store
optional logical mesh axes, partition information and supported container descriptions. Store stable descriptors and
leave device handles in the runtime. Fall back to a path map when metadata cannot identify a container. Reconstruct a
custom Rust type only through a caller-provided structure or importer.

Allow compatible saved placement to be reused explicitly. Require a new placement when topology changes, while
preserving today's host and explicit resharding paths. Expose per-entry metadata through a grouped inspection call that
reuses B1's reader.

**Verify** metadata-only inspection, empty containers, ambiguous names, missing placement, a different mesh and an old
checkpoint with no new fields. Compare path, data type, shape and value with a typed restore. Never reconstruct a Rust
type by executing a name from disk.

### C2. Change Shapes and Transform Parameters

Keep exact shapes as the default. Extend [`ParameterizedOptions`][parameterized] with opt-in same-rank padding and
truncation. Define the retained region as the intersection anchored at the origin and specify the fill value in the
destination data type. Apply existing name mapping before shape validation. Share the range calculation between host and
XLA restores.

Use [importers][importers] for explicit [model transformations][surgery] such as splitting a combined projection,
merging weights from two sources or initializing a missing layer. Add reusable operations only where multiple importers
need them. Document how to skip optimizer state, grow an embedding table and change placement in one load. Compare with
[Orbax's array restore options][pytrees].

**Verify** scalar and empty arrays, expansion and truncation on different axes, conversion, duplicate targets,
incompatible ranks and sharded boundaries. Verify untouched ranges are never read where the format supports range reads.
Check additional bytes decoded for compressed chunks separately.

### C3. Construct a Checkpoint in Stages

Support [partial saving][partial] through a session that owns an unpublished destination. Accept disjoint entries and
parameter subtrees over several calls. Detect collisions before writing. Persist a manifest of complete contributions
and publish exactly once at finalization. Stage parts of a safetensors file separately and stream the final file after
all offsets are known. Zarr can write independent chunks directly when ownership is unambiguous.

Define explicit abort and stale-session cleanup using attempt identifiers. Let a session read its own completed
contributions. Keep unfinished sessions invisible to ordinary discovery and loads. Coordinate all participating writers
and run handler finalization hooks only after publication.

**Verify** that the first call alone publishes nothing. Read the first contribution through the session. Test duplicate
paths, missing parts, repeated finalization, interruption between contributions, abort and cleanup while a second
attempt is active. Compare a staged save with a single save of the same state.

### C4. Edit Published Checkpoints Safely

Support deleting a named checkpointable and replacing selected entries. Reuse C3's manifest and B3's reader protection.
Start with a new destination that copies the untouched entries without decoding them. For same-step edits, update a
generation pointer under an exclusive local writer lock with atomic file replacement or use a conditional object-store
update. The current [file system interface][filesystems] needs a capability for this operation. Fail safely on backends
without it.

A reader pins one generation for its entire load. Retain old data until all tracked readers finish and external readers
have released it. Require explicit cleanup when that cannot be known. Reject removal of the last entry and direct
callers to whole-step deletion. Document which layouts require copying untouched data and how to recover disk space.

**Verify** that readers observe a complete old or new generation. Race two editors, interrupt the pointer update, reopen
after publication and inject a cleanup failure. Confirm rollback keeps referenced chunks and leaves unrelated steps
untouched.

## D. Storage and Throughput

### D1. Choose Chunk Shapes and Add Zstandard

Extend [Zarr][zarr] with optional per-parameter chunk shapes, preferred split axes and a [Zstandard codec][zstd].
Validate the chosen grid against the logical array and byte budget. Keep uncompressed data readable without the codec
feature. Preserve logical byte ranges in [array descriptors][arrays] independently of the compressed file size.

Assign each compressed chunk to one writer. Assemble its contents from staged tiles if necessary. Decode complete
intersecting chunks into bounded buffers, even for short range requests. Limit output to the declared decoded size and
reject unknown codec chains.

**Verify** both directions with an independent Zarr implementation. Cover multiple dimensions, scalar and empty arrays,
edge padding, truncated streams, incorrect sizes, checksums and reads spanning chunk boundaries. Compare cold and warm
reads, compression ratio, host memory and save latency on dense weights and optimizer slots.

### D2. Pack Chunks Into Indexed Zarr Shards

Implement a documented subset of [`sharding_indexed`][sharding] with independently compressed inner chunks and a
validated offset index. Keep logical XLA shards separate from these storage objects. Assign each outer object one
writer. Fetch the index and necessary ranges for a partial read. Account for cached indexes under A5. Define how to
handle fill values and missing chunks without weakening Ryft's corruption checks.

**Verify** index bounds, overlap, checksums, partial final shards, cross-process writes, interrupted multipart uploads
and independent reads. Require fewer stored objects on a many-chunk array and report read amplification after
resharding. Packing chunks within an array cannot combine thousands of separate tiny arrays. Measure that case before
investing in F2.

### D3. Balance Replicas and Select Participants

Extend [tile assignment][shards] to divide large replicated tiles among eligible replicas and distribute small whole
arrays by expected bytes. Keep a single writer for each final byte. Avoid device readback on unselected replicas. Allow
explicit participant subsets with stable process identities and reject any subset missing a required tile or the
primary. Keep process-specific state associated with its original data shard.

**Verify** uneven replicas, a participant with no local data, partial meshes, disabled replica splitting and storage
chunks crossing worker boundaries. Validate the global assignment before writing. Compare per-process byte counts, the
slowest writer and staged bytes with the current assignment.

### D4. Schedule Device Transfers

Use A1 measurements and A5 reservations to [prioritize transfers][performance] that release shared training buffers
early. Offer pinned staging buffers where supported and an ordinary host fallback. Reuse [PJRT buffer
ownership][buffers] so an allocation stays live through the completion event. Keep backend-specific work behind `xla`.
Allow an adaptive limit based on observed peaks, always bounded by the user's explicit cap.

For remote safetensors reads, combine nearby ranges only within an explicit limit on extra bytes. Charge the combined
buffer to A5 and compare request counts and bytes with exact reads. Keep exact reads available for sparse access.

**Verify** cancellation while a copy is outstanding, device errors, buffer reuse, caller drops, fairness under competing
loads and fallback on an unsupported device. Compare blocking time, complete save time, peak device memory and the next
training step with donation enabled. Keep fixed limits as the reproducible baseline.

## E. Multi-Tier Recovery

### E1. Replicate Local Snapshots

Use this phase when a job needs more frequent recovery points than durable storage can sustain. Choose a target for
maximum lost steps and restart time, a local capacity limit and the number of simultaneous node failures to tolerate.
The estimate assumes an existing transport that can copy a file to a peer and acknowledge a verified write. The [GKE
multi-tier guide][gke] describes an example deployment.

Give local snapshots and durable checkpoints separate cadences and retention limits. Each process writes its assigned
tiles and local state to an immutable generation. Record the run, step, attempt, participant set, logical ranges, sizes
and checksums in a manifest. Replicate across independent failure domains. For one-node tolerance, require at least two
verified copies on different nodes for every required byte, including loader state. Announce the generation only after
the coordinator has verified coverage.

Bound replication queues by time, storage and A5's memory limits. Under pressure, skip an optional snapshot or save
directly to durable storage. Keep the last usable generation until a replacement is safe.

**Verify** missing acknowledgments, duplicate messages, stale attempts, full disks, a corrupt replica, loss of the
primary and loss of one node during replication. Check that a surviving majority with a missing tile cannot elect an
incomplete snapshot.

### E2. Promote Snapshots and Choose a Recovery Point

Pin the selected generation while copying it to durable storage in the background. Reuse the normal publication and
retention protocol. Release the pin when copying completes or fails. Report success for the durable tier only after its
commit. A local success must never allow pruning the last durable recovery point.

On restart, collect manifests from the surviving nodes and list durable steps. Agree on the newest complete generation
for the same run that the current job can restore. Verify checksums and fetch missing local tiles from peers. If
verification fails, discard the whole candidate and agree on a fallback. Never combine data from different generations.
Reshard arrays when possible and honor the original process mapping for per-process state. Report incompatible loader
state explicitly.

**Verify** by interrupting promotion, replacing a worker, restarting with a different mesh and losing the entire local
tier. Compare the next batches, optimizer state and losses with an uninterrupted run. Report how many steps were lost
and how long the first successful update took. Measure the training throughput cost at the chosen cadence before
enabling this option for a job.

## F. Orbax Interchange

### F1. Convert Checkpoints Offline

Start with a trusted Python environment pinned to [`orbax-checkpoint==0.12.13`][release] and compatible JAX and
TensorStore versions. Save reference checkpoints with Orbax itself. Cover a standard parameter tree and a named
collection containing model parameters, optimizer slots, a step and metrics. Include sharded arrays, scalars, empty
nodes and names that require escaping.

Convert those checkpoints to safetensors plus a versioned JSON sidecar. Record typed paths, container kinds, data types,
shapes, logical placement and supported metadata. Read them through Ryft's [array readers][arrays] and
[importers][importers]. Implement the reverse conversion through the same schema. Fail with the offending path for
unsupported nodes or a lossy conversion. Keep Python out of normal Ryft builds.

**Verify** both directions in fresh processes. Compare values bit for bit for lossless arrays, typed paths, optimizer
slots, scalar types and metrics. Record the precise versions and commands for regenerating fixtures. If users only need
to migrate released weights or exchange checkpoints occasionally, stop here for **1,125 lines**.

### F2. Integrate TensorStore and OCDBT

First prove that a supported TensorStore build can read a reference [OCDBT store][ocdbt] through a small optional
adapter. Measure build cost, platform support and per-request overhead. If the library cannot be distributed on a
target, keep F1 available there. The estimate covers packaging an existing library on supported targets and excludes
maintaining a fork.

Connect the adapter to [`ArrayFormat`][formats] and [`ArrayCheckpoint`][arrays]. Implement metadata inspection and
bounded range reads first. For writes, isolate each writer's store, merge their indexes after all writers finish and
publish only after the merged store is readable. Keep storage handles, request buffers and completion callbacks alive
until the last operation finishes. Translate errors at the adapter boundary and account for separate library caches.

**Verify** reads and writes against upstream TensorStore on local and remote storage. Exercise concurrent writers, a
failed merge, a corrupt index, shutdown with outstanding requests and an unsupported configuration. Measure file counts
and restore latency for thousands of small arrays. Confirm the default Ryft build has no new native dependency.

### F3. Read and Write Orbax Checkpoints Directly

Use the [Orbax format guide][layout] and F1's fixtures to define the supported combinations. Start with V1 standard
array trees and named entries using Zarr v3 over OCDBT. Add plain Zarr v3 where the pinned reference supports it. Record
read and write support separately for each layout, codec, data type and sharding description. Keep Ryft's default
on-disk layout unchanged.

Identify Orbax roots explicitly. Translate `_CHECKPOINT_METADATA`, per-entry `_METADATA`, `_sharding`, per-process array
metadata and commit markers as required by each layout. Map standard tree nodes to C1's path representation and use C2
for explicit transformations. Support writing the same subset to a new destination. Reject unknown versions, custom
Python nodes, unsupported handlers and codecs with an actionable error before publication.

**Verify** Orbax to Ryft and Ryft to Orbax independently. Load each output with an unmodified reader in a new process.
Compare partial reads, resharding, metrics and a deterministic optimizer update. Include an incomplete directory and a
future metadata version. Publish the tested compatibility matrix with the release. F2 and F3 together add **6,125
lines** beyond the converter.

## Verification

### Workloads and Acceptance Criteria

Record the revision, feature flags, hardware, topology, storage service, array sizes, shard layout, worker count and
memory limits. Use the same inputs and settings for the baseline and candidate. Run correctness checks on every relevant
change. Run the larger cases when the affected feature is available.

| Workload                                       | Required result                                            |
|------------------------------------------------|------------------------------------------------------------|
| Host arrays, local safetensors and Zarr        | Preserve values and metadata, including legacy fixtures.   |
| One array larger than the transfer budget      | Respect the memory cap or fail before waiting.             |
| 10,000 tiny arrays and one large sharded array | Report objects, requests, bytes, time and memory for both. |
| Two CPU processes with separate loader cursors | Agree on every decision and resume the right batch.        |
| XLA with replicated and partitioned arrays     | Restore on a new mesh and measure copies and peak memory.  |
| Local rename and object-store publication      | Read every finalized step after interruption.              |
| Node and tier failures                         | Meet recovery targets or explain any shortfall.            |
| Pinned Orbax and independent Zarr readers      | Verify every advertised layout in both directions.         |

Use deterministic clocks, barriers and fault injection for unit tests. Exercise real processes with deadlines for
collective operations. Include a real remote store before claiming remote performance. Keep destructive tests in
disposable roots. Test accelerated transfers on hardware that supports them and exercise the fallback separately.

Measure caller stall and end-to-end completion separately. Report median and 95th percentile latency, throughput, peak
host and device memory, bytes fetched per byte requested and the time from restart to the next completed update. Repeat
runs to establish baseline variability. Investigate regressions outside that range before changing defaults. A speedup
must preserve the selected durability guarantees and memory limits.

### Checks for Each Change

Run the relevant checks below with a 600-second timeout per command. Start with focused tests. Exercise new optional
dependencies separately as they land. Use supported backend combinations and keep the CPU build available to
contributors.

```sh
timeout 600 cargo test -p ryft-checkpoints --no-default-features --lib
timeout 600 cargo test -p ryft-checkpoints
timeout 600 cargo test -p ryft-checkpoints --features object-store,zarr,xla
timeout 600 cargo test -p ryft-checkpoints --doc --features object-store,zarr,xla
timeout 600 env RUSTDOCFLAGS="-D warnings" cargo doc -p ryft-checkpoints --no-deps --features object-store,zarr,xla
timeout 600 cargo clippy -p ryft-checkpoints --all-targets --features object-store,zarr,xla --no-deps -- -D warnings
timeout 600 cargo +nightly fmt --check -p ryft-checkpoints
timeout 600 cargo check -p ryft --example checkpoints_hugging_face
timeout 600 cargo test -p ryft-experiments --lib test_inkling2_trainer_save
```

Update the crate README, rustdoc, runnable examples and affected callers in the same change as each public contract.
Include feature requirements, memory costs, ownership, failure behavior and recovery instructions where relevant. For
each phase, record which tests ran, which hardware or services were unavailable and which compatibility claims the
results support.

Recount the three line categories after each phase. Revisit the estimates after A1 measures the baseline, D2 establishes
actual storage costs, E1 proves the replication transport and F1 establishes which formats real checkpoints use. Expand
the native adapter only if direct interchange is still worth the additional build and maintenance cost.

[trainer]: crates/ryft-experiments/src/inkling2.rs
[background]: crates/ryft-checkpoints/README.md#saving-and-loading-in-the-background
[buffers]: crates/ryft-pjrt/src/buffers.rs
[saving]: crates/ryft-checkpoints/src/saving.rs
[loading]: crates/ryft-checkpoints/src/loading.rs
[processes]: crates/ryft-checkpoints/src/multiprocessing.rs
[xla]: crates/ryft-checkpoints/src/xla/mod.rs
[management]: crates/ryft-checkpoints/src/management.rs
[contexts]: crates/ryft-checkpoints/src/contexts.rs
[formats]: crates/ryft-checkpoints/src/formats.rs
[worker]: crates/ryft-checkpoints/src/synchronization.rs
[paths]: crates/ryft-checkpoints/src/paths.rs
[metadata]: crates/ryft-checkpoints/src/metadata.rs
[parameterized]: crates/ryft-checkpoints/src/handlers/parameterized.rs
[importers]: crates/ryft-checkpoints/src/importers.rs
[filesystems]: crates/ryft-checkpoints/src/filesystems/mod.rs
[zarr]: crates/ryft-checkpoints/src/zarr.rs
[arrays]: crates/ryft-checkpoints/src/arrays.rs
[shards]: crates/ryft-checkpoints/src/xla/shards.rs

[release]: https://pypi.org/project/orbax-checkpoint/
[v1]: https://orbax.readthedocs.io/en/latest/api_reference/checkpoint.v1.html
[decisions]: https://orbax.readthedocs.io/en/latest/api_reference/checkpoint.v1.training.save_decision_policies.html
[preemption]: https://orbax.readthedocs.io/en/latest/guides/checkpoint/preemption_checkpointing.html
[retention]: https://orbax.readthedocs.io/en/latest/api_reference/checkpoint.v1.training.preservation_policies.html
[options]: https://orbax.readthedocs.io/en/latest/api_reference/checkpoint.v1.options.html
[checkpointer]: https://orbax.readthedocs.io/en/latest/api_reference/checkpoint.v1.training.checkpointer.html
[pytrees]: https://orbax.readthedocs.io/en/latest/guides/checkpoint/v1/checkpointing_pytrees.html
[surgery]: https://orbax.readthedocs.io/en/latest/guides/checkpoint/v1/model_surgery.html
[partial]: https://orbax.readthedocs.io/en/latest/guides/checkpoint/v1/partial_saving.html
[performance]: https://orbax.readthedocs.io/en/latest/guides/checkpoint/v1/maximizing_performance.html
[zstd]: https://extensions.zarr.dev/codecs/zstd/
[sharding]: https://zarr-specs.readthedocs.io/en/latest/v3/codecs/sharding-indexed/index.html
[gke]: https://docs.cloud.google.com/kubernetes-engine/docs/how-to/machine-learning/training/multi-tier-checkpointing
[ocdbt]: https://google.github.io/tensorstore/kvstore/ocdbt/index.html
[layout]: https://orbax.readthedocs.io/en/latest/guides/checkpoint/v1/checkpoint_format.html
