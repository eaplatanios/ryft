**`ryft` Python Utilities**

---

_Inspecting JAX Programs and Comparing Their Behavior with Ryft_

---

Use these utilities to [inspect a JAX program](#scripts), [compare its behavior with Ryft](#comparing-behavior) or
[investigate a difference](#investigating-differentiation). Each comparison checks a specific property, such as the
order of devices in a collective or the values saved for reverse mode differentiation.

## Setup

Start in the repository root. Use `uv` with Python 3.12 or newer. The project pins JAX to 0.12.0.1. Comparisons that
build Rust binaries also need the workspace Rust toolchain. Commands with a time limit use GNU `timeout`.

```bash
cd python
uv sync
```

This creates or updates `python/.venv`. Run the remaining commands from `python/` unless a block specifies a different
starting directory.

## Scripts

List the available JAX programs, then choose a case to print its JAXPR and StableHLO.

```bash
uv run python scripts/inspect_jax_programs.py --list
uv run python scripts/inspect_jax_programs.py --case right_mul_4_2_transpose
```

To check reshapes, give XLA four logical CPU devices. The script compares JAX's StableHLO with the expected MLIR in the
Ryft tests. It reports both exact and normalized matches and exits unsuccessfully if any difference remains after
removing JAX wrapper metadata.

```bash
XLA_FLAGS=--xla_force_host_platform_device_count=4 uv run python scripts/compare_reshape_mlir_with_jax.py
```

## Comparing Behavior

Run the default CPU cases with the pinned JAX build. Use `--list` to see the case IDs or repeat `--case CASE_ID` to
select a subset. The harness prints `PASS` or `FAIL` for each comparison and lists the differences for failed cases.

```bash
uv run python scripts/compare_behavior_with_jax.py
```

The harness compares exact results for matched workloads. For collectives, it also checks the collective family, ordered
groups and axis attributes in StableHLO. Some cases test an intentional difference. For example, both frameworks must
execute the bounded data-dependent prefix eagerly. Ryft must also stage it, while JAX must report a concretization error
during staging.

### Rematerialization Parity

The `rematerialization` suite compares Ryft's `rematerialize` with `jax.checkpoint` on CPU. Its 20 cases ask which
intermediate values reverse mode differentiation saves and which it recomputes.

- Eight cases exercise `nothing_saveable`, `everything_saveable`, `dots_saveable`, `dots_with_no_batch_dims_saveable`,
  `save_only_these_names`, `save_any_names_but_these`, `save_from_both_policies` and
  `save_and_offload_only_these_names`. JAX 0.12.0.1 saves every value under `save_anything_except_these_names`, so the
  suite excludes that policy.
- Nine cases apply `dots_saveable` across a call (a Ryft composite and a `jax.jit` function), a composite with a forward
  mode rule (`jax.custom_jvp`), a condition, a scan, nested scans and a condition in a scan. The last three repeat the
  condition, scan and composite with inputs that carry no gradients.
- Two cases offload compact values in scans. One scan has only known inputs. The other carries state and contains a
  condition in its body.
- The final case nests a checkpoint with a different inner policy.

Each function multiplies and adds small integers. The output, JVP and input gradients are exactly representable in
`F32`, so both frameworks must match the [independent NumPy calculation](src/ryft/jax/rematerialization_testing.py)
exactly. Both staged gradients must contain an optimization barrier and a `dot_general` in StableHLO.

For saved values, the suite compares the count, element counts and bit widths in order of increasing element count. It
ignores the source descriptions. JAX reports the values through the private `jax._src.ad_checkpoint.saved_residuals` and
Ryft through `ryft_core::saved_residuals`.

```bash
# From the repository root:
timeout 300 cargo build -p ryft-experiments --features differential-testing --bin differential_testing

cd python
timeout 300 uv run python scripts/compare_behavior_with_jax.py \
  --suite rematerialization --ryft-binary ../target/debug/differential_testing
```

### Collective Correctness on One Host

The collective suite runs real compiled XLA programs across logical CPU PJRT devices in a single process. It works
without multiple GPUs or nodes, including on DGX Spark. Each participating CPU device receives its own local buffers.
The test waits for execution and host transfers before checking results. JAX runs in a fresh subprocess and the harness
explicitly selects its CPU backend, regardless of the host's available accelerators.

Build the Rust emitter once from the repository root. Then list the collective cases and run them.

```bash
# From the repository root:
timeout 300 cargo build -p ryft-experiments --features differential-testing --bin differential_testing

# From python/:
cd python
uv sync
uv run python scripts/compare_behavior_with_jax.py --suite collectives --list
timeout 300 uv run python scripts/compare_behavior_with_jax.py \
  --suite collectives --ryft-binary ../target/debug/differential_testing
```

Without `--ryft-binary`, the harness uses `cargo run`. Each framework subprocess has a 300-second timeout. `--timeout`
sets a different budget explicitly. A cold build may need a separate build invocation before running the comparisons.
The Rust binary also accepts `--suite collectives`, `--list`, and repeated `--case` arguments for direct investigation.

The suite contains the three original collective workloads and 51 additional experiments described by the shared
[`collective_cases.json`](../crates/ryft-experiments/src/bin/differential_testing/collective_cases.json) manifest. Both
framework emitters consume that manifest. Each backend is checked separately against independent NumPy reference
semantics, so matching wrong results cannot pass. The references assemble participant-local arrays directly. Reverse
mode references compute the transpose of the host linear map on basis vectors. This gives a check independent of both
backends' derivative rules.

| Coverage          | Executed cases                                                                            |
|-------------------|-------------------------------------------------------------------------------------------|
| Participants      | 1, 2, 4, and 8 CPU devices on one-dimensional and 2-by-2 meshes                           |
| Group ordering    | Noncontiguous groups, reversed participant order, and both mesh axes                      |
| Shape changes     | Tiled and untiled all-gather, sum-scatter, and all-to-all                                 |
| Axis selection    | Distinct split and concatenation axes                                                     |
| Reductions        | Sum, mean, min, max, and product                                                          |
| Permutations      | Partial and cyclic permutations, shuffle, and swap axes                                   |
| Other operations  | Axis index and replicated input variation                                                 |
| Transforms        | Batching, JVP, and VJP execution for supported linear collectives, including grouped VJPs |
| Derivative seeds  | Participant-dependent tangent and cotangent seeds                                         |
| Derivative checks | Exact host transpose references and the adjoint inner-product identity                    |

Actual output shapes are checked before participant-local values are flattened. Primal cases with a common direct
lowering also compare ordered collective groups and axis attributes in StableHLO. Product reduction uses a gather plus
local product in JAX, so its cross-framework contract is numerical rather than identical primitive lowering.

These additional experiments use small static `F32` arrays. Keep the core operation tests for coverage of other data
types, validation, dynamic shapes and all-gather's invariant and reduced variation semantics. Add cases to the shared
manifest to extend the execution matrix.

Run the harness tests from `python/` to include the live JAX matrix.

```bash
timeout 300 uv run python -m unittest tests.test_collective_testing tests.test_differential_testing
```

`parallel_ragged_all_to_all` cannot execute on XLA's CPU backend. This is also a JAX limitation: its CPU compilation
fails with `HLO opcode 'ragged-all-to-all' is not supported by XLA:CPU ThunkEmitter`. See [JAX's ragged
lowering](https://github.com/jax-ml/jax/blob/main/jax/_src/lax/parallel.py) and [XLA's CPU opcode
dispatcher](https://github.com/openxla/xla/blob/main/xla/service/cpu/thunk_emitter.cc). Ryft's target validation reports
that restriction before compilation. Core eager/named-batching tests exercise ragged transfer semantics and adjoints,
including empty transfers, repeated source reads, grouped routing, and untouched output-seed regions. Lowering tests
cover its accelerator custom-call contract and explicit CPU rejection.

CPU execution does not test CUDA/NCCL communication, hardware topology, network failures, or performance. Native
cross-process kernel execution also remains outside this suite. Those require separate integration coverage. A
single-participant ragged exchange can still perform native GPU copies, but it does not establish multi-GPU routing
correctness.

### Ragged Exchanges on One GPU

The explicitly selected CUDA suite runs eight ragged all-to-all workloads on one real GPU, including a DGX Spark. It
checks seeded output holes, empty transfers, repeated source reads, trailing row dimensions, unrelated batching, JVPs,
and VJPs of both the operand and output seed with `I32` and `U64` metadata. All transfer metadata are runtime arguments.
Ryft and JAX outputs are checked against independent NumPy copies and basis-vector adjoints, including actual array
shapes and `F32` element types. VJP cases also check the adjoint inner-product identity.

Build with CUDA 13 from the repository root, then run the comparison from `python/`.

```bash
timeout 300 cargo build -p ryft-experiments --features differential-testing,cuda-13 --bin differential_testing
cd python
CUDA_VISIBLE_DEVICES=0 uv run --with 'jax[cuda13]==0.12.0.1' python -m ryft.jax.differential_testing \
    --suite cuda-collectives --ryft-binary ../target/debug/differential_testing
```

Omit `--ryft-binary` to let the harness build with the CUDA feature automatically. CUDA cases are excluded from default
and CPU-suite execution. Missing CUDA support fails explicitly. Select individual cases with `--case`, or inspect them
with `--suite cuda-collectives --list`. CPU and CUDA workloads run in separate invocations. Each emitter has a
300-second timeout that also terminates its child processes.

Ryft's CUDA plugin also needs compatible shared libraries on its loader path. If system CUDA is older than the plugin's
build toolkit, set `LD_LIBRARY_PATH` to compatible library directories. Installing JAX's CUDA extra alone does not
expose those libraries to the separate Rust process. On the Spark, the plugin required NVRTC 13.2 builtins and NVJitLink
13.2 or newer. The eight cases passed on its GB10 with driver 580.173.02 on 2026-10-06, using isolated CUDA libraries.
Native compilation dumps contained `kRaggedAllToAll` GPU thunks.

Repeated source reads are covered in primal and JVP execution. Pinned JAX's ragged transpose overwrites overlapping
operand cotangents, so CUDA VJP parity cases use disjoint source intervals. Ryft's additive transpose has separate core
regression coverage. These single-GPU tests execute the accelerator backend and verify local transfers, but the
[distributed suite](#two-processes-on-one-gpu) exercises cross-process routing and NCCL on the same GPU.

### Two Processes on One GPU

The `cuda-distributed-collectives` suite launches two independent PJRT processes sharing CUDA device 0. It uses [NCCL's
experimental multiple-ranks-per-GPU support][nccl-multi-rank], available since NCCL 2.30, and CUDA MPS for concurrent
progress. The loaded NCCL library must support that option. An older system library can take precedence over the version
installed with JAX. Include the compatible NCCL directory in `LD_LIBRARY_PATH` alongside the CUDA libraries needed by
Ryft. The verified Spark configuration used NCCL 2.32.3 from `site-packages/nvidia/nccl/lib`, plus compatible NVRTC and
NVJitLink libraries from `nvidia/cu13/lib`.

After the CUDA build above, run the distributed suite from `python/`.

```bash
CUDA_VISIBLE_DEVICES=0 uv run --with 'jax[cuda13]==0.12.0.1' python -m ryft.jax.differential_testing \
    --suite cuda-distributed-collectives --ryft-binary ../target/debug/differential_testing \
    --worker-log-directory /tmp/ryft-distributed-logs
```

The launcher starts a private `nvidia-cuda-mps-control` daemon for each framework and shuts it down afterward. If
`CUDA_MPS_PIPE_DIRECTORY` is supplied, it uses that caller-owned daemon without stopping it. It enables
`NCCL_MULTI_RANK_GPU_ENABLE=1`, disables NVLS, limits NCCL to one CTA per rank, sets each MPS client to 45% active
threads, and disables allocator preallocation. Each framework's worker pair has a 300-second deadline, configurable with
`--timeout`. PJRT/JAX coordination has 30-second deadlines. Worker failure or timeout cancels both process groups,
including descendants. The optional log directory retains each rank's stdout, stderr, and NCCL diagnostics.

Seven cases check sum all-reduce, tiled all-gather, shape-changing all-to-all, and four ragged exchanges: asymmetric
`I32` routing, trailing rows with `U64` metadata, zero transfers, and repeated source reads. Inputs differ by rank.
Ragged metadata remain runtime arguments and seeded output holes are checked. Both frameworks must agree with an
independent host reference after execution and host transfer complete. Actual local output shapes and element types are
validated, and semantic StableHLO contracts are checked. These cases share
[`distributed_collective_cases.json`][distributed-cases]. Use `--suite cuda-distributed-collectives --list` or repeated
`--case` options to inspect or narrow the suite. It is excluded from default execution and runs separately from CPU and
single-process CUDA cases.

All seven cases passed on the DGX Spark's GB10 with driver 580.173.02 and NCCL 2.32.3 on 2026-10-06, including a full
run with automatic MPS startup and cleanup. Native logs showed two communicator ranks on the same physical GPU,
P2P/CUMEM transport, and `kRaggedAllToAll` GPU thunks. This covers real cross-process communication and routing.
Separate GPUs/nodes are still needed to validate physical interconnects, remote failures, and bandwidth.

[distributed-cases]: ../crates/ryft-experiments/src/bin/differential_testing/distributed_collective_cases.json
[nccl-multi-rank]: https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html#nccl-multi-rank-gpu-enable

These orchestration and reference tests run without CUDA.

```bash
timeout 300 uv run python -m unittest tests.test_distributed_testing tests.test_distributed_collective_testing
```

## Investigating Differentiation

To see whether repeated applications of a custom JVP rule reuse local reference state, run the square function probe.

```bash
uv run python scripts/compare_reference_linearization_with_jax.py
```

This probe reports direct JVPs, repeated linearized calls, gradients, and pushforward JAXPRs for equivalent square
functions, including pure and reference-based controls. Its JSON output records the installed JAX version and backend.
It does not assume that a particular JAX version must fail. The matching Ryft regression is
`test_composite_differentiation_jvp_rule_linearization_fresh_tangent_state` in
[`composite.rs`](../crates/ryft-core/src/operations/composites/operations/composite.rs).

Use the loop probe to check dependencies between iterations and the order of reference operations.

```bash
uv run python scripts/compare_loop_carries_with_jax.py
```

This probe checks scan and while results, zero-iteration loops, repeated pushforward calls, and reconstruction from
known and residual programs. It also reports whether explicit reference carries and dynamic-while reverse mode are
supported, separately from numerical correctness. The partition checks use the pinned JAX internal partial evaluator.
The execution checks use public APIs. Corresponding Ryft carry-chain regressions live in `scan.rs` and `while.rs`.

## Comparing Program Structure

Trace the same workloads in both frameworks to compare their structure independently of the backend.

```bash
uv run python scripts/compare_program_statistics_with_jax.py
```

To list workloads directly with the Rust emitter, run the following command.

```bash
cargo run -p ryft-experiments --features program-statistics --bin program_statistics -- --list
```

For each region, the comparison reports instruction, input, output and constant counts, an operation histogram,
dependency depth and a graph of attached regions. Because the IRs differ, the report shows `constant_count`, attachment
labels and region roles without comparing them. Cases marked comparable require the entry region's remaining counts,
normalized operation histogram and dependency depth to match. The Rust binary's tests pin the exact statistics for each
case. Use the [timing benchmarks](#measuring-performance) to measure execution time.

## Measuring Performance

### Transform Overhead

The paired automatic differentiation benchmark currently stops because `crates/ryft-experiments` lacks the
`transform_benchmark` binary. Restoring or retiring that binary is tracked separately. You can still list cases with
`--list` and run the JAX side through [the helper](src/ryft/jax/transform_performance.py). For example, measure the
median runtime in nanoseconds for a scalar JVP.

```bash
uv run python - <<'PY'
from ryft.jax.transform_performance import run_jax_records, selected_runtime_cases

cases = selected_runtime_cases(["scalar_jvp_direct"])
records = run_jax_records(cases, iterations=1000, warmup=50)
print(records["scalar_jvp_direct"].median_ns)
PY
```

Once the binary is available, the following command compares Ryft with JAX's eager transforms. It reports the ratio of
median runtimes (Ryft divided by JAX) and exits unsuccessfully if any selected case exceeds `--max-ratio`.

```bash
uv run python scripts/compare_transform_performance_with_jax.py --iterations 1000 --warmup 50
```

### Compilation and Asynchronous Execution

This comparison writes the matched Ryft and JAX results to `/tmp/ryft-jax-compilation.json`.

```bash
uv run python scripts/compare_compilation_performance_with_jax.py --iterations 100 --size 1048576 \
    --output /tmp/ryft-jax-compilation.json
```

Use `--smoke` in CI to check counters and invariants. The report times tracing, lowering, backend compilation, warm
dispatch, enqueueing and explicitly synchronized execution separately. Use synchronized timings to see how long it takes
for results to become ready. Enqueue timings only tell you how long it takes to submit the work.

Pass `--cache-dir PATH` to give each framework its own persistent cache subdirectory. Both frameworks set the minimum
compilation time and entry size for writing to disk to zero. Even small compilations then populate the cache. The second
run starts with a fresh in-memory cache and can restore the executable from disk.

## Checking Historical Dumps

Compare the curated programs with their committed `syrupy` snapshots.

```bash
uv run pytest tests/test_preserved_dump_snapshots.py
```

The snapshots live in [the test directory](tests/__snapshots__/test_preserved_dump_snapshots.ambr).
`ryft.jax.preserved_dump_cases` keeps one copy of each historical program still under test.

## Reusing the Helpers

- For program statistics, use `ryft.jax.program_statistics` and `ryft.jax.program_statistics_cases`.
- For differential testing, use `ryft.jax.differential_testing` and `ryft.jax.differential_testing_cases`.
- For transform timings, use `ryft.jax.transform_performance`.

#### License

<sup>
Licensed under either
<a href="https://github.com/eaplatanios/ryft/blob/main/LICENSE-APACHE">Apache License, Version 2.0</a> or
<a href="https://github.com/eaplatanios/ryft/blob/main/LICENSE-MIT">MIT license</a> at your option.
</sup>

<br>

<sub>
Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in this crate by you,
as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
</sub>
