**CUDA Launch Benchmarks**

---

*Compare direct launches and CUDA graph replay on the DGX Spark.*

---

Run from the repository root on an idle 64-bit Linux DGX Spark. Use the repository's Rust toolchain, Python 3.10 or
newer, Git, `tar`, the CUDA driver (`libcuda.so.1`) and a compatible
[Tile IR assembler installation](../../README.md#installation-and-identity). Set `RYFT_CUTILE_TILEIRAS` to the absolute
path of `tileiras` to record its version. The first visible GPU must support `sm_121`.

```sh
python3 crates/ryft-cuda/tools/benchmarks/run.py --baseline HEAD
```

A uses the launcher from the specified Git revision and B uses the working launcher, including unstaged edits. With a
clean checkout, use a previous revision such as `HEAD^` to measure a change. Both builds use the working `Cargo.toml`,
`src/kernels` and workspace dependencies because restoring the same cuTile manifest requires matching lowering
fingerprints. Choose a trusted revision compatible with the current compiler and launch API.

The runner copies both CUDA packages and the `ryft` facade into a temporary workspace. Only this private facade exposes
the baseline as `ryft::cuda_before` alongside the working `ryft::cuda`. The runner links the remaining Ryft packages to
the checkout. Both the runner and offline analyzer work without `crates/experimental`. Keep the linked packages
unchanged during the comparison and archive their local edits separately to reproduce a run.

The runner merges [benchmark.toml](benchmark.toml) into the temporary working launcher's manifest. This registers the
[launches example](main.rs), the `ryft` development dependency and the optional crossover feature. The runner enables
`cuda` on `ryft` with default features disabled and enables `cutile` directly on both launcher packages. This builds one
executable with the cuTile compiler and both launchers without pulling in XLA. The checkout's manifests and lockfile
stay unchanged.

Each workload runs serially in four fresh processes. Use `--runs 8` for more samples and `--cpu 18` to pin measurement
to CPU 18 if available. For a host-only change, add the same-graph crossover experiment with the following command. It
requires `patch` and adds a separate executable built after the ordinary one.

```sh
python3 crates/ryft-cuda/tools/benchmarks/run.py --baseline HEAD --crossover
```

## Workloads

Each process compiles a whole-array `i64` complement of shape `[1024, 1024]` once and restores the same manifest and
cubin in both builds. Before timing steady state, it checks the whole allocation against a host snapshot, including
guards and untouched inputs. The five layouts are disjoint, exactly in place, shifted by one word in either direction
and shifted forward by a quarter of the array. The runner checks pool policy and cleanup too.

- `sync` measures direct calls without live explicit graphs. The one-word shifts use batches of 1, 4, 16 and 64 launches
  per stream wait. The other layouts use 1 and 64.
- `fixed` keeps captures alive on one set of bindings. It measures replay for both one-word shifts, mixes direct calls
  and replays across all five layouts in 64-call batches, then measures the shifts directly (`held`). After timing, it
  changes the input and replays each forward one-word shift twice without an intervening wait. The full allocation must
  match both shifts in sequence, including the guards.
- `rotating` runs the mixed workload across eight regions of the same allocation.
- `crossover` repeats the rotating workload and measures replay alone for both one-word shifts. Both builds submit each
  live graph with its original scratch storage. Only the temporary copies of `graphs.rs` receive
  [the patch](graphs.patch). The fixture changes the borrowed replay target between synchronized rounds and keeps both
  owners alive through the final wait. Use this experiment only when both captures have the same semantics and the
  change under study is in host submission. Compare submitters within the crossover executable because instrumentation
  can change the generated host code.

Each process balances eight A/B pairs across creation orders and two offsets. Workloads with captures also include A/A
and B/B controls to measure variation between captures of the same build. Mixed rounds repeat the shuffle with reversed
slots. Crossover rounds repeat both orders with exchanged submitters. The first four rounds warm up each group. Each
pair contributes one median per measurement, regardless of its speed. CUDA can reuse physical storage across captures,
so distinct addresses alone cannot establish independent placements.

## Reports

The runner prints the run directory under `target/ryft-cuda-benchmarks/` or the corresponding `CARGO_TARGET_DIR`. Keep
`run.json` and the numbered CSV files and logs together. The manifest records the device and SHA-256 hashes of the
original CUDA sources, private facade, input and resolved lockfiles, benchmark tools (including `benchmark.toml`) and
binaries. The samples record individual batches for analysis on a machine without CUDA. The analyzer checks each row's
workload and run index against its file and validates first use, phase order and round order. For older archives without
these columns, use the analyzer saved with the run. Replace the example directory below with the one printed by the
runner.

```sh
python3 crates/ryft-cuda/tools/benchmarks/analyze.py target/ryft-cuda-benchmarks/20261214-162433-yqtl1pq7
```

Times are microseconds per invocation. `host` measures CPU submission, `event` measures the CUDA stream interval
including any submission gaps, and `total` includes waiting for completion. These intervals overlap. Positive changes
mean B took longer.

- `summary.csv` reports the pooled change for each metric and the distribution across runs. For example,
  `event_delta_pct` compares the means of the paired medians across all processes. The analyzer also computes that
  percentage within each process. `event_run_median_pct` is the median of those changes. `event_run_min_pct` and
  `event_run_max_pct` give the observed range. The same fields appear for `host` and `total`. The terminal shows the
  pooled change, run median and range for CUDA event time.
- A slow process can move the pooled change while the median stays near zero. A wide range can also reflect an
  intermittent regression. Check `breakdown.csv` by process, capture order and offset, `controls.csv` for replay gaps
  within and between builds, and `pairs.csv` for the underlying medians. All runs contribute.
- `first_use.csv` separates the first direct forward shift after module preload by process startup and submission order.
  Neither launcher calls `prepare`.
- `crossed.csv` records the four replay medians per pair. In `eventAB`, A owns the graph and B submits it. For
  same-build controls the letters identify slots. In `crossover.csv`, `host_pct` compares submitters holding captures
  fixed and `capture_pct` compares captures averaging over submitters. `mean_host_pct` and `median_host_pct` summarize
  the submitter changes across processes for each metric. The 95% Student t interval (`low_pct`, `high_pct`) applies
  only to the mean. A high `paired_same_winner` count means the same capture stayed faster after exchanging submitters.

## Checking Graph Replay

Build the [direct graph test](../../README.md#verification) on Linux with `RYFT_CUTILE_TILEIRAS` set to the compatible
assembler. Set `test_binary` to the executable printed by the first command. Profile the test process separately from
the build.

```sh
timeout 600 cargo test --locked -p ryft-cuda --features cutile --lib --no-run
timeout 600 nsys profile --trace=cuda --cuda-graph-trace=node --sample=none --cpuctxsw=none \
  --export=sqlite -o native "$test_binary" --exact graphs::tests::test_cuda_kernel_graph_launch_gpu \
  --ignored --nocapture --test-threads=1 > native.log 2>&1
python3 crates/ryft-cuda/tools/benchmarks/replay.py native.log --trace native.sqlite \
  --kernels kernels.csv --api api.csv > phases.csv
```

The [analyzer](replay.py) uses readbacks to identify phases. It counts a graph launch only when a successful CUDA call
has linked kernel nodes. Check `observed` and `order` for each phase. Repeat without the profiler and pass the log alone
to measure completion times. The log alone cannot establish whether a graph replayed.

## Checking Changes Without a GPU

The build check type-checks the ordinary example and then the instrumented crossover variant. The offline tests check
the analyses, verify that only the working launcher hosts the benchmark and use `cargo tree` to check that both variants
build without XLA. Run these commands from a Git checkout with the repository's Rust toolchain and `patch` installed.

```sh
python3 crates/ryft-cuda/tools/benchmarks/run.py --check --crossover
python3 -m unittest discover -s crates/ryft-cuda/tools/benchmarks
rustfmt +nightly --edition 2024 --check crates/ryft-cuda/tools/benchmarks/main.rs
```
