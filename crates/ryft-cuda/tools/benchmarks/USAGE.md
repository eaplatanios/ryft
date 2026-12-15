**CUDA Launch Benchmarks**

---

*Compare direct launches and CUDA graph replay on the DGX Spark.*

---

Run from the repository root on an idle 64-bit Linux DGX Spark. Use the repository's Rust toolchain, Python 3.10
or newer, Git, `tar`, the CUDA driver (`libcuda.so.1`) and a compatible
[Tile IR assembler installation](../../README.md#installation-and-identity). Set `RYFT_CUTILE_TILEIRAS` to the
absolute path of `tileiras` to record its version. The first visible GPU must support `sm_121`.

```sh
python3 crates/ryft-cuda/tools/benchmarks/run.py --baseline HEAD
```

A uses the launcher from the specified Git revision and B uses the working launcher, including unstaged edits.
With a clean checkout, use a previous revision such as `HEAD^` to measure a change. Both builds use the working
`Cargo.toml`, `src/kernels` and workspace dependencies because restoring the same cuTile manifest requires matching
lowering fingerprints. Choose a trusted revision compatible with the current compiler and launch API.

The runner creates a temporary workspace containing both CUDA packages and links the other Ryft packages to
the checkout. The runner and offline analyzer work without `crates/experimental`, even when the root manifest
still lists it. Keep the linked packages unchanged during the comparison and archive their local edits separately
to reproduce a run.

The runner merges [benchmark.toml](benchmark.toml) into the temporary working launcher's manifest. This registers
the [launches example](main.rs), the baseline development dependency and the optional crossover feature. One
release executable links both launchers with `cutile` enabled. The checkout's manifests and lockfile stay unchanged.

Each workload runs serially in four fresh processes. Use `--runs 8` for more samples and `--cpu 18` to pin measurement
to CPU 18 if available. For a host-only change, add the same-graph crossover experiment with the following command.
It requires `patch` and adds a separate executable built after the ordinary one.

```sh
python3 crates/ryft-cuda/tools/benchmarks/run.py --baseline HEAD --crossover
```

## Workloads

Each process compiles a whole-array `i64` complement of shape `[1024, 1024]` once and restores the same manifest
and cubin in both builds. Before timing steady state, it checks the whole allocation against a host snapshot,
including guards and untouched inputs. The five layouts are disjoint, exactly in place, shifted by one word in
either direction and shifted forward by a quarter of the array. The runner checks pool policy and cleanup too.

- `sync` measures direct calls without live explicit graphs. The one-word shifts use batches of 1, 4, 16 and 64
  launches per stream wait. The other layouts use 1 and 64.
- `fixed` keeps captures alive on one set of bindings. It measures replay for both one-word shifts, mixes
  direct calls and replays across all five layouts in 64-call batches, then measures the shifts directly (`held`).
  After timing, it changes the input and replays each forward one-word shift twice without an intervening wait.
  The full allocation must match both shifts in sequence, including the guards.
- `rotating` runs the mixed workload across eight regions of the same allocation.
- `crossover` repeats the rotating workload and measures replay alone for both one-word shifts. Both builds
  submit each live graph with its original scratch storage. Only the temporary copies of `graphs.rs` receive
  [the patch](graphs.patch). The fixture changes the borrowed replay target between synchronized rounds and
  keeps both owners alive through the final wait. Use this experiment only when both captures have the same
  semantics and the change under study is in host submission. Compare submitters within the crossover executable
  because instrumentation can change the generated host code.

Each process balances eight A/B pairs across creation orders and two offsets. Workloads with captures also
include A/A and B/B controls to measure variation between captures of the same build. Mixed rounds repeat
the shuffle with reversed slots. Crossover rounds repeat both orders with exchanged submitters. The first four
rounds warm up each group. Each pair contributes one median per measurement, regardless of its speed. CUDA can
reuse physical storage across captures, so distinct addresses alone cannot establish independent placements.

## Reports

The runner prints the run directory under `target/ryft-cuda-benchmarks/` or the corresponding `CARGO_TARGET_DIR`.
Keep `run.json` and the numbered CSV files and logs together. The manifest records the device and SHA-256 hashes
of the original CUDA sources, input and resolved lockfiles, benchmark tools (including `benchmark.toml`) and
binaries. The samples record individual batches for analysis on a machine without CUDA. The analyzer checks
each row's workload and run index against its file and validates first use, phase order and round order.
For older archives without these columns, use the analyzer saved with the run. Replace the example directory
below with the one printed by the runner.

```sh
python3 crates/ryft-cuda/tools/benchmarks/analyze.py target/ryft-cuda-benchmarks/20261214-162433-yqtl1pq7
```

Times are microseconds per invocation. `host` measures CPU submission, `event` measures the CUDA stream interval
including any submission gaps, and `total` includes waiting for completion. These intervals overlap. Positive
changes mean B took longer.

- `summary.csv` compares means of paired medians. Treat these summaries as descriptive. Fresh processes are
  the independent samples. Check `breakdown.csv` by process, capture order and offset, `controls.csv` for replay
  gaps within and between builds, and `pairs.csv` for the underlying medians.
- `first_use.csv` separates the first direct forward shift after module preload by process startup and submission
  order. Neither launcher calls `prepare`.
- `crossed.csv` records the four replay medians per pair. In `eventAB`, A owns the graph and B submits it.
  For same-build controls the letters identify slots. In `crossover.csv`, `host_pct` compares submitters holding
  captures fixed and `capture_pct` compares captures averaging over submitters. The 95% Student t interval
  (`low_pct`, `high_pct`) uses the process-level changes around `mean_host_pct`. A high `paired_same_winner`
  count means the same capture stayed faster after exchanging submitters.

## Checking Changes Without a GPU

The build check type-checks the ordinary example and then the instrumented crossover variant. The offline tests
check the analyses and use `cargo metadata` to verify that only the working launcher hosts the benchmark.
Run these commands from a Git checkout with the repository's Rust toolchain and `patch` installed.

```sh
python3 crates/ryft-cuda/tools/benchmarks/run.py --check --crossover
python3 -m unittest discover -s crates/ryft-cuda/tools/benchmarks
rustfmt +nightly --edition 2024 --check crates/ryft-cuda/tools/benchmarks/main.rs
```
