**Kernel Benchmarks**

---

*Compare two versions of Ryft's kernel authoring and compilation code on the same GPU.*

---

Run from a Ryft checkout with Python 3.11 or newer, Git, `tar` and the repository's Rust toolchain.
The [offline tests](test_analyze.py) and the portable build check need no GPU. The latter type-checks both
sets of sources with the three adapters enabled and omits the platform-specific CUDA PJRT plugin.

```sh
tools=crates/ryft-kernels/tools/benchmarks
python3 "$tools/test_analyze.py"
python3 "$tools/run.py" --baseline HEAD --check
```

For measurements, use an idle Linux host with CUDA 13 and a compatible PJRT plugin. The runner expects
`nvidia-smi` to report exactly one NVIDIA GPU. Choose a GPU that supports the workloads and adapters you
select. We've run these benchmarks on an NVIDIA DGX Spark.

For CuTile, set `RYFT_CUTILE_TILEIRAS` to the absolute path of the
[Tile IR assembler](../../../ryft-cuda/README.md#installation-and-identity). The runner records its version,
sets the adapter switches and disables XLA command buffers for each invocation.

The runner builds two versions of `crates/ryft-kernels/src` and `crates/ryft-macros/src` for comparison:

- **A (baseline)** uses the Git revision selected by `--baseline`, which defaults to `HEAD`.
- **B (working tree)** uses the files in your checkout, including staged and unstaged changes.

With a clean working tree, `--baseline HEAD` measures the same sources twice. Use `--baseline HEAD^` to compare
the previous commit with your current checkout.

```sh
python3 "$tools/run.py" --baseline HEAD
python3 "$tools/run.py" --baseline HEAD --workloads pages transfers --adapters CuTile Triton
python3 "$tools/run.py" --baseline HEAD^ --workloads matrix --profile
```

Choose a trusted baseline compatible with the working manifests, lockfile and other crates.
The runner copies the Ryft packages and adds the [target and development dependencies](benchmark.toml) only
to the temporary `ryft-kernels` manifest. Cargo can drop unused packages and add local edges. New external
versions or checksums fail the run. Both release binaries use the same resolved lockfile. The source checkout,
workspace membership and published kernel dependencies stay unchanged. On a machine without repository history,
pass `--baseline-dir PATH` with a source export containing the same two directories under `PATH/crates`.

## Workloads

The default run includes all three workloads. Use `--adapters Triton CuTile Mosaic` to select adapters for the
page and transfer tests. Include Mosaic whenever selecting the matrix test. The [workload definitions](workloads.py)
specify the expected cases, order, reference policy, environment and sample counts.

- [Pages](kernels/pages.rs) compares separate uploads, a packed input and replacement of only active pages.
  The last policy also fuses append and attention.
- [Transfers](kernels/readback.rs) compares blocking transfers, asynchronous uploads and queued readback
  using the same three warmed page programs. Both workloads
  use 39 ticks with 66 active rows. Validation checks the published cache, retained inputs, replacements and
  generations, cancellation and attention. Cache bytes and zero results must match exactly. The BF16 attention
  relative error limit is 1/128.
- [Matrix](kernels/matrix.rs) runs 1,024 BF16 products per launch on Mosaic GPU across six contraction lengths.
  The scalar F32 oracle must agree exactly on the original inputs
  and a second sample with a padded tail. Four warmups precede 32 synchronized calls per schedule. Each round
  rotates the first schedule. A finite schedule that exceeds shared memory at 32 tiles must report its required
  bytes and the device limit. Such a case is unsupported and receives no ratio.

## Reading a Run

Each workload runs in twelve fresh processes, one pair at a time. Each of the orders A/B, B/A and A/A runs
once with the fixture policies in forward order and once in reverse. For pages and transfers, compare elapsed
time for the complete trace. For matrix products, compare the median synchronized host call. The printed A/B
column is the median of the four paired baseline times divided by their corresponding working times. Values above
one favor B. The A/A spread is the largest ratio of slower to faster time in the two baseline pairs. It gives
a sense of variation with identical code. Inspect individual pairs and repeat a run before drawing conclusions
from a small difference.

The runner prints a directory under `target/ryft-kernels-benchmarks` or the corresponding `CARGO_TARGET_DIR`.
Keep `run.json`, `run.sha256`, the numbered logs and any reduced SQLite traces together. The manifest records
the device, compiler, builds, source and fixture hashes, requested cases, order and raw file hashes. Each
successful Rust case emits a digest of its ordered inputs and independent reference outputs after validation.
A failed process keeps its log for diagnosis. Incomplete runs cannot produce a comparison.

`report.json` contains the individual trials and the paired comparisons. Page records separate startup, host
packing, upload, dispatch, wait and publication from total step and trace times. Matrix records separate compilation
and reload from synchronized calls. Add `--profile` with Nsight Systems installed to collect a separate forward
pair for GPU timings and transfer activity. The analyzer checks the actual launches against the workload.
Profiled host timings never enter a ratio. The reduced traces retain the fields needed to recompute device costs.

Replay a saved run with just Python and this tools directory. Use the printed directory in place of `RUN`.
The analyzer reconstructs the report from the raw evidence and checks the requested cases, hashes and trial
order. When the tool sources have changed, replay also requires the reconstructed results to match the saved
`report.json`. Use a new path for `--output`. You can compare it byte for byte with the original report.

```sh
python3 "$tools/analyze.py" RUN --output replay.json
cmp RUN/report.json replay.json
```

Add new native fixtures and independent checks in [kernels](kernels). Register the test and expected cases
in [workloads.py](workloads.py). Keep offline decoding independent of Cargo and GPU libraries. Test both complete
and malformed logs before using the results for comparisons.
