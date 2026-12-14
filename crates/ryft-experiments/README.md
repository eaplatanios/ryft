<h1 align="center">
  <picture>
    <source
      media="(prefers-color-scheme: dark)"
      srcset="https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-experiments-wordmark-dark.svg">
    <img
      src="https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-experiments-wordmark.svg"
      alt="ryft-experiments" width="643">
  </picture>
</h1>

<p align="center">
  Work-in-progress end-to-end experiments
</p>

> [!WARNING]
> `ryft` is currently a work in progress and is evolving very actively. APIs and module or crate boundaries may change.

`ryft-experiments` puts the pieces of Ryft together into runnable experiments. It combines the models of
[`ryft-models`](../ryft-models) and the optimizers of [`ryft-optimizers`](../ryft-optimizers) with the XLA backend of
[`ryft-xla`](../ryft-xla) to compile and run training and decode steps on the selected PJRT plugin, and saves
and loads training state with [`ryft-checkpoints`](../ryft-checkpoints).

These features change what it includes:

- `safetensors` (enabled by default) stores the arrays of checkpoints in the safetensors file format and builds the
  `inkling2_checkpoint` binary.
- `zarr` (disabled by default) stores the arrays of checkpoints as Zarr version 3 arrays.
- `program-statistics` (disabled by default) builds the `program_statistics` binary, which reports structural
  statistics of traced programs for the comparison with JAX under [`python`](../../python).
- `differential-testing` (disabled by default) builds the `differential_testing` binary, which emits what Ryft
  stages and computes for the cases that the same comparison runs through JAX.
- `performance-benchmarking` (disabled by default) builds the `compilation_benchmark` and `dispatch_benchmark`
  binaries. With `safetensors` it also builds `inkling2_decode`.
- `cutile` (disabled by default) enables the cuTile KV cache update in `inkling2_decode`.
- `cuda-12`, `cuda-13`, `rocm-10`, `tpu`, `neuron`, `metal`, and `mps` select the platform of the XLA backend and are
  forwarded to `ryft-xla`.

### Profiling a resident Inkling 2 step

The following command uses the reduced decoder with deterministic weights and tokens. The two rows start with
the same three tokens. Each has its own contiguous cache, so the example tests shared content without aliasing
the rows' storage.

```sh
cargo run --release -p ryft-experiments --features performance-benchmarking --bin inkling2_decode -- \
  --platform cpu --batch-size 2 --capacity 16 --prefix-lengths 3,11 --shared-prefix 3 --samples 16
```

The binary advances each row to its prefix length with the same compiled function, leaving shorter rows
inactive until the batch is ready. It warms up once and repeatedly reads that resident state without donation.
Each sample ends when the logits and the entire next cache are ready. The JSON report includes raw paired
submission, additional wait and total host timings in nanoseconds, nearest-rank percentiles, and the results
of comparing the last valid logits with a full-sequence run. The comparison reports absolute and root mean
square errors, greedy token agreement and the largest total variation distance between corresponding vocabulary
distributions at unit temperature. These timings exclude input uploads, compilation, prefix construction,
result downloads and validation. They measure one invocation at a time. GPU work can overlap submission, so
use a device trace to measure kernel execution and launch gaps. The warmup and final logits downloads bracket
the measured calls in the trace. Both downloads transfer `final_logits_bytes` bytes.

Pass `--configuration <config.json> --checkpoint <file.safetensors>` for a custom decoder. For the pinned
[Inkling 2 Mini release](../ryft-models), pass `--mini <directory>`. The binary verifies the release configuration
and file digest, then streams one leaf at a time. The floating projector rounds its expert weights to the
compute type before contraction. This experiment performs that conversion during upload and retains the other
parameters in `f32`. Use `--estimate-only` to check weight and cache storage without opening the checkpoint or
initializing XLA. The budget counts resident weights, two caches, a third cache when comparing a kernel, and
the host decoder for random initialization. Allow additional memory for the largest decoded leaf, transfers,
compilation, executable scratch and the full-sequence comparison. On memory-limited Mini runs,
`--skip-reference` omits that last comparison.

On CUDA, add `cuda-13,cutile` to the features, set `RYFT_CUTILE_TILEIRAS` to the trusted assembler and run
with `--platform cuda --compute-type bf16 --append-kernel`. Disable graph capture throughout the run with
`XLA_FLAGS=--xla_gpu_enable_command_buffer=`. The binary then also builds the same prefix independently with
the ordinary compiled step, compares the final logits and checks every output cache leaf byte for byte.
On a state mismatch, the report records the differing leaves, byte counts and first differing bytes before
the process returns an error. The full-sequence comparison reports differences even when both incremental
paths agree. Small changes in BF16 reduction order can affect expert selection and the greedy token.
The top-level samples time cuTile first. The `ordinary` field holds a second series from the ordinary step.
Each series starts and ends with a logits download outside the timed interval. In a CUDA trace, use the copy
size in `final_logits_bytes` to find these boundaries. The series share resident weights and have a fixed
order. Collect ordinary-only runs separately to check for drift.

#### License

<sup>
Licensed under either <a href="../../LICENSE-APACHE">Apache License, Version 2.0</a>
or <a href="../../LICENSE-MIT">MIT license</a> at your option.
</sup>

<br>

<sub>
Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in this crate by you,
as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
</sub>
