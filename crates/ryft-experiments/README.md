<p align="center">
  <img
    src="https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-experiments-wordmark.svg"
    alt="ryft-experiments" width="643">
</p>

---

<p align="center">
  End-to-End Training and Evaluation with Ryft
</p>

---

> [!WARNING]
> Ryft is under active development. APIs and module or crate boundaries may change.

Use `ryft-experiments` to run a training step, measure how long a decoder takes to produce its next token or benchmark
compilation and dispatch. Run the commands from the root of a Ryft checkout. This crate is unpublished.

Models from [`ryft-models`][ryft-models] work with optimizers from [`ryft-optimizers`][ryft-optimizers].
[`ryft-xla`][ryft-xla] compiles the training and decode steps and runs them on the selected PJRT plugin.
[`ryft-checkpoints`][ryft-checkpoints] saves and restores training state.

## Feature Flags

- `safetensors` (enabled by default) stores checkpoint arrays in the safetensors format and builds the
  `inkling_2_checkpoint` binary.
- `zarr` (disabled by default) stores checkpoint arrays as Zarr version 3 arrays.
- `performance-benchmarking` (disabled by default) builds the `compilation_benchmark` and `dispatch_benchmark` binaries.
  With `safetensors` it also builds `inkling_2_decode`.
- `cutile` (disabled by default) enables the cuTile KV cache update and projection comparisons in `inkling_2_decode`.
- `cuda-12`, `cuda-13`, `rocm-10`, `tpu`, `neuron`, `metal`, and `mps` select the platform of the XLA backend and are
  forwarded to `ryft-xla`.

## Training and Replaying Inkling 2

The [trainer](src/inkling_2.rs) runs the reduced decoder on a synthetic batch. Use `--checkpoint-directory` to save
training state and `--resume` to continue from the latest step. The following commands train for four steps on the CPU,
saving the parameters and optimizer state after every step, and then resume from the latest checkpoint for two more.

```sh
checkpoints="$(mktemp -d)"
cargo run --release -p ryft-experiments --bin inkling_2_training -- \
  --platform cpu --steps 4 --checkpoint-directory "$checkpoints"
cargo run --release -p ryft-experiments --bin inkling_2_training -- \
  --platform cpu --steps 2 --checkpoint-directory "$checkpoints" --resume
```

Each step prints `step <n>: loss = <loss>, <seconds> s` and `saved the checkpoint of step <n>` to standard error. The
first step compiles the training step, so its duration includes compilation. The JSON report on standard output lists
the loss of every step in `losses`, the duration of the first step in `first_step_seconds` and the later durations in
`warm_step_seconds`. Each checkpoint records the loss of its step as the `loss` metric.

The second command prints `resumed from the checkpoint of step 4` and continues with steps 5 and 6. To check the resume,
compare its losses with steps 5 and 6 of one uninterrupted run with `--steps 6`. The [trainer test](src/inkling_2.rs)
checks the same property within one process. It saves every second step, restores the latest checkpoint and requires the
repeated steps to reproduce the original losses exactly. Pass `--help` for the batch shape, learning rate, seed,
checkpoint format, save interval and retention options.

```sh
cargo test --locked -p ryft-experiments --lib inkling_2::tests::test_inkling_2_trainer_save
```

The [replay test](tests/inkling_2_replay.rs) compares cached action scores with scores from a packed batch before a
learner update.

```sh
cargo test --locked -p ryft-experiments --test inkling_2_replay
```

### Choosing the Backward Precision

`--expert-precision floating` (the default) uses the decoder's compute type for expert projections. `--expert-precision
block-scaled` uses `NVFP4` expert projections in the leading layers and `MXFP8` in the rest. Both backward modes use the
quantized inputs saved by the forward pass. Choose one independently of `--compute-type`.

- `--backward-precision mxfp8` (the block-scaled default) uses stochastic rounding. The batch size times the sequence
  length must be a multiple of 32.
- `--backward-precision bf16` reconstructs the inputs, rounds them and the output gradient to `bf16` and accumulates in
  `f32`. This mode needs no rounding key and accepts other token counts.

```sh
cargo run --release -p ryft-experiments --bin inkling_2_training -- \
  --platform cpu --expert-precision block-scaled --backward-precision bf16 --batch-size 1 --sequence-length 8
```

The JSON field `backward_precision` is `"mxfp8"` or `"bf16"` for block-scaled experts and `null` for floating experts.
Use the same precision settings when resuming a checkpoint. In Rust, pass
`Inkling2ExpertPrecision::BlockScaled(BlockScaledBackwardPrecision::Bf16)` to `Inkling2Trainer::new` for the example
above. [`ryft-models`][ryft-models] defines `BlockScaledBackwardPrecision`.

## Running the Inkling 2 Decoder

Use `inkling_2_decode` to [profile one step](#profiling-a-resident-inkling-2-step), [keep expert weights
quantized](#keeping-expert-weights-quantized), [check a sequence of greedy predictions](#checking-greedy-feedback) or
[compare projections](#comparing-projections). Keep the default `safetensors` feature enabled and add
`performance-benchmarking`.

### Profiling a Resident Inkling 2 Step

Start with the reduced decoder on CPU. It generates deterministic weights and tokens, so you can run this example
without a checkpoint. Both rows start with the same three tokens. Each row has a separate contiguous cache, so the rows
share content without sharing storage.

```sh
cargo run --release -p ryft-experiments --features performance-benchmarking --bin inkling_2_decode -- \
  --platform cpu --batch-size 2 --capacity 16 --prefix-lengths 3,11 --shared-prefix 3 --samples 16
```

The decoder builds both prefixes with the same compiled function. After three tokens the first row pauses while the
second processes eight more. The decoder warms up once, then runs the same step 16 times. Each call reads the original
prefixes from device memory without donating their buffers. To feed each prediction back into the decoder, use
[`--greedy-steps`](#checking-greedy-feedback).

#### Reading the Report

The binary prints JSON to standard output and progress to standard error. Each sample ends when the logits and the
entire next cache are ready. The report gives the raw times for each call in nanoseconds and nearest-rank percentiles.

- `dispatch_ns` measures how long the host takes to submit the call.
- `wait_ns` measures the additional time the host waits for all outputs.
- `total_ns` measures both intervals together for that call.

These timings exclude input uploads, compilation, prefix construction, result downloads and validation. The benchmark
runs one call at a time. GPU work can overlap submission, so use a device trace to measure kernel execution and launch
gaps. Look for two downloads of `final_logits_bytes` bytes. The warmup download precedes the measured calls and the
final logits download follows them.

The benchmark also compares the last valid logits with a full-sequence run. Check the absolute and root mean square
errors, agreement on the greedy token and the largest total variation distance between corresponding vocabulary
distributions at unit temperature.

#### Choosing Precision

The decoder defaults to `--compute-type bf16`. `F32` runs and `--append-kernel` comparisons request
`DotInputPrecision::Highest` for `F32` dots in both the candidate and reference. This includes `F32` attention
products in a `BF16` step. Other `BF16` runs keep the backend default. To override either choice, pass
`--f32-dot-precision default`, `high` or `highest`. Check the reported `f32_dot_precision` before comparing results or
timings. Changing `F32` products can change expert routing and predictions even when the cache stores `BF16`.

#### Loading Weights and Estimating Memory

Pass `--configuration <config.json> --checkpoint <file.safetensors>` for a custom decoder. For the pinned [Inkling 2
Mini release][ryft-models], set the shell variable `mini` to the directory containing `config.json` and
`model-00001-of-00001.safetensors`. Pass `--mini "$mini"` in place of both paths. The binary verifies the release
configuration and file digest, then streams one leaf at a time. By default, it decodes the expert weights and rounds
them to the compute type during upload. Other parameters stay in `F32`.

Use `--estimate-only` to check weight and cache storage before opening the checkpoint or initializing XLA. The estimate
still needs the configuration and, for literal prompts, the tokenizer. The default `--memory-budget-mib` is 65536. For a
timing run, the budget counts resident weights, two caches, a third cache when comparing the append kernel and the host
decoder for random initialization. Allow extra memory for the largest imported leaf, transfers, compilation, executable
scratch space and the full-sequence comparison. On memory-limited Mini runs, `--skip-reference` omits that last
comparison.

#### Keeping Expert Weights Quantized

Pass `--quantized` to keep Mini's first 20 layers of expert weights in `NVFP4` and its last four in `MXFP8`. Compare
`weight_bytes` with and without the flag. The quantized estimate includes packed elements and all scales. The report
should show zero `bf16_expert_projections` even with the default `--compute-type bf16`.

```sh
cargo run --release -p ryft-experiments --features performance-benchmarking --bin inkling_2_decode -- \
  --mini "$mini" --quantized --estimate-only
```

Remove `--estimate-only` to measure a step. Both the cached decoder and the full-sequence reference quantize activations
for each projection and reuse the uploaded weights. The projection results use `--compute-type`. A single row gathers
the selected experts and scales before unpacking the codes. Multiple rows and the full-sequence reference evaluate all
experts. The backend may expand values temporarily if it cannot use a native block-scaled product. Check the device
trace before drawing conclusions about speed or peak memory.

For a custom `--checkpoint`, pass `--nvfp4-layers <count>` to specify how many leading layers use `NVFP4`. The rest use
`MXFP8`. A custom `config.json` defaults to all `NVFP4` layers because it omits the format split. The reduced
configuration defaults to the same split as Mini. You can combine `--quantized` with `--greedy-steps` or
`--append-kernel`. Random initialization and the cuTile projection comparisons require floating expert weights.

#### Checking the cuTile Cache Update

On CUDA, add `cuda-13,cutile` to the features, set `RYFT_CUTILE_TILEIRAS` to the trusted assembler and run with
`--platform cuda --compute-type bf16 --append-kernel`. Disable graph capture throughout the run with
`XLA_FLAGS=--xla_gpu_enable_command_buffer=`. The binary builds the same prefix independently with the ordinary compiled
step and requires bitwise agreement on the final logits and every output cache leaf.

The `ordinary_comparison` field records the number of differing logits and the first and largest mismatches. On a state
mismatch, the report records the differing leaves, byte counts and first differing bytes before the process returns an
error. The full-sequence comparison reports differences even when both incremental paths agree. For `BF16`, XLA can
round the products of a one-token step differently from those of a longer sequence. These small differences can affect
expert selection and the greedy token. To check that the two computations agree, use `--compute-type f32`.

The top-level samples time cuTile first. The `ordinary` field holds a second series from the ordinary step. Each series
starts and ends with a logits download outside the timed interval. In a CUDA trace, use the copy size in
`final_logits_bytes` to find these boundaries. The series share resident weights and have a fixed order. For a separate
ordinary-only control, omit `--append-kernel` and pass `--f32-dot-precision highest` to match the default precision of
the paired run.

### Checking Greedy Feedback

Use `--greedy-steps` to validate a sequence of resident steps instead of timing one step. For example, the following
batch starts with one shared token. The first row generates tokens while the second is still reading its prompt, then
becomes inactive for the final two steps.

```sh
cargo run --release -p ryft-experiments --features performance-benchmarking --bin inkling_2_decode -- \
  --platform cpu --batch-size 2 --capacity 8 --prefix-lengths 1,3 --shared-prefix 1 \
  --greedy-steps 3 --refresh-output
```

The two prompts contain two and four tokens each, counting the input token after each prefix. That input produces the
first prediction. The next two calls feed the first and second predictions back into the decoder. The third prediction
has yet to enter the cache, so the rows finish with four and six computed tokens. The decoder also waits for one
submitted call, discards the result and retries the same inputs.

A separate device call selects the token and its log probability and chooses the next input for each row. This keeps the
ordinary decoder executable identical across the mixed and serial runs. The extra call materializes logits on the
device. The candidate downloads only token IDs and model log probabilities during generation. The report counts these
bytes separately from the final cache snapshot.

For literal prompts, put the release `tokenizer.json` in the [Mini directory](#loading-weights-and-estimating-memory).
Supply one `--prompt` per row in place of the synthetic prefix options. [`ryft-sequences`][ryft-sequences] loads the
release tokenizer, which must reproduce the text without interpreting special tokens. The decoder reads each prompt
without applying a chat template. Use public test inputs because the JSON includes each prompt's token IDs for
independent replay.

```sh
cargo run --release -p ryft-experiments --features performance-benchmarking,cuda-13 --bin inkling_2_decode -- \
  --mini "$mini" --platform cuda --capacity 8 --greedy-steps 3 --prompt "The answer is" --prompt "The answer is four"
```

The ordinary reference runs one active row at a time at the same compiled width. It downloads the logits, selects the
first maximum independently and normalizes in double precision. Validation requires identical token IDs and cache bytes
and absolute log probability error of at most `2e-5`. The optional `--refresh-output` negates the output projection on
device and repeats both runs from the empty cache with the same executables. This synthetic weight change exercises
replacement without training. The memory estimate counts four caches and any replacement projection. Use the CUDA setup
above with `--append-kernel` to check the same feedback path with the cuTile cache update. Both profiles use contiguous
per-row caches.

To isolate the cuTile stores from the model's `BF16` arithmetic, use the same CUDA environment and run the following
check. It compares both updated arrays against raw host bytes for the two-row, eight-slot test shape. Each case discards
one completed call and retries from the original buffers, including paused and out-of-range positions.

```sh
RYFT_INKLING_2_COMPARE_APPEND=1 timeout 600 cargo test --locked --release -p ryft-experiments \
  --features cutile,cuda-13 --lib -- --exact inkling_2_decode::benchmark::test_append_on_cuda \
  --nocapture --test-threads=1
```

### Comparing Projections

To measure the cost of gathering selected expert matrices, use the [CUDA setup](#checking-the-cutile-cache-update) and
run both orders in separate processes. Use `--reverse` only for projection comparisons and run `--append-kernel`
separately. Set `mini` to the directory containing the pinned release. Use `--estimate-only` first to check the
additional storage. Omit `--mini "$mini"` for the reduced model. The commands below use GNU `timeout`.

```sh
(
  export XLA_FLAGS=--xla_gpu_enable_command_buffer=
  result=0
  for order in '' --reverse; do
    timeout 600 cargo run --locked --release -p ryft-experiments --features performance-benchmarking,cuda-13,cutile \
      --bin inkling_2_decode -- --platform cuda --mini "$mini" --capacity 8 --prefix-lengths 1 \
      --compute-type bf16 --samples 16 --compare-projections $order || result=1
  done
  exit "$result"
)
```

For a single row, replace `--compare-projections` in both runs with one of the following options.

- `--compare-gate-up` runs `ordinary` and `direct_shared`.
- `--compare-down` also runs `direct_grouped`. Compare its `total_ns` with `direct_shared` to isolate the cost of direct
  down. The `timing_screen` compares each variant with `ordinary` and therefore measures the combined change for
  `direct_grouped`.

Both comparisons skip vocabulary preparation. Every `F32` logit must match the ordinary step bit for bit, including the
sign of zero. Inspect `ordinary_comparison.mismatched_logits`, `first_mismatch` and `largest_mismatch` in each variant.
On Mini, `--skip-reference` skips the separate full-sequence diagnostic. The comparison to the ordinary step always
runs.

#### Reading the Projection Results

Each process imports the weights once. The `projection_order` field gives the order of the measured series in
`variants`. The ordinary step gathers the matrices for the sorted expert indices and uses the model's usual
contractions. For one eligible row, [`direct_shared`](src/inkling_2_decode/experts.rs) reads the resident `BF16` gate
and up matrices in the contraction. `direct_grouped` extends this through the down projection, where each selected slot
has a separate activation vector. Both standalone projections accumulate in `F32` and return `BF16`. The profiled down
kernels return their `F32` sums to XLA. As in the ordinary grouped dot, conversion to `BF16` precedes the transpose from
expert-first to token-first order. XLA can then retain the rounding for a standalone result and omit it when the decoder
sums over experts in `F32`.

`DirectExpertProjector::new` takes the target of the device and uses the product precision and addition order observed
for that target and shape. With eight selected experts, two contractions differ between the B200 and the DGX Spark.

| Projection       | Rows × depth | B200 (`sm_100`)                        | DGX Spark (`sm_121`)                  |
|------------------|--------------|----------------------------------------|---------------------------------------|
| Mini gate and up | 2304 × 2304  | `BF16` matrix products summed in `F32` | 32 interleaved sums per row           |
| Reduced down     | 128 × 64     | Two adjacent `BF16` products per sum   | Four adjacent `BF16` products per sum |

On both devices the reduced decoder passes the `F32` sums of its 128 × 128 gate and up projection directly to the
activation to match the ordinary decoder. A standalone call returns `BF16`.

On both devices Mini down rounds each product to `BF16` and accumulates four adjacent products at a time in each of 96
partial sums. It reduces three groups of 32 separately, then adds the first and third totals before the second. The tiny
and reduced profiles also round products to `BF16`, with a single group per row. Other devices use the DGX Spark order
and round the reduced gate and up sums to `BF16` before the activation. Shapes and compiler or library choices can
change the reduction order and affect later routing. Check bitwise agreement on the target before relying on a direct
kernel. Packed batches keep the dense projector.

The independent `prepared_vocabulary` control uses ordinary routing. It retains the `F32` master and stores only the
usable rows in a separate `BF16` matrix. Refresh that matrix when replacing the decoder. Charge
`prepared_vocabulary_bytes`, `preparation_compile_seconds` and `preparation_seconds` separately from resident calls. The
logical expert and route sizes describe the selected data. They cannot measure memory traffic.

Each series compiles its own step and builds its own prefix. The benchmark compares the warmup with the last sample,
checks the prefix and returned state byte for byte against the ordinary step, and checks finite outputs, lengths and
greedy tokens. It also submits one more call, cancels publication, waits for completion and discards the result.
`cancellation_drain_ns` measures that wait and release. The committed prefix must remain unchanged. There is no
mid-kernel interrupt. A failed validation prints the report before returning an error. The full-sequence comparison and
timing screens are diagnostic. Check both timing orders and the control workloads separately before accepting a speedup.

#### Testing Projections in Isolation

For isolated [projection tests](src/inkling_2_decode/benchmark.rs), use the same assembler and command
buffer settings. Each case uses two runtime routes, four warmup pairs and 32 measured pairs with alternating order. The
first test checks both outputs against an exact integer contraction. The other two compare `BF16` bits against the
ordinary projector for cancellation triples and dense products on the reduced and Mini shapes. The down test also
compares the `F32` bits in two more cases, widening the results and summing the widened results over experts. All three
tests check that weights, activations and indices remain unchanged.

```sh
export XLA_FLAGS=--xla_gpu_enable_command_buffer=
RYFT_INKLING_2_COMPARE_PROJECTIONS=1 timeout 600 cargo test --locked --release -p ryft-experiments \
  --features cutile,cuda-13 --lib -- --exact inkling_2_decode::benchmark::test_projections_on_cuda \
  --nocapture --test-threads=1
RYFT_INKLING_2_COMPARE_GATE_UP=1 timeout 600 cargo test --locked --release -p ryft-experiments \
  --features cutile,cuda-13 --lib -- --exact inkling_2_decode::benchmark::test_gate_up_on_cuda \
  --nocapture --test-threads=1
RYFT_INKLING_2_COMPARE_DOWN=1 timeout 600 cargo test --locked --release -p ryft-experiments \
  --features cutile,cuda-13 --lib -- --exact inkling_2_decode::benchmark::test_down_on_cuda \
  --nocapture --test-threads=1
```

Run on an idle device. XLA can select a different cuBLASLt algorithm on a fresh compilation, changing the ordinary sum
even with identical inputs. To reproduce a passing comparison, add
`--xla_gpu_dump_autotune_results_to=/absolute/path/to/profile.textproto` to `XLA_FLAGS` on the first run. In a fresh
process on the same device and software stack, replace that flag with
`--xla_gpu_load_autotune_results_from=/absolute/path/to/profile.textproto` and
`--xla_gpu_require_complete_aot_autotune_results=true`. Use a separate file for each workload. Keep command buffers
disabled in both processes. A failed equality check disqualifies that profile.

[ryft-checkpoints]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-checkpoints/README.md
[ryft-models]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-models/README.md
[ryft-optimizers]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-optimizers/README.md
[ryft-sequences]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-sequences/README.md
[ryft-xla]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-xla/README.md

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
