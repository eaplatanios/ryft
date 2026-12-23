**Pallas Tensor-Memory Controls**

---

*Compare Blackwell schedules for matrix products and [prompt tree attention](#compare-prompt-tree-attention).*

---

When summing two matrix products, can you save time by loading the second pair of operands while the first product runs?
The [Pallas control](tensor_memory.py) uses the same `BF16` operands and `F32` results as the [Ryft tensor-memory
benchmark](../kernels/tensor_memory.rs). It runs separately from the [main benchmark suite](../USAGE.md) and installs
nothing.

## Run

### Run Checks Without a GPU

Run these commands from the checkout root. The [decoder](analyze_tensor.py) and its [tests](test_tensor.py) need only
the Python standard library. You can run the tests offline or use the decoder with saved logs.

```sh
tools=crates/ryft-kernels/tools/benchmarks/pallas
python3 -B "$tools/test_tensor.py"
```

To check CUDA lowering, use GNU `timeout` and an isolated Python 3.12 environment with NumPy, JAX and its matching CUDA
backend. The B200 runs used JAX and jaxlib 0.12.1 with CUDA 13.2. The command prints the MLIR character count for each
variant and product count. It stops before compiling or executing the kernels.

```sh
timeout 600 python3 -B "$tools/tensor_memory.py" --lower
```

### Measure Both Orders on One GPU

In the same environment, select one idle Blackwell GPU for every run. Set `CUDA_VISIBLE_DEVICES` to its full `GPU-…`
UUID from `nvidia-smi -L` so the decoder can check the device against the trace. Use a new output directory for each
comparison. The last command checks both logs and prints the results for each process order.

```sh
export XLA_FLAGS=--xla_gpu_enable_command_buffer= XLA_PYTHON_CLIENT_PREALLOCATE=false
out=$(mktemp -d)
timeout 600 python3 -Bu "$tools/tensor_memory.py" > "$out/forward.log"
timeout 600 python3 -Bu "$tools/tensor_memory.py" --reverse > "$out/reverse.log"
python3 -B "$tools/analyze_tensor.py" "$out"
```

### Add GPU Timings

For a separate profile, install Nsight Systems and the Python `nvtx` package. Run the same workload on the same GPU.
Keep `profile.log` and the SQLite export `trace.sqlite` alongside `forward.log` and `reverse.log`. The decoder combines
the unprofiled host timings and the GPU measurements in `summary.json`.

```sh
timeout 600 nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --export=sqlite \
    -o "$out/trace" python3 -Bu "$tools/tensor_memory.py" --profile > "$out/profile.log"
python3 -B "$tools/analyze_tensor.py" "$out" --profile > "$out/summary.json"
```

## Interpret the Comparison

Each case computes one `[128, 16] × [16, 32]` product or the sum of two products with distinct operands. The host
computes an independent integer reference. Even the largest possible partial sum, bounded by 32 × 125², fits exactly in
`F32`. The sample digest covers both seeds, all operand bytes and both references. Each executable is serialized and
reloaded. Input and output bytes are checked before and after timing and again with replacement inputs.

Compare `serial` with `xla` for either workload. Only the two-product workload has a second pair of operands to
transfer, so it adds `pipeline` and `warp`.

- **`xla`** uses ordinary matrix products and an addition for the pair.
- **`serial`** waits for each tensor-memory MMA before continuing.
- **`pipeline`** can transfer the second pair while the first MMA is outstanding.
- **`warp`** assigns one warp to transfers and one to MMA issue, then the full warpgroup stores the result.

Pallas uses one 128-thread block and TMA copies into swizzled shared memory. Ryft can use different transfer mechanisms,
temporary storage and warp assignments. Cross-runtime timings include these differences.

The two unprofiled processes reverse compilation and call order. Each rotates cases across four warmups and 32
synchronized calls. Host median and nearest-rank p95 cover resident dispatch through completion. `reload_ns` includes
serialization. The profile contributes only GPU statistics. `busy_ns` counts the union of CUDA kernel intervals, while
`span_ns` includes gaps between launches within a call. Check `copy_count` for unexpected transfers or fills. Nsight
kernel names and SQLite schemas can vary by version. Inspect the raw trace if the decoder rejects a launch. Kernel
intervals alone cannot prove instruction overlap.

## Compare Prompt Tree Attention

The [Pallas benchmark](prompt_tree/__main__.py) computes grouped-query attention, the inner product of each output
row with its cotangent and the gradients of queries, keys and values. The default input matches the CUDA path of
[Ryft's example](../../../../ryft/examples/kernels/prompt_tree_attention/main.rs). Two prompts share 16 tokens and
another prompt starts at token 192. The [dense reference](prompt_tree/reference.py) computes every gradient in
`float64` without using the visit lists.

Use Python 3.12 with JAX, jaxlib and the CUDA 13 plugin at version 0.12.1. Run the first command on a host with
the CUDA lowering available. The other commands require one visible B200.

```sh
tools=crates/ryft-kernels/tools/benchmarks/pallas
timeout 600 python3 -B "$tools/prompt_tree" --lower
export XLA_FLAGS=--xla_gpu_enable_command_buffer= XLA_PYTHON_CLIENT_PREALLOCATE=false
timeout 600 cargo run --release -p ryft --features mosaic,cuda-13 --example kernels_prompt_tree_attention -- --cuda
timeout 600 python3 -Bu "$tools/prompt_tree" --calls 11
```

The Rust example runs once to check correctness. The Python command also reports synchronized host latency.
To compare device execution, profile each warmed program separately with Nsight Systems and measure from the start
of its first kernel to the end of its last kernel in each call.

Both implementations accept `BF16` matrices in token, head, channel order. The queries include any desired scaling.
They traverse the same tiles in the same order, round weights and score cotangents to `BF16` before multiplication,
accumulate in `F32` and sum gradients across the heads of each group in `F32`. Pallas uses one 128-thread warpgroup
and three transfer slots. TMA reads strided rows directly. Ryft packs the streamed matrices in the compiled program
and uses two additional warps to issue copies and matrix operations. Count that packing and both reductions in the
device span. Keep compilation, input transfers, reference calculations and output comparisons outside the timer.

### Check a Long Sequence

Pass `--case DIRECTORY` to compare an existing Ryft run. The benchmark reads the matrices and visit tables directly,
so it needs no prompt text or tokenizer. Keep private exports on their original machine. The directory must contain
`manifest.json` and one dense, little-endian, row-major file per array. Each entry maps a name to its filename,
data type and shape, for example `"ends": {"file": "ends.bin", "dtype": "u32", "shape": [60032]}`.

Let `T` be a positive multiple of 128 up to 65,536, `H` the number of query heads and `G` the number of groups.
Each group has `H / G` query heads. The [reader](prompt_tree/case.py) checks the dimensions, lengths and live tile
indices before launching a kernel.

| Arrays | Type | Shape |
| --- | --- | --- |
| `q`, `dy`, `o`, `dq` | `bf16` | `[T, H, 256]` |
| `k`, `v`, `dk`, `dv` | `bf16` | `[T, G, 256]` |
| `ends` | `u32` | `[T]` |
| `max`, `norm`, `projection` | `f32` | `[H, T]` |
| `{pass}_tiles` | `u8` | `[T / 128, windows * 256]` |
| `{pass}_counts` | `u32` | `[T / 128, windows]` |

Use four windows of 64-token tiles for `forward` and `dv`, and eight windows of 32-token tiles for `dq` and `dk`.
Each count gives the number of live bytes at the start of the corresponding 256-byte window. Each byte indexes
a tile relative to that window. A key is visible from its own index through the token before its exclusive subtree
end. The saved row maximum, exponential sum and output-cotangent inner product are checked separately. The timed
program computes its own statistics. It checks every element of the output and gradients before and after timing,
requiring relative L2 error below 0.01 for each array.

Set `case_dir` to the export directory. Measure host latency in a separate process from the profile. Use a fresh
output directory and the same visible GPU and command buffer settings for both runs.

```sh
out=$(mktemp -d)
timeout 600 python3 -Bu "$tools/prompt_tree" --case "$case_dir" --calls 11
timeout 600 nsys profile --trace=cuda --sample=none --cpuctxsw=none --export=sqlite \
    -o "$out/tree" python3 -Bu "$tools/prompt_tree" --case "$case_dir" --calls 7
```

Inspect the final seven complete calls in the trace. Each starts with `tree_forward` and includes `tree_dq`,
`tree_dk`, `tree_dv` and the reductions. Exclude the earlier call that returns just the statistics, the numerical
check and the warmup. Compare medians of complete calls. Adding the median time for each kernel can hide launch
gaps and combines observations from different calls.
