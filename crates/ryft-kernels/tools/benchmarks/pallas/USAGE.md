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
python3 -B "$tools/test_compare_ptx.py"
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

## Compare the Compiled PTX

Use [the offline comparison](compare_ptx.py) to locate differences in transfers, matrix instructions and waits between
two matched launches. Keep the original dumps. The comparison reads them with the Python standard library and writes
JSON to standard output.

To capture fresh PTX on a B200, run `tools=crates/ryft-kernels/tools/benchmarks` from the checkout root before the [Rust
build instructions](../USAGE.md#check-tensor-memory-on-b200). This puts `run.py` on the builder's Python path. Keep
`build` set to the directory containing `test-A`. Select the same GPU and environment as in [the host timing
run](#measure-both-orders-on-one-gpu). Capture in separate processes with empty dump directories.

```sh
tools=crates/ryft-kernels/tools/benchmarks/pallas
out=$(mktemp -d)
mkdir "$out/pallas" "$out/ryft"
(
    set -e
    export MOSAIC_GPU_DUMP_PTX=1 MOSAIC_GPU_DUMP_PTXAS=1
    unset RYFT_COMPILATION_CACHE_DIR
    MOSAIC_GPU_DUMP_TO="$out/pallas" timeout 600 python3 -Bu "$tools/tensor_memory.py" > "$out/pallas.log" 2>&1
    MOSAIC_GPU_DUMP_TO="$out/ryft" RYFT_PJRT_RUN_MOSAIC_GPU_KERNELS=1 timeout 600 "$build/test-A" \
        --ignored --exact kernels::tensor_memory::test_tensor_memory_on_cuda --nocapture > "$out/ryft.log" 2>&1
)
```

Check both logs for successful compilation and validation, including one passing Rust test. Match `products` and
`samples_sha256` before pairing Ryft's `tmem` with `serial`, both `default` and `shared` with `pipeline`, and
`specialized` with `warp`. The last three pairs apply only to two products. The `shared` schedule requests the two
buffers of the Pallas pipeline, while `default` shows the choice of the compiler without a request.

Several modules can share an entry name. Use the [Ryft](../USAGE.md#compare-tensor-memory-with-xla) and
[Pallas](#add-gpu-timings) profiling instructions to trace the launch sequence for each variant. Record the module,
launch role, grid and block dimensions with the compiler versions and flags. Exclude setup and reference kernels. If the
trace cannot identify a unique module, isolate each variant in a separate capture and verify its digest against the
original dump. Leave ambiguous launches unpaired. Set `pallas` and `ryft` to the matched `.ptx` paths and use a separate
output file for each pair.

```sh
python3 -B "$tools/compare_ptx.py" "$pallas" "$ryft" > "$out/pair.json"
```

For a module with several entries, pass `--pallas-entry NAME` or `--ryft-entry NAME` to select the traced symbol. Each
side reports the raw module SHA-256, PTX version, target, entry line range and launch directives. A neighboring `.ptxas`
file contributes its digest and resource lines for the entire module. Check the function name before comparing register
counts and spills. If a dump is missing, check the compiler cache and dump directory before rerunning.

`static_instructions` pairs full opcodes and gives each side's count, predicated count and first source line. A missing
opcode appears as `null`. Inspect the raw instructions for addressing, ordering, loop trips and participating threads.
The counts exclude called functions and give no execution frequencies. Check all launches and measure uninstrumented
calls separately before drawing performance conclusions.

## Compare Prompt Tree Attention

The [Pallas benchmark](prompt_tree/__main__.py) computes grouped-query attention, the inner product of each output
row with its cotangent and the gradients of queries, keys and values. The default input matches the CUDA path of
[Ryft's example](../../../../ryft/examples/kernels/prompt_tree_attention/main.rs). Two prompts share 16 tokens,
another starts at token 192 and token 255 stands alone. The [dense reference](prompt_tree/reference.py) computes
every gradient in `float64` without using the visit lists.

Use Python 3.12 with JAX, jaxlib and the CUDA 13 plugin at version 0.12.1. Check the visit tables and
lower both channel counts without a GPU. The remaining commands require one visible B200.

```sh
tools=crates/ryft-kernels/tools/benchmarks/pallas
python3 -B "$tools/prompt_tree/test_case.py"
timeout 600 python3 -B "$tools/prompt_tree" --lower
timeout 600 python3 -B "$tools/prompt_tree" --channels 512 --lower
export XLA_FLAGS=--xla_gpu_enable_command_buffer= XLA_PYTHON_CLIENT_PREALLOCATE=false
timeout 600 cargo run --release -p ryft --features mosaic,cuda-13 --example kernels_prompt_tree_attention -- --cuda
timeout 600 python3 -Bu "$tools/prompt_tree" --calls 11
```

The Rust example runs once to check correctness. The Python command also reports synchronized host latency.
To compare device execution, profile each warmed program separately with Nsight Systems and measure from the start
of its first kernel to the end of its last kernel in each call.

Both implementations accept `BF16` matrices in token, head, channel order. The queries include any desired scaling.
They traverse the same tiles in the same order, round weights and score cotangents to `BF16` before multiplication,
accumulate in `F32` and sum gradients across the heads of each group in `F32`. Both read strided rows directly.
Pallas uses one 128-thread warpgroup and three transfer slots. Ryft uses two additional warps to issue copies
and matrix operations. Include any layout conversions and both head reductions in the device span. Keep compilation,
input transfers, reference calculations and output comparisons outside the timer.

### Check a Long Sequence

Use the [Rust controls](../prompt_tree/USAGE.md) to export a comparison case and pass its directory with `--case`.
The benchmark reads the matrices and visit tables directly, so it needs no prompt text or tokenizer.
Keep private exports on their original machine. The directory must contain
`manifest.json` and one dense, little-endian, row-major file per array. Each entry maps a name to its filename,
data type and shape, for example `"ends": {"file": "ends.bin", "dtype": "u32", "shape": [60032]}`.

The [reader](prompt_tree/case.py) checks the dimensions, lengths and live tile indices before launching a kernel.
The token count `T` must be a positive multiple of 128 up to 65,536. Each of the `G` groups has `H / G` query heads.
The local layer uses 256 channels (`C`) and 128 output rows per tile (`R`). The global layer uses 512 channels
and accepts either 64 or 128 rows.

| Arrays | Type | Shape |
| --- | --- | --- |
| `q`, `dy`, `o`, `dq` | `bf16` | `[T, H, C]` |
| `k`, `v`, `dk`, `dv` | `bf16` | `[T, G, C]` |
| `ends` | `u32` | `[T]` |
| `max`, `norm`, `projection` | `f32` | `[H, T]` |
| `{pass}_tiles` | `u8` | `[T / R, windows * 256]` |
| `{pass}_counts` | `u32` | `[T / R, windows]` |

For `forward` and `dv`, visit 64 tokens at a time locally and 32 globally. For `dq` and `dk`, halve those widths.
Allocate one window per 256 tiles, rounding up. The reader also accepts tables sized for 65,536 tokens.
Each count gives the number of live bytes at the start of its window. Each byte indexes a tile relative to
that window. A key is visible from its own index through the token before its exclusive subtree end.

Pallas issues products for 128 output rows. For a 64-row export, the reader merges each pair of sorted visit
lists and prints the original and merged counts. The mask still selects individual positions. The global kernel
uses two transfer slots and splits the result into four blocks of 128 columns so the sum fits in tensor memory.
Each block repeats the projections. Account for this extra work when comparing kernels.

Set `small_dir` to the 2,048-token export and `case_dir` to the full export. Use the same GPU and command buffer
settings as above. Run the Rust and Pallas processes in both orders. Use a fresh directory for the separate
Nsight Systems profile, which also needs the Python `nvtx` package.

```sh
timeout 600 python3 -Bu "$tools/prompt_tree" --case "$small_dir" --reference --calls 0
timeout 600 python3 -Bu "$tools/prompt_tree" --case "$case_dir" --pass all --calls 7 --queued 4
timeout 600 python3 -Bu "$tools/prompt_tree" --case "$case_dir" --pass all --calls 7 --queued 4 --reverse
out=$(mktemp -d)
timeout 600 nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --export=sqlite \
    -o "$out/tree" python3 -Bu "$tools/prompt_tree" --case "$case_dir" --pass all --calls 3 --profile
```

The default `joint` pass computes its own statistics for all three gradients. `backward` starts from the exported
output, row maxima and normalizers and recomputes the inner product with the output cotangent. The individual
gradient passes use the exported statistics, including the inner product for `dq` and `dk`. Use `--pass all` for
`forward`, `dq`, `dk`, `dv`, `backward` and `joint` in that order. Add `--reverse` to reverse the pass order.

The benchmark checks every output element against the export before and after timing. Each array must have
relative L2 error below 0.01. Add `--reference` for an independent dense `float64` check up to 2,048 tokens.
With `--calls 0`, only the initial checks run. Repeat with a second export generated from different matrices.

Each `pallas` record gives the elapsed nanoseconds per batch and the minimum, median and maximum milliseconds
per call. With `--queued 4`, the second record measures four submissions followed by a wait for every result.
Each compiler estimate covers one executable. The final `peak_bytes_in_use` covers the device allocator over
the entire process, including queued outputs in the selected pass order. `None` means the peak is unavailable.

For device times, inspect the `tree/{pass}/{batch_size}/{index}` ranges. Measure from the first launch to the last
completion in each range. Adding median kernel durations would omit gaps and mix different calls.
