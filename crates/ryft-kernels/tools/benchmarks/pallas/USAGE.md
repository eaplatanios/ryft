**Pallas Tensor-Memory Controls**

---

*Compare JAX/XLA and explicit Blackwell tensor-core schedules on Ryft's fixed product workload.*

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
