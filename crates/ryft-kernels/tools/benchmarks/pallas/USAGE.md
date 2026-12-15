**Pallas Tensor-Memory Controls**

---

*Compare JAX/XLA and explicit Blackwell tensor-core schedules on Ryft's fixed product workload.*

---

The [Pallas control](tensor_memory.py) uses the same `BF16` operands and `F32` results as the
[Ryft tensor-memory benchmark](../kernels/tensor_memory.rs). It runs separately from the
[main benchmark suite](../USAGE.md) and installs nothing.

## Run

Use an isolated Python 3.12 environment with NumPy, JAX and its matching CUDA backend. The B200 runs used
JAX and jaxlib 0.12.1 with CUDA 13.2. Lowering alone needs no GPU. Run the following from the checkout root.

```sh
tools=crates/ryft-kernels/tools/benchmarks/pallas
timeout 600 python3 -B "$tools/tensor_memory.py" --lower
```

Select the same idle Blackwell GPU for every run. Set `CUDA_VISIBLE_DEVICES` to its full `GPU-…` UUID from
`nvidia-smi -L` to let the decoder check the device against the trace. Use a new output directory for each
comparison. The final command writes a summary of the two unprofiled processes to standard output.

```sh
export XLA_FLAGS=--xla_gpu_enable_command_buffer= XLA_PYTHON_CLIENT_PREALLOCATE=false
out=$(mktemp -d)
timeout 600 python3 -Bu "$tools/tensor_memory.py" > "$out/forward.log"
timeout 600 python3 -Bu "$tools/tensor_memory.py" --reverse > "$out/reverse.log"
python3 -B "$tools/analyze_tensor.py" "$out"
```

For separate GPU timings, provide Nsight Systems and the Python `nvtx` package. Save the three logs and
the SQLite export together. The [decoder](analyze_tensor.py) and [tests](test_tensor.py) use only the
Python standard library and can run offline.

```sh
timeout 600 nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --export=sqlite \
    -o "$out/trace" python3 -Bu "$tools/tensor_memory.py" --profile > "$out/profile.log"
python3 -B "$tools/analyze_tensor.py" "$out" --profile > "$out/summary.json"
python3 -B "$tools/test_tensor.py"
```

## Interpret the comparison

Each case computes one `[128, 16] × [16, 32]` product or the sum of two products with distinct operands.
The host computes an independent integer reference. Even the largest possible partial sum, bounded by
32 × 125², fits exactly in `F32`. The sample digest covers both seeds, all operand bytes and both references.
Each executable is serialized and reloaded. Input and output bytes are checked before and after timing
and again with replacement inputs.

- **`xla`** uses ordinary matrix products and an addition for the pair.
- **`serial`** waits for each tensor-memory MMA before continuing.
- **`pipeline`** can transfer the second pair while the first MMA is outstanding.
- **`warp`** assigns one warp to transfers and one to MMA issue, then the full warpgroup stores the result.

Pallas uses one 128-thread block and TMA copies into swizzled shared memory. Ryft can use different
transfer mechanisms, temporary storage and warp assignments. Cross-runtime timings include these differences.

The two unprofiled processes reverse compilation and call order. Each rotates cases across four warmups
and 32 synchronized calls. Host median and nearest-rank p95 cover resident dispatch through completion.
`reload_ns` includes serialization. The profile contributes only GPU statistics. `busy_ns` counts the union
of CUDA kernel intervals, while `span_ns` includes gaps between launches within a call. Check `copy_count`
for unexpected transfers or fills. Nsight kernel names and SQLite schemas can vary by version. Inspect
the raw trace if the decoder rejects a launch. Kernel intervals alone cannot prove instruction overlap.
