**FlexAttention Control**

---

*Compare PyTorch's FlexAttention with Ryft on the same long prompt tree.*

---

[FlexAttention](https://pytorch.org/blog/flexattention/) compiles a mask written in Python into an attention kernel.
The [benchmark](prompt_tree.py) runs it on the cases exported by the [prompt tree runner](../prompt_tree/USAGE.md) and
checks the output and all three gradients against the same expected arrays as the [Pallas control](../pallas/USAGE.md).

## Check the Block Lists Without a GPU

FlexAttention skips blocks of tokens with no visible pairs and evaluates the mask only in partially visible blocks.
PyTorch's own `create_block_mask` evaluates every pair of tokens, which is about 3.6 billion for the full tree. The
benchmark finds the blocks directly from the subtree ends instead. The test compares them with a complete mask.

Use an isolated Python 3.12 environment with NumPy and PyTorch. The B200 runs used PyTorch 2.16.0 with CUDA 13.2. The
`flash` backend also needs `flash-attn-4[cu13]`, version 4.0.0b45 in these runs.

```sh
tools=crates/ryft-kernels/tools/benchmarks/flex
python3 -B "$tools/test_prompt_tree.py"
```

## Measure on One GPU

Set `small_dir` and `case_dir` to the 2,048-token and full exports for one layer. Expose one idle B200 with
`CUDA_VISIBLE_DEVICES` and use the same GPU as for the Ryft and Pallas runs. The first command also compares the
results with a dense `float64` reference.

```sh
timeout 600 python3 -Bu "$tools/prompt_tree.py" --case "$small_dir" --backend flash --pass all --calls 0 --reference
timeout 600 python3 -Bu "$tools/prompt_tree.py" --case "$case_dir" --backend flash --pass all
timeout 600 python3 -Bu "$tools/prompt_tree.py" --case "$case_dir" --backend flash --pass all --reverse
```

`forward` computes the output, `backward` computes the three gradients from a saved output and `joint` does both. Each
call is synchronized. Add `--queued 4` to time batches of calls as well. Compilation, warmup, checks and mask
construction stay outside the timer. Every array must have relative L2 error below 0.01.

## Choose a Backend

- **`flash`** uses the FlashAttention-4 kernels. On a B200 it supports the local layer, which has 256 channels. It
  rejects the global layer because its kernel for 512 channels does not support block sparsity.
- **`triton`** supports both layers.

FLASH adds up query gradients in whatever order blocks finish, so `dq` changes slightly between identical calls. Pass
`--deterministic` to fix the order. In Ryft's kernels a single block owns each output row and adds its terms in a fixed
order, so report both settings.

Triton's defaults are slow at these sizes. `--tune` lets PyTorch pick a configuration, but it times candidates on a
synthetic mask and did not finish within 10 minutes for the global layer. Timing the configurations on the exported tree
gave faster kernels. Pass them with `--option`.

| Layer | Blocks | Forward tile, stages, warps | Backward tiles, stages, warps |
| --- | --- | --- | --- |
| Local | `128 128` | `128 × 64`, 2, 8 | `32 × 64` and `64 × 32`, 4, 8 |
| Global | `64 64` | `32 × 32`, 2, 4 | `32 × 32` and `32 × 32`, 2, 8 |

```sh
timeout 600 python3 -Bu "$tools/prompt_tree.py" --case "$case_dir" --backend triton --pass all --blocks 64 64 \
    --option fwd_BLOCK_M=32 --option fwd_BLOCK_N=32 --option fwd_num_stages=2 --option fwd_num_warps=4 \
    --option bwd_BLOCK_M1=32 --option bwd_BLOCK_N1=32 --option bwd_BLOCK_M2=32 --option bwd_BLOCK_N2=32 \
    --option bwd_num_stages=2 --option bwd_num_warps=8
```

The arrays keep the token, head, channel order of the export and are passed to PyTorch as strided views, so neither side
pays for a layout conversion. `--layout heads` stores the heads first instead. It made no measurable difference.
