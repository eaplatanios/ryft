**Prompt Tree Attention**

---

*Compare local and global attention on one B200, from the forward pass through all three gradients.*

---

## Build the Controls

Run from the root of a disposable Ryft checkout on Linux with CUDA 13. Set `RYFT_CUTILE_TILEIRAS` to the
[cuTile assembler](../../../../ryft-cuda/README.md#installation-and-identity) and `PJRT_PLUGIN_CUDA_13_LIB` to the CUDA
13 PJRT plugin. The [generator](prepare.py) writes a new binary target in that checkout. It reads the
[example kernels](../../../../ryft/examples/kernels/prompt_tree_attention/kernels.rs) and
[fused backward pass](../../../../ryft/examples/kernels/prompt_tree_attention/fused.rs) and specializes the head groups,
tile sizes and visit encoding. Use a fresh destination after changing the kernels.

```sh
tools=crates/ryft-kernels/tools/benchmarks
python3 -B "$tools/prompt_tree/prepare.py" crates/ryft/src/bin/prompt_tree
timeout 600 cargo test --release -p ryft --features mosaic,cutile,cuda-13 --bin prompt_tree
timeout 600 cargo build --release -p ryft --features mosaic,cutile,cuda-13 --bin prompt_tree
runner=${CARGO_TARGET_DIR:-target}/release/prompt_tree
```

## Check Both Layers

Expose one idle B200 with `CUDA_VISIBLE_DEVICES`. Keep the case directories on that host. The first run writes the
inputs, visits, results and statistics in the [Pallas case format](../pallas/USAGE.md#check-a-long-sequence).
The other runs read the same inputs and rebuild the tables from the same exclusive subtree ends.

```sh
export XLA_FLAGS=--xla_gpu_enable_command_buffer= XLA_PYTHON_CLIENT_PREALLOCATE=false
export TREE_LAYER=local TREE_SMALL=1 TREE_CALLS=0
cases=$(mktemp -d)
export TREE_CASE="$cases/$TREE_LAYER-small"
TREE_BACKEND=cutile TREE_PASS=export timeout 600 "$runner"
TREE_BACKEND=absolute TREE_PASS=joint timeout 600 "$runner"
TREE_BACKEND=mosaic TREE_PASS=joint timeout 600 "$runner"
TREE_BACKEND=fused TREE_PASS=joint TREE_REPEATS=3 timeout 600 "$runner"
```

Each 2,048-token check follows parent pointers in a branching forest with singleton padding. The reference computes
the output and gradients in `f64`. Each requested tensor must have relative L2 error below 0.01. Forward runs
also check saved statistics against cuTile. Repeat with `TREE_LAYER=global` and a new case directory.
The local layer groups 32 query heads in pairs with 256 channels. The global layer groups them in eights
with 512 channels.

- `cutile` visits tiles in 256-entry windows using `U8` indices. `absolute` uses one counted loop over the same
  ordered visits using `U32` indices with clamping enabled. Both use eight worker warps and own 128 output
  rows locally and 64 globally.
- `mosaic` always owns 128 rows and uses the hardware approximation for `F32` exponentials. The local layer uses the
  example's windowed indices. The global layer uses one counted loop with absolute indices, avoiding the cost of
  unrolling a long sequence of windows. The compiler splits 512 output channels across blocks and repeats the score
  products.
- `fused` uses the same Mosaic forward pass. Each backward program owns a tile of keys and values and visits every query
  head that shares them before advancing to the next query tile. It scans from the first key to the largest subtree end
  without a backward visit table. Both layers use 128-by-128 tiles and two pipeline stages. The backward pass requests
  `ProductSchedule::SplitProducts`. Mosaic chooses the launch so the blocks cooperate on 256 output channels. The global
  layer repeats the score products for the second set of 256 channels. Within each set all three gradients reuse the
  probabilities. The backward pass computes one reciprocal per query row and uses the hardware approximation for F32
  exponentials. The query and key gradients also share the score derivatives. Programs reduce partial query gradients
  in F32. The order can vary between calls and the GPU can flush subnormals to zero.

For a quick check, run the [example](../../../../ryft/examples/kernels/prompt_tree_attention/main.rs) with
`--cuda --fused`. Add `--global` for 512 channels. Both check every output and gradient on a 256-token tree with
two query heads.

## Measure a Long Sequence

Set `TREE_ENDS` to a file of 60,032 little-endian `u32` subtree ends in depth-first order. An entry at index
`i` includes the rows from `i` through `ends[i] - 1`. All four matrices are deterministic BF16 inputs. Queries
already include any desired scaling. Use one new case directory per layer and seed.

```sh
unset TREE_SMALL
export TREE_LAYER=local TREE_CASE="$cases/local-full"
TREE_BACKEND=cutile TREE_PASS=export timeout 600 "$runner"
export TREE_CALLS=7 TREE_QUEUED=4
for backend in mosaic cutile absolute; do
    TREE_BACKEND=$backend TREE_PASS=all timeout 600 "$runner"
done
for backend in absolute cutile mosaic; do
    TREE_BACKEND=$backend TREE_PASS=reverse timeout 600 "$runner"
done
```

Compare the fused pass with the separate Mosaic kernels using three synchronized samples per pass.

```sh
for backend in mosaic fused; do
    for pass in backward joint; do
        TREE_BACKEND=$backend TREE_PASS=$pass TREE_CALLS=3 TREE_QUEUED=0 timeout 600 "$runner"
    done
done
```

Run the [Pallas](../pallas/USAGE.md#check-a-long-sequence) and [FlexAttention](../flex/USAGE.md#measure-on-one-gpu)
controls on each export. Repeat for the global layer. Set `TREE_PASS=joint` to compare just the combined call. Record
compiler refusals and timeouts separately.

Keep command buffers disabled for the matched runs. The cuTile runtime requires this for both index formats. To measure
Mosaic separately with the default XLA settings, run `XLA_FLAGS='' TREE_BACKEND=mosaic TREE_PASS=joint timeout 600
"$runner"`. The runner prints the command buffer setting with the case details.

To check changed inputs, set `TREE_SEED=109` during export and `TREE_CALLS=0` for the comparisons. Keep `TREE_ENDS`
fixed. For a separate check of reduction order, set `TREE_REPEATS=3` with `TREE_PASS=joint` or `backward`. Every
repetition checks the results against the control. The runner also reports the number of query gradient elements with
different BF16 bits from the first call and the maximum absolute difference. The default is one check.

The separate kernels visit 32 tokens at a time for `dq` and `dk` locally and 16 globally. For `forward` and `dv`, Mosaic
visits 64 tokens in both layers. The cuTile paths use 64 locally and 32 globally. The different groupings can change
rounding in the global output and gradients. Mosaic uses two pipeline stages globally. Locally it uses three stages for
`forward` and `dv` and four for `dq` and `dk`.

`all` runs `forward`, `dq`, `dk`, `dv`, `backward` and `joint` in order. For `fused`, only `backward` and `joint` apply.
`reverse` reverses that order. Each name also selects one pass. The standalone gradients use saved statistics from the
export. Backward starts with the saved output, maxima and normalizers and computes the inner product with the output
cotangent. The joint program computes those values itself and returns the output and three gradients.

The runner reports host visit table construction separately and places all inputs on the GPU before timing. Each timed
call includes layout conversions, masking and reductions across shared heads. The fused pass starts with a fresh zero
query gradient in F32 and converts the accumulated result to BF16. Like the [FlashAttention-4 control][fa4] in
version 4.0.0b45, it accumulates key and value gradients across each group in F32 before rounding to BF16. The
separate kernels round each query head's contributions to BF16 before summing them in F32 and converting back
to BF16. Compare relative errors when the rounding points differ.

[fa4]: https://pypi.org/project/flash-attn-4/4.0.0b45/

The [runner](main.rs) reports compile time and executable memory separately. Each `depth` line gives sorted
milliseconds per call after warming that depth. Depth one synchronizes each call. A larger depth submits
independent calls on the same resident inputs and waits for every result. Set `TREE_QUEUED=0` for synchronized
calls only. Checks before and after measurement include full output readback outside the timer. For GPU times,
capture a separate Nsight Systems trace with `TREE_CALLS=3 TREE_QUEUED=0`. After the initial check and one
warmup per pass, measure both the main kernel and the span from the first to the last GPU kernel of each call.
