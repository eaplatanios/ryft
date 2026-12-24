**Prompt Tree Attention**

---

*Compare local and global attention on one B200, from the forward pass through all three gradients.*

---

## Build the Controls

Run from the root of a disposable Ryft checkout on Linux with CUDA 13. Set `RYFT_CUTILE_TILEIRAS` to the
[cuTile assembler](../../../../ryft-cuda/README.md#installation-and-identity) and `PJRT_PLUGIN_CUDA_13_LIB`
to the CUDA 13 PJRT plugin. The [generator](prepare.py) writes a new binary target in that checkout. It reads
the [example kernels](../../../../ryft/examples/kernels/prompt_tree_attention/kernels.rs) and specializes the
head groups, tile sizes and visit encoding. Use a fresh destination after changing the kernels.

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
```

Each 2,048-token check follows parent pointers in a branching forest with singleton padding. The reference computes
the output and gradients in `f64`. Each requested tensor must have relative L2 error below 0.01. Forward runs
also check saved statistics against cuTile. Repeat with `TREE_LAYER=global` and a new case directory.
The local layer groups 32 query heads in pairs with 256 channels. The global layer groups them in eights
with 512 channels.

- `cutile` visits tiles in 256-entry windows using `U8` indices. `absolute` uses one counted loop over the same
  ordered visits using `U32` indices with clamping enabled. Both use eight worker warps and own 128 output
  rows locally and 64 globally.
- `mosaic` always owns 128 rows. The local layer uses the example's windowed indices and the Tensor Memory
  Accelerator to load matrix tiles. The global layer uses absolute indices because unrolling eight windows
  exceeds the synchronization analysis budget for the key gradient. The compiler splits 512 output channels
  across blocks and repeats the score products.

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

Run the [Pallas control](../pallas/USAGE.md#check-a-long-sequence) on each export.
Repeat for the global layer. Its Mosaic programs can take several seconds per call. Run one pass per process,
such as `TREE_PASS=joint`, with `TREE_CALLS=3` and `TREE_QUEUED=2` for both sides of a shorter comparison.
Record compiler refusals and timeouts separately.

To check changed inputs, set `TREE_SEED=109` during export and `TREE_CALLS=0` for the comparisons. Keep
`TREE_ENDS` fixed. In the global layer the two cuTile paths use 16-token visits for `dq` and `dk`. Mosaic uses
32-token visits. The `forward` and `dv` widths are 64 locally and 32 globally.

`all` runs `forward`, `dq`, `dk`, `dv`, `backward` and `joint` in order. `reverse` reverses that order. Each name
also selects one pass. The standalone gradients use saved statistics from the export. Backward starts with
the saved output, maxima and normalizers and computes the inner product with the output cotangent. The joint
program computes those values itself and returns the output and three gradients. Every timed program includes
its layout conversions, masking and reductions across shared heads.

The [runner](main.rs) reports compile time and executable memory separately. Each `depth` line gives sorted
milliseconds per call after warming that depth. Depth one synchronizes each call. A larger depth submits
independent calls on the same resident inputs and waits for every result. Set `TREE_QUEUED=0` for synchronized
calls only. Checks before and after measurement include full output readback outside the timer. For GPU times,
capture a separate Nsight Systems trace with `TREE_CALLS=3 TREE_QUEUED=0`. After the initial check and one
warmup per pass, measure both the main kernel and the span from the first to the last GPU kernel of each call.
