# Benchmarking FlashAttention-4 Kernels

Start with [Deriving the Gradients of a FlashAttention-4 Kernel][tutorial] and its [illustrations][cards] to follow one
query through the forward and backward passes. The [single-file Rust example][tour] checks the gradients on the CPU.
Run it with `--compare` to see whether the derived and handwritten gradients produce identical PTX.

The [benchmark][benchmark] runs the same causal definitions on B200 and DGX Spark. Use it to compare
three ways of computing the gradients, to measure a complete forward and backward pass, or to
try batches with padding on B200. See the [timings for both GPUs](#derived-gradients-on-b200-and-dgx-spark).

## Inspect the Programs Without a GPU

The benchmark is a Cargo target in `ryft-cuda`. From the root of a Ryft checkout,
generate PTX for DGX Spark with derived gradients. Cargo runs the benchmark in `crates/ryft-cuda/`.
Use absolute paths for `PTX` and `CASE` so the benchmark and your shell resolve the same files.

```sh
TARGET=sm_121 FORMULAS=derived PTX="$PWD/ptx-spark" \
  cargo bench --locked -p ryft-cuda --features ptx,kernels --bench flash_attention_4
```

For 2,048, 8,192 and 32,768 tokens, the benchmark prints the grid, cluster size, threads per block,
shared memory and PTX version of each kernel. Open `ptx-spark/attention_backward-2048.ptx` and
look for `mma.sync`. Repeat with `TARGET=sm_100a PTX="$PWD/ptx-b200"` for B200 and look for `tcgen05`.
Without `PTX` the program writes no files. Without `TARGET` it uses the first visible GPU, or B200
if there is no driver.

On a matching GPU the benchmark also assembles and replays the shortest case on synthetic inputs.
Install `ptxas` on `PATH` or set `RYFT_PTXAS` to its path. The median printed here measures
synchronized host time. A profiler can show how much of that interval the GPU spent on each pass.

| `FORMULAS` | Source of the arithmetic |
| --- | --- |
| `handwritten` (default) | Direct PTX formulas in the GPU schedules |
| `explicit` | Portable definitions with explicit cotangents |
| `derived` | Portable definitions with Ryft pullbacks for the tile and final normalization |

The [compiler][compiler] also accepts `explicit+exact` and `derived+exact` to disable the B200 polynomial
approximation for some forward exponentials. The hardware exponential still rounds approximately.
The visits, accumulator layout and GPU schedules stay the same.
The [tour defaults to derived gradients](cuda.md#comparing-two-schedules-for-attention)
and can compare the emitted PTX with `explicit`.

## Measure a Pass on Shared Inputs

Use a B200 or DGX Spark with a CUDA 13 driver and `ptxas`. Set `CASE` to a directory of prepared inputs.
This mode uses the first visible GPU and the dimensions in the directory name. It skips the three synthetic
workloads, so `TARGET` and `PTX` have no effect.

```sh
CASE="$PWD/inputs/m4-c128-h32-8192" CALLS=48 WARM_UP=1 FORMULAS=derived \
  cargo bench --locked -p ryft-cuda --features ptx,kernels \
    --bench flash_attention_4
```

Here `m4` means four query heads share each key/value head, `c128` means 128 channels and `h32`
means 32 query heads. The last number is the token count. Supply little-endian `BF16` arrays in
token, head, channel order. For this case `q.bin` and `dy.bin` have shape `[8192, 32, 128]` and
`k.bin` and `v.bin` have shape `[8192, 8, 128]`. For [padding](#sequences-with-padding) prefix the
directory name with, for example, `s4-` for four consecutive sequences of that capacity per file.
Add one little-endian `U32` per sequence in `lengths.bin`.

`WARM_UP` sets the additional warm-up in seconds (default zero). `CALLS` sets the number of measured
replays (default 48). The benchmark prints setup times, each host duration and digests of the images
and complete outputs. It writes or replaces `native-o.bin`, `native-dq.bin`, `native-dk.bin` and
`native-dv.bin` in the input directory with the first and last groups of heads from the last replay.

The [comparison protocol][protocol] gives the input distribution, Nsight Systems command and
FlashAttention-4 calls. Both runs must read the same files and use the same mask and score scale.
For device time, include all helper kernels and memsets. Discard the first eight of the last 48 replays
and take the median of the other 40. Alternate processes and repeat the reference to estimate noise.
The command above measures Ryft only.

### Run the Comparison

Use a Python environment with CUDA-enabled PyTorch and NumPy. The [reference driver][reference]
can generate the inputs without FlashAttention. For the comparison it requires
`flash-attn-4==4.0.0b45` and a machine where its Python interface runs. The commands below use
`jq` and Nsight Systems. Start in the repository root with a new input directory.

```sh
export CASE="$PWD/inputs/m4-c128-h32-8192" WARM_UP=1 CALLS=48
export CUDA_VISIBLE_DEVICES=0 FORMULAS=derived
dir=crates/ryft-cuda/benchmarks/flash_attention_4
python "$dir/reference.py" --generate
benchmark=$(cargo bench --locked -p ryft-cuda --features ptx,kernels \
  --bench flash_attention_4 --no-run --message-format=json | \
  jq -r 'select(.executable != null) | .executable')

profile_attention() {
  name=$1
  shift
  nsys profile --trace=cuda --cuda-graph-trace=node --sample=none \
    --cpuctxsw=none --export=sqlite -o "$name" "$@" &&
    python "$dir/trace.py" "$name.sqlite" > "$name.json"
}
profile_attention first python "$dir/reference.py"
profile_attention ryft "$benchmark"
profile_attention second python "$dir/reference.py"
unset CASE
```

The driver uses scale 1 and causal masking, just like the benchmark. It writes the same sampled
heads to `flash-*.bin`, replacing the previous sample on each run. The [trace reader][trace]
reports `median_us` for the forward kernel, the rest of the graph and the entire graph. Each
median comes from the last 40 replays, so the first two medians need not add up to the third.
Repeat with fresh profile names and reversed order. If the reader reports a gap over 0.5 ms,
repeat the measurement. Compare the difference between the implementations with the difference
between the two reference runs.

## Terms

- **PTX** is the text form of a GPU program. The tool **`ptxas`** of the CUDA toolkit assembles it for one GPU.
- **Tensor cores** are the matrix units of the GPU. One of their instructions multiplies two small matrices.
- **Tensor memory** belongs to the tensor cores of a B200. Each block has 128 rows and 512 columns of `F32` there,
  and the products write their results to it.
- A **warp** is a group of 32 threads that run together, and a **warpgroup** consists of four consecutive warps,
  which have the same number of registers. A **block** is a group of warps on one processor of the GPU, which
  exchange values through fast **shared memory**. The **grid** of a launch contains all its blocks.
- A **cluster** is a group of blocks on neighboring processors that can access the shared memory of each other.
- A **transaction barrier** counts arrivals of threads, bytes of copies and finished products. It completes when all
  of them are there.
- A **tensor fence** orders accesses to tensor memory with the waits and arrivals around them.
- A **proxy fence** orders ordinary loads and stores of shared memory before later accesses of copies and tensor
  cores, which reach this memory on another path.
- A **tile** is the part of a matrix that a block or a cluster handles at a time.
- A **tensor map** describes the shape and strides of an array, so that one instruction can copy a box of it.
- A **CUDA graph** is a recorded sequence of launches that the driver replays as a whole.
- In **grouped-query attention**, several **query heads** (four here) share the keys and values of one **key/value
  head**. A **row head** is a row axis of the backward pass, which interleaves the rows of one or more query heads.
- The **cotangent** of an array, such as dO for O, is the derivative of a scalar with respect to it.
  The **pullback** computes dQ, dK and dV from dO.

## The Pass

For queries Q, keys K and values V, the forward pass computes `O = softmax(QKᵀ)V` over the visible keys of each row
and saves the logarithm of each row's normalizer. The backward pass receives dO, recomputes the probabilities from
Q, K and the normalizer, and adds the contributions of each tile to `F32` accumulators. Smaller kernels prepare
these accumulators and convert them. One CUDA graph contains all launches. On B200 it has seven launches.

```text
Q, K, V ──▶ forward ──▶ O, log normalizer ──▶ preprocess ◀── dO
                                                  │
Q, K, V, dO ─────────────────────┐                │ row statistics
                                 ▼                │
zero dK, dV accumulators ───▶ backward ◀──────────┘
                                 │
                                 └─▶ F32 sums ──▶ postprocess dQ, dK, dV
```

On DGX Spark, `backward` stores dK and dV itself. Only dQ needs postprocessing,
so the graph has four launches.

The scores are not divided by the square root of the number of channels. FlashAttention-4 takes this scale as an
argument, and the comparison with it sets the scale to one. To scale the scores, multiply the queries before the
call and dQ after it, or change the formula as [Changing the Kernel](#changing-the-kernel) describes.

## The Kernels

The schedules in [`ryft::cuda::kernels::ptx::attention`][schedules] adapt FlashAttention-4 4.0.0b45.
See the [license][license] and [differences from FlashAttention-4][differences].

`ryft::cuda::kernels::ptx` records a kernel instruction by instruction while a Rust function runs. The program is
then checked, converted to PTX and assembled by `ptxas`. In the large kernels, the warps of a block have different
_roles_. One loads the inputs, one starts the products, and others compute the exponentials or store results. All of
this then overlaps, so the tensor cores rarely wait. Most of the code makes sure that no role uses data too early.

The main line of this guide is attention with a causal mask on B200, in which each token attends to itself and to
earlier tokens. Start in [the tour][tour]. `tile_gradients` derives the backward formulas there.
Then follow [`Formulas::lower`][compiler] into `Workload::lower`. The benchmark keeps the reference in `graph.rs`
and the file and timing protocol in `benchmark.rs`.

To follow the implementation of the schedules, read [the matrix product example][gram] first. It introduces roles,
transaction barriers and tensor memory. Continue in [the schedules][schedules].

1. `workload` owns the shapes, grids and tensor maps.
2. `bindings` checks the definition of each stage. `compiler` passes the matched formulas to the schedule.
3. `preprocess` prepares the statistics of each row and clears the accumulators. It has one role and no barrier.
4. `postprocess` converts the accumulators. Its threads exchange values through shared memory.
5. `forward` has several roles, a ring of buffers, and products that overlap with the exponentials.
6. `backward` has the same ideas, with two blocks that share each product.
7. `graph` owns the order of the launches. `execution` manages their workspace across replays.

- [Sequences with padding](#sequences-with-padding) need another mask. `forward` and `backward` describe it in their
  last sections, and the code for it says `Mask::Lengths`.
- [DGX Spark](#dgx-spark) has kernels of its own, `forward_registers` and `backward_registers`.
- `dataflow` and the code of `bindings` matter only if you change what a definition may look like.
- `Device` provides the context, stream and memory that a framework normally owns. Other PTX examples share it.

## Lowering Your Own Definitions

Start with [`Workload::for_target`](../api/ryft_cuda/kernels/ptx/attention/struct.Workload.html#method.for_target).
Use 128 channels and four query heads per key/value head. The number of key/value heads must be a power of two.
The token count must be a positive multiple of 256 on B200 or 64 on DGX Spark. Each array must fit in 32-bit
element indices.

Follow [`Formulas::lower`][compiler] from a workload to the three portable definitions.
For batches with padding, the compiler traces one sequence. It passes the verified definitions
to `Workload::lower` on the complete workload. The resulting `LoweredPass` exposes the
programs for inspection before assembly. See `lower` and `inspect` in the [tour][tour]
for the causal version.

Change the shift threshold in `attend` from `-8.0f32` to `-4.0f32` and inspect the `setp.ge.f32` instruction on
B200. The comparison constant changes from `0fc1000000` to `0fc0800000`. A change to the order of the tiles that
the schedule cannot implement returns an error identifying the stage and target. The schedule checks how data
moves through the pass. Check your derivatives numerically whenever you change the formulas.

## Reading the PTX and the Machine Code

The first command writes the derived PTX of all kernels. The comment behind a line names the Rust file, line and column that
recorded it. The other commands print the machine code, with the number of the PTX line in front of its
instructions.

```bash
TARGET=sm_100a PTX="$PWD/ptx" FORMULAS=derived \
  cargo bench --locked -p ryft-cuda --features ptx,kernels \
    --bench flash_attention_4
ptxas -arch=sm_100a -O3 -lineinfo -o forward.cubin ptx/attention_forward-2048.ptx
nvdisasm -c -gp forward.cubin
```

`-lineinfo` adds tables to the file and leaves the instructions as they are. `ptxas` moves instructions and merges
equal ones, so the instructions of one line can be far apart, and some lines have none. The documentation of
`forward` follows one product from Rust to the machine code. In your own program, `Ptx::origin` returns the Rust
line of a PTX line.

### Replaying a Pass

For one pass, use `Kernels::run`. To measure repeated passes on the same inputs, separate setup from execution.

1. `Kernels::prepare` checks the target, byte counts and lengths, allocates the workspace and uploads the inputs.
2. `PreparedPass::capture` records the launches without running them. This call is `unsafe`. Trust the assembler
   and its cache, keep the context current and reserve the stream for this pass until it finishes or is dropped,
   including on error paths.
3. Each `CapturedPass::replay` overwrites the previous outputs and waits for completion. Time this call to measure
   synchronized host latency.
4. After a successful last replay, `CapturedPass::finish` downloads O, dQ, dK and dV in that order as little-endian
   `BF16`. It returns an error if you skipped replay or the last replay failed.

## DGX Spark

The two GPUs need different schedules for the products, because only B200 has tensor memory. There, one warp starts
the products of a whole block, and other warps fetch the results. On DGX Spark, every warp multiplies with its own
registers.

| Module               | GPU       | Products Go To    | Needs These Helper Kernels                      |
| -------------------- | --------- | ----------------- | ----------------------------------------------- |
| `forward`            | B200      | Tensor memory     |                                                 |
| `backward`           | B200      | Tensor memory     | `preprocess`, `zero`, `postprocess` for all     |
| `forward_registers`  | DGX Spark | Registers         |                                                 |
| `backward_registers` | DGX Spark | Registers         | `preprocess`, `postprocess` for dQ              |

Both pairs have the same formulas, so the derived gradients work on both GPUs. The schedules for DGX Spark are
shorter, because all warps do the same work. If that is your GPU, read its pair instead of steps 5 and 6. For synthetic
inputs `TARGET` can select the other schedule for inspection.

## Sequences with Padding

On B200, `Workload::with_lengths` reserves `T` slots for each sequence and reads the number of tokens
from an array. Each token (`t`) attends to all tokens in its row and ignores **padding** (`.`).
The diagram uses eight slots to illustrate two sequences of length three and five. In a real workload
`T` must be a multiple of 256.

```text
  lengths = [3, 5]        Token        0  1  2  3  4  5  6  7
                          Sequence 0   t  t  t  .  .  .  .  .
                          Sequence 1   t  t  t  t  t  .  .  .
```

| Array                       | Tokens                                      | Padding                           |
| --------------------------- | ------------------------------------------- | --------------------------------- |
| Q, K, V and dO              | Inputs                                      | Finite, at most 1e18 in magnitude |
| O, dQ, dK and dV            | Results as if the sequence were alone       | Zero                              |
| Logarithm of the normalizer | Over the keys of the tokens of the sequence | Negative infinity                 |

- The **lengths array** has one `U32` from zero to `T` for each sequence. A sequence of length zero has only
  padding. Reuse the compiled kernels for batches with the same number of sequences and the same `T`. A captured
  pass owns fixed inputs, so prepare and capture again for new data or lengths. Lengths must not change while
  the graph runs, because the warps would wait for different
  numbers of messages. The kernels do not check them. The benchmark rejects a length above `T`.
- **Input padding must be finite.** If the contents are unknown, fill the padding
  with zeros before the launch. NaN or infinity in the padding of V reaches the outputs of real tokens, and in the
  padding of any input it reaches their cotangents. No error reports this. The kernels give padding the weight zero,
  but zero times NaN or infinity is NaN, which the tensor cores add to the sums of tokens. The magnitude of all
  inputs, those of tokens included, can be at most 1e18. A product of two such values stays finite in `F32`, and the
  padding then changes no result. FlashAttention-4 accepts any padding, because its copies replace it with zeros.
- Sequences follow each other along the first axis of each array.
- Length masks allow attention in both directions. Combining length and causal masks is unsupported.
  The elements of an array need 32-bit indices, so with 32 query heads all sequences together
  need fewer than 1,048,576 tokens including padding. They can have at most 65,535 query heads together.
- Runtime depends on the lengths, because the kernels skip tiles without tokens. The arrays and the grids
  still have their full size, so a much smaller `T` for a batch of short sequences saves memory and launches.

## Changing the Kernel

These are the places to change for another formula, mask, tile or pipeline on B200, and the checks that find
mistakes.

### Scaling the Scores

To divide the scores by the square root of 128, set `c = 0.088388346` in these expressions.
Change `padded_attention` in `definitions.rs` and the other functions in [the tour][tour].

| Function                                | New Code                                                               |
| --------------------------------------- | ---------------------------------------------------------------------- |
| `weights`                               | `(product * c - select(mask, normalizer, infinity)).exp()`             |
| `attend`                                | `select((shift - maximum) * (c * 1.442695f32) >= -8.0f32, ...)`        |
| `attend`                                | `((shift - next) * c).exp()` and `((scores - next) * c).exp()`         |
| `grouped_attention`, `padded_attention` | `shift * c + total.log()`                                              |
| `written_tile_gradients`                | `c * (probability * (probability_cotangent + denominator_cotangent))`  |

The derived gradient follows from `weights`. The parentheses make one constant of the two. The last line is for
`FORMULAS=explicit` and needs the factor in front, because a test compares the order of the operations with the
derived one. For `handwritten`, multiply each `LOG2_E` of `FlashAttention` in `forward` and `backward` by `c`, and
the cotangents of the scores in `backward` too. `preprocess`, `postprocess` and the schedules stay the same, and the
kernels for DGX Spark use the same formulas.

Update the independent references too. Divide the scores and multiply their cotangents in each one.

- Update `attention` in `graph.rs`.
- Change `reference` in `flash_attention_4` and `test_definitions_registers_values` in `definitions`. The
  logarithm in `small_attention` changes like the one in `grouped_attention`.
- Update `check_program` in `forward` and `backward`. On a GPU, `test_program_on_device` of `forward` then needs larger
  queries, because no row would change its shift otherwise. `check_exact_program` of `backward` has to round the
  cotangents of the scores, which are no longer exact.

The bindings accept only formulas with the same shape. In the forward pass, the probability is the exponential of a
score times a constant plus a value of its row. In the backward pass, it can be any elementwise formula that is zero
for hidden keys. A constant factor of the scores can be at most one, because the product could otherwise overflow.
Everything else is an error that names the missing part.

### Changing the Mask

`forward` visits blocks of 128 keys from the last visible one to the first and asks for a mask only in
the first visit. `backward` starts with the tile of the diagonal and asks only in its first visits.

| Mask                                                       | `forward`                | `backward`                  |
| ---------------------------------------------------------- | ------------------------ | --------------------------- |
| Hides more or fewer keys at the end of the last block      | `visible_keys`           | `first_visible_row`         |
| Ends in another block                                      | Also `key_blocks`        | Also `query_tile`, `visits` |
| Hides keys in several blocks                               | Also the calls of `hide` | Also `masked_visits`        |
| Hides keys in front of visible ones, like a sliding window | Also `hide` itself       | Also `hide_scores`          |

A mask in every visit adds a comparison and a selection for each score. On DGX Spark this changed the time of the
forward pass by less than 0.5%. On B200 it was not measured. The bindings recognize the two masks of this benchmark,
and for `backward` also a causal mask that hides each token’s own key. For any other mask, start with
`FORMULAS=handwritten`. A row without any visible key needs a rule of its own, because its sum is zero.

### Sizing a Work Tile

The `forward` schedule uses the full budget for three resources on B200.

- **Tensor memory** has 512 columns of 128 rows. A stage of 128 query rows needs 128 columns for the scores and
  probabilities and 128 for the output, so a work tile has at most two stages.
- **Shared memory** has 232,448 bytes. Seven buffers of 32 KiB fill it. These are the queries and the output of each
  stage, and three slots that the blocks of keys and values use in turn.
- **Registers** of all warps add up to 2,048 for each thread position.

The extents of the boxes that `forward` copies and those in the tensor maps of `workload` must agree, and nothing
compares them.

### Changing the Pipeline

`KEY_VALUE_SLOTS` in `forward` is the number of these slots, and no other code depends on it. Two
slots give correct results, but the loads have less time. Four do not fit next to the other buffers. `test_program`
and `test_kernel_verify` state the shared memory and need the new number. For a pipeline of your own, start with the
picture in the documentation of `Pipeline`. Then give every wait an arrival
and count who arrives. The count is the usual mistake, and the verifier reports it.

### Checking a Change

Start with the host checks and compare the numerical results on the GPU before timing.

- **`cargo bench` without a GPU** finds memory that does not fit, missing waits and releases, wrong counts and most
  missing tensor fences.
- **The tests without a GPU** find tiles that are visited twice or never, and a definition that computes something
  else than its reference. For the backward pass they also find every difference between the handwritten and the
  derived formulas. For the forward pass they only compare the constants in both, and a mistake in
  `padded_attention` that both share shows only on a GPU.
- **The tests on the GPU** compare the results with the references. **Run them after every change of a schedule or
  of a handwritten formula**, because the other tests miss most mistakes there. `test_kernels_capture_on_device`
  also finds writes behind an array and the use of memory that nothing wrote. Its bound of 1% is for whole arrays,
  so it can miss an error in a few rows. The tests that start with `test_program_on_device` compare single values.
- **`PTX=<folder>`** before and after a change shows what changed in the program. A pure cleanup only changes
  comments.
- **`benchmark`** shows the effect on the time.

Only wrong results on the GPU show the slot of a wrong cursor, a release before the last access or a wrong address.
Nothing reports a missing proxy fence, and correct results do not show that a fence is unnecessary. Keep all fences
in your own kernel until you have measured what one costs, and then look for a reason why the order holds without
it.

```bash
cargo test --locked --release -p ryft-cuda --features ptx,kernels \
  --lib kernels::ptx::attention::
cargo test --locked --release -p ryft-cuda --features ptx,kernels \
  --test flash_attention_4
```

The first command tests the library. The second runs the benchmark modules with the Rust test harness,
including the host checks of the file format. `cargo bench` uses the benchmark's own timing loop.

For GPU tests, install `ptxas`. On B200, append `-- --ignored --test-threads=1 --skip registers` to both commands.
On DGX Spark, replace the library filter `kernels::ptx::attention::` with `kernels::ptx::attention::` followed
by the module to test (`forward_registers` or `backward_registers`), and append `-- --ignored --test-threads=1`.
Also run the library tests with filters `attention::preprocess::tests::test_program_registers` and
`attention::postprocess::tests::test_query_program_registers`. For the benchmark, append
`-- --ignored --test-threads=1 registers test_run_case`.

## Derived Gradients on B200 and DGX Spark

We measured one causal sequence with 32 query heads, 8 key/value heads and 128 channels.
Each cell gives **Ryft / FlashAttention-4** in microseconds. Backward includes initialization,
all helper kernels, conversions and the gaps between launches. The total covers a single graph
replay. It excludes compilation, capture and transfers to and from the host.

| GPU | Tokens | Forward (µs) | Backward (µs) | Total (µs) |
| --- | ---: | ---: | ---: | ---: |
| B200 | 2,048 | 30.59 / 32.25 | 145.60 / 150.62 | 176.12 / 182.90 |
| B200 | 8,192 | 422.59 / 428.79 | 1,361.40 / 1,370.24 | 1,783.89 / 1,798.89 |
| B200 | 32,768 | 6,787 / 6,779 | 18,307 / 18,449 | 25,062 / 25,226 |
| DGX Spark | 2,048 | 407 / 418 | 1,592 / 1,903 | 1,999 / 2,322 |
| DGX Spark | 8,192 | 5,476 / 5,920 | 18,628 / 21,470 | 24,240 / 27,389 |
| DGX Spark | 32,768 | 89,409 / 97,542 | 271,755 / 303,672 | 361,330 / 401,264 |

On DGX Spark, Ryft took 13.9%, 11.5% and 10.0% less time in total. Most of the savings
came from the backward pass. On B200, Ryft took 3.7% less time at 2,048 tokens and 0.8%
less at 8,192. The latter is a small lead in two rounds. The largest difference between
the two reference runs within a round at that length was 0.33%.

At 32,768 tokens on B200 we call it a **tie**. The 0.65% difference in total time fell
within the 0.71% variation between two FlashAttention-4 runs. Ryft's forward kernel was
slightly slower at that length.

### What We Compared

- Ryft used `FORMULAS=derived` and the schedules in `3c9e631e0` with the benchmark renamed
  as in `78744a153`.
  For each shape, the assembled kernel images matched those of the original example at
  `919a648d6` byte for byte. Small timing differences between those two builds therefore
  tell us about run-to-run variation.
- On B200 we ran FlashAttention-4 4.0.0b45 through PyTorch 2.16.0+cu132 and CuTe DSL 4.9.0.
  Each length used a separate B200, with all comparisons for that length on the same GPU.
  Ryft used `ptxas` 13.2.51 and the driver was 595.91.07.
- On DGX Spark we replayed FlashAttention-4 4.0.0b45 kernels and launch parameters captured
  for the GB10 (48 SMs, `sm_121a`). We ran the graph on the Spark using a CUDA driver launcher.
  This measures the captured kernels. We did not run the Python package on Spark.
  Ryft used `ptxas` 13.5.37 and the driver was 580.173.02.
- The [process measurements][measurements] list one row per process. We ran FlashAttention-4
  (`fa4`), Ryft (`current`), FlashAttention-4 again (`fa4b`) and the original example (`before`),
  then reversed that order in the second round. One B200 process at 8,192 tokens had a 0.68 ms
  pause. We repeated the whole round. The table shows medians of the two Ryft and four reference
  process medians for each length.
- Each process saved O, dQ, dK and dV for every token and channel of the first and last groups
  of heads. The largest relative L2 error across these samples was below 0.25% against an FP64
  calculation stored in FP32. Every sampled value was within `0.015625 + 0.03125 × abs(reference)`
  of that round's `fa4` result. The device tests above check full arrays on separate fixtures.

## Earlier Measurements

These measurements come from the original PTX attention example, before the schedules moved
into Ryft. A ratio below one means the Ryft
pass took less time. Each pair gives the handwritten and derived times divided by the
FlashAttention-4 4.0.0b45 time with a causal mask on B200. The figures use the median of
12 processes with `ptxas` 13.4.92.

| Tokens | Forward       | Backward      | Both Passes   |
| -----: | ------------- | ------------- | ------------- |
|  2,048 | 0.929 / 0.930 | 0.987 / 0.987 | 0.969 / 0.972 |
|  8,192 | 0.975 / 0.975 | 0.990 / 0.990 | 0.988 / 0.989 |
| 32,768 | 0.981 / 0.983 | 0.992 / 0.992 | 0.990 / 0.990 |

- With 8,192 and 32,768 tokens the lead for both passes was about 1%, so single runs could come out level.
- The lead of the forward pass depends on the approximation of some exponentials, which FlashAttention-4 uses too.
  `compiler` describes it. Without it, the forward kernel took 8 to 14% longer.
- O, dK and dV had the same bits as those of FlashAttention-4, and dQ differed only by the order of its additions.
- With padding, the backward pass took 3% longer for one sequence of 2,048 tokens. The faster forward pass still
  reduced the total time.

See the [comparison protocol][protocol] for factors that affected the measurements.

On DGX Spark, both passes together took 0.86, 0.88 and 0.90 of the time of FlashAttention-4 for these lengths.

[tutorial]: https://github.com/eaplatanios/ryft/blob/main/assets/articles/flash-attention-4/article.md
[cards]: https://github.com/eaplatanios/ryft/tree/main/assets/articles/flash-attention-4/cards
[tour]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft/examples/kernels/flash_attention_4.rs
[gram]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft/examples/kernels/ptx_matrix_product.rs
[benchmark]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-cuda/benchmarks/flash_attention_4/main.rs
[measurements]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-cuda/benchmarks/flash_attention_4/measurements.csv
[reference]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-cuda/benchmarks/flash_attention_4/reference.py
[trace]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-cuda/benchmarks/flash_attention_4/trace.py
[protocol]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-cuda/benchmarks/flash_attention_4/benchmark.rs
[compiler]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-cuda/benchmarks/flash_attention_4/compiler.rs
[schedules]: https://github.com/eaplatanios/ryft/tree/main/crates/ryft-cuda/src/kernels/ptx/attention
[license]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-cuda/src/kernels/ptx/attention/LICENSE-FLASH-ATTENTION-4
[differences]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-cuda/src/kernels/ptx/attention/DIFFERENCES-FLASH-ATTENTION-4.md
