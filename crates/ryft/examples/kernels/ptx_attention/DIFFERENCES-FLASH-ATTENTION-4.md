# Differences from FlashAttention-4

The kernels in this folder started from FlashAttention-4 4.0.0b45 (see `LICENSE-FLASH-ATTENTION-4`). This list is for
readers who know the original. These are the classes and files in `flash_attn/cute` that each module translates:

| Module               | Class                                      | File                       |
| -------------------- | ------------------------------------------ | -------------------------- |
| `forward`            | `FlashAttentionForwardSm100`               | `flash_fwd_sm100.py`       |
| `backward`           | `FlashAttentionBackwardSm100`              | `flash_bwd_sm100.py`       |
| `preprocess`         | `FlashAttentionBackwardPreprocess.kernel`  | `flash_bwd_preprocess.py`  |
| `postprocess`        | `FlashAttentionBackwardPostprocess.kernel` | `flash_bwd_postprocess.py` |
| `forward_registers`  | `FlashAttentionForwardSm120`               | `flash_fwd_sm120.py`       |
|                      | `FlashAttentionForwardSm80`                | `flash_fwd.py`             |
| `backward_registers` | `FlashAttentionBackwardSm120`              | `flash_bwd_sm120.py`       |
|                      | `FlashAttentionBackwardSm80`               | `flash_bwd.py`             |

`forward` and `backward` also contain the parts of `softmax.py`, `mask.py`, `utils.py` and `tile_scheduler.py` that they
need, and `postprocess` contains the tile orders of `bwd_accum_tile.py`.

All kernels are specialized for 128 channels and for four query heads for each key/value head. The score scale is one.

## `forward`

- The kernel is specialized for whole tiles and one of two masks. This removes the loop over further masked key blocks,
  the checks for empty inputs and the parameters with extents, strides and divisors, all of which are constants here.
  Only the kernel for sequences with padding checks whether a row belongs to a token.
- Transaction barriers without waiting threads are gone, and so is the last `expect_tx` of the load warp.
- One elected thread issues each copy to device memory. FlashAttention-4 issues it from the whole warp and relies on the
  assembler to merge the copies.
- One elected thread also announces the bytes of each copy to shared memory and requests the next claim.
- The answer to a claim is announced within the block instead of through the form for clusters, because a cluster has
  one block.
- The matrix warp elects one thread for the whole kernel instead of one for each product. It computes the descriptors of
  the queries for each product instead of once for each work tile.
- The address of the queries does not depend on a loop, so their descriptors need no broadcast within the warp.
- The softmax warps end without a wait for the last statistics.
- The idle warp ends at once instead of taking part in the claims.
- The store warp waits until its copies have been written before it ends.
- The correction warps ask with `vote.sync.any` whether any of their rows needs a correction. FlashAttention-4 compares
  a ballot with zero.
- A row whose sum is NaN has the logarithm NaN. FlashAttention-4 returns negative infinity.
- The barriers of the start and the end use the aligned instructions, because whole warps arrive.

## `backward`

- The two groups of compute warps are separate roles, because the columns of tensor memory are constants here.
- All barriers are initialized together, with one fence and one cluster barrier instead of one for each group.
- Nobody waited for the end of the last S, for the end of the last use of the keys by row, or for the release of the
  totals, so these signals do not exist.
- Fences order the accesses to tensor memory.
- The compute warps wait for each other three times in each visit instead of five times. The comments in
  `Schedule::compute` say what each barrier protects and why there is none in the two other places. The kernel is 0.3 to
  1% faster without them.
- The compute warps store each half of dS directly into its final buffer instead of moving the half for the other block
  to common registers first. The kernel is 0.5 to 1.7% faster with this order.
- The barrier at the end of the reduce role is gone, as are the wait and the barrier behind the last half of dV and dK.
  They protected nothing.
- All warps of the last warpgroup request 104 registers. FlashAttention-4 requests 24 in one of them, and PTX does not
  define what happens if the requests of a warpgroup differ.
- The kernel waits until its last atomic additions are written. PTX does not say that they finish if the kernel ends
  first.
- With padding, FlashAttention-4 usually packs all four query heads of a group. One cluster then has the complete dK and
  dV and stores them in their arrays itself. This kernel adds them to `F32` accumulators with each pack factor, so other
  kernels have to clear these before and convert them afterwards. For one sequence of 2,048 tokens on a B200, this
  kernel alone takes 3% less time than the one of FlashAttention-4, but all launches of the backward pass together take
  3% more. The faster forward pass more than makes up for it. With more tokens in a sequence the loss shrinks, because
  the additional work grows with the tokens and the one of the products with their square.

## `preprocess`

- FlashAttention-4 lets the upper half of the block write the normalizers of the next tile a second time, while this
  kernel only writes its own rows.
- The tiles here are always complete, so no row needs a bounds check.
- The original can start before the preceding kernel ends and then waits with `griddepcontrol.wait`, which
  `CudaKernelGraph` does not offer.
- FlashAttention-4 clears the key and value accumulators with two `memset` commands. A graph of Ryft records only
  kernels, so `zero_program` clears both of them instead.

## `postprocess`

- The kernel does not multiply by the score scale, because it is one.
- The query kernel omits a second barrier and a fence for asynchronous copies, because both of its accesses to shared
  memory are ordinary loads and stores.
- A warp barrier follows the loads of a row to keep them together.

## `forward_registers`

Each step was measured on top of the ones before it, for 2,048, 8,192 and 32,768 tokens with 8 key/value heads. The
numbers are the change of the time of the forward pass in percent of FlashAttention-4, where a negative number is a
gain. They come from a prototype of this kernel that `ptxas` 13.4.92 assembled.

| Step                                                                               |  2,048 |  8,192 | 32,768 |
| ---------------------------------------------------------------------------------- | -----: | -----: | -----: |
| Bulk copies with tensor maps instead of `cp.async` by all threads                  |   +2.5 |   +1.1 |   +0.7 |
| Mask only in the first visit                                                       |   -0.1 |   -0.2 |   +0.4 |
| Registers of the keys and values in the order of `mma.sync` (see `ProductSide`)    |   -1.1 |   -1.0 |   -1.6 |
| One block of 128 rows for each processor instead of two of 64, and four slots      |   -3.0 |   -5.3 |   -6.4 |
| Longest rows first                                                                 |   -3.7 |   -1.5 |   -0.4 |
| O is only multiplied by `factor` if a row of the warp needs it                     |   -1.1 |   -1.8 |   -2.0 |

This kernel takes 0.94, 0.92 and 0.91 of the time of FlashAttention-4 for the three lengths, with the handwritten and
with the derived formulas.

- The two blocks of FlashAttention-4 on a processor each load their own keys and values. One block with twice the rows
  needs half of these copies, and the memory of the second one becomes the longer ring.
- A warp of its own for the copies was not faster. It also leaves too few registers for the other eight.
- The kernel is specialized for whole tiles and a fully causal mask, like the one for B200.

## `backward_registers`

Each step was measured on top of the ones before it, for 2,048, 8,192 and 32,768 tokens with 8 key/value heads. The
numbers are the time of the backward pass with all of its helper kernels relative to FlashAttention-4. They come from a
prototype of this kernel that `ptxas` 13.4.92 assembled.

| Step                                                                          | 2,048 | 8,192 | 32,768 |
| ----------------------------------------------------------------------------- | ----: | ----: | -----: |
| A block owns its keys for all four query heads, so dK and dV need no helpers  | 0.936 | 0.907 |  0.952 |
| Additions to the accumulator between the products of the next visit           | 0.912 | 0.875 |  0.895 |
| Visits from the end of the sequence                                           | 0.837 | 0.863 |  0.882 |

The backward pass of this example takes 0.84, 0.87 and 0.90 of the time of FlashAttention-4 for the three lengths, and
the forward and backward pass together 0.86, 0.88 and 0.90, with the handwritten and with the derived formulas.

- FlashAttention-4 has one block for each query head. Four blocks then add to the same dK and dV, which need an
  accumulator, two kernels that clear it and two that convert it.
- The order of the last two steps matters. When all blocks visit the same tile, they also add to the same part of the
  accumulator. With 8,192 tokens, this only pays off when the additions are spread.
- The kernel is specialized for whole tiles and a fully causal mask, like the one for B200.
