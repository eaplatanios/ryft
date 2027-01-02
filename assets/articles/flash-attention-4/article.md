# Deriving the Gradients of a FlashAttention-4 Kernel

The backward pass is the hard part of writing an attention kernel. The forward pass computes `softmax(QKᵀ)V`. The
backward pass has to recompute the attention probabilities, push a gradient through the softmax and accumulate dQ, dK
and dV, all without storing the probability matrix. In a hand-tuned kernel, somebody derives those formulas on paper and
types them in.

In this post we will write causal attention in Rust and let [Ryft](https://github.com/eaplatanios/ryft) derive the
gradients of each tile. Then we will check two things.

- **What does automatic differentiation cost on the GPU?** Nothing. The backward kernel has the same PTX, line for line,
  as it does when we write the gradients by hand.
- **Is the result fast?** I timed one forward and backward pass against FlashAttention-4. Ryft took 10–14% less time on
  a DGX Spark. On a B200 the results ranged from 4% less time to a tie.

The speed builds on other people's work. Our GPU schedules are adapted from FlashAttention-4, and I will come back to
what they contribute.

You can follow along without a GPU. The whole example is
[one Rust file](https://github.com/eaplatanios/ryft/blob/main/crates/ryft/examples/kernels/flash_attention_4.rs). Its
comments use the same small example as this post and cover the parts that I leave out.

```sh
git clone https://github.com/eaplatanios/ryft
cd ryft
cargo run --locked --release -p ryft --no-default-features --features ptx \
  --example kernels_flash_attention_4 -- --compare
```

It checks the gradients on your CPU, then generates the GPU programs and compares them.

## Start with One Query

Each query scores every key it can see, turns the scores into probabilities and averages the values with them. With a
causal mask, query 4 sees keys 0 through 4.

A GPU works on tiles, so a query meets its keys in groups. Our example has tiles of four keys and starts with the last
one. Query 4 therefore sees key 4 first, then keys 0 through 3.

```text
            second visit     first visit
  key       0   1   2   3    4   5   6   7
  query 4   ■   ■   ■   ■    ■   ·   ·   ·
  query 5   ■   ■   ■   ■    ■   ■   ·   ·
  query 6   ■   ■   ■   ■    ■   ■   ■   ·
  query 7   ■   ■   ■   ■    ■   ■   ■   ■
```

Between visits, each query carries three things.

- `sums` is the weighted sum of the values so far.
- `total` is the sum of the weights so far.
- `shift` is a number we subtract from every score, so that the exponentials stay in range.

The output is `sums / total`. The shift cancels in that division, provided that both were computed with the same one.

Query 7 shows why this matters. Its largest score is 3.75 in the first visit and 11.25 in the second. We move the shift
from 3.75 to 11.25 and multiply the old `sums` and `total` by `exp(3.75 - 11.25)`, which is about 0.00055. Now the old
and new weights use the same units and we can add them.

Here is the whole visit in Rust.

```rust
#[kernel(inline)]
pub(crate) fn attend(
    query: &Array,
    key: &Array,
    value: &Array,
    mask: &Array,
    shift: &Array,
    sums: &Array,
    total: &Array,
) -> (Array, Array, Array) {
    let hidden = -1.0f32 / 0.0f32;
    let scores = select(mask, query.dot::<f32>(key, contracting = ([1], [1])), hidden);
    let maximum = shift.maximum(scores.max_keep_dims([1]));
    let next = select((shift - maximum) * 1.442695f32 >= -8.0f32, shift, maximum);
    let factor = (shift - next).exp();
    let weight = (scores - next).exp();
    let next_sums = sums * factor + (weight as bf16).dot::<f32>(value);
    let next_total = total * factor + weight.sum_keep_dims([1]);
    (next, next_sums, next_total)
}
```

The `next` line is an optimization from FlashAttention-4. Rescaling costs time, so we keep the old shift until the
largest score has grown by more than 8 in base two. Until then no weight exceeds 2⁸ = 256. Query 4 never rescales.
Query 7 does, because its growth of 7.5 is 10.8 in base two.

## Save One Number per Row

The backward pass needs the probabilities again. At 32,768 tokens and 32 heads, the visible half of that matrix would
take 32 GiB in `BF16`, so we do not want to save it.

We save one number for each query and head instead, `shift + log(total)`. This is the logarithm of the softmax
denominator. With it, the backward pass can recompute the probabilities of any tile on its own.

```text
probability = exp(score - log_normalizer)
```

In the example this is a function of its own. Hidden keys get an infinite normalizer, which makes their probability
zero.

```rust
#[kernel(inline)]
fn weights(query: &Array, key: &Array, normalizer: &Array, mask: &Array) -> Array {
    let product = key.dot::<f32>(query, contracting = ([1], [1]), cotangent = bf16);
    let infinity = 1.0f32 / 0.0f32;
    (product - select(mask, normalizer, infinity)).exp()
}
```

Multiplying the probabilities by the values is the other half of a tile.

```rust
#[kernel(inline)]
fn apply_weights(weight: &Array, value: &Array) -> Array {
    weight.dot::<f32>(value, contracting = ([0], [0]), cotangent = bf16) as bf16
}
```

The `cotangent = bf16` argument is a precision choice. The gradient that flows back into each product is rounded to
`BF16`, because that is what the GPU's matrix units multiply. The result still accumulates in `F32`. We decide where to
round, and differentiation respects it.

## Derive the Tile

Suppose we know dO, the gradient of a loss with respect to the output. We want dQ, dK and dV. A *pullback* is the
function that carries a gradient from the outputs of a computation back to its inputs, and Ryft derives one for each
kernel we write.

`weighted_values` is a small kernel around `apply_weights`, and `probabilities` is one around `weights`. The backward
pass of a tile is their two pullbacks, in reverse order.

```text
forward    Q, K ──▶ probabilities ──▶ P ──▶ weighted_values ──▶ sums ─────────┐
                          │                             ▲                     ├──▶ normalize ──▶ O
                          │                             │                     │
                          │                             V                     │
                          └──▶ sum of P, added up over all tiles ─────────────┘

gradients  dQ, dK ◀── probabilities ◀── dP ◀── weighted_values ◀── dO ────────┐
                          ▲                             │                     ├─── normalize ◀── dO
                          │                             ▼                     │
                          │                            dV                     │
                          └─── correction −sum(O * dO) ◀──────────────────────┘
```

```rust
let probability = weights(query, key, normalizer, mask)?;
let rounded = probability.convert_element_type(DataType::BF16)?;
let [probability_cotangent, value_cotangent] = weighted_values::inline_pullback_for_accumulation(
    &[&rounded, value],
    [0, 1],
    &[(0, numerator_cotangent)],
    &[],
)?;

let [query_cotangent, key_cotangent] = probabilities::inline_pullback_for_accumulation(
    &[query, key, normalizer, mask],
    [0, 1],
    &[(0, &probability_cotangent), (1, denominator_cotangent)],
    &[(0, &probability)],
)?;
```

Each call takes four lists.

1. The inputs of the kernel.
2. The inputs whose gradients we want.
3. The gradients of its outputs, which we already have.
4. Outputs we have already computed. The second call reuses `probability` here, so the tile computes its exponentials
   once.

### The Term That Is Easy to Forget

`probabilities` has a second output, the sum of the probabilities of each query, and we pass a gradient for it too. That
is the `denominator_cotangent` above, and the correction in the diagram. It is there because of the softmax. Raising one
score also raises the denominator, which lowers the probability of every other key. A tile sees only some of the keys,
so it cannot work this out alone.

The term comes from the final division. We derive that as well, from a kernel called `normalize` that computes
`sums / totals`. At an output `O` with a total of one, its pullback gives

```text
gradient of sums   =  dO
gradient of totals = -sum(O * dO)
```

Let us check this on query 4. Write dP for the gradient that reaches the probabilities from the values, before the
correction.

| Key | Probability | dP | dP + 0.022 | Score Gradient |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0.199 | -0.281 | -0.259 | -0.052 |
| 1 | 0.113 | -0.250 | -0.228 | -0.026 |
| 2 | 0.219 | -0.219 | -0.197 | -0.043 |
| 3 | 0.229 | 0.219 | 0.241 | 0.055 |
| 4 | 0.240 | 0.250 | 0.272 | 0.065 |

Here `-sum(O * dO)` is 0.022. The score gradient is the probability times the corrected value. The last column adds up
to zero apart from the rounding of the table. It has to, because adding the same number to every score does not change a
softmax. Without the correction it would add up to -0.022.

The example compares the output, the log normalizers and all three gradients with a separate `f64` calculation, and
requires a relative error below 2%. The largest is 1.1%, for dK.

## Choose the Visits

So far we have the gradients of one tile. We still have to decide which tiles to visit, and in which order. Ryft does
not make this choice for us. We write the loops ourselves.

The forward pass fixes a tile of queries and visits keys. The backward pass fixes a tile of keys and visits every tile
of queries that can see it. The numbers below give the order of the visits for one tile.

```text
  Forward, query tile 2             Backward, key tile 1

  keys       0  1  2  3             keys       0  1  2  3
  queries 0  ■  ·  ·  ·             queries 0  ■  ·  ·  ·
          1  ■  ■  ·  ·                     1  ■  1  ·  ·
          2  3  2  1  ·                     2  ■  2  ■  ·
          3  ■  ■  ■  ■                     3  ■  3  ■  ■

  completes O for its queries       keeps dK and dV until the last visit,
                                    adds a part of dQ in every visit
```

This is the order on the B200. On the Spark, the backward pass starts with the last tile of queries instead.

The body of the backward loop calls the derived function and adds up what it returns.

```rust
let (query_cotangent, dk, dv) =
    tile_gradients::<DERIVED, _>(query, key, value, normalizer, mask, cotangent, total_cotangent);
key_sum += dk;
value_sum += dv;
```

Many blocks contribute to the same dQ, so each visit adds its part to a shared `F32` array with `reduce_sum`. The sums
of dK and dV can stay with the block until its last visit. On the B200, blocks for other query heads have the same keys,
so their sums are added up at the end.

## Compare the PTX

PTX is the text form of an NVIDIA GPU program. If derived gradients cost anything, it should show up there.

The example therefore contains a second version of the tile, with the gradients written by hand. This is its central
line.

```rust
let score_cotangent = (probability * (probability_cotangent + denominator_cotangent)) as bf16;
```

Two kernels contain gradient formulas. `Backward` computes the tiles, and `Preprocess` computes the correction for each
row. With `--compare`, the program generates both of them from each version and compares the text.

```text
sm_100a, 2048 tokens, backward pack factor 2
  ...
    Preprocess PTX matches for derived and explicit gradients
  ...
    Backward PTX matches for derived and explicit gradients
```

The PTX is the same at 2,048, 8,192 and 32,768 tokens, for both the B200 (`sm_100a`) and the DGX Spark (`sm_121`). Set
`TARGET=sm_121` to see the second one. The assembler gets the same input either way, so the two versions cannot differ
in speed.

The comparison is strict. I swapped the two factors in the handwritten line, so that it reads `(...) * probability`.
That is the same math, but the program stopped with an error.

```text
Error: "sm_100a, 2048 tokens, Backward PTX differs at line 1106"
```

You can also save the derived programs with `PTX=out`. A comment behind most instructions names the line of Ryft's GPU
code that emitted them.

## What the GPU Schedule Adds

The file you just read has the math, the masks, the order of the visits and the reductions. It does not say which
threads load data, when a product starts or how threads wait for each other. That is the *schedule*, and it is where
most of the engineering in a fast attention kernel goes.

Ryft has one set of schedules for each of these two GPUs, adapted from
[FlashAttention-4](https://github.com/Dao-AILab/flash-attention) by Tri Dao and its other authors. Ryft checks our
definitions against the schedule for the chosen GPU and inserts our formulas into it. If the schedule cannot implement a
definition, we get an error that names the stage and the target.

The two GPUs need very different schedules.

- **B200** has *tensor memory*, a separate store for the results of its matrix units. One warp, a group of 32 threads,
  issues the products while the others load data and compute exponentials. In the backward pass, two blocks share each
  product.
- **DGX Spark** has no tensor memory. Every warp multiplies with its own registers.

On the Spark we changed the division of work. FlashAttention-4 gives each query head a block of its own. In this model
shape four query heads share each key/value head, so four blocks add to the same dK and dV. That takes shared
accumulators and extra kernels to clear and convert them. Our block takes all four query heads at once, so it finishes
dK and dV alone and the extra kernels disappear.

That change, a better place for the additions to dQ and a different order of the visits make up most of the lead on the
Spark. We list every change, and what the ones on the Spark gained, in our
[notes on the differences](https://github.com/eaplatanios/ryft/blob/main/crates/ryft-cuda/src/kernels/ptx/attention/DIFFERENCES-FLASH-ATTENTION-4.md).

## Results

I timed a forward and backward pass with derived gradients, for one causal sequence with 32 query heads, 8 key/value
heads and 128 channels per head. Times are GPU times in milliseconds and include all helper kernels.

| GPU | Tokens | Ryft | FlashAttention-4 | Difference |
| --- | ---: | ---: | ---: | ---: |
| DGX Spark | 2,048 | 2.00 | 2.32 | -13.9% |
| DGX Spark | 8,192 | 24.2 | 27.4 | -11.5% |
| DGX Spark | 32,768 | 361 | 401 | -10.0% |
| B200 | 2,048 | 0.176 | 0.183 | -3.7% |
| B200 | 8,192 | 1.78 | 1.80 | -0.8% |
| B200 | 32,768 | 25.1 | 25.2 | Tie |

At 32,768 tokens on the B200, the gap between the two was smaller than the gap between two runs of FlashAttention-4, so
I call it a tie. The lead at 8,192 tokens is small too, and it comes from only two rounds of measurements.

Some details matter if you want to compare these numbers with your own.

- The baseline is FlashAttention-4 4.0.0b45. On the B200 I ran its Python package. On the Spark I replayed kernels
  captured from it, without the package.
- Both implementations read the same random inputs and used a score scale of one. The usual `1/√128` is left out.
- On the samples we saved, the relative error of O, dQ, dK and dV against `f64` was below 0.25% for both.

The [guide](https://platanios.ai/ryft/kernels/flash-attention-4.html) has the versions, the protocol, the split into
forward and backward, and the commands to repeat the comparison.

## What This Does Not Do Yet

The schedules are specialized. They support 128 channels per head, four query heads for each key/value head and a
causal mask. The B200 also supports batches with padding. The number of tokens must be a multiple of 256 on the B200 and
of 64 on the Spark. Ryft differentiates the math inside a tile, but a person still chose the visits and wrote the
schedules.

Within those limits, you can change the math and let the gradients follow. A derivation on paper is easy to get slightly
wrong, and a model can train on a slightly wrong gradient for a long time before anybody notices.

## Try It

Run the command at the top with `PTX=before`. Then open the example, replace `-8.0f32` with `-4.0f32` in `attend` and
run it again with `PTX=after`. The kernel now rescales earlier. For 2,048 tokens on the B200, exactly one instruction of
the forward pass changes.

```text
- setp.ge.f32 %p140, %r1228, 0fc1000000;
+ setp.ge.f32 %p140, %r1228, 0fc0800000;
```

Those are -8 and -4 as 32-bit floating-point numbers.

- [The example](https://github.com/eaplatanios/ryft/blob/main/crates/ryft/examples/kernels/flash_attention_4.rs) is one
  file that you can read from top to bottom.
- [The guide](https://platanios.ai/ryft/) covers the rest of Ryft, including tracing, batching and compilation.
- [The repository](https://github.com/eaplatanios/ryft) is open source. Issues and questions are welcome.
