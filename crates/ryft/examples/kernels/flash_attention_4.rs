//! # Flash Attention 4 with Automatically Derived Tile Gradients
//!
//! We write causal attention `O = softmax(QKᵀ)V` in Rust and let Ryft derive the gradients of each tile. Then we check
//! that the GPU programs are the same as with gradients written by hand.
//!
//! ```sh
//! cargo run --release -p ryft --no-default-features --features ptx \
//!   --example kernels_flash_attention_4 -- --compare
//! ```
//!
//! You do not need a GPU for this. The program does three things.
//!
//! 1. It runs a small example on the CPU and compares the output and the three gradients with an `f64` calculation.
//! 2. It generates PTX, the text form of a GPU program, for 2,048, 8,192 and 32,768 tokens. With `--compare`, it also
//!    checks that the derived and the handwritten gradients give the same PTX.
//! 3. It runs and times the shortest sequence if it finds a matching GPU and `ptxas`. Otherwise it prints why not.
//!
//! # Reading Order
//!
//! Read the file from top to bottom. The first four sections need only four queries and eight keys.
//!
//! 1. **One query, two visits** computes attention one tile of keys at a time.
//! 2. **Probabilities of a tile** recomputes them from one saved number per row.
//! 3. **Gradients of a tile** derives dQ, dK and dV and writes them by hand for comparison.
//! 4. **Check on the CPU** compares the small example with a separate calculation.
//! 5. **Forward pass** repeats section 1 for the full arrays.
//! 6. **Backward pass** repeats section 3 for the full arrays, once for each GPU.
//! 7. **From definitions to PTX** chooses the tile sizes and hands the kernels to the GPU schedules.
//! 8. **Comparing the PTX** looks for a difference between the two kinds of gradients.
//! 9. **Running on a GPU** times the programs from section 8.
//!
//! # Who Does What
//!
//! | Part                                                    | Comes From                                           |
//! | ------------------------------------------------------- | ---------------------------------------------------- |
//! | Attention, masks, order of the visits, sums of tiles    | This file                                            |
//! | Gradients of a tile and of the final division           | Ryft, derived from the functions in this file        |
//! | Threads, copies, barriers and use of the matrix units   | Schedules in [`ryft::cuda::kernels::ptx::attention`] |
//!
//! The schedules are adapted from FlashAttention-4 4.0.0b45, whose license is at the end of this file.
//! [`Workload::lower`] checks that our kernels fit the schedule of the chosen GPU and returns an error if they do not.
//!
//! # Conventions
//!
//! - dO is the gradient of some loss with respect to O. It is given, and we compute dQ, dK and dV. The code calls such
//!   a gradient a _cotangent_. A _pullback_ takes the cotangents of the outputs of a function to those of its inputs.
//! - A score is the plain dot product of a query and a key. The usual factor `1/√128` is absent.
//! - The full arrays have four query heads for each key/value head. The small example has one head with four channels.
//!
//! # Settings
//!
//! | Variable | Meaning                                                                                              |
//! | -------- | ---------------------------------------------------------------------------------------------------- |
//! | `TARGET` | `sm_100a` for B200 or `sm_121` for DGX Spark. The default is the local GPU, or B200 if there is none |
//! | `PTX`    | Folder for the derived programs. Comments in them name the Rust lines that emitted the instructions  |
//!
//! With `PTX=out`, open `out/attention_backward-2048.ptx` and look for the matrix products. They are `tcgen05` on B200
//! and `mma.sync` on DGX Spark.
//!
//! You can also use this file as `src/main.rs` of your own project. Depend on the same revision of Ryft with
//! `default-features = false` and `features = ["ptx"]`. The [guide] shows how to measure both passes against
//! FlashAttention-4.
//!
//! [guide]: https://platanios.ai/ryft/kernels/flash-attention-4.html

// The kernel macro requires literal constants and generates one argument per array.
#![allow(clippy::approx_constant, clippy::too_many_arguments)]

use std::error::Error;
use std::path::{Path, PathBuf};
use std::time::Instant;
use std::{env, fs};

use ryft::cuda::kernels::ptx::attention::{
    Array as Buffer, Exponentials, Kernel, LoweredPass, ProductMemory, Workload,
};
use ryft::cuda::kernels::ptx::{Assembler, Device, Error as PtxError, Ptx, Target};
use ryft::kernels::{KernelDefinition, KernelOperation};
use ryft::{
    Array, ArrayIrType, ArrayIrValue, ArrayType, CapturePlacementContext, ConvertElementType, DataType, NamedAxes,
    ProgramError, ProjectedValue, StagingContext, Tracer, kernel,
};

fn main() -> Result<(), Box<dyn Error>> {
    let compare = match env::args().skip(1).collect::<Vec<_>>().as_slice() {
        [] => false,
        [flag] if flag == "--compare" => true,
        _ => return Err("usage: kernels_flash_attention_4 [--compare]".into()),
    };

    // The benchmark reads input files. Stop here, because this tour would ignore them.
    if env::var_os("CASE").is_some() {
        return Err("for file inputs set `CASE` and run `cargo bench -p ryft-cuda --features ptx,kernels \
             --bench flash_attention_4`"
            .into());
    }

    // Check the gradients of the small example on the CPU.
    check_gradients(Derivation::Derived)?;
    if compare {
        check_gradients(Derivation::Explicit)?;
    }

    // Generate PTX for `TARGET`, for the local GPU or for B200, in this order of preference.
    let device = match Device::new() {
        Ok(device) => device.target().map(|target| (device, target)).map_err(|error| error.to_string()),
        Err(error) if error.is_unavailable() => Err(error.to_string()),
        Err(error) => return Err(error.into()),
    };
    let target = match env::var_os("TARGET") {
        Some(name) => parse_target(&name.to_string_lossy())?,
        None => device.as_ref().map_or(Target::Sm100a, |(_, target)| *target),
    };
    let folder = env::var_os("PTX").map(PathBuf::from);
    if let Some(folder) = &folder {
        fs::create_dir_all(folder)?;
        println!("Writing annotated PTX to {}", folder.display());
    }

    // Every sequence has 32 query heads, eight key/value heads and 128 channels.
    let trace = |tokens| {
        let workload = Workload::for_target(target, tokens, 32, 8, 128)?;
        inspect(workload, compare, folder.as_deref())
    };
    let shortest = trace(2048)?;
    trace(8192)?;
    trace(32768)?;

    // Generated programs run only on the GPU they were made for.
    match device {
        Ok((device, gpu)) if gpu == target => replay(&device, &shortest)?,
        Ok((_, gpu)) => println!("Skipped replay. The device is {gpu} and we generated {target}."),
        Err(reason) => println!("Skipped replay because {reason}"),
    }

    Ok(())
}

// 1. One query, two visits.
//
// Each query scores every key that it can see, turns the scores into probabilities and averages the values with them.
// The causal mask lets query i see the keys j ≤ i. A GPU works on tiles, so a query meets its keys in groups. We take
// queries 4 to 7 and keys 0 to 7, in tiles of four keys, and visit the last tile first.
//
//               second visit     first visit
//     key       0   1   2   3    4   5   6   7
//     query 4   ■   ■   ■   ■    ■   ·   ·   ·
//     query 5   ■   ■   ■   ■    ■   ■   ·   ·
//     query 6   ■   ■   ■   ■    ■   ■   ■   ·
//     query 7   ■   ■   ■   ■    ■   ■   ■   ■
//
// Between visits we keep three values for each query.
//
//     shift    m, which we subtract from the scores to keep the exponentials in range
//     sums     S = Σ exp(score − m) · V
//     total    L = Σ exp(score − m)
//
// The output is S / L, and m cancels. If the shift grows from m to n, we multiply S and L by exp(m − n) before we add
// the next tile. These are the values for the inputs of section 4.
//
//     query    largest score    shift            factor     total
//              1st     2nd      1st     2nd
//     4        0.14    0.09     0.14    0.14     1          1.00 → 4.17
//     7        3.75    11.25    3.75    11.25    0.00055    1.00 → 1.00

/// Query rows, keys and channels of the miniature. Row `r` sees the keys up to `4 + r`.
const EXTENTS: [usize; 3] = [4, 8, 4];

/// Adds the products of one tile of keys to the sums of a tile of query rows. Returns the new shift, sums and total.
///
/// The shift moves to the largest score of a row only when that score has grown by more than eight in base two. Until
/// then no weight exceeds 2⁸, and most visits leave the earlier sums as they are.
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
    // Hidden keys get a score of negative infinity, so their weight is zero.
    let hidden = -1.0f32 / 0.0f32;
    let scores = select(mask, query.dot::<f32>(key, contracting = ([1], [1])), hidden);

    // The factor 1.442695 is log2(e), which converts the growth to base two.
    let maximum = shift.maximum(scores.max_keep_dims([1]));
    let next = select((shift - maximum) * 1.442695f32 >= -8.0f32, shift, maximum);

    // Bring the earlier sums to the new shift and add the tile.
    let factor = (shift - next).exp();
    let weight = (scores - next).exp();
    let next_sums = sums * factor + (weight as bf16).dot::<f32>(value);
    let next_total = total * factor + weight.sum_keep_dims([1]);
    (next, next_sums, next_total)
}

/// Computes the attention of the small example with two visits of [`attend`].
///
/// The `#[kernel]` macro turns this Rust function into a portable definition. Section 4 calls it with ordinary arrays,
/// which runs it on the CPU. [`grouped_attention`] has the same steps for the full arrays.
#[kernel]
fn small_attention(
    #[input(data_type = BF16, rank = 2)] queries: &Array,
    #[input(data_type = BF16, rank = 2)] keys: &Array,
    #[input(data_type = BF16, rank = 2)] values: &Array,
    #[output(data_type = F32, shape = [1, 4])] log_normalizers: &mut Array,
    #[output(data_type = BF16, shape = [4, 4])] outputs: &mut Array,
) {
    let query = queries.load();
    let key_tiles = keys.tiles([4, 4]);
    let value_tiles = values.tiles([4, 4]);

    // Number the rows 4 to 7 and start with empty sums.
    let rows = (iota::<u32>(4) + 4u32).broadcast([4, 4], [0]);
    let shift = (-1.0f32 / 0.0f32).broadcast([4, 1], []);
    let sums = zeros::<f32>([4, 4]);
    let total = zeros::<f32>([4, 1]);

    // The first visit has keys 4 to 7. The mask keeps the keys up to the number of the row.
    let last_key = key_tiles.load([1, 0]);
    let last_value = value_tiles.load([1, 0]);
    let last_mask = (iota::<u32>(4) + 4u32).broadcast([4, 4], [1]) <= rows;
    let (last_shift, last_sums, last_total) = attend(query, last_key, last_value, last_mask, shift, sums, total);

    // The second visit has keys 0 to 3, which all four rows can see.
    let first_key = key_tiles.load([0, 0]);
    let first_value = value_tiles.load([0, 0]);
    let first_mask = iota::<u32>(4).broadcast([4, 4], [1]) <= rows;
    let (next_shift, next_sums, next_total) =
        attend(query, first_key, first_value, first_mask, last_shift, last_sums, last_total);

    // Save the logarithm of the softmax denominator for the backward pass, and the output.
    log_normalizers.store((next_shift + next_total.log()).transpose([1, 0]));
    outputs.store((next_sums / next_total) as bf16);
}

// 2. Probabilities of a tile.
//
// The backward pass needs the probabilities again. With 32,768 tokens and 32 heads, the visible ones would take 32 GiB
// in `BF16`. We saved `shift + log(total)` instead, which is one number for each row, and recompute the probabilities
// of one tile at a time.
//
//     P = exp(score − log normalizer)
//
// `weights` and `apply_weights` below are the two functions that we will differentiate. From here on, the keys are on
// the first axis of a tile and the query rows on the second one.
//
// `cotangent = bf16` rounds the gradient that flows back into a product to the type that the matrix units multiply. The
// products still accumulate in `F32`.

/// Computes the probabilities of a tile. Hidden scores have an infinite normalizer, so that the pullback of the scores
/// needs no mask besides the saved probabilities.
#[kernel(inline)]
fn weights(query: &Array, key: &Array, normalizer: &Array, mask: &Array) -> Array {
    let product = key.dot::<f32>(query, contracting = ([1], [1]), cotangent = bf16);
    let infinity = 1.0f32 / 0.0f32;
    (product - select(mask, normalizer, infinity)).exp()
}

/// Multiplies the probabilities by the values.
#[kernel(inline)]
fn apply_weights(weight: &Array, value: &Array) -> Array {
    weight.dot::<f32>(value, contracting = ([0], [0]), cotangent = bf16) as bf16
}

// A pullback belongs to a kernel with inputs and outputs, so we wrap both functions. `probabilities` has a second
// output, the sum of the probabilities of each row in this tile. We need it for the correction in section 3.

/// Kernel around [`weights`]. It returns the probabilities and their sum for each query row.
#[kernel]
fn probabilities(
    #[input(data_type = BF16, rank = 2)] queries: &Array,
    #[input(data_type = BF16, rank = 2)] keys: &Array,
    #[input(data_type = F32, rank = 2)] normalizers: &Array,
    #[input(data_type = Boolean, rank = 2)] mask: &Array,
    #[output(data_type = F32, shape = [keys.shape()[0], queries.shape()[0]])] probability: &mut Array,
    #[output(data_type = F32, shape = [1, queries.shape()[0]])] mass: &mut Array,
) {
    let weight = weights(queries.load(), keys.load(), normalizers.load(), mask.load());
    probability.store(weight);
    mass.store(weight.sum_keep_dims([0]));
}

/// Kernel around [`apply_weights`]. It returns the contribution of the tile to the weighted sums.
#[kernel]
fn weighted_values(
    #[input(data_type = BF16, rank = 2)] probability: &Array,
    #[input(data_type = BF16, rank = 2)] values: &Array,
    #[output(data_type = BF16, shape = [probability.shape()[1], values.shape()[1]])] numerator: &mut Array,
) {
    numerator.store(apply_weights(probability.load(), values.load()));
}

/// Divides the weighted sums of each row by its total weight, like the last step of the forward pass.
#[kernel]
fn normalize(
    #[input(data_type = F32, rank = 2)] sums: &Array,
    #[input(data_type = F32, rank = 2)] totals: &Array,
    #[output(data_type = BF16, shape = [sums.shape()[0], sums.shape()[1]])] outputs: &mut Array,
) {
    outputs.store((sums.load() / totals.load()) as bf16);
}

// 3. Gradients of a tile.
//
// The forward pass goes from left to right, and the gradients flow back from right to left.
//
//     forward    Q, K ──▶ probabilities ──▶ P ──▶ weighted_values ──▶ sums ─────────┐
//                               │                             ▲                     ├──▶ normalize ──▶ O
//                               │                             │                     │
//                               │                             V                     │
//                               └──▶ sum of P, added up over all tiles ─────────────┘
//
//     gradients  dQ, dK ◀── probabilities ◀── dP ◀── weighted_values ◀── dO ────────┐
//                               ▲                             │                     ├─── normalize ◀── dO
//                               │                             ▼                     │
//                               │                            dV                     │
//                               └─── correction −sum(O * dO) ◀──────────────────────┘
//
// The correction exists because the probabilities of a row share one denominator. A larger score for one key lowers the
// probabilities of all other keys. A tile sees only some of the keys, so it cannot compute this term by itself. We
// compute it once for each row from O and pass it to every tile.
//
// Take query 4 from section 1, where −sum(O * dO) is 0.022. The gradient of a score is dS = P * (dP + 0.022).
//
//     key         0         1         2         3         4
//     P           0.199     0.113     0.219     0.229     0.240
//     dP         −0.281    −0.250    −0.219     0.219     0.250
//     dS         −0.052    −0.026    −0.043     0.055     0.065
//
// The last line adds up to zero, apart from rounding. Adding the same number to all scores of a row does not change the
// softmax, so the gradients must cancel. Without the correction they would add up to −0.022.

/// Array inside a kernel that is being traced.
type Tile<C> = ProjectedValue<ArrayType, Tracer<C>>;

/// Inlines the pullback of `normalize`, and returns the cotangents of the sums and of the totals.
///
/// At an output O with totals of one, these are dO and −sum(O * dO).
pub(crate) fn row_gradients<C>(
    sums: &Tile<C>,
    totals: &Tile<C>,
    cotangent: &Tile<C>,
) -> Result<(Tile<C>, Tile<C>), ProgramError>
where
    C: StagingContext<Type = ArrayIrType, Constant = ArrayIrValue<Array>, Operation = KernelOperation>,
{
    let [sums, totals] = normalize::inline_pullback_for_accumulation(&[sums, totals], [0, 1], &[(0, cotangent)], &[])?;
    Ok((sums, totals))
}

// The next function is the heart of this file. Each call of `inline_pullback_for_accumulation` takes four lists.
//
//     1. The inputs of the kernel.
//     2. The indices of the inputs whose gradients we want.
//     3. The gradients of its outputs, each with the index of the output.
//     4. Outputs that we already have, each with its index. The pullback then does not compute them again.

/// Inlines the pullbacks of `weighted_values` and `probabilities`, and returns dQ, dK and dV of a tile.
///
/// `numerator_cotangent` is dO, and `denominator_cotangent` is the correction for each row. Both come from
/// [`row_gradients`]. A `DERIVED` of zero selects [`written_tile_gradients`] instead.
pub(crate) fn tile_gradients<const DERIVED: usize, C>(
    query: &Tile<C>,
    key: &Tile<C>,
    value: &Tile<C>,
    normalizer: &Tile<C>,
    mask: &Tile<C>,
    numerator_cotangent: &Tile<C>,
    denominator_cotangent: &Tile<C>,
) -> Result<(Tile<C>, Tile<C>, Tile<C>), ProgramError>
where
    C: StagingContext<Type = ArrayIrType, Constant = ArrayIrValue<Array>, Operation = KernelOperation>
        + NamedAxes
        + CapturePlacementContext,
{
    if DERIVED == 0 {
        return written_tile_gradients(query, key, value, normalizer, mask, numerator_cotangent, denominator_cotangent);
    }

    // Recompute the probabilities. The product with the values uses them in `BF16`.
    let probability = weights(query, key, normalizer, mask)?;
    let rounded = probability.convert_element_type(DataType::BF16)?;

    // Go back through the product with the values. This gives dP and dV.
    let [probability_cotangent, value_cotangent] = weighted_values::inline_pullback_for_accumulation(
        &[&rounded, value],
        [0, 1],
        &[(0, numerator_cotangent)],
        &[],
    )?;

    // Go back through the exponential and the scores. This gives dQ and dK. We pass dP for the probabilities and the
    // correction for their sums. The fourth list reuses the probabilities from above, before rounding, so the tile
    // evaluates its exponentials once. dP stays in `F32` until the pullback has multiplied it by them.
    let [query_cotangent, key_cotangent] = probabilities::inline_pullback_for_accumulation(
        &[query, key, normalizer, mask],
        [0, 1],
        &[(0, &probability_cotangent), (1, denominator_cotangent)],
        &[(0, &probability)],
    )?;
    Ok((query_cotangent, key_cotangent, value_cotangent))
}

// For comparison, these are the same gradients written by hand. Kernels select one version with the constant DERIVED,
// which is 1 for the derived gradients and 0 for these. `#[specialize]` resolves the choice while Ryft traces the
// kernel, so the GPU program contains only one version and no test of the constant.

/// Returns the cotangents of the sums and of the totals at totals of one, like [`row_gradients`].
#[kernel(inline)]
pub(crate) fn written_row_gradients(sums: &Array, cotangent: &Array) -> (Array, Array) {
    (cotangent, (-sums * (cotangent as f32)).sum_keep_dims([1]))
}

/// Returns dQ, dK and dV of a tile, like [`tile_gradients`].
#[kernel(inline)]
fn written_tile_gradients(
    query: &Array,
    key: &Array,
    value: &Array,
    normalizer: &Array,
    mask: &Array,
    numerator_cotangent: &Array,
    denominator_cotangent: &Array,
) -> (Array, Array, Array) {
    let probability = weights(query, key, normalizer, mask);

    // Compute dP and dV.
    let probability_cotangent = value.dot::<f32>(numerator_cotangent, contracting = ([1], [1]));
    let value_cotangent = (probability as bf16).dot::<f32>(numerator_cotangent);

    // Compute dS = P * (dP + correction), and then dK and dQ from it.
    let score_cotangent = (probability * (probability_cotangent + denominator_cotangent)) as bf16;
    let key_cotangent = score_cotangent.dot::<f32>(query);
    (score_cotangent.dot::<f32>(key, contracting = ([0], [0])), key_cotangent, value_cotangent)
}

/// Computes the gradients of the small example from its outputs and log normalizers.
///
/// All eight keys fit in one tile here. The kernels of section 6 call the same functions once for each visit.
#[kernel]
fn small_backward<const DERIVED: usize>(
    #[input(data_type = BF16, rank = 2)] queries: &Array,
    #[input(data_type = BF16, rank = 2)] keys: &Array,
    #[input(data_type = BF16, rank = 2)] values: &Array,
    #[input(data_type = F32, rank = 2)] log_normalizers: &Array,
    #[input(data_type = BF16, rank = 2)] outputs: &Array,
    #[input(data_type = BF16, rank = 2)] cotangents: &Array,
    #[output(data_type = F32, shape = [4, 4])] query_cotangents: &mut Array,
    #[output(data_type = F32, shape = [8, 4])] key_cotangents: &mut Array,
    #[output(data_type = F32, shape = [8, 4])] value_cotangents: &mut Array,
) {
    let sums = outputs.load() as f32;
    let cotangent = cotangents.load();
    let query = queries.load();
    let key = keys.load();
    let value = values.load();
    let normalizer = log_normalizers.load();

    // The mask of section 1 with the axes swapped. Keys are on the first axis.
    let mask = iota::<u32>(8).broadcast([8, 4], [0]) <= (iota::<u32>(4) + 4u32).broadcast([8, 4], [1]);
    #[specialize]
    if DERIVED == 1 {
        let (sum_cotangent, total_cotangent) = row_gradients(sums, full::<f32>([4, 1], 1.0), cotangent);

        // The pullback of a tile multiplies dO in `BF16` and expects one correction for each column.
        let numerator = sum_cotangent as bf16;
        let denominator = total_cotangent.transpose([1, 0]);
        let (dq, dk, dv) = tile_gradients::<DERIVED, _>(query, key, value, normalizer, mask, numerator, denominator);
        query_cotangents.store(dq);
        key_cotangents.store(dk);
        value_cotangents.store(dv);
    } else {
        let (numerator, total_cotangent) = written_row_gradients(sums, cotangent);
        let denominator = total_cotangent.transpose([1, 0]);
        let (dq, dk, dv) = written_tile_gradients(query, key, value, normalizer, mask, numerator, denominator);
        query_cotangents.store(dq);
        key_cotangents.store(dk);
        value_cotangents.store(dv);
    }
}

// 4. Check on the CPU.
//
// The reference below computes attention and its gradients in `f64`, one query at a time and without tiles or shifts.
// It shares no code with the kernels.

/// Computes the log normalizers, the output, dQ, dK and dV in `f64`.
fn reference([queries, keys, values, cotangents]: &[Vec<f64>; 4]) -> [Vec<f64>; 5] {
    let [rows, key_count, channels] = EXTENTS;
    let dot = |left: &[f64], right: &[f64]| left.iter().zip(right).map(|(left, right)| left * right).sum::<f64>();
    let queries = queries.as_chunks::<4>().0;
    let keys = keys.as_chunks::<4>().0;
    let values = values.as_chunks::<4>().0;
    let cotangents = cotangents.as_chunks::<4>().0;
    let [mut logarithms, mut output, mut dq, mut dk, mut dv] =
        [rows, rows * channels, rows * channels, key_count * channels, key_count * channels]
            .map(|count| vec![0.0; count]);

    // Query `query` of the example is row `4 + query` of the sequence, so it sees `5 + query` keys.
    for query in 0..rows {
        let cotangent = &cotangents[query];
        let scores = (0..=4 + query).map(|key| dot(&queries[query], &keys[key])).collect::<Vec<_>>();
        let sum = scores.iter().map(|score| score.exp()).sum::<f64>();
        let products = (0..scores.len()).map(|key| dot(&values[key], cotangent)).collect::<Vec<_>>();
        let probabilities = scores.iter().map(|score| score.exp() / sum).collect::<Vec<_>>();
        let mean = dot(&probabilities, &products);
        logarithms[query] = sum.ln();
        for (key, probability) in probabilities.iter().enumerate() {
            // The mean of dP over the row is the correction from section 3 with the opposite sign.
            let score_cotangent = probability * (products[key] - mean);
            for (channel, &seed) in cotangent.iter().enumerate() {
                let (i, j) = (query * channels + channel, key * channels + channel);
                output[i] += probability * values[key][channel];
                dq[i] += score_cotangent * keys[key][channel];
                dk[j] += score_cotangent * queries[query][channel];
                dv[j] += probability * seed;
            }
        }
    }
    [logarithms, output, dq, dk, dv]
}

/// Runs the small example on the CPU and compares its five results with [`reference`].
///
/// # Errors
///
/// Returns an error if a kernel fails or a relative L2 error is at least 0.02.
fn check_gradients(derivation: Derivation) -> Result<(), Box<dyn Error>> {
    // Eighths and powers of two make all four inputs exactly representable in BF16. The largest score of the last row
    // grows by 7.5 in the second visit, which changes its shift. The other rows keep theirs.
    let [rows, key_count, channels] = EXTENTS;
    let mut inputs = [(rows, 3), (key_count, 5), (key_count, 7), (rows, 9)].map(|(count, step)| {
        let values = (0..count * channels).map(|index| ((index + 1) * step % 13) as f64 / 8.0 - 0.75);
        values.collect::<Vec<_>>()
    });
    for (query, scale) in inputs[0].chunks_mut(channels).zip([1.0, 2.0, 4.0, -16.0]) {
        query.iter_mut().for_each(|value| *value *= scale);
    }
    let expected = reference(&inputs);

    let [q, k, v, seed] = inputs.map(|values| -> Result<Array, Box<dyn Error>> {
        let elements = values.iter().map(|value| *value as f32).collect();
        Ok(Array::matrix(values.len() / channels, channels, elements)?.convert_element_type(DataType::BF16)?)
    });
    let (q, k, v, seed) = (q?, k?, v?, seed?);

    // Passing ordinary arrays to a kernel runs the portable interpreter. No CUDA code runs here.
    let (logarithms, output) = small_attention(&q, &k, &v)?;
    let (dq, dk, dv) = match derivation {
        Derivation::Derived => small_backward::<1, _>(&q, &k, &v, &logarithms, &output, &seed)?,
        Derivation::Explicit => small_backward::<0, _>(&q, &k, &v, &logarithms, &output, &seed)?,
    };

    // Compare the log normalizers, the output and the three gradients.
    let results = [logarithms, output, dq, dk, dv];
    let names = ["log normalizers", "O", "dQ", "dK", "dV"];
    let method = match derivation {
        Derivation::Derived => "derived",
        Derivation::Explicit => "explicit",
    };
    println!("Two visits with {method} gradients. Relative L2 errors against f64 (limit 0.02)");
    for ((name, actual), expected) in names.into_iter().zip(results).zip(expected) {
        let actual = actual.convert_element_type(DataType::F32)?.elements::<f32>()?;
        if actual.len() != expected.len() {
            return Err(format!("wrong number of elements in {name}").into());
        }
        let difference = actual.iter().zip(&expected).map(|(x, y)| (f64::from(*x) - y).powi(2)).sum::<f64>();
        let error = (difference / expected.iter().map(|y| y * y).sum::<f64>()).sqrt();
        println!("  {name:<16} {error:.4e}");
        // Rounding O alone changes dK by about 1% where the row correction nearly cancels dP.
        if !error.is_finite() || error >= 0.02 {
            return Err(format!("{name} relative error {error} exceeds the tolerance").into());
        }
    }

    Ok(())
}

// 5. Forward pass.
//
// Now the full arrays. Four query heads share one key/value head, so we store the 512 channels of a token as four rows
// of 128. All four heads then multiply the same keys in one product.
//
//     row       0    1    2    3    4    5    6    7    8   ...
//     token     0    0    0    0    1    1    1    1    2   ...
//     head      0    1    2    3    0    1    2    3    0   ...
//
// Row r belongs to token r / 4, rounded down. Key j is visible to it if 4j ≤ r.
//
// Each block of the GPU fixes a tile of queries and visits tiles of keys, from the last visible one to the first. The
// backward pass in section 6 fixes a tile of keys and visits queries. The numbers are the order of the visits.
//
//     Forward, query tile 2             Backward, key tile 1 on B200
//
//     keys       0  1  2  3             keys       0  1  2  3
//     queries 0  ■  ·  ·  ·             queries 0  ■  ·  ·  ·
//             1  ■  ■  ·  ·                     1  ■  1  ·  ·
//             2  3  2  1  ·                     2  ■  2  ■  ·
//             3  ■  ■  ■  ■                     3  ■  3  ■  ■
//
// The forward block completes O for its queries. The backward block completes its part of dK and dV, but every visit
// adds to another tile of dQ, to which other blocks add too.

/// Computes the attention of `KEYS / 2` tokens for the four query heads of one key/value head. Each token occupies four
/// rows. Two neighboring tiles attend to the same blocks of KEYS keys, and only the last of these blocks has hidden
/// keys.
///
/// `grid` lists the indices of the blocks, and `requires` the shapes that the kernel accepts. An array with a `block`
/// and an `index` is split into tiles, and each block loads or stores one of them. The keys and values have none,
/// because a block visits many of their tiles.
#[kernel(
    grid(head = keys.shape()[1] / 128, pair = queries.shape()[0] / KEYS, half = 2),
    requires = (KEYS == 64 || KEYS == 128) && queries.shape()[0] % KEYS == 0 && keys.shape()[1] % 128 == 0
        && keys.shape()[0] == queries.shape()[0] && keys.shape()[1] * 4 == queries.shape()[1]
        && values.shape()[0] == keys.shape()[0] && values.shape()[1] == keys.shape()[1],
)]
fn grouped_attention<const KEYS: usize>(
    #[input(data_type = BF16, rank = 2, block = [KEYS / 2, 512], index = [pair * 2 + half, head])] queries: &Array,
    #[input(data_type = BF16, rank = 2)] keys: &Array,
    #[input(data_type = BF16, rank = 2)] values: &Array,
    #[output(
        data_type = F32,
        shape = [queries.shape()[1] / 128, queries.shape()[0]],
        block = [4, KEYS / 2],
        index = [head, pair * 2 + half],
    )]
    log_normalizers: &mut Array,
    #[output(
        data_type = BF16,
        shape = [queries.shape()[0], queries.shape()[1]],
        block = [KEYS / 2, 512],
        index = [pair * 2 + half, head],
    )]
    outputs: &mut Array,
) {
    // A grid point selects one head group and one half of a pair of query tiles. Reshape the 512 channels per token
    // into four consecutive rows so a single product covers all four heads.
    let query = queries.load().reshape([2 * KEYS, 128]);
    let key_tiles = keys.tiles([KEYS, 128]).pad(0.0);
    let value_tiles = values.tiles([KEYS, 128]).pad(0.0);
    let last = pair as u32;
    let count = last + 1u32;

    // Start with empty sums, as in `small_attention`.
    let mut shift = (-1.0f32 / 0.0f32).broadcast([2 * KEYS, 1], []);
    let mut sums = zeros::<f32>([2 * KEYS, 128]);
    let mut total = zeros::<f32>([2 * KEYS, 1]);
    let mut visit = 0u32;
    #[bound(queries.shape()[0] / KEYS)]
    while visit < count {
        // The last block of keys comes first.
        let key_tile = last - visit;
        let key = key_tiles.load([key_tile, head]);
        let value = value_tiles.load([key_tile, head]);
        // Row 4t is the first head of token t. Comparing 4j to the packed row tests j ≤ t for all four heads.
        let columns = (iota::<u32>(KEYS) + key_tile * scalar::<u32>(KEYS)) * 4u32;
        let rows = iota::<u32>(2 * KEYS) + (last * 2u32 + (half as u32)) * scalar::<u32>(2 * KEYS);
        let mask = columns.broadcast([2 * KEYS, KEYS], [1]) <= rows.broadcast([2 * KEYS, KEYS], [0]);

        // This is the same function as in section 1.
        let (next_shift, next_sums, next_total) = attend(query, key, value, mask, shift, sums, total);
        shift = next_shift;
        sums = next_sums;
        total = next_total;
        visit += 1u32;
    }

    // Divide, and put the four heads of a token side by side again.
    log_normalizers.store((shift + total.log()).reshape([KEYS / 2, 4]).transpose([1, 0]));
    outputs.store(((sums * (1.0f32 / total)) as bf16).reshape([KEYS / 2, 512]));
}

// 6. Backward pass.
//
// A kernel for the row statistics runs first. It computes the correction of every row once and puts it next to the log
// normalizers, in the order in which the next kernel reads them. Then the backward kernel visits the tiles. The two
// GPUs divide this work differently.
//
//                                 DGX Spark, `direct_backward`      B200, `packed_backward`
//     Keys per tile               64                                256
//     Query rows per visit        64                                128
//     Query heads in these rows   4                                 2, or 1 for the longest sequence
//     First visit                 Last tile of the sequence         First tile that sees the keys
//     dK and dV                   Complete in one block             Added up from several blocks
//     dQ                          Added up from several blocks      Added up from several blocks
//
// Where several blocks contribute, they add to an accumulator in `F32` with `reduce_sum`. Helper kernels of the
// schedule clear these arrays and convert the sums to `BF16`.
//
// PACK is the number of query heads that share the rows of a tile.

/// Computes the statistics of 128 rows, which interleave PACK query heads. The output is already normalized, so it
/// takes the place of the weighted sums with a total weight of one.
#[kernel(
    grid(row_head = outputs.shape()[1] / 128 / PACK, tile = outputs.shape()[0] * PACK / 128),
    requires = (PACK == 1 || PACK == 2 || PACK == 4) && DERIVED <= 1
        && outputs.shape()[1] % (128 * PACK) == 0 && outputs.shape()[0] % (128 / PACK) == 0
        && cotangents.shape()[0] == outputs.shape()[0] && cotangents.shape()[1] == outputs.shape()[1]
        && log_normalizers.shape()[0] == outputs.shape()[1] / 128 && log_normalizers.shape()[1] == outputs.shape()[0],
)]
fn row_statistics<const PACK: usize, const DERIVED: usize>(
    #[input(data_type = BF16, rank = 2, block = [128 / PACK, 128 * PACK], index = [tile, row_head])] outputs: &Array,
    #[input(data_type = BF16, rank = 2, block = [128 / PACK, 128 * PACK], index = [tile, row_head])] cotangents: &Array,
    #[input(data_type = F32, rank = 2, block = [PACK, 128 / PACK], index = [row_head, tile])] log_normalizers: &Array,
    #[output(
        data_type = BF16,
        shape = [outputs.shape()[0], outputs.shape()[1]],
        block = [128 / PACK, 128 * PACK],
        index = [tile, row_head],
    )]
    sum_cotangents: &mut Array,
    #[output(
        data_type = F32,
        shape = [outputs.shape()[1] / 128 / PACK, outputs.shape()[0] * PACK],
        block = [1, 128],
        index = [row_head, tile],
    )]
    normalizers: &mut Array,
    #[output(
        data_type = F32,
        shape = [outputs.shape()[1] / 128 / PACK, outputs.shape()[0] * PACK],
        block = [1, 128],
        index = [row_head, tile],
    )]
    total_cotangents: &mut Array,
) {
    // Put the PACK heads of a token into consecutive rows, as in section 5.
    let sums = outputs.load().reshape([128, 128]) as f32;
    let cotangent = cotangents.load().reshape([128, 128]);
    #[specialize]
    if DERIVED == 1 {
        let totals = full::<f32>([128, 1], 1.0);
        let (sum_cotangent, total_cotangent) = row_gradients(sums, totals, cotangent);
        sum_cotangents.store((sum_cotangent as bf16).reshape([128 / PACK, 128 * PACK]));
        total_cotangents.store(total_cotangent.reshape([1, 128]));
    } else {
        let (sum_cotangent, total_cotangent) = written_row_gradients(sums, cotangent);
        sum_cotangents.store(sum_cotangent.reshape([128 / PACK, 128 * PACK]));
        total_cotangents.store(total_cotangent.reshape([1, 128]));
    }

    // The backward kernel evaluates powers of two.
    normalizers.store(log_normalizers.load().transpose([1, 0]).reshape([1, 128]) * 1.442695f32);
}

// DGX Spark keeps the results of its products in registers. A block owns 64 keys and all four query heads that use
// them, so nobody else contributes to dK and dV of these keys. They stay in the block until the last visit and need no
// accumulator.

/// Computes the contribution of 64 keys to the accumulator of dQ, and the complete dK and dV of these keys. The rows of
/// a tile interleave all four query heads of a group, so no other block contributes to the same keys. The accumulator
/// must be zero before the first block.
///
/// The visits start with the last tile of the sequence. All blocks of a group then need the same tiles at the same
/// time.
#[kernel(
    grid(group = keys.shape()[1] / 128, tile = keys.shape()[0] / 64),
    requires = DERIVED <= 1
        && keys.shape()[0] % 64 == 0 && keys.shape()[1] % 128 == 0
        && queries.shape()[0] == keys.shape()[0] && queries.shape()[1] == keys.shape()[1] * 4
        && queries.shape()[0] * queries.shape()[1] <= 4294967295
        && values.shape()[0] == keys.shape()[0] && values.shape()[1] == keys.shape()[1]
        && cotangents.shape()[0] == queries.shape()[0] && cotangents.shape()[1] == queries.shape()[1]
        && normalizers.shape()[0] == keys.shape()[1] / 128 && normalizers.shape()[1] == queries.shape()[0] * 4
        && total_cotangents.shape()[0] == normalizers.shape()[0]
        && total_cotangents.shape()[1] == normalizers.shape()[1]
        && query_cotangents.shape()[0] == queries.shape()[0] * queries.shape()[1] / 128
        && query_cotangents.shape()[1] == 128,
)]
fn direct_backward<const DERIVED: usize>(
    #[input(data_type = BF16, rank = 2)] queries: &Array,
    #[input(data_type = BF16, rank = 2, block = [64, 128], index = [tile, group])] keys: &Array,
    #[input(data_type = BF16, rank = 2, block = [64, 128], index = [tile, group])] values: &Array,
    #[input(data_type = F32, rank = 2)] normalizers: &Array,
    #[input(data_type = BF16, rank = 2)] cotangents: &Array,
    #[input(data_type = F32, rank = 2)] total_cotangents: &Array,
    #[inout(data_type = F32, rank = 2)] query_cotangents: &mut Array,
    #[output(
        data_type = BF16,
        shape = [keys.shape()[0], keys.shape()[1]],
        block = [64, 128],
        index = [tile, group],
    )]
    key_cotangents: &mut Array,
    #[output(
        data_type = BF16,
        shape = [keys.shape()[0], keys.shape()[1]],
        block = [64, 128],
        index = [tile, group],
    )]
    value_cotangents: &mut Array,
) {
    // The keys and values stay the same during all visits. The other inputs arrive one tile at a time.
    let key = keys.load();
    let value = values.load();
    let query_tiles = queries.tiles([16, 512]).pad(0.0);
    let cotangent_tiles = cotangents.tiles([16, 512]).pad(0.0);
    let normalizer_tiles = normalizers.tiles([1, 64]).pad(0.0);
    let total_cotangent_tiles = total_cotangents.tiles([1, 64]).pad(0.0);
    let query_updates = query_cotangents.tiles([64, 128]);

    // A key tile only contributes to query rows from its first token on.
    let key_tile = tile as u32;
    let tiles = scalar::<u32>(queries.shape()[0] / 16);
    let count = tiles - key_tile * 4u32;

    let mut key_sum = zeros::<f32>([64, 128]);
    let mut value_sum = zeros::<f32>([64, 128]);
    let mut visit = 0u32;
    #[bound(queries.shape()[0] / 16)]
    while visit < count {
        // Load the query rows of this visit. The normalizers are in base two and return to base e here.
        let query_tile = tiles - 1u32 - visit;
        let query = query_tiles.load([query_tile, group]).reshape([64, 128]);
        let normalizer = normalizer_tiles.load([group, query_tile]) * 0.6931472f32;
        let cotangent = cotangent_tiles.load([query_tile, group]).reshape([64, 128]);
        let total_cotangent = total_cotangent_tiles.load([group, query_tile]);

        // The first of the four interleaved rows of a key token is visible to all rows from there on.
        let rows = (iota::<u32>(64) + key_tile * 64u32) * 4u32;
        let columns = iota::<u32>(64) + query_tile * 64u32;
        let mask = rows.broadcast([64, 64], [0]) <= columns.broadcast([64, 64], [1]);

        // These are the derived gradients of section 3.
        let (query_cotangent, dk, dv) =
            tile_gradients::<DERIVED, _>(query, key, value, normalizer, mask, cotangent, total_cotangent);
        key_sum += dk;
        value_sum += dv;

        // Add this part of dQ to the accumulator, in the order in which the threads hold it. The rows consist of four
        // groups of two groups of eight, and the channels of two groups of eight groups of four pairs. Neighboring
        // values belong to the threads of one warp.
        let digits = query_cotangent.reshape([4, 2, 8, 2, 8, 4, 2]);
        let fragments = digits.transpose([4, 1, 6, 3, 0, 2, 5]).reshape([64, 128]);
        query_updates.reduce_sum([(group as u32) * tiles + query_tile, 0u32], fragments);
        visit += 1u32;
    }

    key_cotangents.store(key_sum as bf16);
    value_cotangents.store(value_sum as bf16);
}

// B200 keeps the results of its products in tensor memory. Two blocks form a cluster and share the products of 256
// keys. With a PACK of 1 or 2, several clusters have the same keys and different query heads, so dK and dV need
// accumulators too. The next two functions put the values into the order in which a cluster adds them.

/// Puts 128 query rows into the order of the accumulator of the queries.
#[kernel(inline)]
pub(crate) fn query_stripes(cotangent: &Array) -> Array {
    cotangent.reshape([2, 64, 2, 16, 4]).transpose([0, 3, 2, 1, 4]).reshape([128, 128])
}

/// Puts 256 rows of keys into the order of the accumulators of the keys and values.
#[kernel(inline)]
pub(crate) fn key_stripes(cotangent: &Array) -> Array {
    cotangent.reshape([2, 128, 32, 4]).transpose([0, 2, 1, 3]).reshape([256, 128])
}

/// Computes the contribution of 256 keys and PACK neighboring query heads to all accumulators. The clusters of a group
/// add to the same tiles of dK and dV, and the clusters of a row head add to the same tiles of dQ. All three must be
/// zero before the first cluster.
#[kernel(
    grid(group = keys.shape()[1] / 128, subgroup = 4 / PACK, tile = keys.shape()[0] / 256),
    requires = (PACK == 1 || PACK == 2) && DERIVED <= 1
        && keys.shape()[0] % 256 == 0 && keys.shape()[1] % 128 == 0
        && queries.shape()[0] == keys.shape()[0] && queries.shape()[1] == keys.shape()[1] * 4
        && queries.shape()[0] * queries.shape()[1] <= 4294967295
        && values.shape()[0] == keys.shape()[0] && values.shape()[1] == keys.shape()[1]
        && cotangents.shape()[0] == queries.shape()[0] && cotangents.shape()[1] == queries.shape()[1]
        && normalizers.shape()[0] == queries.shape()[1] / 128 / PACK
        && normalizers.shape()[1] == queries.shape()[0] * PACK
        && total_cotangents.shape()[0] == normalizers.shape()[0]
        && total_cotangents.shape()[1] == normalizers.shape()[1]
        && query_cotangents.shape()[0] == queries.shape()[0] * queries.shape()[1] / 128
        && query_cotangents.shape()[1] == 128
        && key_cotangents.shape()[0] == keys.shape()[0] * keys.shape()[1] / 128 && key_cotangents.shape()[1] == 128
        && value_cotangents.shape()[0] == key_cotangents.shape()[0] && value_cotangents.shape()[1] == 128,
)]
fn packed_backward<const PACK: usize, const DERIVED: usize>(
    #[input(data_type = BF16, rank = 2)] queries: &Array,
    #[input(data_type = BF16, rank = 2, block = [256, 128], index = [tile, group])] keys: &Array,
    #[input(data_type = BF16, rank = 2, block = [256, 128], index = [tile, group])] values: &Array,
    #[input(data_type = F32, rank = 2)] normalizers: &Array,
    #[input(data_type = BF16, rank = 2)] cotangents: &Array,
    #[input(data_type = F32, rank = 2)] total_cotangents: &Array,
    #[inout(data_type = F32, rank = 2)] query_cotangents: &mut Array,
    #[inout(data_type = F32, rank = 2)] key_cotangents: &mut Array,
    #[inout(data_type = F32, rank = 2)] value_cotangents: &mut Array,
) {
    // The keys and values stay the same during all visits. The other inputs arrive one tile at a time.
    let key = keys.load();
    let value = values.load();
    let query_tiles = queries.tiles([128 / PACK, 128 * PACK]).pad(0.0);
    let cotangent_tiles = cotangents.tiles([128 / PACK, 128 * PACK]).pad(0.0);
    let normalizer_tiles = normalizers.tiles([1, 128]).pad(0.0);
    let total_cotangent_tiles = total_cotangents.tiles([1, 128]).pad(0.0);
    let query_updates = query_cotangents.tiles([128, 128]);
    let key_updates = key_cotangents.tiles([256, 128]);
    let value_updates = value_cotangents.tiles([256, 128]);

    // A key tile only contributes to query rows from its first token on.
    let key_tile = tile as u32;
    let row_head = (group as u32) * scalar::<u32>(4 / PACK) + (subgroup as u32);
    let tiles = scalar::<u32>(queries.shape()[0] * PACK / 128);
    let first_tile = key_tile * scalar::<u32>(2 * PACK);
    let count = tiles - first_tile;

    let mut key_sum = zeros::<f32>([256, 128]);
    let mut value_sum = zeros::<f32>([256, 128]);
    let mut visit = 0u32;
    #[bound(queries.shape()[0] * PACK / 128)]
    while visit < count {
        // Load the query rows of this visit. The normalizers are in base two and return to base e here.
        let query_tile = first_tile + visit;
        let query = query_tiles.load([query_tile, row_head]).reshape([128, 128]);
        let normalizer = normalizer_tiles.load([row_head, query_tile]) * 0.6931472f32;
        let cotangent = cotangent_tiles.load([query_tile, row_head]).reshape([128, 128]);
        let total_cotangent = total_cotangent_tiles.load([row_head, query_tile]);

        // The first of the interleaved rows of a key token is visible to all rows from there on.
        let rows = (iota::<u32>(256) + key_tile * 256u32) * scalar::<u32>(PACK);
        let columns = iota::<u32>(128) + query_tile * 128u32;
        let mask = rows.broadcast([256, 128], [0]) <= columns.broadcast([256, 128], [1]);

        // These are the derived gradients of section 3.
        let (query_cotangent, dk, dv) =
            tile_gradients::<DERIVED, _>(query, key, value, normalizer, mask, cotangent, total_cotangent);
        key_sum += dk;
        value_sum += dv;

        query_updates.reduce_sum([row_head * tiles + query_tile, 0u32], query_stripes(query_cotangent));
        visit += 1u32;
    }

    // Add the sums of this cluster to those of the other query heads.
    let offset = (group as u32) * scalar::<u32>(keys.shape()[0] / 256) + key_tile;
    key_updates.reduce_sum([offset, 0u32], key_stripes(key_sum));
    value_updates.reduce_sum([offset, 0u32], key_stripes(value_sum));
}

// 7. From definitions to PTX.
//
// `definition` returns a kernel for particular shapes and constants without running it. The workload knows the shapes,
// and the GPU decides the tile sizes. Ryft checks each definition with `verify`, and `Workload::lower` matches the
// three of them with the schedules for the GPU.
//
//     forward      Q, K, V ──▶ O, log normalizers
//     statistics   O, dO, log normalizers ──▶ one correction and one log normalizer for each row
//     backward     Q, K, V, dO and the statistics ──▶ dQ, dK, dV

/// Source of the cotangents in a definition.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum Derivation {
    /// The definition writes every product and cotangent.
    Explicit,

    /// Automatic differentiation of the forward functions.
    Derived,
}

/// Returns the definition of the forward kernel.
pub(crate) fn forward(workload: &Workload) -> Result<KernelDefinition, Box<dyn Error>> {
    let [q, k, v] = workload.forward_inputs();
    Ok(match workload.product_memory() {
        ProductMemory::TensorMemory => grouped_attention::definition::<128>(&q, &k, &v)?,
        ProductMemory::Registers => grouped_attention::definition::<64>(&q, &k, &v)?,
    })
}

/// Returns the definition of the kernel that computes the statistics of each row.
pub(crate) fn statistics(workload: &Workload, derivation: Derivation) -> Result<KernelDefinition, Box<dyn Error>> {
    let [outputs, cotangents, normalizers] = workload.statistics_inputs();
    let build = match (workload.pack_factor(), derivation) {
        (1, Derivation::Explicit) => row_statistics::definition::<1, 0>,
        (1, Derivation::Derived) => row_statistics::definition::<1, 1>,
        (2, Derivation::Explicit) => row_statistics::definition::<2, 0>,
        (2, Derivation::Derived) => row_statistics::definition::<2, 1>,
        (_, Derivation::Explicit) => row_statistics::definition::<4, 0>,
        (_, Derivation::Derived) => row_statistics::definition::<4, 1>,
    };

    Ok(build(&outputs, &cotangents, &normalizers)?)
}

/// Returns the definition of the backward kernel for the GPU of the workload.
pub(crate) fn backward(workload: &Workload, derivation: Derivation) -> Result<KernelDefinition, Box<dyn Error>> {
    let [q, k, v, normalizers, seed, sums, dq] = workload.backward_inputs();
    if workload.product_memory() == ProductMemory::Registers {
        let build = match derivation {
            Derivation::Explicit => direct_backward::definition::<0>,
            Derivation::Derived => direct_backward::definition::<1>,
        };
        return Ok(build(&q, &k, &v, &normalizers, &seed, &sums, &dq)?);
    }

    let build = match (workload.pack_factor(), derivation) {
        (1, Derivation::Explicit) => packed_backward::definition::<1, 0>,
        (1, Derivation::Derived) => packed_backward::definition::<1, 1>,
        (_, Derivation::Explicit) => packed_backward::definition::<2, 0>,
        (_, Derivation::Derived) => packed_backward::definition::<2, 1>,
    };

    // dK and dV have identical accumulator types. Spark writes both directly and needs only the seven inputs above.
    let key_value = workload.key_value_accumulator_type();
    Ok(build(&q, &k, &v, &normalizers, &seed, &sums, &dq, &key_value, &key_value)?)
}

/// Lowers the three definitions to the PTX programs of a complete pass.
fn lower(workload: Workload, derivation: Derivation) -> Result<LoweredPass, Box<dyn Error>> {
    let forward = forward(&workload)?;
    let statistics = statistics(&workload, derivation)?;
    let backward = backward(&workload, derivation)?;

    // Keep the same exponential policy for both gradient choices. Only B200 uses the polynomial.
    Ok(workload.lower(forward.verify()?, statistics.verify()?, backward.verify()?, Exponentials::Polynomial)?)
}

// 8. Comparing the PTX.
//
// Only the statistics and the backward kernel contain gradients, so these are the two programs that we compare. The
// compared text has no comments. `write_ptx` adds the Rust source lines afterward.
//
// To see the comparison fail, swap the factors of `score_cotangent` in `written_tile_gradients`. The math is the same,
// but the program stops and prints the first line that differs.

/// Lowers a workload, prints the resources of its programs and returns them.
///
/// # Errors
///
/// Returns an error if `compare` is set and the gradients written by hand give different PTX.
fn inspect(workload: Workload, compare: bool, folder: Option<&Path>) -> Result<LoweredPass, Box<dyn Error>> {
    let (target, tokens) = (workload.target(), workload.tokens());
    println!("{target}, {tokens} tokens, backward pack factor {}", workload.pack_factor());
    let derived = lower(workload, Derivation::Derived)?;
    let explicit = compare.then(|| lower(workload, Derivation::Explicit)).transpose()?;

    for (stage, program) in derived.programs() {
        let name = program.signature().name();
        let [x, y, _] = stage.grid(&workload);
        let resources = program.resources();
        println!(
            "  {name:<32} {x:>4} × {y:<2} blocks, {} threads, {} shared bytes",
            resources.threads(),
            resources.shared_bytes()
        );

        let ptx = program.emit(None)?;
        if let Some(control) = &explicit
            && matches!(stage, Kernel::Preprocess | Kernel::Backward)
        {
            let (_, other) =
                control.programs().find(|(kernel, _)| *kernel == stage).ok_or("missing comparison stage")?;
            if let Some(line) = first_difference(ptx.text(), other.emit(None)?.text()) {
                return Err(format!("{target}, {tokens} tokens, {stage:?} PTX differs at line {line}").into());
            }
            println!("    {stage:?} PTX matches for derived and explicit gradients");
        }

        if let Some(folder) = folder {
            write_ptx(folder, name, tokens, &ptx)?;
        }
    }

    Ok(derived)
}

/// Adds a source location wherever Ryft recorded the Rust call that produced a line of PTX.
pub(crate) fn write_ptx(folder: &Path, name: &str, tokens: u32, ptx: &Ptx) -> std::io::Result<()> {
    let lines = ptx.text().lines().zip(1..).map(|(text, line)| match ptx.origin(line) {
        Some(origin) => format!("{} // {}\n", text, origin.location()),
        None => format!("{text}\n"),
    });
    fs::write(folder.join(format!("{name}-{tokens}.ptx")), lines.collect::<String>())
}

/// Returns the number of the first line that differs, counted from one.
fn first_difference(left: &str, right: &str) -> Option<usize> {
    if left == right {
        return None;
    }
    let common = left.split('\n').zip(right.split('\n')).take_while(|(a, b)| a == b).count();
    Some(common + 1)
}

/// Returns the GPU with this name.
pub(crate) fn parse_target(name: &str) -> Result<Target, String> {
    [Target::Sm100a, Target::Sm121]
        .into_iter()
        .find(|target| target.name() == name)
        .ok_or_else(|| format!("`TARGET` must be `sm_100a` or `sm_121`, got `{name}`"))
}

// 9. Running on a GPU.
//
// Assemble the programs from section 8 and run them on random inputs. A CUDA graph records the launches of the whole
// pass once and replays them. The timer covers one replay, including the submission and the wait on the CPU.
// Allocation, capture, a first replay as warm-up and the download of the results stay outside.
//
// This is a quick check. Use the benchmark in the guide to compare times with another implementation.

/// Runs the programs of a pass on the GPU and prints the time of one replay.
fn replay(device: &Device, pass: &LoweredPass) -> Result<(), Box<dyn Error>> {
    let assembler = Assembler::from_env();
    match assembler.identity() {
        Ok(_) => {}
        Err(PtxError::Unavailable { path, source }) => {
            println!("Skipped replay. Cannot run {} ({source})", path.display());
            return Ok(());
        }
        Err(error) => return Err(error.into()),
    }

    let kernels = pass.assemble(&assembler)?;
    let arrays = [Buffer::Query, Buffer::Key, Buffer::Value, Buffer::OutputCotangent];
    let data = arrays.map(|array| synthetic(pass.workload().size_bytes(array) / 2, array as u32));
    let inputs = std::array::from_fn::<_, 4, _>(|i| (arrays[i], data[i].as_slice()));
    let prepared = kernels.prepare(device, &inputs)?;

    // SAFETY: We trust the selected assembler and have exclusive use of the device and stream until finish.
    let mut graph = unsafe { prepared.capture()? };
    graph.replay()?;
    let start = Instant::now();
    graph.replay()?;
    let elapsed = start.elapsed();
    graph.finish()?;
    println!("2,048 tokens, one synchronized graph replay took {:.3} ms on the host", elapsed.as_secs_f64() * 1e3);

    Ok(())
}

/// Returns reproducible `BF16` values with magnitudes between 2⁻⁷ and 2.
pub(crate) fn synthetic(count: usize, seed: u32) -> Vec<u8> {
    let mut state = 0x9e37_79b9 ^ (seed + 1);
    let values = (0..count).flat_map(|_| {
        // This is the 32-bit xorshift generator of Marsaglia.
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        let (sign, exponent, fraction) = (state >> 31, 120 + (state >> 8) % 8, state & 0x7f);
        ((sign << 15 | exponent << 7 | fraction) as u16).to_le_bytes()
    });

    values.collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tile_gradients() {
        check_gradients(Derivation::Derived).unwrap();
        check_gradients(Derivation::Explicit).unwrap();
    }

    #[test]
    fn test_inspect() {
        for (target, tokens) in [(Target::Sm121, 64), (Target::Sm100a, 256)] {
            let workload = Workload::for_target(target, tokens, 4, 1, 128).unwrap();
            let pass = inspect(workload, true, None).unwrap();
            assert_eq!(pass.programs().map(|(stage, _)| stage).collect::<Vec<_>>(), Kernel::all(&workload));
        }
    }

    #[test]
    fn test_first_difference() {
        assert_eq!(first_difference("a\nb", "a\nb"), None);
        assert_eq!(first_difference("a\nb", "a\nc"), Some(2));
        assert_eq!(first_difference("a\nb", "a"), Some(2));
        assert_eq!(first_difference("a", "a\n"), Some(2));
    }
}

/*
BSD 3-Clause License

Copyright (c) 2022, the respective contributors, as shown by the AUTHORS file.
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

* Redistributions of source code must retain the above copyright notice, this
  list of conditions and the following disclaimer.

* Redistributions in binary form must reproduce the above copyright notice,
  this list of conditions and the following disclaimer in the documentation
  and/or other materials provided with the distribution.

* Neither the name of the copyright holder nor the names of its
  contributors may be used to endorse or promote products derived from
  this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

The AUTHORS file of FlashAttention-4 4.0.0b45, to which the copyright line refers, contains these names:

Tri Dao
Jay Shah
Ted Zadouri
Markus Hoehnerbach
Vijay Thakkar
Timmy Liu
Driss Guessous
Reuben Stern
*/
