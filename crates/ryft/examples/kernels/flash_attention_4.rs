//! # FlashAttention-4 with Automatically Derived Tile Gradients
//!
//! Compute causal attention `O = softmax(QKᵀ)V` and the gradients dQ, dK and dV given a gradient dO.
//! We set the score scale to one, so a score is just a dot product. The usual factor `1/√128` is absent.
//! Four query heads share each key/value head. We start with one head and four channels on the CPU.
//! To run this file as `src/main.rs`, depend on the same Ryft revision with `default-features = false`
//! and `features = ["ptx"]`.
//!
//! ```sh
//! cargo run --release -p ryft --no-default-features --features ptx --example kernels_flash_attention_4
//! ```
//!
//! Follow query 4 through two tiles, check five arrays against `f64`, then inspect the PTX
//! for 2,048, 8,192 and 32,768 tokens. Add `-- --compare` to see whether writing the derivatives by hand changes
//! the instructions. Set `TARGET=sm_121` for DGX Spark or `TARGET=sm_100a` for B200 and `PTX=out` to save the
//! derived programs with source locations. By default, the tour targets the local GPU or B200 without one.
//! Open `out/attention_backward-2048.ptx` and look for `mma.sync` on Spark and `tcgen05` on B200.
//!
//! Ryft differentiates the arithmetic within a tile. We choose the visits, masks and reductions below.
//! [`Workload::lower`] checks these definitions against the GPU schedules adapted from FlashAttention-4 4.0.0b45.
//! On a matching GPU with `ptxas`, the last step runs the shortest sequence. The license is at the end of this file.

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
    if env::var_os("CASE").is_some() {
        return Err("for file inputs set `CASE` and run `cargo bench -p ryft-cuda --features ptx,kernels \
             --bench flash_attention_4_benchmark`"
            .into());
    }
    check_gradients(Derivation::Derived)?;
    if compare {
        check_gradients(Derivation::Explicit)?;
    }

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
    let trace = |tokens| {
        let workload = Workload::for_target(target, tokens, 32, 8, 128)?;
        inspect(workload, compare, folder.as_deref())
    };
    let shortest = trace(2048)?;
    trace(8192)?;
    trace(32768)?;

    match device {
        Ok((device, gpu)) if gpu == target => replay(&device, &shortest)?,
        Ok((_, gpu)) => println!("Skipped replay. The device is {gpu} and we generated {target}."),
        Err(reason) => println!("Skipped replay because {reason}"),
    }
    Ok(())
}

// 1. Follow a single query before introducing heads or GPU layouts.
//
// Each row of Q selects a weighted average of the rows of V. The weight for key j is proportional to
// exp(Q[i] · K[j]) when j ≤ i and zero otherwise. Take just queries 4–7 and keys 0–7. Query 4 sees
// key 4 on its first visit (keys 4–7), then all of keys 0–3. Only the running state crosses visits.
// The `#[kernel]` macro turns this Rust syntax into a portable definition that we can interpret on the CPU.

/// Query rows, keys and channels of the miniature. Row `r` sees the keys up to `4 + r`.
const EXTENTS: [usize; 3] = [4, 8, 4];

/// Attention with two visits of [`attend`], as in [`grouped_attention`].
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
    let rows = (iota::<u32>(4) + 4u32).broadcast([4, 4], [0]);
    let shift = (-1.0f32 / 0.0f32).broadcast([4, 1], []);
    let sums = zeros::<f32>([4, 4]);
    let total = zeros::<f32>([4, 1]);

    let last_key = key_tiles.load([1, 0]);
    let last_value = value_tiles.load([1, 0]);
    let last_mask = (iota::<u32>(4) + 4u32).broadcast([4, 4], [1]) <= rows;
    let (last_shift, last_sums, last_total) = attend(query, last_key, last_value, last_mask, shift, sums, total);

    let first_key = key_tiles.load([0, 0]);
    let first_value = value_tiles.load([0, 0]);
    let first_mask = iota::<u32>(4).broadcast([4, 4], [1]) <= rows;
    let (next_shift, next_sums, next_total) =
        attend(query, first_key, first_value, first_mask, last_shift, last_sums, last_total);
    log_normalizers.store((next_shift + next_total.log()).transpose([1, 0]));
    outputs.store((next_sums / next_total) as bf16);
}

// Reverse the calculation. Load the four outputs and their log normalizers once. Backward uses one
// 8 × 4 tile with keys on the first axis, so we transpose the mask relative to forward. We will derive
// the two gradient functions in section 3. DERIVED = 0 selects the handwritten control.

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
    let mask = iota::<u32>(8).broadcast([8, 4], [0]) <= (iota::<u32>(4) + 4u32).broadcast([8, 4], [1]);
    #[specialize]
    if DERIVED == 1 {
        let (sum_cotangent, total_cotangent) = row_gradients(sums, full::<f32>([4, 1], 1.0), cotangent);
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
    for query in 0..rows {
        let cotangent = &cotangents[query];
        let scores = (0..=4 + query).map(|key| dot(&queries[query], &keys[key])).collect::<Vec<_>>();
        let sum = scores.iter().map(|score| score.exp()).sum::<f64>();
        let products = (0..scores.len()).map(|key| dot(&values[key], cotangent)).collect::<Vec<_>>();
        let probabilities = scores.iter().map(|score| score.exp() / sum).collect::<Vec<_>>();
        let mean = dot(&probabilities, &products);
        logarithms[query] = sum.ln();
        for (key, probability) in probabilities.iter().enumerate() {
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

fn check_gradients(derivation: Derivation) -> Result<(), Box<dyn Error>> {
    // Eighths and powers of two make all four inputs exactly representable in BF16.
    // The largest score of the last row grows by 7.5 in the second visit, which changes its shift. The other rows
    // keep theirs.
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

// 2. Keep the weighted sum and its mass in the same units.
//
// With shift m we store S = Σ exp(score − m) V and L = Σ exp(score − m). If the shift grows to n,
// multiply both by exp(m − n) before adding the next tile. The quotient S/L stays unchanged.
// We save m + log(L) so that backward can reconstruct each probability from just one score.

/// Adds the products of one tile of keys to the sums of a tile of query rows. Returns the new shift, sums and total.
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

/// Computes the attention of `KEYS / 2` tokens for the four query heads of one key/value head. Each token occupies four
/// rows. Two neighboring tiles attend to the same blocks of KEYS keys, and only the last of these blocks has hidden
/// keys.
///
/// The probabilities are relative to a shift that follows the largest score of each row, so they stay finite. It only
/// changes when the maximum has grown by more than eight in base two, which keeps most corrections equal to one.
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
    // A grid point selects one head group and one half of a pair of query tiles. Reshape the 512
    // channels per token into four consecutive rows so a single product covers all four heads.
    let query = queries.load().reshape([2 * KEYS, 128]);
    let key_tiles = keys.tiles([KEYS, 128]).pad(0.0);
    let value_tiles = values.tiles([KEYS, 128]).pad(0.0);
    let last = pair as u32;
    let count = last + 1u32;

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

        let (next_shift, next_sums, next_total) = attend(query, key, value, mask, shift, sums, total);
        shift = next_shift;
        sums = next_sums;
        total = next_total;
        visit += 1u32;
    }

    log_normalizers.store((shift + total.log()).reshape([KEYS / 2, 4]).transpose([1, 0]));
    outputs.store(((sums * (1.0f32 / total)) as bf16).reshape([KEYS / 2, 512]));
}

// 3. Differentiate three small functions.
//
// Start at the division. In units where the final mass is one, the numerator is O. The pullback of
// normalize at (O, 1) sends dO to (dO, −sum(O * dO)) per row. The second term accounts for every visible
// key, even when we only recompute one tile. Here a cotangent is the gradient of a scalar loss.

/// Array inside a kernel that is being traced.
type Tile<C> = ProjectedValue<ArrayType, Tracer<C>>;

/// Divides the weighted sums of each row by its total weight.
#[kernel]
fn normalize(
    #[input(data_type = F32, rank = 2)] sums: &Array,
    #[input(data_type = F32, rank = 2)] totals: &Array,
    #[output(data_type = BF16, shape = [sums.shape()[0], sums.shape()[1]])] outputs: &mut Array,
) {
    outputs.store((sums.load() / totals.load()) as bf16);
}

/// Inlines the pullback of `normalize`, and returns the cotangents of the sums and of the totals.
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

// In backward we put keys on the first axis. For each tile, recover P = exp(KQᵀ − log_normalizer).
// Return both P and its column sums so we can seed them separately with dP and the correction above.
// The products accumulate in F32. `cotangent = bf16` rounds the incoming gradient for each matrix product.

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

/// Kernel around [`weights`], whose pullback reuses the probabilities.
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

/// Kernel around [`apply_weights`].
#[kernel]
fn weighted_values(
    #[input(data_type = BF16, rank = 2)] probability: &Array,
    #[input(data_type = BF16, rank = 2)] values: &Array,
    #[output(data_type = BF16, shape = [probability.shape()[1], values.shape()[1]])] numerator: &mut Array,
) {
    numerator.store(apply_weights(probability.load(), values.load()));
}

// Read each generated helper call as four lists. Supply the primal tiles, select input gradients by index,
// seed outputs by index and optionally reuse a saved output. The second call reuses P before rounding.
// The only probability storage we need is this tile.

/// Inlines the pullbacks of `weighted_values` and `probabilities`, and returns dQ, dK and dV of a tile.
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

    let probability = weights(query, key, normalizer, mask)?;
    let rounded = probability.convert_element_type(DataType::BF16)?;
    let [probability_cotangent, value_cotangent] = weighted_values::inline_pullback_for_accumulation(
        &[&rounded, value],
        [0, 1],
        &[(0, numerator_cotangent)],
        &[],
    )?;

    // The cotangent of the probabilities stays in `F32` until it has been multiplied by the unrounded probabilities.
    // Seed both the individual probabilities and their row sums. Reuse the probabilities computed above.
    let [query_cotangent, key_cotangent] = probabilities::inline_pullback_for_accumulation(
        &[query, key, normalizer, mask],
        [0, 1],
        &[(0, &probability_cotangent), (1, denominator_cotangent)],
        &[(0, &probability)],
    )?;
    Ok((query_cotangent, key_cotangent, value_cotangent))
}

// For `--compare`, spell out the same operations. The score gradient is P * (dP − sum(O * dO)).
// Specialization selects one branch while tracing, so the GPU never tests DERIVED.

/// Evaluates the row pullback at unit mass directly.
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
    let probability_cotangent = value.dot::<f32>(numerator_cotangent, contracting = ([1], [1]));
    let value_cotangent = (probability as bf16).dot::<f32>(numerator_cotangent);
    let score_cotangent = (probability * (probability_cotangent + denominator_cotangent)) as bf16;
    let key_cotangent = score_cotangent.dot::<f32>(query);
    (score_cotangent.dot::<f32>(key, contracting = ([0], [0])), key_cotangent, value_cotangent)
}

// 4. Change the direction of the visits.
//
// Forward fixed a query tile and visited keys. Backward fixes a key tile and visits every query tile that
// can see it. First compute the row correction once and place it next to log normalizers in visit order.
// PACK counts query heads sharing a row axis. Flattening them lets a product reuse one set of keys.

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

// DGX Spark keeps products in registers. Each block owns four query heads and 64 keys.
// Different blocks contribute to the same dQ, so only dQ needs a reduction and a conversion.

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
        let query_tile = tiles - 1u32 - visit;
        let query = query_tiles.load([query_tile, group]).reshape([64, 128]);
        let normalizer = normalizer_tiles.load([group, query_tile]) * 0.6931472f32;
        let cotangent = cotangent_tiles.load([query_tile, group]).reshape([64, 128]);
        let total_cotangent = total_cotangent_tiles.load([group, query_tile]);

        // The first of the four interleaved rows of a key token is visible to all rows from there on.
        let rows = (iota::<u32>(64) + key_tile * 64u32) * 4u32;
        let columns = iota::<u32>(64) + query_tile * 64u32;
        let mask = rows.broadcast([64, 64], [0]) <= columns.broadcast([64, 64], [1]);

        let (query_cotangent, dk, dv) =
            tile_gradients::<DERIVED, _>(query, key, value, normalizer, mask, cotangent, total_cotangent);
        key_sum += dk;
        value_sum += dv;

        // The rows consist of four groups of two groups of eight, and the channels of two groups of eight groups of
        // four pairs. Neighboring values belong to the threads of one warp.
        let digits = query_cotangent.reshape([4, 2, 8, 2, 8, 4, 2]);
        let fragments = digits.transpose([4, 1, 6, 3, 0, 2, 5]).reshape([64, 128]);
        query_updates.reduce_sum([(group as u32) * tiles + query_tile, 0u32], fragments);
        visit += 1u32;
    }

    key_cotangents.store(key_sum as bf16);
    value_cotangents.store(value_sum as bf16);
}

// B200 uses tensor memory and pairs of blocks called clusters. With PACK = 1 or 2, several clusters
// cover the same key/value head. The schedule clears all three accumulators and converts their sums to BF16.
// These permutations describe the physical order in which each cluster contributes its fragments.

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
        let query_tile = first_tile + visit;
        let query = query_tiles.load([query_tile, row_head]).reshape([128, 128]);
        let normalizer = normalizer_tiles.load([row_head, query_tile]) * 0.6931472f32;
        let cotangent = cotangent_tiles.load([query_tile, row_head]).reshape([128, 128]);
        let total_cotangent = total_cotangent_tiles.load([row_head, query_tile]);

        // The first of the interleaved rows of a key token is visible to all rows from there on.
        let rows = (iota::<u32>(256) + key_tile * 256u32) * scalar::<u32>(PACK);
        let columns = iota::<u32>(128) + query_tile * 128u32;
        let mask = rows.broadcast([256, 128], [0]) <= columns.broadcast([256, 128], [1]);

        let (query_cotangent, dk, dv) =
            tile_gradients::<DERIVED, _>(query, key, value, normalizer, mask, cotangent, total_cotangent);
        key_sum += dk;
        value_sum += dv;

        query_updates.reduce_sum([row_head * tiles + query_tile, 0u32], query_stripes(query_cotangent));
        visit += 1u32;
    }

    let offset = (group as u32) * scalar::<u32>(keys.shape()[0] / 256) + key_tile;
    key_updates.reduce_sum([offset, 0u32], key_stripes(key_sum));
    value_updates.reduce_sum([offset, 0u32], key_stripes(value_sum));
}

// 5. Choose the tile sizes before tracing. Each definition describes one causal sequence.
// Each of the eight key/value heads serves four of the 32 query heads. Every head has 128 channels.

/// Source of the cotangents in a definition.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum Derivation {
    /// The definition writes every product and cotangent.
    Explicit,

    /// Automatic differentiation of the forward functions.
    Derived,
}

pub(crate) fn forward(workload: &Workload) -> Result<KernelDefinition, Box<dyn Error>> {
    let [q, k, v] = workload.forward_inputs();
    Ok(match workload.product_memory() {
        ProductMemory::TensorMemory => grouped_attention::definition::<128>(&q, &k, &v)?,
        ProductMemory::Registers => grouped_attention::definition::<64>(&q, &k, &v)?,
    })
}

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

fn lower(workload: Workload, derivation: Derivation) -> Result<LoweredPass, Box<dyn Error>> {
    let forward = forward(&workload)?;
    let statistics = statistics(&workload, derivation)?;
    let backward = backward(&workload, derivation)?;
    // Keep the same exponential policy for both gradient choices. Only B200 uses the polynomial.
    Ok(workload.lower(forward.verify()?, statistics.verify()?, backward.verify()?, Exponentials::Polynomial)?)
}

// 6. Compare the actual instructions, before adding comments that point back to Rust source lines.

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

fn first_difference(left: &str, right: &str) -> Option<usize> {
    if left == right {
        return None;
    }
    let common = left.split('\n').zip(right.split('\n')).take_while(|(a, b)| a == b).count();
    Some(common + 1)
}

pub(crate) fn parse_target(name: &str) -> Result<Target, String> {
    [Target::Sm100a, Target::Sm121]
        .into_iter()
        .find(|target| target.name() == name)
        .ok_or_else(|| format!("`TARGET` must be `sm_100a` or `sm_121`, got `{name}`"))
}

// 7. Assemble the programs we just inspected. Keep allocation, graph capture, warm-up and download
// outside the timer. A synchronized host interval includes submission and waiting on the CPU.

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
