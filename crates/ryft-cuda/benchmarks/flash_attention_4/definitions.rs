//! The [single-file tour](super::flash_attention_4) supplies the causal definitions and tile pullbacks.
//! For sequences with padding, the kernels here receive one extra input, the length of this sequence.
//! The PTX schedule applies the definition once per sequence.

// The kernel macro needs a literal for each constant and generates one argument for each array.
#![allow(clippy::approx_constant, clippy::too_many_arguments)]

use std::error::Error;

use ryft::cuda::kernels::ptx::attention::{Mask, Workload};
use ryft::kernels::KernelDefinition;
use ryft::{ArrayType, DataType, kernel};

pub(super) use super::flash_attention_4::Derivation;

use super::flash_attention_4::{
    self, attend, key_stripes, query_stripes, row_gradients, tile_gradients, written_row_gradients,
};

/// Returns the definition of the forward kernel for one sequence.
pub(super) fn forward(workload: &Workload) -> Result<KernelDefinition, Box<dyn Error>> {
    if workload.mask() == Mask::Causal {
        return flash_attention_4::forward(workload);
    }
    let [queries, keys, values] = workload.forward_inputs();
    Ok(padded_attention::definition(&queries, &keys, &values, &length())?)
}

/// Returns the definition of the backward kernel for one sequence.
pub(super) fn backward(workload: &Workload, derivation: Derivation) -> Result<KernelDefinition, Box<dyn Error>> {
    if workload.mask() == Mask::Causal {
        return flash_attention_4::backward(workload, derivation);
    }
    let [queries, keys, values, normalizers, cotangents, sums, query_accumulator] = workload.backward_inputs();
    let key_accumulator = workload.key_value_accumulator_type();

    let build = match (workload.pack_factor(), derivation) {
        (1, Derivation::Explicit) => padded_backward::definition::<1, 0>,
        (1, Derivation::Derived) => padded_backward::definition::<1, 1>,
        (2, Derivation::Explicit) => padded_backward::definition::<2, 0>,
        (2, Derivation::Derived) => padded_backward::definition::<2, 1>,
        (_, Derivation::Explicit) => padded_backward::definition::<4, 0>,
        (_, Derivation::Derived) => padded_backward::definition::<4, 1>,
    };

    Ok(build(
        &queries,
        &keys,
        &values,
        &normalizers,
        &cotangents,
        &sums,
        &query_accumulator,
        &key_accumulator,
        &key_accumulator,
        &length(),
    )?)
}

/// Returns the definition of the row statistics for one sequence.
pub(super) fn statistics(workload: &Workload, derivation: Derivation) -> Result<KernelDefinition, Box<dyn Error>> {
    if workload.mask() == Mask::Causal {
        return flash_attention_4::statistics(workload, derivation);
    }
    let [outputs, cotangents, normalizers] = workload.statistics_inputs();
    let build = match (workload.pack_factor(), derivation) {
        (1, Derivation::Explicit) => padded_statistics::definition::<1, 0>,
        (1, Derivation::Derived) => padded_statistics::definition::<1, 1>,
        (2, Derivation::Explicit) => padded_statistics::definition::<2, 0>,
        (2, Derivation::Derived) => padded_statistics::definition::<2, 1>,
        (_, Derivation::Explicit) => padded_statistics::definition::<4, 0>,
        (_, Derivation::Derived) => padded_statistics::definition::<4, 1>,
    };

    Ok(build(&outputs, &cotangents, &normalizers, &length())?)
}

/// Returns the type of the length of a sequence.
fn length() -> ArrayType {
    ArrayType::new_static(DataType::U32, [])
}

/// Computes the attention of 64 tokens for the four query heads of one key/value head in a sequence with padding.
/// Every row attends to all keys in front of the length. The rows behind it have an output of zero and a log normalizer
/// of negative infinity. A tile without tokens attends to one block, whose results have no effect.
#[kernel(
    grid(head = keys.shape()[1] / 128, tile = queries.shape()[0] / 64),
    requires = queries.shape()[0] % 128 == 0 && keys.shape()[1] % 128 == 0
        && keys.shape()[0] == queries.shape()[0] && keys.shape()[1] * 4 == queries.shape()[1]
        && values.shape()[0] == keys.shape()[0] && values.shape()[1] == keys.shape()[1],
)]
fn padded_attention(
    #[input(data_type = BF16, rank = 2, block = [64, 512], index = [tile, head])] queries: &Array,
    #[input(data_type = BF16, rank = 2)] keys: &Array,
    #[input(data_type = BF16, rank = 2)] values: &Array,
    #[output(
        data_type = F32,
        shape = [queries.shape()[1] / 128, queries.shape()[0]],
        block = [4, 64],
        index = [head, tile],
    )]
    log_normalizers: &mut Array,
    #[output(
        data_type = BF16,
        shape = [queries.shape()[0], queries.shape()[1]],
        block = [64, 512],
        index = [tile, head],
    )]
    outputs: &mut Array,
    #[input(data_type = U32, rank = 0)] length: &Array,
) {
    let query = queries.load().reshape([256, 128]);
    let key_tiles = keys.tiles([128, 128]).pad(0.0);
    let value_tiles = values.tiles([128, 128]).pad(0.0);
    let end = length.load();
    let first_token = (tile as u32) * 64u32;
    let count = select(first_token < end, (end + 127u32) / 128u32, 1u32);
    let last = count - 1u32;

    let mut shift = (-1.0f32 / 0.0f32).broadcast([256, 1], []);
    let mut sums = zeros::<f32>([256, 128]);
    let mut total = zeros::<f32>([256, 1]);
    let mut visit = 0u32;
    #[bound(queries.shape()[0] / 128)]
    while visit < count {
        // The last block of keys comes first. It is the only one with padding.
        let key_tile = last - visit;
        let key = key_tiles.load([key_tile, head]);
        let value = value_tiles.load([key_tile, head]);
        let columns = iota::<u32>(128) + key_tile * 128u32;
        let mask = columns.broadcast([256, 128], [1]) < end.broadcast([256, 128], []);
        let (next_shift, next_sums, next_total) = attend(query, key, value, mask, shift, sums, total);
        shift = next_shift;
        sums = next_sums;
        total = next_total;
        visit += 1u32;
    }

    let tokens = iota::<u32>(64) + first_token;
    let logarithms = (shift + total.log()).reshape([64, 4]).transpose([1, 0]);
    let has_logarithm = tokens.broadcast([4, 64], [1]) < end.broadcast([4, 64], []);
    log_normalizers.store(select(has_logarithm, logarithms, -1.0f32 / 0.0f32));
    let normalized = (sums * (1.0f32 / total)).reshape([64, 512]);
    let has_output = tokens.broadcast([64, 512], [0]) < end.broadcast([64, 512], []);
    outputs.store(select(has_output, normalized, 0.0f32) as bf16);
}

/// Computes the statistics of 128 rows like `row_statistics`, for a sequence with padding. The rows behind the length
/// have an infinite normalizer, so all of their probabilities are zero in the backward pass. The row sums of a tile
/// without tokens are zero, whatever the cotangent of the output contains there.
#[kernel(
    grid(row_head = outputs.shape()[1] / 128 / PACK, tile = outputs.shape()[0] * PACK / 128),
    requires = (PACK == 1 || PACK == 2 || PACK == 4) && DERIVED <= 1
        && outputs.shape()[1] % (128 * PACK) == 0 && outputs.shape()[0] % 128 == 0
        && cotangents.shape()[0] == outputs.shape()[0] && cotangents.shape()[1] == outputs.shape()[1]
        && log_normalizers.shape()[0] == outputs.shape()[1] / 128 && log_normalizers.shape()[1] == outputs.shape()[0],
)]
fn padded_statistics<const PACK: usize, const DERIVED: usize>(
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
    #[input(data_type = U32, rank = 0)] length: &Array,
) {
    let sums = outputs.load().reshape([128, 128]) as f32;
    let cotangent = cotangents.load().reshape([128, 128]);
    #[specialize]
    let total_cotangent = if DERIVED == 1 {
        let totals = full::<f32>([128, 1], 1.0);
        let (sum_cotangent, total_cotangent) = row_gradients(sums, totals, cotangent);
        sum_cotangents.store((sum_cotangent as bf16).reshape([128 / PACK, 128 * PACK]));
        total_cotangent
    } else {
        let (sum_cotangent, total_cotangent) = written_row_gradients(sums, cotangent);
        sum_cotangents.store(sum_cotangent.reshape([128 / PACK, 128 * PACK]));
        total_cotangent
    };

    let end = length.load();
    let first = (tile as u32) * scalar::<u32>(128 / PACK);
    let has_tokens = first.broadcast([1, 128], []) < end.broadcast([1, 128], []);
    total_cotangents.store(select(has_tokens, total_cotangent.reshape([1, 128]), 0.0f32));

    let tokens = iota::<u32>(128 / PACK) + first;
    let is_token = tokens.broadcast([PACK, 128 / PACK], [1]) < end.broadcast([PACK, 128 / PACK], []);
    let logarithms = select(is_token, log_normalizers.load(), 1.0f32 / 0.0f32);
    normalizers.store(logarithms.transpose([1, 0]).reshape([1, 128]) * 1.442695f32);
}

/// Computes the contribution of 256 keys like `packed_backward`, for a sequence with padding. The keys attend to all
/// query rows, and those of the padding have infinite normalizers. A cluster whose keys are all padding adds zeros.
/// The PTX kernel omits it. It also needs a second visit in short sequences, whose rows are all padding then.
#[kernel(
    grid(group = keys.shape()[1] / 128, subgroup = 4 / PACK, tile = keys.shape()[0] / 256),
    requires = (PACK == 1 || PACK == 2 || PACK == 4) && DERIVED <= 1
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
fn padded_backward<const PACK: usize, const DERIVED: usize>(
    #[input(data_type = BF16, rank = 2)] queries: &Array,
    #[input(data_type = BF16, rank = 2, block = [256, 128], index = [tile, group])] keys: &Array,
    #[input(data_type = BF16, rank = 2, block = [256, 128], index = [tile, group])] values: &Array,
    #[input(data_type = F32, rank = 2)] normalizers: &Array,
    #[input(data_type = BF16, rank = 2)] cotangents: &Array,
    #[input(data_type = F32, rank = 2)] total_cotangents: &Array,
    #[inout(data_type = F32, rank = 2)] query_cotangents: &mut Array,
    #[inout(data_type = F32, rank = 2)] key_cotangents: &mut Array,
    #[inout(data_type = F32, rank = 2)] value_cotangents: &mut Array,
    #[input(data_type = U32, rank = 0)] length: &Array,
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

    let row_head = (group as u32) * scalar::<u32>(4 / PACK) + (subgroup as u32);
    let tiles = scalar::<u32>(queries.shape()[0] * PACK / 128);
    let end = length.load();
    let count = ((end * scalar::<u32>(PACK) + 127u32) / 128u32).maximum(2u32);

    let mut key_sum = zeros::<f32>([256, 128]);
    let mut value_sum = zeros::<f32>([256, 128]);
    let mut visit = 0u32;
    #[bound(queries.shape()[0] * PACK / 128)]
    while visit < count {
        let query = query_tiles.load([visit, row_head]).reshape([128, 128]);
        let normalizer = normalizer_tiles.load([row_head, visit]) * 0.6931472f32;
        let cotangent = cotangent_tiles.load([visit, row_head]).reshape([128, 128]);
        let total_cotangent = total_cotangent_tiles.load([row_head, visit]);
        let rows = iota::<u32>(256) + (tile as u32) * 256u32;
        let mask = rows.broadcast([256, 128], [0]) < end.broadcast([256, 128], []);

        let (query_cotangent, dk, dv) =
            tile_gradients::<DERIVED, _>(query, key, value, normalizer, mask, cotangent, total_cotangent);
        key_sum += dk;
        value_sum += dv;

        query_updates.reduce_sum([row_head * tiles + visit, 0u32], query_stripes(query_cotangent));
        visit += 1u32;
    }

    let offset = (group as u32) * scalar::<u32>(keys.shape()[0] / 256) + (tile as u32);
    key_updates.reduce_sum([offset, 0u32], key_stripes(key_sum));
    value_updates.reduce_sum([offset, 0u32], key_stripes(value_sum));
}

#[cfg(test)]
#[allow(dead_code, unused_imports)]
mod tests {
    use ryft::Array;
    use ryft::cuda::kernels::ptx::Target;
    use ryft::cuda::kernels::ptx::attention::Exponentials;

    use crate::tests::widen;

    use super::*;

    /// Returns a workload whose matrix products use registers.
    fn workload(tokens: u32, key_value_heads: u32) -> Workload {
        Workload::for_target(Target::Sm121, tokens, 4 * key_value_heads, key_value_heads, 128).unwrap()
    }

    /// Returns `BF16` values between -1 and 1 that differ for each `seed`.
    fn inputs(shape: [usize; 2], seed: u32) -> Array {
        let mut state = seed.wrapping_mul(0x9e37_79b9) | 1;
        let values = (0..shape[0] * shape[1]).flat_map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let value = (state >> 16) as f32 / 32768.0 - 1.0;
            ((value.to_bits() >> 16) as u16).to_le_bytes()
        });
        Array::new(ArrayType::new_static(DataType::BF16, shape), values.collect::<Vec<_>>()).unwrap()
    }

    /// Checks that no value differs from the expected one by more than its bound and the final rounding to `BF16`.
    /// The bounds hold in the worst case, so the error of the whole array has to be much smaller.
    fn check(name: &str, actual: &Array, expected: &[[f64; 2]]) {
        let actual = widen(actual.storage_bytes());
        assert_eq!(actual.len(), expected.len(), "{name}");
        for (index, (actual, [expected, bound])) in actual.iter().zip(expected).enumerate() {
            let bound = bound + expected.abs() * 2f64.powi(-8) + 1e-6;
            assert!((actual - expected).abs() <= bound, "{name} {index}: {actual} instead of {expected} +- {bound}");
        }

        let difference = actual.iter().zip(expected).map(|(actual, [expected, _])| (actual - expected).powi(2));
        let norm = expected.iter().map(|[expected, _]| expected.powi(2)).sum::<f64>().sqrt();
        let error = difference.sum::<f64>().sqrt() / norm;
        assert!(error < 5e-3, "{name}: the relative error is {error}");
    }

    // The bindings accept the other definitions for products in registers.
    #[test]
    fn test_definitions_registers() {
        for (tokens, heads) in [(64, 1), (192, 2), (512, 8), (2048, 8), (8192, 8), (32768, 8)] {
            let workload = workload(tokens, heads);
            let forward = forward(&workload).unwrap();
            let [explicit, derived] = [Derivation::Explicit, Derivation::Derived].map(|derivation| {
                let statistics = statistics(&workload, derivation).unwrap();
                let backward = backward(&workload, derivation).unwrap();
                workload
                    .lower(
                        forward.verify().unwrap(),
                        statistics.verify().unwrap(),
                        backward.verify().unwrap(),
                        Exponentials::Hardware,
                    )
                    .unwrap()
            });
            for ((stage, explicit), (_, derived)) in explicit.programs().zip(derived.programs()) {
                assert!(explicit.emit(None).unwrap().text() == derived.emit(None).unwrap().text(), "{stage:?}");
            }

            // The two sources of the cotangents are different definitions, although they give the same kernel.
            let keys = [Derivation::Explicit, Derivation::Derived]
                .map(|derivation| backward(&workload, derivation).unwrap().semantic_key().unwrap());
            assert_ne!(keys[0], keys[1]);
        }
    }

    // Runs all definitions for products in registers in the host interpreter and compares the results with `f64`.
    #[test]
    fn test_definitions_registers_values() {
        let (tokens, channels) = (128, 128);
        let workload = workload(tokens as u32, 1);
        let [query, cotangent] = [1, 4].map(|seed| inputs([tokens, 4 * channels], seed));
        let [key, value] = [2, 3].map(|seed| inputs([tokens, channels], seed));
        let zeros = |data_type, shape: [usize; 2]| {
            let size = shape[0] * shape[1] * if data_type == DataType::F32 { 4 } else { 2 };
            Array::new(ArrayType::new_static(data_type, shape), vec![0; size]).unwrap()
        };

        // Each cotangent has a bound for the error of its value next to it. `BF16` rounds the probabilities, the
        // cotangents of the scores and the output that the row sums contain.
        let [q, k, v, d] = [&query, &key, &value, &cotangent].map(|array| widen(array.storage_bytes()));
        let row = |array: &[f64], index: usize| array[index * channels..][..channels].to_vec();
        let mut logarithms = vec![0.0; 4 * tokens];
        let [mut o, mut dq] = [(); 2].map(|()| vec![[0.0; 2]; tokens * 4 * channels]);
        let [mut dk, mut dv] = [(); 2].map(|()| vec![[0.0; 2]; tokens * channels]);
        let rounding = 1.1 * 2f64.powi(-8);
        for (token, head) in (0..tokens).flat_map(|token| (0..4).map(move |head| (token, head))) {
            let index = token * 4 + head;
            let (q, d) = (row(&q, index), row(&d, index));
            let dot = |left: &[f64], right: &[f64]| left.iter().zip(right).map(|(l, r)| l * r).sum::<f64>();
            let scores = (0..=token).map(|key| dot(&q, &row(&k, key))).collect::<Vec<_>>();
            let maximum = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let sum = scores.iter().map(|score| (score - maximum).exp()).sum::<f64>();
            logarithms[head * tokens + token] = maximum + sum.ln();

            let probabilities = scores.iter().map(|score| (score - maximum).exp() / sum).collect::<Vec<_>>();
            for (key, probability) in probabilities.iter().enumerate() {
                for (channel, value) in row(&v, key).into_iter().enumerate() {
                    let [output, bound] = &mut o[index * channels + channel];
                    *output += probability * value;
                    *bound += rounding * (probability * value).abs();
                }
            }

            let output = &o[index * channels..][..channels];
            let row_sum = output.iter().zip(&d).map(|([output, _], d)| output * d).sum::<f64>();
            let row_bound = output.iter().zip(&d).map(|([o, bound], d)| (bound + rounding * o.abs()) * d.abs());
            let row_bound = row_bound.sum::<f64>();
            for (key, probability) in probabilities.iter().enumerate() {
                let score = probability * (dot(&d, &row(&v, key)) - row_sum);
                let score_bound = rounding * score.abs() + probability * row_bound;
                for channel in 0..channels {
                    let (key_value, query_value) = (k[key * channels + channel], q[channel]);
                    for (target, term, bound) in [
                        (&mut dq[index * channels + channel], score * key_value, score_bound * key_value.abs()),
                        (&mut dk[key * channels + channel], score * query_value, score_bound * query_value.abs()),
                        (
                            &mut dv[key * channels + channel],
                            probability * d[channel],
                            rounding * (probability * d[channel]).abs(),
                        ),
                    ] {
                        target[0] += term;
                        target[1] += bound;
                    }
                }
            }
        }

        let run = |definition: KernelDefinition, inputs: Vec<&Array>| {
            definition.interpret(inputs.into_iter().cloned().collect(), 64).unwrap()
        };
        let [log_normalizer, output] = run(forward(&workload).unwrap(), vec![&query, &key, &value]).try_into().unwrap();
        check("output", &output, &o);
        for (actual, expected) in log_normalizer.elements::<f32>().unwrap().iter().zip(&logarithms) {
            assert!((f64::from(*actual) - expected).abs() < 1e-4, "{actual} instead of {expected}");
        }

        for derivation in [Derivation::Explicit, Derivation::Derived] {
            let inputs = vec![&output, &cotangent, &log_normalizer];
            let [seed, normalizer, row_sum] =
                run(statistics(&workload, derivation).unwrap(), inputs).try_into().unwrap();
            assert_eq!(seed.storage_bytes(), cotangent.storage_bytes());

            let accumulator = zeros(DataType::F32, [tokens * 4, channels]);
            let inputs = vec![&query, &key, &value, &normalizer, &seed, &row_sum, &accumulator];
            let [accumulator, key_cotangent, value_cotangent] =
                run(backward(&workload, derivation).unwrap(), inputs).try_into().unwrap();
            check("key cotangent", &key_cotangent, &dk);
            check("value cotangent", &value_cotangent, &dv);

            let inputs = vec![&accumulator, &query];
            let [query_cotangent] = run(workload.query_conversion().unwrap(), inputs).try_into().unwrap();
            check("query cotangent", &query_cotangent, &dq);
        }
    }
}
