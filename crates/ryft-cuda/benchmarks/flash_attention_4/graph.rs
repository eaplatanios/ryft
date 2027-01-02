//! Tests of the complete pass using the portable definitions of this benchmark.

use std::array::from_fn;
use std::error::Error;

use ryft::cuda::kernels::ptx::attention::{
    Array, CHANNELS, Exponentials, HEADS_PER_GROUP, Kernel, Kernels, Mask, Workload,
};
use ryft::cuda::kernels::ptx::{self, Assembler, Device, Target};
use ryft::kernels::KernelCompilationError;

use super::benchmark::{borrow_inputs, synthetic};
use super::compiler::Formulas;
use super::definitions::{self, Derivation};
use super::tests::widen;

/// Inputs of the complete pass besides the lengths.
const INPUTS: [Array; 4] = [Array::Query, Array::Key, Array::Value, Array::OutputCotangent];

/// Results of the complete pass besides the log normalizers.
const OUTPUTS: [Array; 4] = [Array::Output, Array::QueryCotangent, Array::KeyCotangent, Array::ValueCotangent];

/// Formulas to test.
const FORMULAS: [&str; 2] = ["handwritten", "derived"];

/// Computes [`OUTPUTS`] in `f64`. The inputs have the order of [`INPUTS`], and `lengths` contains the number of
/// tokens of each sequence. Everything that belongs to padding is zero.
fn attention(workload: &Workload, lengths: &[u32], inputs: &[Vec<f64>; 4]) -> [Vec<f64>; 4] {
    let [queries, keys, values, cotangents] = inputs;
    let (channels, heads) = (CHANNELS as usize, workload.query_heads() as usize);
    let key_value_heads = workload.key_value_heads() as usize;
    let mut results = [queries, queries, keys, values].map(|array| vec![0.0; array.len()]);
    let dot = |left: &[f64], right: &[f64]| left.iter().zip(right).map(|(left, right)| left * right).sum::<f64>();
    let add = |target: &mut [f64], factor: f64, source: &[f64]| {
        target.iter_mut().zip(source).for_each(|(target, source)| *target += factor * source);
    };

    for (sequence, length) in lengths.iter().enumerate() {
        let first = sequence * workload.tokens() as usize;
        for (token, head) in (0..*length as usize).flat_map(|token| (0..heads).map(move |head| (token, head))) {
            let row = ((first + token) * heads + head) * channels;
            let row = row..row + channels;
            let (query, cotangent) = (&queries[row.clone()], &cotangents[row.clone()]);
            let keys_end = match workload.mask() {
                Mask::Causal => token + 1,
                Mask::Lengths { .. } => *length as usize,
            };
            let visible = (0..keys_end).map(|key| {
                let start = ((first + key) * key_value_heads + head / HEADS_PER_GROUP as usize) * channels;
                start..start + channels
            });
            let visible = visible.collect::<Vec<_>>();
            let scores = visible.iter().map(|key| dot(query, &keys[key.clone()])).collect::<Vec<_>>();
            let maximum = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let sum = scores.iter().map(|score| (score - maximum).exp()).sum::<f64>();
            let probabilities = scores.iter().map(|score| (score - maximum).exp() / sum).collect::<Vec<_>>();

            for (key, probability) in visible.iter().zip(&probabilities) {
                add(&mut results[0][row.clone()], *probability, &values[key.clone()]);
            }
            let row_sum = dot(&results[0][row.clone()], cotangent);
            for (key, probability) in visible.iter().zip(&probabilities) {
                let score_cotangent = probability * (dot(cotangent, &values[key.clone()]) - row_sum);
                add(&mut results[1][row.clone()], score_cotangent, &keys[key.clone()]);
                add(&mut results[2][key.clone()], score_cotangent, query);
                add(&mut results[3][key.clone()], *probability, cotangent);
            }
        }
    }
    results
}

/// Runs the complete pass once on new arrays and returns their contents in the order of [`Array::ALL`]. An array
/// that no kernel uses is empty. Checks that no kernel changes an input or writes behind an array.
fn run(device: &Device, kernels: &Kernels, inputs: &[(Array, Vec<u8>)]) -> Vec<Vec<u8>> {
    // SAFETY: These tests use trusted assembler output and have exclusive use of the device.
    unsafe { kernels.run_checked(device, &borrow_inputs(inputs)).unwrap() }
}

/// Checks the passes for sequences with the given lengths with all formulas and pack factors. The values of tokens
/// are compared with [`attention`] for each sequence on its own, and those of padding bit by bit.
fn check_lengths(device: &Device, workload: Workload, lengths: &[u32]) {
    let workload = workload.with_lengths(lengths.len() as u32).unwrap();
    let tokens = workload.tokens() as usize;

    // Fills the padding of an input with `padding`, or with its negative for every third value.
    let fill = |array: Array, padding: f32| {
        let mut bytes = synthetic(workload.size_bytes(array) / 2, array as u32);
        let token_bytes = 2 * (workload.shape(array)[1] * CHANNELS) as usize;
        for (token, values) in bytes.chunks_mut(token_bytes).enumerate() {
            if token % tokens >= lengths[token / tokens] as usize {
                for (index, value) in values.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                    let padding = if index % 3 == 0 { -padding } else { padding };
                    *value = ((padding.to_bits() >> 16) as u16).to_le_bytes();
                }
            }
        }
        (array, bytes)
    };
    let inputs = |padding| {
        let length_bytes = lengths.iter().flat_map(|length| length.to_le_bytes()).collect();
        INPUTS
            .into_iter()
            .map(|array| fill(array, padding))
            .chain([(Array::Length, length_bytes)])
            .collect()
    };
    let inputs: [Vec<_>; 2] = [0.0, 1e18].map(inputs);
    let values = from_fn(|index| widen(&inputs[0][index].1));
    let expected = attention(&workload, lengths, &values);

    for (pack_factor, formulas) in
        [1, 2, 4].into_iter().flat_map(|pack_factor| FORMULAS.map(|formulas| (pack_factor, formulas)))
    {
        let workload = workload.with_pack_factor(pack_factor).unwrap();
        let kernels = formulas
            .parse::<Formulas>()
            .unwrap()
            .lower(workload)
            .unwrap()
            .assemble(&Assembler::from_env())
            .unwrap();
        for (_, image) in kernels.images() {
            assert_eq!((image.usage().spill_store_bytes(), image.usage().spill_load_bytes()), (0, 0));
        }

        let [contents, padded] = inputs.each_ref().map(|inputs| run(device, &kernels, inputs));
        for (array, expected) in OUTPUTS.into_iter().zip(&expected) {
            let actual = widen(&contents[array as usize]);
            let token_values = (workload.shape(array)[1] * CHANNELS) as usize;
            for (sequence, length) in lengths.iter().enumerate() {
                let context = format!("{array:?} of sequence {sequence} for {workload:?} with {formulas} formulas");
                let start = sequence * tokens * token_values;
                let end = start + *length as usize * token_values;
                assert!(actual[end..start + tokens * token_values].iter().all(|value| *value == 0.0), "{context}");

                // The cotangents of the queries and keys are zero for a single token, but the rounded output leaves
                // small values.
                let difference = actual[start..end].iter().zip(&expected[start..end]);
                let difference = difference.map(|(actual, expected)| (actual - expected).powi(2)).sum::<f64>();
                let magnitude = expected[start..end].iter().map(|expected| expected.powi(2)).sum::<f64>();
                let bound = 0.01 * magnitude.sqrt() + 1e-3 * ((end - start) as f64).sqrt();
                let difference = difference.sqrt();
                assert!(difference <= bound, "{difference} is more than {bound} in {context}");
            }
        }

        let floats = |array| contents[array as usize].as_chunks::<4>().0.iter().map(|bytes| f32::from_le_bytes(*bytes));
        for (index, normalizer) in floats(Array::LogNormalizer).enumerate() {
            let sequence = index / tokens / workload.query_heads() as usize;
            let is_padding = index % tokens >= lengths[sequence] as usize;
            assert_eq!(normalizer == f32::NEG_INFINITY, is_padding, "log normalizer {index} for {workload:?}");
        }
        for (index, normalizer) in floats(Array::RowNormalizer).enumerate() {
            let sequence = index / (workload.rows() * workload.row_heads()) as usize;
            let token = index % workload.rows() as usize / pack_factor as usize;
            let is_padding = token >= lengths[sequence] as usize;
            assert_eq!(normalizer == f32::INFINITY, is_padding, "row normalizer {index} for {workload:?}");
        }

        // The accumulators depend on the order of the additions if more than two clusters add to the same value.
        let mut arrays = vec![Array::Output, Array::LogNormalizer, Array::RowNormalizer];
        if tokens <= 512 {
            arrays.push(Array::QueryCotangent);
            if pack_factor >= 2 {
                arrays.extend([Array::KeyCotangent, Array::ValueCotangent]);
            }
        }
        for array in arrays {
            let [contents, padded] = [&contents, &padded].map(|contents| &contents[array as usize]);
            assert!(contents == padded, "padding changes {array:?} for {workload:?} with {formulas} formulas");
        }
    }
}

#[test]
fn test_workload_lower() {
    let spark = Workload::for_target(Target::Sm121, 2048, 32, 8, 128).unwrap();
    let b200 = Workload::for_target(Target::Sm100a, 512, 8, 2, 128).unwrap();
    for workload in [spark, b200, b200.with_pack_factor(1).unwrap(), b200.with_lengths(2).unwrap()] {
        let sequence = workload.single_sequence();
        let forward = definitions::forward(&sequence).unwrap();
        let statistics = definitions::statistics(&sequence, Derivation::Derived).unwrap();
        let backward = definitions::backward(&sequence, Derivation::Derived).unwrap();
        let pass = workload
            .lower(
                forward.verify().unwrap(),
                statistics.verify().unwrap(),
                backward.verify().unwrap(),
                Exponentials::Polynomial,
            )
            .unwrap();

        assert_eq!(pass.workload(), workload);
        let stages = pass.programs().map(|(kernel, _)| kernel).collect::<Vec<_>>();
        assert_eq!(stages, Kernel::all(&workload));
        let explicit =
            Formulas::Definitions { derivation: Derivation::Explicit, exponentials: Exponentials::Polynomial };
        let reference = explicit.lower(workload).unwrap();
        for ((kernel, program), (other, expected)) in pass.programs().zip(reference.programs()) {
            assert_eq!(kernel, other);
            assert_eq!(program.target(), workload.target());
            assert_eq!(program.resources(), expected.resources());
            let actual = program.emit(None).unwrap();
            let expected = expected.emit(None).unwrap();
            assert!(actual.text() == expected.text(), "{kernel:?} differs for {workload:?}");
        }
    }
}

#[test]
fn test_workload_lower_incompatible_definitions() {
    let workload = Workload::for_target(Target::Sm100a, 512, 8, 2, 128).unwrap();
    let forward = definitions::forward(&workload).unwrap();
    let statistics = definitions::statistics(&workload, Derivation::Derived).unwrap();
    let backward = definitions::backward(&workload, Derivation::Derived).unwrap();
    let [f, s, b] = [&forward, &statistics, &backward].map(|definition| definition.verify().unwrap());

    // Each argument is a valid definition on its own. Substituting one into a different stage must fail there.
    for ([forward, statistics, backward], stage, grid) in [
        ([s, s, b], Kernel::Forward, "the extents [2, 4, 2]"),
        ([f, b, b], Kernel::Preprocess, "the extents [4, 8]"),
        ([f, s, f], Kernel::Backward, "the extents [2, 2, 2]"),
    ] {
        let error = workload.lower(forward, statistics, backward, Exponentials::Polynomial).err().unwrap();
        assert_eq!(error.kernel(), stage);
        assert_eq!(error.target(), Target::Sm100a);
        assert!(
            matches!(
                error.source().unwrap().downcast_ref::<KernelCompilationError<ptx::Error>>(),
                Some(KernelCompilationError::Unsupported { operation: "grid", capability, .. }) if capability == grid
            ),
            "{error}"
        );
    }
}

#[test]
#[ignore = "requires a B200 GPU and `ptxas`"]
fn test_kernels_capture_on_device() {
    let device = Device::new().unwrap();
    for (pack_factor, formulas) in [(1, "handwritten"), (2, "handwritten"), (1, "derived"), (2, "derived+exact")] {
        let workload = Workload::for_target(Target::Sm100a, 512, 8, 2, CHANNELS)
            .unwrap()
            .with_pack_factor(pack_factor)
            .unwrap();
        check_graph(&device, workload, formulas);
    }
}

#[test]
#[ignore = "requires a DGX Spark and `ptxas`"]
fn test_kernels_capture_registers_on_device() {
    let device = Device::new().unwrap();
    for formulas in ["handwritten", "derived"] {
        for (tokens, heads) in [(64, 1), (192, 2), (512, 2), (768, 8), (1024, 1), (128, 64)] {
            let workload = Workload::for_target(Target::Sm121, tokens, 4 * heads, heads, CHANNELS).unwrap();
            check_graph(&device, workload, formulas);
        }
    }
}

/// Runs the complete pass and compares its results with attention in `f64`.
fn check_graph(device: &Device, workload: Workload, formulas: &str) {
    let kernels = formulas
        .parse::<Formulas>()
        .unwrap()
        .lower(workload)
        .unwrap()
        .assemble(&Assembler::from_env())
        .unwrap();
    for (kernel, image) in kernels.images() {
        assert_eq!((image.usage().spill_store_bytes(), image.usage().spill_load_bytes()), (0, 0), "{kernel:?}");
    }

    let inputs = INPUTS.map(|array| (array, synthetic(workload.size_bytes(array) / 2, array as u32)));
    let contents = run(device, &kernels, &inputs);
    let expected = attention(&workload, &[workload.tokens()], &inputs.map(|(_, bytes)| widen(&bytes)));
    for (array, expected) in OUTPUTS.into_iter().zip(expected) {
        let actual = widen(&contents[array as usize]);
        let difference = actual.iter().zip(&expected).map(|(actual, expected)| (actual - expected).powi(2));
        let magnitude = expected.iter().map(|expected| expected.powi(2)).sum::<f64>();
        let error = (difference.sum::<f64>() / magnitude).sqrt();
        assert!(error < 0.01, "`{array:?}` has a relative error of {error} with {formulas} formulas for {workload:?}",);
    }
}

// Run the ignored device tests after each change of a schedule. The host tests only cover its formulas, coordinates
// and barriers. They miss most mistakes in what the warps load, multiply and add.
#[test]
#[ignore = "requires a B200 GPU and `ptxas`"]
fn test_kernels_capture_on_device_with_lengths() {
    // The lengths surround the ends of a stage, of a tile of queries, of a block of keys and of a cluster.
    let lengths = [0, 1, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257, 511, 512];
    let device = Device::new().unwrap();
    let workload = |tokens, key_value_heads| {
        Workload::for_target(Target::Sm100a, tokens, HEADS_PER_GROUP * key_value_heads, key_value_heads, CHANNELS)
            .unwrap()
    };
    check_lengths(&device, workload(512, 1), &lengths);
    check_lengths(&device, workload(512, 2), &lengths.iter().rev().copied().collect::<Vec<_>>());
    check_lengths(&device, workload(512, 4), &[512; 3]);
    check_lengths(&device, workload(256, 1), &[0, 1, 256]);
    check_lengths(&device, workload(256, 1), &[0]);

    // Blocks alternate between the many tiles of one sequence and those of short ones.
    check_lengths(&device, workload(2048, 1), &[2048, 5, 700, 64, 0, 130, 1, 1025]);
}
