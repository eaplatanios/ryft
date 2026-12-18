//! Checks the text decoder of a downloaded Inkling 2 Mini or Small release. Pass the directory that contains
//! `config.json`, `hf_quant_config.json`, `model.safetensors.index.json` and all indexed shards.
//!
//! The example verifies the pinned file sizes and SHA-256 digests, reads the index and checks that the decoder
//! arrays match the release. Use `--skip-digest` to skip hashing the large shards. Both modes read one expert or
//! a block of rows at a time, drop the slice after collecting its statistics and print one JSON object.
//!
//! By default the example decodes the master parameters, checks for non-finite values and encodes the first and
//! last expert of each projection again to compare against the original bytes. Use `--round-trip-experts` to
//! change the number of experts at each end or `--quantized` to keep the packed inference representation and
//! report its size, excluding backend padding and temporary buffers.
//!
//! ```sh
//! cargo run --release -p ryft --no-default-features --features checkpoints --example models_inkling_2_import -- \
//!   "$release"
//! cargo run --release -p ryft --no-default-features --features checkpoints --example models_inkling_2_import -- \
//!   "$release" --quantized
//! ```

use std::error::Error;
use std::fs;
use std::ops::Range;
use std::path::PathBuf;
use std::time::Instant;

use serde_json::json;

use ryft::checkpoints::codecs::{encode_mxfp8, encode_nvfp4};
use ryft::checkpoints::{
    ArrayCheckpoint, ArraySpecification, CheckpointError, FileRecord, IndexedSafetensorsCheckpoint, Nvfp4OuterScale,
    Nvfp4ScaleSelection,
};
use ryft::{DataType, Parameterized, Typed};
use ryft_models::inkling::{
    INKLING_2_MINI_ARRAY_COUNT, INKLING_2_SMALL_ARRAY_COUNT, INKLING_2_SMALL_MXFP8_ARRAY_COUNT,
    inkling_2_mini_manifest, inkling_2_small_manifest, inkling_2_small_mxfp8_manifest,
};
use ryft_models::{Inkling2Configuration, Inkling2Importer};

// TODO(eaplatanios): Review this module.

/// Statistics of the imported leaves.
#[derive(Default)]
struct Statistics {
    /// Number of imported leaves.
    leaves: usize,

    /// Number of imported scalar parameters.
    parameters: u64,

    /// Number of imported scalar parameters of expert projections.
    expert_parameters: u64,

    /// Number of imported values that are not finite.
    non_finite: u64,

    /// Largest magnitude of the imported values.
    largest_magnitude: f32,

    /// Number of experts whose imported values were encoded again and compared with the stored bytes.
    round_trip_experts: usize,

    /// Names of the arrays for which an encoded expert differed from the stored bytes.
    round_trip_mismatches: Vec<String>,
}

/// Encodes the imported values of expert `expert` of the packed projection `name` again and returns whether the
/// result equals the stored element and scale bytes.
fn round_trips<C: ArrayCheckpoint>(
    checkpoint: &C,
    name: &str,
    expert: usize,
    values: &[f32],
) -> Result<bool, Box<dyn Error>> {
    let stored_elements = checkpoint.read_leading(name, expert..expert + 1)?;
    let stored_scales = checkpoint.read_leading(&format!("{name}_scale"), expert..expert + 1)?;
    let (elements, scales) = match stored_elements.r#type().data_type() {
        DataType::U8 => {
            let amax = checkpoint.read_leading(&format!("{name}_amax"), expert..expert + 1)?.elements::<f32>()?[0];
            let denominator = checkpoint.read(&format!("{name}_outer_scale_denominator"))?.elements::<f32>()?[0];
            let outer_scale = Nvfp4OuterScale::for_weights(amax, denominator)?;
            encode_nvfp4(values, outer_scale, Nvfp4ScaleSelection::Six)?
        }
        _ => encode_mxfp8(values)?,
    };
    Ok(elements == stored_elements.storage_bytes() && scales == stored_scales.storage_bytes())
}

/// Returns blocks of at most 32 MiB of decoded weights, except when one row or expert is larger. Each expert
/// is a separate block so that it can be round-tripped independently.
fn slices(parameter: &ArraySpecification) -> impl Iterator<Item = Range<usize>> {
    let shape = parameter.r#type().static_dimensions().unwrap();
    let rows = shape[0];
    let step = if parameter.name().contains(".mlp.experts.") {
        1
    } else {
        (8 * 1024 * 1024 / shape[1..].iter().product::<usize>()).max(1)
    };
    (0..rows).step_by(step).map(move |start| start..rows.min(start + step))
}

/// Runs the checks that the command line arguments describe.
fn main() -> Result<(), Box<dyn Error>> {
    let (mut directory, mut skip_digest, mut quantized, mut round_trip_experts) = (None, false, false, None);
    let mut arguments = std::env::args().skip(1);
    while let Some(argument) = arguments.next() {
        match argument.as_str() {
            "--skip-digest" => skip_digest = true,
            "--quantized" => quantized = true,
            "--round-trip-experts" => {
                round_trip_experts =
                    Some(arguments.next().ok_or("option `--round-trip-experts` needs a value")?.parse::<usize>()?);
            }
            _ if directory.is_none() => directory = Some(PathBuf::from(argument)),
            _ => return Err(format!("unexpected argument `{argument}`").into()),
        }
    }
    if quantized && round_trip_experts.is_some() {
        return Err("option `--round-trip-experts` requires decoded weights".into());
    }
    let directory = directory.ok_or(
        "usage: models_inkling_2_import <release> [--skip-digest] [--quantized | --round-trip-experts <count>]",
    )?;
    let configuration = Inkling2Configuration::from_json(&fs::read_to_string(directory.join("config.json"))?)?
        .with_quantization_manifest(&fs::read_to_string(directory.join("hf_quant_config.json"))?)?;
    let (mut manifest, count) = if configuration == Inkling2Configuration::inkling_2_mini() {
        (inkling_2_mini_manifest(), INKLING_2_MINI_ARRAY_COUNT)
    } else if configuration == Inkling2Configuration::inkling_2_small() {
        (inkling_2_small_manifest(), INKLING_2_SMALL_ARRAY_COUNT)
    } else if configuration == Inkling2Configuration::inkling_2_small().with_nvfp4_layer_count(0) {
        (inkling_2_small_mxfp8_manifest(), INKLING_2_SMALL_MXFP8_ARRAY_COUNT)
    } else {
        return Err("the directory does not describe Inkling 2 Mini or Small".into());
    };

    let start = Instant::now();
    if skip_digest {
        let files = manifest
            .files()
            .iter()
            .map(|file| {
                if file.path().ends_with(".safetensors") {
                    FileRecord::new(file.path(), file.byte_count())
                } else {
                    file.clone()
                }
            })
            .collect();
        manifest = manifest.with_files(files);
    }
    for file in manifest.files() {
        let path = file.path();
        if matches!(path, "config.json" | "hf_quant_config.json" | "model.safetensors.index.json")
            || path.ends_with(".safetensors")
        {
            manifest.validate_file(path, directory.join(path))?;
        }
    }
    let digest_seconds = start.elapsed().as_secs_f64();
    eprintln!("checkpoint files match the manifest ({digest_seconds:.1} s)");

    let checkpoint = IndexedSafetensorsCheckpoint::open(directory.join("model.safetensors.index.json"))?;
    if checkpoint.arrays().len() != count {
        return Err(
            format!("the checkpoint holds {} arrays but the release holds {count}", checkpoint.arrays().len()).into()
        );
    }
    let importer = Inkling2Importer::new(configuration);
    let start = Instant::now();
    if quantized {
        let sizes = importer.import_quantized_slices(&checkpoint, |_, parameter, read| {
            let mut bytes = 0;
            for range in slices(parameter) {
                bytes += read(range)?.storage_bytes().len();
            }
            Ok(bytes)
        })?;
        let report = json!({
            "repository": manifest.repository(),
            "revision": manifest.revision(),
            "digest_checked": !skip_digest,
            "digest_seconds": digest_seconds,
            "arrays": checkpoint.arrays().len(),
            "leaves": sizes.parameters().count(),
            "weight_bytes": sizes.parameters().sum::<usize>(),
            "import_seconds": start.elapsed().as_secs_f64(),
        });
        println!("{report}");
        return Ok(());
    }

    let round_trip_experts = round_trip_experts.unwrap_or(1);
    let mut statistics = Statistics::default();
    let sums = importer.import_slices(&checkpoint, |_, parameter, read| {
        let name = parameter.name();
        let packed = checkpoint.array(&format!("{name}_scale")).is_some();
        let rows = parameter.r#type().static_dimensions().unwrap()[0];
        let mut squares = 0.0f64;
        for range in slices(parameter) {
            let expert = range.start;
            let slice = read(range)?;
            let (values, _) = slice.storage_bytes().as_chunks::<4>();
            for &bytes in values {
                let value = f32::from_ne_bytes(bytes);
                if !value.is_finite() {
                    statistics.non_finite += 1;
                }
                statistics.largest_magnitude = statistics.largest_magnitude.max(value.abs());
                squares += f64::from(value) * f64::from(value);
            }
            statistics.parameters += values.len() as u64;
            if packed {
                statistics.expert_parameters += values.len() as u64;
                if expert < round_trip_experts || expert >= rows.saturating_sub(round_trip_experts) {
                    let matches = round_trips(&checkpoint, name, expert, &slice.elements::<f32>()?)
                        .map_err(|error| CheckpointError::Import { message: error.to_string() })?;
                    statistics.round_trip_experts += 1;
                    if !matches {
                        statistics.round_trip_mismatches.push(format!("{name}[{expert}]"));
                    }
                }
            }
        }
        statistics.leaves += 1;
        if statistics.leaves.is_multiple_of(50) {
            eprintln!("imported {} leaves ({:.0} s)", statistics.leaves, start.elapsed().as_secs_f64());
        }
        Ok(squares)
    })?;
    let import_seconds = start.elapsed().as_secs_f64();

    println!(
        "{}",
        json!({
            "repository": manifest.repository(),
            "revision": manifest.revision(),
            "digest_checked": !skip_digest,
            "digest_seconds": digest_seconds,
            "arrays": checkpoint.arrays().len(),
            "leaves": statistics.leaves,
            "parameters": statistics.parameters,
            "expert_parameters": statistics.expert_parameters,
            "non_finite_values": statistics.non_finite,
            "largest_magnitude": statistics.largest_magnitude,
            "parameter_norm": sums.parameters().sum::<f64>().sqrt(),
            "round_trip_experts": statistics.round_trip_experts,
            "round_trip_mismatches": statistics.round_trip_mismatches,
            "import_seconds": import_seconds,
        }),
    );
    if statistics.non_finite > 0 || !statistics.round_trip_mismatches.is_empty() {
        return Err("the imported parameters failed a check".into());
    }
    Ok(())
}
