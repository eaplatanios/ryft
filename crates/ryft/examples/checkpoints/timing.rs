//! Measure how long a caller waits to submit a background save or load and how long the whole operation takes.
//!
//! Run this command from the workspace root.
//!
//! ```sh
//! cargo run --release -p ryft --no-default-features --features zarr --example checkpoints_timing -- 3
//! ```
//!
//! The optional count sets the number of repetitions per workload and defaults to one. Each repetition saves to a fresh
//! temporary directory and immediately verifies every restored array. Reads can benefit from the file system cache.
//! Append `--statistics` to print the operation reports to standard error. Collect those separately because printing
//! the reports can affect the timings.
//!
//! To compare Zarr storage layouts on the same synthetic weights and two optimizer slots, append `--layouts`. Each
//! matrix has eight chunks of 128 rows each. The sharded layout packs four chunks into each storage object. Enable
//! `zstd` to repeat the comparison with Zstandard level 3. Use `--statistics` to compare write requests, bytes and
//! peak reservations against the same 12 MiB payload.
//!
//! ```sh
//! cargo run --release -p ryft --no-default-features --features zstd --example checkpoints_timing -- 3 --layouts
//! ```
//!
//! Each CSV row reports the time until the asynchronous call returns and the time from the same start until the worker
//! joins. Throughput counts only the array payload. Use the same storage device and build profile when comparing runs.

use std::env;
use std::error::Error;
use std::num::NonZeroUsize;
use std::sync::Arc;
use std::time::Instant;

use ryft::checkpoints::{
    ArrayFormat, Context, HostArrayHandler, ParameterizedHandler, SafetensorsFormat, SaveOptions, ZarrFormat,
};
use ryft::{Array, Typed};

/// Compares 10,000 tiny arrays with one 64 MiB array, or compares Zarr layouts on the same matrices.
fn main() -> Result<(), Box<dyn Error>> {
    let mut arguments = env::args().skip(1).peekable();
    let repetitions = arguments
        .next_if(|argument| !argument.starts_with('-'))
        .map(|value| value.parse::<NonZeroUsize>())
        .transpose()?
        .map_or(1, NonZeroUsize::get);

    let mut statistics = false;
    let mut layouts = false;
    for argument in arguments {
        match argument.as_str() {
            "--statistics" => statistics = true,
            "--layouts" => layouts = true,
            _ => return Err(format!("unknown option `{argument}`").into()),
        }
    }

    println!("format,arrays,elements_per_array,run,operation,caller_us,completion_us,payload_mib_per_second");
    if layouts {
        // Use dense weights and the first two moments after one update with a sparse gradient.
        let weights = (0..1024 * 1024).map(|index| (index as f32).sin()).collect();
        let gradient = (0..1024 * 1024).map(|index| if index % 4 == 0 { (index as f32).cos() } else { 0.0 });
        let state = [
            Array::matrix(1024, 1024, weights)?,
            Array::matrix(1024, 1024, gradient.clone().map(|value| 0.1 * value).collect())?,
            Array::matrix(1024, 1024, gradient.map(|value| 0.001 * value * value).collect())?,
        ];

        // The paths name the elements of the vector passed to `save_async`.
        let mut chunks = ZarrFormat::new();
        for index in 0..state.len() {
            chunks = chunks.with_chunk_shape(format!("$[{index}]"), [128, 1024]);
        }

        let mut shards = chunks.clone();
        for index in 0..state.len() {
            shards = shards.with_shard_shape(format!("$[{index}]"), [512, 1024]);
        }

        for (name, format) in [
            ("zarr-chunks", chunks.clone()),
            ("zarr-shards", shards.clone()),
            #[cfg(feature = "zstd")]
            ("zarr-chunks-zstd", chunks.with_zstd(3)),
            #[cfg(feature = "zstd")]
            ("zarr-shards-zstd", shards.with_zstd(3)),
        ] {
            measure(name, Arc::new(format), &state, repetitions, statistics)?;
        }
    } else {
        let formats: [Arc<dyn ArrayFormat>; 2] = [Arc::new(SafetensorsFormat), Arc::new(ZarrFormat::new())];
        for format in formats {
            for (count, elements) in [(10_000, 1), (1, 16 * 1024 * 1024)] {
                let state = (1..=count)
                    .map(|index| Array::vector(vec![index as f32; elements]))
                    .collect::<Result<Vec<_>, _>>()?;
                measure(format.name(), format.clone(), &state, repetitions, statistics)?;
            }
        }
    }

    Ok(())
}

/// Times a round trip of equally shaped `F32` arrays. Both timings exclude setup and verification.
fn measure(
    name: &str,
    format: Arc<dyn ArrayFormat>,
    state: &[Array],
    repetitions: usize,
    statistics: bool,
) -> Result<(), Box<dyn Error>> {
    let mut context = Context::new(ParameterizedHandler::new(HostArrayHandler, format));
    if statistics {
        context = context.with_statistics_reporter(|report| eprintln!("{report:?}"));
    }

    let count = state.len();
    let array_type = state[0].r#type().into_owned();
    let elements = Array::element_count(&array_type)?;
    let payload = (count * elements * size_of::<f32>()) as f64 / (1024.0 * 1024.0);

    for run in 1..=repetitions {
        let directory = tempfile::tempdir()?;
        let path = directory.path().join("checkpoint");
        let snapshot = state.to_vec();
        let structure = vec![array_type.clone(); count];

        let start = Instant::now();
        let mut save = context.save_async(&path, snapshot, SaveOptions::new())?;
        let save_caller = start.elapsed();
        save.result(None)?;
        let save_total = start.elapsed();

        let start = Instant::now();
        let mut load = context.load_async(&path, structure)?;
        let load_caller = start.elapsed();
        let restored = load.result(None)?;
        let load_total = start.elapsed();
        assert!(restored == state, "restored arrays differ from the saved state");

        let timings = [("save", save_caller, save_total), ("load", load_caller, load_total)];
        for (operation, caller, total) in timings {
            println!(
                "{},{},{},{},{},{},{},{:.2}",
                name,
                count,
                elements,
                run,
                operation,
                caller.as_micros(),
                total.as_micros(),
                payload / total.as_secs_f64(),
            );
        }
    }

    Ok(())
}
