//! Measure how long a caller waits to submit a background save or load and how long the whole operation takes.
//!
//! Run this command from the workspace root.
//!
//! ```sh
//! cargo run --release -p ryft --no-default-features --features zarr --example checkpoints_timing -- 3
//! ```
//!
//! The first argument sets the number of repetitions per workload and defaults to one. Each repetition saves to a
//! fresh temporary directory and immediately verifies every restored array. Reads can benefit from the file system
//! cache. Append `--statistics` after the count to print the operation reports to standard error. Collect those
//! separately because printing the reports can affect the timings.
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
use ryft::{Array, ArrayType, DataType};

/// Compares the overhead of storing 10,000 small arrays with the transfer cost of one 64 MiB array.
fn main() -> Result<(), Box<dyn Error>> {
    println!("format,arrays,elements_per_array,run,operation,caller_us,completion_us,payload_mib_per_second");

    let repetitions = env::args()
        .nth(1)
        .map(|value| value.parse::<NonZeroUsize>())
        .transpose()?
        .map_or(1, NonZeroUsize::get);
    let statistics = env::args().nth(2).as_deref() == Some("--statistics");
    let formats: [Arc<dyn ArrayFormat>; 2] = [Arc::new(SafetensorsFormat), Arc::new(ZarrFormat::new())];

    for format in formats {
        let mut context = Context::new(ParameterizedHandler::new(HostArrayHandler, format));
        if statistics {
            context = context.with_statistics_reporter(|report| eprintln!("{report:?}"));
        }

        for (count, elements) in [(10_000, 1), (1, 16 * 1024 * 1024)] {
            let state = (1..=count)
                .map(|index| Array::vector(vec![index as f32; elements]))
                .collect::<Result<Vec<_>, _>>()?;
            let payload = (count * elements * size_of::<f32>()) as f64 / (1024.0 * 1024.0);

            for run in 1..=repetitions {
                let directory = tempfile::tempdir()?;
                let path = directory.path().join("checkpoint");
                let snapshot = state.clone();
                let structure = vec![ArrayType::new_static(DataType::F32, [elements]); count];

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
                        context.handler().format().name(),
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
        }
    }

    Ok(())
}
