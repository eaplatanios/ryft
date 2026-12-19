//! Builds the checkpoint configurations of the `ryft-checkpoints` README and checks each one with a save and a load.
//!
//! Each function holds the lines of one README section, from "Writing Indexed Safetensors" to "Preemption and
//! Restart", and saves the example layer of the README in a temporary directory. Run it with
//! `cargo run -p ryft --no-default-features --features zstd --example checkpoints_configuration`.

use std::error::Error;
use std::path::Path;
use std::sync::Arc;

use ryft::checkpoints::{
    AnySavePolicy, Checkpointer, CheckpointerOptions, Context, FixedIntervalPolicy, HostArrayHandler,
    IndexedSafetensorsFormat, MemoryLimits, ParameterizedHandler, PreemptionCheckpointingPolicy, PreemptionSignal,
    SaveOptions, ZarrFormat,
};
use ryft::{Array, Parameter, Parameterized};

/// A layer with one weight matrix, so that its only parameter has the path `$.weights`.
#[derive(Clone, Debug, PartialEq, Parameterized)]
struct Projection<P: Parameter> {
    weights: P,
}

/// Returns the layer of the README example, with two weights and one bias.
fn example_layer() -> Result<(Array, Array), Box<dyn Error>> {
    Ok((Array::vector(vec![2.0f32, -1.0])?, Array::scalar(0.5f32)?))
}

/// Saves the example layer as indexed safetensors. A layer this small fits in one file next to the index.
fn indexed_safetensors(directory: &Path) -> Result<(), Box<dyn Error>> {
    let format = IndexedSafetensorsFormat::new().with_shard_byte_size(1 << 30);
    let context = Context::new(ParameterizedHandler::new(HostArrayHandler, Arc::new(format)));

    let path = directory.join("indexed");
    let layer = example_layer()?;
    context.save(&path, &layer, &SaveOptions::new())?;
    assert!(path.join("state/model-00001-of-00001.safetensors").is_file());
    assert!(path.join("state/model.safetensors.index.json").is_file());
    assert_eq!(context.load(&path, layer.parameter_types()?)?, layer);
    Ok(())
}

/// Saves a 1,024 × 1,024 matrix in compressed chunks of 128 rows, packed four chunks per storage shard.
fn zarr_layout(directory: &Path) -> Result<(), Box<dyn Error>> {
    let format = ZarrFormat::new()
        .with_chunk_shape("$.weights", [128, 1024])
        .with_shard_shape("$.weights", [512, 1024])
        .with_zstd(3);
    let handler = ParameterizedHandler::new(HostArrayHandler, Arc::new(format));

    // Rows 0 through 511 go to the first storage shard and rows 512 through 1,023 to the second.
    let context = Context::new(handler);
    let path = directory.join("zarr");
    let elements = (0..1024 * 1024).map(|index| index as f32).collect::<Vec<_>>();
    let projection = Projection { weights: Array::matrix(1024, 1024, elements)? };
    context.save(&path, &projection, &SaveOptions::new())?;
    assert!(path.join("state/$.weights/c/0/0").is_file());
    assert!(path.join("state/$.weights/c/1/0").is_file());
    assert_eq!(context.load(&path, projection.parameter_types()?)?, projection);
    Ok(())
}

/// Saves and loads the example layer under shared memory limits. Each call prints one report.
fn limits_and_reports(directory: &Path) -> Result<(), Box<dyn Error>> {
    let limits = MemoryLimits::new()
        .with_read_bytes(128 << 20)
        .with_write_bytes(128 << 20)
        .with_transfer_bytes(64 << 20);
    let context = Context::default().with_memory_limits(limits).with_statistics_reporter(|report| {
        println!(
            "{:?} {:?} took {:?}, blocked the caller for {:?} and reserved up to {} bytes",
            report.operation(),
            report.outcome(),
            report.completion_time(),
            report.blocking_time(),
            report.peak_reserved_bytes(),
        );
    });

    let path = directory.join("limited");
    let layer = example_layer()?;
    context.save(&path, &layer, &SaveOptions::new())?;
    assert_eq!(context.load(&path, layer.parameter_types()?)?, layer);
    Ok(())
}

/// Offers two steps between multiples of 100. Only the step after the preemption notice is saved.
fn preemption(directory: &Path) -> Result<(), Box<dyn Error>> {
    let signal = PreemptionSignal::new();
    let policy = AnySavePolicy::default().with(FixedIntervalPolicy::new(100)?).with(PreemptionCheckpointingPolicy);
    let options = CheckpointerOptions::new().with_save_decision_policy(policy).with_preemption_signal(signal.clone());

    let mut checkpointer = Checkpointer::new(directory.join("preemption"), Context::default(), options)?;
    let layer = example_layer()?;
    assert!(!checkpointer.save(7, &layer, &SaveOptions::new())?);

    // A scheduler calls `notify` when the job is about to stop.
    signal.notify();
    assert!(checkpointer.save(8, &layer, &SaveOptions::new())?);
    checkpointer.close()?;
    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    let directory = tempfile::tempdir()?;
    indexed_safetensors(directory.path())?;
    zarr_layout(directory.path())?;
    limits_and_reports(directory.path())?;
    preemption(directory.path())?;
    Ok(())
}
