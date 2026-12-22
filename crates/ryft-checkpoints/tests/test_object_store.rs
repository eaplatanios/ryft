//! Measures publication, full restore and partial restore on an object store. The live benchmark requires an explicit
//! destination and a provider feature. See `USAGE.md` for the commands and transfer costs.

#![cfg(all(feature = "object-store", feature = "safetensors"))]

use std::env;
use std::error::Error;
use std::sync::Arc;
use std::sync::mpsc::channel;

use object_store::memory::InMemory;
use object_store::{ObjectStoreScheme, parse_url_opts};
use pretty_assertions::assert_eq;

use ryft_checkpoints::{
    ArrayFormat, CheckpointError, CheckpointOperation, CheckpointOutcome, CheckpointStatistics, Context,
    HostArrayHandler, IndexedSafetensorsFormat, ParameterizedHandler, ParameterizedOptions, SafetensorsFormat,
    SaveOptions,
};
use ryft_core::{Array, FileSystemPath, MemoryLimits, ObjectStoreFileSystem, Parameterized};

#[cfg(feature = "zarr")]
use ryft_checkpoints::ZarrFormat;

/// Size of one array in the live benchmark. The 16 MiB write budget gives streamed objects 8 MiB parts, so a single
/// file needs a multipart upload while each indexed shard fits in one request.
const ARRAY_BYTES: usize = 4 * 1024 * 1024;

/// Opens a cloud destination with an explicit key prefix using the provider's environment settings.
fn live_store(destination: &str) -> Result<ObjectStoreFileSystem, Box<dyn Error>> {
    let url = destination.parse()?;
    let (scheme, path) = ObjectStoreScheme::parse(&url)?;
    let prefix = match scheme {
        ObjectStoreScheme::AmazonS3 => "AWS_",
        ObjectStoreScheme::GoogleCloudStorage => "GOOGLE_",
        ObjectStoreScheme::MicrosoftAzure => "AZURE_",
        _ => return Err("expected an S3, GCS or Azure benchmark destination".into()),
    };
    if path.is_root()
        || url.query().is_some()
        || url.fragment().is_some()
        || !url.username().is_empty()
        || url.password().is_some()
    {
        return Err("expected a benchmark prefix without credentials, query or fragment".into());
    }

    let options = env::vars_os().filter_map(|(key, value)| {
        let key = key.into_string().ok()?;
        if key.starts_with(prefix) { Some((key, value.into_string().ok()?)) } else { None }
    });

    let (store, path) = parse_url_opts(&url, options)?;

    Ok(ObjectStoreFileSystem::new(store.into())?.with_prefix(path.as_ref())?)
}

/// Measures a single round trip under a fresh child of the benchmark prefix. Cleanup runs even if a save or restore
/// returns an error. Result comparisons and cleanup are outside the reported operation times.
fn round_trip(
    root: &FileSystemPath,
    format: Arc<dyn ArrayFormat>,
    state: &Vec<Array>,
) -> Result<[CheckpointStatistics; 3], CheckpointError> {
    if root.exists()? {
        return Err(CheckpointError::ExistingCheckpoint { path: root.to_string() });
    }

    let (sender, reports) = channel();
    let handler = ParameterizedHandler::new(HostArrayHandler, format);
    let context = Context::new(handler)
        .with_memory_limits(MemoryLimits::new().with_write_bytes(16 * 1024 * 1024))
        .with_statistics_reporter(move |report| sender.send(report).unwrap());
    let path = root.join("step");

    let result = (|| {
        context.save(&path, state, &SaveOptions::default())?;
        let types = state.parameter_types()?;
        let full = context.load(&path, types.clone())?;

        let handler = context.handler().clone().with_options(ParameterizedOptions::new().with_partial_load(true));
        let partial = context.with_handler(handler).load(&path, types[..1].to_vec())?;
        Ok::<_, CheckpointError>((full, partial))
    })();

    // A failed save can already have removed every object. Preserve both errors if the store also rejects cleanup.
    let cleanup = root.exists().and_then(|exists| if exists { root.remove() } else { Ok(()) });
    let (full, partial) = match (result, cleanup) {
        (Ok(arrays), Ok(())) => arrays,
        (Err(source), Err(recovery)) => {
            return Err(CheckpointError::Recovery { source: Box::new(source), recovery: Box::new(recovery.into()) });
        }
        (Err(error), _) => return Err(error),
        (_, Err(error)) => return Err(error.into()),
    };
    assert!(full == *state, "full restore changed the saved arrays");
    assert!(partial == state[..1], "partial restore changed the first array");
    Ok(std::array::from_fn(|_| reports.try_recv().unwrap()))
}

/// Compares the same four parameters in every enabled format. The first round warms the client and is discarded.
fn benchmark(store: ObjectStoreFileSystem, array_bytes: usize, samples: usize) -> Result<(), Box<dyn Error>> {
    let state = (1u8..=4)
        .map(|byte| Array::vector((0..array_bytes).map(|i| (i as u8).wrapping_add(byte)).collect()))
        .collect::<Result<Vec<_>, _>>()?;
    let formats: Vec<Arc<dyn ArrayFormat>> = vec![
        Arc::new(SafetensorsFormat),
        Arc::new(IndexedSafetensorsFormat::new().with_shard_byte_size(array_bytes as u64)),
        #[cfg(feature = "zarr")]
        Arc::new(ZarrFormat::new().with_chunk_byte_size(Some(array_bytes as u64))),
    ];

    let store = Arc::new(store);
    for sample in 0..=samples {
        for format in &formats {
            // Give each sample its own random prefix so cleanup stays local to this run.
            let temporary = tempfile::Builder::new().prefix("ryft-benchmark-").rand_bytes(16).tempdir()?;
            let root = FileSystemPath::new(store.clone(), temporary.path().file_name().unwrap());
            let reports = round_trip(&root, format.clone(), &state)?;
            if sample == 0 {
                continue;
            }

            for (operation, report) in ["save", "load", "partial"].into_iter().zip(reports) {
                let payload = if operation == "partial" { array_bytes } else { array_bytes * state.len() };
                let seconds = report.completion_time().as_secs_f64();
                println!(
                    "format={} sample={sample} operation={operation} ms={:.3} publication_ms={:.3} payload_mib_s={:.2} \
                     reads={} writes={} bytes_read={} bytes_written={} peak_reserved_bytes={}",
                    format.name(),
                    seconds * 1000.0,
                    report.publication_time().as_secs_f64() * 1000.0,
                    payload as f64 / (1024.0 * 1024.0) / seconds,
                    report.read_requests(),
                    report.write_requests(),
                    report.bytes_read(),
                    report.bytes_written(),
                    report.peak_reserved_bytes(),
                );
            }
        }
    }

    Ok(())
}

#[test]
fn test_live_store_rejects_invalid_destinations() {
    for destination in ["memory:///checkpoints", "file:///tmp/bench"] {
        assert_eq!(
            live_store(destination).unwrap_err().to_string(),
            "expected an S3, GCS or Azure benchmark destination"
        );
    }

    for destination in [
        "s3://bucket",
        "gs://bucket/",
        "az://container",
        "s3://bucket/run?query",
        "gs://bucket/run#fragment",
        "s3://user@bucket/run",
        "s3://bucket/../",
    ] {
        assert_eq!(
            live_store(destination).unwrap_err().to_string(),
            "expected a benchmark prefix without credentials, query or fragment"
        );
    }
}

#[test]
fn test_round_trip() {
    let store = ObjectStoreFileSystem::new(Arc::new(InMemory::new())).unwrap();
    let root = FileSystemPath::new(Arc::new(store), "run");
    let state = vec![Array::vector(vec![1u8; 4096]).unwrap(), Array::vector(vec![2u8; 4096]).unwrap()];
    let [save, full, partial] = round_trip(&root, Arc::new(SafetensorsFormat), &state).unwrap();

    assert_eq!(save.operation(), CheckpointOperation::Save);
    assert_eq!(full.operation(), CheckpointOperation::Load);
    assert_eq!(partial.operation(), CheckpointOperation::Load);
    for report in [&save, &full, &partial] {
        assert_eq!(report.outcome(), CheckpointOutcome::Completed);
    }

    assert!(save.bytes_written() > 8192);
    assert!(save.publication_time() <= save.completion_time());
    assert_eq!(save.read_requests(), 0);
    assert_eq!(full.write_requests(), 0);
    assert_eq!(partial.write_requests(), 0);
    assert_eq!(full.bytes_read(), partial.bytes_read() + 4096);
    assert_eq!(full.read_requests(), partial.read_requests() + 1);
    assert!(!root.exists().unwrap());
}

#[test]
fn test_round_trip_cleanup() {
    let store = ObjectStoreFileSystem::new(Arc::new(InMemory::new())).unwrap();
    let root = FileSystemPath::new(Arc::new(store), "run");
    let state = vec![Array::scalar(7u8).unwrap()];
    let invalid = IndexedSafetensorsFormat::new().with_shard_byte_size(0);
    assert_eq!(
        round_trip(&root, Arc::new(invalid), &state),
        Err(CheckpointError::InvalidArgument { message: "shard byte size must be positive".to_string() }),
    );
    assert!(!root.exists().unwrap());

    root.join("existing").write(b"keep").unwrap();
    assert_eq!(
        round_trip(&root, Arc::new(SafetensorsFormat), &state),
        Err(CheckpointError::ExistingCheckpoint { path: root.to_string() })
    );
    assert_eq!(root.join("existing").read().unwrap(), b"keep");
}

#[test]
fn test_benchmark() {
    let store = ObjectStoreFileSystem::new(Arc::new(InMemory::new())).unwrap().with_prefix("bench").unwrap();
    let root = FileSystemPath::new(Arc::new(store.clone()), "");
    root.join("existing").write(b"keep").unwrap();
    benchmark(store, 4096, 2).unwrap();
    assert_eq!(root.list().unwrap(), ["existing"]);
}

#[test]
#[ignore = "writes and removes temporary checkpoints under RYFT_OBJECT_STORE_URL"]
fn test_benchmark_live() -> Result<(), Box<dyn Error>> {
    let store = live_store(&env::var("RYFT_OBJECT_STORE_URL")?)?;
    benchmark(store, ARRAY_BYTES, 3)
}
