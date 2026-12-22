//! Verifies recovery after losing one of two independent object stores. See `USAGE.md` for the live two-host run.

#![cfg(all(feature = "object-store", feature = "safetensors"))]

use std::error::Error;
use std::sync::Arc;
use std::sync::mpsc::channel;
use std::thread;
use std::time::Duration;

#[cfg(feature = "xla")]
use std::env;

use object_store::memory::InMemory;
use pretty_assertions::assert_eq;

#[cfg(feature = "xla")]
use object_store::{ObjectStoreScheme, parse_url_opts};

use ryft_checkpoints::{
    CheckpointError, CheckpointStatistics, Checkpointables, CheckpointerOptions, Context, FixedIntervalPolicy,
    JsonHandler, LocalProcessBarrier, MultiTierCheckpointer, MultiprocessingOptions, ProcessBarrier, SaveOptions,
    SaveOutcome, SnapshotOptions, StatefulCheckpointable, StatefulHandler,
};
use ryft_core::{Array, FileSystemError, FileSystemPath, MemoryLimits, ObjectStoreFileSystem, Typed};

#[cfg(feature = "xla")]
use ryft_checkpoints::XlaProcessBarrier;
#[cfg(feature = "xla")]
use ryft_xla::{DistributedRuntime, Platform};

/// Time allowed for replication or a single exchange between hosts.
const TIMEOUT: Duration = Duration::from_secs(90);

/// Position of one participant in its input stream.
struct Cursor(u8);

impl StatefulCheckpointable for Cursor {
    fn save(&self, directory: &FileSystemPath) -> Result<(), CheckpointError> {
        Ok(directory.join("offset").write(&[self.0])?)
    }

    fn load(&mut self, directory: &FileSystemPath) -> Result<(), CheckpointError> {
        let bytes = directory.join("offset").read()?;
        let [offset] = bytes.as_slice() else {
            return Err(CheckpointError::InvalidArgument { message: "expected a one-byte cursor".to_string() });
        };
        self.0 = *offset;
        Ok(())
    }
}

/// Creates an independent store with the same key prefix as its peers.
fn memory_store() -> FileSystemPath {
    let filesystem = ObjectStoreFileSystem::new(Arc::new(InMemory::new())).unwrap();
    FileSystemPath::new(Arc::new(filesystem), "bench")
}

/// Opens the same bucket and prefix on two S3 servers. Explicit endpoints take precedence over the environment.
#[cfg(feature = "xla")]
fn live_stores(destination: &str, endpoints: [&str; 2]) -> Result<[FileSystemPath; 2], Box<dyn Error>> {
    let url = destination.parse()?;
    let (scheme, prefix) = ObjectStoreScheme::parse(&url)?;
    if !matches!(scheme, ObjectStoreScheme::AmazonS3)
        || url.scheme() != "s3"
        || prefix.is_root()
        || url.port().is_some()
        || !url.username().is_empty()
        || url.password().is_some()
        || url.query().is_some()
        || url.fragment().is_some()
    {
        return Err("expected s3://bucket/prefix without credentials, query or fragment".into());
    }

    let bucket = url.host_str().ok_or("expected an S3 bucket")?;
    let endpoints = [url.join(endpoints[0])?, url.join(endpoints[1])?];
    for endpoint in &endpoints {
        if !matches!(endpoint.scheme(), "http" | "https")
            || endpoint.host_str().is_none()
            || endpoint.path() != "/"
            || !endpoint.username().is_empty()
            || endpoint.password().is_some()
            || endpoint.query().is_some()
            || endpoint.fragment().is_some()
        {
            return Err("expected an HTTP or HTTPS origin without credentials".into());
        }
    }
    if endpoints[0] == endpoints[1] {
        return Err("expected two distinct snapshot endpoints".into());
    }

    let [first, second] = endpoints.map(|endpoint| -> Result<_, Box<dyn Error>> {
        let options = env::vars_os().filter_map(|(key, value)| {
            let key = key.into_string().ok()?;
            if key.starts_with("AWS_") { Some((key, value.into_string().ok()?)) } else { None }
        });
        let options = options.chain([("AWS_ENDPOINT_URL_S3".to_string(), endpoint.origin().ascii_serialization())]);
        let (store, _) = parse_url_opts(&url, options)?;
        let filesystem = ObjectStoreFileSystem::new(store.into())?
            .with_storage_id(format!("{endpoint}{bucket}"))
            .with_prefix(prefix.as_ref())?;
        Ok(FileSystemPath::new(Arc::new(filesystem), "replication"))
    });
    Ok([first?, second?])
}

/// Saves a local-only step, replaces the staging store with an empty one and restores from the surviving peer.
fn round_trip(
    processes: &MultiprocessingOptions,
    roots: &[FileSystemPath; 2],
    sample: usize,
    bytes: usize,
) -> Result<[CheckpointStatistics; 3], Box<dyn Error>> {
    let (sender, reports) = channel();
    let context = Context::default()
        .with_multiprocessing_options(processes.clone())
        .with_memory_limits(MemoryLimits::new().with_write_bytes(16 << 20))
        .with_statistics_reporter(move |report| sender.send(report).unwrap());
    let peer = roots[1].join("peer");
    let open = |staging| {
        let nodes = [("a", staging), ("b", peer.clone())];
        let snapshots = SnapshotOptions::new(format!("sample-{sample}"), nodes, 128 << 20).with_timeout(TIMEOUT);
        let options = CheckpointerOptions::new().with_save_decision_policy(FixedIntervalPolicy::new(2)?);
        MultiTierCheckpointer::new(roots[1].join("durable"), context.clone(), options, snapshots)
    };

    let mut writer = open(roots[0].join("staging"))?;
    let model = Array::vector(vec![sample as u8 + 1; bytes])?;
    let json = JsonHandler::default();
    let handler = StatefulHandler::per_process(processes);
    let offset = 20 + processes.process_index() as u8;
    let cursor = Cursor(offset);
    let entries = Checkpointables::new()
        .with("model", context.handler(), &model)
        .with("step", &json, &1)
        .with("loader", &handler, &cursor);
    let outcome = writer.save_checkpointables(1, &entries, &SaveOptions::new())?;
    writer.close()?;
    if outcome != SaveOutcome::Local {
        return Err(format!("expected a replicated local step, got {outcome:?}").into());
    }
    let save = reports.try_recv()?;

    let mut reader = open(memory_store())?;
    let selected = reader.recover()?.ok_or("missing replica")?;
    if selected.step() != 1 || !selected.path().path().starts_with(peer.path()) {
        return Err("expected step 1 on the surviving peer".into());
    }
    let recover = reports.try_recv()?;
    let mut cursor = Cursor(0);
    let requests = (
        ("model", context.handler(), model.r#type().into_owned()),
        ("step", &json, ()),
        ("loader", &handler, &mut cursor),
    );
    let (restored, step, ()) = context.load_checkpointables(selected.path(), requests)?;
    reader.close()?;
    if restored != model || step != serde_json::json!(1) || cursor.0 != offset {
        return Err("restored model, step or per-process cursor differs".into());
    }
    Ok([save, recover, reports.try_recv()?])
}

/// Records each newly claimed directory for cleanup, even when the next server rejects a write.
fn prepare(
    stores: &[FileSystemPath; 2],
    directory: &str,
    owned: &mut Vec<FileSystemPath>,
) -> Result<(), Box<dyn Error>> {
    println!("directory={directory}");
    for (node, store) in stores.iter().enumerate() {
        let root = store.join(directory);
        if root.exists()? {
            return Err("snapshot endpoints share a store or the benchmark directory exists".into());
        }
        let claim = root.join("claim");
        claim.filesystem().compare_and_swap(claim.path(), None, &[node as u8])?;
        owned.push(root);
        let duplicate = claim.filesystem().compare_and_swap(claim.path(), None, b"duplicate");
        match duplicate {
            Err(FileSystemError::Conflict { .. }) => (),
            Err(error) => return Err(error.into()),
            Ok(()) => return Err("snapshot endpoint overwrote a conditional write".into()),
        }
    }
    Ok(())
}

/// Runs one warmup and the requested number of samples. Both participants must see the primary's markers in order.
fn benchmark(
    index: usize,
    barrier: Arc<dyn ProcessBarrier>,
    stores: [FileSystemPath; 2],
    bytes: usize,
    samples: usize,
) -> Result<(), Box<dyn Error>> {
    let processes = MultiprocessingOptions::new(index, 2)?
        .with_barrier(barrier.clone())
        .with_barrier_timeout(Some(TIMEOUT));
    let exchange = |key, value: &[u8]| barrier.exchange(key, &processes, value, Some(TIMEOUT));
    let temporary = tempfile::Builder::new().prefix("ryft-replication-").rand_bytes(16).tempdir()?;
    let name = temporary.path().file_name().unwrap().to_str().unwrap();
    let mut owned = Vec::new();
    let setup = if processes.is_primary() { prepare(&stores, name, &mut owned) } else { Ok(()) };
    let names = exchange("directory", if setup.is_ok() { name.as_bytes() } else { &[] })?;
    let result = setup.and_then(|()| {
        let directory = str::from_utf8(&names[0])?;
        if directory.is_empty() {
            return Err("primary could not prepare the snapshot stores".into());
        }
        let roots = stores.map(|store| store.join(directory));
        let matched = roots.iter().enumerate().all(|(node, root)| root.join("claim").read() == Ok(vec![node as u8]));
        if exchange("stores", &[matched as u8])?.iter().any(|vote| vote != &[1]) {
            return Err("participants must see the same two stores in the same order".into());
        }

        for sample in 0..=samples {
            let result = round_trip(&processes, &roots, sample, bytes);
            let completed = exchange("sample", &[result.is_ok() as u8])?;
            let reports = result?;
            if completed.iter().any(|vote| vote != &[1]) {
                return Err("peer failed the replication benchmark".into());
            }
            if sample == 0 {
                continue;
            }
            for (phase, report) in ["replicate", "recover", "restore"].into_iter().zip(reports) {
                let seconds = report.completion_time().as_secs_f64();
                println!(
                    "process={index} sample={sample} phase={phase} ms={:.3} barrier_ms={:.3} payload_mib_s={:.2} \
                     reads={} writes={} bytes_read={} bytes_written={} peak_reserved_bytes={}",
                    seconds * 1000.0,
                    report.barrier_time().as_secs_f64() * 1000.0,
                    bytes as f64 / (1024.0 * 1024.0) / seconds,
                    report.read_requests(),
                    report.write_requests(),
                    report.bytes_read(),
                    report.bytes_written(),
                    report.peak_reserved_bytes(),
                );
            }
        }
        Ok(())
    });

    // A lost connection can leave readers using the replicas. Only clean up after both processes have stopped.
    exchange("finished", &[])?;
    let mut cleanup = Ok(());
    for root in owned {
        cleanup = cleanup.and(root.remove());
    }
    cleanup?;
    result
}

#[test]
fn test_replication() {
    let stores = [memory_store(), memory_store()];
    for store in &stores {
        store.join("existing").write(b"keep").unwrap();
    }
    let barrier = Arc::new(LocalProcessBarrier::new(2));
    thread::scope(|scope| {
        for index in 0..2 {
            let barrier = barrier.clone();
            let stores = stores.clone();
            // The Safetensors header pushes this file over the 8 MiB multipart threshold.
            scope.spawn(move || benchmark(index, barrier, stores, 8 << 20, 1).unwrap());
        }
    });
    for store in &stores {
        assert_eq!(store.join("existing").read().unwrap(), b"keep");
        assert_eq!(store.list().unwrap(), ["existing"]);
    }
}

#[test]
fn test_replication_rejects_aliased_and_reversed_stores() {
    let a = memory_store();
    let b = memory_store();
    let mismatch = "participants must see the same two stores in the same order";
    for (stores, primary_error, peer_error) in [
        (
            [a.clone(), a.clone()],
            "snapshot endpoints share a store or the benchmark directory exists",
            "primary could not prepare the snapshot stores",
        ),
        ([a.clone(), b.clone()], mismatch, mismatch),
    ] {
        let barrier = Arc::new(LocalProcessBarrier::new(2));
        thread::scope(|scope| {
            let peer = [b.clone(), a.clone()];
            let other = barrier.clone();
            let result = scope.spawn(move || benchmark(1, other, peer, 32, 0).unwrap_err().to_string());
            let error = benchmark(0, barrier, stores, 32, 0).unwrap_err().to_string();
            assert_eq!(error, primary_error);
            assert_eq!(result.join().unwrap(), peer_error);
        });
        assert!(!a.exists().unwrap());
        assert!(!b.exists().unwrap());
    }
}

#[test]
fn test_recover_corrupt_replicas() {
    let a = memory_store().join("a");
    let b = memory_store().join("b");
    let durable = memory_store();
    let context = Context::new(JsonHandler::default());
    let snapshots = SnapshotOptions::new("run", [("a", a.clone()), ("b", b.clone())], 1 << 20);
    let options = CheckpointerOptions::new().with_save_decision_policy(FixedIntervalPolicy::new(2).unwrap());
    let mut writer = MultiTierCheckpointer::new(&durable, context.clone(), options, snapshots).unwrap();
    assert_eq!(writer.save(2, &serde_json::json!(2), &SaveOptions::new()), Ok(SaveOutcome::Promoting));
    writer.wait().unwrap();
    assert_eq!(writer.save(3, &serde_json::json!(3), &SaveOptions::new()), Ok(SaveOutcome::Local));

    // Keep the file length unchanged so only content verification can detect each bad copy.
    for root in [a, b] {
        let step = writer.recover().unwrap().unwrap();
        assert_eq!(step.step(), 3);
        assert_eq!(context.load(step.path(), ()), Ok(serde_json::json!(3)));
        assert!(step.path().path().starts_with(root.path()));
        step.path().join("state/metadata").write(b"4").unwrap();
    }
    let step = writer.recover().unwrap().unwrap();
    assert_eq!(step.step(), 2);
    assert_eq!(step.path().path(), durable.join("run/2").path());
    assert_eq!(context.load(step.path(), ()), Ok(serde_json::json!(2)));
    writer.close().unwrap();
}

#[cfg(feature = "xla")]
#[test]
fn test_live_stores_rejects_invalid_destinations() {
    let endpoints = ["https://a", "https://b"];
    for destination in ["s3://bucket", "s3://user@bucket/run", "s3://bucket/run?key", "memory:///bench"] {
        assert_eq!(
            live_stores(destination, endpoints).unwrap_err().to_string(),
            "expected s3://bucket/prefix without credentials, query or fragment"
        );
    }
    assert_eq!(
        live_stores("s3://bucket/run", ["https://a", "https://a/"]).unwrap_err().to_string(),
        "expected two distinct snapshot endpoints"
    );
    for endpoint in ["https://user@b", "https://b/path", "file:///tmp"] {
        assert_eq!(
            live_stores("s3://bucket/run", ["https://a", endpoint]).unwrap_err().to_string(),
            "expected an HTTP or HTTPS origin without credentials"
        );
    }
}

#[cfg(feature = "xla")]
#[test]
#[ignore = "writes and removes snapshots on two S3 servers and requires a second process"]
fn test_benchmark_live() -> Result<(), Box<dyn Error>> {
    let stores = live_stores(
        &env::var("RYFT_OBJECT_STORE_URL")?,
        [&env::var("RYFT_SNAPSHOT_ENDPOINT_0")?, &env::var("RYFT_SNAPSHOT_ENDPOINT_1")?],
    )?;
    let address = env::var("RYFT_COORDINATOR")?;
    let index = env::var("RYFT_PROCESS_INDEX")?.parse()?;
    let runtime = DistributedRuntime::initialize(&Platform::Cpu.plugin()?, &address, 2, index)?;
    let barrier = Arc::new(XlaProcessBarrier::new(runtime.clone()));
    let result = benchmark(index, barrier, stores, 16 << 20, 3);
    runtime.shutdown()?;
    result
}
