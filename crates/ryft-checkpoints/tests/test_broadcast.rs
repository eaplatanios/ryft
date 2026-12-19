//! Checks single-reader restore through the public API. The GPU test runs alone in each process because the PJRT
//! profiler captures all GPU work in the process. See `USAGE.md` for the two-host launch.

#![cfg(all(feature = "xla", feature = "safetensors"))]

use std::collections::HashMap;
use std::net::TcpListener;
use std::path::Path;
use std::sync::Arc;
use std::sync::mpsc::channel;
use std::time::Duration;
use std::{env, thread};

use pretty_assertions::assert_eq;

use ryft_checkpoints::{
    Context, MultiprocessingOptions, ParameterizedHandler, ProcessBarrier, SafetensorsFormat, SaveOptions,
    XlaArrayHandler, XlaProcessBarrier,
};
use ryft_core::{Array as HostArray, DeviceMesh, LogicalMesh, MeshAxis, MeshAxisType, Typed};
use ryft_pjrt::protos::{
    ProfileDeviceType, ProfileOptions, XEvent, XEventMetadata, XLine, XPlane, XSpace, XStat, XStatMetadata, XStatValue,
};
use ryft_pjrt::{ClientOptions, CpuClientOptions};
use ryft_xla::{DistributedRuntime, Platform, Session};

/// One full upload chunk. The payload includes a shorter final chunk.
const CHUNK_BYTES: usize = 256 * 1024;

/// Total GPU activity for one copy direction during one capture. Concurrent copies can overlap in time.
#[derive(Debug, Default, PartialEq, Eq)]
struct CopyTotals {
    /// Number of copy events on GPU streams.
    count: usize,

    /// Sum of the copy sizes reported by the device profiler.
    bytes: u64,

    /// Sum of event durations in picoseconds.
    duration_ps: i64,
}

/// Counts device events only. CUDA and ROCm put the byte count in the `size` field of `memcpy_details`, which
/// [`XSpace`] can store directly or intern in the plane's statistics table.
fn transfers(trace: &XSpace) -> Result<(CopyTotals, CopyTotals), &'static str> {
    if !trace.errors.is_empty() || !trace.warnings.is_empty() {
        return Err("the GPU profiler reported errors or warnings");
    }

    let mut activity = false;
    let mut uploads = CopyTotals::default();
    let mut downloads = CopyTotals::default();
    for plane in trace.planes.iter().filter(|plane| plane.name.starts_with("/device:GPU:")) {
        for event in plane.lines.iter().flat_map(|line| &line.events) {
            activity = true;
            let metadata = plane.event_metadata.get(&event.metadata_id).ok_or("missing GPU event metadata")?;
            let copies = match metadata.name.as_str() {
                "MemcpyH2D" => &mut uploads,
                "MemcpyD2H" => &mut downloads,
                "MemcpyD2D" | "MemcpyP2P" => continue,
                name if name.starts_with("Memcpy") => return Err("unknown GPU copy direction"),
                _ => continue,
            };

            let details = event.stats.iter().find(|stat| {
                plane.stat_metadata.get(&stat.metadata_id).is_some_and(|metadata| metadata.name == "memcpy_details")
            });
            let details = match details.and_then(|stat| stat.value.as_ref()) {
                Some(XStatValue::StrValue(text)) => text,
                Some(XStatValue::RefValue(id)) => {
                    &plane.stat_metadata.get(&(*id as i64)).ok_or("missing copy details")?.name
                }
                _ => return Err("missing copy details"),
            };
            let bytes = details
                .split_ascii_whitespace()
                .find_map(|field| field.strip_prefix("size:"))
                .and_then(|size| size.parse::<u64>().ok())
                .ok_or("missing or invalid copy size")?;
            copies.count += 1;
            copies.bytes += bytes;
            copies.duration_ps += event.duration_ps;
        }
    }

    if !activity {
        return Err("no GPU activity observed");
    }

    Ok((uploads, downloads))
}

/// Captures one restore through device completion. The independent load includes a deliberate download to establish
/// that the profiler observes both directions. Verification of the collective happens after capture.
fn profile_load(
    context: &Context<ParameterizedHandler<XlaArrayHandler>>,
    path: &Path,
    value: &HostArray,
    platform: Platform,
    collective: bool,
) {
    let handler = context.handler().parameter_handler();
    let client = handler.session().client();
    let profiler = (platform != Platform::Cpu).then(|| {
        handler.session().clear_device_memory_statistics().unwrap();
        let options = ProfileOptions {
            version: 1,
            device_type: ProfileDeviceType::Gpu as i32,
            device_tracing_level: 1,
            raise_error_on_start_failure: true,
            ..Default::default()
        };
        client.profiler(&options).unwrap()
    });
    if let Some(profiler) = &profiler {
        profiler.start().unwrap();
    }

    let r#type = value.r#type().into_owned();
    let result =
        if collective { context.load_and_broadcast(path, r#type) } else { context.load(path, r#type) }.unwrap();
    result.block_until_ready().unwrap();
    let shard = result.addressable_shards().next().unwrap();

    let expected = value.storage_bytes();
    let control = (!collective).then(|| shard.copy_to_host_bytes().unwrap());
    if let Some(profiler) = profiler {
        profiler.stop().unwrap();
        let trace = profiler.results().unwrap();
        let (uploads, downloads) = transfers(&trace)
            .unwrap_or_else(|message| panic!("{message} (errors {:?}, warnings {:?})", trace.errors, trace.warnings));
        let index = shard.device().process_index();
        let reader = result.mesh().devices()[0].process_index();

        println!("process={index} reader={reader} collective={collective} uploads={uploads:?} downloads={downloads:?}");
        for (device, statistics) in handler.session().device_memory_statistics().unwrap() {
            if let Some(statistics) = statistics {
                println!(
                    "device={device} bytes_in_use={} peak_bytes_in_use={:?}",
                    statistics.bytes_in_use, statistics.peak_bytes_in_use
                );
            }
        }

        if collective && reader != index {
            assert_eq!(uploads, CopyTotals::default());
        } else {
            assert_eq!(uploads.bytes, expected.len() as u64);
        }

        if collective {
            assert_eq!(downloads, CopyTotals::default());
        } else {
            assert_eq!(downloads.bytes, expected.len() as u64);
        }
    }

    assert_eq!(result.mesh(), handler.mesh());
    assert_eq!(shard.device().process_index(), context.multiprocessing_options().process_index());
    let actual = control.unwrap_or_else(|| shard.copy_to_host_bytes().unwrap());
    assert_eq!(actual.len(), expected.len());
    if let Some(index) = actual.iter().zip(expected).position(|(actual, expected)| actual != expected) {
        panic!("incorrect byte at offset {index} on `{platform}`: got {}, expected {}", actual[index], expected[index]);
    }
}

/// Creates a GPU trace with two upload chunks and one download. Device copy sizes can refer to shared metadata.
fn transfer_trace() -> XSpace {
    let upload = XEvent {
        metadata_id: 1,
        duration_ps: 50,
        stats: vec![XStat { metadata_id: 3, value: Some(XStatValue::RefValue(4)) }],
        ..Default::default()
    };
    let download = XEvent {
        metadata_id: 2,
        duration_ps: 20,
        stats: vec![XStat {
            metadata_id: 3,
            value: Some(XStatValue::StrValue("kind:Unknown size:8 dest:0 async:1".to_string())),
        }],
        ..Default::default()
    };
    let plane = XPlane {
        name: "/device:GPU:0".to_string(),
        lines: vec![XLine { events: vec![upload.clone(), upload, download], ..Default::default() }],
        event_metadata: HashMap::from([
            (1, XEventMetadata { name: "MemcpyH2D".to_string(), ..Default::default() }),
            (2, XEventMetadata { name: "MemcpyD2H".to_string(), ..Default::default() }),
        ]),
        stat_metadata: HashMap::from([
            (3, XStatMetadata { name: "memcpy_details".to_string(), ..Default::default() }),
            (
                4,
                XStatMetadata {
                    name: "kind_src:Pinned kind_dst:Device size:4 dest:0 async:1".to_string(),
                    ..Default::default()
                },
            ),
        ]),
        ..Default::default()
    };

    XSpace { planes: vec![plane], ..Default::default() }
}

/// Runs one participant. The coordinator publishes a temporary checkpoint under the shared directory. Both hosts read
/// it independently and then take turns reading it on behalf of the other host.
fn run_participant(platform: Platform, address: &str, index: usize, directory: &Path) {
    let runtime = DistributedRuntime::initialize(&platform.plugin().unwrap(), address, 2, index).unwrap();
    let barrier = Arc::new(XlaProcessBarrier::new(runtime.clone()));
    let timeout = Some(Duration::from_secs(90));
    let processes = MultiprocessingOptions::new(index, 2)
        .unwrap()
        .with_barrier(barrier.clone())
        .with_barrier_timeout(timeout);

    let mut builder = Session::builder().platform(platform).distributed_runtime(runtime.clone());
    if platform == Platform::Cpu {
        builder = builder
            .client_options(ClientOptions::CPU(CpuClientOptions { device_count: Some(1), ..Default::default() }));
    }
    let session = builder.build().unwrap();

    let mut devices = session.devices().unwrap();
    assert_eq!(devices.len(), 2);
    assert_eq!(session.addressable_devices().unwrap(), [devices[index]]);
    if platform != Platform::Cpu {
        assert_eq!(session.client().devices().unwrap().len(), 2);
    }

    // A short final chunk exercises the end of the upload on both reader assignments.
    let bytes = (0..4 * CHUNK_BYTES + 256).map(|i| (i % 251 + 1) as u8).collect::<Vec<_>>();
    let value = HostArray::vector(bytes).unwrap();

    let temporary = (index == 0).then(|| tempfile::tempdir_in(directory).unwrap());
    let name = if let Some(temporary) = &temporary {
        Context::default().save(temporary.path().join("step"), &value, &SaveOptions::default()).unwrap();
        temporary.path().file_name().unwrap().to_str().unwrap()
    } else {
        ""
    };
    let names = barrier.exchange("fixture", &processes, name.as_bytes(), timeout).unwrap();
    let path = directory.join(str::from_utf8(&names[0]).unwrap()).join("step");

    for reader in 0..2 {
        let axis = MeshAxis::new("replica", 2, MeshAxisType::Explicit).unwrap();
        let mesh = DeviceMesh::new(LogicalMesh::new(vec![axis]).unwrap(), devices.clone()).unwrap();
        let handler = XlaArrayHandler::new(&session, mesh).with_chunk_byte_size(CHUNK_BYTES);
        let (sender, reports) = channel();
        let context = Context::new(ParameterizedHandler::new(handler, Arc::new(SafetensorsFormat)))
            .with_multiprocessing_options(processes.clone())
            .with_statistics_reporter(move |report| sender.send(report).unwrap());

        // Keep compilation and collective initialization out of both traces.
        context.load_and_broadcast(&path, value.r#type().into_owned()).unwrap().block_until_ready().unwrap();
        reports.try_recv().unwrap();

        let measure = |collective| {
            barrier.wait("capture", timeout).unwrap();
            profile_load(&context, &path, &value, platform, collective);
            let report = reports.try_recv().unwrap();
            println!(
                "process={index} reader={reader} collective={collective} storage_bytes={} requests={} \
                 load={:?} barrier={:?}",
                report.bytes_read(),
                report.read_requests(),
                report.completion_time(),
                report.barrier_time(),
            );
            report
        };

        let independent = measure(false);
        let collective = measure(true);
        let payload = value.storage_bytes().len() as u64;
        assert!(independent.bytes_read() >= payload);

        // The receiver still reads metadata. Only the reader issues the five payload range requests.
        let saved = if index == reader { 0 } else { payload };
        assert_eq!(collective.bytes_read() + saved, independent.bytes_read());
        assert_eq!(collective.read_requests() + saved.div_ceil(CHUNK_BYTES as u64), independent.read_requests());
        devices.reverse();
    }

    // Both readers must finish before process zero removes the temporary checkpoint and stops the coordinator.
    barrier.wait("verified", timeout).unwrap();
    runtime.shutdown().unwrap();
}

#[test]
fn test_transfers() {
    let mut trace = transfer_trace();
    let mut host = trace.planes[0].clone();
    host.name = "/host:CPU".to_string();
    trace.planes.push(host);

    let device = &mut trace.planes[0];
    device
        .event_metadata
        .insert(5, XEventMetadata { name: "MemcpyD2D".to_string(), ..Default::default() });
    device
        .lines
        .push(XLine { events: vec![XEvent { metadata_id: 5, ..Default::default() }], ..Default::default() });

    let uploads = CopyTotals { count: 2, bytes: 8, duration_ps: 100 };
    let downloads = CopyTotals { count: 1, bytes: 8, duration_ps: 20 };
    assert_eq!(transfers(&trace), Ok((uploads, downloads)));

    // Removing the device readback must eliminate downloads even when the host plane still has a matching event.
    trace.planes[0].lines[0].events.truncate(2);
    assert_eq!(transfers(&trace), Ok((CopyTotals { count: 2, bytes: 8, duration_ps: 100 }, CopyTotals::default())));

    // A receiver can show only device activity. An empty device plane cannot establish that capture worked.
    trace.planes[0].lines.remove(0);
    assert_eq!(transfers(&trace), Ok((CopyTotals::default(), CopyTotals::default())));
    trace.planes[0].lines.clear();
    assert_eq!(transfers(&trace), Err("no GPU activity observed"));
}

#[test]
fn test_transfers_incomplete_trace() {
    assert_eq!(transfers(&XSpace::default()), Err("no GPU activity observed"));

    let mut trace = transfer_trace();
    trace.planes[0].stat_metadata.remove(&4);
    assert_eq!(transfers(&trace), Err("missing copy details"));

    let mut trace = transfer_trace();
    trace.planes[0].lines[0].events[2].stats[0].value = Some(XStatValue::StrValue("size:unknown".to_string()));
    assert_eq!(transfers(&trace), Err("missing or invalid copy size"));

    let mut trace = transfer_trace();
    trace.planes[0].event_metadata.remove(&2);
    assert_eq!(transfers(&trace), Err("missing GPU event metadata"));

    let mut trace = transfer_trace();
    trace.planes[0].event_metadata.get_mut(&2).unwrap().name = "MemcpyOther".to_string();
    assert_eq!(transfers(&trace), Err("unknown GPU copy direction"));

    let mut trace = transfer_trace();
    trace.errors.push("profiling failed".to_string());
    assert_eq!(transfers(&trace), Err("the GPU profiler reported errors or warnings"));

    let mut trace = transfer_trace();
    trace.warnings.push("dropped events".to_string());
    assert_eq!(transfers(&trace), Err("the GPU profiler reported errors or warnings"));
}

#[test]
fn test_context_load_and_broadcast_on_cpu() {
    let directory = tempfile::tempdir().unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap().to_string();

    // Let the coordinator bind the loopback port.
    drop(listener);
    thread::scope(|scope| {
        for index in 0..2 {
            let (address, directory) = (&address, directory.path());
            scope.spawn(move || run_participant(Platform::Cpu, address, index, directory));
        }
    });
    assert_eq!(directory.path().read_dir().unwrap().count(), 0);
}

#[test]
#[ignore = "requires two GPU hosts with a shared directory and device profiling enabled"]
fn test_context_load_and_broadcast_on_two_hosts() {
    let platform = match env::var("RYFT_GPU").unwrap().as_str() {
        "cuda" => Platform::Cuda,
        "rocm" => Platform::Rocm,
        _ => panic!("expected `cuda` or `rocm` for `RYFT_GPU`"),
    };
    let address = env::var("RYFT_COORDINATOR").unwrap();
    let index = env::var("RYFT_PROCESS_INDEX").unwrap().parse().unwrap();
    let directory = env::var_os("RYFT_CHECKPOINT_DIRECTORY").unwrap();
    run_participant(platform, &address, index, Path::new(&directory));
}
