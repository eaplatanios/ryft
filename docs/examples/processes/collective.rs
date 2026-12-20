// ANCHOR: imports
use std::env;
use std::io::Read;
use std::net::TcpListener;
use std::process::{Child, Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use ryft::pjrt::{
    ClientOptions, CpuClientOptions, DistributedRuntimeClientOptions,
    DistributedRuntimeServiceOptions,
};
use ryft::xla::{
    DistributedRuntime, Error, PlacementOptions, Platform, Session,
};
use ryft::{
    Array, MeshAxis, MeshAxisType, ParallelReduce, Placement, Reduce,
    ReductionKind, ShardMapOptions, Sharding, ShardingDimension, shard_map,
};
// ANCHOR_END: imports

// ANCHOR: connect
/// Number of processes of the job.
const PROCESS_COUNT: usize = 2;

/// Environment variable that names this process within the job.
const PROCESS_INDEX: &str = "PROCESS_INDEX";

/// Environment variable that gives every process the same coordinator.
const COORDINATOR_ADDRESS: &str = "COORDINATOR_ADDRESS";

/// Connects this process to the coordination service of the job, which
/// process 0 hosts. Every wait of the runtime is bounded by a timeout.
fn connect(
    platform: Platform,
    process_index: usize,
    address: &str,
) -> Result<DistributedRuntime, Error> {
    // Tell the service how many processes must join. Give the client a
    // deadline for each wait and let the launcher handle process failure.
    let timeout = Duration::from_secs(10);
    let service_options = DistributedRuntimeServiceOptions {
        num_nodes: PROCESS_COUNT as u32,
        ..Default::default()
    };
    let client_options = DistributedRuntimeClientOptions {
        node_id: process_index as u32,
        rpc_timeout: timeout,
        initialization_timeout: timeout,
        shutdown_timeout: timeout,
        missed_heartbeat_callback: Some(Box::new(|_| {})),
        ..Default::default()
    };
    DistributedRuntime::initialize_with_options(
        &platform.plugin()?,
        address,
        None,
        service_options,
        client_options,
    )
}
// ANCHOR_END: connect

// ANCHOR: process
/// Runs one process of the job.
fn run_process(
    process_index: usize,
    address: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    // Join the job before asking the CPU plugin to create a client.
    let runtime = connect(Platform::Cpu, process_index, address)?;

    // Create a session that takes part in the job, with one CPU device in
    // each process. The CPU plugin cannot compare values across processes,
    // so placements onto devices of both processes must not ask it to.
    let options =
        CpuClientOptions { device_count: Some(1), ..Default::default() };
    let session = Session::builder()
        .platform(Platform::Cpu)
        .client_options(ClientOptions::CPU(options))
        .distributed_runtime(runtime.clone())
        .value_comparison(false)
        .build()?;
    let index = runtime.process_index();
    let devices = session.devices()?;
    let addressable = session.addressable_devices()?;
    println!("process {index}: devices = {devices:?}");
    println!("process {index}: addressable = {addressable:?}");

    // Split four samples over a mesh with one device per process and print
    // the shard that this process holds.
    let axis = MeshAxis::new("x", PROCESS_COUNT, MeshAxisType::Manual)?;
    let mesh = session.mesh([axis])?;
    let logical_mesh = mesh.logical_mesh().clone();
    let split = vec![ShardingDimension::sharded(["x"])];
    let split = Sharding::new(logical_mesh.clone(), split)?;
    let samples = Array::vector(vec![1.0f32, 2.0, 3.0, 4.0])?;
    let target = Placement::new(mesh, split.clone())?;
    let samples = session.place(samples, PlacementOptions::to(target))?;
    for shard in samples.addressable_shards() {
        let (slice, device) = (shard.slice(), shard.device());
        println!("process {index}: samples {slice:?} on device {device}");
    }

    // Sum the local samples on each device, then add the two local sums
    // with a collective that both processes take part in.
    let total = shard_map(
        |local| {
            let sum = local.reduce(&[0], ReductionKind::Sum)?;
            sum.parallel_reduce(ReductionKind::Sum, "x")
        },
        samples,
        logical_mesh.clone(),
        split,
        Sharding::replicated(logical_mesh, 0),
        ShardMapOptions::new(),
    );
    match total {
        Ok(total) => {
            let total = total.copy_to_host()?.elements::<f32>()?;
            println!("process {index}: total = {total:?}");
        }
        Err(error) => println!("process {index}: {error}"),
    }

    // Disconnect from the coordination service. This waits until every
    // process has disconnected, and process 0 then stops the service.
    runtime.shutdown()?;

    Ok(())
}
// ANCHOR_END: process

// ANCHOR: main
/// Stops and reaps the workers on early return or unwinding.
struct Processes(Vec<Child>);

impl Drop for Processes {
    fn drop(&mut self) {
        // Report cleanup errors separately so the launcher still returns
        // the original failure. Never wait on a worker we could not stop.
        for (index, process) in self.0.iter_mut().enumerate() {
            if let Err(error) = process.kill() {
                eprintln!("could not stop process {index}: {error}");
                continue;
            }
            if let Err(error) = process.wait() {
                eprintln!("could not reap process {index}: {error}");
            }
        }
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Run as one process of the job when the launcher started this program.
    if let Ok(index) = env::var(PROCESS_INDEX) {
        let address = env::var(COORDINATOR_ADDRESS)?;
        return run_process(index.parse()?, &address);
    }

    // Pick a free port on the loopback interface for the coordinator and
    // start every process of the job with the same address.
    let address = TcpListener::bind("127.0.0.1:0")?.local_addr()?.to_string();

    // Keep the child handles until the launcher exits so a failure during
    // startup also stops workers that are already waiting for their peers.
    let mut processes = Processes(Vec::new());
    for index in 0..PROCESS_COUNT {
        let process = Command::new(env::current_exe()?)
            .env(PROCESS_INDEX, index.to_string())
            .env(COORDINATOR_ADDRESS, &address)
            .stdout(Stdio::piped())
            .spawn()?;
        processes.0.push(process);
    }

    // Wait for every process, and stop all of them as soon as one fails or
    // the deadline passes, because the others would wait for it.
    let deadline = Instant::now() + Duration::from_secs(60);
    let mut finished = 0;
    while finished < PROCESS_COUNT {
        if Instant::now() > deadline {
            return Err("the job did not finish within 60 seconds".into());
        }
        finished = 0;
        for (index, process) in processes.0.iter_mut().enumerate() {
            match process.try_wait()? {
                Some(status) if !status.success() => {
                    return Err(format!("process {index} {status}").into());
                }
                Some(_) => finished += 1,
                None => {}
            }
        }
        thread::sleep(Duration::from_millis(10));
    }

    // Print what each process printed, in process order.
    for process in &mut processes.0 {
        let mut output = String::new();
        if let Some(stdout) = process.stdout.as_mut() {
            stdout.read_to_string(&mut output)?;
        }
        print!("{output}");
    }

    Ok(())
}
// ANCHOR_END: main
