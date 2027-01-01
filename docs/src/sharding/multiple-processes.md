# Multiple Processes

A job can span several processes, each of which owns the devices of its host or a part of them. This chapter starts a
job of two processes on one host, checks which process owns which device and which shard of an array, tries a
collective across the processes and shuts the job down. It applies to the XLA backend only. It assumes the sessions of
[Sessions and Platforms](../xla/sessions-and-platforms.md) and the meshes and shardings of
[Meshes and Sharded Arrays](meshes-and-sharded-arrays.md).

The checked program runs both processes on the CPU plugin. That plugin coordinates processes and places arrays across
them, but it cannot compile a program for the devices of several processes, so the collective needs GPUs. The last
section shows the GPU version, which this guide has not run.

## Example

The program is its own launcher. Started without an environment variable that names its process, it picks a free port,
starts two copies of itself, waits for both with a deadline and prints their output in process order. Each copy joins
the job, builds a session and places four samples split over one device per process. The only dependency is `ryft` with
its `xla` feature:

```toml
{{#include ../../generated/processes-collective.toml}}
```

```rust
{{#include ../../examples/processes/collective.rs:imports}}

{{#include ../../examples/processes/collective.rs:connect}}

{{#include ../../examples/processes/collective.rs:process}}

{{#include ../../examples/processes/collective.rs:main}}
```

Compare the two `addressable` lines in the output of `cargo run`. Each process holds one device shard. The last line of
each process names the other device, which its CPU client cannot use to compile the collective.

```text
{{#include ../../examples/processes/collective_output.txt}}
```

## How a Job of Processes Works

```text
launcher ──► process 0: connect ──► session ──► place ──► collective ──► shutdown
   │        (hosts the service)        │          │            │             │
   │                                   │ waits    │ same       │ same        │ waits
   │                                   │ for all  │ order      │ order       │ for all
   │                                   │          │            │             │
   └───────► process 1: connect ──► session ──► place ──► collective ──► shutdown
```

Connecting, building the session and shutting down wait for the other process, and the placement and the collective
must come in the same order in both, so both processes take the same steps in the same order. The timeouts and the
launcher's deadline decide how long a missing process can hold up the rest.

### Joining the Job

A _distributed runtime_ is the handle of one process on the coordination service of its job.
[`DistributedRuntime::initialize_with_options`](../api/ryft_xla/distributed/struct.DistributedRuntime.html#method.initialize_with_options)
takes the same coordinator address and process count in every process, together with the index of the calling process.
Process 0 is the coordinator, so it also hosts the service. The call returns once every process has connected.

[`DistributedRuntime::initialize`](../api/ryft_xla/distributed/struct.DistributedRuntime.html#method.initialize) does
the same with default options, under which a process keeps trying to reach the coordinator for five minutes. The example
sets three [client options](../api/ryft_pjrt/distributed/struct.DistributedRuntimeClientOptions.html) to ten seconds
instead. `initialization_timeout` bounds the attempts to connect, `rpc_timeout` bounds requests to the service,
including the wait for the devices of the other processes when a session is built, and `shutdown_timeout` bounds the
wait for the other processes when the job ends. The default `missed_heartbeat_callback` panics, which can abort a
process during an orderly shutdown, so the example replaces it with one that does nothing, as `initialize` does.

### Process and Device Assignments

The session of a job needs an explicit platform, because `Platform::Auto` could select different platforms in different
processes. The client options ask for one CPU device, and the runtime adds the index of the process to them. A CPU
client lists only the devices of its own process, so
[`SessionBuilder::distributed_runtime`](../api/ryft_xla/sessions/struct.SessionBuilder.html#method.distributed_runtime)
makes each process publish its devices through the runtime and learn those of the others. Building the session waits
until every other process has built its own.

That is why both processes print the same two devices but different addressable ones. Device 2048 belongs to process 1,
which the output writes as `2048@1`. `session.mesh` takes the devices in that order, so the split gives samples `0..2`
to process 0 and samples `2..4` to process 1. `addressable_shards` returns only the shard that the calling process
holds.

Both processes place the same host value. By default, a session checks that the processes place equal values onto a
destination that all of them share, which it does with an all-reduce over the native device topology. The CPU plugin has
no such topology across processes, so the example turns the check off with
[`value_comparison(false)`](../api/ryft_xla/sessions/struct.SessionBuilder.html#method.value_comparison), and equal
values become an unchecked precondition. Without that line, both processes stop at `session.place` with
`SessionError::PlacementComparisonUnavailable`, whose message says that placement comparison requires a shared native
PJRT topology, and the launcher reports `process 0 exit status: 1`.

### Running a Collective

A _collective_ exchanges values between devices, as in [Manual Parallelism with
`shard_map`](manual-parallelism-with-shard-map.md). Here the devices belong to different processes. In each process,
[`shard_map`](../api/ryft/fn.shard_map.html) traces the Rust closure once for the type of a local shard. The manual axis
`x` spans the two devices. If compilation succeeds, each device runs the traced program on its own shard, computes its
local sum and calls [`parallel_reduce`](../api/ryft/trait.ParallelReduce.html) along `x`. This collective adds the local
sums, 3 and 7, and gives both devices the total of 10.

On the CPU plugin, each process must compile the program for both devices, but its client knows only its own device.
Compilation fails in both processes before anything runs, with the error at the end of the output. The CPU plugin is
enough to develop and test the launch, the assignments and the shutdown of a job, but a program that spans processes
needs a platform whose client lists the devices of every process, such as CUDA.

On such a platform, every process must issue the steps that involve the others in the same order. That includes the
placements onto shared destinations and every program over the shared mesh. The rustdoc of the library warns that
processes whose communicating steps do not match can wait for each other forever or pair with the wrong work, and in
the example only the launcher's deadline would end the job then.

### Shutting Down

[`runtime.shutdown()`](../api/ryft_xla/distributed/struct.DistributedRuntime.html#method.shutdown) disconnects the
process and waits until every process has disconnected, for at most `shutdown_timeout`. Process 0 then stops the
service. The session keeps a handle of the runtime for the rest of the process, so dropping `runtime` at the end of
`run_process` would not shut the runtime down. The call returns an error if another process does not disconnect in
time, and the coordinator still stops its service.

### Failures and Recovery

The launcher returns an error if a process fails or the job takes longer than 60 seconds. As it returns, the `Processes`
guard asks the operating system to stop each worker and waits to collect its exit status. If stopping a worker fails,
the guard reports the failure on standard error and moves on to the next worker. This keeps the original error visible.
Check for surviving workers if cleanup fails or a signal kills the launcher before the guard can run.

Try making process 1 sleep for 30 seconds before `connect`. Process 0 gives up after its initialization timeout with
`DeadlineExceeded` from the coordination service. In the guide run the launcher stopped process 1 and reported
`process 0 exit status: 1` after about 15 seconds. The service itself waits an hour for every process to register (i.e.,
the default `cluster_register_timeout`), so the client timeout ends the wait here. Remove the sleep to run the
collective again.

A process that failed does not rejoin a running job in this example. Recover by starting the whole job again. The
coordinator publishes a new launch identity at every start, so a service that outlives a launch never serves records of
that launch to the next one.

## Running the Collective on GPUs

To try the collective on Linux with two NVIDIA GPUs and the CUDA 13 PJRT plugin, replace the dependency entry and
`src/main.rs` with the versions below. The GPU program imports `ryft::pjrt::GpuClientOptions` in place of
`CpuClientOptions`. Its `run_process` selects one GPU for each process through `visible_devices`. The [distributed
runtime](../api/ryft_xla/distributed/index.html) expects each CUDA client to see the devices of both processes, so the
session keeps its placement comparison enabled.

```toml
{{#include ../../generated/processes-cuda.toml}}
```

<details>
<summary>Complete Two-Process CUDA Program</summary>

```rust
{{#include ../../examples/processes/cuda.rs:imports}}

{{#include ../../examples/processes/collective.rs:connect}}

{{#include ../../examples/processes/collective.rs:main}}

{{#include ../../examples/processes/cuda.rs:process}}
```

</details>

Each process should print `total = [10.0]`. The local sums are 3 and 7, so their sum is 10 on both GPUs. The GPU example
type-checked with `xla` alone. A build with `cuda-13` and a run on two GPUs remain unverified.

### Running Native Kernels

A program can include native kernels when its mesh spans processes. Values created through an array's `domain()`,
such as an optimizer's step counter, use the mesh of the array even if the session has no default mesh.

For a kernel that reads or writes another device's memory directly, the devices must be able to map each other's
memory. Across processes, a peer can access only the other device's outputs. See [Exchanging Data Across
Processes](../kernels/mosaic-gpu.md#exchanging-data-across-processes) for the Mosaic GPU requirements. When the
devices cannot map each other's memory, use collectives to exchange the data.

## Further Examples

- [Manual Parallelism with `shard_map`](manual-parallelism-with-shard-map.md) explains manual axes and collectives
  within one process, where the CPU plugin runs them.
- The [distributed module](../api/ryft_xla/distributed/index.html) describes the lifecycle of a job, including the
  sharing of compiled programs between processes through
  [`new_compilation_artifact_exchange`](../api/ryft_xla/distributed/struct.DistributedRuntime.html#method.new_compilation_artifact_exchange).
  The rustdoc of
  [`SessionBuilder::distributed_runtime`](../api/ryft_xla/sessions/struct.SessionBuilder.html#method.distributed_runtime)
  says that without such an exchange every process compiles every program itself, and why compilations over several
  processes turn off the sharded autotuning of XLA on CUDA and ROCm by default.
- [Sessions and Platforms](../xla/sessions-and-platforms.md) lists the Cargo feature of each platform.
