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

`cargo run` prints the following. The last line of each process is the error that the collective returns on the CPU
plugin:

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

A _collective_ is an operation in which the devices of a mesh exchange values, as in
[Manual Parallelism with `shard_map`](manual-parallelism-with-shard-map.md), except that here each device belongs to
another process. [`shard_map`](../api/ryft/fn.shard_map.html) runs the closure once per device on the local shard,
which the device sums on its own, and [`parallel_reduce`](../api/ryft/trait.ParallelReduce.html) adds the two local
sums along the axis `x`. The total of the four samples is 10 on both devices. The axis has the type
`MeshAxisType::Manual`, because `shard_map` runs its closure only along manual axes.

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

The launcher is what bounds the job. It stops every process as soon as one fails or the deadline of 60 seconds passes,
and `Processes` kills any process that is still running when the launcher returns. To see this, make process 1 sleep for
30 seconds before it calls `connect`. Process 0 then gives up after its initialization timeout with `DeadlineExceeded`
from the coordination service, the launcher stops process 1, and the run ends after about 15 seconds with
`process 0 exit status: 1` and no process left behind. The service itself waits an hour for every process to register
(i.e., the default `cluster_register_timeout` of its options), so the client timeouts are what bound the wait.

The guard in `Processes` runs only when the launcher returns or panics. If the launcher itself is killed by a signal,
its processes are not stopped with it, and you need to stop them yourself.

A process that failed does not rejoin a running job in this example. Recover by starting the whole job again. The
coordinator publishes a new launch identity at every start, so a service that outlives a launch never serves records of
that launch to the next one.

## Running the Collective on GPUs

The following `run_process` replaces the CPU version. Each process uses one GPU of the host through `visible_devices`.
A CUDA client lists a device of every process, according to the comments in the
[source of the distributed runtime](https://github.com/eaplatanios/ryft/blob/main/crates/ryft-xla/src/distributed.rs),
so the session keeps its value comparison and the collective can be compiled for both devices. The other functions of
the program stay as they are, and the dependency becomes:

```toml
{{#include ../../generated/processes-cuda.toml}}
```

```rust
{{#include ../../examples/processes/cuda.rs:process}}
```

This guide has not run this version. It needs Linux with two NVIDIA GPUs and the CUDA 13 PJRT plugin. It type-checked
against `ryft` with only the `xla` feature, but it was not built with the `cuda-13` feature. Its assertion expects each
process to print `total = [10.0]`.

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
