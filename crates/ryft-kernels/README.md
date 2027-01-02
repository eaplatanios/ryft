<p align="center">
  <img
    src="https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-kernels-wordmark.svg"
    alt="ryft-kernels" width="472">
</p>

---

<p align="center">
  Writing and Verifying Portable Compute Kernels in Rust
</p>

---

<p align="center">
  <a href="https://github.com/eaplatanios/ryft/actions/workflows/ci.yaml"><img
    src="https://github.com/eaplatanios/ryft/actions/workflows/ci.yaml/badge.svg?branch=main" alt="CI on main"></a>
  <a href="https://crates.io/crates/ryft-kernels"><img
    src="https://img.shields.io/crates/v/ryft-kernels.svg" alt="Crates.io"></a>
  <a href="https://docs.rs/ryft-kernels"><img
    src="https://docs.rs/ryft-kernels/badge.svg" alt="API Reference"></a>
  <a href="https://platanios.ai/ryft/"><img
    src="https://img.shields.io/badge/guide-platanios.ai%2Fryft-blue" alt="Guide"></a>
</p>

`ryft-kernels` lets you write a computation for one block of an array and apply it across the whole array. Ryft checks
that the kernel writes every output element and that parallel blocks can run without data races. You can run the same
kernel with the reference interpreter on the CPU or compile it for a GPU using a [kernel compiler][compiler] such as
cuTile, Mosaic GPU or Triton.

Start with [a sampled signal](#example) to see how a kernel handles five samples in tiles of two and then explore the
following sections:

- See [how a kernel works](#how-a-kernel-works) and [compile the same kernel](#compiling-the-same-kernel) for a GPU.
- [Compare implementations](#checking-alternative-implementations) and [choose a schedule](#choosing-a-schedule).
- [Overlap requests](#overlapping-independent-requests) or [share work across devices](#communicating-across-devices).
- [Specialize a grid](#specializing-a-grid) or [pipeline a loop](#loops-and-pipelines).
- [Extend or debug a kernel](#extending-and-debugging-kernels) or browse [more examples](#further-examples).

For a step-by-step introduction, read [The Kernel Language][guide-kernel-language] in the [Ryft guide][guide].

## Example

To estimate the average power of a signal, you can square each sample and take the mean. This kernel handles the first
step. It squares the samples in blocks of two, called _tiles_. With five samples, the last tile is only half full.

The only dependency is [`ryft`][ryft]. Set `default-features = false` in its Cargo dependency entry to run the example
without XLA or a GPU. The host examples below use the same dependency. Examples that compile kernels name the additional
compiler or feature they need.

```rust
use ryft::{Array, kernel};

#[kernel]
fn square_samples(
    #[input(data_type = F32, rank = 1)] samples: &Array,
    #[output(data_type = F32, shape = [samples.shape()[0]], tile = [2], boundary = masked)] squares: &mut Array,
) {
    let [i] = squares.tile_index();
    let tiles = samples.tiles([2]).pad(0.0);
    let tile = tiles.load([i]);
    squares.store(tile * tile);
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let samples = Array::vector(vec![-2.0f32, 1.0, 3.0, -4.0, 5.0])?;
    let squares = square_samples(&samples)?;
    assert_eq!(squares.elements::<f32>()?, vec![4.0, 1.0, 9.0, 16.0, 25.0]);
    Ok(())
}
```

Why does `square_samples(&samples)` take just one argument when the definition has two parameters? The `#[kernel]` macro
reads the annotations and generates the function you call from `main`. The `#[input]` annotation declares `samples` as a
vector of 32-bit floats. The `#[output]` annotation tells Ryft to allocate `squares` with the same length as `samples`
and return it after the computation. In the body, the macro interprets `tile_index`, `tiles`, `load` and `store` as
operations on blocks of those arrays.

## How a Kernel Works

### One Program per Tile

The **grid** is the set of positions where Ryft runs the kernel body. In [`square_samples`](#example), the annotation
`tile = [2]` divides the output into tiles of two elements, so an array of length five needs three grid points. At each
point, `squares.tile_index()` gives the tile index `i`. The call to `tiles.load([i])` loads a tile starting at position
`2 * i`.

| Grid point `i` | Loaded tile | `tile * tile` | Values stored |
|----------------|-------------|---------------|---------------|
| 0              | `[-2, 1]`   | `[4, 1]`      | `[4, 1]`      |
| 1              | `[3, -4]`   | `[9, 16]`     | `[9, 16]`     |
| 2              | `[5, 0]`    | `[25, 0]`     | `[25]`        |

At grid point 2, only one sample remains. `.pad(0.0)` supplies a zero for the missing sample, so the same multiplication
works for every tile. When the kernel stores the result, `boundary = masked` skips the write past the end of the array.

With a sixth sample of `-2.0`, the grid would still have three points. The last program would load `[5, -2]` and store
both `25` and `4`. A seventh sample would require a fourth program.

### From Rust to a Running Kernel

By default, the [`#[kernel]` macro][macros-lib] generates a callable and a module with the same name. Calling
`square_samples` with a host array runs the kernel. Calling `square_samples::definition` with the array's type builds a
[`ryft::kernels::KernelDefinition`][calls] you can inspect without running the kernel. The module also provides
`square_samples::prepare` to [choose how to run or stage a call](#customizing-a-call).

```text
                  `#[kernel]` function + input types
                                  │
                                  ▼
┌───────────────────────────────────────────────────────────────────┐
│                        `KernelDefinition`                         │
├─────────────────────────────────┬─────────────────────────────────┤
│      `KernelCallOperation`      │          Body program           │
│   Grid and parameter windows    │  Loads, arithmetic, and stores  │
└─────────────────────────────────┼─────────────────────────────────┘
                                  ▼
                          Verify the kernel
                                  │
                 ┌────────────────┴────────────────┐
                 ▼                                 ▼
         Host Interpreter                  `KernelCompiler`
                 │                                 │
                 ▼                                 ▼
           Result Arrays             Device Code or Compiler Input
```

The definition describes both the work across the grid and the work at each point.

- **The call** describes the grid and the arrays each program can read or write. A [`BlockMapping`][mappings] selects
  the part of an array that a program can access, called its _window_. In this example, the input window covers all five
  samples. The output window covers only the tile for the current grid point.
- **The body** describes what one program does with those windows. Ryft records the load, multiplication, and store as a
  [`ryft-core`][ryft-core] program. This lets Ryft [add a batch axis][transforms] or [save and reload the
  definition][serialization] before choosing a device.

### Verification and Execution

Both execution paths use the same [verification checks][initialization]. Ryft checks that the kernel reads only
initialized values, respects array boundaries, writes every output element, and avoids data races. In this example, the
three programs write positions 0 and 1, positions 2 and 3, and position 4. They can run in parallel because their writes
never overlap.

- **On the host**, the [interpreter][interpretation] runs the body once per grid point and returns the output arrays.
  Use `KernelDefinition::interpret_with_trace` to inspect the operations and memory accesses at each grid point.
- **For a device**, use `let verified = definition.verify()?;` to get a `VerifiedKernel`. Its `compile` method uses a
  [`KernelCompiler`][compiler] to check target support and compile the kernel for that device.

Use `KernelEffects::from(verified.effects())` to decide what a backend must preserve. Verification confines reference
accesses to the kernel. An ordered assertion in a window mapping or the body still has to run even if the caller
discards all outputs. A backend that cannot preserve that ordering must reject the kernel. Unresolved transformation
obligations, explicit ordered state and external I/O also prevent admission.

### Compiling the Same Kernel

The call to `square_samples(&samples)` runs the reference interpreter. To compile the same kernel with Mosaic GPU,
enable the `mosaic` feature of `ryft` and insert the following code just before `Ok(())` in `main`. This feature enables
XLA and includes the [native MLIR libraries][xla-sys-example]. Compilation works on a host without a GPU.
The [Mosaic example][mosaic-example] shows the complete program.

```rust
use ryft::Typed;
use ryft::kernels::KernelSchedule;
use ryft::mosaic::kernels::gpu::{Compiler, Options, Target};

let definition = square_samples::definition(&samples.r#type())?;
let verified = definition.verify()?;
let compiler = Compiler;
let target = Target::new(12, 1)?;
let compiled = verified.compile(&compiler, &target, &Options::default(), &KernelSchedule::default())?;
assert!(!compiled.module().is_empty());
```

The macro generates `square_samples::definition` in a module named after your kernel. It needs only the input type, a
vector of five 32-bit floats. You can change the five values without changing the compiled kernel. You choose the
compiler, target, options and schedule. Ryft's `verify` checks the definition, then `compile` asks the compiler whether
it supports the operations and target. The default schedule leaves choices such as buffering to the compiler.

Here, `Target::new(12, 1)?` selects NVIDIA compute capability 12.1. Mosaic GPU produces a binary MLIR module for the
native compiler. The assertion checks that the module contains data. The GPU has not run the kernel yet.

To compile for the same target with another compiler, keep the kernel, verification and `verified.compile` call. Change
the module in the last `use` statement and the values of `compiler` and `target` as shown below.

| Replace                                   | cuTile                        | Triton                                 |
|-------------------------------------------|-------------------------------|----------------------------------------|
| Import of `Compiler`, `Options`, `Target` | `ryft::cuda::kernels::cutile` | `ryft::triton::kernels`                |
| `compiler`                                | `Compiler::from_env()`        | `Compiler::new()`                      |
| `target`                                  | `Target::new(12, 1)?`         | `Target::Cuda { major: 12, minor: 1 }` |

- **cuTile** requires the `cutile` feature of `ryft`. Set `RYFT_CUTILE_TILEIRAS` to the path of `tileiras` in a CUDA
  13.3 or newer installation with `ptxas` and `libnvvm`.
- **Triton** requires the `triton` and `cuda` features of `ryft` and a native archive with the CUDA compiler for this
  target. On Linux, `triton,cuda-13` enables both features and selects the CUDA 13 archive.

Both compilers return a GPU artifact through `compiled.artifact()`. Replace the Mosaic assertion with
`assert_eq!(compiled.parameter_types().len(), 2);` to check that the kernel takes one input and one output buffer. The
[cuTile example][cutile-example] shows how to launch a compiled kernel and compare its output with the reference result.

### Reusing a Specialization

For repeated calls, the macro generates `square_samples::specialize`. It traces the definition once and returns a binder
that checks new inputs. Keep both for later calls. This example uses the interpreter. Insert it before `Ok(())` in the
[first example](#example), independently of the compilation example. The
[square samples example][square-samples-example] shows the complete program.

```rust
use ryft::Typed;

let (definition, binder) = square_samples::specialize(&samples.r#type())?;
let next = Array::vector(vec![1.0f32, 2.0, 3.0, 4.0, 5.0])?;
let (input, finish) = binder.bind(&next)?;
let result = finish(definition.interpret(vec![input], 3)?)?;
assert_eq!(result.elements::<f32>()?, vec![1.0, 4.0, 9.0, 16.0, 25.0]);
```

The application supplies a new array, `next`. The binder returns the interpreter's input and an output checker,
`finish`. Pass the interpreter's outputs to `finish` to recover the same result type as `square_samples(&next)`.
The `3` in `interpret` lets the verifier examine all three grid points. The verifier can also
[prove coverage](#verifying-larger-grids) for some larger grids without enumerating them.

The five values may change. A different shape, layout, memory or sharding needs a different specialization. Pass inputs
to `bind` in declaration order. It returns the arrays in executable order, with scalar prefetch values last. Keep
lengths and page tables in those inputs when the capacity stays fixed.

## Comparing and Selecting Implementations

### Checking Alternative Implementations

A [`KernelContract`][contracts] describes one version of a computation in a given environment. For example, a fused
attention kernel can compete with a sequence of kernels that produces the same outputs and state updates. The contract
fixes the placed input and output types, allowed updates and numerical policy. Supply the implementations separately
when tuning. Use a separate contract for each environment.

Use the binder from the [specialization example](#reusing-a-specialization) to check a candidate on the host. The
ordinary Rust calculation supplies the reference result, and the kernel uses the same inputs.

```rust
use ryft::kernels::{KernelEnvironment, KernelNumerics};

let contract = binder.contract("square", 1, KernelEnvironment::Interpreter, KernelNumerics::Exact)?;
let reference = Array::vector(next.elements::<f32>()?.into_iter().map(|x| x * x).collect())?;
contract.validate_kernel(&definition.verify()?)?;
contract.validate_outputs(&[reference], &[result])?;
```

`validate_kernel` checks the placed signature and permitted updates. A kernel that doubles the input could pass that
check. `validate_outputs` would catch the mistake on the first sample of `next`, where squaring gives 1 and doubling
gives 2.

Change the version when the reference computation changes. Check each candidate's placed signature and updates before
running it. For multiple launches, use `contract.validate_region` with just the public inputs, outputs and pairs of
output and input positions that share storage. Compare all returned arrays, including updated state, using fresh copies
of the same initial inputs. State must match bit for bit. Keep the ordinary implementation available when no candidate
qualifies.

### Choosing Numerical Tolerances

Choose `KernelNumerics::Exact` for bitwise agreement or `KernelNumerics::Approximate` with a checked `ryft::Tolerance`.
When a kernel writes a cache and returns attention, use `KernelNumerics::PerOutput` to require exact cache bits and
allow a relative error on attention. A zero absolute tolerance and zero ULP allowance require numerical equality at
zero. An output that updates an input always requires `KernelNumerics::Exact`. For other outputs, use
`KernelNumerics::Custom` to identify a versioned application policy and check the results with your own validator before
publication. The built-in comparison and XLA tuner reject custom policies.

When comparing matrix products, match the precision of the inputs as well as the accumulator. For example,
`left.dot::<f32>(right)` chooses an `F32` accumulator. A GPU can still round `F32` inputs before multiplication. If the
backend supports full `F32` products, import `ryft::DotInputPrecision`. Inside `#[kernel]`, request that precision with
`left.dot(right, precision = DotInputPrecision::Highest)`. Compile the ordinary XLA reference with
`options.with_default_f32_dot_precision(DotInputPrecision::Highest)`. This setting leaves separately compiled kernels
and explicit dot algorithms alone. Reduction order can still differ. Check the outputs and change the reference version
in the contract if you change the reference arithmetic.

### Selecting a Warmed Program

Use a [`KernelCatalog`][contracts] to select among warmed implementations. For each program, check its results against
the reference, record its requirements and measured latencies in a `KernelVariant` and register it with
`catalog.publish(&contract, variant, program)?`. A fallback variant can cover changes in request membership that a
faster kernel cannot handle.

Use the same contract for qualification, publication and selection. Changing the reference version or an output's alias
to an input prevents a match even when every array type stays the same. Reordering the alias pairs preserves the
contract. The catalog generation tracks the published programs and weights independently of the reference version.

For each request, supply a `KernelRequest` with the generation and occupancy (the number of active work items).
`let selection = catalog.select(&contract, request)?;` picks the eligible primary with the lowest median latency. It
breaks ties by 95th percentile latency and then publication order. It considers fallbacks only if no primary qualifies.
Selection neither compiles a new program nor retries a failed submission.

Pass the inputs and a launch callback to `selection.submit`. The callback receives the program and the input vector and
returns a [`ryft::Execution`][execution] covering the submitted work. Ryft returns a `KernelSubmission` that keeps the
program, including its weights and compiled modules, alive through completion even when the catalog changes. Discarding
a result waits for completion and cannot undo writes to shared storage.

Use `KernelEnvironment::Interpreter` for host interpretation. With XLA, call `session.kernel_environment(&mesh)?` to
build a `KernelEnvironment::Device`. The mesh records placement and process ownership. The `KernelExecutionKey`
identifies the runtime and the capabilities of the devices in mesh order. Changing either prevents a catalog match.
Implementations built by different compilers can compete under the same contract. Give each variant a distinct name.

For another backend, pair the mesh with `KernelExecutionKey::new(bytes)?`. Supply a stable, non-empty encoding that
distinguishes incompatible runtimes and devices. Use `key.as_bytes()` to borrow the original encoding. Serde writes the
key as a sequence of bytes and rejects empty sequences when reading it.

For a prepared XLA program, see [how to submit fresh host inputs or reuse device arrays][xla-uploads].

## Serving Requests

### Sending Changing Inputs Together

To reduce the number of uploads, pack several inputs into a single array. Suppose your attention kernel, `attend`, takes
four read-only inputs named `key`, `value`, `queries` and `lengths`, in that order. Annotate it with
[`#[kernel(batch(key, value, queries, lengths))]`][macros-lib]. The macro adds packing and submission functions to this
kernel's binder. The binder for `square_samples` has no batch.

The snippets assume your application supplies four host `ryft::Array` values with those names and runs the code inside
a function that propagates errors with `?`. Each field needs a static shape, default memory and no explicit layout or
sharding. Use integer or floating-point elements whose widths are whole numbers of bytes. The
[serving example][serving-example] defines such a kernel and runs the snippets of this section and the following ones
on the host.

```rust
use ryft::Typed;

let (definition, binder) = attend::specialize(&key.r#type(), &value.r#type(), &queries.r#type(), &lengths.r#type())?;
let packet = binder.pack(&key, &value, &queries, &lengths)?;
```

The generated `pack` function returns a `ryft::Array` of bytes. Your application uploads this single array. Use
`binder.batch().packed_type()` as the input type of the enclosing program.

Inside that program, `let (key, value, queries, lengths) = binder.unpack(&packet)?;` recovers the typed inputs in the
declared order. Pass them to `binder.bind` as usual. Ordinary kernel calls still take the original arguments.

Use [`KernelInputBatch`][inputs] directly for inputs shared across several kernels. The vector contains only the
concatenated bytes, so both ends must use the same ordered signature. Keep large resident arrays separate. Packing costs
a host copy and unpacking can add device work. Measure both before adopting it for a workload.

### Reusing Host Buffers

To reuse your own allocation, create `bytes` once and pass it to the generated `pack_into` function on each request. The
packed type is a vector of `U8`, so its element count is the required byte count. Validation finishes before any write.

```rust
use ryft::Array;

let mut bytes = vec![0u8; Array::element_count(binder.batch().packed_type())?];
binder.pack_into(&mut bytes, &key, &value, &queries, &lengths)?;
```

For a transport that retains its source, allocate [`KernelInputBuffers`][inputs] once per batch signature and pass an
owned packet to the upload. This alternative uses the same `attend` binder and host arrays.

```rust
use ryft::kernels::KernelInputBuffers;

let mut buffers = KernelInputBuffers::new(binder.batch(), 2)?;
let packet = binder.try_pack(&mut buffers, &key, &value, &queries, &lengths)?;
```

Here `packet` is an `Option<std::sync::Arc<[u8]>>`. If you get `Some(bytes)`, give the transport a strong reference
until it has finished reading. If you get `None`, defer submission until a slot is available. Any remaining strong or
weak reference prevents reuse. Keep only the pool between invocations. The pool neither waits nor grows when busy.

### Reading Results Back

Suppose you want to copy a result to the host as soon as the kernel finishes. Start with the `KernelSubmission` from
[`selection.submit`](#selecting-a-warmed-program). Your application supplies the `destination` buffer and the
`enqueue_readback` function.

Chain the copy to the kernel with `let pending = submission.then(|outputs| enqueue_readback(outputs, destination));`.

Ryft passes the output handles to your function as soon as they are available. The kernel can still be writing to those
outputs, so use the backend to order the copy after its producer. Return a [`ryft::Execution`][execution] covering the
copy. Include any replacement pages in the returned output. Check `pending.is_ready()?` for progress or use
`pending.r#await()?` to drain the chain and receive the completed result. Discarding or dropping the chain drains all
stages, even after a failure.

If the transport returns the destination by consuming an event, [`KernelReadback::pending`][readback] adapts the event
to an execution. You supply the event and functions to check readiness, wait for completion and convert errors. If
`enqueue_readback` returns that execution, `let readback = pending.r#await()?;` gives you the completed
`KernelReadback`. Call `readback.into_buffer()` to recover the original allocation as `Some(buffer)`.

### Waiting for a Short Kernel

When waking the caller takes longer than running the kernel, you can spend CPU time checking for completion. For
example, replace `pending.r#await()?` with the following call to poll for up to one millisecond before blocking.

```rust
use std::time::Duration;

use ryft::kernels::KernelPending;

let result = pending.await_with_polling(Duration::from_millis(1))?;
```

This also works with a [`ryft::Execution`][execution] returned by `execute_async`. The calling thread yields between
checks but can occupy a full core. A zero budget waits immediately. The budget limits polling, and the final wait still
drains all work and reports failures. Measure the whole request on the intended host before choosing a budget. Ordinary
waits and the compiled kernel are unchanged.

### Overlapping Independent Requests

Use a [`KernelPipeline`][pipeline] when several requests can run independently. Create it once for a batch signature.
With capacity four, at most four requests can be outstanding and uploads share four packet buffers. Pass one stable key
per chain of dependent steps. The generated binder checks admission before packing the inputs.

The two alternatives below use the [`attend` binder](#sending-changing-inputs-together). Your application supplies the
following inputs to each example.

- `arrived` is an iterator of your request objects. Each has a `u64` field named `id` and four `ryft::Array` fields
  named `key`, `value`, `queries` and `lengths`. The pipeline uses `id` to identify the request.
- `enqueue(id, packet)` is your function for uploading the `std::sync::Arc<[u8]>` packet and launching the program. It
  returns a `Result` containing a pending submission that covers the kernel and any readback. If it fails after
  launching work, it must wait for that work before returning an error. These examples use `ryft::ProgramError` for
  submission and completion errors. Ryft's `KernelSubmission` and `KernelPageSubmission` both implement the
  [`KernelPending`][pipeline] trait that the pipeline requires.

```rust
use ryft::kernels::KernelPipeline;

let mut pipeline = KernelPipeline::new(binder.batch(), 4)?;
let mut deferred = Vec::new();

for request in arrived {
    let accepted = binder.try_submit(
        &mut pipeline,
        request.id,
        &request.key,
        &request.value,
        &request.queries,
        &request.lengths,
        |packet| enqueue(request.id, packet),
    )?;
    if !accepted {
        deferred.push(request);
    }
}

let mut completed = Vec::new();
while let Some((id, result)) = pipeline.complete() {
    completed.push((id, result?));
}
```

Ryft calls `enqueue` only if the key is free, the queue has room and a packet is writable. Retry requests in `deferred`
when the limiting resource becomes available. An upload callback can retain a packet even after the corresponding
request completes. The application collects successful outputs in `completed` with their request IDs.

The callback decides how to allocate device inputs. A backend can reserve a group of destinations before the first
launch and transfer one packet into each. This lets a later upload start while an earlier kernel runs when allocating a
new destination would otherwise wait for that kernel. Include allocation and drain time when comparing policies. For
short kernels, per-request allocation can be faster.

Use `try_complete()` to collect a ready result without waiting. `complete()` also checks for ready results first, then
waits for the oldest request if necessary. Both return the key even on failure. To abandon just one request,
`cancel(&id)` drains it and discards its output. Dropping the pipeline drains all remaining requests.

For a [short kernel](#waiting-for-a-short-kernel), `complete_with_polling(budget)` checks the entire queue for ready
results during one shared polling interval. A later request can finish first. After the interval expires, the pipeline
falls back to `complete()`.

#### Dispatching from Host Workers

If submission takes longer than the kernel itself, independent callbacks can run on scoped host workers. In this
alternative, Ryft dispatches calls to your `enqueue` function across two workers. The callback and the submission it
returns must be `Send`.

```rust
use ryft::kernels::KernelPipeline;

let mut deferred = Vec::new();
let completed = std::thread::scope(|scope| -> Result<_, ryft::ProgramError> {
    let mut pipeline = KernelPipeline::new(binder.batch(), 4)?;
    let workers = pipeline.dispatcher(scope, 2)?;

    for request in arrived {
        let id = request.id;
        let accepted = binder.try_dispatch(
            &mut pipeline,
            &workers,
            id,
            &request.key,
            &request.value,
            &request.queries,
            &request.lengths,
            move |packet| enqueue(id, packet),
        )?;
        if !accepted {
            deferred.push(request);
        }
    }

    let mut completed = Vec::new();
    while let Some((id, result)) = pipeline.complete() {
        completed.push((id, result?));
    }

    Ok(completed)
})?;
```

Packing stays on the caller. The workers can start in any order and become available when they return a pending
submission. Put shared resources outside the scope and bind the intended program generation before handing off a
request. Keep the transport's reference to each packet until its last read. The pipeline returns callback errors with
the accepted key and drains both the callback and device work on cancellation. Cancellation can still run a queued
callback. Use private outputs for changes that might be rejected.

Use zero workers for the same error and completion contract with inline execution. Compare whole-request latency and the
amount of simultaneous GPU work before enabling concurrent dispatch for a given backend.

For a long-lived queue, use `KernelPipeline::prepared(binder.batch(), capacity)?` to allocate one reply channel per
slot. Once a request arrives, call `binder.prepare_inputs(...)?` on its batch inputs. The result borrows their validated
bytes. Pass it to `pipeline.try_prepare` with the request key and hand the resulting packet to `packet.try_dispatch`. If
the queue is full, retry with the same borrowed inputs. Until handoff, dropping the packet abandons the attempt without
running a callback. Worker callbacks still allocate a box. Device buffer ownership and placement remain the
responsibility of the backend.

### Submitting Requests Together

When several requests are ready for the same program and weight generation, you can share one invocation. Choose the
number of requests when staging the program. For two requests, create the layout and upload buffers once. Here the
device reads slices directly and requires 256-byte alignment. Use `1` for dense packing.

```rust
use ryft::kernels::KernelInputBuffers;

let group = binder.group::<2>(256)?;
let mut buffers = KernelInputBuffers::new(group.batch(), 1)?;
```

Use `group.batch().packed_type()` for the staged input. Then `let [a, b] = binder.unpack_group(&group, &packed)?;`
recovers two tuples in the declared batch order. Stage a call for each, with separate outputs. Keep the request keys in
the same order on the host.

The host code below uses `a` and `b` for the two requests. Each has its own page accesses, described under [Publishing
Independent Pages](#publishing-independent-pages). Both share the same program selection and weights.

```rust
let first = binder.prepare_inputs(&a.key, &a.value, &a.queries, &a.lengths)?;
let second = binder.prepare_inputs(&b.key, &b.value, &b.queries, &b.lengths)?;
if let Some(bytes) = group.try_pack(&mut buffers, &[first, second])? {
    let packet = upload(bytes)?;
    let call = pool.submit_group(selection, [&a.pages, &b.pages], [packet, weights], launch)?;
    let (results, [update_a, update_b]) = call.await_group()?;
    // Each request can accept or reject its own replacements.
    publish(a.id, update_a, results[0].clone())?;
    publish(b.id, update_b, results[1].clone())?;
}
```

The application supplies `upload`, `launch` and `publish`. Retain the bytes until the transfer finishes. If the buffer
is busy, `try_pack` returns `None` and both requests remain with the caller. A stale or conflicting page prevents the
whole launch. Once submitted, wait for all work, including any dependent readback, before using either result. Drop the
update of a canceled request. A failed execution releases both reservations.

With one ready request, you can use a single-request program or keep the grouped executable. To keep the grouped
executable, prepare inactive inputs with `binder.prepare_inputs`. Use zero lengths when the kernel ignores inactive
rows. Then call `group.try_pack_partial(&mut buffers, &[Some(first), None], &padding)?`. This overwrites both lanes. The
signature stays fixed and there is no implicit activity mask. Only use padding that the kernel can process safely.

For a compact result, allocate `KernelReadbackBuffers::new(bytes, capacity)?` once. Before submitting, use
`try_acquire()` to obtain one zeroed destination or handle a busy pool. Give the transfer ownership of the destination.
After completion, recover it with `KernelReadback::into_buffer` and read its bytes with `as_ref()`. Dropping the
destination returns its slot. The pool can be dropped independently.

### Publishing Independent Pages

Use [`KernelPagePool`][pages] to own state in independently replaceable groups of arrays. Create `pool` with
`KernelPagePool::new(pages)?`, supplying one pair of key and value arrays per block of tokens. For each request, specify
`KernelPageAccess::Read` for the shared prefix and `KernelPageAccess::Replace` for the private tail, each with its
expected page generation. Both types come from `ryft::kernels`.

Pass the catalog selection, page accesses, remaining inputs and your launch callback to `pool.submit`. Ryft prepends the
old page arrays in access order and checks the page generations, input count, types and placement before launch. The
remaining inputs can come from an existing vector or any collection that yields an exact-size iterator. For a fixed
number of inputs, an array avoids allocating a separate vector. Use `[]` when the pages supply all inputs.

```rust
let submission = pool.submit(selection, &accesses, [packet, weights], launch)?;
```

While this `KernelPageSubmission` is pending, other calls can read the same prefix and reserve different tails.

For grouped calls, `KernelPageUpdate::commit_group([update_a, update_b], [Some(vec![tail]), None])?` publishes the first
request's one replacement and discards the second request. Every accepted replacement must match its original page
before any update becomes visible. For custom execution, `pool.reserve` acquires the same guards and `update.bindings()`
provides the ordered inputs. Keep the guards through the last access, including the drain of a canceled call.

Treat all bound pages as immutable. Suppose your callback returns the complete new tail in two private output arrays.
Then `let ((keys, values), update) = submission.r#await()?;` gives you the new tail and Ryft's `KernelPageUpdate`. Check
the result before calling `update.commit(vec![[keys, values]])?` to publish it. Dropping the update rejects it.
Canceling the submission drains the backend before releasing the reservations. The program generation and each page
generation advance independently.

## Varying the Work per Program

### Specializing a Kernel

To compute the average power, divide each square by the length of the signal and sum the contributions. The following
kernel computes each sample's contribution. It takes the element type and tile width as Rust generic arguments so you
can change either one without rewriting the kernel.

```rust
use ryft::{Array, ArrayElement, ProgramError, kernel};

#[kernel(requires = samples.shape()[0] > 0)]
fn contributions<T: ArrayElement, const WIDTH: usize>(
    #[input(data_type = T, rank = 1)] samples: &Array,
    #[output(data_type = T, shape = [samples.shape()[0]], tile = [WIDTH], boundary = masked)] output: &mut Array,
) {
    let [i] = output.tile_index();
    let tiles = samples.tiles([WIDTH]).pad(0);
    let tile = tiles.load([i]);
    let count = scalar::<T>(samples.shape()[0]);
    output.store(tile * tile / count);
}

fn main() -> Result<(), ProgramError> {
    let samples = Array::vector(vec![-2.0f32, 1.0, 3.0, -4.0, 5.0])?;
    let narrow = contributions::<f32, 2, _>(&samples)?;
    let wide = contributions::<f32, 4, _>(&samples)?;
    assert_eq!(narrow, wide);
    assert_eq!(narrow.elements::<f32>()?, vec![0.8, 0.2, 1.8, 3.2, 5.0]);
    Ok(())
}
```

The five contributions sum to 11, the average power of the signal. Changing `WIDTH` changes how many samples each
program handles. Width 2 needs three programs and width 4 needs two. Both give the same five contributions because each
program divides by the full signal length. The `requires` condition rules out an empty signal.

`samples.shape()[0]` supplies that length when Ryft builds the definition. The macro recognizes `scalar::<T>` and turns
the length into a rank-0 array for the division. The trailing `_` lets Rust infer the type of the supplied array. To see
the definition for `WIDTH = 4`, import `ryft::Typed` and call `contributions::definition::<f32, 4>(&samples.r#type())`.

### Specializing a Grid

If the amount of data to process varies but the buffer size stays fixed, give the grid a bounded extent. Here
`double_prefix` doubles the first two samples and leaves the other two untouched. It uses an `inout` parameter so the
untouched positions retain their input values. You can run this example with the same `ryft` dependency.

```rust
use ryft::{Array, DimensionBounds, DimensionVariable, Typed, kernel};

#[kernel(inline)]
fn double(values: &Array) -> Array {
    values + values
}

#[kernel(grid(i = symbolic(count)))]
fn double_prefix(#[inout(data_type = F32, rank = 1, block = [1], index = [i])] samples: &mut Array) {
    samples.store(double(samples.load()));
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let samples = Array::vector(vec![1.0f32, 2.0, 3.0, 4.0])?;
    let count = DimensionVariable::new("count", DimensionBounds::non_negative(Some(5))?);
    let definition = double_prefix::definition(&samples.r#type(), &count)?;
    let prefix = definition.specialize_grid(&[2])?;
    let result = prefix.interpret(vec![samples], 4)?;
    assert_eq!(result, [Array::vector(vec![2.0f32, 4.0, 3.0, 4.0])?]);
    Ok(())
}
```

You define the inline helper `double` and supply `count`. The macro reads `symbolic(count)` from the grid annotation and
generates only `double_prefix::definition` for this kernel. Pass one dimension variable per distinct symbolic name after
the array types. The upper bound 5 is exclusive. Calling `specialize_grid(&[4])` would double all four samples without
tracing `double` again. Supply one extent per grid axis, including repeated and fixed axes. Specialize the grid and any
prefetched scalars before verification. Array shapes and window sizes remain static.

If each call supplies a different count, use `grid(i = prefetch(count, samples.shape()[0]))` with a
`#[prefetch(data_type = U32)] count: &Array` parameter. The macro also generates the callable in this case. The
interpreter reads the count on each call, including a count of zero. For compilation, use `specialize_prefetch` with a
host value to fix the extent before staging the kernel.

## Communicating Across Devices

The next three examples use the host interpreter to simulate a group of devices. Choose a gather when every device needs
to read the whole input, a sum when corresponding elements count the same thing, or a multicast when each device
produces a different part of a shared result.

### Gathering Inputs Across Devices

Suppose each of two devices holds four samples of the same signal. Both need the full signal and its squares. Use
`#[input(gather = local, ...)]` to read the two vectors as one array. The kernel can use the same calculation for every
tile. Ryft handles which device owns each tile and returns the complete signal as the first output.

```rust
use ryft::{Array, Typed, kernel};

#[kernel(grid(i = 2))]
fn square_signal(
    #[input(data_type = F32, rank = 1)] local: &Array,
    #[input(gather = local, block = [4], index = [i])] signal: &Array,
    #[output(data_type = F32, shape = [8], block = [4], index = [i])] squares: &mut Array,
) {
    let tile = signal.load();
    squares.store(tile * tile);
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let first = Array::vector(vec![-2.0f32, 1.0, 3.0, -4.0])?;
    let second = Array::vector(vec![5.0f32, 0.0, -1.0, 2.0])?;
    let kernel = square_signal::definition(&first.r#type())?;
    let [left, right] = kernel.interpret([&[first], &[second]], 2)?;
    assert_eq!(left, right);
    assert_eq!(left[0].elements::<f32>()?, vec![-2.0, 1.0, 3.0, -4.0, 5.0, 0.0, -1.0, 2.0]);
    assert_eq!(left[1].elements::<f32>()?, vec![4.0, 1.0, 9.0, 16.0, 25.0, 0.0, 1.0, 4.0]);
    Ok(())
}
```

The macro generates a `PeerKernel` definition. Pass only local input types to `definition` and one slice of local inputs
per device to `interpret`. The gathered array concatenates the inputs along the first axis in rank order. The outputs
follow it in declaration order. By default, a window can span both shards. Each submission copies the remote shard
before any program reads it. A backend can run programs that use only local rows during the copy. For example, in a
matrix product, use the same row index for the window of the gathered input and the output tile. The program can then
multiply its own rows without waiting for the rest of the matrix.

To publish chunks during execution, add `chunk_elements = 1` to the annotation on `signal`. Each window must then be
non-empty, aligned and within one device's input. The window extent must divide the input extent on every axis. Each
contiguous run of elements in row-major order must cover whole chunks. For example, a `[2, 4]` window in a `[4, 8]`
shard covers two runs of four elements, so it can use four-element chunks. The number of elements per chunk and the
number of chunks per window must both be powers of two.

If a remote window is still arriving, the program can read the original input directly from the other device. For a
kernel that needs only the remote values, use `peer = local` in place of `gather = local` and index within one shard.
That form returns only the declared outputs. You can stage several peer inputs together by setting `chunk_elements` on
each reference. Each has its own copy and flags, even if two references read the same source. The program checks every
staged window once. If any window is still arriving, it reads all the staged inputs directly from the other device. A
gather cannot be combined with other staged inputs.

To run the same calculation on four devices, add `ranks = 4` to the annotation on `signal`, use `grid(i = 4)` and set
the output shape to `[signal.shape()[0]]`. Pass four slices of local inputs to `interpret` and set its program limit to
four. Each device receives the same sixteen samples in the order you supplied the slices, followed by the sixteen
squares. Groups of three to eight devices support a single unchunked gather. Chunked copies require a pair.

For a ring of four devices, use `#[input(peer = local, ranks = 4)]` to read the previous rank's input and
`#[output(peer, ...)]` to write a result on the next rank. Rank zero reads rank three's input and writes rank one's
result. Each input stays immutable and each output has one writer. On three or more devices, a ring cannot share a
kernel with a gather, sum or multicast output.

### Summing Inputs Across Devices

Suppose each device counts events in the same four bins. To find how many events the other devices counted, read the
elementwise sum with `#[input(sum = local, ranks = 4)]` and subtract the local counts.

```rust
use ryft::{Array, Typed, kernel};

#[kernel]
fn other_counts(
    #[input(data_type = U32, rank = 1)] local: &Array,
    #[input(sum = local, ranks = 4)] total: &Array,
    #[output(data_type = U32, shape = [local.shape()[0]])] counts: &mut Array,
) {
    counts.store(total.load() - local.load());
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let first = [Array::vector(vec![10u32, 0, 0, 0])?];
    let second = [Array::vector(vec![0u32, 2, 0, 0])?];
    let third = [Array::vector(vec![0u32, 0, 1, 0])?];
    let fourth = [Array::vector(vec![0u32, 0, 0, 4])?];
    let kernel = other_counts::definition(&first[0].r#type())?;
    let results = kernel.interpret([&first, &second, &third, &fourth], 1)?;
    assert_eq!(results[0], [Array::vector(vec![0u32, 2, 1, 4])?]);
    assert_eq!(results[3], [Array::vector(vec![10u32, 2, 1, 0])?]);
    Ok(())
}
```

Every device reads the same total, `[10, 2, 1, 4]`. Device zero subtracts its own ten events in the first bin, leaving
`[0, 2, 1, 4]`. Device three subtracts four from the last bin instead and gets `[10, 2, 1, 0]`.

The sum includes every device's contribution. It keeps the shape and type of `local` and wraps modulo 2³² for both `I32`
and `U32`. Supply one non-empty, unsharded, dense row-major array per device. The group can have two to eight devices
and defaults to two when `ranks` is omitted. The sum must be the only peer binding. The kernel can use it directly
without scheduling a separate reduction, and each device receives only the declared outputs.

### Sharing an Output Across Devices

Suppose the devices count different bins. Each device can write its own counts into a distinct range of the same result
on every device. Use `multicast` on a single output and declare the shape of one device's shard. For example, if each of
two devices has counts for four bins, each receives eight counts.

```rust
use ryft::kernels::PeerSignal::Multicast;
use ryft::kernels::PeerStep::{Run, Signal, Wait};
use ryft::{Array, Device, DeviceMesh, LogicalMesh, MeshAxis, MeshAxisType, Typed, kernel};

#[kernel]
fn publish_counts(
    #[input(data_type = U32, rank = 1)] local: &Array,
    #[output(multicast, data_type = U32, shape = [local.shape()[0]])] counts: &mut Array,
) {
    counts.store(local.load());
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let first = [Array::vector(vec![10u32, 0, 1, 0])?];
    let second = [Array::vector(vec![0u32, 2, 0, 4])?];
    let kernel = publish_counts::definition(&first[0].r#type())?;
    let results = kernel.interpret([&first, &second], 1)?;
    let counts = Array::vector(vec![10u32, 0, 1, 0, 0, 2, 0, 4])?;
    assert_eq!(results, [vec![counts.clone()], vec![counts]]);

    // Each rank sends one signal to both ranks, then waits until both writes are visible.
    let steps = [Run, Signal(&[Multicast { semaphore: 0, count: 1 }]), Wait { semaphore: 0, count: 2 }];
    let logical_mesh = LogicalMesh::new(vec![MeshAxis::new("device", 2, MeshAxisType::Manual)?])?;
    let mesh = DeviceMesh::new(logical_mesh, vec![Device::new(0, 0), Device::new(1, 0)])?;
    let protocol = kernel.verify_protocol(&mesh, [&steps, &steps])?;
    assert_eq!(protocol.interpret([&first, &second], 1)?, results);
    Ok(())
}
```

Each device must initialize its entire shard with stores. No kernel body can read the output. After all devices finish
successfully, every device receives the concatenation along the first axis in rank order. Other outputs stay local. Use
`ranks = N` for groups of up to eight devices. The shard must be a non-empty `I32` or `U32` array of positive rank. The
multicast output must be the only peer binding.

Use [`verify_protocol`][peers] to check when each rank can read the completed array. The order of the devices in the
mesh determines their ranks. Each rank runs the whole body once. Every semaphore starts at zero on every rank. A
multicast increments the same semaphore on every rank, including the sender. Moving `Signal` before `Run` still balances
both counters, but the verifier rejects the resulting race because a signal could reach the other rank before the sender
wrote its four bins.

A batch of signals publishes all prior writes to its destinations without requiring a particular arrival order. `Wait`
consumes its count and leaves any surplus for a later wait. `Observe` checks the same threshold without consuming it.
Here, waiting for just one signal would be insufficient because each rank could satisfy that wait with its own signal.

After a window is initialized, `Load` and `Store` can copy its elements between ranks. `MulticastStore` writes to every
device, and `LoadReduce` combines the same window on all devices into a local output. A transfer can also read a local
input of the kernel, which needs no signal. For example, `PeerWindow::new(1, 4)` selects the start of the second shard
in `counts`. The first argument is the parameter index in the kernel declaration, and the offset counts elements.
Overlapping writes and reads on different ranks require a signal and wait between them.

The returned `PeerProtocol` runs on the host with `interpret` and also describes a device launch. It provides the steps
of each rank and the resolved transfers. Each backend checks the device links and operations it supports. An ordinary
kernel launch uses its own synchronization.

In XLA, pass the verified protocol and local inputs to [`KernelStagingContext::stage_peer_protocol`][xla-staging] inside
a `shard_map` over the protocol's manual axis. Each rank runs its local kernel once. XLA exchanges the requested windows
of the results, which you can pass directly to the next kernel.

An explicit Mosaic GPU kernel can also exchange values in the middle of its body. For example, a kernel can compute a
partial sum on each device, add the partial sums of all devices and continue with the total. Values in registers, shared
memory and tensor memory remain available, so the kernel does not have to load its inputs again.

```text
  body     write `partial` ─► exchange ┐                                       ┌► read `total`
                                       │                                       │
  steps    Run ────────────────────────┴► signal ─► wait ─► add the partials ──┴► Run
```

The body calls [`ExplicitKernel::exchange`][mosaic-exchange] with the outputs it publishes and the outputs it receives.
Each rank then needs one `Run` for every part of the body, with the usual steps in between. The verifier checks that
these steps completely fill the received outputs before the body reads them. Such a kernel runs natively on two to eight
devices through a `PeerKernelBinding`. XLA collectives cannot run inside a body, so `stage_peer_protocol` rejects it.

The devices can belong to several processes if each GPU can map the others' memory directly, for example over NVLink
within one machine. With Mosaic GPU, both `bind_peers` and `bind_multimem_peers` then require collective memory for
the outputs and synchronization counters. A rank can access another rank's outputs only. To share an input, first
publish it in an output or use XLA collectives between kernel calls.

When a kernel has a single exchange point, it can publish and receive the same peer output. Each rank first writes the
next rank's buffer. The protocol must order those writes before that rank resumes. From then on each rank can read its
own buffer, which contains the tile from the preceding rank. This requires a verified protocol and excludes transfer
steps involving the buffer.

The unsafe `unverified_protocol` constructor opts out of the dependency proof for one explicit launch plan. It still
checks rank counts, memory bounds, semaphore counts and progress. The caller must ensure that each launch orders
conflicting accesses and publishes writes before readers use them. The protocol reports `is_verified() == false`,
the host interpreter refuses it, and automatic selection never chooses it.

## Compiling and Verifying a Kernel

### Choosing a Schedule

A tile width changes how many programs run and which elements they own. A [`KernelSchedule`][compiler] gives the
compiler hints about how to execute those programs. Here `schedule` is a helper you write to reuse the same hints across
tile widths. This example compiles one vector addition twice with [Mosaic GPU][mosaic]. It uses the `mosaic` feature of
`ryft` and the native MLIR libraries described [above](#compiling-the-same-kernel).

```rust
use std::num::NonZeroUsize;

use ryft::kernels::{KernelCompiler, KernelCompilerConfiguration, KernelSchedule};
use ryft::mosaic::kernels::gpu::{Compiler, Options, Target};
use ryft::{ArrayType, DataType, kernel};

#[kernel(requires = left.shape()[0] == right.shape()[0])]
fn tiled_add<const WIDTH: usize>(
    #[input(data_type = F32, rank = 1)] left: &Array,
    #[input(data_type = F32, rank = 1)] right: &Array,
    #[output(data_type = F32, shape = [left.shape()[0]], tile = [WIDTH], boundary = masked)] output: &mut Array,
) {
    let [i] = output.tile_index();
    let left_tiles = left.tiles([WIDTH]).pad(0.0);
    let right_tiles = right.tiles([WIDTH]).pad(0.0);
    output.store(left_tiles.load([i]) + right_tiles.load([i]));
}

const fn schedule(stages: NonZeroUsize) -> KernelSchedule {
    KernelSchedule::new().with_pipeline_stages(stages).with_maximum_scratch_bytes(4096)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    const ONE_STAGE: KernelSchedule = schedule(NonZeroUsize::new(1).unwrap());
    const EIGHT_STAGES: KernelSchedule = schedule(NonZeroUsize::new(8).unwrap());
    let vector = ArrayType::new_static(DataType::F32, [1003]);
    let definition = tiled_add::definition::<256>(&vector, &vector)?;
    let verified = definition.verify()?;
    let compiler = Compiler;
    let target = Target::new(12, 1)?;
    let options = Options::default();
    let mut trials = std::collections::HashSet::new();
    for schedule in [ONE_STAGE, EIGHT_STAGES] {
        let report = compiler.report(&verified, &target, &options, &schedule);
        let code = compiler.code_generation_key(&target, &options, &report)?;
        trials.insert(report.tuning_key(code).expect("Mosaic supports this schedule"));

        let compiled = verified.compile(&compiler, &target, &options, &schedule)?;
        assert!(!compiled.module().is_empty());
        assert!(compiled.shared_memory_bytes() <= 4096);
    }
    assert_eq!(trials.len(), 1);
    Ok(())
}
```

Why is there only one timing trial? Mosaic GPU ignores the stage count for this addition, so both requests produce the
same tuning key. Mosaic GPU reported 3,104 bytes of shared memory for each schedule even though the kernel declares no
scratch. The 4,096-byte budget permits both compilations. A budget of zero rejects them.

Both schedules also describe the same computation, so the kernel's semantic key stays the same. If you change `WIDTH`
from 256 to 128, the grid grows from four programs to eight, changing that key.

Mosaic GPU implements `KernelCompiler` for several extension types. The verified kernel tells Rust which implementation
to use for `compiler.report(...)`. All extensions share one [`KernelCompilerConfiguration`][compiler] implementation.
Import that trait to call either key method directly on the compiler, without choosing an extension.

When comparing schedules for the same verified kernel, choose a key according to what you want to reuse.

- `compiler.configuration_key(&target, &options, &schedule)` identifies the compiler, target, options and requested
  schedule. The two stage counts give different keys. After admission, use this key together with the kernel's semantic
  key and the runtime's ABI and plugin requirements to check whether you can reuse a compiled artifact.
- `compiler.code_generation_key(&target, &options, &report)` uses the existing `KernelCompilerReport`. The report
  records which choices affect this kernel, so the compiler can compute the key without inspecting the body again.
  Mosaic GPU ignores both stage counts for this addition and returns the same key. Compilers that cannot prove two
  choices equivalent return the full configuration key by default.
- `report.tuning_key(code)` combines that code generation key with the effective schedule and requested scratch limit.
  Both stage counts give the same `KernelTuningKey`, so one timing trial suffices. If you lower the limit to zero,
  Mosaic rejects it and `tuning_key` returns `None`. Check each request with rejected or unreported settings
  independently, even when both keys are absent.

If the stage count is mandatory, call `report.require_applied("pipeline_stages")?` before accepting a candidate. This
check rejects both schedules for the addition. Call `KernelCompiler::admit` separately to check target support and
resource limits before reusing a compiled artifact.

#### Pipeline and Worker Hints

Pipeline stages, buffering depth and producer warp count each take a `NonZeroUsize`. On Mosaic GPU,
`with_buffering_depth` limits the number of outstanding `cp.async` groups per thread to a value from 1 to 8. The default
is one. This limit has no effect on kernels without those copies, including kernels that use only the Tensor Memory
Accelerator for transfers. In a supported matrix pipeline, `with_producer_warps` requests whole warps dedicated to
issuing copies while a separate warp issues matrix operations. Omitting the hint leaves the choice to the compiler.

[Triton][triton] ignores the producer warp count, rejects the buffering hint and accepts 1 through 8 pipeline stages,
defaulting to two. [cuTile][cutile] ignores all three hints and rejects explicit scratch budgets, including zero. A
different configuration key alone does not establish that execution will be faster.

Use `with_persistent_workers` with a `NonZeroUsize` to request an upper bound on physical workers per launch. A compiler
that applies this hint statically distributes independent programs across those workers. Each worker can execute several
programs in sequence, each with its original grid coordinates. The bound does not guarantee simultaneous residency or
provide synchronization.

Compilers may ignore the hint, as Triton does. When the bound is mandatory, check the compiler report with
`report.require_applied("persistent_workers")?`. For peer compilers without a local report, inspect the artifact's
launch dimensions. For example, cuTile can reuse workers across tiles in a gathered matrix product. It launches at most
one worker per eligible tile even when the requested bound is larger.

### Verifying Larger Grids

Ryft can check many tiled kernels without visiting every grid point. For example, `#[kernel(grid(task = cyclic(4, 3)))]`
assigns twelve independent tiles to four workers. Use `index = [task]` to select the tile. Worker zero handles tiles 0,
4 and 8. Each round covers four consecutive tiles, so Ryft can prove coverage and disjointness by checking the strides
and the final window. The body sees the same `task` as the mappings. You can express the same assignment with
`grid(worker = 4, step = sequential(3))` with `task = step * 4 + worker`.

For two tiles per worker per round, use `cyclic(4, 3, 2)`. Worker zero now handles pairs `(0, 1)`, `(8, 9)` and
`(16, 17)`. The grid has a parallel axis `task`, a sequential axis `task.round` and, for chunks larger than one, a
sequential axis `task.offset`. The offset varies fastest in the task index. Use positive worker and chunk counts. Zero
rounds give an empty grid. For `n` tasks use `n.div_ceil(workers * chunk)` rounds and mask partial windows. Every slot
executes the body, so guard any effects outside those windows. Each worker must be able to finish independently, even
when it runs alone. Round and offset order are independent. For example, with `cyclic(1, 2, 2)`, tasks 1 and 2 have
coordinates `(0, 0, 1)` and `(0, 1, 0)`. Neither must run before the other.

For flat bodies with in-bounds windows, use `definition.interpret_random_interleavings` to explore instruction orders on
the host. Pass a recorded `run.order()` to `definition.interpret_interleaving(inputs, &options, run.order())` to
reproduce a failure. Each entry selects one grid point by its row-major index in the expanded grid and runs its next
instruction. Ryft checks the entire order, including sequential predecessors and replay limits, before execution. If
execution fails, the result retains the complete order and the trace up to the failure.

If verification needs to examine more points than the default budget allows, it returns
`KernelInitializationError::QualificationLimit`. In `definition.verify_with_limit(maximum_programs)`, you supply the new
budget as a `usize`.

When you trace a function that calls `square_samples`, Ryft records the kernel call in the surrounding program. To run
it with the [`ryft::xla` API][xla-kernels], enable the `xla` feature and pass a `KernelCompilerBinding` in
`CompilationOptions`. You supply the compiler, target, options, schedule and verification budget, along with the adapter
that turns the compiler output into an XLA custom call. The session needs a matching runtime to launch it.

### Customizing a Call

In the [first example](#example), suppose you want to check the kernel using a budget of three programs. Add the
following lines after the assertion in `main`.

```rust
let (definition, input, finish) = square_samples::prepare(&samples)?;
let checked = finish(definition.interpret(vec![input], 3)?)?;
assert_eq!(checked, squares);
```

Pass arguments to the generated `prepare` function in the same order as the ordinary call. It builds the same definition
and returns owned inputs with their placements. Inputs and `inout` values appear in declaration order, followed by
prefetched scalars. One array arrives directly, several as a tuple and none as `()`.

You can inspect or serialize the definition and call your own function with those inputs. Pass the resulting vector of
output and `inout` values to the `finish` closure returned by `prepare`. It checks the count and placed types in
declaration order and returns the same result type as the ordinary call.

Import `ryft::kernels::KernelCallContext` to call a definition directly. Use an explicit context such as an XLA session
or the tracing context passed to your closure by `ryft::xla::trace_with_context`. Pass your inputs in binding order to
`context.call_kernel(&definition, &inputs)` for ordinary values or `context.call_projected_kernel(&definition, &inputs)`
for projected arrays. The context must support the definition's extension family.

### Differentiating a Call

For the [square kernel](#example), `definition.verify()?.jvp(&[0])?` builds a kernel that takes the samples and a
direction and returns both the squares and their directional derivatives. Each grid point computes both tiles, using the
same windows as the original kernel. [`VerifiedKernel::jvp`][differentiation] numbers the inputs in call order. Pass all
original inputs, then the tangents in selection order. Integer arrays need no tangent.

For reverse mode, `definition.verify()?.pullback(&[0], &[0])?` maps the samples and the cotangents of the squares to the
cotangents of the samples. Every grid point stores the cotangent of the tile that it loaded in the original kernel. If
several grid points load the same element (e.g., of a weight), then their cotangents add up. This can take several
kernels and a sum of their outputs. The returned `KernelTranspose` lists the kernels and applies the whole computation
to host arrays or in an XLA context. The differentiated kernel can also accumulate its output along a sequential grid
axis, such as a tiled matrix product, if the steps after the first one only add to the output. The
[differentiation module][differentiation] explains how cotangents add up and lists the supported kernels.

When you write the loop that accumulates the cotangents yourself, use `inline_pullback_for_accumulation` to
differentiate one tile inside the loop. See
[Inlining a Tile Pullback](https://platanios.ai/ryft/kernels/using-kernels-in-programs.html#inlining-a-tile-pullback)
for the order of the inputs, saved outputs and cotangents.

To differentiate a whole function on the host, trace it with `TracingContext<ArrayIrValue<Array>, KernelOperation>`
without an extension. For example, when you sum the squares, reverse mode supplies a weight of 1 for each square and the
first sample, `-2`, receives a gradient of `-4`. Taking the mean of the five squares changes the weight to `0.2` and
the gradient to `-0.8`. Forward mode, linearization and reverse mode derive kernels automatically both on the host and
in XLA. The guide has a [complete gradient and a table of the supported kernels][kernel-gradients].

Specialize scalar prefetch values first. Supply a rule for an `inout` parameter, which aliases an input and an output,
and for operations that only one kernel compiler defines. Use `composite` around a call to let the derivative rules
call kernels themselves. On the host these composites belong in the enclosing program and cannot be serialized. In
XLA you can also use a [projected composite][rules] or attach a rule or pure fallback with
[`ryft::xla::KernelStagingContext`][xla-staging].

## Loops and Pipelines

### Choosing a Loop

Use `for i in 0..N` to stage one body with a scalar `I64` index. If a runtime value determines when to stop, use a
[bounded `while` loop][loop]. For instance, the [paged attention kernel][paged-kernels] processes only the pages needed
by a group of queries. This smaller host example counts how many pages it would visit for one split. Each page holds 16
tokens. With 19 live tokens, the first page is full and the second holds the last three tokens.

```rust
use ryft::{Array, kernel};

#[kernel]
fn pages_visited(
    #[input(data_type = U32, rank = 1)] table: &Array,
    #[input(data_type = U32, rank = 0)] length: &Array,
    #[output(data_type = U32, shape = [])] count: &mut Array,
) {
    let mut slot = 0u32;

    #[specialize]
    if table.shape()[0] > 0 {
        #[bound(table.shape()[0])]
        while slot * 16u32 < length.load() {
            slot += 1u32;
        }
    }

    count.store(slot);
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Allow three page slots and vary the number of live tokens at runtime.
    let table = Array::vector(vec![2u32, 0, 1])?;
    assert_eq!(pages_visited(&table, &Array::scalar(19u32)?)?, Array::scalar(2u32)?);
    assert_eq!(pages_visited(&table, &Array::scalar(0u32)?)?, Array::scalar(0u32)?);
    assert_eq!(pages_visited(&table, &Array::scalar(49u32)?)?, Array::scalar(3u32)?);

    // With an empty table the kernel omits the loop entirely.
    let empty = Array::vector(Vec::<u32>::new())?;
    assert_eq!(pages_visited(&empty, &Array::scalar(0u32)?)?, Array::scalar(0u32)?);

    Ok(())
}
```

The number of slots sets the upper bound on the page count, so this kernel needs only the shape of the table. The
attention kernel also reads the physical page number from each live slot. Its table has two more dimensions for the row
and split, so its bound is `table.shape()[2]`. The bound must be positive. The `#[specialize]` branch omits the loop for
an empty table.

With zero tokens, the first predicate is false and the kernel stores zero. With 49 tokens, a fourth page would be
needed, but the loop reaches its bound and returns three without testing the predicate again. Validate lengths against
capacity before processing real data and ensure the token offsets fit in `U32`. Initialize any required outputs even
when the body never runs. If a counter comparison proves that the body runs at least once, a write on its first
iteration can initialize an output. For example, a loop starting with `step = 0u32` and testing `step < 3u32` can
initialize a scalar output with `output.store(step)`. A copy started in a loop body must finish in that body.

For an explicit trace, [`KernelContextExtension::while_loop`][authoring] takes the bound, an optional pipeline depth,
the initial state and two closures. Pass `None` to inherit the kernel schedule or `Some(stages)` to override it for
this loop. One stage disables lookahead.

Ryft traces the predicate and body once each in separate contexts. Both receive the current state in the same order.
Return a scalar Boolean from the predicate and the next state from the body. Each state slot keeps its type, and each
reference must still identify the same allocation.

### Accumulating Matrix Products

Start with a range loop when both inputs have a leading tile axis. For example, given `BF16` inputs with shapes
`[tiles, 8, 16]` and `[tiles, 16, 16]`, each step adds an `F32` matrix of shape `[8, 16]` to the result. The
[loops example][loops-example] completes this and the following loops into kernels and runs them on the host.

```rust
let mut total = zeros::<f32>([8, 16]);
for i in 0..left.shape()[0] {
    let a = left.dynamic_index(0, i).load();
    let b = right.dynamic_index(0, i).load();
    total += a.dot::<f32>(b);
}
output.store(total);
```

Ryft traces the body once. Each dot starts from zero and the addition uses its rounded result. This ordering matters
when large products cancel within one tile. Mosaic GPU can keep the loop index in a register and reuse the storage for
`total` when the update is its only use. Reading the old total elsewhere in the body preserves that value.

Compilers can query `VerifiedKernel::counted_loop` for the position of the induction variable and the range it visits.
For example, if the loop visits indices 0 through 3, the range is `0..4` and the index has value 4 on exit. The
exclusive end gives the final value even if the iteration bound cuts the loop short. If the proof fails, execute the
original bounded loop including its predicate effects.

### Pipelining a Few Tiles

For a small, fixed number of rows, start copying the next row before computing with the current one. The following
kernel sums each column of a matrix with at most eight rows. The bound limits the number of iterations traced into the
program. Each iteration counts toward the definition's shared limit of 1,024 unrolled iterations.

```rust
use ryft::{Array, ProgramError, kernel};

#[kernel]
fn column_sums(
    #[input(data_type = F32, rank = 2)] matrix: &Array,
    #[output(data_type = F32, shape = [matrix.shape()[1]])] output: &mut Array,
) {
    let mut sums = zeros::<f32>([matrix.shape()[1]]);

    #[pipeline(8)]
    for (_, row) in matrix {
        sums += row;
    }

    output.store(sums);
}

fn main() -> Result<(), ProgramError> {
    let matrix = Array::matrix(3, 2, vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0])?;
    assert_eq!(column_sums(&matrix)?, Array::vector(vec![9.0f32, 12.0])?);
    Ok(())
}
```

Ryft copies `[1, 2]` and `[3, 4]` into separate scratch buffers. It waits for the first copy, adds `[1, 2]` to `sums`
and reuses that buffer for `[5, 6]`. The next two additions bring the total to `[4, 6]` and then `[9, 12]`. An empty
matrix needs no buffer, and one row needs only one. To compare with serial loads, replace the loop and its attribute
with the following code.

```rust
#[unroll]
for i in 0..matrix.shape()[0] {
    sums += matrix.index(0, i).load();
}
```

Use `(i, row)` to access the static row index in a pipeline. Supply a read-only input or a static view of one. Every
copy needs a fully valid tile. For a padded window, select the valid prefix and read the tail separately with `load_or`.
With the [explicit tracing API][authoring], call `context.tile_pipeline(&matrix, 8, None, consume)` for the same
two-stage pipeline. Pass `Some(n)` to choose a different positive stage count. Both forms issue copies and wait in the
current program and region. A compiler may serialize these operations, so measure the effect of buffering on the
intended device.

### Coordinating Multiple Inputs

A tuple of sources advances one step at a time. Each step waits for every copy in that group. For example, a matrix
product can advance along the columns of the left matrix and the rows of the right matrix.

```rust
let mut total = zeros::<f32>([128, 128]);
#[pipeline(32, stages = 3, results = 2)]
for (_, (a, b)) in (left.chunks(1, 128), right.chunks(0, 128)) {
    let product = a.dot::<f32>(b);
    total += product;
}
output.store(total);
```

Here the mapped input shapes are `[128, K]` and `[K, 128]`. Each stream yields up to 32 complete tiles, so `K` must be a
multiple of 128 no larger than 4,096. The pipeline reserves up to three pairs of input buffers. Its first statement
produces an immutable array using only the current tiles and static indices. Once two products are pending, the consumer
adds the oldest to `total`. It drains the remaining products in order. The compiler may overlap a copy, a product and an
addition without changing which additions round separately.

Omit `results` to use the input tiles throughout the body. For a source without `chunks` the leading axis supplies the
step count and disappears from each tile. Sources can have different ranks, shapes and element types. The step counts
must agree. Windowed pipelines accept groups of leading-axis streams without explicit result buffering.

The tracing API accepts `TileStream::rows`, `TileStream::chunks`, `TileStream::blocks`, `TileStream::dynamic_blocks` and
`TileStream::indexed` in `KernelContextExtension::tile_pipeline_group` and `tile_pipeline_map`. Use `tile_pipeline_map`
for separate producer and consumer closures and `tile_pipeline_group_loop` for windowed groups of leading rows. Use
`tile_pipeline_phases` to run several groups in sequence over the same slots, so that releasing an input of one phase
can start a copy for the next.

Use block coordinates when the streams follow different paths. For example, a matrix product can traverse one row of
blocks in the left input and one column in the right. Each pair of blocks has a contraction width of 32.

```rust
let left = TileStream::blocks(&a, &[64, 32], &[[1, 0], [1, 1], [1, 2]]);
let right = TileStream::blocks(&b, &[32, 64], &[[0, 2], [1, 2], [2, 2]]);
```

The first step reads `a[64..128, 0..32]` and `b[0..32, 128..192]`. Each stream can repeat or skip blocks. The tracer
checks that every block fits before staging any of the copies.

When the coordinates come from input data, put the tile axes first. With a source of shape `[pages, heads, 64, 32]`,
`TileStream::indexed(&source, &indices)` selects a `[64, 32]` tile per pair of scalar index tracers in `indices`. For
example, `[[page.clone(), first], [page, second]]` reads two heads from the same page. Each negative index counts from
the end of its axis once, then each coordinate clamps to the valid range. `TileStream::dynamic_blocks` also takes
runtime coordinates, but it keeps the rank of the source and reads elements outside the source as zero.

Use `stream.with_release_delay(1)` to keep the stream's slot for one more step. With three stages, both streams
initially copy steps zero through two. A stream with the default delay can start copying step three after step zero
finishes. The delayed stream starts that copy after step one finishes. The delay must be smaller than the stage count.
In `tile_pipeline_map` it counts calls to the producer, independently of the pending results.

### Carrying State Across Tile Windows

To group ordinary loads without allocating scratch buffers, use `#[unroll(N)]` on a bounded loop. For example, a matrix
product can trace two consecutive products and their additions together. Given tile views of the two inputs and a static
number of contraction tiles, the loop accumulates into `total`.

```rust
#[unroll(2)]
for k in 0..DEPTH_TILES {
    total += left_tiles.load([row, k]).dot::<f32>(right_tiles.load([k, column]));
}
```

The index stays a staged `I64` scalar. A shorter final group runs only the remaining steps. Each addition still uses the
previous total. The two products read independent tiles, so a compiler can load the second pair of tiles while computing
the first product. With the [explicit tracing API][authoring], call
`context.for_loop(0..DEPTH_TILES, Some(2), inputs, body)` to trace the same pairs. Pass `None` to trace one step
without spending the unrolling budget.

To favor reuse of a right tile across rows, declare `grid(row = grouped(ROWS, 2), column = COLUMNS)`. In row-major grid
order, the first two programs compute tiles `[0, 0]` and `[1, 0]`. Both read `right_tiles.load([k, 0])` at each step.
Each program still owns its own output tile. The positive group size must divide the static row count exactly. A group
size of one restores the ordinary grid. Grouping changes the grid order without imposing execution order or guaranteeing
that a tile stays in cache.

For a long reduction with explicit copies, use `window` to trace a fixed number of tiles inside a bounded loop. Given a
vector of row weights, the following loop accumulates a weighted sum.

```rust
let mut sums = zeros::<f32>([matrix.shape()[1]]);

#[pipeline(4096, window = 4, stages = 2)]
for (i, row) in matrix {
    sums += row * weights.dynamic_index(0, i).load();
}

output.store(sums);
```

The bound of 4,096 applies to the entire leading axis. The absolute row index `i` is a staged `I64` scalar. For 101
rows, the loop runs 25 times with four rows per window and once more for the final row. Only five rows count toward the
unrolling limit. The accumulator carries across windows. Every window waits for all its own copies, so each scratch
buffer is available again when the window repeats. Use a masked load for a partially valid tile. A shorter window still
consists of complete tiles.

Both `window` and `stages` take positive static integers. The `stages` argument controls how many scratch buffers rotate
within each window, capped at its row count. It defaults to two and also works without `window`. The compiler's
`buffering_depth` setting independently limits how many copy groups the device can leave outstanding. The corresponding
tracing functions are `KernelContextExtension::tile_pipeline_loop` and, for the fully unrolled form,
`KernelContextExtension::tile_pipeline`.

## Extending and Debugging Kernels

### Reusing and Extending a Kernel

- Write a [Rust helper][helper] to reuse arithmetic over arrays and dimensions. The helper runs while Ryft traces the
  body. For example, call `update(&source, &mut destination, value)` to give your `update` function a readable view, a
  writable view and a value. Ryft checks that a mutable borrow cannot overlap another argument.
- An [inline helper][inline] such as `double` above uses kernel syntax and infers the caller's `KernelExtension` family
  by default. Both kinds of helpers work inside a staged condition or loop. Calling a kernel inside another kernel would
  stage a nested launch, which verification rejects. Use `#[specialize]` on an `if` or `#[unroll]` on a bounded `for` to
  choose which helper calls run while tracing. A reference used only in an inactive static branch or an empty unroll
  adds no state to an enclosing staged loop. If you define an [inline helper named `power`][loop] with a constant
  exponent, list its path in `#[kernel(inline(power))]` and call it as `power::<2>(value)`. The macro infers the staging
  parameters. Other Rust paths keep their ordinary generic arguments.
- Call `window_mask()` on a view to get its validity mask. Given a readable view `source` and a writable view `buffer`,
  use `let token = source.slice([0..2]).copy_to(buffer.slice([2..4]));` to start a copy. Ryft returns a token so you can
  do independent work before calling `token.wait();`. Wait in the same region that started the copy. Leave the source
  unchanged and the destination untouched until the wait. Verification tracks both through aliases. A copy from a
  read-only window can select static indices and unit-stride slices while keeping the destination private. It must still
  fill the whole scratch slot.
- To update a matrix, declare `cache` as an `inout` parameter and supply a row index `index` and four new `values`.
  After `let row = cache.dynamic_index(0, index);` and `let tiles = row.tiles([4]);`, `tiles.load([1])` reads columns 4
  through 7 of the chosen row. The row must have at least 8 columns. Use `row.tiles([4]).pad(0)` if you want zeros for
  missing elements. A store such as `tiles.store([1], values);` clips writes at the edge and cannot establish full
  initialization of a write-only output. Negative dynamic indices count once from the end of the view, then the
  index is clamped to the view's bounds. Tile coordinates must be non-negative.
- To add contributions from parallel programs, pass an initialized `inout` array, declare
  `let tiles = totals.tiles([rows, columns]);` and call `tiles.atomic_accumulate([row, column], values);`. Each valid
  element receives a separate atomic addition. Programs may update overlapping tiles when every access to the parameter
  is an atomic addition. The order can vary, so floating-point sums can differ between runs.
- When the kernel only sums contributions into an `F32` parameter, use `tiles.reduce_sum([row, column], values);`
  or its alias `tiles.sum([row, column], values);`. Supply the initial sum as an `inout` array. Every access to
  this parameter must be a tile reduction, so the compiler can defer the additions until the kernel completes. Each
  contribution is added once per valid element. The order can vary. Additions round to nearest with ties to even and
  may flush subnormal inputs and results to signed zero.
- To call an operation defined by a compiler, select its operation family with `#[kernel(extension = E)]`. Replace `E`
  with a type that implements `KernelExtension`, such as `ryft::mosaic::kernels::gpu::GpuOperation`. If you name your
  kernel `matmul`, the macro generates only `matmul::definition`. Verify the resulting `KernelDefinition<E>` and compile
  it with a compatible compiler. For XLA, use `context.call_kernel` with
  [`KernelCompilerBinding::new_with_extensions`][xla-staging]. The [Mosaic GPU helpers][mosaic-helpers] `nvfp4_matmul`
  and `tmem_matmul` in the `GpuOperation` family can trace in nested regions. The compiler checks target support
  separately. On a supported architecture it can lower `tmem_matmul` in the entry region and in bounded loop bodies.
  Use `with_tmem_accumulator` to sum several products before loading the result. An inline helper selects the same
  family with `#[kernel(inline, extension = E)]`.
- For direct control over the grid, parameter mappings and tracing context, construct a `KernelCallOperation` and pass
  it to [`KernelDefinition::trace`][calls]. The resulting definition uses the same verification checks.

### Verifying an Extension

Generic code that accepts a [`KernelOperation`][operations], [`KernelDefinition`][calls], [`VerifiedKernel`][compiler]
or [`KernelCompiler`][compiler] for a family `E` must require `E: KernelExtension`. Portable kernels use
`NoKernelExtension` by default. Use `with_extension` to carry a portable operation into another family and
`map_extension` to convert an extension payload between families. Constructing a definition checks reference accesses
against the call boundary. Verification checks when extension operations read or write memory for a particular launch.

To check a region of `KernelOperation`s directly, call [`validate_kernel_body`][validation] with its
`KernelBoundaryContract`. A portable or masked swap returns the previous value of the selected view as its only output.
If the region neither uses nor returns this value, the `KernelReferenceSummary` classifies the swap as a store that can
omit the read. Extension operations keep their declared accesses. For ordinary programs, use
`RegionRef::reference_view_analysis` to check reference lifetimes and access paths.

### Diagnosing a Compiler Rejection

If verification passes but a compiler rejects an operation, inspect [`KernelCompilationError::Unsupported`][compiler].
It names the compiler, operation, requested behavior and missing capability. When `location` is present,
`location.instruction()` identifies the failing instruction even if the same operation occurs several times.
`location.provenance()` gives the recorded source locations, including enclosing helper calls. Locations can be unknown
and never change the kernel's semantic key. A target or schedule rejection can have no instruction at all. Inspect the
error's source for the original compiler diagnostic when available.

A missing native compiler is a separate `Unavailable` error. A compiler can verify its intermediate representation on a
host with no device compiler. To check an end-to-end result, compare the device outputs with the interpreter or an
independent calculation after the launch completes.

## Further Examples

- The [blocked matrix multiplication example][lib] uses a sequential grid axis to carry a running sum across tiles. The
  same guide covers the Rust syntax supported by `#[kernel]` and how to limit the work done by the verifier.
- The [cuTile example][cutile-example] runs the same kernel on the host and an NVIDIA GPU and compares the results.
- The [kernel rules example][kernel-rules] traces a square kernel with a forward derivative. From a Ryft checkout, run
  `cargo run -p ryft --example kernels_rules` with the default XLA feature.
- The [paged attention example][paged-decode] uses a [shared kernel][paged-kernels] for four query heads at a time.
  `paged_decode::definition::<0>` uses a fixed range with guarded loads. `paged_decode::definition::<1>` stops at the
  last live page. Compare both with `cargo test -p ryft --no-default-features --example kernels_paged_decode`.
- The [attention gradients example][attention-gradients] inlines a tile's pullback in a loop over queries. Run
  `cargo run -p ryft --no-default-features --example kernels_attention_gradients` to see how the forward and
  backward kernels can divide up the work differently. Append `-- --normalized` to reconstruct probabilities from
  log-sum-exp in the backward pass. Both versions compute the same quotient in the forward pass.
- The [prompt tree attention example][prompt-tree-attention] computes attention and all three input gradients for
  prompts with a shared prefix. Run `cargo run -p ryft --no-default-features --example kernels_prompt_tree_attention`
  to check the kernels against an independent calculation that follows each token's parent chain. Append `-- --mixed`
  to round queries, keys and values through `NVFP4` before the `BF16` products. The reference uses the same rounded
  inputs. Compare against the original inputs separately to measure the effect of quantization on gradients.
  On a B200, run `cargo run -p ryft --release --features mosaic,cuda-13 --example kernels_prompt_tree_attention --
  --cuda` for 256 channels per head. Append `--global` for 512 channels with `BF16` products. For native block-scaled
  products at 256 channels, append `--mxfp8` for eight bits, `--nvfp4` for four bits or `--nvfp4-fp8` to use four bits
  for the scores and eight bits for all other products.

[authoring]: https://docs.rs/crate/ryft-kernels/latest/source/src/authoring/mod.rs
[calls]: https://docs.rs/crate/ryft-kernels/latest/source/src/calls.rs
[compiler]: https://docs.rs/crate/ryft-kernels/latest/source/src/compilation.rs
[contracts]: https://docs.rs/crate/ryft-kernels/latest/source/src/contracts.rs
[cutile]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-cuda/README.md#cutile-compilation
[cutile-example]: https://docs.rs/crate/ryft/latest/source/examples/kernels/cutile.rs
[differentiation]: https://docs.rs/crate/ryft-kernels/latest/source/src/differentiation.rs
[execution]: https://docs.rs/crate/ryft-core/latest/source/src/compilation/functions.rs
[guide]: https://platanios.ai/ryft/
[guide-kernel-language]: https://platanios.ai/ryft/kernels/kernel-language.html
[helper]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-macros/README.md#calling-a-rust-helper
[initialization]: https://docs.rs/crate/ryft-kernels/latest/source/src/initialization.rs
[inline]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-macros/README.md#writing-an-inline-helper
[inputs]: https://docs.rs/crate/ryft-kernels/latest/source/src/inputs.rs
[interpretation]: https://docs.rs/crate/ryft-kernels/latest/source/src/interpretation.rs
[kernel-gradients]: https://platanios.ai/ryft/kernels/using-kernels-in-programs.html#differentiating-a-kernel
[kernel-rules]: https://docs.rs/crate/ryft/latest/source/examples/kernels/rules.rs
[lib]: https://docs.rs/crate/ryft-kernels/latest/source/src/lib.rs
[loop]:
  https://github.com/eaplatanios/ryft/blob/main/crates/ryft-macros/README.md#using-a-generic-helper-in-a-runtime-loop
[loops-example]: https://docs.rs/crate/ryft/latest/source/examples/kernels/loops.rs
[macros-lib]: https://docs.rs/crate/ryft-macros/latest/source/src/lib.rs
[mappings]: https://docs.rs/crate/ryft-kernels/latest/source/src/mappings.rs
[mosaic]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-mosaic/README.md
[mosaic-example]: https://docs.rs/crate/ryft/latest/source/examples/kernels/mosaic.rs
[mosaic-exchange]: https://docs.rs/crate/ryft-mosaic/latest/source/src/kernels/gpu/authoring/explicit.rs
[mosaic-helpers]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-mosaic/README.md#staging-gpu-operations
[operations]: https://docs.rs/crate/ryft-kernels/latest/source/src/operations.rs
[paged-decode]: https://docs.rs/crate/ryft/latest/source/examples/kernels/paged_decode/main.rs
[paged-kernels]: https://docs.rs/crate/ryft/latest/source/examples/kernels/paged_decode/kernels.rs
[pages]: https://docs.rs/crate/ryft-kernels/latest/source/src/pages.rs
[peers]: https://docs.rs/crate/ryft-kernels/latest/source/src/peers.rs
[pipeline]: https://docs.rs/crate/ryft-kernels/latest/source/src/pipeline.rs
[attention-gradients]: https://docs.rs/crate/ryft/latest/source/examples/kernels/attention_gradients.rs
[prompt-tree-attention]: https://docs.rs/crate/ryft/latest/source/examples/kernels/prompt_tree_attention/main.rs
[readback]: https://docs.rs/crate/ryft-kernels/latest/source/src/readback.rs
[rules]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-xla/README.md#kernel-rules
[ryft]: https://github.com/eaplatanios/ryft/blob/main/README.md
[ryft-core]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-core/README.md
[serialization]: https://docs.rs/crate/ryft-kernels/latest/source/src/serialization.rs
[serving-example]: https://docs.rs/crate/ryft/latest/source/examples/kernels/serving.rs
[square-samples-example]: https://docs.rs/crate/ryft/latest/source/examples/kernels/square_samples.rs
[transforms]: https://docs.rs/crate/ryft-kernels/latest/source/src/transforms.rs
[triton]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-triton/README.md#supported-contract
[validation]: https://docs.rs/crate/ryft-kernels/latest/source/src/validation.rs
[xla-kernels]: https://docs.rs/crate/ryft-xla/latest/source/src/kernels/
[xla-staging]: https://docs.rs/crate/ryft-xla/latest/source/src/kernels/staging.rs
[xla-sys-example]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-xla-sys/README.md#example
[xla-uploads]:
  https://github.com/eaplatanios/ryft/blob/main/crates/ryft-xla/README.md#uploading-inputs-for-a-prepared-kernel

#### License

<sup>
Licensed under either
<a href="https://github.com/eaplatanios/ryft/blob/main/LICENSE-APACHE">Apache License, Version 2.0</a> or
<a href="https://github.com/eaplatanios/ryft/blob/main/LICENSE-MIT">MIT license</a> at your option.
</sup>

<br>

<sub>
Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in this crate by you,
as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
</sub>
