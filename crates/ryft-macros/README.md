<p align="center">
  <img
    src="https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-macros-wordmark.svg"
    alt="ryft-macros" width="480">
</p>

---

<p align="center">
  Procedural Macros for Parameters, Operations, and Kernels
</p>

---

<p align="center">
  <a href="https://github.com/eaplatanios/ryft/actions/workflows/ci.yaml"><img
    src="https://github.com/eaplatanios/ryft/actions/workflows/ci.yaml/badge.svg?branch=main" alt="CI on main"></a>
  <a href="https://crates.io/crates/ryft-macros"><img
    src="https://img.shields.io/crates/v/ryft-macros.svg" alt="Crates.io"></a>
  <a href="https://docs.rs/ryft-macros"><img
    src="https://docs.rs/ryft-macros/badge.svg" alt="API Reference"></a>
  <a href="https://platanios.ai/ryft/"><img
    src="https://img.shields.io/badge/guide-platanios.ai%2Fryft-blue" alt="Guide"></a>
</p>

`ryft-macros` provides the procedural macros that [`ryft`][ryft] re-exports. You can use them to describe a model's
parameters, save and restore checkpoints, extend the operations Ryft supports, and write portable kernels. Two more
macros render diagrams in rustdoc and track changes to compiler sources.

| Macro                                     | Input             | What it does                                       |
|-------------------------------------------|-------------------|----------------------------------------------------|
| [`#[derive(Parameter)]`](#parameters)     | A struct or enum  | Treats each value as one leaf.                     |
| [`#[derive(Parameterized)]`](#parameters) | A struct or enum  | Lets Ryft visit and replace its parameters.        |
| [`#[derive(Checkpointable)]`][derive]     | A named struct    | Saves fields together and restores the struct.     |
| [`#[derive(Operation)]`](#operations)     | An operation enum | Forwards calls to the active variant's operation.  |
| [`#[capability]`](#capabilities)          | A trait           | Checks the trait and can delegate to member types. |
| [`#[kernel]`](#kernels)                   | A Rust function   | Traces a kernel or an inline helper.               |
| [`#[mermaid]`](#documentation)            | A documented item | Renders Mermaid diagrams in rustdoc.               |
| [`sources_sha256!`](#sources)             | Files and strings | Computes a SHA-256 digest at compile time.         |

The only dependency is `ryft`. Run `cargo add ryft --no-default-features` in a Cargo project to try the examples without
XLA. Each example with a `main` function stands on its own. Put it in `src/main.rs` and run `cargo run`. The
[documentation example](#documentation) uses `src/lib.rs` and `cargo doc`.

For a step-by-step introduction, read [Parameter Structures][guide-parameter-structures] in the [Ryft guide][guide].

## Parameters

A layer computes `y = wx + b`. Suppose you store each coefficient as an integer and a scale factor. How do you convert
the two coefficients to arrays, differentiate the layer, and tell which gradient belongs to which coefficient?

```rust
use ryft::{Array, Parameter, Parameterized, ProgramError, differentiate_at};

#[derive(Parameter)]
struct Quantized {
    value: i8,
    scale: f32,
}

#[derive(Clone, Parameterized)]
struct Layer<P: Parameter> {
    weight: P,
    bias: P,
}

fn main() -> Result<(), ProgramError> {
    let weight = Quantized { value: 8, scale: 0.25 };
    let bias = Quantized { value: 2, scale: 0.5 };
    let stored = Layer { weight, bias };

    // Each (value, scale) pair is one leaf.
    let paths = stored.parameter_paths().map(|path| path.to_string()).collect::<Vec<_>>();
    assert_eq!(paths, ["$.weight", "$.bias"]);

    // Convert each coefficient to a scalar array. w = 8 × 0.25 = 2 and b = 2 × 0.5 = 1.
    let layer = stored.try_map_parameters(|p| Array::scalar(f32::from(p.value) * p.scale))?;
    let x = Array::scalar(3.0f32)?;

    // Differentiate y = wx + b with respect to the layer, holding x fixed.
    let (y, gradients) = differentiate_at(layer)
        .with_captures(x)
        .value_and_gradient(|layer, x| Ok(layer.weight * x + layer.bias))?;

    // y = 2 × 3 + 1 = 7, ∂y/∂w = x = 3, and ∂y/∂b = 1.
    assert_eq!(y.elements::<f32>()?, vec![7.0]);
    assert_eq!(gradients.weight.elements::<f32>()?, vec![3.0]);
    assert_eq!(gradients.bias.elements::<f32>()?, vec![1.0]);
    Ok(())
}
```

### From Stored Coefficients to Gradients

[`#[derive(Parameter)]`][parameter] marks `Quantized` as a single _leaf_. Ryft passes the whole pair to the conversion
function, so it can multiply the integer by its scale. An `Array` is also a single leaf, regardless of how many elements
it contains.

[`#[derive(Parameterized)]`][parameterized] describes the _structure_ around the leaves. The generated
[`Parameterized<P>`][parameters] implementation visits `weight` and `bias` in declaration order. It can also rebuild a
`Layer` with a new leaf type. That lets `try_map_parameters` turn a `Layer<Quantized>` into a `Layer<Array>`.

`differentiate_at(layer)` uses the same structure to substitute tracers for the arrays and to put each derivative back
in its field. The input `x` stays fixed because `with_captures(x)` supplies it separately.

| Path       | Stored coefficient | Value in `layer` | Derivative  | Value in `gradients` |
|------------|--------------------|------------------|-------------|----------------------|
| `$.weight` | `8 × 0.25`         | `w = 2`          | `∂y/∂w = x` | `3`                  |
| `$.bias`   | `2 × 0.5`          | `b = 1`          | `∂y/∂b = 1` | `1`                  |

Set `x` to `Array::scalar(4.0f32)?`. In the assertions, expect `vec![9.0]` for `y` and `vec![4.0]` for the weight
gradient. The bias gradient stays at `1` because the coefficient of `b` in `wx + b` is always `1`.

### Nested Parameters

In a model with a `layers: Vec<Layer<P>>` field, the path to the first weight is `$.layers[0].weight`. The `$` denotes
the whole model. Use `named_parameters()` to visit paths and values together. `parameter_structure()` keeps metadata
such as a layer name and replaces each leaf with a placeholder. For an enum it preserves the active variant.

For a generic field such as `layers: S`, declare `S: Parameterized<P>` to visit the leaves inside `S`. The derive
recognizes this bound on the type parameter or in a `where` clause. When you map the leaves from `P` to `T`, the field
changes to `S::To<T>`. Without the bound, the derive treats `layers` as metadata.

The derive requires exactly one type parameter with the `Parameter` bound. The container must own its parameters, and
the structure with placeholders must implement `Clone`. If you rename the `ryft` dependency to `my_ryft`, put
`#[ryft(crate = "my_ryft")]` on the struct or enum to change the path used by the generated code.

The [parameter documentation][parameters] covers supported containers and their bounds. For example, a field of type
`(P, usize)` can mix a parameter with metadata. Inside `Vec<(P, usize)>`, the tuple itself would need to implement
`Parameterized<P>`. A derived struct with a named field for each part works in that case.

## Checkpoints

Run `cargo add ryft --no-default-features --features checkpoints` to use `#[derive(Checkpointable)]`. A model that
implements `Parameterized` can share a checkpoint with a JSON counter. This program checks which names a separate
inference program would use to load the model or the counter on its own.

```rust
use ryft::checkpoints::Context;
use ryft::{Array, Checkpointable, Parameter, Parameterized, ProgramError};

#[derive(Clone, Parameterized)]
struct Model<P: Parameter> {
    weight: P,
    bias: P,
}

#[derive(Checkpointable)]
struct TrainingState<P: Parameter> {
    #[checkpoint(name = "state")]
    model: Model<P>,

    #[checkpoint(json)]
    step: u64,
}

fn main() -> Result<(), ProgramError> {
    // Reuse the coefficients from the layer above and record the step separately.
    let model = Model { weight: Array::scalar(2.0f32)?, bias: Array::scalar(1.0f32)? };
    let training = TrainingState { model, step: 12 };

    // Inspect the entries that the default host context would save, without writing any files.
    let context = Context::default();
    let entries = training.checkpointables(&context);
    assert_eq!(entries.names().collect::<Vec<_>>(), ["state", "step"]);

    Ok(())
}
```

`#[checkpoint(name = "state")]` gives the model the standard name `state`. Remove that attribute and change the first
expected name to `model` to use the field name instead. The `step` entry keeps its own name and stores the counter as
JSON. The derive generates `checkpointables` for borrowed saves, `into_checkpointables` for background saves and
`checkpoint_loads` for restoring a `TrainingState`. See [deriving a mixed checkpoint][checkpoints] for the restore
inputs, including how to restore a data loader on each process.

## Operations

An operation describes an instruction in a program. A capability describes what you can ask a value to do. Ryft uses
different macros for these two parts of its API.

### Operation Families

A program can create a zero from an array type or a constant from a stored value. Wrap both instructions in an enum so
you can store them in one sequence and ask each for its name.

```rust
use ryft::{Array, ArrayType, ConstantOperation, Operation, ProgramError, Typed, Value, ZeroOperation};

#[derive(Clone, Debug, Operation)]
#[ryft(dispatch(partial_evaluation, batching))]
enum BackendOperation<V: Value<Type = ArrayType>> {
    Zero(ZeroOperation<ArrayType>),
    Constant(ConstantOperation<V>),
}

fn main() -> Result<(), ProgramError> {
    let value = Array::scalar(3.0f32)?;
    let zero = ZeroOperation::new(value.r#type().into_owned());
    let constant = ConstantOperation::new(value);

    let operations = [BackendOperation::from(zero), BackendOperation::from(constant)];
    assert_eq!(operations.map(|op| op.name()), ["zero", "constant"]);
    Ok(())
}
```

[`#[derive(Operation)]`][operation] generates a `From` conversion for each payload and forwards `name()` to the
operation inside the active variant. Both operations describe an `F32` scalar here. `ZeroOperation` needs only the
`ArrayType` to construct a zero, while `ConstantOperation` keeps the value `3`.

The derive also generates dispatch for interpretation. The `dispatch` attribute adds partial evaluation and batching.
Each operation supplies its own rules for these transformations.

### Capabilities

An `ArrayIrValue` can hold an array, a dimension, or a reference. Implement `double` once for arrays and let Ryft use it
when an `ArrayIrValue` holds an array.

```rust
use ryft::{Array, ArrayIrType, ArrayIrValue, ArrayType, Capability, ProgramError, capability};

#[capability(projection(ArrayIrType => ArrayType))]
trait Double<T = <Self as Capability>::Universe>: Capability + Sized {
    fn double(&self) -> Result<Self, ProgramError>;
}

impl Double<ArrayType> for Array {
    fn double(&self) -> Result<Self, ProgramError> {
        Ok(self + self)
    }
}

fn main() -> Result<(), ProgramError> {
    let value = ArrayIrValue::Array(Array::scalar(3.0f32)?);
    assert_eq!(value.double()?, ArrayIrValue::Array(Array::scalar(6.0f32)?));
    Ok(())
}
```

[`#[capability]`][capability] checks the trait declaration. The type parameter `T` defaults to the kind of value the
trait operates on, which Ryft calls its _universe_. This lets Rust distinguish the implementation for `ArrayType` from
the one for `ArrayIrType`.

`projection(ArrayIrType => ArrayType)` generates the second implementation. It extracts the array, calls your `double`
implementation, and wraps the result back in `ArrayIrValue::Array`. If the value holds a dimension or a reference, the
projection fails and `double()` returns an error.

## Kernels

Represent a sampled signal as a vector and write a kernel that squares each sample. You can check the kernel definition
before running it on any data.

```rust
use ryft::{Array, Typed, kernel};

#[kernel]
fn square_samples(
    #[input(data_type = F32, rank = 1)] samples: &Array,
    #[output(data_type = F32, shape = [samples.shape()[0]])] squares: &mut Array,
) {
    let values = samples.load();
    squares.store(values * values);
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let samples = Array::vector(vec![-2.0f32, 1.0, 3.0])?;

    // Build and verify the kernel using only the input type.
    let definition = square_samples::definition(&samples.r#type())?;
    definition.verify()?;

    // Run it on the actual samples.
    let squares = square_samples(&samples)?;
    assert_eq!(squares.elements::<f32>()?, vec![4.0, 1.0, 9.0]);
    Ok(())
}
```

### How the Kernel Call and Definition Work

By default, [`#[kernel]`][kernel] reads the input and output annotations and generates a callable and a module with the
same name.

- `square_samples::definition` uses the input type to determine the output shape and trace the body into a Ryft program.
  Here one program reads and writes the entire vector. You can verify the definition and pass it to a kernel compiler
  without supplying the samples.
- `square_samples(&samples)` builds the definition from its argument's type and runs it with the reference interpreter
  for concrete arrays. The caller supplies only the input. The `#[output]` parameter becomes the return value on
  success.

Changing `-2` to `-5` changes the first result to `25` and leaves the definition unchanged. Adding another sample
changes the input type and the output shape.

To control how a single call runs, start with `let (definition, input, finish) = square_samples::prepare(&samples)?;`.
For example, `finish(definition.interpret(vec![input], 1)?)?` runs the program with a verification budget of one and
checks the result. With XLA tracers, [forward differentiation][differentiation] computes the squares and their
directional derivatives in one kernel. Use [projected composites][rules] to supply a derivative or batching rule.

### Scheduling a Verified Kernel

To choose a schedule from the input shapes, write a Rust function that takes `&VerifiedKernel<'_>`. For example, the
following function budgets enough scratch for one copy of the `F32` input to `square_samples`:

```rust
use std::error::Error;

use ryft::kernels::{KernelSchedule, VerifiedKernel};

fn one_buffer(kernel: &VerifiedKernel<'_>) -> Result<KernelSchedule, Box<dyn Error>> {
    let samples = kernel.definition().operation().parameters()[0].referent_type();
    let count = samples.element_count()?.ok_or("expected a static sample count")?;
    let bytes = count.checked_mul(size_of::<f32>()).ok_or("scratch size overflow")?;
    Ok(KernelSchedule::new().with_maximum_scratch_bytes(bytes))
}
```

Call `let (definition, schedule) = square_samples::definition(&samples.r#type())?.scheduled(one_buffer)?;` to build
the definition, verify it and obtain the schedule. For the three samples above, `schedule.maximum_scratch_bytes()` is
`Some(12)`. The compiler can use less. Calling `square_samples(&samples)` still runs the portable kernel without
choosing a schedule.

You can also use `let schedule = one_buffer(&definition.verify()?)?;` with an existing definition. The
[attribute reference][kernel] explains how to use a backend's own schedule type and when to specialize the launch before
verification.

### Reusing a Kernel Definition

If the vectors in a stream all have the same type, you can trace the kernel once and reuse it for every vector.

Start with `let (definition, binder) = square_samples::specialize(&samples.r#type())?;`. Keep the binder with its
definition or compiled executable. For each new vector, `let (input, finish) = binder.bind(&samples)?;` checks the type,
layout, memory and sharding and returns the input and result checker without tracing again.

To compare implementations, `binder.contract("square", 1, environment, numerics)?` describes a versioned reference
computation with the binder's signature and updates. [Check each implementation][kernel-contracts] against that
reference before measuring it.

### Packing Inputs for One Transfer

Suppose a second kernel takes two read-only arguments, `samples` and `offsets`. To send them together, use
`#[kernel(batch(samples, offsets))]`. The arrays must have static shapes, whole-byte integer or real floating-point
elements, default memory and no explicit layout or sharding. Ordinary calls still take separate arguments.

After specialization, `binder.batch()` describes the fields in the order listed in `batch(...)`. Keep the binder with
the packed bytes because the bytes alone do not tell you the types or where each array ends.

When two independent requests can share an invocation, create `let group = binder.group::<2>(1)?;`. The argument sets
the byte alignment of each field offset. Use `1` for dense packing or a larger power of two if the device kernel needs
aligned slices to read them directly. Use the same layout on the host and in the staged program.

For one request, `binder.pack(&samples, &offsets)?` packs the host arrays into one byte vector. To reuse storage, call
`binder.pack_into(&mut bytes, &samples, &offsets)?` with an exact-size slice, or use `binder.try_pack` with
`KernelInputBuffers` for transfers that retain the bytes. In the staged program, recover the values with
`let (samples, offsets) = binder.unpack(&packed)?;` and pass them to `bind` in declaration order.

For a group, allocate `KernelInputBuffers` for `group.batch()`. As each request arrives,
`binder.prepare_inputs(&samples, &offsets)?` checks the arrays and borrows their bytes. When both requests are ready,
`group.try_pack(&mut buffers, &[first, second])?` copies them into one slot or returns `None` if all slots are busy. In
the staged program, `binder.unpack_group(&group, &packed)?` returns an array with one element per request, in the order
passed to `try_pack`. Each element has the same type as the result of `binder.unpack`. You can unpack both requests in
one statement.

```rust
let [(samples_a, offsets_a), (samples_b, offsets_b)] = binder.unpack_group(&group, &packed)?;
```

The [packed inputs example][packed-inputs] defines such a kernel, packs two requests into one slot and runs both in the
host interpreter.

To use the same staged program when only the first request has arrived, prepare an inert set of inputs as `padding` and
call `group.try_pack_partial(&mut buffers, &[Some(first), None], &padding)?` on the host. The kernel still runs for
every position in the group. Include lengths or masks in the batch if the kernel needs to suppress effects for vacant
positions. The caller chooses which results to publish.

For independent requests, use `binder.try_submit(&mut pipeline, key, &samples, &offsets, submit)?` with a bounded
`KernelPipeline`. The callback receives the packed bytes and returns a pending submission. Match completed results by
key. For concurrent host dispatch, create `let workers = pipeline.dispatcher(scope, 2)?;` inside `std::thread::scope`
and call `binder.try_dispatch(&mut pipeline, &workers, key, &samples, &offsets, submit)?`. See [overlapping independent
requests][overlap] for callback lifetimes and cancellation.

### Sharing Inputs and Outputs Across Devices

Suppose four devices each hold a quarter of the samples. Declare the local input `samples` first, then add an input with
`#[input(gather = samples, ranks = 4)]` to read the [combined vector][gather] in rank order. The macro generates only
the definition module. Pass the type of one part to `definition` to build a `PeerKernel`. With `extension = Family`,
each device uses the selected operation family and the definition has type `PeerKernel<Family>`.

Every device receives the full vector followed by its squares, so the body only needs to store the squares. The backend
must finish copying each remote shard before a program reads it. Programs that read only local rows can run while the
backend copies remote shards.

The group can have two to eight devices. For two devices, omit `ranks` and write `#[input(gather = samples)]`. In this
case, you can add `chunk_elements = N` to stage the copy during execution when each window fits within one half.

To exchange data with neighbors in a ring, use `#[input(peer = samples, ranks = 4)]` to read the previous rank's samples
and `#[output(peer, ...)]` to send a result to the next rank. Rank zero reads from rank three and sends to rank one.
Declare `ranks` on just one peer input or output. All direct bindings in the kernel use the same ring.

When each device counts observations in the same histogram bins, use `#[input(sum = counts, ranks = 4)]` to read the
[totals across all four devices][sum]. The sum has one entry per bin and the same `I32` or `U32` type as `counts`.
Addition wraps modulo `2^32`. Each device receives only the outputs declared by the kernel.

When each device owns a different set of bins, use `#[output(multicast, ranks = 4, ...)]` to [share the counts][share]
across four devices. Declare the shape of one device's shard. After all devices finish, each receives every shard in
rank order.

### Calling a Rust Helper

Suppose you also need the energy of the signal. You can compute it by summing the squared samples. Extract the
calculation into a Rust function so you can use it on the host and in a kernel. The helper takes a borrowed array value
and returns a pair of arrays, one vector and one scalar.

```rust
use ryft::{Array, Mul, ProgramError, Reduce, kernel};

fn energy<V: Mul + Reduce>(samples: &V) -> Result<(V, V), ProgramError> {
    let squares = samples.mul(samples)?;
    let total = squares.sum(&[0])?;
    Ok((squares, total))
}

#[kernel]
fn signal_energy(
    #[input(data_type = F32, rank = 1)]
    samples: &Array,
    #[output(data_type = F32, shape = [samples.shape()[0]])]
    squares: &mut Array,
    #[output(data_type = F32, shape = [])]
    total: &mut Array,
) {
    let (values, sum) = energy(samples.load());
    squares.store(values);
    total.store(sum);
}

fn main() -> Result<(), ProgramError> {
    let samples = Array::vector(vec![-2.0f32, 1.0, 3.0])?;
    let (squares, total) = signal_energy(&samples)?;
    assert_eq!(total, Array::scalar(14.0f32)?);
    assert_eq!((squares, total), energy(&samples)?);
    Ok(())
}
```

In `main`, `energy(&samples)` computes the values immediately. In the kernel, `energy(samples.load())` passes a borrowed
tracer to the same Rust function. The call records a multiplication and a reduction in the kernel body. The macro
propagates the helper's errors and checks that every result belongs to the current trace.

Rust resolves the helper name, so you can import a function or qualify its path. Built-in names such as `select` and
`zeros` have their kernel meanings. Use `self::zeros(value)` to call a Rust helper named `zeros`. The helper runs while
Ryft builds the definition. A host side effect such as printing a message can occur while tracing a branch that will
never execute.

A helper can also borrow storage. For example, `update(&source, &mut destination, value);` passes a readable view,
a writable view and an array. Use `KernelRead` and `KernelWrite` from `ryft::kernels` to work with those views, or
`TileRead` and `TileWrite` for tile views. A helper called as a statement can return unit, an array or a dimension
in its `Result`. The macro checks even discarded results. For multiple results, use a tuple pattern such as
`let (_, total) = energy(samples.load());`.

### Writing an Inline Helper

For arithmetic used only inside kernels, write the helper in kernel syntax. Suppose you need just the total energy. The
following version adds the squares individually for short signals and uses an array reduction for longer ones. You can
run it with the same `ryft` dependency and default features disabled.

```rust
use ryft::{Array, ProgramError, kernel};

#[kernel(inline)]
fn square(values: &Array) -> Array {
    values * values
}

#[kernel]
fn signal_energy<const LIMIT: usize>(
    #[input(data_type = F32, rank = 1)]
    samples: &Array,
    #[output(data_type = F32, shape = [])]
    total: &mut Array,
) {
    #[specialize]
    if samples.shape()[0] <= LIMIT {
        let mut sum = zeros::<f32>([]);
        #[unroll]
        for i in 0..samples.shape()[0] {
            sum += square(samples.index(0, i).load());
        }
        total.store(sum);
    } else {
        total.store(square(samples.load()).sum([0]));
    }
}

fn main() -> Result<(), ProgramError> {
    let samples = Array::vector(vec![-2.0f32, 1.0, 3.0])?;
    let expected = Array::scalar(14.0f32)?;
    assert_eq!(signal_energy::<3, _>(&samples)?, expected);
    assert_eq!(signal_energy::<2, _>(&samples)?, expected);
    Ok(())
}
```

With `LIMIT = 3`, `#[specialize]` selects the first branch while tracing. `#[unroll]` visits the three indices, each a
Rust `usize`, and `square` contributes a multiplication at each visit. With `LIMIT = 2`, only the second branch runs
while tracing. This time `square` contributes one multiplication over the whole vector. Both programs produce 14 for
these inputs. For other floating-point values the order of summation can affect rounding.

An inline helper takes one or more `&Array` or `&Dimension` arguments. It returns an `Array`, a `Dimension` or a flat
tuple of these values. It infers the caller's operation family, which must implement `ryft::kernels::KernelExtension`.
Use `#[kernel(inline, extension = E)]` to restrict the helper to one such family `E`.

An inline helper has no independent launch. Use a helper when sharing work between kernels because verification rejects
a nested kernel call. An ordinary Rust function can still call the two kernels in sequence.

### Choosing What to Specialize

#### Loops and Pipelines

- Use `#[specialize]` and `#[unroll]` for choices determined by static extents and constants. The definition shares a
  limit of 1,024 unrolled iterations across nested loops and helpers. Use a plain `for` to stage one loop body or a
  plain `if` to choose a branch at execution time. Staged regions capture the values and references their operations
  depend on, so an independent computation can run between `source.copy_to(buffer)` and the matching `token.wait()`.
- Use `#[unroll(2)]` on a staged `for` loop to expose pairs of consecutive iterations to the compiler. The index remains
  an absolute `I64` scalar. For `1..6`, Ryft traces one body for the pairs and another for the last step, so three steps
  count toward the limit. The factor can be any positive static size, including a const parameter.
- Use [`#[pipeline(8)] for (i, tile) in input`][pipeline] to process up to eight tiles along the first axis of a
  read-only input or static view. Each iteration receives a static index and a loaded array. Ryft alternates between two
  scratch buffers and charges each tile to the same unrolling limit. Use `(_, tile)` to omit the index.
- Bind `for (_, (a, b)) in (left, right)` to process equally long inputs together. In a static pipeline,
  `left.chunks(1, 128)` selects complete groups of 128 columns. Add `results = 2` to buffer up to two results of the
  first immutable `let` binding. Its initializer uses the current tiles. The rest of the body consumes results in order.
- Use `#[pipeline(4096, window = 4, stages = 2)]` for longer sequences. The body receives an absolute staged `I64` index
  and a loaded tile. Each window rotates two buffers and drains its copies before the next window. Only one complete
  window and any shorter final window count toward the unrolling limit. Both settings are positive static integers.
  The default is two buffers, including when you omit `window`.
- On a bounded `while` loop, put `#[pipeline(stages = 3)]` before or after `#[bound(limit)]` to request three stages
  for that loop. Use `stages = 1` to disable prefetching across iterations. Other loops keep the kernel's default.

#### Axes and Grids

- In a kernel body, `values.max([1])` reduces each row of a matrix to its largest entry. Use `values.max_keep_dims([1])`
  to retain the column axis at size one. To compare corresponding entries of two arrays, use `values.maximum(other)`
  or `values.minimum(other)`.
- A `const AXIS: usize` parameter can select a reduction axis (e.g., `values.sum([AXIS])`), a dimension of
  `samples.shape()`, or an axis in a permutation, reversal, broadcast or dot product. The [attribute reference][kernel]
  lists the operations and their argument forms.
- Use `grid(row = grouped(8, 2), column = 4)` to place pairs of rows of the same column next to each other in the grid.
  The body and mappings still use `row` and `column`. The group size must be positive and divide the static extent of
  the parallel axis. Grouping can help adjacent programs reuse input tiles through the cache.
- To distribute independent tasks over a fixed set of workers, use `#[kernel(grid(task = cyclic(4, 3)))]`. Worker zero
  handles tasks 0, 4 and 8. Use `task` directly in window mappings and in the body. An optional third argument sets the
  number of consecutive tasks per worker per round. Mask partial windows in the last round.
- To update the first `count` rows of `state`, use `grid(row = prefetch(count, state.shape()[0]))` with a
  `#[prefetch(data_type = U32)] count: &Array` parameter. Use `inout` for `state` to preserve the remaining rows.
- To defer the number of programs until after tracing, use a bounded [symbolic grid][grid]. To stage operations supplied
  by a compiler, use `#[kernel(extension = E)]` with a type `E` that implements `ryft::kernels::KernelExtension`. Both
  forms generate only the definition module. Each compiler checks which operations it can compile, including those in
  nested conditions and loops.

Static expressions respect local bindings. A view called `WIDTH` hides a constant of the same name in
`zeros::<f32>([WIDTH])`. Use `self::WIDTH` to refer to the constant. The macro still checks names and permissions inside
an inactive static branch, but a binding used only there adds no input to an enclosing staged loop.

### Using a Generic Helper in a Runtime Loop

Suppose the signal buffer holds up to three samples and the number of live samples arrives at runtime. The kernel below
reads one live sample at a time. Its inline helper computes a small integer power, here the square of a single sample.
The exponent is fixed while tracing. The number of samples can change on every call.

```rust
use ryft::{Array, ProgramError, kernel};

#[kernel(inline)]
fn power<const EXPONENT: usize>(value: &Array) -> Array {
    let mut result = ones::<f32>([]);
    #[unroll]
    for i in 0..EXPONENT {
        result *= value;
    }
    result
}

#[kernel(inline(power))]
fn prefix_energy(
    #[input(data_type = F32, rank = 1)]
    samples: &Array,
    #[input(data_type = U32, rank = 0)]
    length: &Array,
    #[output(data_type = F32, shape = [])]
    total: &mut Array,
) {
    let mut sum = zeros::<f32>([]);
    #[specialize]
    if samples.shape()[0] > 0 {
        let mut index = 0u32;
        let count = length.load();
        #[bound(samples.shape()[0])]
        while index < count {
            sum += power::<2>(samples.dynamic_index(0, index).load());
            index += 1u32;
        }
    }
    total.store(sum);
}

fn main() -> Result<(), ProgramError> {
    let samples = Array::vector(vec![-2.0f32, 1.0, 3.0])?;
    assert_eq!(prefix_energy(&samples, &Array::scalar(0u32)?)?, Array::scalar(0.0f32)?);
    assert_eq!(prefix_energy(&samples, &Array::scalar(2u32)?)?, Array::scalar(5.0f32)?);
    assert_eq!(prefix_energy(&samples, &Array::scalar(5u32)?)?, Array::scalar(14.0f32)?);
    let empty = Array::vector(Vec::<f32>::new())?;
    assert_eq!(prefix_energy(&empty, &Array::scalar(2u32)?)?, Array::scalar(0.0f32)?);
    Ok(())
}
```

With `length = 2`, the kernel adds just the first two squares, `4 + 1 = 5`. With `length = 5`, the bound limits the loop
to three iterations, so the result is `4 + 1 + 9 = 14`. There is no fourth predicate check. With `length = 0`, the first
check fails and the kernel stores the initial zero. A bound must be positive, so the specialized branch omits the loop
for an empty buffer.

`inline(power)` supplies the inferred staging context and operation family at `power::<2>`. Without that option, use
`power::<2, _, _>`. Paths match exactly, so list an alias if you call through that alias. Ordinary generic Rust
functions keep their own argument lists. For an inline helper with `extension = E`, use `inline(extension(product))`
on the caller. The family is fixed and only the context needs inference.

Here `dynamic_index` takes its index from a staged scalar. For a grid coordinate `i`, pass `i as i64` to a helper that
expects a rank-0 array or `i` to one that expects a dimension. If the helper returns a dimension, you can use its result
directly in `dynamic_index` or as a tile index. For arithmetic, declare the result as a dimension, for example
`let tile: Dimension = helper(i) + 1;`.

### Expansion and Compilation

To compare a generic Rust helper with an inline helper, a consumer crate computed a stable softmax over each row of the
`F32` matrix `[[1000, 1002], [1002, 1000]]`. Both helpers produced the same kernel body, semantic key and numerical
results. Defining the inline helper locally expanded more code. Importing it from a dependency moved that expansion out
of the caller's crate.

| Helper definition     | Form         | Expanded bytes | Median check (ms) | Range (ms)   |
|-----------------------|--------------|----------------|-------------------|--------------|
| In the caller's crate | Generic Rust | 11,645         | 111.47            | 89.85–133.20 |
| In the caller's crate | Inline       | 22,874         | 113.59            | 91.53–137.14 |
| In a dependency       | Generic Rust | 11,246         | 110.29            | 88.24–134.78 |
| In a dependency       | Inline       | 11,245         | 108.00            | 88.87–128.84 |

The measurements used Rust 1.100.1 on macOS arm64 with default features disabled and `debug = 0` in the development
profile. Expanded bytes measure the size of the caller's `cargo expand --offline --lib` output. Each form had 12 warm
`cargo check --offline --lib` runs, alternating the order within pairs. The ranges overlap.

A second kernel called two generic inline helpers from another crate to compute `x + 4 × (x + 1)`. One helper had a
fixed operation family and the other inferred it. Both the full and short spellings expanded to 16,378 bytes. Only three
source column numbers differed. Under the same conditions the full form took a median of 126 ms (98–161 ms) and the
short form 124 ms (96–168 ms). Choose the spelling that makes the calls easier to read.

## Documentation

Add a diagram to the rustdoc page for `energy` to show how the function computes the energy of a sampled signal. Put
this example in `src/lib.rs`, run `cargo doc --no-deps --open`, and open the function's page.

```rust
/// Returns the energy of a sampled signal.
///
/// ```mermaid
/// flowchart LR
///     Samples --> Square[Square each sample] --> Sum[Sum the squares] --> Energy
/// ```
#[cfg_attr(doc, ryft::mermaid)]
pub fn energy(samples: &[f32]) -> f32 {
    samples.iter().map(|x| x * x).sum()
}
```

### From a Doc Comment to a Diagram

`cfg_attr(doc, ...)` applies [`#[mermaid]`][mermaid] only when building documentation. The macro turns each `mermaid`
block in the item's doc comments into HTML and preserves the surrounding prose and other code blocks. The browser
renders the flow from samples through squaring and summation to energy. The page first tries to load the Mermaid bundle
that the macro copies into the local rustdoc output directory. If that fails, it tries a CDN. Removing the attribute
leaves the diagram source visible as a code block.

## Sources

A kernel compiler can use a digest of its source code and the version of its intermediate representation as part of a
cache key. This example hashes `src/main.rs` itself so you can see which edits change the key.

```rust
use ryft::sources_sha256;

const REVISION: &str = sources_sha256!(include_str!("main.rs"), "ir-v1");

fn main() {
    assert_eq!(REVISION.len(), 64);
    println!("{REVISION}");
}

#[cfg(test)]
mod tests {
    // Edits here leave REVISION unchanged.
}
```

### What Changes the Digest

[`sources_sha256!`][sources] resolves `include_str!` paths relative to the calling file and registers each file with the
Rust compiler. At compile time it produces a string of 64 lowercase hexadecimal digits. The program can use the digest
without reading the files at runtime.

Run the program twice, changing only the comment inside `mod tests` between runs. The digest stays the same. Change
`"ir-v1"` to `"ir-v2"` and it changes.

The macro hashes each input in order and preserves file boundaries. It normalizes CRLF line endings to LF and stops at
the first recognized test module in each input. Keep all production code above that module. In the default mode, put
`#[cfg(test)]` on its own line and start both the attribute and the module declaration at column zero, as in the
example. Comments and whitespace in production code count toward the digest.

Use `sources_sha256!(rust, include_str!("main.rs"))` to ignore comments, including documentation comments, and
whitespace between Rust tokens. For example, `a + b` and `a+b` have the same digest. Spaces inside string literals still
matter, as does the difference between `a && b` and `a & &b`. Keep the default mode for inputs such as version strings
or code that depends on source positions.

## Further Examples

- The [array operation families][families] show how `ArrayIrOperation` combines array and dimension operations.
  [`Dot`][dot] uses a capability projection for matrix multiplication.
- The [kernel example][kernels] uses `#[kernel]` to square five samples in tiles of two and mask the final store.
- [`KERNEL_ANALYSIS_SHA256`][kernel-analysis] uses `sources_sha256!` to track changes to the shared kernel analyses for
  private scratch, counted loops and block mappings.
- The [macro reference][index] documents the macros and their supported attributes and inputs.

[capability]: https://docs.rs/ryft-macros/latest/ryft_macros/attr.capability.html
[checkpoints]:
  https://github.com/eaplatanios/ryft/blob/main/crates/ryft-checkpoints/README.md#deriving-a-mixed-checkpoint
[derive]: #checkpoints
[differentiation]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-kernels/README.md#differentiating-a-call
[dot]: https://docs.rs/crate/ryft-core/latest/source/src/operations/dot.rs
[families]: https://docs.rs/crate/ryft-core/latest/source/src/arrays/operations.rs
[gather]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-kernels/README.md#gathering-inputs-across-devices
[grid]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-kernels/README.md#specializing-a-grid
[guide]: https://platanios.ai/ryft/
[guide-parameter-structures]: https://platanios.ai/ryft/concepts/parameter-structures.html
[index]: https://docs.rs/ryft-macros/latest/ryft_macros/
[kernel]: https://docs.rs/ryft-macros/latest/ryft_macros/attr.kernel.html
[kernel-analysis]: https://docs.rs/crate/ryft-kernels/latest/source/src/compilation.rs
[kernel-contracts]:
  https://github.com/eaplatanios/ryft/blob/main/crates/ryft-kernels/README.md#checking-alternative-implementations
[kernels]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-kernels/README.md#example
[mermaid]: https://docs.rs/ryft-macros/latest/ryft_macros/attr.mermaid.html
[operation]: https://docs.rs/ryft-macros/latest/ryft_macros/derive.Operation.html
[overlap]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-kernels/README.md#overlapping-independent-requests
[packed-inputs]: https://docs.rs/crate/ryft/latest/source/examples/kernels/packed_inputs.rs
[parameter]: https://docs.rs/ryft-macros/latest/ryft_macros/derive.Parameter.html
[parameterized]: https://docs.rs/ryft-macros/latest/ryft_macros/derive.Parameterized.html
[parameters]: https://docs.rs/crate/ryft-core/latest/source/src/parameters.rs
[pipeline]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-kernels/README.md#pipelining-a-few-tiles
[rules]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-xla/README.md#kernel-rules
[ryft]: https://github.com/eaplatanios/ryft/blob/main/README.md
[sources]: https://docs.rs/ryft-macros/latest/ryft_macros/macro.sources_sha256.html
[sum]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-kernels/README.md#summing-inputs-across-devices
[share]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-kernels/README.md#sharing-an-output-across-devices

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
