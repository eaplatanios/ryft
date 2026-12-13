<h1 align="center">
  <picture>
    <source
      media="(prefers-color-scheme: dark)"
      srcset="https://raw.githubusercontent.com/eaplatanios/ryft/a147b302390761c00361a12ea9e63c90e226791b/assets/logos/ryft-kernels-wordmark-dark.svg">
    <img
      src="https://raw.githubusercontent.com/eaplatanios/ryft/a147b302390761c00361a12ea9e63c90e226791b/assets/logos/ryft-kernels-wordmark.svg"
      alt="ryft-kernels" width="472">
  </picture>
</h1>

`ryft-kernels` lets you write a computation for one block of an array and apply it across the whole array. Ryft checks
that the kernel writes every output element and that parallel blocks can run without data races. You can run the same
kernel with the reference interpreter on the CPU or compile it for a GPU using a
[kernel compiler adapter](src/compilation.rs) such as cuTile, Mosaic GPU or Triton.

## Example

To estimate the average power of a signal, you can square each sample and take the mean. This kernel handles the first
step. It squares the samples in blocks of two, called _tiles_. With five samples, the last tile is only half full.

The only dependency is [`ryft`](../ryft). Set `default-features = false` in its Cargo dependency entry to run the
example without XLA or a GPU.

```rust
use ryft::{Array, kernel};

#[kernel]
fn square_samples(
    #[input(data_type = F32, rank = 1)]
    samples: &Array,
    #[output(data_type = F32, shape = [samples.shape()[0]], tile = [2], boundary = masked)]
    squares: &mut Array,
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

The `#[input]` annotation declares a vector of 32-bit floats. The `#[output]` annotation gives `squares` the same length
as `samples`. Inside the kernel, you write to `squares`. At the call site, you pass only `samples` and get the completed
array back.

### Compiling the Same Kernel

The call to `square_samples(&samples)` runs the reference interpreter. To compile the same kernel with Mosaic GPU, add
`ryft-mosaic` to your dependencies and insert the following code just before `Ok(())` in `main`. This step uses the
[native MLIR libraries](../ryft-xla-sys/README.md#example) and works on a host without a GPU:

```rust
use ryft::Typed;
use ryft::kernels::KernelSchedule;
use ryft_mosaic::kernels::gpu::{Compiler, Options, Target};

let definition = square_samples::definition(&samples.r#type())?;
let verified = definition.verify()?;
let compiler = Compiler;
let target = Target::new(12, 1)?;
let compiled = verified.compile(&compiler, &target, &Options::default(), &KernelSchedule::default())?;
assert!(!compiled.module().is_empty());
```

`square_samples::definition` needs only the input type, a vector of five 32-bit floats. You can change the five values
without changing the compiled kernel. `verify` checks the definition, then `compile` asks the adapter whether it
supports the operations and target. The default schedule leaves choices such as buffering to the adapter.

Here, `Target::new(12, 1)?` selects NVIDIA compute capability 12.1. Mosaic GPU produces a binary MLIR module for the
native compiler. The assertion checks that the module contains data. The GPU hasn't run the kernel yet.

To compile for the same target with another adapter, keep the kernel, verification and `verified.compile` call.
Change the module in the last `use` statement and the values of `compiler` and `target` as shown below.

| Replace                                   | cuTile                        | Triton                                 |
|-------------------------------------------|-------------------------------|----------------------------------------|
| Import of `Compiler`, `Options`, `Target` | `ryft::cuda::kernels::cutile` | `ryft_triton::kernels`                 |
| `compiler`                                | `Compiler::from_env()`        | `Compiler::new()`                      |
| `target`                                  | `Target::new(12, 1)?`         | `Target::Cuda { major: 12, minor: 1 }` |

- **cuTile** requires the `cutile` feature of `ryft`. Set `RYFT_CUTILE_TILEIRAS` to the path of `tileiras` in a
  CUDA 13.3 or newer installation with `ptxas` and `libnvvm`.
- **Triton** requires `ryft-triton` and a native archive with the CUDA compiler. On Linux, enable `cuda-13` on `ryft`
  to select one for this target.

Both adapters return a GPU artifact through `compiled.artifact()`. Replace the Mosaic assertion with
`assert_eq!(compiled.parameter_types().len(), 2);` to check that the kernel takes one input and one output buffer.
The [cuTile example](../ryft/examples/cutile_kernel.rs) shows how to launch a compiled kernel and compare its
output with the reference result.

## How a Kernel Works

### One Program per Tile

The **grid** is the set of positions where Ryft runs the kernel body. Here, `tile = [2]` divides the output into tiles
of two elements, so an array of length five needs three grid points. At each point, `squares.tile_index()` gives the
tile index `i`. The call to `tiles.load([i])` loads a tile starting at position `2 * i`.

| Grid point `i` | Loaded tile | `tile * tile` | Values stored |
|----------------|-------------|---------------|---------------|
| 0              | `[-2, 1]`   | `[4, 1]`      | `[4, 1]`      |
| 1              | `[3, -4]`   | `[9, 16]`     | `[9, 16]`     |
| 2              | `[5, 0]`    | `[25, 0]`     | `[25]`        |

At grid point 2, only one sample remains. `.pad(0.0)` supplies a zero for the missing sample, so the same multiplication
works for every tile. When the kernel stores the result, `boundary = masked` skips the write past the end of the array.

### From Rust to a Running Kernel

The [`#[kernel]` macro](../ryft-macros/src/lib.rs) generates two functions. Calling `square_samples`
with a host array runs the kernel. Calling `square_samples::definition` with the input array's type builds
a [`ryft::kernels::KernelDefinition`](src/calls.rs) you can inspect without running the kernel.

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
         Host Interpreter              `KernelCompiler` Adapter
                 │                                 │
                 ▼                                 ▼
           Result Arrays             Device Code or Compiler Input
```

The definition separates the work across the grid from the work at each point in two parts:

- **The call** describes the grid and the arrays each program can read or write. A [`BlockMapping`](src/mappings.rs)
  selects the part of an array that a program can access, called its _window_. In this example, the input window covers
  all five samples. The output window covers only the tile for the current grid point.
- **The body** describes what one program does with those windows. Ryft records the load, multiplication, and store
  as a [`ryft-core`](../ryft-core) program. This lets Ryft [add a batch axis](src/transforms.rs) or
  [save and reload the definition](src/serialization.rs) before choosing a device.

### Verification and Execution

Both execution paths use the same [verification checks](src/initialization.rs). Ryft checks that the kernel reads only
initialized values, respects array boundaries, writes every output element, and avoids data races. In this example, the
three programs write positions 0 and 1, positions 2 and 3, and position 4. They can run in parallel because their writes
never overlap.

- **On the host**, the [interpreter](src/interpretation.rs) runs the body once per grid point and returns the output
  arrays. Use `KernelDefinition::interpret_with_trace` to inspect the operations and memory accesses at each grid point.
- **For a device**, call `definition.verify()` to get a `VerifiedKernel`. Its `compile` method uses a
  [`KernelCompiler`](src/compilation.rs) to check target support and compile the kernel for that device.

Ryft can check many tiled kernels without visiting every grid point. If verification needs to examine more points
than the default budget allows, it returns `KernelInitializationError::QualificationLimit`. Use
`definition.verify_with_limit(maximum_programs)` to choose a different budget.

When you trace a function that calls `square_samples`, Ryft records the kernel call in the surrounding program.
To run it with [`ryft-xla`](../ryft-xla/src/kernels), pass a `KernelCompilerBinding` in `CompilationOptions`.
The binding specifies the compiler, target, options, schedule and verification budget, along with the adapter
that turns the compiler output into an XLA custom call. The session needs a matching runtime to launch it.
Differentiation requires [explicit derivative rules or a pure fallback program](../ryft-xla/src/kernels/staging.rs).

## Further Examples

- The [blocked matrix multiplication example](src/lib.rs) uses a sequential grid axis to carry a running sum across
  tiles. The same guide covers the Rust syntax supported by `#[kernel]` and how to limit the work done by the verifier.
- The [cuTile example](../ryft/examples/cutile_kernel.rs) runs the same kernel on the host and an NVIDIA GPU and
  compares the results.
- The [paged attention example](../ryft/examples/paged_decode.rs) shows how a kernel follows a page table to
  read the keys and values for one sequence and share them across several query heads.

#### License

<sup>
Licensed under either <a href="../../LICENSE-APACHE">Apache License, Version 2.0</a>
or <a href="../../LICENSE-MIT">MIT license</a> at your option.
</sup>

<br>

<sub>
Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in this crate by you,
as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
</sub>
