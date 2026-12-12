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
that the kernel writes every output element and that parallel blocks can run without data races. You can run the kernel
on the CPU to check the results, then use the same definition with a compiler that supports your device.

## Example

To estimate the average power of a signal, you can square each sample and take the mean. This kernel handles the
first step. It squares the samples in blocks of two, called *tiles*. With five samples, the last tile is only half full.

The only dependency is [`ryft`](../ryft). Set `default-features = false` in its Cargo dependency entry to run the
example without XLA or a GPU.

```rust
use ryft::{Array, ProgramError, kernel};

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

fn main() -> Result<(), ProgramError> {
    let samples = Array::vector(vec![-2.0f32, 1.0, 3.0, -4.0, 5.0])?;
    let squares = square_samples(&samples)?;
    assert_eq!(squares.elements::<f32>()?, vec![4.0, 1.0, 9.0, 16.0, 25.0]);
    Ok(())
}
```

The `#[input]` annotation declares a vector of 32-bit floats. The `#[output]` annotation gives `squares` the same
length as `samples`. Inside the kernel, you write to `squares`. At the call site, you pass only `samples` and get the
completed array back.

## How a Kernel Works

### One Program per Tile

The **grid** is the set of positions where Ryft runs the kernel body. Here, `tile = [2]` divides the output into
tiles of two elements, so an array of length five needs three grid points. At each point, `squares.tile_index()`
gives the tile index `i`. The call to `tiles.load([i])` loads a tile starting at position `2 * i`.

| Grid point `i` | Loaded tile | `tile * tile` | Values stored |
|----------------|-------------|---------------|---------------|
| 0              | `[-2, 1]`   | `[4, 1]`      | `[4, 1]`      |
| 1              | `[3, -4]`   | `[9, 16]`     | `[9, 16]`     |
| 2              | `[5, 0]`    | `[25, 0]`     | `[25]`        |

At grid point 2, only one sample remains. `.pad(0.0)` supplies a zero for the missing sample, so the same multiplication
works for every tile. When the kernel stores the result, `boundary = masked` skips the write past the end of the array.

### From Rust to a Running Kernel

The [`#[kernel]` macro](../ryft-macros/src/lib.rs) generates two functions. Calling `square_samples` with a host
array runs the kernel. Calling `square_samples::definition` with the input array's type builds a
[`ryft::kernels::KernelDefinition`](src/calls.rs) you can inspect without running the kernel.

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
         Host interpreter              `KernelCompiler` adapter
                 │                                 │
                 ▼                                 ▼
           Result arrays             Compiled kernel for a device
```

A definition has two parts.

- **The call** describes the grid and the arrays each program can read or write. A [`BlockMapping`](src/mappings.rs)
  selects the part of an array that a program can access, called its *window*. In this example, the input window
  covers all five samples. The output window covers only the tile for the current grid point.
- **The body** describes what one program does with those windows. Ryft records the load, multiplication, and store
  as a [`ryft-core`](../ryft-core) program. This lets Ryft [add a batch axis](src/transforms.rs) or
  [save and reload the definition](src/serialization.rs) before choosing a device.

### Verification and Execution

Both execution paths use the same [verification checks](src/initialization.rs). Ryft checks that the kernel reads
only initialized values, respects array boundaries, writes every output element, and avoids data races. In this
example, the three programs write positions 0 and 1, positions 2 and 3, and position 4. They can run in parallel
because their writes never overlap.

- **On the host**, the [interpreter](src/interpretation.rs) runs the body once per grid point and returns the output
  arrays. Use `KernelDefinition::interpret_with_trace` to inspect the operations and memory accesses at each grid point.
- **For a device**, call `definition.verify()` to get a `VerifiedKernel`. Its `compile` method uses
  a [`KernelCompiler`](src/compilation.rs) to check target support and compile the kernel for that device.

Ryft can check many tiled kernels without visiting every grid point. If verification needs to examine more points
than the default budget allows, it returns `KernelInitializationError::QualificationLimit`. Use
`definition.verify_with_limit(maximum_programs)` to choose a different budget.

With [`ryft-xla`](../ryft-xla/src/kernels), calling `square_samples` on a traced value records the kernel call in the
surrounding program. The XLA session selects the compiler adapter when it prepares that program for execution.
Differentiation requires [explicit derivative rules or a pure fallback program](../ryft-xla/src/kernels/staging.rs).

## Further Examples

- The [blocked matrix multiplication example](src/lib.rs) uses a sequential grid axis to carry a running sum across
  tiles. The same guide covers the Rust syntax supported by `#[kernel]` and how to limit the work done by the verifier.
- The [cuTile example](../ryft/examples/cutile_kernel.rs) runs the same kernel on the host and an NVIDIA GPU and
  compares the results.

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
