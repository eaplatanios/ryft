# **Ryft Kernels:** Work-in-Progress Portable Kernel APIs

> [!WARNING]
> `ryft` is currently a work in progress and is evolving very actively. APIs and module or crate boundaries may change.

`ryft-kernels` hosts Ryft's portable kernel subsystem independent of any backend, including the kernel operation
family, kernel definitions and verification, host interpretation for debugging, serialization, transforms, and the
`KernelCompiler` interface that native compiler adapters implement. The `#[kernel]` authoring macro lives in
`ryft-macros` and is not re-exported here. Kernel bodies are ordinary [`ryft-core`](../ryft-core) programs built from
canonical array, dimension, reference, and control flow operations together with the kernel operations of this crate
(e.g., tile loads and masked memory accesses).

This crate has no native compiler, MLIR, PJRT, CUDA, ROCm, Mosaic, Triton, or XLA dependency. Native compilation and
execution belong to the adapter crates and the XLA integration. The `ryft` crate re-exports this crate as
`ryft::kernels`.

## Example

The `#[kernel]` macro turns an annotated function into a callable that accepts any `KernelCall` value (e.g., host
`Array`s, staged kernel tracers, and arrays and tracers in `ryft-xla`) and a `definition` function that returns the
inspectable `KernelDefinition`. The following kernel adds two vectors of 5 elements in tiles of 2 elements, so its grid
has 3 programs and the last tile extends past the end of both vectors. Its loads fill the missing element with the
padding value, and the masked output publishes only the element that lies inside the output. Crates that use the `ryft`
facade write `#[ryft::kernel(...)]` without the `crate` argument.

```rust
use ryft_core::{Array, ArrayType, DataType, Dimension};
use ryft_macros::kernel;

#[kernel(crate = "ryft_kernels", requires = left.shape()[0] == right.shape()[0])]
fn tiled_add(
    #[input(data_type = F32, rank = 1)] left: &Array,
    #[input(data_type = F32, rank = 1)] right: &Array,
    #[output(data_type = F32, shape = [left.shape()[0]], tile = [2], boundary = masked)] output: &mut Array,
) {
    let [block] = output.tile_index();
    let left_tiles = left.tiles([2]).pad(0.0);
    let right_tiles = right.tiles([2]).pad(0.0);
    output.store(left_tiles.load([block]) + right_tiles.load([block]));
}

let left = Array::vector(vec![1.0f32, 2.0, 3.0, 4.0, 5.0]).unwrap();
let right = Array::vector(vec![10.0f32, 20.0, 30.0, 40.0, 50.0]).unwrap();
assert_eq!(tiled_add(&left, &right), Ok(Array::vector(vec![11.0f32, 22.0, 33.0, 44.0, 55.0]).unwrap()));

let vector = ArrayType::new_static(DataType::F32, [5]);
let definition = tiled_add::definition(&vector, &vector).unwrap();
assert_eq!(definition.operation().grid().axes()[0].extent(), &Dimension::Static(3));
```

A `grid(...)` argument declares the grid explicitly, with sequential axes and one block mapping per parameter, which
expresses sequentially carried reductions such as a blocked matrix product with masked edge blocks. The crate
documentation contains that example and a description of the supported subset of Rust.

## Execution

Host interpretation (i.e., the generated callable for host `Array`s and `KernelDefinition::interpret`) first verifies
that the kernel initializes every result, accesses only valid windows, and has no conflicting writes, and it then
replays the body once per grid point. After prefetch specialization, verification proves the windows of a parameter from
its mapping where it can (e.g., for a tiling in which every block axis follows its own grid axis, or for a parameter
that is not write-only whose starts are each affine in at most one input and whose non-atomic mutations leave at most
one varying grid axis unseparated, which must then be sequential), and otherwise it evaluates the mapping at every grid
point (e.g., for the diagonal element starts `(i, i)` of a write-only output). `VerifiedKernel::new` documents the exact
conditions. The `maximum_programs` argument bounds that enumeration. It also bounds the number of cases in which
verification analyzes the body when sequential grid axes carry a window, which are the combinations of the first step
and a later step of every such axis (e.g., a launch that carries a window along one sequential axis needs a budget of
two, however long that axis is). `KernelDefinition::interpret_with_options` and `KernelDefinition::interpret_with_trace`
also cap grid points and replay steps, and `KernelDefinition::interpret_interleavings` and
`KernelDefinition::interpret_random_interleavings` explore the instruction orders of small kernels within explicit
bounds.

Generated `#[kernel]` callables also accept arrays and traced values in `ryft-xla` directly, and `call_kernel_in` stages
zero-input kernels, where the compilation options of the XLA session select the compiler adapter.
`ryft_xla::stage_kernel` additionally stages an explicit `KernelDefinition` directly, and its `stage_kernel_with_jvp`,
`stage_kernel_with_vjp`, `stage_kernel_with_rules`, and `stage_kernel_with_fallback` variants attach explicit
derivative rules or a pure fallback program, because kernel calls have no implicit differentiation rule.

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
