# The Kernel Language

A _kernel_ is a computation written for one block of an array that Ryft applies across the whole array. Ryft checks
that the kernel writes every output element and that blocks which run in parallel cannot race. You can run the same
kernel with the reference interpreter on the host or hand it to a kernel compiler for a GPU.

This chapter stays on the host. It squares five signal samples in blocks of two, follows the half-empty last block
through the definition Ryft builds, and then breaks one mapping to see what the verifier reports. It assumes you can
read Rust attributes. All three programs use built-in arrays and the same dependency entry, with no XLA and no GPU.

```toml
{{#include ../../generated/square-samples.toml}}
```

## Example

To estimate the average power of a signal, you can square each sample and take the mean. This kernel handles the
first step. It squares the samples in blocks of two, called _tiles_. With five samples, the last tile is only half
full.

```rust
{{#include ../../examples/kernels/square_samples.rs:imports}}

{{#include ../../examples/kernels/square_samples.rs:kernel}}

{{#include ../../examples/kernels/square_samples.rs:main}}
```

`cargo run` prints nothing. The assertion checks all five squares.

Why does `square_samples(&samples)` take one argument when the definition has two parameters? The `#[kernel]` macro
reads the annotations and generates the function you call from `main`. The `#[input]` annotation declares `samples`
as a vector of 32-bit floats. The `#[output]` annotation tells Ryft to allocate `squares` with the same length as
`samples` and return it after the computation. In the body, the macro interprets `tile_index`, `tiles`, `load` and
`store` as operations on blocks of those arrays.

## How the Kernel Runs

### One Program per Tile

The _grid_ is the set of positions where Ryft runs the kernel body. Each run is one _program_. The annotation
`tile = [2]` divides the output into tiles of two elements. For an output of $n$ elements and a tile of $t$
elements, the grid has $\lceil n / t \rceil$ points, and the program at grid point $i$ owns the output positions

$$ [\,t\,i,\; t\,i + t\,) . $$

With $n = 5$ and $t = 2$ there are $\lceil 5 / 2 \rceil = 3$ grid points. The last one owns positions $[4, 6)$, and
position 5 does not exist.

```text
 position       0      1      2      3      4      5
 samples       -2      1      3     -4      5
 tile        └─ i = 0 ─┘   └─ i = 1 ─┘   └─ i = 2 ─┘
 loaded        -2      1      3     -4      5      0  ◄─ `.pad(0.0)`
 stored         4      1      9     16     25      -  ◄─ `boundary = masked`
```

| Grid point `i` | Loaded tile | `tile * tile` | Values stored |
|----------------|-------------|---------------|---------------|
| 0              | `[-2, 1]`   | `[4, 1]`      | `[4, 1]`      |
| 1              | `[3, -4]`   | `[9, 16]`     | `[9, 16]`     |
| 2              | `[5, 0]`    | `[25, 0]`     | `[25]`        |

At grid point 2 only one sample remains. `.pad(0.0)` supplies a zero for the missing sample, so the same multiplication
works for every tile. When the kernel stores the result, `boundary = masked` skips the write past the end of the array.
The dash in the diagram marks that skipped write.

Leave out `.pad(...)` if every index selects a complete tile, for example to load the rows of a table. Tracing then
rejects an array that is too small for one complete tile. An index read from an array is checked when the kernel runs,
and the interpreter returns an error for a negative index or one past the last complete tile. In `square_samples` the
padding is necessary, because the last tile of five samples is incomplete.

With a sixth sample of `-2.0`, the grid would still have three points. The last program would load `[5, -2]` and
store both `25` and `4`. A seventh sample would require a fourth program.

### Computing Tile Indices

The coordinate `i` is a _dimension_, an index whose bounds Ryft knows. Arithmetic keeps it a dimension if the other
values are dimensions too or are known while Ryft traces the kernel. Those are integer literals, constants, const
parameters, array extents and the indices of `#[unroll]` loops. For example, `tiles.load([i * N + window])` loads tile
`window` of group `i` if `N` is a const parameter and `window` is an unrolled index. A whole index can be static as
well, as in `tiles.load([0])`. A compiler can use the bounds to prove that a tile lies inside the array and load it with
one instruction, so prefer dimensions to integer arrays as tile indices.

Specialized branches and unrolled loops can update a dimension declared outside them. Rust helpers and inline kernels
accept and return dimensions as well. Declare the result with `let tile: Dimension = helper(i);` to use it in further
arithmetic, because the macro cannot see what a helper returns. In array arithmetic, write `scalar::<i32>(window)`.

### The Definition Behind the Call

Calling `square_samples` builds a kernel definition, verifies it and interprets it in one step.
The macro also generates a module with the same name, and `square_samples::definition` returns the
[`KernelDefinition`](../api/ryft_kernels/calls/struct.KernelDefinition.html) so that you can do those
steps one at a time. Keep the kernel and replace the import and `main`.

```rust
{{#include ../../examples/kernels/definition.rs:imports}}

{{#include ../../examples/kernels/square_samples.rs:kernel}}

{{#include ../../examples/kernels/definition.rs:main}}
```

The definition needs only the type of the input, a vector of five `F32` values. In the printed call operation, look for
the grid size and compare the two parameter mappings with the tiles in the table.

```text
{{#include ../../examples/kernels/definition_output.txt}}
```

Read it against the table above.

- `grid=[3:parallel]` is the three grid points. `parallel` says the programs may run in any order or at once.
- `parameter_0` is `samples`. It is read-only, and every program can see a window of all five elements. `mapping_0`
  returns the constant 0, so that window starts at position 0 for every grid point. The body then picks its tile out
  of the window with `tiles.load([i])`.
- `parameter_1` is `squares`. It is write-only, and each program sees a window of two elements under the `Masked`
  boundary policy. `mapping_1` multiplies the grid coordinate by 2, which is the window start $t\,i$ from the formula.
- The `identities` lines number the dimension variables in the printed types, so that a variable shared by two
  types stays recognizable. You can skip them when reading a mapping.

A _block mapping_ is this function from a grid point to the start of a window. The input mapping gives every program
the whole array. The output mapping gives every program a different tile.

### Verification and the Host Interpreter

[`verify`](../api/ryft_kernels/calls/struct.KernelDefinition.html#method.verify) checks the definition before any
body runs. It checks that the kernel reads only initialized values, respects array boundaries, writes every output
element and avoids data races. Here the three programs write positions 0 and 1, positions 2 and 3, and position 4.
Their writes never overlap, so they can run in parallel, and together they cover all five outputs.

`interpret` then runs the body once per grid point on the host and returns the output arrays. The `3` lets the verifier
examine all three grid points. A kernel compiler would take the same verified definition and produce device code
instead. The interpreter is the reference its results are compared against.

### Sharing a Read-Only Tile

In a batch of matrix products, several rows of the left matrix use the same right matrix. Suppose each matrix has
eight row blocks and `i` numbers the row blocks across the batch. Use `index = [i / 8, j]` for a read-only parameter
whose blocks each hold one column tile of a right matrix. Row blocks 0 through 7 read tile `j` of the first matrix.
Row block 8 needs a second matrix even if it is the only block left.

Ryft can check the bounds of this mapping at the last grid point because neither index decreases as the coordinates
increase. This works for sums, products and division by positive constants. A divisor that varies across the grid can
make an earlier index larger, so Ryft may have to visit every point. Keep `index = [i, j]` for the output so that
parallel programs write distinct tiles.

The [Mosaic GPU example](mosaic-gpu.md#batching-products-without-enumerating-the-grid) uses `verify_with_limit(0)` to
check that Ryft can prove the bounds and output coverage without enumerating the grid.

### Prefetching Tiles in a Bounded Loop

Suppose a `while` loop reads one tile per iteration. A GPU can start loading the next tile while it computes with the
current one. Put `#[bound(64)]` and `#[pipeline(stages = 3)]` above `while index < count` in either order. The bound
limits the loop to 64 iterations. Three stages let the compiler load up to two tiles ahead. If `count` is zero and
`index` starts at zero, the loop reads no tiles.

Choose a positive static size for `stages`, such as a `usize` const parameter. The hint overrides the
[`KernelSchedule`](../api/ryft_kernels/compilation/struct.KernelSchedule.html) default for that loop alone. If a second
loop uses larger tiles, give it `#[pipeline(stages = 1)]` to disable prefetching across iterations. The interpreter and
compilers without support for the hint ignore it.

On [Mosaic GPU](mosaic-gpu.md#prefetching-tiles-across-iterations), an explicit request for multiple stages produces an
error at a load that cannot run ahead, for example if its index depends on the running sum. Omit the attribute to let
the compiler prefetch eligible loads and report which loads it left in place.

[Triton](triton.md#pipeline-stages-per-loop) accepts one to eight stages for counted loops. An explicit hint can
enable prefetching of loads that do not feed a dot product, even if the requested count matches the kernel default.

## Breaking a Mapping

The next program changes the output annotation from `boundary = masked` to `boundary = in_bounds`. That policy promises
that every window lies inside its array. Predict what happens for five and six samples, then replace `src/main.rs` with
the whole program. Its `main` checks both cases.

```rust
{{#include ../../examples/kernels/square_samples.rs:imports}}

{{#include ../../examples/kernels/in_bounds.rs:kernel}}

{{#include ../../examples/kernels/in_bounds.rs:main}}
```

The program prints the error for five samples and checks the six squares silently.

```text
{{#include ../../examples/kernels/in_bounds_output.txt}}
```

The verifier found that the last grid point's output window is $[4, 6)$, as the formula predicts, which reaches one
position past an array of extent 5. The call returns this error instead of an array. Six samples fill three whole tiles
and the same kernel runs.

Keep `in_bounds` if callers must supply whole tiles of two. To accept an odd length, return to the [first
program](#example), including its `main`. The masked boundary drops the extra write, so the call for five samples
succeeds and the assertion checks its result.

## Further Examples

- The [kernel README](https://github.com/eaplatanios/ryft/blob/main/crates/ryft-kernels/README.md) compiles this
  kernel for a GPU target, reuses one specialization across calls and compares alternative implementations.
- The [cuTile example](https://github.com/eaplatanios/ryft/blob/main/crates/ryft/examples/kernels/cutile.rs)
  runs a kernel on the host and on an NVIDIA GPU and compares the results.
- [Inlining a Tile Pullback](using-kernels-in-programs.md#inlining-a-tile-pullback) shows how to differentiate one tile
  at a time while an enclosing kernel visits the grid.
