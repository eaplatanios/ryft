# Meshes and Sharded Arrays

A _mesh_ arranges devices in a grid with named axes, and a _sharding_ says how each dimension of an array is split
over those axes. Together they decide which part of an array, its _device shard_, each device holds.

This chapter places a matrix of shape `[4, 2]` on the four CPU devices that the XLA CPU plugin creates by default,
prints the device shard of each device, moves the split twice and checks that a computation on the sharded matrix
matches the same computation on the host. You should know how to create a session and place an array, as
[Sessions and Platforms](../xla/sessions-and-platforms.md) shows. The chapter applies to the XLA backend only.

## Example

The only dependency is `ryft` with its `xla` feature:

```toml
{{#include ../../generated/sharding-meshes.toml}}
```

```rust
{{#include ../../examples/sharding/meshes.rs:imports}}

{{#include ../../examples/sharding/meshes.rs:print_shards}}

{{#include ../../examples/sharding/meshes.rs:main}}
```

On a host without an accelerator feature, follow device 0 through the three placements. Compare its shape and values
with device 1 after each step, then check the column sums on the last line.

```text
{{#include ../../examples/sharding/meshes_output.txt}}
```

## How Placement Works

### Defining a Mesh

[`Session::mesh`](../api/ryft_xla/sessions/struct.Session.html#method.mesh) builds a
[`DeviceMesh`](../api/ryft/struct.DeviceMesh.html) from a list of
[`MeshAxis`](../api/ryft/struct.MeshAxis.html) values over the first devices of the session, in order. Here the axis
`x` has two positions and `y` has two, so the mesh covers all four devices. Positions are numbered row-major, so the
device at `x = i` and `y = j` is device `2i + j`:

```text
                y = 0      y = 1
             ┌──────────┬──────────┐
     x = 0   │ device 0 │ device 1 │
             ├──────────┼──────────┤
     x = 1   │ device 2 │ device 3 │
             └──────────┴──────────┘
```

The mesh has two parts. `mesh.logical_mesh()` is the
[`LogicalMesh`](../api/ryft/struct.LogicalMesh.html), the names, sizes and types of the axes, which is all that
types and shardings refer to. The `DeviceMesh` adds the concrete devices.

### Axis Types

Each axis has a [`MeshAxisType`](../api/ryft/enum.MeshAxisType.html), which decides who is responsible for placement
along it:

| Type | Placement along the axis |
|---|---|
| `Explicit` | Recorded in the type of every array, so each operation knows it before compilation. |
| `Auto` | Chosen by the XLA compiler. Types never record it. |
| `Manual` | Managed by the program inside a `shard_map`, as [the next chapter](manual-parallelism-with-shard-map.md) shows. |

The output shows the difference. Each array is printed twice: `type` is its type, and `sharding` is where its device
shards actually are, which [`Array::sharding`](../api/ryft_xla/arrays/struct.Array.html#method.sharding) reports.
Along an explicit axis the two always agree. Along an auto axis only `sharding` has the placement.

### Placing the Matrix

A [`Sharding`](../api/ryft/struct.Sharding.html) has one
[`ShardingDimension`](../api/ryft/enum.ShardingDimension.html) per dimension of the array. `rows` splits dimension 0
over `x` and replicates dimension 1. [`Placement::new`](../api/ryft/struct.Placement.html) pairs it with the
`DeviceMesh`, and [`Session::place`](../api/ryft_xla/sessions/struct.Session.html#method.place) uploads the matrix
there.

The two positions along `x` each receive two rows, as `shape = [2, 2]` shows. The sharding does not name `y`, so the
matrix is replicated along it, and devices 0 and 1 hold the same rows, as do devices 2 and 3.

`print_shards` reads every device shard on its own.
[`Array::addressable_shards`](../api/ryft_xla/arrays/struct.Array.html#method.addressable_shards) lists the shards
whose buffers this process holds, which is all of them in a single process, and
[`ArrayShard::copy_to_host_bytes`](../api/ryft_xla/arrays/shards/struct.ArrayShard.html#method.copy_to_host_bytes)
copies one device shard to the host in row-major order.

### Resharding

[`reshard`](../api/ryft/trait.Reshard.html) moves an array to another sharding over explicit axes. The result has the
same elements in a new place, and its type records the new sharding, `[{}, {'x'}]`. Each device now holds one column
of four rows. Because the type changed, every later operation, and every compiled function that receives the array,
knows that the columns are split.

A sharding also records whether a reduction is pending or complete along a mesh axis. Along an _unreduced_ axis each
device holds a partial result. [`UnreducedKind`](../api/ryft/enum.UnreducedKind.html) tells Ryft how to combine the
partial results. If the devices along `x` hold 1 and 5, the global value is 6 for the default `Sum`, 5 for `Max` and 1
for `Min`. Along a _reduced_ axis each device already has the same result. A reshard moves data and performs no
reduction, so the target must preserve the reduction state, including its kind.

### Constraining Over an Auto Axis

[`constrain_sharding`](../api/ryft/trait.ConstrainSharding.html) asks the compiler to place an array along auto axes.
The constraint splits dimension 0 over `y`, so each device ends up with two elements, a quarter of the matrix. The
type is unchanged, because types do not record placement over auto axes, while `sharding` reports
`[{'y'}, {'x'}]`. The constraint keeps the tracked split over `x` and adds the split over `y`.

### Checking the Global Result

The sum over dimension 0 combines elements that live on different devices. The type of the result keeps the explicit
split of the columns, `[{'x'}]`.
[`Array::copy_to_host`](../api/ryft_xla/arrays/struct.Array.html#method.copy_to_host) assembles the global value from
the device shards, and it equals the sum of the unsharded matrix on the host, `[12, 16]`.

To check your reading of a sharding, change `rows` to split dimension 0 over both axes, with
`ShardingDimension::sharded(["x", "y"])`. Each device then holds one row of shape `[1, 2]`, in the order of the
devices. The type of the placed matrix records only `[{'x'}, {}]`, while `sharding` reports `[{'x', 'y'}, {}]`,
because the part of the split along `y` is over an auto axis. A dimension whose extent the axes do not divide is still
placed. With three rows split over `x`, devices 0 and 1 hold two rows and devices 2 and 3 hold one.

## Explicit Versus Auto Axes

Each operation accepts only the axis type that it is meant for. Resharding `resharded` to a sharding that splits
dimension 0 over the auto axis `y` fails. The error says that `reshard` cannot target auto mesh axes and tells you to
use `constrain_sharding` to constrain placement over them.

Constraining it over the explicit axis `x` fails the other way. The error says that `constrain_sharding` can only
constrain placement over auto mesh axes, that `x` is not one, and that `reshard` is the operation for explicit axes.

Choose an explicit axis when the placement should be part of the program's types, for example to keep a batch split
the same in every function. Choose an auto axis when the compiler may decide and a constraint at a few points is
enough. [`explicit_axes`](../api/ryft/fn.explicit_axes.html) and [`auto_axes`](../api/ryft/fn.auto_axes.html)
switch the type of selected axes for the duration of a function.

## Further Examples

- [Manual Parallelism with `shard_map`](manual-parallelism-with-shard-map.md) runs one function per device over a
  manual axis and exchanges values with a collective.
- [Differentiation and Sharding](../differentiation/differentiation-and-sharding.md) reads the shardings of
  gradients and finds the communication in a compiled program.
- [Multiple Processes](multiple-processes.md) builds a mesh whose devices belong to different processes.
- The [`Sharding`](../api/ryft/struct.Sharding.html) reference describes unreduced and reduced axes, and
  [`Sharding::visualize`](../api/ryft/struct.Sharding.html#method.visualize) draws a rank-1 or rank-2 sharding as a
  grid.
