# Manual Parallelism with `shard_map`

With explicit and auto mesh axes, you write a function of global arrays, and XLA decides what each device computes and
which values the devices exchange. A `shard_map` turns this around along a _manual_ axis. You write the function that
one device runs on its own device shards, and you exchange values between devices yourself, with a _collective_, an
operation in which every device along an axis takes part.

This chapter normalizes eight samples split over the four CPU devices. Each device sums its own samples, one collective
adds the four partial sums and each device divides its samples by the total. You will compare the local and global
shapes, check the result against the host, and see why Ryft rejects a local sum declared replicated. You should know how
meshes and shardings work, as [Meshes and Sharded Arrays](meshes-and-sharded-arrays.md) explains. The chapter applies to
the XLA backend only.

## Example

The only dependency is `ryft` with its `xla` feature. `print_shards` is the function of the previous chapter:

```toml
{{#include ../../generated/sharding-shard-map.toml}}
```

```rust
{{#include ../../examples/sharding/shard_map.rs:imports}}

{{#include ../../examples/sharding/meshes.rs:print_shards}}

{{#include ../../examples/sharding/shard_map.rs:main}}
```

Compare the first two lines. The global input holds eight samples and the local input holds two. Look for
`varying_manual={'x'}` on the local sum and see where it disappears. The last line reports the error for both attempts
to return the local sum as a replicated output.

```text
{{#include ../../examples/sharding/shard_map_output.txt}}
```

## How a `shard_map` Runs

### Global and Local Values

[`shard_map`](../api/ryft/fn.shard_map.html) takes the function to run on each device, its global inputs, the logical
mesh, one sharding per input, one sharding per output and [`ShardMapOptions`](../api/ryft/struct.ShardMapOptions.html).
The default options make every manual axis of the mesh _active_, so the function runs once for each of the four
positions along `x`.

The input sharding decides what each device receives. The global input is `f32[8]` split over `x`, so the function
sees a local input of type `f32[2]`, the device shard of the device that runs it. The output shardings work the other
way. `normalized` is split over `x`, so the four local `f32[2]` results are concatenated in mesh order into a global
`f32[8]`, and each device keeps its own device shard, as the printed shards show. `total` is replicated, so the global
value is the local value, and every device holds a copy of 36.

The function is traced once, with a tracer for its local input, which is why each `println!` in it prints a type, and
only once, rather than a value for each device. The XLA backend then runs the traced program on the four devices. The
values that `shard_map` returns are ordinary XLA arrays, so the program reads them back with
[`Array::copy_to_host`](../api/ryft_xla/arrays/struct.Array.html#method.copy_to_host) and checks them against
$\frac{i}{36}$ for the samples $i = 1, \dots, 8$.

### Manual Variation

Inside the function, each type records along which active axes its value may differ between devices, as
`varying_manual={'x'}`. The local input varies along `x`, because each device received other samples, and so does the
local sum, which is 3, 7, 11 or 15, depending on the device. Outside the function, a split over a manual axis is only a
placement, so the type of the global input records no variation, as the first line of the output shows. The
`shard_map` boundary turns that placement into the variation of the local input.

[`parallel_reduce`](../api/ryft/trait.ParallelReduce.html) with `ReductionKind::Sum` adds the local sums of all
devices along `x`. Every device receives the same total, 36, and its type no longer varies along `x`. Dividing the
varying samples by the invariant total gives a value that varies again, which the split output sharding requires.

Change `ReductionKind::Sum` to `ReductionKind::Mean` in the call of `parallel_reduce`, and every device receives 9, the
mean of the four local sums. The normalized samples then sum to 4, so the first assertion fails. Restore
`ReductionKind::Sum` to normalize the samples by their global sum.

## An Output That Differs Across Devices

The program tries to return the local sum as a replicated output twice. The original samples would produce sums of 3, 7,
11 and 15. With eight ones, every device would get 2. In both cases `varying_manual={'x'}` means that the sums **may**
differ. Ryft checks replication while tracing, before the devices compute any sums. The program checks that both calls
fail with
[`ShardMapError::OutputVaryingAlongUntiledManualAxis`](../api/ryft/enum.ShardMapError.html#variant.OutputVaryingAlongUntiledManualAxis).
The diagnostic names body output #0 and the active manual axis `x`, which its output sharding does not tile.

Choose the output sharding according to the result you want. For one total, use a collective and replicate its result,
as the first call does. To keep all four sums, follow the second call. A scalar has no dimension to split, so each
device reshapes its sum from `f32[]` to `f32[1]`. The output sharding `split` then joins these four pieces in mesh order
into the vector `[3, 7, 11, 15]`, which the program checks on the host.

Ryft also rejects the opposite mistake of returning an invariant value through an output sharding that splits over `x`.
The error is `ShardMapError::OutputNotVaryingAlongTiledManualAxis`, whose message suggests `parallel_vary`.

If you can guarantee equal copies for every allowed input but the output type cannot establish that,
[`with_check_output_replication(false)`](../api/ryft/struct.ShardMapOptions.html#method.with_check_output_replication)
lets the compiler trust that promise while keeping variation tracking inside the body. The promise must also hold for
all differentiated computations. The Reference backend checks the resulting copies at run time. The promise would be
wrong for the local sum of arbitrary samples.

[`with_check_manual_variation(false)`](../api/ryft/struct.ShardMapOptions.html#method.with_check_manual_variation) goes
further. It also disables variation tracking for active manual axes inside the body. You then have to guarantee that
replicated outputs, final states of replicated references and scalars used as dimensions agree across devices. This
example keeps both checks enabled.

Every device runs the same traced function, so every device reaches the collectives of the body in the same order.
Control flow keeps that order only if the devices agree on it. The reference backend, which emulates the devices in
lockstep, requires the devices to agree on the predicate of every `while` and `condition` whose body or branches run a
collective over a manual axis, as the [`shard_map` module](../api/ryft/operations/sharding/shard_map/index.html)
reference describes. This chapter does not run such a body. When the devices belong to several processes, every
process must also issue its programs over the shared mesh in the same order, as
[Multiple Processes](multiple-processes.md) explains.

## Further Examples

- [Differentiation and Sharding](../differentiation/differentiation-and-sharding.md) differentiates through a
  `shard_map` and finds the collective that the gradient adds.
- [Multiple Processes](multiple-processes.md) joins two processes into one mesh and shows what a collective across
  them requires.
- [`shard_map_along`](../api/ryft/fn.shard_map_along.html) maps over a single manual axis and selects the dimension
  of each input and output that is placed along it, and
  [`shard_map_with_inferred_input_shardings`](../api/ryft/fn.shard_map_with_inferred_input_shardings.html) takes the
  input shardings from the input types.
- The JAX guide to [`shard_map`](https://docs.jax.dev/en/latest/notebooks/shard_map.html) explains the same model with
  more collectives.
