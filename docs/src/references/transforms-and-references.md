# Transforms and References

A function that updates a reference can still be differentiated, looped and compiled. This chapter differentiates with
respect to the contents of a reference, carries a reference through a `scan` that computes a running sum, and compiles
that running sum with XLA. It then prints the programs that show how Ryft turns the state of a reference into ordinary
inputs and outputs.

It assumes you have read [Introduction to References](introduction-to-references.md), which creates, updates and freezes
a reference, and [Differentiation](../differentiation/differentiation.md), which introduces `differentiate_at` and
`value_and_gradient`. The XLA program also compiles a function, which [Just-In-Time
Compilation](../compilation/just-in-time-compilation.md) explains for functions without references.

## Example

The calculation is the same on both backends. Pick the backend you want to run. Each choice has its own dependency
entries and a complete program for `src/main.rs`.

<div class="tabs" data-tabs-key="backend">

### Reference

The only dependency is `ryft`. Setting `default-features = false` runs the example without XLA.

```toml
{{#include ../../generated/references-transforms-reference.toml}}
```

```rust
{{#include ../../examples/references/transforms_reference.rs:imports}}

{{#include ../../examples/references/transforms_reference.rs:main}}
```

### XLA

Add `features = ["xla"]` to the `ryft` dependency. The first build downloads a native library of about 160 MB unless a
copy is already cached.

```toml
{{#include ../../generated/references-transforms-xla.toml}}
```

The program differentiates eagerly, one operation at a time, and compiles the running sum with `jit_statefully`.
[Compiling a Function That Updates a Reference](#compiling-a-function-that-updates-a-reference) explains what that
function adds to `jit`.

```rust
{{#include ../../examples/references/transforms_xla.rs:imports}}

{{#include ../../examples/references/transforms_xla.rs:main}}
```

</div>

### What You Should See

Run `cargo run` on either backend. The two calls differentiate the same function. Predict the second gradient from the
contents of `state` after the first call.

```text
{{#include ../../examples/references/transforms_output.txt}}
```

The two calls update `state` from 3 to 6 and then to 12. The running sum uses a separate reference, `total`, that starts
at 0 and ends at 6.

## How Transforms Treat References

### Gradients with Respect to Contents

Let $r_0$ be the contents of the reference when the function starts. The function adds the stored value to itself, so
the reference holds $r_1 = 2 r_0$, and it returns

$$ f(r_0) = r_1^2 = 4 r_0^2 , \qquad f'(r_0) = 8 r_0 . $$

The first call starts at $r_0 = 3$, so $f(3) = 36$ and $f'(3) = 24$. The gradient of an input of type `ref<T>` has the
type of the gradient of an input of type `T`. Here it is the scalar `24.0`, the derivative with respect to the contents
the reference held when the call started.

Each call applies the mutation once. Cloning the handle keeps the same storage, so the second call starts at $r_0 = 6$,
returns $f(6) = 144$ and $f'(6) = 48$, and leaves 12 in `state`. The program checks both gradients. The [differentiation
module](../api/ryft/differentiation/index.html#gradients-of-reference-inputs) states this contract and explains how to
seed a non-zero cotangent for the final contents.

### Carrying a Reference Through `scan`

[`scan`](../api/ryft/fn.scan.html) calls its body with the iteration index, the carry and one slice of each stacked
input. It stacks the second output of the body into an output array. Here the carry is the reference `total` and the
stacked input is `values`. The body adds the current element to `total` and returns the same reference as the next
carry.

Why return the same handle? Try replacing `Ok((total, sum))` with `Ok((sum.reference_new()?, sum))`. The stored number
is the same, but the new reference names a different allocation. Ryft rejects the change because it can no longer
identify carry 0 with the reference that entered the loop. Look for "the loop state has no fixed point" in the error.

The running sums `[1, 3, 6]` are the stacked output. The example discards the handle that `scan` returns as its final
carry. It can still read the final total through `total` because that handle names the same allocation. If you tried
allocating a new reference in the body, restore `Ok((total, sum))` to keep the original carry.

## How State Becomes Inputs and Outputs

To see what a transform does with a reference, trace the running sum into a program and _discharge_ its references,
which rewrites every reference as explicit values. This program is complete. It runs on the reference backend and uses
the same dependency entries as the [reference example](#reference):

```toml
{{#include ../../generated/references-discharge.toml}}
```

```rust
{{#include ../../examples/references/discharge.rs:imports}}

{{#include ../../examples/references/discharge.rs:main}}
```

Compare the first input `%0` and the outer `in` line in the two programs. Discharging the reference changes `%0` from
`ref<f32[]>` to `f32[]` and adds `%2` to the outputs. The last two lines show what those outputs hold when the initial
total is 10.

```text
{{#include ../../examples/references/discharge_output.txt}}
```

The first program takes the reference as input `%0` of type `ref<f32[]>`. Its scan carries that reference, and the body
updates and reads it with `reference_add_update` and `reference_read`. The body returns the same handle with changed
contents. The traced program returns only the sums, because the total lives in the reference.

The discharged program has no reference left. Input `%0` is now an `f32[]` holding the initial contents. The update
became an `add` whose result the body returns as its next carry, so the state flows through the loop as data. The scan
returns the final carry as `%2`, and the program appends it as a second output after the public output `%3`. The
[binding](../api/ryft/struct.ExternalReferenceBinding.html) records that the reference that the caller passes as input 0
receives its final contents from output 1. `public outputs: 1` marks where the outputs of the original program end.
Interpreting the discharged program with an initial total of 10 returns the sums `[11, 13, 16]` and the final total 16.

[`discharge_references`](../api/ryft/struct.Program.html#method.discharge_references) works on a program whose inputs
and outputs are flat lists, which is why the program calls `into_flat_program` first. Its argument counts the leading
inputs that came from captures, and this program has none.

A local allocation needs no state at the program boundary. Each external reference supplies an input with its initial
contents. Only a reference that the program can mutate needs a hidden output for the caller to write back. A read-only
reference has [`output_index`](../api/ryft/struct.ExternalReferenceBinding.html#method.output_index) equal to `None`.

Try making `total` read-only in the discharge example. Remove `total.add_update(&value)?;` and the `ReferenceAddUpdate`
import. Change the scan body parameters to `|_, total, _|` and replace the last assertion with
`assert_eq!(outputs.len(), 1);`. Every iteration now reads 10. Look for `output_index: None` in the binding and a single
output, `[10.0, 10.0, 10.0]`. Restore the original program to see the final state return as a second output.

### Compiling a Function That Updates a Reference

The XLA program compiles the running sum with `jit_statefully` rather than `jit`. The inputs of `jit` are arrays, and
the inputs of [`jit_statefully`](../api/ryft_xla/compilation/functions/fn.jit_statefully.html) are XLA array IR values,
so a reference can be one of them. Before compiling, the XLA backend discharges the references of the function as above.
The executable takes the contents of `total` as an ordinary input and returns its final contents as an extra output.
After the execution, the dispatcher writes that output into the same reference and returns only the sums. The [external
reference ABI](../api/ryft_xla/compilation/index.html#external-reference-abi) describes this boundary, including which
references it accepts. For example, the reference inputs of one call must be distinct roots, and a view cannot cross the
boundary.

A reference that a compiled function allocates and frees inside itself needs no stateful dispatcher, because its
discharge leaves nothing at the boundary. This chapter does not run such a function.

### References and `shard_map`

The [`shard_map`](../api/ryft/fn.shard_map.html) function accepts array leaves only, so its inputs cannot be references.
A map whose body takes references is built from an explicitly constructed program with
[`ShardMapOperation::from_program`](../api/ryft/struct.ShardMapOperation.html#method.from_program), under the ownership
rules of [references under
`shard_map`](../api/ryft/operations/sharding/shard_map/index.html#references-under-shard_map), where each device owns
the shard of the reference that its input sharding assigns to it. That interface belongs to the operation internals, and
this chapter does not demonstrate it.

## A Reference Placed Without a Sharding

On XLA, a compiled function keeps the state of each reference with a sharding over its mesh, and it accepts a reference
only if the array inside it already carries that sharding. Place the initial total with `PlacementOptions::default()`,
as the program places `values`, and the call to `execute` fails, because "external state input 0 reference type `f32[]`
does not refine effective compiled state type `f32[][sharding={mesh<[]>, []}]`".

The default placement uploads the array to a device without recording a sharding in its type. The program avoids this by
placing the total with a [`Placement`](../api/ryft/struct.Placement.html) that pairs the mesh of the compiled function
with a replicated sharding of rank 0. The `values` input is an ordinary array and needs no such placement.

## Further Examples

- [Control Flow](../operations/control-flow.md) covers `scan` and the other loops for functions without references.
- [Manual Parallelism with `shard_map`](../sharding/manual-parallelism-with-shard-map.md) runs a body on every device of
  a mesh.
- The API reference for [`jit_statefully`](../api/ryft_xla/compilation/functions/fn.jit_statefully.html) and the
  [stateful call shape](../api/ryft_xla/compilation/index.html#stateful-call-shape) shows how captured references enter
  a compiled function.
