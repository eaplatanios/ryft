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

`cargo run` prints the same lines on both backends.

```text
{{#include ../../examples/references/transforms_output.txt}}
```

Differentiation and the scan both keep their mutations. The state holds 6 after differentiation, and the total holds 6
after the running sum.

## How Transforms Treat References

### Gradients with Respect to Contents

Let $r_0$ be the contents of the reference when the function starts. The function adds the stored value to itself, so
the reference holds $r_1 = 2 r_0$, and it returns

$$ f(r_0) = r_1^2 = 4 r_0^2 , \qquad f'(r_0) = 8 r_0 . $$

At $r_0 = 3$ the value is $36$ and the derivative is $24$, which is what the program prints. The gradient of an input of
type `ref<T>` has the type of the gradient of an input of type `T`. It is the derivative with respect to the contents
that the reference held when the call started. Here it is the scalar `24.0`, not a reference.

The function runs exactly once and keeps its mutation, so the reference holds 6 afterward. A second call therefore
starts from different contents. Repeat the call to `differentiate_at` right after the first one, and the program prints
`value = 144.0, gradient = 48.0` and a state of 12, because $f(6) = 144$ and $f'(6) = 48$. The [differentiation
module](../api/ryft/differentiation/index.html#gradients-of-reference-inputs) states this contract and how to seed a
nonzero cotangent for the final contents.

### Carrying a Reference Through `scan`

[`scan`](../api/ryft/fn.scan.html) calls its body with the iteration index, the carry and one slice of each stacked
input, and it stacks the second output of the body into an output array. Here the carry is the reference `total` and the
stacked input is `values`. The body adds the current element into the reference and returns the reference itself as the
next carry. A body must return each reference carry as the same reference that it received. Return a new reference
instead, such as `sum.reference_new()?`, and the scan fails with "`scan` body does not return carry 0 as the reference
it entered with, so the loop state has no fixed point".

The running sums `[1, 3, 6]` are the stacked output. The final total is not an output at all. It is the new contents of
`total`, which the program reads after the scan.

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

It prints the traced program, the discharged program, what the discharge recorded about the reference, and the outputs
of the discharged program:

```text
{{#include ../../examples/references/discharge_output.txt}}
```

The first program takes the reference as input `%0` of type `ref<f32[]>`. Its scan carries `%0`, and the body updates
and reads it with `reference_add_update` and `reference_read` and returns it unchanged. The traced program returns only
the sums, because the total lives in the reference.

The discharged program has no reference left. Input `%0` is now an `f32[]` holding the initial contents. The update
became an `add` whose result the body returns as its next carry, so the state flows through the loop as data. The scan
returns the final carry as `%2`, and the program appends it as a second output after the public output `%3`. The
[binding](../api/ryft/struct.ExternalReferenceBinding.html) records that the reference that the caller passes as input 0
receives its final contents from output 1. `public outputs: 1` marks where the outputs of the original program end.
Interpreting the discharged program with an initial total of 10 returns the sums `[11, 13, 16]` and the final total 16.

[`discharge_references`](../api/ryft/struct.Program.html#method.discharge_references) works on a program whose inputs
and outputs are flat lists, which is why the program calls `into_flat_program` first. Its argument counts the leading
inputs that came from captures, and this program has none. A reference that a program allocates for itself disappears in
the discharge, and only references that the caller passes in become inputs and outputs.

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
