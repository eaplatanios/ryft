# Arrays and Array IR Values

A built-in `Array` or an XLA array is always one array. Some computations also need a runtime extent or a piece of
mutable state to flow through them as a value. This page shows the value representation that carries both, when you need
it and how it differs between the two backends.

It assumes you have read [Backends and Contexts](backends-and-contexts.md). You will repeat the energy calculation with
_array IR values_, values that each hold an array, a runtime dimension or a reference, then record a program that reads
the length of a signal as a dimension, and finally keep a running total in a reference.

## Example

Both programs compute the energy and the mean power of the samples $(-2, 0, 3)$, record the mean power for a signal of
any length from 1 to 8, replay it for two lengths and add the energies of both signals into a reference. Pick the
backend you want to run. Each choice has its own dependency entries and a complete program for `src/main.rs`.

<div class="tabs" data-tabs-key="backend">

### Reference

The only dependency is `ryft`. Setting `default-features = false` runs the example without XLA. The array IR value of
the reference backend is [`ArrayIrValue<Array>`](../api/ryft/enum.ArrayIrValue.html).

```toml
{{#include ../../generated/ir-values-reference.toml}}
```

```rust
{{#include ../../examples/ir_values/reference.rs:imports}}

{{#include ../../examples/introduction/energy.rs:energy}}

{{#include ../../examples/ir_values/power.rs:power}}

{{#include ../../examples/ir_values/reference.rs:main}}
```

### XLA

Add `features = ["xla"]` to the `ryft` dependency. The first build downloads a native library of about 160 MB unless a
copy is already cached. The array IR value of XLA is [`ryft::xla::Value`](../api/ryft_xla/values/enum.Value.html).

```toml
{{#include ../../generated/ir-values-xla.toml}}
```

```rust
{{#include ../../examples/ir_values/xla.rs:imports}}

{{#include ../../examples/introduction/energy.rs:energy}}

{{#include ../../examples/ir_values/power.rs:power}}

{{#include ../../examples/ir_values/xla.rs:main}}
```

`energy` and `mean_power` are the same as in the reference program. `main` places every array on a device, traces
through the session and replays the program with `interpret_in_context`, because a recorded XLA program holds no session
([Choosing the Context of a Replay](backends-and-contexts.md#choosing-the-context-of-a-replay) explains why).

</div>

### What You Should See

`cargo run` prints the same lines on both backends:

```text
{{#include ../../examples/ir_values/output.txt}}
```

The mean power of $(-2, 0, 3)$ is $13 / 3 \approx 4.333$ and that of $(1, 2, 2, 4)$ is $25 / 4 = 6.25$. Both come from
one recorded program. The total energy is $13 + 25 = 38$.

## How Array IR Values Work

### The Same Computation

`energy` asks only for `Mul + Reduce`. An array IR value that holds an array provides both by applying them to that
array, so `energy(samples.clone())` prints 13 as it does for a plain array. A dimension or a reference has no elements
to multiply, so `energy` only makes sense for the array member.

`mean_power` asks for [`ArrayIrOperations`](../api/ryft/trait.ArrayIrOperations.html), the bundle of capabilities of
array IR values. It adds operations across the three kinds of member, such as
[`dimension_size`](../api/ryft/trait.DimensionSize.html), which reads the extent of an axis as a dimension, and
[`to_scalar`](../api/ryft/trait.DimensionToScalar.html), which turns a dimension into a rank-0 `I64` array. Eagerly,
both return what the input already knows: three samples, then the scalar 3.

### When a Dimension Must Travel

The signal type `f32[length]` has a dynamic dimension. `length` is a variable with bounds, and every signal with 1 to 8
samples has that type. A program traced at this type has to work for all of those lengths, so the number of samples is
not a constant that the program can contain.

The trace over built-in arrays fails at the first `dimension_size`, and the program checks that the error ends with the
advice to "use array IR values for dynamic extents". A program over arrays can only contain arrays, so it has no way to
represent the extent as a value. Reading the extent was the problem, not the dynamic type itself. Tracing `energy` alone
at `f32[length]` over built-in arrays succeeds, and the program replays on four samples, because no operation in
`energy` needs the extent as a value.

Traced over array IR values, the same read becomes an instruction whose output is a dimension. In the program that the
output prints, `%1:dimension<length ∈ [1, 9)>` carries the length of whatever signal the replay supplies. It turns into
the scalar `%3`, and `%6` divides the energy `%5` by it. That is why the one program prints 4.3333335 for three samples
and 6.25 for four. A dimension has to travel with the arrays whenever a computation uses an extent as data or creates an
array whose extent is only known at run time.

### When a Reference Must Travel

A _reference_ is a handle to mutable storage. `zero.reference_new()` allocates one that holds the scalar 0, `add_update`
adds each energy into the stored value and `freeze` ends the allocation and returns its final contents, 38. An `Array`
is an immutable value and has no reference member, so a function that updates state in place has to receive that state
as an array IR value. [Introduction to References](../references/introduction-to-references.md) covers reads, writes and
views, and [Transforms and References](../references/transforms-and-references.md) traces a function that takes a
reference as an input.

### Reference and XLA Array IR Values

Each backend offers both representations. The array IR value wraps the backend's array type and adds the two other
members:

| Backend | One array | Array, dimension or reference |
|---|---|---|
| Reference | `Array` | `ArrayIrValue<Array>` |
| XLA | `ryft::xla::Array` | `ryft::xla::Value` |

The two array IR values differ in where their members belong. A dimension in `ArrayIrValue<Array>` is a checked host
number, and the context of every member is an eager context that holds no state. Every member of `ryft::xla::Value`,
including a dimension, carries the session it belongs to, and its context is that
[`Session`](../api/ryft_xla/sessions/struct.Session.html). That is why `mean_power` on XLA returns an array that
`copy_to_host` can read back, even though its divisor started as a dimension.

The two backends print the same lines, but they still take different paths. The reference backend computes each
operation in Rust on the host, while XLA compiles each array operation for the device of the session, even when that
device is the CPU of the same machine.

## Where to Go Next

- The [MLP example](https://github.com/eaplatanios/ryft/blob/main/crates/ryft/examples/models/mlp.rs) trains one model
  on all four representations in the table, with a generic training loop like the one in [Writing Backend-Independent
  Code](writing-backend-independent-code.md).
- [Dynamic Shapes and Padding](../compilation/dynamic-shapes-and-padding.md) compiles one XLA function for a range of
  input lengths.
- [Introduction to References](../references/introduction-to-references.md) explains the lifecycle of a reference.

The API reference for [`ArrayIrType`](../api/ryft/enum.ArrayIrType.html) lists the types of the three members, and that
of [`DimensionBounds`](../api/ryft/struct.DimensionBounds.html) explains how bounds limit a dynamic dimension.
