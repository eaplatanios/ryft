# Rematerialization

Reverse mode differentiation runs a function forward, keeps some of its intermediate values, and uses them when it works
backward from the output. In a deep model those saved values can take a large share of the memory that differentiation
uses. _Rematerialization_ trades recomputation for that memory. It saves fewer values and recomputes the others during
the backward computation. It is sometimes called gradient checkpointing, which is unrelated to saving training state
with `ryft::checkpoints`.

This chapter assumes you have read [Differentiation](differentiation.md). [Custom Derivatives](custom-derivatives.md)
introduces _residuals_, the values that the forward computation saves for the backward computation, and this chapter
uses the same word. You will list the residuals of one function with `saved_residuals`, compare the policies that
decide which of them `rematerialize` keeps, save a value by name, write a policy of your own, and offload a saved value
to host memory.

## A Layer With a Tagged Value

The function is one layer followed by a reduction. With an input $x$ of four elements and weights $w$ of shape `[4, 3]`,
it computes

$$ h = x \cdot w , \qquad a = \sin(h) , \qquad y = \sum_j a_j^2 , $$

and tags $h$ with the name `hidden`, which the policies below can refer to:

```rust
{{#include ../../examples/rematerialization/layer.rs:layer}}
```

Working backward from $\bar y = 1$, the derivative needs $a$ to compute $\bar a = 2a\,\bar y$, then $\cos(h)$ to compute
$\bar h = \cos(h)\,\bar a$, and finally $w$ and $x$ for $\bar x = w\,\bar h$ and $\bar w = x\,\bar h^\top$. Those four
values are what reverse mode saves when nothing is rematerialized.

## Example

The function and the calculation are the same on both backends. Each choice has its own dependency entries and a
complete program for `src/main.rs`.

<div class="tabs" data-tabs-key="backend">

### Reference

The only dependency is `ryft`. Setting `default-features = false` runs the example without XLA.

```toml
{{#include ../../generated/rematerialization-reference.toml}}
```

```rust
{{#include ../../examples/rematerialization/reference.rs:imports}}

{{#include ../../examples/rematerialization/layer.rs:layer}}

{{#include ../../examples/rematerialization/reference.rs:main}}
```

### XLA

Add `features = ["xla"]` to the `ryft` dependency. The first build downloads a native library of about 160 MB unless a
copy is already cached.

```toml
{{#include ../../generated/rematerialization-xla.toml}}
```

The program places the inputs on a device before each gradient and copies the gradients to the host to compare them.
`ArrayTracer` names the context of XLA arrays. The layer, the policies and the lists of saved values are unchanged.

```rust
{{#include ../../examples/rematerialization/xla.rs:imports}}

{{#include ../../examples/rematerialization/layer.rs:layer}}

{{#include ../../examples/rematerialization/xla.rs:main}}
```

</div>

### What You Should See

`cargo run` prints the same lines on both backends:

```text
{{#include ../../examples/rematerialization/output.txt}}
```

Each block lists the values that one variant saves for the backward computation. The program also checks that every
policy produces the gradient of `layer` without rematerialization. A policy changes what is kept and what is
recomputed, never the result beyond rounding. The reference program compares the gradients exactly. The XLA program
allows a difference of 1e-6, because a recomputed value can round differently from a saved one. On the XLA CPU plugin
the gradients agree exactly. On a DGX Spark with one NVIDIA GB10 and the CUDA 13.4 runtime libraries, one run differed
in the last digit of a gradient, and five later runs printed the same output as the CPU plugin.

## How Rematerialization Works

### Listing What Is Saved

[`saved_residuals`](../api/ryft/fn.saved_residuals.html) traces a function at the given input types, prepares it for
reverse mode and reports each residual with its type and where it comes from: an input by its position among the
flattened inputs, a tagged value by its name, or the output of an operation by the operation's name. The list is in the
order in which the backward computation receives the values, which is why the weights, input 1, come before $x$. It runs
nothing, so it needs types rather than arrays.

The first block matches the analysis above. Without rematerialization, reverse mode keeps $w$, $x$, $\cos(h)$ and
$\sin(h)$.

### Choosing a Policy

[`rematerialize`](../api/ryft/fn.rematerialize.html) wraps a closure in a function that is differentiated like any
other, but whose residuals are decided by a _residual policy_. The closure annotates its input with `ArrayTracer` for
the same reason a composite does. The default policy keeps only the inputs, so the backward computation repeats the dot
product, the sine and the cosine. [`with_policy`](../api/ryft/struct.RematerializedFunction.html#method.with_policy)
selects another one:

| Policy | Saves | Recomputes |
|---|---|---|
| [`NothingSavable`](../api/ryft/struct.NothingSavable.html), the default | The inputs | Everything else |
| [`EverythingSavable`](../api/ryft/struct.EverythingSavable.html) | Every residual | Nothing |
| [`DotsSavable`](../api/ryft/struct.DotsSavable.html) | Dot product outputs | Everything else |
| [`SaveOnlyTheseNames`](../api/ryft/struct.SaveOnlyTheseNames.html) | Values with a listed tag | Everything else |

`EverythingSavable` saves what plain differentiation saves. `DotsSavable` keeps $h$ and recomputes $\sin(h)$ and
$\cos(h)$ from it. This is a common choice for models, because a dot product is expensive to repeat and the elementwise
operations after it are cheap. Every block lists the two inputs, because the derivatives of the dot product need them
and any recomputation starts from them. Values that cannot be recomputed safely, such as reads of a reference that the
function shares with its caller, are saved under every policy as well.

The recomputation is placed behind an optimization barrier, which keeps a compiler such as XLA from merging it back into
the forward computation and undoing the savings.
[`with_optimization_barrier`](../api/ryft/struct.RematerializedFunction.html#method.with_optimization_barrier) explains
when to turn the barrier off.

### Saving a Value by Name

[`tag`](../api/ryft/trait.Tag.html) returns its input unchanged and attaches a name to it, which survives
differentiation. `SaveOnlyTheseNames::new(["hidden"])` saves the tagged value, reported as tagged `hidden`, and
recomputes everything else. Tags let you choose values by their role in your model rather than by the operation that
produced them.

A name that matches no tag is not an error. Change the policy to `SaveOnlyTheseNames::new(["hiden"])` and its block
lists only the two inputs, while the gradient stays the same, because the policy then saves nothing beyond what
`NothingSavable` saves. The only symptom is more recomputation. Check a policy with `saved_residuals` whenever you
change the names in a model or in a policy.

### Writing a Policy

[`RematerializationPolicyFn`](../api/ryft/struct.RematerializationPolicyFn.html) turns a closure into a policy. The
closure receives each candidate residual and decides between `ResidualDecision::Save` and `ResidualDecision::Recompute`.
`candidate.producers()` lists the operations that may produce the value, and `payload` checks whether a producer is a
particular operation, here `sin`. The `save_sines` policy keeps $a = \sin(h)$ and recomputes $\cos(h)$, which also means
repeating the dot product. `with_name` sets the name that `report` prints. A policy that other code reuses can implement
[`ResidualPolicy`](../api/ryft/trait.ResidualPolicy.html) for a type of its own instead.

A policy sees the operations of the rematerialized function. A [composite](custom-derivatives.md) call that
differentiation leaves intact counts as one producer of its outputs, so a policy cannot save a value computed inside it.

## Offloading

A saved value does not have to stay in device memory. A policy can _offload_ it, which transfers the value to another
memory once it is computed and back before the backward computation reads it. This excerpt of the XLA program offloads
the value tagged `hidden` to pinned host memory:

```rust
{{#include ../../examples/rematerialization/xla.rs:offload}}
```

[`SaveAndOffloadOnlyTheseNames`](../api/ryft/struct.SaveAndOffloadOnlyTheseNames.html) takes the names to save, the
names to offload and the destination [`Memory`](../api/ryft/enum.Memory.html). Its block in the output lists the tagged
value with the type `f32[3]@Host[Pinned]`, the type of the offloaded copy.
[`OffloadDotsWithNoBatchDimensions`](../api/ryft/struct.OffloadDotsWithNoBatchDimensions.html) offloads dot products
instead of named values.

XLA lowers each transfer to a placement annotation that its [host offloading
passes](https://openxla.org/xla/tools_and_passes/host_offloading) turn into copies between memories, which needs a
device that exposes pinned host memory. The program ran on the XLA CPU device, which exposes it, and the gradient
matched the gradient without rematerialization. On a CPU, device memory is already host memory, so that run shows that
the program executes correctly, not that it saves memory. The savings apply to a GPU or a TPU, where device memory is
separate, and this guide has not tested offloading there. The reference program runs the same policy, but reference
arrays only change their type, so that run lists the offloaded value without moving any data.

## Further Examples

- The [rematerialization module](../api/ryft/differentiation/rematerialization/index.html) documents every built-in
  policy, policies that combine two others, and the contract of the planner that applies them.
- [`with_deferred_forward`](../api/ryft/struct.Composite.html#method.with_deferred_forward) applies the same trade to a
  composite with reverse mode rules: the forward computation runs the primal, and the forward rule that produces the
  residuals runs later, during the backward computation.
- The API reference for [`rematerialize`](../api/ryft/fn.rematerialize.html#closed-over-values) explains how arrays
  that the closure captures enter the function as constants that are not differentiated.
