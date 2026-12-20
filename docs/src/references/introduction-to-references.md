# Introduction to References

Some computations keep state that each step updates, such as a running count or a buffer that several functions fill in
turn. Ryft represents such state with a _reference_, a handle to mutable storage. Reading a reference returns an
immutable snapshot of the stored value, and writing it changes what every later read through any handle to the same
storage returns.

This chapter assumes you have run the [Introduction](../index.md). A reference is held by an _array IR value_, a value
that can hold an array, a runtime dimension or a reference, which [Arrays and Array IR
Values](../concepts/arrays-and-array-ir-values.md) introduces. You will allocate a reference to four counts, update it,
write through a view of two of its elements and watch the change through the original handle, and then freeze it and see
what a later read does.

## Example

The steps are the same on both backends. Pick the backend you want to run. Each choice has its own dependency entries
and a complete program for `src/main.rs`.

<div class="tabs" data-tabs-key="backend">

### Reference

The only dependency is `ryft`. Setting `default-features = false` runs the example without XLA.

```toml
{{#include ../../generated/references-basics-reference.toml}}
```

On this backend the array IR value is [`ArrayIrValue`](../api/ryft/enum.ArrayIrValue.html), and its `Array` member holds
a built-in array.

```rust
{{#include ../../examples/references/basics_reference.rs:imports}}

{{#include ../../examples/references/basics_reference.rs:main}}
```

### XLA

Add `features = ["xla"]` to the `ryft` dependency. The first build downloads a native library of about 160 MB unless a
copy is already cached.

```toml
{{#include ../../generated/references-basics-xla.toml}}
```

On this backend the array IR value is [`Value`](../api/ryft_xla/values/enum.Value.html), whose members carry the session
they belong to. The stored array stays on the device, so `host` copies each snapshot back before printing it.

```rust
{{#include ../../examples/references/basics_xla.rs:imports}}

{{#include ../../examples/references/basics_xla.rs:main}}
```

</div>

### What You Should See

Run `cargo run` on either backend. Look for the write error comparing `f32[3]` with `f32[2]`. Compare the last count
after the rejected write with the last count in the frozen value.

```text
{{#include ../../examples/references/basics_output.txt}}
```

The first line prints the reference itself, and a reference displays as its type. `ref<f32[4]>` is a reference whose
stored value, its _referent_, is a vector of four `F32` values. The last line shows that `zeros`, the array the
reference was created from, still holds zeros after all the updates.

## How a Reference Works

### Allocating and Reading

[`reference_new`](../api/ryft/trait.ReferenceNew.html) takes an array IR value that holds an array and returns an array
IR value that holds a new reference initialized with that array. `Array` itself has no `reference_new`, because its type
can describe only arrays. The [array IR type](../api/ryft/enum.ArrayIrType.html) has a separate reference member,
`ref<T>`, so one value type carries both arrays and the references to them through the same functions.

[`read`](../api/ryft/trait.ReferenceRead.html) returns the current contents as an ordinary array IR value. That value is
a snapshot. Later updates of the reference do not change an array that a read has already returned.

### Updating in Place

[`add_update`](../api/ryft/trait.ReferenceAddUpdate.html) adds its input to the stored array, which turns `[0, 0, 0, 0]`
into `[1, 0, 2, 0]`. [`write`](../api/ryft/trait.ReferenceWrite.html) replaces the stored array, and
[`swap`](../api/ryft/trait.ReferenceSwap.html) replaces it and returns the previous contents. All three borrow the
handle, so the program keeps using `counts` after each update.

### Views and Aliasing

`counts.at(&index![1..3]).view()?` derives a [view](../api/ryft/struct.Indexed.html#method.view), a handle that
addresses elements 1 and 2 of the same storage. Deriving a view reads nothing. Each access through the view touches only
the elements it addresses. Here is the storage just after `middle.write` succeeds.

```text
                 ┌───────┬───────┬───────┬───────┐
  storage        │  1.0  │  5.0  │  6.0  │  0.0  │
                 └───────┴───────┴───────┴───────┘
  counts         ◀─────────── f32[4] ────────────▶
  middle                 ◀─── f32[2] ────▶
```

Writing `[5, 6]` through `middle` is visible through `counts`, whose next read returns `[1, 5, 6, 0]`. Cloning a handle
also shares the storage, so the later clone `alias` names the same allocation as `counts`.

A view can select a single element along an axis with a host integer or a scalar integer array. The choice matters at
the boundary. A host integer outside the array fails when you create the view. An index supplied by a scalar array is
clamped into bounds when you access the view.

Forward slices with a step of 1 and an ellipsis also work. A host integer requires a static extent on its axis, and a
slice requires a fully static shape. Views reject new axes, masks, index arrays of rank 1 or higher, and strided or
reversed slices.

### Freezing

[`freeze`](../api/ryft/trait.ReferenceFreeze.html) returns the final contents and invalidates the allocation together
with every handle to it. It takes the handle by value. Reading `counts` after `counts.freeze()` is therefore a compile
error, which the compiler reports as `` error[E0382]: borrow of moved value: `counts` ``. A clone is a separate binding
that the compiler cannot connect to the frozen one, so `alias.read()` compiles and fails when it runs, with
[`ReferenceError::Frozen`](../api/ryft/enum.ReferenceError.html#variant.Frozen) and the message `reference is frozen`.

## A Write of the Wrong Shape

A write must supply exactly the referent type of the handle it goes through. The allocation holds four elements, but
`middle` expects `f32[2]`. The example tries to write `[5, 6, 7]`, catches the error and reads `counts` again. The last
count is still 0.

To replace three elements, the example derives `tail` with `index![1..4]`. This view accepts the same `f32[3]`
replacement, so freezing `counts` now returns `[1, 5, 6, 7]`. Both programs keep the earlier snapshot `unchanged` and
check that it still holds `[1, 5, 6, 0]` after the write and the freeze. On XLA, the program copies that snapshot back
from the device again for the check. To replace every element, write a complete array through `counts`.

## Further Examples

- [Transforms and References](transforms-and-references.md) differentiates with respect to the contents of a reference,
  carries a reference through `scan`, compiles a function that updates a reference with XLA and shows how Ryft turns the
  state into ordinary inputs and outputs.
- The [reference operations](../api/ryft/operations/references/index.html) module lists every operation on references
  and shows the same steps recorded as a program.
- The [references](../api/ryft/programs/references/index.html) module explains reference identities, views, and how
  programs keep accesses in order.
