# Indexing and Manipulation

Selecting part of an array, changing its shape and combining it with other arrays are the operations that move elements
around without computing new values. This chapter follows the elements of one 3 × 4 matrix through the `index!` macro,
slicing, reshaping, broadcasting and concatenation, and then reads and updates rows at positions that lie outside the
matrix. It assumes you have read [Creating Arrays](creating-arrays.md). By the end, you can predict the shape of a
selection and choose what happens to an index that falls outside an array.

## Example

Both programs perform the same steps and print the same lines. Pick the _backend_, the implementation that carries out
the array operations. Each choice has its own dependency entries and a complete program for `src/main.rs`.

<div class="tabs" data-tabs-key="backend">

### Reference

The built-in `Array` lives in host memory and computes each operation as soon as the program reaches it. Setting
`default-features = false` on `ryft` runs the example without XLA.

```toml
{{#include ../../generated/arrays-indexing-reference.toml}}
```

```rust
{{#include ../../examples/arrays/indexing_reference.rs:imports}}

{{#include ../../examples/arrays/indexing_reference.rs:main}}
```

### XLA

Add `features = ["xla"]` to the `ryft` dependency. The first build downloads a native library of about 160 MB unless a
copy is already cached, and it needs no GPU.

```toml
{{#include ../../generated/arrays-indexing-xla.toml}}
```

The program places the matrix, the offsets, the row indices and the update on a device with `session.place`, and it
copies each result back with `copy_to_host` to print it. Every selection and update is written exactly as in the
reference program.

```rust
{{#include ../../examples/arrays/indexing_xla.rs:imports}}

{{#include ../../examples/arrays/indexing_xla.rs:main}}
```

</div>

### What You Should See

Both programs print these lines on the CPU. Follow the two scatter results. The last row starts at 8, then receives one
update with `Drop` and two with `Clip`. The final error comes from promising that a non-existent row is in bounds.

```text
{{#include ../../examples/arrays/indexing_output.txt}}
```

## How Selections Work

### Reading with `index!`

`matrix.at(&index![...])` describes a selection. The `get` call performs the read and returns a new array. An integer or
a range selects one axis, and `index!` selects any axes left off the end in full. Here is how the three reads in the
program determine their output shapes.

| Selection | What it selects | Result |
|---|---|---|
| `index![1]` | Row 1. An integer selects one position and removes the axis. | `i32[4]` |
| `index![.., 1..3]` | Every row, and columns 1 and 2. A range keeps the axis. | `i32[3, 2]` |
| `index![-1, .. by 2]` | The last row, and every second column starting at column 0. | `i32[2]` |

A negative position counts back from the end of the axis, so `-1` is row 2. `by` sets the step of a range, and a
negative step walks the axis backward. The [`index!`](../api/ryft/macro.index.html) reference also shows how to insert
axes, expand over unnamed axes and select by a Boolean mask. A mask must be known on the host so Ryft can determine the
output shape without reading values from a device.

### Slicing

`matrix.slice(&[0, 1], &[3, 3], &[1, 1])` takes a start, an exclusive limit and a step for every axis, which here
selects rows 0 to 2 and columns 1 and 2. The program asserts that the result equals `index![.., 1..3]`. The two differ
at the edge of the array. A range in `index!` is clipped to the axis, so `index![.., 1..10]` returns all three remaining
columns as an `i32[3, 3]` array. The same limit in `slice` is an error, and its message reads
`` `slice` limit index 10 is out of bounds for axis 1 with size 4 ``.

Use `index!` for selections written like NumPy indexing, and `slice` when you want the operation itself, with no
negative positions and no clipping.

### Reshaping

`matrix.reshape([4usize, 3])` keeps the twelve elements in row-major order and regroups them into four rows of three.
The first row of the result is `[0, 1, 2]`, the first three elements of the original first row. A reshape must keep the
number of elements, so `reshape([5usize, 3])` fails, because it would change the number of elements from 12 to 15.

### Broadcasting

`&matrix + &offsets` adds an `i32[4]` vector to an `i32[3, 4]` matrix. _Broadcasting_ aligns the shapes from the last
axis, so the four offsets line up with the four columns, and the vector repeats down the three rows. Row 1 becomes
$[4 + 10, 5 + 20, 6 + 30, 7 + 40] = [14, 25, 36, 47]$.

What if you want one offset per row? In the Reference program, keep `offsets` for the later concatenation. Just before
`let shifted`, add `let per_row = Array::vector(vec![10i32, 20, 30])?;`. Replacing the addition with `&matrix +
&per_row` makes the operator panic because the last extents are 4 and 3. The fallible [`ryft::Add::add(&matrix,
&per_row)`](../api/ryft/trait.Add.html) returns an error with the message ``failed to broadcast shape `[3]` to shape
`[3, 4]` ``.

Change the addition to `let shifted = &matrix + &per_row.reshape([3usize, 1])?;`. The first extent now matches the three
rows and the second stretches from 1 to 4. Each row gets its own offset and the first row becomes `[10, 11, 12, 13]`.

### Concatenation

`concatenate_with` joins arrays along one axis. The inputs must have the same rank and agree on every other axis, so the
program reshapes the offsets to a `[1, 4]` row before appending it along axis 0. The result is `i32[4, 4]`. Without the
reshape, the call fails because the second input has rank 1 and the matrix has rank 2.

## Indices at a Boundary

### Gather

A selection by an array of positions is a _gather_. `index![&rows]` with `rows = [0, -1, 3]` picks three rows of the
matrix. Ryft first turns `-1` into row 2, as it does for an integer. Row 3 does not exist, and the gather mode in
[`GatherOptions`](../api/ryft/struct.GatherOptions.html) decides what the third row of the result holds:

- `GatherMode::Clip` moves the position into bounds, so row 3 reads row 2, `[8, 9, 10, 11]`.
- `GatherMode::Fill` returns the fill value instead, `[-1, -1, -1, -1]` in the program. Without an explicit value it
  fills `I32` with its smallest value, −2147483648.

### Scatter

The update functions of a selection, `set`, `add`, `mul`, `min` and `max`, are the _scatter_ counterparts of `get`. Each
returns a new array and leaves `matrix` unchanged, which is why both scatter lines start from the original elements.
`index![&rows, 0]` selects the first element of each selected row, and `add` adds 1 to each.
[`ScatterOptions`](../api/ryft/struct.ScatterOptions.html) decides what happens to the update for row 3:

| Mode | Element `[0, 0]` | Element `[2, 0]` | Why |
|---|---|---|---|
| `ScatterMode::Drop` | 0 + 1 = 1 | 8 + 1 = 9 | The update for row 3 is discarded. Row 2 receives the update for `-1`. |
| `ScatterMode::Clip` | 0 + 1 = 1 | 8 + 2 = 10 | The update for row 3 is moved to row 2, which receives two updates. |

Clipping can therefore send several updates to the same element. `add` sums all of them, and `set` does not promise
which one remains.

### The Default Promise

`GatherOptions::new()` and `ScatterOptions::new()` use `PromiseInBounds`, a promise from you that every index is in
bounds. Ryft checks a host integer such as `index![3]` before reading, so the last step of the program fails, and the
last line of the output is its message.

Only host integers are checked. Ryft does not check the values of an index array, and breaking the promise with one
leaves the result, and any gradient computed through it, undefined. The program does not do so. Choose `Clip`, `Fill` or
`Drop` whenever an index can fall outside the array.

The [`Gather`](../api/ryft/trait.Gather.html) and [`Scatter`](../api/ryft/trait.Scatter.html) operations that these
selections build on treat a negative position as out of bounds. Only `index!` selections count it from the end.

## Further Examples

- [Creating Arrays](creating-arrays.md) explains the types and data types printed above.
- [Buffers and Data Transfers](buffers-and-data-transfers.md) explains what `session.place` and `copy_to_host` do in the
  XLA program.
- The API reference for [`Indexed`](../api/ryft/struct.Indexed.html) describes how selections that mix index arrays and
  ranges arrange their result axes.
