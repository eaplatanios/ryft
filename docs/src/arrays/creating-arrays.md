# Creating Arrays

An array in Ryft is a block of elements together with a type that says what the elements are and how they are arranged.
This chapter creates a scalar, a vector and a matrix, reads back their types and elements, and then mixes data types to
see what Ryft does when values of different types meet in one operation. It assumes you have run the
[Introduction](../index.md). By the end, you can predict the data type and shape of a result and recognize when a
conversion rounds a value or loses it.

## Example

Both programs build the same arrays and print the same values. Pick the _backend_, the implementation that carries out
the array operations. Each choice has its own dependency entries and a complete program for `src/main.rs`.

<div class="tabs" data-tabs-key="backend">

### Reference

The built-in `Array` lives in host memory and computes each operation as soon as the program reaches it. Setting
`default-features = false` on `ryft` runs the example without XLA.

```toml
{{#include ../../generated/arrays-creating-reference.toml}}
```

```rust
{{#include ../../examples/arrays/creating_reference.rs:imports}}

{{#include ../../examples/arrays/creating_reference.rs:main}}
```

In the output of `cargo run`, compare the two additions of 0.7. The first keeps the integer counts. The next promotes
them to `F32`. Near the end, the failed addition names the two data types that cannot promote.

```text
{{#include ../../examples/arrays/creating_output.txt}}
```

### XLA

Add `features = ["xla"]` to the `ryft` dependency. The first build downloads a native library of about 160 MB unless a
copy is already cached, and it needs no GPU.

```toml
{{#include ../../generated/arrays-creating-xla.toml}}
```

The program creates each array on the host with the same constructors and then copies it to a device with
`session.place`. Operations on the placed arrays run on that device, one at a time, as the program reaches them. To
print a result, `copy_to_host` waits for the device and returns a host `Array`.

```rust
{{#include ../../examples/arrays/creating_xla.rs:imports}}

{{#include ../../examples/arrays/creating_xla.rs:main}}
```

On the CPU, adding the `F32` scalar changes the first count to 1.7, just as on the reference backend. Look for the
shorter error on the penultimate line. This guide did not run the program on other platforms.

```text
{{#include ../../examples/arrays/creating_xla_output.txt}}
```

Every value matches the reference program. Only the message of the failed addition differs, as [Data Types That Do Not
Promote](#data-types-that-do-not-promote) explains.

</div>

## How Arrays Are Typed

### Data Types and Shapes

`Array::scalar`, `Array::vector` and `Array::matrix` build a rank-0, a rank-1 and a rank-2 array. Each takes its _data
type_ from the Rust type of its elements, so `2.0f32` gives `F32` and `1i32` gives `I32`. The first three lines of the
output print the [`ArrayType`](../api/ryft/struct.ArrayType.html) of each array, which `r#type()` from the `Typed` trait
returns, followed by its elements:

| Array | Type | Rank | Elements |
|---|---|---|---|
| `scale` | `f32[]` | 0 | `2.0` |
| `samples` | `f32[3]` | 1 | `[-2.0, 0.0, 3.0]` |
| `counts` | `i32[2, 3]` | 2 | `[[1, 2, 3], [4, 5, 6]]` |

A type prints as its data type followed by its _shape_, the list of its dimensions. The size of a dimension is its
_extent_. A scalar has no dimensions, so its shape is `[]`. `Array::matrix(2, 3, ...)` reads its six elements row by
row, so `counts` has two rows of three. The type also records a layout, a sharding and a memory space. These arrays use
the defaults, which the printed type omits.

### Reading Elements

`static_dimensions()` returns the extents as `Some(vec![2, 3])`. It returns `None` only for a type with a dimension that
is not known until the program runs, which a built-in `Array` never has. `elements::<i32>()` decodes the elements in
row-major order into a `Vec<i32>`.

The Rust type must match the data type exactly. Reading `counts` as `f32` does not convert the integers. It returns an
error, and the program prints its message on the fourth line of the output. Convert the array first, as the following
sections do, when you need values of another type.

## How Data Types Combine

### Promotion

`counts.add(&samples)` adds an `I32` matrix to an `F32` vector. Before adding, Ryft converts both inputs to a common
data type, a step called _promotion_. It also repeats the vector across the two rows of the matrix, which is called
_broadcasting_. The result has type `f32[2, 3]`, and its first row is $[1 - 2, 2 + 0, 3 + 3] = [-1, 2, 6]$.

Promotion picks the smallest data type that both inputs convert to automatically. Booleans can promote to integers,
integers to floating-point types, and floating-point types to complex ones. Mixing signed and unsigned integers selects
a signed type wide enough for both, so `U8` and `I8` give `I16`. No signed integer type can hold every `U64` value, so
mixing `U64` with a signed integer gives `F64`. The full table is under [type
promotion](../api/ryft/enum.DataType.html#type-promotion) in the API reference.

Promotion is not always exact. It converts an integer to the floating-point type of the other input even when that type
cannot hold the integer. In a variant of this program that added `I32` elements to an `F16` zero, the element 2049
became 2048, and 16777217 became infinity.

### Rust Numbers in Arithmetic

In `&counts + 0.7`, Ryft converts the Rust number to the data type of `counts` before adding. The 0.7 becomes the
integer 0, so the output keeps the type `i32[2, 3]` and the original elements.

In `counts.add(&offset)?`, both inputs are arrays. The rank-0 `offset` has data type `F32`, so promotion converts the
counts to `F32` and broadcasting adds 0.7 to every entry. The first row becomes `[1.7, 2.7, 3.7]`. On the reference
backend, `Array::scalar(0.7f32)?` creates the array that `add` needs. On XLA, `place(Array::scalar(0.7f32)?)?` also
uploads the scalar. The [`add`](../api/ryft/trait.Add.html) function takes two values of the same Rust type even when
their element data types differ.

### Rounding to a Narrower Data Type

`convert_element_type` converts every element to the data type you name. The program converts the same five `F32` values
to four data types:

| Value | `I32` | `F16` | `BF16` | `F8E4M3FN` |
|---|---|---|---|---|
| 2.5 | 2 | 2.5 | 2.5 | 2.5 |
| −2.7 | −2 | −2.6992188 | −2.703125 | −2.75 |
| 0.1 | 0 | 0.099975586 | 0.100097656 | 0.1015625 |
| 257 | 257 | 257 | 256 | 256 |
| 70000 | 70000 | inf | 70144 | NaN |

Conversion to an integer type drops the fractional part, so 2.5 becomes 2 and −2.7 becomes −2. The API documents that a
value outside the integer range saturates at the nearest limit.

For a normal floating-point value $x$ with $2^e \le |x| < 2^{e+1}$, a type with $p$ fraction bits has spacing

$$ \Delta = 2^{e - p}. $$

Conversion rounds to the nearest value. `F16` has $p = 10$ and `BF16` has $p = 7$. For 257, $e = 8$, so the spacing is
$2^{-2} = 0.25$ in `F16` and 2 in `BF16`. The `F16` conversion keeps 257 exactly. In `BF16`, 257 lies halfway between
256 and 258. The tie goes to 256, the neighbor whose last fraction bit is zero.

The two 16-bit types trade precision for range differently. `F16` has five exponent bits, and its largest finite value
is 65504, so 70000 overflows to infinity. `BF16` has the eight exponent bits of `F32`, so 70000 stays finite, rounded to
the nearest multiple of $2^{16 - 7} = 512$, which is $137 \times 512 = 70144$. The `F8E4M3FN` type has three fraction
bits and no infinity, so it rounds 0.1 to 0.1015625 and turns 70000 into NaN. The
[`ConvertElementType`](../api/ryft/trait.ConvertElementType.html) contract lists the conversion rules, including those
for NaN.

### Data Types That Do Not Promote

The 4-bit, 6-bit and 8-bit floating-point types have no place in the promotion table. Adding the `F8E4M3FN` values to
the `F32` values fails with a typed error, and the program prints its message, which ends with
``cannot promote types `f32` and `f8e4m3fn` to a common type``.

On XLA the message starts with `` `add` input types are not broadcast-compatible `` and names the same two types in the
other order. Here both shapes are `[5]`, so the element data types are what does not match. The last step converts the
8-bit values explicitly to `F32` and then adds them to the original values. Both backends give
`[5.0, -5.45, 0.2015625, 513.0, NaN]`. Conversion cannot recover the 70000 that overflowed to NaN.

## Further Examples

- [Indexing and Manipulation](indexing-and-manipulation.md) selects, reshapes and combines the elements of the arrays
  created here.
- [Buffers and Data Transfers](buffers-and-data-transfers.md) explains what `session.place` and `copy_to_host` do on the
  XLA backend and when the host waits for a device.
- The API reference for [`Array`](../api/ryft/struct.Array.html) lists the other constructors, including `from_elements`
  for an array of any rank, and [`ArrayElement`](../api/ryft/trait.ArrayElement.html#conversions) describes how each
  element conversion rounds.
