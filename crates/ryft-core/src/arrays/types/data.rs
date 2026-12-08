use std::backtrace::Backtrace;
use std::fmt::Display;

use half::{bf16, f16};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use ryft_macros::Parameter;

use crate::arrays::elements::{
    ArrayElement, f4e2m1fn, f6e2m3fn, f6e3m2fn, f8e3m4, f8e4m3, f8e4m3b11fnuz, f8e4m3fn, f8e4m3fnuz, f8e5m2,
    f8e5m2fnuz, f8e5m3fnu, f8e8m0fnu, i1, i2, i4, u1, u2, u4,
};
use crate::arrays::sharding::ShardableType;
use crate::arrays::sharding::shardings::Sharding;
use crate::parameters::Parameter;
use crate::programs::{NoIdentity, NoReferent, ReferenceMemberType, ReferenceType, Type};

/// Represents [`DataType`]-related errors.
#[derive(Error, Clone, Debug, PartialEq, Eq, Hash)]
pub enum DataTypeError {
    #[error("{message}")]
    InvalidDataType { message: String, backtrace: String },

    #[error("cannot construct a promoted data type from an empty collection of data types")]
    EmptyPromotionInput { backtrace: String },

    #[error("{message}")]
    InvalidPromotion { message: String, backtrace: String },
}

/// Represents a primitive data type that can be stored in arrays, tensors, matrices, vectors, scalars, etc., which
/// range from standard numeric types including booleans, integers, floating-point numbers, and complex numbers of
/// various precisions to advanced data types that mirror [LLVM/MLIR types](https://mlir.llvm.org/docs/Dialects/Builtin)
/// like [8-bit floating-point variants](https://arxiv.org/abs/2209.05433).
///
/// # Type Promotion
///
/// The data types form an automatic promotion lattice that is used whenever values of multiple types participate in the
/// same operation. The diagram below shows the connected core of that lattice. Each node is a concrete [`DataType`]
/// except for the special `f*/c*` node that is described below the diagram. A solid arrow `A ─▶ B` means that `A`
/// can be promoted directly to `B`, and any longer solid path represents transitive widening to a more general type.
/// The semantics of dotted arrows are explained later along with the semantics of the special `f*/c*` node.
///
/// ```text
/// bool ─▶ u1 ─▶ u2 ─▶ u4 ─▶ u8 ─▶ u16 ─▶ u32 ─▶ u64 ┄┐
///         │     │     │                              ┆
///         ▼     ▼     ▼                              ▼
///   i1 ─▶ i2 ─▶ i4 ─▶ i8 ─▶ i16 ─▶ i32 ─▶ i64 ┄┄┄▶ f*/c* ┄┬┄▶ bf16 ─┬─▶ f32 ─┬─▶ f64 ─┬─▶ c128
///                                                         ┆         │        │        │
///                                                         └┄▶ f16 ──┘        └─▶ c64 ─┘
/// ```
///
/// The special `f*/c*` node does not correspond to a real [`DataType`] variant. Instead, it represents some standard
/// floating-point or complex type that is already present in the expression involving the type that is being promoted.
/// Dotted edges from `i64` and `u64` into that node indicate that these wide integer types do not move onto the
/// floating-point or complex side of the lattice on their own, but they may do so when they are combined with an input
/// that is already on that side. Once that happens, the final result is determined by following the solid arrows on
/// that branch starting at the type of that input. When only `i64` and `u64` are involved, the result defaults to
/// [`DataType::F64`] because no wider integer type exists.
///
/// The diagram intentionally omits [`DataType::Token`], [`DataType::Zero`], and the 4-bit, 6-bit, and 8-bit
/// floating-point types because they have no promotion edges to other types. The specialized floating-point types can
/// still participate in explicit element-type conversion where supported. Tokens and zero-space values cannot as they
/// do not represent ordinary scalar data, and [`DataType::Zero`] has only its unique zero value.
///
/// The matrix below shows the result of [`DataType::promoted`] for each pair of [`DataType`]s that support promotion.
/// The matrix likewise omits [`DataType::Token`], [`DataType::Zero`], and the 4-bit, 6-bit, and 8-bit floating-point
/// types because only their diagonal entries would be populated.
///
/// <style>
/// .tp-matrix-wrap {
///   overflow-x: auto;
///   margin: 0.75rem 0;
/// }
/// .tp-matrix {
///   border-collapse: collapse;
///   font-family: var(--font-family-code);
///   font-size: 0.92em;
///   white-space: nowrap;
/// }
/// .tp-matrix th,
/// .tp-matrix td {
///   padding: 0.35rem 0.5rem;
///   border: 1px solid var(--border-color);
///   text-align: center;
/// }
/// .tp-matrix th {
///   background: var(--table-alt-row-background-color);
///   font-weight: 600;
/// }
/// .tp-matrix td {
///   font-weight: 600;
/// }
/// .tp-bool {
///   color: var(--keyword-link-color);
/// }
/// .tp-int {
///   color: var(--type-link-color);
/// }
/// .tp-float {
///   color: var(--function-link-color);
/// }
/// .tp-complex {
///   color: var(--macro-link-color);
/// }
/// .tp-matrix td.tp-bool {
///   background: color-mix(
///     in srgb,
///     var(--keyword-link-color) 12%,
///     var(--main-background-color)
///   );
/// }
/// .tp-matrix td.tp-int {
///   background: color-mix(
///     in srgb,
///     var(--type-link-color) 12%,
///     var(--main-background-color)
///   );
/// }
/// .tp-matrix td.tp-float {
///   background: color-mix(
///     in srgb,
///     var(--function-link-color) 12%,
///     var(--main-background-color)
///   );
/// }
/// .tp-matrix td.tp-complex {
///   background: color-mix(
///     in srgb,
///     var(--macro-link-color) 12%,
///     var(--main-background-color)
///   );
/// }
/// .tp-matrix td.tp-na {
///   background: var(--table-alt-row-background-color);
///   color: var(--right-side-color);
///   font-weight: 400;
/// }
/// </style>
///
/// <div class="tp-matrix-wrap">
///   <table class="tp-matrix">
///     <thead>
///       <tr>
///         <th>+</th>
///         <th class="tp-bool">bool</th>
///         <th class="tp-int">i1</th>
///         <th class="tp-int">i2</th>
///         <th class="tp-int">i4</th>
///         <th class="tp-int">i8</th>
///         <th class="tp-int">i16</th>
///         <th class="tp-int">i32</th>
///         <th class="tp-int">i64</th>
///         <th class="tp-int">u1</th>
///         <th class="tp-int">u2</th>
///         <th class="tp-int">u4</th>
///         <th class="tp-int">u8</th>
///         <th class="tp-int">u16</th>
///         <th class="tp-int">u32</th>
///         <th class="tp-int">u64</th>
///         <th class="tp-float">bf16</th>
///         <th class="tp-float">f16</th>
///         <th class="tp-float">f32</th>
///         <th class="tp-float">f64</th>
///         <th class="tp-complex">c64</th>
///         <th class="tp-complex">c128</th>
///       </tr>
///     </thead>
///     <tbody>
///       <tr>
///         <th class="tp-bool" scope="row">bool</th>
///         <td class="tp-bool">bool</td>
///         <td class="tp-int">i2</td>
///         <td class="tp-int">i2</td>
///         <td class="tp-int">i4</td>
///         <td class="tp-int">i8</td>
///         <td class="tp-int">i16</td>
///         <td class="tp-int">i32</td>
///         <td class="tp-int">i64</td>
///         <td class="tp-int">u1</td>
///         <td class="tp-int">u2</td>
///         <td class="tp-int">u4</td>
///         <td class="tp-int">u8</td>
///         <td class="tp-int">u16</td>
///         <td class="tp-int">u32</td>
///         <td class="tp-int">u64</td>
///         <td class="tp-float">bf16</td>
///         <td class="tp-float">f16</td>
///         <td class="tp-float">f32</td>
///         <td class="tp-float">f64</td>
///         <td class="tp-complex">c64</td>
///         <td class="tp-complex">c128</td>
///       </tr>
///       <tr>
///         <th class="tp-int" scope="row">i1</th>
///         <td class="tp-int">i2</td>
///         <td class="tp-int">i1</td>
///         <td class="tp-int">i2</td>
///         <td class="tp-int">i4</td>
///         <td class="tp-int">i8</td>
///         <td class="tp-int">i16</td>
///         <td class="tp-int">i32</td>
///         <td class="tp-int">i64</td>
///         <td class="tp-int">i2</td>
///         <td class="tp-int">i4</td>
///         <td class="tp-int">i8</td>
///         <td class="tp-int">i16</td>
///         <td class="tp-int">i32</td>
///         <td class="tp-int">i64</td>
///         <td class="tp-float">f64</td>
///         <td class="tp-float">bf16</td>
///         <td class="tp-float">f16</td>
///         <td class="tp-float">f32</td>
///         <td class="tp-float">f64</td>
///         <td class="tp-complex">c64</td>
///         <td class="tp-complex">c128</td>
///       </tr>
///       <tr>
///         <th class="tp-int" scope="row">i2</th>
///         <td class="tp-int">i2</td>
///         <td class="tp-int">i2</td>
///         <td class="tp-int">i2</td>
///         <td class="tp-int">i4</td>
///         <td class="tp-int">i8</td>
///         <td class="tp-int">i16</td>
///         <td class="tp-int">i32</td>
///         <td class="tp-int">i64</td>
///         <td class="tp-int">i2</td>
///         <td class="tp-int">i4</td>
///         <td class="tp-int">i8</td>
///         <td class="tp-int">i16</td>
///         <td class="tp-int">i32</td>
///         <td class="tp-int">i64</td>
///         <td class="tp-float">f64</td>
///         <td class="tp-float">bf16</td>
///         <td class="tp-float">f16</td>
///         <td class="tp-float">f32</td>
///         <td class="tp-float">f64</td>
///         <td class="tp-complex">c64</td>
///         <td class="tp-complex">c128</td>
///       </tr>
///       <tr>
///         <th class="tp-int" scope="row">i4</th>
///         <td class="tp-int">i4</td>
///         <td class="tp-int">i4</td>
///         <td class="tp-int">i4</td>
///         <td class="tp-int">i4</td>
///         <td class="tp-int">i8</td>
///         <td class="tp-int">i16</td>
///         <td class="tp-int">i32</td>
///         <td class="tp-int">i64</td>
///         <td class="tp-int">i4</td>
///         <td class="tp-int">i4</td>
///         <td class="tp-int">i8</td>
///         <td class="tp-int">i16</td>
///         <td class="tp-int">i32</td>
///         <td class="tp-int">i64</td>
///         <td class="tp-float">f64</td>
///         <td class="tp-float">bf16</td>
///         <td class="tp-float">f16</td>
///         <td class="tp-float">f32</td>
///         <td class="tp-float">f64</td>
///         <td class="tp-complex">c64</td>
///         <td class="tp-complex">c128</td>
///       </tr>
///       <tr>
///         <th class="tp-int" scope="row">i8</th>
///         <td class="tp-int">i8</td>
///         <td class="tp-int">i8</td>
///         <td class="tp-int">i8</td>
///         <td class="tp-int">i8</td>
///         <td class="tp-int">i8</td>
///         <td class="tp-int">i16</td>
///         <td class="tp-int">i32</td>
///         <td class="tp-int">i64</td>
///         <td class="tp-int">i8</td>
///         <td class="tp-int">i8</td>
///         <td class="tp-int">i8</td>
///         <td class="tp-int">i16</td>
///         <td class="tp-int">i32</td>
///         <td class="tp-int">i64</td>
///         <td class="tp-float">f64</td>
///         <td class="tp-float">bf16</td>
///         <td class="tp-float">f16</td>
///         <td class="tp-float">f32</td>
///         <td class="tp-float">f64</td>
///         <td class="tp-complex">c64</td>
///         <td class="tp-complex">c128</td>
///       </tr>
///       <tr>
///         <th class="tp-int" scope="row">i16</th>
///         <td class="tp-int">i16</td>
///         <td class="tp-int">i16</td>
///         <td class="tp-int">i16</td>
///         <td class="tp-int">i16</td>
///         <td class="tp-int">i16</td>
///         <td class="tp-int">i16</td>
///         <td class="tp-int">i32</td>
///         <td class="tp-int">i64</td>
///         <td class="tp-int">i16</td>
///         <td class="tp-int">i16</td>
///         <td class="tp-int">i16</td>
///         <td class="tp-int">i16</td>
///         <td class="tp-int">i32</td>
///         <td class="tp-int">i64</td>
///         <td class="tp-float">f64</td>
///         <td class="tp-float">bf16</td>
///         <td class="tp-float">f16</td>
///         <td class="tp-float">f32</td>
///         <td class="tp-float">f64</td>
///         <td class="tp-complex">c64</td>
///         <td class="tp-complex">c128</td>
///       </tr>
///       <tr>
///         <th class="tp-int" scope="row">i32</th>
///         <td class="tp-int">i32</td>
///         <td class="tp-int">i32</td>
///         <td class="tp-int">i32</td>
///         <td class="tp-int">i32</td>
///         <td class="tp-int">i32</td>
///         <td class="tp-int">i32</td>
///         <td class="tp-int">i32</td>
///         <td class="tp-int">i64</td>
///         <td class="tp-int">i32</td>
///         <td class="tp-int">i32</td>
///         <td class="tp-int">i32</td>
///         <td class="tp-int">i32</td>
///         <td class="tp-int">i32</td>
///         <td class="tp-int">i64</td>
///         <td class="tp-float">f64</td>
///         <td class="tp-float">bf16</td>
///         <td class="tp-float">f16</td>
///         <td class="tp-float">f32</td>
///         <td class="tp-float">f64</td>
///         <td class="tp-complex">c64</td>
///         <td class="tp-complex">c128</td>
///       </tr>
///       <tr>
///         <th class="tp-int" scope="row">i64</th>
///         <td class="tp-int">i64</td>
///         <td class="tp-int">i64</td>
///         <td class="tp-int">i64</td>
///         <td class="tp-int">i64</td>
///         <td class="tp-int">i64</td>
///         <td class="tp-int">i64</td>
///         <td class="tp-int">i64</td>
///         <td class="tp-int">i64</td>
///         <td class="tp-int">i64</td>
///         <td class="tp-int">i64</td>
///         <td class="tp-int">i64</td>
///         <td class="tp-int">i64</td>
///         <td class="tp-int">i64</td>
///         <td class="tp-int">i64</td>
///         <td class="tp-float">f64</td>
///         <td class="tp-float">bf16</td>
///         <td class="tp-float">f16</td>
///         <td class="tp-float">f32</td>
///         <td class="tp-float">f64</td>
///         <td class="tp-complex">c64</td>
///         <td class="tp-complex">c128</td>
///       </tr>
///       <tr>
///         <th class="tp-int" scope="row">u1</th>
///         <td class="tp-int">u1</td>
///         <td class="tp-int">i2</td>
///         <td class="tp-int">i2</td>
///         <td class="tp-int">i4</td>
///         <td class="tp-int">i8</td>
///         <td class="tp-int">i16</td>
///         <td class="tp-int">i32</td>
///         <td class="tp-int">i64</td>
///         <td class="tp-int">u1</td>
///         <td class="tp-int">u2</td>
///         <td class="tp-int">u4</td>
///         <td class="tp-int">u8</td>
///         <td class="tp-int">u16</td>
///         <td class="tp-int">u32</td>
///         <td class="tp-int">u64</td>
///         <td class="tp-float">bf16</td>
///         <td class="tp-float">f16</td>
///         <td class="tp-float">f32</td>
///         <td class="tp-float">f64</td>
///         <td class="tp-complex">c64</td>
///         <td class="tp-complex">c128</td>
///       </tr>
///       <tr>
///         <th class="tp-int" scope="row">u2</th>
///         <td class="tp-int">u2</td>
///         <td class="tp-int">i4</td>
///         <td class="tp-int">i4</td>
///         <td class="tp-int">i4</td>
///         <td class="tp-int">i8</td>
///         <td class="tp-int">i16</td>
///         <td class="tp-int">i32</td>
///         <td class="tp-int">i64</td>
///         <td class="tp-int">u2</td>
///         <td class="tp-int">u2</td>
///         <td class="tp-int">u4</td>
///         <td class="tp-int">u8</td>
///         <td class="tp-int">u16</td>
///         <td class="tp-int">u32</td>
///         <td class="tp-int">u64</td>
///         <td class="tp-float">bf16</td>
///         <td class="tp-float">f16</td>
///         <td class="tp-float">f32</td>
///         <td class="tp-float">f64</td>
///         <td class="tp-complex">c64</td>
///         <td class="tp-complex">c128</td>
///       </tr>
///       <tr>
///         <th class="tp-int" scope="row">u4</th>
///         <td class="tp-int">u4</td>
///         <td class="tp-int">i8</td>
///         <td class="tp-int">i8</td>
///         <td class="tp-int">i8</td>
///         <td class="tp-int">i8</td>
///         <td class="tp-int">i16</td>
///         <td class="tp-int">i32</td>
///         <td class="tp-int">i64</td>
///         <td class="tp-int">u4</td>
///         <td class="tp-int">u4</td>
///         <td class="tp-int">u4</td>
///         <td class="tp-int">u8</td>
///         <td class="tp-int">u16</td>
///         <td class="tp-int">u32</td>
///         <td class="tp-int">u64</td>
///         <td class="tp-float">bf16</td>
///         <td class="tp-float">f16</td>
///         <td class="tp-float">f32</td>
///         <td class="tp-float">f64</td>
///         <td class="tp-complex">c64</td>
///         <td class="tp-complex">c128</td>
///       </tr>
///       <tr>
///         <th class="tp-int" scope="row">u8</th>
///         <td class="tp-int">u8</td>
///         <td class="tp-int">i16</td>
///         <td class="tp-int">i16</td>
///         <td class="tp-int">i16</td>
///         <td class="tp-int">i16</td>
///         <td class="tp-int">i16</td>
///         <td class="tp-int">i32</td>
///         <td class="tp-int">i64</td>
///         <td class="tp-int">u8</td>
///         <td class="tp-int">u8</td>
///         <td class="tp-int">u8</td>
///         <td class="tp-int">u8</td>
///         <td class="tp-int">u16</td>
///         <td class="tp-int">u32</td>
///         <td class="tp-int">u64</td>
///         <td class="tp-float">bf16</td>
///         <td class="tp-float">f16</td>
///         <td class="tp-float">f32</td>
///         <td class="tp-float">f64</td>
///         <td class="tp-complex">c64</td>
///         <td class="tp-complex">c128</td>
///       </tr>
///       <tr>
///         <th class="tp-int" scope="row">u16</th>
///         <td class="tp-int">u16</td>
///         <td class="tp-int">i32</td>
///         <td class="tp-int">i32</td>
///         <td class="tp-int">i32</td>
///         <td class="tp-int">i32</td>
///         <td class="tp-int">i32</td>
///         <td class="tp-int">i32</td>
///         <td class="tp-int">i64</td>
///         <td class="tp-int">u16</td>
///         <td class="tp-int">u16</td>
///         <td class="tp-int">u16</td>
///         <td class="tp-int">u16</td>
///         <td class="tp-int">u16</td>
///         <td class="tp-int">u32</td>
///         <td class="tp-int">u64</td>
///         <td class="tp-float">bf16</td>
///         <td class="tp-float">f16</td>
///         <td class="tp-float">f32</td>
///         <td class="tp-float">f64</td>
///         <td class="tp-complex">c64</td>
///         <td class="tp-complex">c128</td>
///       </tr>
///       <tr>
///         <th class="tp-int" scope="row">u32</th>
///         <td class="tp-int">u32</td>
///         <td class="tp-int">i64</td>
///         <td class="tp-int">i64</td>
///         <td class="tp-int">i64</td>
///         <td class="tp-int">i64</td>
///         <td class="tp-int">i64</td>
///         <td class="tp-int">i64</td>
///         <td class="tp-int">i64</td>
///         <td class="tp-int">u32</td>
///         <td class="tp-int">u32</td>
///         <td class="tp-int">u32</td>
///         <td class="tp-int">u32</td>
///         <td class="tp-int">u32</td>
///         <td class="tp-int">u32</td>
///         <td class="tp-int">u64</td>
///         <td class="tp-float">bf16</td>
///         <td class="tp-float">f16</td>
///         <td class="tp-float">f32</td>
///         <td class="tp-float">f64</td>
///         <td class="tp-complex">c64</td>
///         <td class="tp-complex">c128</td>
///       </tr>
///       <tr>
///         <th class="tp-int" scope="row">u64</th>
///         <td class="tp-int">u64</td>
///         <td class="tp-float">f64</td>
///         <td class="tp-float">f64</td>
///         <td class="tp-float">f64</td>
///         <td class="tp-float">f64</td>
///         <td class="tp-float">f64</td>
///         <td class="tp-float">f64</td>
///         <td class="tp-float">f64</td>
///         <td class="tp-int">u64</td>
///         <td class="tp-int">u64</td>
///         <td class="tp-int">u64</td>
///         <td class="tp-int">u64</td>
///         <td class="tp-int">u64</td>
///         <td class="tp-int">u64</td>
///         <td class="tp-int">u64</td>
///         <td class="tp-float">bf16</td>
///         <td class="tp-float">f16</td>
///         <td class="tp-float">f32</td>
///         <td class="tp-float">f64</td>
///         <td class="tp-complex">c64</td>
///         <td class="tp-complex">c128</td>
///       </tr>
///       <tr>
///         <th class="tp-float" scope="row">bf16</th>
///         <td class="tp-float">bf16</td>
///         <td class="tp-float">bf16</td>
///         <td class="tp-float">bf16</td>
///         <td class="tp-float">bf16</td>
///         <td class="tp-float">bf16</td>
///         <td class="tp-float">bf16</td>
///         <td class="tp-float">bf16</td>
///         <td class="tp-float">bf16</td>
///         <td class="tp-float">bf16</td>
///         <td class="tp-float">bf16</td>
///         <td class="tp-float">bf16</td>
///         <td class="tp-float">bf16</td>
///         <td class="tp-float">bf16</td>
///         <td class="tp-float">bf16</td>
///         <td class="tp-float">bf16</td>
///         <td class="tp-float">bf16</td>
///         <td class="tp-float">f32</td>
///         <td class="tp-float">f32</td>
///         <td class="tp-float">f64</td>
///         <td class="tp-complex">c64</td>
///         <td class="tp-complex">c128</td>
///       </tr>
///       <tr>
///         <th class="tp-float" scope="row">f16</th>
///         <td class="tp-float">f16</td>
///         <td class="tp-float">f16</td>
///         <td class="tp-float">f16</td>
///         <td class="tp-float">f16</td>
///         <td class="tp-float">f16</td>
///         <td class="tp-float">f16</td>
///         <td class="tp-float">f16</td>
///         <td class="tp-float">f16</td>
///         <td class="tp-float">f16</td>
///         <td class="tp-float">f16</td>
///         <td class="tp-float">f16</td>
///         <td class="tp-float">f16</td>
///         <td class="tp-float">f16</td>
///         <td class="tp-float">f16</td>
///         <td class="tp-float">f16</td>
///         <td class="tp-float">f32</td>
///         <td class="tp-float">f16</td>
///         <td class="tp-float">f32</td>
///         <td class="tp-float">f64</td>
///         <td class="tp-complex">c64</td>
///         <td class="tp-complex">c128</td>
///       </tr>
///       <tr>
///         <th class="tp-float" scope="row">f32</th>
///         <td class="tp-float">f32</td>
///         <td class="tp-float">f32</td>
///         <td class="tp-float">f32</td>
///         <td class="tp-float">f32</td>
///         <td class="tp-float">f32</td>
///         <td class="tp-float">f32</td>
///         <td class="tp-float">f32</td>
///         <td class="tp-float">f32</td>
///         <td class="tp-float">f32</td>
///         <td class="tp-float">f32</td>
///         <td class="tp-float">f32</td>
///         <td class="tp-float">f32</td>
///         <td class="tp-float">f32</td>
///         <td class="tp-float">f32</td>
///         <td class="tp-float">f32</td>
///         <td class="tp-float">f32</td>
///         <td class="tp-float">f32</td>
///         <td class="tp-float">f32</td>
///         <td class="tp-float">f64</td>
///         <td class="tp-complex">c64</td>
///         <td class="tp-complex">c128</td>
///       </tr>
///       <tr>
///         <th class="tp-float" scope="row">f64</th>
///         <td class="tp-float">f64</td>
///         <td class="tp-float">f64</td>
///         <td class="tp-float">f64</td>
///         <td class="tp-float">f64</td>
///         <td class="tp-float">f64</td>
///         <td class="tp-float">f64</td>
///         <td class="tp-float">f64</td>
///         <td class="tp-float">f64</td>
///         <td class="tp-float">f64</td>
///         <td class="tp-float">f64</td>
///         <td class="tp-float">f64</td>
///         <td class="tp-float">f64</td>
///         <td class="tp-float">f64</td>
///         <td class="tp-float">f64</td>
///         <td class="tp-float">f64</td>
///         <td class="tp-float">f64</td>
///         <td class="tp-float">f64</td>
///         <td class="tp-float">f64</td>
///         <td class="tp-float">f64</td>
///         <td class="tp-complex">c128</td>
///         <td class="tp-complex">c128</td>
///       </tr>
///       <tr>
///         <th class="tp-complex" scope="row">c64</th>
///         <td class="tp-complex">c64</td>
///         <td class="tp-complex">c64</td>
///         <td class="tp-complex">c64</td>
///         <td class="tp-complex">c64</td>
///         <td class="tp-complex">c64</td>
///         <td class="tp-complex">c64</td>
///         <td class="tp-complex">c64</td>
///         <td class="tp-complex">c64</td>
///         <td class="tp-complex">c64</td>
///         <td class="tp-complex">c64</td>
///         <td class="tp-complex">c64</td>
///         <td class="tp-complex">c64</td>
///         <td class="tp-complex">c64</td>
///         <td class="tp-complex">c64</td>
///         <td class="tp-complex">c64</td>
///         <td class="tp-complex">c64</td>
///         <td class="tp-complex">c64</td>
///         <td class="tp-complex">c64</td>
///         <td class="tp-complex">c128</td>
///         <td class="tp-complex">c64</td>
///         <td class="tp-complex">c128</td>
///       </tr>
///       <tr>
///         <th class="tp-complex" scope="row">c128</th>
///         <td class="tp-complex">c128</td>
///         <td class="tp-complex">c128</td>
///         <td class="tp-complex">c128</td>
///         <td class="tp-complex">c128</td>
///         <td class="tp-complex">c128</td>
///         <td class="tp-complex">c128</td>
///         <td class="tp-complex">c128</td>
///         <td class="tp-complex">c128</td>
///         <td class="tp-complex">c128</td>
///         <td class="tp-complex">c128</td>
///         <td class="tp-complex">c128</td>
///         <td class="tp-complex">c128</td>
///         <td class="tp-complex">c128</td>
///         <td class="tp-complex">c128</td>
///         <td class="tp-complex">c128</td>
///         <td class="tp-complex">c128</td>
///         <td class="tp-complex">c128</td>
///         <td class="tp-complex">c128</td>
///         <td class="tp-complex">c128</td>
///         <td class="tp-complex">c128</td>
///         <td class="tp-complex">c128</td>
///       </tr>
///     </tbody>
///   </table>
/// </div>
///
/// Mixing any integer type with a standard floating-point or complex type yields the smallest result type on that
/// branch that can represent both inputs. For example, `i2 + f16 -> f16`, `u4 + f32 -> f32`, and `i64 + u64 -> f64`.
/// Low-precision custom floating-point types remain disconnected from the standard floating-point and complex part of
/// the lattice. However, one of them may still become the final result when it is already present in the expression
/// alongside another compatible custom floating-point type from the same disconnected group.
///
/// The type promotion logic is implemented in [`DataType::is_promotable_to`]. These rules govern automatic promotion.
/// Ordinary scalar types may also support explicit element-type conversion between pairs that do not promote. Such
/// conversions remain explicit because they may lose precision. [`DataType::Token`] and [`DataType::Zero`] are not
/// ordinary scalar representations and cannot be converted to or from other types.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Parameter, Serialize, Deserialize)]
pub enum DataType {
    /// [`DataType`] that represents token values that are threaded between side-effecting operations.
    /// This type is only used for values that contain a single token (i.e., that represent scalar values).
    Token,

    /// Zero-information [`DataType`] with exactly one possible value: _zero_. It represents the trivial differential
    /// space used by tangents and cotangents of non-differentiable values. Unlike [`MaybeZero`](crate::MaybeZero),
    /// which records that a value in a potentially nontrivial differential space is statically known to be zero, this
    /// type describes a space in which no nonzero value can exist. It is not a numeric type and does not participate
    /// in automatic promotion or ordinary element-type conversion.
    Zero,

    /// Boolean [`DataType`] that represents `true`/`false` values and can be promoted to numeric [`DataType`]s whose
    /// value sets can represent both boolean values.
    Boolean,

    /// [`DataType`] that represents 1-bit signed integer values, with the only representable values being `0` and `-1`.
    I1,

    /// [`DataType`] that represents 2-bit signed integer values, where the first bit corresponds to the sign.
    I2,

    /// [`DataType`] that represents 4-bit signed integer values, where the first bit corresponds to the sign.
    I4,

    /// [`DataType`] that represents 8-bit signed integer values, where the first bit corresponds to the sign.
    I8,

    /// [`DataType`] that represents 16-bit signed integer values, where the first bit corresponds to the sign.
    I16,

    /// [`DataType`] that represents 32-bit signed integer values, where the first bit corresponds to the sign.
    I32,

    /// [`DataType`] that represents 64-bit signed integer values, where the first bit corresponds to the sign.
    I64,

    /// [`DataType`] that represents 1-bit unsigned integer values.
    U1,

    /// [`DataType`] that represents 2-bit unsigned integer values.
    U2,

    /// [`DataType`] that represents 4-bit unsigned integer values.
    U4,

    /// [`DataType`] that represents 8-bit unsigned integer values.
    U8,

    /// [`DataType`] that represents 16-bit unsigned integer values.
    U16,

    /// [`DataType`] that represents 32-bit unsigned integer values.
    U32,

    /// [`DataType`] that represents 64-bit unsigned integer values.
    U64,

    /// [`DataType`] that represents 4-bit floating-point values. This is not a standard type as defined by the
    /// IEEE 754 standard, but it follows similar conventions with the following characteristics:
    ///
    ///   - Bit Encoding: S1E2M1 (1 bit for the sign, 2 bits for the exponent, and 1 bits for the mantissa).
    ///   - Exponent Bias: 1.
    ///   - Infinity Values: Not supported.
    ///   - Not-a-Number (NaN) Values: Not supported.
    ///   - Denormalized: When the exponent is all zeros, the number is interpreted as denormalized, meaning that the
    ///     implied leading bit of the mantissa is considered to be a `0` instead of a `1`.
    ///
    /// The value of a number in this representation can be computed as:
    /// `(-1)^S * 2^(E - 1) * (1 * [E == 0] + M_0 * 2^-1)`.
    ///
    /// The `FN` name suffix is for consistency with the corresponding LLVM/MLIR type, signaling that this type can
    /// only represent finite values.
    F4E2M1FN,

    /// [`DataType`] that represents 6-bit floating-point values. This is not a standard type as defined by the
    /// IEEE 754 standard, but it follows similar conventions with the following characteristics:
    ///
    ///   - Bit Encoding: S1E2M3 (1 bit for the sign, 2 bits for the exponent, and 3 bits for the mantissa).
    ///   - Exponent Bias: 1.
    ///   - Infinity Values: Not supported.
    ///   - Not-a-Number (NaN) Values: Not supported.
    ///   - Denormalized: When the exponent is all zeros, the number is interpreted as denormalized, meaning that the
    ///     implied leading bit of the mantissa is considered to be a `0` instead of a `1`.
    ///
    /// The value of a number in this representation can be computed as:
    /// `(-1)^S * 2^(E - 1) * (1 * [E == 0] + M_2 * 2^-1 + M_1 * 2^-2 + M_0 * 2^-3)`.
    ///
    /// The `FN` name suffix is for consistency with the corresponding LLVM/MLIR type, signaling that this type can
    /// only represent finite values.
    F6E2M3FN,

    /// [`DataType`] that represents 6-bit floating-point values. This is not a standard type as defined by the
    /// IEEE 754 standard, but it follows similar conventions with the following characteristics:
    ///
    ///   - Bit Encoding: S1E3M2 (1 bit for the sign, 3 bits for the exponent, and 2 bits for the mantissa).
    ///   - Exponent Bias: 3.
    ///   - Infinity Values: Not supported.
    ///   - Not-a-Number (NaN) Values: Not supported.
    ///   - Denormalized: When the exponent is all zeros, the number is interpreted as denormalized, meaning that the
    ///     implied leading bit of the mantissa is considered to be a `0` instead of a `1`.
    ///
    /// The value of a number in this representation can be computed as:
    /// `(-1)^S * 2^(E - 3) * (1 * [E == 0] + M_1 * 2^-1 + M_0 * 2^-2)`.
    ///
    /// The `FN` name suffix is for consistency with the corresponding LLVM/MLIR type, signaling that this type can
    /// only represent finite values.
    F6E3M2FN,

    /// [`DataType`] that represents 8-bit floating-point values. This is not a standard type as defined by the
    /// IEEE 754 standard, but it follows similar conventions with the following characteristics:
    ///
    ///   - Bit Encoding: S1E3M4 (1 bit for the sign, 3 bits for the exponent, and 4 bits for the mantissa).
    ///   - Exponent Bias: 3.
    ///   - Infinity Values: Supported with the exponent set to all `1`s and the mantissa to all `0`s.
    ///   - Not-a-Number (NaN) Values: Supported with the exponent bits set to all `1`s and arbitrary mantissa bit
    ///     values except for all `0`s.
    ///   - Denormalized: When the exponent is all zeros, the number is interpreted as denormalized, meaning that the
    ///     implied leading bit of the mantissa is considered to be a `0` instead of a `1`.
    ///
    /// The value of a number in this representation can be computed as:
    /// `(-1)^S * 2^(E - 3) * (1 * [E == 0] + M_3 * 2^-1 + M_2 * 2^-2 + M_1 * 2^-3 + M_0 * 2^-4)`.
    F8E3M4,

    /// [`DataType`] that represents 8-bit floating-point values. This is not a standard type as defined by the
    /// IEEE 754 standard, but it follows similar conventions with the following characteristics:
    ///
    ///   - Bit Encoding: S1E4M3 (1 bit for the sign, 4 bits for the exponent, and 3 bits for the mantissa).
    ///   - Exponent Bias: 7.
    ///   - Infinity Values: Supported with the exponent set to all `1`s and the mantissa to all `0`s.
    ///   - Not-a-Number (NaN) Values: Supported with the exponent bits set to all `1`s and arbitrary mantissa bit
    ///     values except for all `0`s.
    ///   - Denormalized: When the exponent is all zeros, the number is interpreted as denormalized, meaning that the
    ///     implied leading bit of the mantissa is considered to be a `0` instead of a `1`.
    ///
    /// The value of a number in this representation can be computed as:
    /// `(-1)^S * 2^(E - 7) * (1 * [E == 0] + M_2 * 2^-1 + M_1 * 2^-2 + M_0 * 2^-3)`.
    F8E4M3,

    /// [`DataType`] that represents 8-bit floating-point values. This is not a standard type as defined by the
    /// IEEE 754 standard, but it follows similar conventions with the following characteristics:
    ///
    ///   - Bit Encoding: S1E4M3 (1 bit for the sign, 4 bits for the exponent, and 3 bits for the mantissa).
    ///   - Exponent Bias: 7.
    ///   - Infinity Values: Not supported.
    ///   - Not-a-Number (NaN) Values: Supported with the sign bit set to `0` and all other bits set to `1`.
    ///   - Denormalized: When the exponent is all zeros, the number is interpreted as denormalized, meaning that the
    ///     implied leading bit of the mantissa is considered to be a `0` instead of a `1`.
    ///
    /// The value of a number in this representation can be computed as:
    /// `(-1)^S * 2^(E - 7) * (1 * [E == 0] + M_2 * 2^-1 + M_1 * 2^-2 + M_0 * 2^-3)`.
    ///
    /// The `FN` name suffix is for consistency with the corresponding LLVM/MLIR type, signaling that this type can
    /// only represent finite values.
    F8E4M3FN,

    /// [`DataType`] that represents 8-bit floating-point values. This is not a standard type as defined by the
    /// IEEE 754 standard, but it follows similar conventions with the following characteristics:
    ///
    ///   - Bit Encoding: S1E4M3 (1 bit for the sign, 4 bits for the exponent, and 3 bits for the mantissa).
    ///   - Exponent Bias: 8.
    ///   - Infinity Values: Not supported.
    ///   - Not-a-Number (NaN) Values: Supported with the sign bit set to `1` and all other bits set to `0`.
    ///   - Denormalized: When the exponent is all zeros, the number is interpreted as denormalized, meaning that the
    ///     implied leading bit of the mantissa is considered to be a `0` instead of a `1`.
    ///
    /// The value of a number in this representation can be computed as:
    /// `(-1)^S * 2^(E - 8) * (1 * [E == 0] + M_2 * 2^-1 + M_1 * 2^-2 + M_0 * 2^-3)`.
    ///
    /// The `FNUZ` name suffix is for consistency with the corresponding LLVM/MLIR type, signaling that this type is
    /// not consistent with the IEEE 754 standard. The `FN` indicates that it can only represent finite values, and the
    /// `UZ` stands for "unsigned zero".
    F8E4M3FNUZ,

    /// [`DataType`] that represents 8-bit floating-point values. This is not a standard type as defined by the
    /// IEEE 754 standard, but it follows similar conventions with the following characteristics:
    ///
    ///   - Bit Encoding: S1E4M3 (1 bit for the sign, 4 bits for the exponent, and 3 bits for the mantissa).
    ///   - Exponent Bias: 11.
    ///   - Infinity Values: Not supported.
    ///   - Not-a-Number (NaN) Values: Supported with the sign bit set to `1` and all other bits set to `0`.
    ///   - Denormalized: When the exponent is all zeros, the number is interpreted as denormalized, meaning that the
    ///     implied leading bit of the mantissa is considered to be a `0` instead of a `1`.
    ///
    /// The value of a number in this representation can be computed as:
    /// `(-1)^S * 2^(E - 11) * (1 * [E == 0] + M_2 * 2^-1 + M_1 * 2^-2 + M_0 * 2^-3)`.
    ///
    /// The `FNUZ` name suffix is for consistency with the corresponding LLVM/MLIR type, signaling that this type is
    /// not consistent with the IEEE 754 standard. The `FN` indicates that it can only represent finite values, and the
    /// `UZ` stands for "unsigned zero".
    F8E4M3B11FNUZ,

    /// [`DataType`] that represents 8-bit floating-point values. This is not a standard type as defined by the
    /// IEEE 754 standard, but it follows similar conventions with the following characteristics:
    ///
    ///   - Bit Encoding: S1E5M2 (1 bit for the sign, 5 bits for the exponent, and 2 bits for the mantissa).
    ///   - Exponent Bias: 15.
    ///   - Infinity Values: Supported with the exponent set to all `1`s and the mantissa to all `0`s.
    ///   - Not-a-Number (NaN) Values: Supported with the exponent bits set to all `1`s and the mantissa bits
    ///     set to `01`, `10`, or `11`.
    ///   - Denormalized: When the exponent is all zeros, the number is interpreted as denormalized, meaning that the
    ///     implied leading bit of the mantissa is considered to be a `0` instead of a `1`.
    ///
    /// The value of a number in this representation can be computed as:
    /// `(-1)^S * 2^(E - 15) * (1 * [E == 0] + M_1 * 2^-1 + M_0 * 2^-2)`.
    F8E5M2,

    /// [`DataType`] that represents 8-bit floating-point values. This is not a standard type as defined by the
    /// IEEE 754 standard, but it follows similar conventions with the following characteristics:
    ///
    ///   - Bit Encoding: S1E5M2 (1 bit for the sign, 5 bits for the exponent, and 2 bits for the mantissa).
    ///   - Exponent Bias: 16.
    ///   - Infinity Values: Not supported.
    ///   - Not-a-Number (NaN) Values: Supported with the sign bit set to `1` and all other bits set to `0`.
    ///   - Denormalized: When the exponent is all zeros, the number is interpreted as denormalized, meaning that the
    ///     implied leading bit of the mantissa is considered to be a `0` instead of a `1`.
    ///
    /// The value of a number in this representation can be computed as:
    /// `(-1)^S * 2^(E - 16) * (1 * [E == 0] + M_2 * 2^-1 + M_1 * 2^-2 + M_0 * 2^-3)`.
    ///
    /// The `FNUZ` name suffix is for consistency with the corresponding LLVM/MLIR type, signaling that this type is
    /// not consistent with the IEEE 754 standard. The `FN` indicates that it can only represent finite values, and the
    /// `UZ` stands for "unsigned zero".
    F8E5M2FNUZ,

    /// Unsigned 8-bit floating-point type with five exponent bits, exponent bias 15, and three mantissa bits.
    /// Encodings `0x00` through `0xfe` represent finite nonnegative values. The all-ones byte represents NaN.
    F8E5M3FNU,

    /// [`DataType`] that represents 8-bit floating-point values. This is not a standard type as defined by the
    /// IEEE 754 standard, but it follows similar conventions with the following characteristics:
    ///
    ///   - Bit Encoding: S0E8M0 (0 bits for the sign, 8 bits for the exponent, and 0 bits for the mantissa).
    ///   - Exponent Bias: 127.
    ///   - Infinity Values: Not supported.
    ///   - Not-a-Number (NaN) Values: The exponent encoding with all bits set to `1` (i.e., `0xff`) is the sole NaN.
    ///   - Denormalized: Not supported.
    ///
    /// The value of a finite number in this representation can be computed as: `2^(E - 127)`.
    ///
    /// The `FNU` name suffix is for consistency with the corresponding LLVM/MLIR type, signaling finite-only
    /// arithmetic, the distinguished NaN encoding, and the absence of a sign bit.
    F8E8M0FNU,

    /// [`DataType`] that represents 16-bit floating-point values. This is not a
    /// standard type as defined by the IEEE 754 standard. Instead, it follows the
    /// [bfloat16 format](https://en.wikipedia.org/wiki/Bfloat16_floating-point_format),
    /// with the following characteristics:
    ///
    ///   - Bit Encoding: S1E8M7 (1 bit for the sign, 8 bits for the exponent, and 7 bits for the mantissa).
    ///   - Exponent Bias: 127.
    ///   - Infinity Values: Supported with the exponent set to all `1`s and the mantissa to all `0`s.
    ///   - Not-a-Number (NaN) Values: Supported with the exponent bits set to all `1`s and arbitrary mantissa bit
    ///     values except for all `0`s.
    ///   - Denormalized: When the exponent is all zeros, the number is interpreted as denormalized, meaning that the
    ///     implied leading bit of the mantissa is considered to be a `0` instead of a `1`.
    ///
    /// The value of a number in this representation can be computed as:
    /// `(-1)^S * 2^(E - 127) * (1 * [E == 0] + M_6 * 2^-1 + ... + M_0 * 2^-7)`.
    ///
    /// [`DataType::BF16`] has lower precision but higher dynamic range compared to [`DataType::F16`].
    ///
    /// Refer to [this page](https://en.wikipedia.org/wiki/Bfloat16_floating-point_format) for more information
    /// on this [DataType].
    BF16,

    /// [`DataType`] that represents 16-bit floating-point values following the
    /// [IEEE 754 standard](https://en.wikipedia.org/wiki/IEEE_754), with the following characteristics:
    ///
    ///   - Bit Encoding: S1E5M10 (1 bit for the sign, 5 bits for the exponent, and 10 bits for the mantissa).
    ///   - Exponent Bias: 15.
    ///   - Infinity Values: Supported with the exponent set to all `1`s and the mantissa to all `0`s.
    ///   - Not-a-Number (NaN) Values: Supported with the exponent bits set to all `1`s and arbitrary mantissa bit
    ///     values except for all `0`s.
    ///   - Denormalized: When the exponent is all zeros, the number is interpreted as denormalized, meaning that the
    ///     implied leading bit of the mantissa is considered to be a `0` instead of a `1`.
    ///
    /// The value of a number in this representation can be computed as:
    /// `(-1)^S * 2^(E - 15) * (1 * [E == 0] + M_9 * 2^-1 + ... + M_0 * 2^-10)`.
    ///
    /// Refer to [this page](https://en.wikipedia.org/wiki/Half-precision_floating-point_format) for more information
    /// on this [DataType].
    F16,

    /// [`DataType`] that represents 32-bit floating-point values following the
    /// [IEEE 754 standard](https://en.wikipedia.org/wiki/IEEE_754), with the following characteristics:
    ///
    ///   - Bit Encoding: S1E8M23 (1 bit for the sign, 8 bits for the exponent, and 23 bits for the mantissa).
    ///   - Exponent Bias: 127.
    ///   - Infinity Values: Supported with the exponent set to all `1`s and the mantissa to all `0`s.
    ///   - Not-a-Number (NaN) Values: Supported with the exponent bits set to all `1`s and arbitrary mantissa bit
    ///     values except for all `0`s.
    ///   - Denormalized: When the exponent is all zeros, the number is interpreted as denormalized, meaning that the
    ///     implied leading bit of the mantissa is considered to be a `0` instead of a `1`.
    ///
    /// The value of a number in this representation can be computed as:
    /// `(-1)^S * 2^(E - 127) * (1 * [E == 0] + M_22 * 2^-1 + ... + M_0 * 2^-23)`.
    ///
    /// Refer to [this page](https://en.wikipedia.org/wiki/Single-precision_floating-point_format) for more information
    /// on this [DataType].
    F32,

    /// [`DataType`] that represents 64-bit floating-point values following the
    /// [IEEE 754 standard](https://en.wikipedia.org/wiki/IEEE_754), with the following characteristics:
    ///
    ///   - Bit Encoding: S1E11M52 (1 bit for the sign, 11 bits for the exponent, and 52 bits for the mantissa).
    ///   - Exponent Bias: 1023.
    ///   - Infinity Values: Supported with the exponent set to all `1`s and the mantissa to all `0`s.
    ///   - Not-a-Number (NaN) Values: Supported with the exponent bits set to all `1`s and arbitrary mantissa bit
    ///     values except for all `0`s.
    ///   - Denormalized: When the exponent is all zeros, the number is interpreted as denormalized, meaning that the
    ///     implied leading bit of the mantissa is considered to be a `0` instead of a `1`.
    ///
    /// The value of a number in this representation can be computed as:
    /// `(-1)^S * 2^(E - 127) * (1 * [E == 0] + M_22 * 2^-1 + ... + M_0 * 2^-23)`.
    ///
    /// Refer to [this page](https://en.wikipedia.org/wiki/Double-precision_floating-point_format) for more information
    /// on this [DataType].
    F64,

    /// [`DataType`] that represents 64-bit complex numbers where the real and imaginary parts
    /// are [`DataType::F32`].
    C64,

    /// [`DataType`] that represents 128-bit complex numbers where the real and imaginary parts
    /// are [`DataType::F64`].
    C128,
}

impl DataType {
    /// All [`DataType`] values.
    const ALL: [Self; 35] = [
        Self::Token,
        Self::Zero,
        Self::Boolean,
        Self::I1,
        Self::I2,
        Self::I4,
        Self::I8,
        Self::I16,
        Self::I32,
        Self::I64,
        Self::U1,
        Self::U2,
        Self::U4,
        Self::U8,
        Self::U16,
        Self::U32,
        Self::U64,
        Self::F4E2M1FN,
        Self::F6E2M3FN,
        Self::F6E3M2FN,
        Self::F8E3M4,
        Self::F8E4M3,
        Self::F8E4M3FN,
        Self::F8E4M3FNUZ,
        Self::F8E4M3B11FNUZ,
        Self::F8E5M2,
        Self::F8E5M2FNUZ,
        Self::F8E5M3FNU,
        Self::F8E8M0FNU,
        Self::BF16,
        Self::F16,
        Self::F32,
        Self::F64,
        Self::C64,
        Self::C128,
    ];

    /// Number of [`DataType`] values.
    const COUNT: usize = Self::ALL.len();

    /// Returns the stable index of this [`DataType`] in [`DataType::ALL`].
    const fn index(self) -> usize {
        match self {
            Self::Token => 0,
            Self::Zero => 1,
            Self::Boolean => 2,
            Self::I1 => 3,
            Self::I2 => 4,
            Self::I4 => 5,
            Self::I8 => 6,
            Self::I16 => 7,
            Self::I32 => 8,
            Self::I64 => 9,
            Self::U1 => 10,
            Self::U2 => 11,
            Self::U4 => 12,
            Self::U8 => 13,
            Self::U16 => 14,
            Self::U32 => 15,
            Self::U64 => 16,
            Self::F4E2M1FN => 17,
            Self::F6E2M3FN => 18,
            Self::F6E3M2FN => 19,
            Self::F8E3M4 => 20,
            Self::F8E4M3 => 21,
            Self::F8E4M3FN => 22,
            Self::F8E4M3FNUZ => 23,
            Self::F8E4M3B11FNUZ => 24,
            Self::F8E5M2 => 25,
            Self::F8E5M2FNUZ => 26,
            Self::F8E5M3FNU => 27,
            Self::F8E8M0FNU => 28,
            Self::BF16 => 29,
            Self::F16 => 30,
            Self::F32 => 31,
            Self::F64 => 32,
            Self::C64 => 33,
            Self::C128 => 34,
        }
    }

    /// Returns `true` if this [`DataType`] represents an effect-ordering token (i.e., if it is [`DataType::Token`]).
    pub const fn is_token(self) -> bool {
        matches!(self, Self::Token)
    }

    /// Returns `true` if this [`DataType`] represents the zero-information differential space
    /// (i.e., if it is [`DataType::Zero`]).
    pub const fn is_zero(self) -> bool {
        matches!(self, Self::Zero)
    }

    /// Returns `true` if this [`DataType`] represents Boolean values (i.e., if it is [`DataType::Boolean`]).
    pub const fn is_boolean(self) -> bool {
        matches!(self, Self::Boolean)
    }

    /// Returns `true` if this [`DataType`] represents a signed integer.
    pub const fn is_signed(self) -> bool {
        matches!(self, Self::I1 | Self::I2 | Self::I4 | Self::I8 | Self::I16 | Self::I32 | Self::I64)
    }

    /// Returns `true` if this [`DataType`] represents an unsigned integer.
    pub const fn is_unsigned(self) -> bool {
        matches!(self, Self::U1 | Self::U2 | Self::U4 | Self::U8 | Self::U16 | Self::U32 | Self::U64)
    }

    /// Returns `true` if this [`DataType`] represents a signed or unsigned integer.
    pub const fn is_integer(self) -> bool {
        self.is_signed() || self.is_unsigned()
    }

    /// Returns `true` if this [`DataType`] represents a real floating-point value.
    pub const fn is_floating_point(self) -> bool {
        matches!(
            self,
            Self::F4E2M1FN
                | Self::F6E2M3FN
                | Self::F6E3M2FN
                | Self::F8E3M4
                | Self::F8E4M3
                | Self::F8E4M3FN
                | Self::F8E4M3FNUZ
                | Self::F8E4M3B11FNUZ
                | Self::F8E5M2
                | Self::F8E5M2FNUZ
                | Self::F8E5M3FNU
                | Self::F8E8M0FNU
                | Self::BF16
                | Self::F16
                | Self::F32
                | Self::F64
        )
    }

    /// Returns `true` if this [`DataType`] represents a complex value.
    pub const fn is_complex(self) -> bool {
        matches!(self, Self::C64 | Self::C128)
    }

    /// Returns `true` if this [`DataType`] represents a real numeric value. This includes integer and floating-point
    /// types, but excludes [`DataType::Token`], [`DataType::Zero`], [`DataType::Boolean`], and complex types.
    pub const fn is_real(self) -> bool {
        self.is_integer() || self.is_floating_point()
    }

    /// Returns `true` if this [`DataType`] represents a numeric value. This includes integer, floating-point, and
    /// complex types, but excludes [`DataType::Token`], [`DataType::Zero`], and [`DataType::Boolean`].
    pub const fn is_numeric(self) -> bool {
        self.is_real() || self.is_complex()
    }

    /// Returns the number of bits that encode one value of this [`DataType`]. This is the element bit width that
    /// [StableHLO's `bitcast_convert`](https://openxla.org/stablehlo/spec#bitcast_convert) uses to relate the shapes of
    /// its `operand` and `result`, and it matches XLA's `primitive_util::BitWidth`. Sub-byte types report their exact
    /// encoding width (e.g., `4` for [`DataType::I4`] and `6` for [`DataType::F6E2M3FN`]), [`DataType::Boolean`]
    /// reports `8` even though only `0` and `1` are valid values, complex types count both of their components (e.g.,
    /// `64` for [`DataType::C64`]), and [`DataType::Token`] and [`DataType::Zero`] report `0`.
    ///
    /// This width may differ from the storage an element occupies. Ryft's host arrays store every element in a whole
    /// number of bytes and keep sub-byte values unpacked in the low bits of their own byte, so the host storage width
    /// is this bit width rounded up to whole bytes (refer to the documentation of
    /// [`ArrayAddressing::element_byte_width`](crate::ArrayAddressing::element_byte_width) for more information).
    /// Device backends may pack sub-byte elements differently (e.g., XLA stores two 4-bit elements per byte), so
    /// neither width describes the layout of a device buffer. Reinterpreting values as another type of a different
    /// bit width therefore changes element counts at the encoding level, not by reinterpreting host bytes.
    pub const fn bit_width(self) -> usize {
        match self {
            Self::Token | Self::Zero => 0,
            Self::I1 | Self::U1 => 1,
            Self::I2 | Self::U2 => 2,
            Self::I4 | Self::U4 | Self::F4E2M1FN => 4,
            Self::F6E2M3FN | Self::F6E3M2FN => 6,
            Self::Boolean
            | Self::I8
            | Self::U8
            | Self::F8E3M4
            | Self::F8E4M3
            | Self::F8E4M3FN
            | Self::F8E4M3FNUZ
            | Self::F8E4M3B11FNUZ
            | Self::F8E5M2
            | Self::F8E5M2FNUZ
            | Self::F8E5M3FNU
            | Self::F8E8M0FNU => 8,
            Self::I16 | Self::U16 | Self::BF16 | Self::F16 => 16,
            Self::I32 | Self::U32 | Self::F32 => 32,
            Self::I64 | Self::U64 | Self::F64 | Self::C64 => 64,
            Self::C128 => 128,
        }
    }

    /// Returns the promoted [`DataType`] for the provided data types, which is defined as the least upper bound of
    /// the input [`DataType`]s in the type promotion lattice described in the documentation of [`DataType`]. In other
    /// words, it returns the _smallest_ [`DataType`] that every input type can be promoted to, automatically. Note
    /// that the returned type is not required to be one of the inputs. For example, combining [`DataType::I64`] with
    /// [`DataType::U64`] yields [`DataType::F64`] because there is no wider integer type that can represent both.
    /// This operation is order-invariant, meaning that it returns the same result irrespective of the order in which
    /// the input data types are provided.
    ///
    /// This function returns [`DataTypeError::EmptyPromotionInput`] when `data_types` is empty and
    /// [`DataTypeError::InvalidPromotion`] when the provided types are incompatible in terms of type promotion.
    ///
    /// # Examples
    ///
    /// ```rust
    /// # use ryft_core::arrays::DataType;
    ///
    /// assert_eq!(DataType::promoted(&[DataType::Boolean]), Ok(DataType::Boolean));
    /// assert_eq!(DataType::promoted(&[DataType::Boolean, DataType::U16]), Ok(DataType::U16));
    /// assert_eq!(DataType::promoted(&[DataType::Boolean, DataType::F32]), Ok(DataType::F32));
    /// assert_eq!(DataType::promoted(&[DataType::F32, DataType::U16]), Ok(DataType::F32));
    /// assert_eq!(DataType::promoted(&[DataType::Boolean, DataType::U16, DataType::F32]), Ok(DataType::F32));
    /// assert_eq!(DataType::promoted(&[DataType::I64, DataType::U64]), Ok(DataType::F64));
    /// ```
    #[inline]
    pub fn promoted(data_types: &[Self]) -> Result<Self, DataTypeError> {
        let Some((head, tail)) = data_types.split_first() else {
            return Err(DataTypeError::EmptyPromotionInput { backtrace: Backtrace::capture().to_string() });
        };
        tail.iter().try_fold(*head, |x, y| {
            DATA_TYPE_PROMOTION_LEAST_UPPER_BOUNDS[x.index()][y.index()].ok_or_else(|| {
                DataTypeError::InvalidPromotion {
                    message: format!("cannot promote types `{x}` and `{y}` to a common type"),
                    backtrace: Backtrace::capture().to_string(),
                }
            })
        })
    }

    /// Promotes this [`DataType`] to the provided [`DataType`]. This function returns
    /// [`DataTypeError::InvalidPromotion`] when the promotion is not allowed. Refer to the documentation
    /// of [`DataType`] for more information on type promotions and the rules that govern them.
    #[inline]
    pub fn promote_to(self, other: DataType) -> Result<DataType, DataTypeError> {
        if self.is_promotable_to(other) {
            Ok(other)
        } else {
            Err(DataTypeError::InvalidPromotion {
                message: format!("cannot promote type `{self}` to type `{other}`"),
                backtrace: Backtrace::capture().to_string(),
            })
        }
    }

    /// Returns `true` if this [`DataType`] can be promoted to the provided [`DataType`]. Note that this function will
    /// always return `true` when `self == other`. Refer to the documentation of [`DataType`] for more information on
    /// type promotions and the rules that govern them.
    ///
    /// # Examples
    ///
    /// ```rust
    /// # use ryft_core::arrays::DataType;
    ///
    /// assert!(DataType::I32.is_promotable_to(DataType::F64));
    /// assert!(DataType::F32.is_promotable_to(DataType::C64));
    /// assert!(!DataType::F64.is_promotable_to(DataType::I32));
    /// ```
    #[inline]
    pub fn is_promotable_to(self, other: Self) -> bool {
        DATA_TYPE_PROMOTION_UPPER_BOUNDS_BITMASKS[self.index()] & DataTypePromotionNode::DataType(other).bitmask() != 0
    }

    /// Decodes one real-valued element as `f64`, returning `None` for complex and payload-free element data types.
    /// Integer conversions use Rust's ordinary `as f64` semantics. The caller must provide one complete element
    /// encoding of this data type, following [`ArrayElement`].
    pub(crate) fn element_as_f64(self, bytes: &[u8]) -> Option<f64> {
        Some(match self {
            DataType::Boolean => f64::from(u8::from(bool::decode(bytes))),
            DataType::I1 => f64::from(i1::decode(bytes).value()),
            DataType::I2 => f64::from(i2::decode(bytes).value()),
            DataType::I4 => f64::from(i4::decode(bytes).value()),
            DataType::I8 => f64::from(i8::decode(bytes)),
            DataType::I16 => f64::from(i16::decode(bytes)),
            DataType::I32 => f64::from(i32::decode(bytes)),
            DataType::I64 => i64::decode(bytes) as f64,
            DataType::U1 => f64::from(u1::decode(bytes).value()),
            DataType::U2 => f64::from(u2::decode(bytes).value()),
            DataType::U4 => f64::from(u4::decode(bytes).value()),
            DataType::U8 => f64::from(u8::decode(bytes)),
            DataType::U16 => f64::from(u16::decode(bytes)),
            DataType::U32 => f64::from(u32::decode(bytes)),
            DataType::U64 => u64::decode(bytes) as f64,
            DataType::F4E2M1FN => f4e2m1fn::decode(bytes).to_f64(),
            DataType::F6E2M3FN => f6e2m3fn::decode(bytes).to_f64(),
            DataType::F6E3M2FN => f6e3m2fn::decode(bytes).to_f64(),
            DataType::F8E3M4 => f8e3m4::decode(bytes).to_f64(),
            DataType::F8E4M3 => f8e4m3::decode(bytes).to_f64(),
            DataType::F8E4M3FN => f8e4m3fn::decode(bytes).to_f64(),
            DataType::F8E4M3FNUZ => f8e4m3fnuz::decode(bytes).to_f64(),
            DataType::F8E4M3B11FNUZ => f8e4m3b11fnuz::decode(bytes).to_f64(),
            DataType::F8E5M2 => f8e5m2::decode(bytes).to_f64(),
            DataType::F8E5M2FNUZ => f8e5m2fnuz::decode(bytes).to_f64(),
            DataType::F8E5M3FNU => f8e5m3fnu::decode(bytes).to_f64(),
            DataType::F8E8M0FNU => f8e8m0fnu::decode(bytes).to_f64(),
            DataType::BF16 => bf16::decode(bytes).to_f64(),
            DataType::F16 => f16::decode(bytes).to_f64(),
            DataType::F32 => f64::from(f32::decode(bytes)),
            DataType::F64 => f64::decode(bytes),
            DataType::C64 | DataType::C128 | DataType::Token | DataType::Zero => return None,
        })
    }

    /// Returns an order-preserving `u64` key for one real-valued element, so that comparing the order keys of two
    /// elements of the same data type compares the elements themselves, or `None` for complex and payload-free element
    /// data types. Booleans and unsigned integers are keyed by value, and signed integers by their sign-biased two's
    /// complement (i.e., with the sign bit flipped), so that negative values compare below non-negative ones. Every
    /// floating-point value converts exactly to `f64` and is keyed as documented on
    /// [`DataType::floating_point_element_order_key`]. Order keys are exact for every data type, including 64-bit
    /// integers that `f64` cannot represent exactly.
    ///
    /// # Parameters
    ///
    ///   - `bytes`: Complete encoding of one element of this data type, following [`ArrayElement`].
    ///   - `canonicalize`: Whether floating-point elements are keyed after canonicalizing their signed zeros and NaNs,
    ///     as documented on [`DataType::floating_point_element_order_key`].
    pub(crate) fn element_order_key(self, bytes: &[u8], canonicalize: bool) -> Option<u64> {
        Some(match self {
            DataType::Boolean => u64::from(bool::decode(bytes)),
            DataType::I1 => (i1::decode(bytes).value() as u64) ^ (1 << 63),
            DataType::I2 => (i2::decode(bytes).value() as u64) ^ (1 << 63),
            DataType::I4 => (i4::decode(bytes).value() as u64) ^ (1 << 63),
            DataType::I8 => (i8::decode(bytes) as u64) ^ (1 << 63),
            DataType::I16 => (i16::decode(bytes) as u64) ^ (1 << 63),
            DataType::I32 => (i32::decode(bytes) as u64) ^ (1 << 63),
            DataType::I64 => (i64::decode(bytes) as u64) ^ (1 << 63),
            DataType::U1 => u64::from(u1::decode(bytes).value()),
            DataType::U2 => u64::from(u2::decode(bytes).value()),
            DataType::U4 => u64::from(u4::decode(bytes).value()),
            DataType::U8 => u64::from(u8::decode(bytes)),
            DataType::U16 => u64::from(u16::decode(bytes)),
            DataType::U32 => u64::from(u32::decode(bytes)),
            DataType::U64 => u64::decode(bytes),
            DataType::C64 | DataType::C128 | DataType::Token | DataType::Zero => return None,
            _ => Self::floating_point_element_order_key(self.element_as_f64(bytes)?, canonicalize),
        })
    }

    /// Returns the order key of `value` in the IEEE 754 total order (i.e., `-NaN < -∞ < … < -0.0 < +0.0 < … < +∞
    /// < +NaN`, with NaNs of the same sign ordered by payload) as an order-preserving `u64`. The key flips every bit
    /// of a negative value and only the sign bit of a non-negative one. When `canonicalize` is `true`, both signed zeros
    /// are keyed as `+0.0` and every NaN is keyed as the same positive quiet NaN, so that signed zeros compare equal
    /// and NaNs compare equal and greater than `+∞`.
    pub(crate) fn floating_point_element_order_key(value: f64, canonicalize: bool) -> u64 {
        let value = match canonicalize {
            true if value == 0.0 => 0.0,
            true if value.is_nan() => f64::NAN,
            _ => value,
        };
        let bits = value.to_bits();
        if bits >> 63 == 1 { !bits } else { bits | (1 << 63) }
    }
}

impl Display for DataType {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(match self {
            DataType::Token => "token",
            DataType::Zero => "zero",
            DataType::Boolean => "bool",
            DataType::I1 => "i1",
            DataType::I2 => "i2",
            DataType::I4 => "i4",
            DataType::I8 => "i8",
            DataType::I16 => "i16",
            DataType::I32 => "i32",
            DataType::I64 => "i64",
            DataType::U1 => "u1",
            DataType::U2 => "u2",
            DataType::U4 => "u4",
            DataType::U8 => "u8",
            DataType::U16 => "u16",
            DataType::U32 => "u32",
            DataType::U64 => "u64",
            DataType::F4E2M1FN => "f4e2m1fn",
            DataType::F6E3M2FN => "f6e3m2fn",
            DataType::F6E2M3FN => "f6e2m3fn",
            DataType::F8E3M4 => "f8e3m4",
            DataType::F8E4M3 => "f8e4m3",
            DataType::F8E4M3FN => "f8e4m3fn",
            DataType::F8E4M3FNUZ => "f8e4m3fnuz",
            DataType::F8E4M3B11FNUZ => "f8e4m3b11fnuz",
            DataType::F8E5M2 => "f8e5m2",
            DataType::F8E5M2FNUZ => "f8e5m2fnuz",
            DataType::F8E5M3FNU => "f8e5m3fnu",
            DataType::F8E8M0FNU => "f8e8m0fnu",
            DataType::BF16 => "bf16",
            DataType::F16 => "f16",
            DataType::F32 => "f32",
            DataType::F64 => "f64",
            DataType::C64 => "c64",
            DataType::C128 => "c128",
        })
    }
}

impl Type for DataType {
    type Identity = NoIdentity;
    type Refinements = ();

    #[inline]
    fn is_convertible_to(&self, other: &Self) -> bool {
        // Note that this compatibility relationship is not quite a subtyping relationship in that certain type
        // promotions can result in loss of information for values of those types (e.g., `DataType::U64` to
        // `DataType::F64`). However, it is intended to make ergonomics better for when working with `ryft`
        // for scientific applications.
        self.is_promotable_to(*other)
    }

    #[inline]
    fn is_refined_by(&self, other: &Self) -> bool {
        // This relation is simply data type equality. For example, `f32` is not refined by `f16`. However, `f16`
        // is *compatible* with `f32` (i.e., `f16` values can be promoted to `f32` values). This compatibility
        // relationship is exposed via `Type::is_convertible_to` instead of this function.
        self == other
    }

    #[inline]
    fn is_scalar(&self) -> bool {
        true
    }

    #[inline]
    fn is_complex(&self) -> bool {
        DataType::is_complex(*self)
    }
}

impl ShardableType for DataType {
    #[inline]
    fn sharding(&self) -> Option<&Sharding> {
        None
    }
}

// Data types never describe references, so the universe has no referent family. `NoReferent` is uninhabited and both
// projections are `None` for every data type, which is the referent-free contract of `ReferenceMemberType`.
impl ReferenceMemberType for DataType {
    type Referent = NoReferent;

    #[inline]
    fn referent(&self) -> Option<&NoReferent> {
        None
    }

    #[inline]
    fn as_referent(&self) -> Option<&NoReferent> {
        None
    }
}

impl From<NoReferent> for DataType {
    #[inline]
    fn from(referent: NoReferent) -> Self {
        match referent {}
    }
}

impl From<ReferenceType<NoReferent>> for DataType {
    #[inline]
    fn from(r#type: ReferenceType<NoReferent>) -> Self {
        match *r#type.referent() {}
    }
}

/// Node in the [`DataType`] promotion lattice. Refer to the documentation of [`DataType`] for more information
/// on `ryft`'s type promotion semantics.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
enum DataTypePromotionNode {
    /// Represents a concrete [`DataType`] node in the promotion lattice.
    DataType(DataType),

    /// Represents a [`DataType`] in the promotion lattice that can be promoted to any floating-point type,
    /// depending on how it interacts with other types.
    FloatingPointDataType,
}

impl DataTypePromotionNode {
    /// All [`DataTypePromotionNode`] values.
    const ALL: [Self; DataType::COUNT + 1] = [
        Self::DataType(DataType::Token),
        Self::DataType(DataType::Zero),
        Self::DataType(DataType::Boolean),
        Self::DataType(DataType::I1),
        Self::DataType(DataType::I2),
        Self::DataType(DataType::I4),
        Self::DataType(DataType::I8),
        Self::DataType(DataType::I16),
        Self::DataType(DataType::I32),
        Self::DataType(DataType::I64),
        Self::DataType(DataType::U1),
        Self::DataType(DataType::U2),
        Self::DataType(DataType::U4),
        Self::DataType(DataType::U8),
        Self::DataType(DataType::U16),
        Self::DataType(DataType::U32),
        Self::DataType(DataType::U64),
        Self::DataType(DataType::F4E2M1FN),
        Self::DataType(DataType::F6E2M3FN),
        Self::DataType(DataType::F6E3M2FN),
        Self::DataType(DataType::F8E3M4),
        Self::DataType(DataType::F8E4M3),
        Self::DataType(DataType::F8E4M3FN),
        Self::DataType(DataType::F8E4M3FNUZ),
        Self::DataType(DataType::F8E4M3B11FNUZ),
        Self::DataType(DataType::F8E5M2),
        Self::DataType(DataType::F8E5M2FNUZ),
        Self::DataType(DataType::F8E5M3FNU),
        Self::DataType(DataType::F8E8M0FNU),
        Self::DataType(DataType::BF16),
        Self::DataType(DataType::F16),
        Self::DataType(DataType::F32),
        Self::DataType(DataType::F64),
        Self::DataType(DataType::C64),
        Self::DataType(DataType::C128),
        Self::FloatingPointDataType,
    ];

    /// Number of [`DataTypePromotionNode`] values.
    const COUNT: usize = Self::ALL.len();

    /// Returns the stable index of this [`DataTypePromotionNode`] in [`DataTypePromotionNode::ALL`].
    const fn index(self) -> usize {
        match self {
            Self::DataType(data_type) => data_type.index(),
            Self::FloatingPointDataType => DataType::COUNT,
        }
    }

    /// Returns a one-hot bit encoding that represents this [`DataTypePromotionNode`]. All bits of the returned `u64`
    /// are set to `0` except for the [`DataTypePromotionNode::index`]-th bit which is set to 1.
    const fn bitmask(self) -> u64 {
        1u64 << self.index()
    }
}

/// Transitive [`DataType`] promotion upper-bound bitmasks for each [`DataTypePromotionNode`]. The resulting array
/// contains one bitmask for each [`DataTypePromotionNode`] represented as a `u64`. The bits of that bitmask that are
/// set to `1` correspond to the [`DataTypePromotionNode`]s that that [`DataTypePromotionNode`] is can be promoted to.
static DATA_TYPE_PROMOTION_UPPER_BOUNDS_BITMASKS: [u64; DataTypePromotionNode::COUNT] = {
    let mut bitmasks = [0_u64; DataTypePromotionNode::COUNT];
    let mut index = 0;
    while index < DataTypePromotionNode::COUNT {
        let node = DataTypePromotionNode::ALL[index];
        bitmasks[index] = node.bitmask()
            | match node {
                DataTypePromotionNode::DataType(DataType::Token) | DataTypePromotionNode::DataType(DataType::Zero) => 0,
                DataTypePromotionNode::DataType(DataType::Boolean) => {
                    DataTypePromotionNode::DataType(DataType::U1).bitmask()
                }
                DataTypePromotionNode::DataType(DataType::I1) => {
                    DataTypePromotionNode::DataType(DataType::I2).bitmask()
                }
                DataTypePromotionNode::DataType(DataType::I2) => {
                    DataTypePromotionNode::DataType(DataType::I4).bitmask()
                }
                DataTypePromotionNode::DataType(DataType::I4) => {
                    DataTypePromotionNode::DataType(DataType::I8).bitmask()
                }
                DataTypePromotionNode::DataType(DataType::I8) => {
                    DataTypePromotionNode::DataType(DataType::I16).bitmask()
                }
                DataTypePromotionNode::DataType(DataType::I16) => {
                    DataTypePromotionNode::DataType(DataType::I32).bitmask()
                }
                DataTypePromotionNode::DataType(DataType::I32) => {
                    DataTypePromotionNode::DataType(DataType::I64).bitmask()
                }
                DataTypePromotionNode::DataType(DataType::I64) => {
                    DataTypePromotionNode::FloatingPointDataType.bitmask()
                }
                DataTypePromotionNode::DataType(DataType::U1) => {
                    DataTypePromotionNode::DataType(DataType::I2).bitmask()
                        | DataTypePromotionNode::DataType(DataType::U2).bitmask()
                }
                DataTypePromotionNode::DataType(DataType::U2) => {
                    DataTypePromotionNode::DataType(DataType::I4).bitmask()
                        | DataTypePromotionNode::DataType(DataType::U4).bitmask()
                }
                DataTypePromotionNode::DataType(DataType::U4) => {
                    DataTypePromotionNode::DataType(DataType::I8).bitmask()
                        | DataTypePromotionNode::DataType(DataType::U8).bitmask()
                }
                DataTypePromotionNode::DataType(DataType::U8) => {
                    DataTypePromotionNode::DataType(DataType::I16).bitmask()
                        | DataTypePromotionNode::DataType(DataType::U16).bitmask()
                }
                DataTypePromotionNode::DataType(DataType::U16) => {
                    DataTypePromotionNode::DataType(DataType::I32).bitmask()
                        | DataTypePromotionNode::DataType(DataType::U32).bitmask()
                }
                DataTypePromotionNode::DataType(DataType::U32) => {
                    DataTypePromotionNode::DataType(DataType::I64).bitmask()
                        | DataTypePromotionNode::DataType(DataType::U64).bitmask()
                }
                DataTypePromotionNode::DataType(DataType::U64) => {
                    DataTypePromotionNode::FloatingPointDataType.bitmask()
                }
                DataTypePromotionNode::DataType(DataType::F4E2M1FN) => 0,
                DataTypePromotionNode::DataType(DataType::F6E2M3FN) => 0,
                DataTypePromotionNode::DataType(DataType::F6E3M2FN) => 0,
                DataTypePromotionNode::DataType(DataType::F8E3M4) => 0,
                DataTypePromotionNode::DataType(DataType::F8E4M3) => 0,
                DataTypePromotionNode::DataType(DataType::F8E4M3FN) => 0,
                DataTypePromotionNode::DataType(DataType::F8E4M3FNUZ) => 0,
                DataTypePromotionNode::DataType(DataType::F8E4M3B11FNUZ) => 0,
                DataTypePromotionNode::DataType(DataType::F8E5M2) => 0,
                DataTypePromotionNode::DataType(DataType::F8E5M2FNUZ) => 0,
                DataTypePromotionNode::DataType(DataType::F8E5M3FNU) => 0,
                DataTypePromotionNode::DataType(DataType::F8E8M0FNU) => 0,
                DataTypePromotionNode::DataType(DataType::BF16) => {
                    DataTypePromotionNode::DataType(DataType::F32).bitmask()
                }
                DataTypePromotionNode::DataType(DataType::F16) => {
                    DataTypePromotionNode::DataType(DataType::F32).bitmask()
                }
                DataTypePromotionNode::DataType(DataType::F32) => {
                    DataTypePromotionNode::DataType(DataType::F64).bitmask()
                        | DataTypePromotionNode::DataType(DataType::C64).bitmask()
                }
                DataTypePromotionNode::DataType(DataType::F64) => {
                    DataTypePromotionNode::DataType(DataType::C128).bitmask()
                }
                DataTypePromotionNode::DataType(DataType::C64) => {
                    DataTypePromotionNode::DataType(DataType::C128).bitmask()
                }
                DataTypePromotionNode::DataType(DataType::C128) => 0,
                DataTypePromotionNode::FloatingPointDataType => {
                    DataTypePromotionNode::DataType(DataType::BF16).bitmask()
                        | DataTypePromotionNode::DataType(DataType::F16).bitmask()
                        | DataTypePromotionNode::DataType(DataType::C64).bitmask()
                }
            };
        index += 1;
    }

    // Compute the transitive closure by allowing each node to act as an intermediate promotion step.
    let mut pivot_index = 0;
    while pivot_index < DataTypePromotionNode::COUNT {
        let pivot_bitmask = bitmasks[pivot_index];
        let pivot_bit = 1_u64 << pivot_index;
        let mut lhs_index = 0;
        while lhs_index < DataTypePromotionNode::COUNT {
            if bitmasks[lhs_index] & pivot_bit != 0 {
                bitmasks[lhs_index] |= pivot_bitmask;
            }
            lhs_index += 1;
        }
        pivot_index += 1;
    }
    bitmasks
};

/// Least-upper-bound lookup table for concrete [`DataType`] promotion pairs.
/// `DATA_TYPE_PROMOTION_LEAST_UPPER_BOUNDS[x][y]` stores the unique promoted [`DataType`] for the ordered pair
/// `(x, y)`. An entry is `None` when the two types have no automatic promotion path or when the promotion lattice
/// would yield an ambiguous result.
static DATA_TYPE_PROMOTION_LEAST_UPPER_BOUNDS: [[Option<DataType>; DataType::COUNT]; DataType::COUNT] = {
    let mut least_upper_bounds = [[None; DataType::COUNT]; DataType::COUNT];
    let mut lhs_index = 0;
    while lhs_index < DataType::COUNT {
        let lhs = DataTypePromotionNode::ALL[lhs_index];
        let lhs_upper_bounds_bitmask = DATA_TYPE_PROMOTION_UPPER_BOUNDS_BITMASKS[lhs.index()];
        let mut rhs_index = lhs_index;
        while rhs_index < DataType::COUNT {
            let rhs = DataTypePromotionNode::ALL[rhs_index];
            let rhs_upper_bounds_bitmask = DATA_TYPE_PROMOTION_UPPER_BOUNDS_BITMASKS[rhs.index()];
            let common_upper_bounds = lhs_upper_bounds_bitmask & rhs_upper_bounds_bitmask;
            let mut least_upper_bound = None;
            let mut candidate_index = 0;
            while candidate_index < DataTypePromotionNode::COUNT {
                let candidate_bit = 1_u64 << candidate_index;
                let candidate_upper_bounds_bitmask = DATA_TYPE_PROMOTION_UPPER_BOUNDS_BITMASKS[candidate_index];
                if common_upper_bounds & candidate_bit != 0
                    && candidate_upper_bounds_bitmask & common_upper_bounds == common_upper_bounds
                {
                    let candidate = match DataTypePromotionNode::ALL[candidate_index] {
                        DataTypePromotionNode::DataType(data_type) => data_type,
                        DataTypePromotionNode::FloatingPointDataType => DataType::F64,
                    };
                    match least_upper_bound {
                        None => least_upper_bound = Some(candidate),
                        Some(existing) if existing.index() == candidate.index() => {}
                        Some(_) => {
                            least_upper_bound = None;
                            break;
                        }
                    }
                }
                candidate_index += 1;
            }
            least_upper_bounds[lhs_index][rhs_index] = least_upper_bound;
            least_upper_bounds[rhs_index][lhs_index] = least_upper_bound;
            rhs_index += 1;
        }
        lhs_index += 1;
    }
    least_upper_bounds
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_data_type_classification() {
        let signed =
            [DataType::I1, DataType::I2, DataType::I4, DataType::I8, DataType::I16, DataType::I32, DataType::I64];
        let unsigned =
            [DataType::U1, DataType::U2, DataType::U4, DataType::U8, DataType::U16, DataType::U32, DataType::U64];
        let floating_point = [
            DataType::F4E2M1FN,
            DataType::F6E2M3FN,
            DataType::F6E3M2FN,
            DataType::F8E3M4,
            DataType::F8E4M3,
            DataType::F8E4M3FN,
            DataType::F8E4M3FNUZ,
            DataType::F8E4M3B11FNUZ,
            DataType::F8E5M2,
            DataType::F8E5M2FNUZ,
            DataType::F8E5M3FNU,
            DataType::F8E8M0FNU,
            DataType::BF16,
            DataType::F16,
            DataType::F32,
            DataType::F64,
        ];
        let complex = [DataType::C64, DataType::C128];
        for data_type in DataType::ALL {
            assert_eq!(data_type.is_token(), data_type == DataType::Token);
            assert_eq!(data_type.is_zero(), data_type == DataType::Zero);
            assert_eq!(data_type.is_boolean(), data_type == DataType::Boolean);
            assert_eq!(data_type.is_signed(), signed.contains(&data_type));
            assert_eq!(data_type.is_unsigned(), unsigned.contains(&data_type));
            assert_eq!(data_type.is_integer(), signed.contains(&data_type) || unsigned.contains(&data_type));
            assert_eq!(data_type.is_floating_point(), floating_point.contains(&data_type));
            assert_eq!(
                data_type.is_real(),
                signed.contains(&data_type) || unsigned.contains(&data_type) || floating_point.contains(&data_type),
            );
            assert_eq!(data_type.is_complex(), complex.contains(&data_type));
            assert_eq!(
                data_type.is_numeric(),
                signed.contains(&data_type)
                    || unsigned.contains(&data_type)
                    || floating_point.contains(&data_type)
                    || complex.contains(&data_type),
            );
        }
    }

    #[test]
    fn test_data_type_bit_width() {
        let cases = [
            (DataType::Token, 0),
            (DataType::Zero, 0),
            (DataType::Boolean, 8),
            (DataType::I1, 1),
            (DataType::I2, 2),
            (DataType::I4, 4),
            (DataType::I8, 8),
            (DataType::I16, 16),
            (DataType::I32, 32),
            (DataType::I64, 64),
            (DataType::U1, 1),
            (DataType::U2, 2),
            (DataType::U4, 4),
            (DataType::U8, 8),
            (DataType::U16, 16),
            (DataType::U32, 32),
            (DataType::U64, 64),
            (DataType::F4E2M1FN, 4),
            (DataType::F6E2M3FN, 6),
            (DataType::F6E3M2FN, 6),
            (DataType::F8E3M4, 8),
            (DataType::F8E4M3, 8),
            (DataType::F8E4M3FN, 8),
            (DataType::F8E4M3FNUZ, 8),
            (DataType::F8E4M3B11FNUZ, 8),
            (DataType::F8E5M2, 8),
            (DataType::F8E5M2FNUZ, 8),
            (DataType::F8E5M3FNU, 8),
            (DataType::F8E8M0FNU, 8),
            (DataType::BF16, 16),
            (DataType::F16, 16),
            (DataType::F32, 32),
            (DataType::F64, 64),
            (DataType::C64, 64),
            (DataType::C128, 128),
        ];
        assert_eq!(cases.len(), DataType::ALL.len());
        for (data_type, bit_width) in cases {
            assert_eq!(data_type.bit_width(), bit_width, "{data_type}");
        }
    }

    #[test]
    fn test_data_type_promoted() {
        assert_eq!(DataType::promoted(&[DataType::Zero]), Ok(DataType::Zero));
        assert_eq!(DataType::promoted(&[DataType::Zero, DataType::Zero]), Ok(DataType::Zero));
        assert_eq!(DataType::promoted(&[DataType::Boolean]), Ok(DataType::Boolean));
        assert_eq!(DataType::promoted(&[DataType::I2]), Ok(DataType::I2));
        assert_eq!(DataType::promoted(&[DataType::F8E3M4]), Ok(DataType::F8E3M4));
        assert_eq!(DataType::promoted(&[DataType::C128]), Ok(DataType::C128));
        assert_eq!(
            DataType::promoted(&[DataType::Boolean, DataType::Boolean, DataType::Boolean]),
            Ok(DataType::Boolean),
        );
        assert_eq!(DataType::promoted(&[DataType::F8E3M4, DataType::F8E3M4, DataType::F8E3M4]), Ok(DataType::F8E3M4));
        assert_eq!(DataType::promoted(&[DataType::U16, DataType::U16, DataType::U16]), Ok(DataType::U16));
        assert_eq!(DataType::promoted(&[DataType::Boolean, DataType::U1]), Ok(DataType::U1));
        assert_eq!(DataType::promoted(&[DataType::U1, DataType::Boolean]), Ok(DataType::U1));
        assert_eq!(DataType::promoted(&[DataType::Boolean, DataType::I1]), Ok(DataType::I2));
        assert_eq!(DataType::promoted(&[DataType::I1, DataType::Boolean]), Ok(DataType::I2));
        assert_eq!(DataType::promoted(&[DataType::Boolean, DataType::C64]), Ok(DataType::C64));
        assert_eq!(DataType::promoted(&[DataType::I2, DataType::U2]), Ok(DataType::I4));
        assert_eq!(DataType::promoted(&[DataType::U2, DataType::I2]), Ok(DataType::I4));
        assert_eq!(DataType::promoted(&[DataType::I4, DataType::U4]), Ok(DataType::I8));
        assert_eq!(DataType::promoted(&[DataType::U4, DataType::I4]), Ok(DataType::I8));
        assert_eq!(DataType::promoted(&[DataType::U8, DataType::I8]), Ok(DataType::I16));
        assert_eq!(DataType::promoted(&[DataType::I8, DataType::U8]), Ok(DataType::I16));
        assert_eq!(DataType::promoted(&[DataType::U16, DataType::I16]), Ok(DataType::I32));
        assert_eq!(DataType::promoted(&[DataType::I16, DataType::U16]), Ok(DataType::I32));
        assert_eq!(DataType::promoted(&[DataType::U32, DataType::I32]), Ok(DataType::I64));
        assert_eq!(DataType::promoted(&[DataType::I32, DataType::U32]), Ok(DataType::I64));
        assert_eq!(DataType::promoted(&[DataType::U64, DataType::I64]), Ok(DataType::F64));
        assert_eq!(DataType::promoted(&[DataType::I64, DataType::U64]), Ok(DataType::F64));
        assert_eq!(DataType::promoted(&[DataType::F16, DataType::BF16]), Ok(DataType::F32));
        assert_eq!(DataType::promoted(&[DataType::BF16, DataType::F16]), Ok(DataType::F32));
        assert_eq!(DataType::promoted(&[DataType::Boolean, DataType::U1, DataType::I1]), Ok(DataType::I2));
        assert_eq!(DataType::promoted(&[DataType::I1, DataType::Boolean, DataType::U1]), Ok(DataType::I2));
        assert_eq!(DataType::promoted(&[DataType::U1, DataType::I1, DataType::Boolean]), Ok(DataType::I2));
        assert_eq!(DataType::promoted(&[DataType::Boolean, DataType::U16, DataType::C64]), Ok(DataType::C64));
        assert_eq!(DataType::promoted(&[DataType::C64, DataType::Boolean, DataType::U16]), Ok(DataType::C64));
        assert_eq!(DataType::promoted(&[DataType::U16, DataType::C64, DataType::Boolean]), Ok(DataType::C64));
        assert_eq!(DataType::promoted(&[DataType::Boolean, DataType::U16, DataType::F32]), Ok(DataType::F32));
        assert_eq!(DataType::promoted(&[DataType::F32, DataType::Boolean, DataType::U16]), Ok(DataType::F32));
        assert_eq!(DataType::promoted(&[DataType::U16, DataType::F32, DataType::Boolean]), Ok(DataType::F32));
        assert_eq!(DataType::promoted(&[DataType::F32, DataType::I8, DataType::BF16]), Ok(DataType::F32));
        assert_eq!(DataType::promoted(&[DataType::BF16, DataType::F32, DataType::I8]), Ok(DataType::F32));
        assert_eq!(DataType::promoted(&[DataType::I8, DataType::BF16, DataType::F32]), Ok(DataType::F32));
        assert_eq!(DataType::promoted(&[DataType::F16, DataType::BF16, DataType::F64]), Ok(DataType::F64));
        assert_eq!(DataType::promoted(&[DataType::F64, DataType::F16, DataType::BF16]), Ok(DataType::F64));
        assert_eq!(DataType::promoted(&[DataType::BF16, DataType::F64, DataType::F16]), Ok(DataType::F64));
        assert!(matches!(DataType::promoted(&[]), Err(DataTypeError::EmptyPromotionInput { .. }),));
        assert!(matches!(
            DataType::promoted(&[DataType::Zero, DataType::Boolean]),
            Err(DataTypeError::InvalidPromotion { message, .. })
                if message == "cannot promote types `zero` and `bool` to a common type",
        ));
        assert!(matches!(
            DataType::promoted(&[DataType::F8E3M4, DataType::F32]),
            Err(DataTypeError::InvalidPromotion { message, .. })
                if message == "cannot promote types `f8e3m4` and `f32` to a common type",
        ));
        assert!(matches!(
            DataType::promoted(&[DataType::F32, DataType::F8E3M4]),
            Err(DataTypeError::InvalidPromotion { message, .. })
                if message == "cannot promote types `f32` and `f8e3m4` to a common type",
        ));
        assert!(matches!(
            DataType::promoted(&[DataType::U4, DataType::F8E3M4]),
            Err(DataTypeError::InvalidPromotion { message, .. })
                if message == "cannot promote types `u4` and `f8e3m4` to a common type",
        ));
        assert!(matches!(
            DataType::promoted(&[DataType::Boolean, DataType::U1, DataType::F8E3M4]),
            Err(DataTypeError::InvalidPromotion { message, .. })
                if message == "cannot promote types `u1` and `f8e3m4` to a common type",
        ));
        assert!(matches!(
            DataType::promoted(&[DataType::F8E3M4, DataType::F8E8M0FNU]),
            Err(DataTypeError::InvalidPromotion { message, .. })
                if message == "cannot promote types `f8e3m4` and `f8e8m0fnu` to a common type",
        ));
        assert!(matches!(
            DataType::promoted(&[DataType::F8E8M0FNU, DataType::F8E3M4]),
            Err(DataTypeError::InvalidPromotion { message, .. })
                if message == "cannot promote types `f8e8m0fnu` and `f8e3m4` to a common type",
        ));
        assert!(matches!(
            DataType::promoted(&[DataType::F4E2M1FN, DataType::F8E3M4]),
            Err(DataTypeError::InvalidPromotion { message, .. })
                if message == "cannot promote types `f4e2m1fn` and `f8e3m4` to a common type",
        ));
        assert_eq!(DataType::promoted(&[DataType::F6E2M3FN, DataType::F6E2M3FN]), Ok(DataType::F6E2M3FN));
        assert!(matches!(
            DataType::promoted(&[DataType::F6E2M3FN, DataType::F32]),
            Err(DataTypeError::InvalidPromotion { message, .. })
                if message == "cannot promote types `f6e2m3fn` and `f32` to a common type",
        ));
        assert_eq!(DataType::promoted(&[DataType::F6E3M2FN]), Ok(DataType::F6E3M2FN));
        assert!(matches!(
            DataType::promoted(&[DataType::F6E3M2FN, DataType::F6E2M3FN]),
            Err(DataTypeError::InvalidPromotion { message, .. })
                if message == "cannot promote types `f6e3m2fn` and `f6e2m3fn` to a common type",
        ));
    }

    #[test]
    fn test_data_type_promote_to() {
        assert_eq!(DataType::Zero.promote_to(DataType::Zero), Ok(DataType::Zero));
        assert_eq!(DataType::Boolean.promote_to(DataType::Boolean), Ok(DataType::Boolean));
        assert_eq!(DataType::Boolean.promote_to(DataType::U1), Ok(DataType::U1));
        assert_eq!(DataType::I1.promote_to(DataType::I2), Ok(DataType::I2));
        assert_eq!(DataType::I2.promote_to(DataType::I4), Ok(DataType::I4));
        assert_eq!(DataType::U1.promote_to(DataType::I2), Ok(DataType::I2));
        assert_eq!(DataType::U1.promote_to(DataType::U2), Ok(DataType::U2));
        assert_eq!(DataType::U2.promote_to(DataType::I4), Ok(DataType::I4));
        assert_eq!(DataType::U4.promote_to(DataType::I8), Ok(DataType::I8));
        assert_eq!(DataType::I2.promote_to(DataType::F32), Ok(DataType::F32));
        assert_eq!(DataType::U8.promote_to(DataType::I16), Ok(DataType::I16));
        assert_eq!(DataType::BF16.promote_to(DataType::F32), Ok(DataType::F32));
        assert_eq!(DataType::F64.promote_to(DataType::C128), Ok(DataType::C128));
        assert!(matches!(
            DataType::Zero.promote_to(DataType::Boolean),
            Err(DataTypeError::InvalidPromotion { message, .. })
                if message == "cannot promote type `zero` to type `bool`",
        ));
        assert!(matches!(
            DataType::Boolean.promote_to(DataType::Zero),
            Err(DataTypeError::InvalidPromotion { message, .. })
                if message == "cannot promote type `bool` to type `zero`",
        ));
        assert!(matches!(
            DataType::Boolean.promote_to(DataType::I1),
            Err(DataTypeError::InvalidPromotion { message, .. })
                if message == "cannot promote type `bool` to type `i1`",
        ));
        assert!(matches!(
            DataType::U4.promote_to(DataType::I4),
            Err(DataTypeError::InvalidPromotion { message, .. })
                if message == "cannot promote type `u4` to type `i4`",
        ));
        assert!(matches!(
            DataType::I16.promote_to(DataType::Boolean),
            Err(DataTypeError::InvalidPromotion { message, .. })
                if message == "cannot promote type `i16` to type `bool`",
        ));
        assert!(matches!(
            DataType::F8E5M2FNUZ.promote_to(DataType::BF16),
            Err(DataTypeError::InvalidPromotion { message, .. })
                if message == "cannot promote type `f8e5m2fnuz` to type `bf16`",
        ));
        assert!(matches!(
            DataType::F8E3M4.promote_to(DataType::F4E2M1FN),
            Err(DataTypeError::InvalidPromotion { message, .. })
                if message == "cannot promote type `f8e3m4` to type `f4e2m1fn`",
        ));
        assert!(matches!(
            DataType::F6E2M3FN.promote_to(DataType::F16),
            Err(DataTypeError::InvalidPromotion { message, .. })
                if message == "cannot promote type `f6e2m3fn` to type `f16`",
        ));
        assert_eq!(DataType::F6E3M2FN.promote_to(DataType::F6E3M2FN), Ok(DataType::F6E3M2FN));
        assert!(matches!(
            DataType::F6E3M2FN.promote_to(DataType::F6E2M3FN),
            Err(DataTypeError::InvalidPromotion { message, .. })
                if message == "cannot promote type `f6e3m2fn` to type `f6e2m3fn`",
        ));
        assert!(matches!(
            DataType::F8E3M4.promote_to(DataType::F8E4M3FN),
            Err(DataTypeError::InvalidPromotion { message, .. })
                if message == "cannot promote type `f8e3m4` to type `f8e4m3fn`",
        ));
        assert!(matches!(
            DataType::F64.promote_to(DataType::C64),
            Err(DataTypeError::InvalidPromotion { message, .. })
                if message == "cannot promote type `f64` to type `c64`",
        ));
    }

    #[test]
    fn test_data_type_promotable_to() {
        assert!(DataType::Zero.is_promotable_to(DataType::Zero));
        assert!(!DataType::Zero.is_promotable_to(DataType::Boolean));
        assert!(!DataType::Boolean.is_promotable_to(DataType::Zero));
        assert!(DataType::Boolean.is_promotable_to(DataType::U1));
        assert!(DataType::Boolean.is_promotable_to(DataType::BF16));
        assert!(DataType::Boolean.is_promotable_to(DataType::C128));
        assert!(DataType::I1.is_promotable_to(DataType::I2));
        assert!(DataType::I2.is_promotable_to(DataType::I4));
        assert!(DataType::I2.is_promotable_to(DataType::F32));
        assert!(DataType::U1.is_promotable_to(DataType::I2));
        assert!(DataType::U1.is_promotable_to(DataType::U2));
        assert!(DataType::U2.is_promotable_to(DataType::I4));
        assert!(DataType::U4.is_promotable_to(DataType::I8));
        assert!(DataType::U8.is_promotable_to(DataType::I16));
        assert!(DataType::U16.is_promotable_to(DataType::I32));
        assert!(DataType::F4E2M1FN.is_promotable_to(DataType::F4E2M1FN));
        assert!(DataType::F6E2M3FN.is_promotable_to(DataType::F6E2M3FN));
        assert!(DataType::F6E3M2FN.is_promotable_to(DataType::F6E3M2FN));
        assert!(DataType::F16.is_promotable_to(DataType::F32));
        assert!(DataType::F32.is_promotable_to(DataType::C64));
        assert!(!DataType::Boolean.is_promotable_to(DataType::I1));
        assert!(!DataType::U8.is_promotable_to(DataType::I8));
        assert!(!DataType::U4.is_promotable_to(DataType::I4));
        assert!(!DataType::U4.is_promotable_to(DataType::F8E3M4));
        assert!(!DataType::I64.is_promotable_to(DataType::F8E3M4));
        assert!(!DataType::F4E2M1FN.is_promotable_to(DataType::BF16));
        assert!(!DataType::F6E2M3FN.is_promotable_to(DataType::BF16));
        assert!(!DataType::F6E3M2FN.is_promotable_to(DataType::F6E2M3FN));
        assert!(!DataType::F8E3M4.is_promotable_to(DataType::F8E4M3FN));
        assert!(!DataType::F8E4M3B11FNUZ.is_promotable_to(DataType::BF16));
    }

    #[test]
    fn test_data_type_element_as_f64() {
        assert_eq!(DataType::Boolean.element_as_f64(&[0]), Some(0.0));
        assert_eq!(DataType::Boolean.element_as_f64(&[1]), Some(1.0));
        assert_eq!(DataType::I4.element_as_f64(&[0b1000]), Some(-8.0));
        assert_eq!(DataType::U4.element_as_f64(&[0b1111]), Some(15.0));
        assert_eq!(DataType::I64.element_as_f64(&i64::MIN.to_le_bytes()), Some(i64::MIN as f64));
        assert_eq!(DataType::U64.element_as_f64(&u64::MAX.to_le_bytes()), Some(u64::MAX as f64));
        assert_eq!(DataType::BF16.element_as_f64(&bf16::from_f64(1.5).to_bits().to_le_bytes()), Some(1.5));
        assert_eq!(DataType::F16.element_as_f64(&f16::from_f64(-1.5).to_bits().to_le_bytes()), Some(-1.5));
        assert_eq!(DataType::F32.element_as_f64(&1.5f32.to_le_bytes()), Some(1.5));
        assert_eq!(DataType::F64.element_as_f64(&(-0.0f64).to_le_bytes()).unwrap().to_bits(), (-0.0f64).to_bits());
        assert!(DataType::F64.element_as_f64(&f64::NAN.to_le_bytes()).unwrap().is_nan());
        for data_type in [DataType::C64, DataType::C128, DataType::Token, DataType::Zero] {
            assert_eq!(data_type.element_as_f64(&[]), None);
        }
    }

    #[test]
    fn test_data_type_element_order_key_integers() {
        // Encode each scalar through the canonical codec and assert strict ordering across signed and unsigned ranges.
        macro_rules! check_order {
            ($element:ty, $values:expr) => {{
                let data_type = <$element>::data_type();
                let keys = $values.map(|value: $element| {
                    let mut bytes = vec![0; data_type.bit_width().div_ceil(8)];
                    value.encode(&mut bytes);
                    let key = data_type.element_order_key(&bytes, false).unwrap();
                    assert_eq!(data_type.element_order_key(&bytes, true), Some(key));
                    key
                });
                assert!(keys.windows(2).all(|pair| pair[0] < pair[1]));
            }};
        }
        check_order!(bool, [false, true]);
        check_order!(i1, [i1::MIN, i1::MAX]);
        check_order!(i2, [i2::MIN, i2::new(-1).unwrap(), i2::new(0).unwrap(), i2::MAX]);
        check_order!(i4, [i4::MIN, i4::new(-1).unwrap(), i4::new(0).unwrap(), i4::MAX]);
        check_order!(i8, [i8::MIN, -1, 0, i8::MAX]);
        check_order!(i16, [i16::MIN, -1, 0, i16::MAX]);
        check_order!(i32, [i32::MIN, -1, 0, i32::MAX]);
        check_order!(i64, [i64::MIN, -1, 0, (1i64 << 53), (1i64 << 53) + 1, i64::MAX]);
        check_order!(u1, [u1::MIN, u1::MAX]);
        check_order!(u2, [u2::MIN, u2::MAX]);
        check_order!(u4, [u4::MIN, u4::MAX]);
        check_order!(u8, [0, u8::MAX]);
        check_order!(u16, [0, u16::MAX]);
        check_order!(u32, [0, u32::MAX]);
        check_order!(u64, [0, (1u64 << 53), (1u64 << 53) + 1, u64::MAX - 1, u64::MAX]);
        // These adjacent integers collide when converted to f64 but must retain distinct order keys.
        assert_eq!((1u64 << 53) as f64, ((1u64 << 53) + 1) as f64);
        for data_type in [DataType::C64, DataType::C128, DataType::Token, DataType::Zero] {
            assert_eq!(data_type.element_order_key(&[], false), None);
            assert_eq!(data_type.element_order_key(&[], true), None);
        }
    }

    #[test]
    fn test_data_type_element_order_key_floating_point() {
        // Exhaust each small format and compare its encoded-element keys with Rust's total-order comparator.
        macro_rules! check_format {
            ($element:ty, $count:expr) => {{
                let data_type = <$element>::data_type();
                let mut elements = (0..$count)
                    .map(|bits| {
                        let encoding = (bits as u64).to_le_bytes();
                        let bytes = &encoding[..data_type.bit_width().div_ceil(8)];
                        let value = <$element>::decode(bytes).to_f64();
                        assert_eq!(data_type.element_as_f64(bytes).unwrap().to_bits(), value.to_bits());
                        let canonical_key = data_type.element_order_key(bytes, true).unwrap();
                        if value.is_nan() {
                            assert_eq!(canonical_key, DataType::floating_point_element_order_key(f64::NAN, true));
                        } else if value == 0.0 {
                            assert_eq!(canonical_key, DataType::floating_point_element_order_key(0.0, true));
                        } else {
                            assert_eq!(canonical_key, data_type.element_order_key(bytes, false).unwrap());
                        }
                        (value, data_type.element_order_key(bytes, false).unwrap())
                    })
                    .collect::<Vec<_>>();
                elements.sort_by(|left, right| left.0.total_cmp(&right.0));
                for pair in elements.windows(2) {
                    assert_eq!(pair[0].1.cmp(&pair[1].1), pair[0].0.total_cmp(&pair[1].0));
                }
            }};
        }
        check_format!(f4e2m1fn, 16u16);
        check_format!(f6e2m3fn, 64u16);
        check_format!(f6e3m2fn, 64u16);
        check_format!(f8e3m4, 256u16);
        check_format!(f8e4m3, 256u16);
        check_format!(f8e4m3fn, 256u16);
        check_format!(f8e4m3fnuz, 256u16);
        check_format!(f8e4m3b11fnuz, 256u16);
        check_format!(f8e5m2, 256u16);
        check_format!(f8e5m2fnuz, 256u16);
        check_format!(f8e5m3fnu, 256u16);
        check_format!(f8e8m0fnu, 256u16);
        check_format!(bf16, 65536u32);
        check_format!(f16, 65536u32);
        for value in [f64::NEG_INFINITY, -1.0, -0.0, 0.0, 1.0, f64::INFINITY, f64::NAN] {
            for canonicalize in [false, true] {
                assert_eq!(
                    DataType::F32.element_order_key(&(value as f32).to_le_bytes(), canonicalize),
                    Some(DataType::floating_point_element_order_key(value, canonicalize)),
                );
                assert_eq!(
                    DataType::F64.element_order_key(&value.to_le_bytes(), canonicalize),
                    Some(DataType::floating_point_element_order_key(value, canonicalize)),
                );
            }
        }
    }

    #[test]
    fn test_data_type_floating_point_element_order_key() {
        // Include both NaN signs, signaling/quiet NaNs, and distinct payloads in their specified total order.
        let values = [
            f64::from_bits(0xfff8_0000_0000_0002),
            f64::from_bits(0xfff8_0000_0000_0001),
            f64::from_bits(0xfff0_0000_0000_0001),
            f64::NEG_INFINITY,
            -f64::MAX,
            -1.0,
            -f64::MIN_POSITIVE,
            -f64::from_bits(1),
            -0.0,
            0.0,
            f64::from_bits(1),
            f64::MIN_POSITIVE,
            1.0,
            f64::MAX,
            f64::INFINITY,
            f64::from_bits(0x7ff0_0000_0000_0001),
            f64::from_bits(0x7ff8_0000_0000_0001),
            f64::from_bits(0x7ff8_0000_0000_0002),
        ];
        for pair in values.windows(2) {
            assert!(
                DataType::floating_point_element_order_key(pair[0], false)
                    < DataType::floating_point_element_order_key(pair[1], false)
            );
        }
        let zero_key = DataType::floating_point_element_order_key(0.0, true);
        let nan_key = DataType::floating_point_element_order_key(f64::NAN, true);
        assert!(nan_key > DataType::floating_point_element_order_key(f64::INFINITY, true));
        for value in values {
            let key = DataType::floating_point_element_order_key(value, true);
            if value.is_nan() {
                assert_eq!(key, nan_key);
            } else if value == 0.0 {
                assert_eq!(key, zero_key);
            } else {
                assert_eq!(key, DataType::floating_point_element_order_key(value, false));
            }
        }
    }

    #[test]
    fn test_data_type_is_convertible_to_and_is_refined_by() {
        assert!(DataType::F16.is_convertible_to(&DataType::F32));
        assert!(!DataType::F32.is_convertible_to(&DataType::F16));
        assert!(DataType::F32.is_convertible_to(&DataType::F32));
        assert!(DataType::F32.is_refined_by(&DataType::F32));
        assert!(!DataType::F16.is_refined_by(&DataType::F32));
        assert!(!DataType::F32.is_refined_by(&DataType::F16));
    }

    #[test]
    fn test_data_type_referent() {
        assert_eq!(DataType::Token.referent(), None);
        assert_eq!(DataType::F32.referent(), None);
        assert!(!DataType::Token.is_reference());
        assert!(!DataType::F32.is_reference());
    }

    #[test]
    fn test_data_type_as_referent() {
        assert_eq!(DataType::Token.as_referent(), None);
        assert_eq!(DataType::F32.as_referent(), None);
    }

    #[test]
    fn test_data_type_to_string() {
        assert_eq!(DataType::Token.to_string(), "token");
        assert_eq!(DataType::Zero.to_string(), "zero");
        assert_eq!(DataType::Boolean.to_string(), "bool");
        assert_eq!(DataType::U4.to_string(), "u4");
        assert_eq!(DataType::I64.to_string(), "i64");
        assert_eq!(DataType::F8E3M4.to_string(), "f8e3m4");
        assert_eq!(DataType::F8E4M3FNUZ.to_string(), "f8e4m3fnuz");
        assert_eq!(DataType::F6E3M2FN.to_string(), "f6e3m2fn");
        assert_eq!(DataType::F6E2M3FN.to_string(), "f6e2m3fn");
        assert_eq!(DataType::BF16.to_string(), "bf16");
        assert_eq!(DataType::F64.to_string(), "f64");
        assert_eq!(DataType::C128.to_string(), "c128");
    }

    #[test]
    fn test_data_type_serialization() {
        for (data_type, json) in [
            (DataType::Token, r#""Token""#),
            (DataType::Boolean, r#""Boolean""#),
            (DataType::U4, r#""U4""#),
            (DataType::BF16, r#""BF16""#),
            (DataType::F32, r#""F32""#),
            (DataType::C128, r#""C128""#),
        ] {
            let encoded = serde_json::to_string(&data_type).unwrap();
            assert_eq!(encoded, json);
            assert_eq!(serde_json::from_str::<DataType>(&encoded).unwrap(), data_type);
        }
    }
}
