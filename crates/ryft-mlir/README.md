<p align="center">
  <img
    src="https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-mlir-wordmark.svg"
    alt="ryft-mlir" width="364">
</p>

---

<p align="center">
  Rust APIs for Building and Transforming MLIR Programs
</p>

---

<p align="center">
  <a href="https://github.com/eaplatanios/ryft/actions/workflows/ci.yaml"><img
    src="https://github.com/eaplatanios/ryft/actions/workflows/ci.yaml/badge.svg?branch=main" alt="CI on main"></a>
  <a href="https://crates.io/crates/ryft-mlir"><img
    src="https://img.shields.io/crates/v/ryft-mlir.svg" alt="Crates.io"></a>
  <a href="https://docs.rs/ryft-mlir"><img
    src="https://docs.rs/ryft-mlir/badge.svg" alt="API Reference"></a>
  <a href="https://platanios.ai/ryft/"><img
    src="https://img.shields.io/badge/guide-platanios.ai%2Fryft-blue" alt="Guide"></a>
</p>

`ryft-mlir` lets you build, analyze, and transform programs in Rust using [MLIR](https://mlir.llvm.org/docs/LangRef/), a
compiler intermediate representation. In one program you can combine typed operations from several _dialects_. Each
dialect supplies the vocabulary for a particular task, such as tensor arithmetic or GPU execution. All dialects share a
representation of operations and the values that flow between them, so compiler passes can work across dialects.

For a step-by-step introduction, read [Low-Level Bindings][guide-low-level-bindings] in the [Ryft guide][guide].

## Example

Suppose you are writing a compiler for a signal processor. Each input is a sampled signal represented by a vector of
three 32-bit floats. You can build a function that squares each sample and check its result type before you know any of
the sample values.

The only dependency is [`ryft`][ryft]. Its default `xla` feature exposes `ryft::mlir`. The first build may download the
[native library][xla-sys-example], which includes MLIR and the StableHLO dialect.

```rust
use ryft::mlir::dialects::{builtin, func, stable_hlo};
use ryft::mlir::{Block, Context, Error, Operation, Size};

fn main() -> Result<(), Error> {
    let context = Context::new();
    let location = context.unknown_location();
    let vector = context.tensor_type(context.float32_type(), &[Size::Static(3)], None, location)?;

    let mut block = context.block(&[(vector, location)]);
    let samples = block.argument(0)?;
    let product = block.append_operation(stable_hlo::multiply(samples, samples, location)?)?;
    assert_eq!(product.result_type(0)?, vector);
    block.append_operation(func::r#return(&[product.result(0)?], location)?)?;

    let signature =
        func::FuncAttributes { arguments: vec![vector.into()], results: vec![vector.into()], ..Default::default() };
    let function = func::func("main", signature, block.try_into()?, location)?;
    let module = context.module(location)?;
    module.body()?.append_operation(function)?;
    assert!(module.verify()?);

    let mut passes = context.pass_manager()?;
    passes.add_pass(builtin::create_transforms_canonicalizer_pass()?);
    assert!(passes.run(&module.as_operation()?).is_success());
    print!("{module}");
    Ok(())
}
```

`samples` stands for the vector that a caller will supply. Passing it as both operands of `stable_hlo::multiply` records
a multiplication that squares each sample. MLIR infers the result type from the operands. The example checks that type,
verifies the module, runs a simplification pass, and prints the resulting program.

```mlir
module {
  func.func @main(%arg0: tensor<3xf32>) -> tensor<3xf32> {
    %0 = stablehlo.multiply %arg0, %arg0 : tensor<3xf32>
    return %0 : tensor<3xf32>
  }
}
```

The printer calls the argument `%arg0` and the product `%0`. Both have type `tensor<3xf32>`. The
[PJRT example][pjrt-example] compiles this program for the CPU, supplies `[-2, 0, 3]`, and checks that the function
returns `[4, 0, 9]`.

## How an MLIR Program Works

### Where Operations Live and How They Exchange Values

You can read the program in two ways. **Containment** tells you which operations belong to the function. **Data flow**
tells you what the function computes.

```text
Containment                                                Data Flow

`builtin.module`                                            `%arg0`
└── Body region and block                                 ┌────┴────┐
    └── `func.func @main`                                 ▼         ▼
        └── Body region                               `stablehlo.multiply`
            └── Entry block                                    │
                ├── `stablehlo.multiply`                       ▼ `%0`
                └── `func.return`                        `func.return`
```

An [operation][operations] can contain [regions][regions], each made up of [blocks][blocks]. A block has arguments and
an ordered sequence of operations. Here the module's body block contains one function. The function's entry block
contains the multiplication and the return.

Each [value][values] comes from a block argument or an operation result. Follow `%arg0` from `block.argument(0)?` to
both operands of the multiplication. The multiplication produces one result, so `product.result(0)?` gives you the
entire vector `%0`. The index selects a result of the operation, even when that result contains many elements.
`func::r#return` passes the vector back to the caller.

### How Dialects Fit Together

The [`func` dialect][func] defines functions and returns. [StableHLO][stablehlo] defines the
[elementwise multiplication](https://openxla.org/stablehlo/spec#multiply). Both dialects use the built-in tensor type,
so they can exchange a value directly.

The [`stable_hlo::multiply` constructor][stablehlo-arithmetic] loads the dialect and uses the generic `OperationBuilder`
to request type inference. The typed operation exposes `lhs()` and `rhs()` through `MultiplyOperation`. The common
`Operation` interface lets a tool visit operations and read their operands, results, and attributes across dialects.

### Who Owns the Program?

The [`Context`][context] owns shared objects such as types, attributes, and locations. `vector` is a reference to a type
in that context. `unknown_location()` lets us construct operations without a source file or line number.

`stable_hlo::multiply` creates a detached operation that you own. `append_operation` moves it into the block and returns
an `OperationRef` to the inserted operation. Copying that reference leaves the operation in place. `block.try_into()?`
moves the block into a region, `func::func` takes the region, and the [module][modules] takes the function. The context
must outlive the module.

### Transforming the Program

A _pass_ analyzes or rewrites the program. The [pass manager][pass-manager] runs a sequence of passes on an operation.
Here `module.as_operation()?` gives it the entire module. We run one [canonicalization pass][builtin-passes], which can
remove unused computations.

Try replacing `product.result(0)?` with `samples` in the call to `func::r#return`. The module still verifies because
both values have the declared result type. The function now returns its input unchanged.

```mlir
module {
  func.func @main(%arg0: tensor<3xf32>) -> tensor<3xf32> {
    return %arg0 : tensor<3xf32>
  }
}
```

The multiplication disappeared. Nothing uses its result, and it has no side effects. This is why you should look up
operations again after a pass that can replace or remove them.

[`ryft-xla`][xla-lowering] uses the same MLIR interfaces to translate traced Ryft programs into StableHLO.

## Further Examples

- The [`dot_general` tests][stablehlo-dot] build a batched matrix multiplication and inspect which dimensions identify
  the batch and which ones the operation contracts.
- The [operation traversal tests][operations] show how to inspect a module in different orders. You can start with
  `context.parse_module` when you already have MLIR text. Keep `walk` callbacks read-only. Mutating the context during
  the walk can panic.
- The [pass manager tests][pass-manager] build a pipeline and enable verification between passes.
  The [dialect registry][dialect-registry] lets you choose which [dialects][dialects] a context can load.

[blocks]: https://docs.rs/crate/ryft-mlir/latest/source/src/blocks.rs
[builtin-passes]: https://docs.rs/crate/ryft-mlir/latest/source/src/dialects/builtin/passes.rs
[context]: https://docs.rs/crate/ryft-mlir/latest/source/src/context.rs
[dialect-registry]: https://docs.rs/crate/ryft-mlir/latest/source/src/dialects/registry.rs
[dialects]: https://docs.rs/crate/ryft-mlir/latest/source/src/dialects/mod.rs
[func]: https://docs.rs/crate/ryft-mlir/latest/source/src/dialects/func/
[guide]: https://platanios.ai/ryft/
[guide-low-level-bindings]: https://platanios.ai/ryft/reference/low-level-bindings.html
[modules]: https://docs.rs/crate/ryft-mlir/latest/source/src/modules.rs
[operations]: https://docs.rs/crate/ryft-mlir/latest/source/src/operations/operation.rs
[pass-manager]: https://docs.rs/crate/ryft-mlir/latest/source/src/passes/pass_manager.rs
[pjrt-example]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-pjrt/README.md#example
[regions]: https://docs.rs/crate/ryft-mlir/latest/source/src/regions.rs
[ryft]: https://github.com/eaplatanios/ryft/blob/main/README.md
[stablehlo]: https://docs.rs/crate/ryft-mlir/latest/source/src/dialects/stable_hlo/
[stablehlo-arithmetic]: https://docs.rs/crate/ryft-mlir/latest/source/src/dialects/stable_hlo/operations/arithmetic.rs
[stablehlo-dot]: https://docs.rs/crate/ryft-mlir/latest/source/src/dialects/stable_hlo/operations/linear_algebra.rs
[values]: https://docs.rs/crate/ryft-mlir/latest/source/src/values.rs
[xla-lowering]: https://docs.rs/crate/ryft-xla/latest/source/src/lowering/
[xla-sys-example]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-xla-sys/README.md#example

#### License

<sup>
Licensed under either
<a href="https://github.com/eaplatanios/ryft/blob/main/LICENSE-APACHE">Apache License, Version 2.0</a> or
<a href="https://github.com/eaplatanios/ryft/blob/main/LICENSE-MIT">MIT license</a> at your option.
</sup>

<br>

<sub>
Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in this crate by you,
as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
</sub>
