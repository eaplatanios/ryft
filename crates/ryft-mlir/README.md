<h1 align="center">
  <picture>
    <source
      media="(prefers-color-scheme: dark)"
      srcset="https://raw.githubusercontent.com/eaplatanios/ryft/a147b302390761c00361a12ea9e63c90e226791b/assets/logos/ryft-mlir-wordmark-dark.svg">
    <img
      src="https://raw.githubusercontent.com/eaplatanios/ryft/a147b302390761c00361a12ea9e63c90e226791b/assets/logos/ryft-mlir-wordmark.svg"
      alt="ryft-mlir" width="364">
  </picture>
</h1>

`ryft-mlir` lets you build, analyze, and transform programs in Rust using [MLIR](https://mlir.llvm.org/docs/LangRef/),
a compiler intermediate representation. You can combine typed operations from several _dialects_ in one program.
Each dialect supplies the vocabulary for a particular task, such as tensor arithmetic or GPU execution. They share
a representation of operations and the values that flow between them, so compiler passes can work across dialects.

## Example

Suppose you're writing a compiler for a signal processor. It needs a function that squares three samples at a time.
You know the shape and type of the samples. Can you build the function and check its result type before you have
any data?

The only dependency is [`ryft`](../ryft). Its default `xla` feature exposes `ryft::mlir`. The first build may download
the [native library](../ryft-xla-sys/README.md#example), which includes MLIR and the StableHLO dialect.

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

`samples` represents the argument of the function you're building. Passing it twice to `stable_hlo::multiply` squares
each sample. MLIR infers the result type from the inputs. The example checks that type, verifies the module, and runs
a simplification pass. Here is what `print!("{module}")` produces:

```mlir
module {
  func.func @main(%arg0: tensor<3xf32>) -> tensor<3xf32> {
    %0 = stablehlo.multiply %arg0, %arg0 : tensor<3xf32>
    return %0 : tensor<3xf32>
  }
}
```

The printer calls the argument `%arg0` and the product `%0`. Each is one value of type `tensor<3xf32>`, a vector of
three 32-bit floats. When a caller supplies `[-2, 0, 3]`, the function will return `[4, 0, 9]`. The
[PJRT example](../ryft-pjrt/README.md#example) runs this program.

## How an MLIR Program Works

### Where Operations Live and How They Exchange Values

You can read the program in two ways. **Containment** tells you which operations belong to the function.
**Data flow** tells you what the function computes.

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

An [operation](src/operations/operation.rs) can contain [regions](src/regions.rs), each made up of
[blocks](src/blocks.rs). A block has arguments and an ordered sequence of operations. Here the module's body block
contains one function. The function's entry block contains the multiplication and the return. A [value](src/values.rs)
comes from a block argument or an operation result. `block.argument(0)?` gives you `%arg0`. Both inputs of the
multiplication refer to that same value. `product.result(0)?` gives you the entire vector `%0`, which `func::r#return`
passes back to the caller. The index counts results of the operation.

### How Dialects Fit Together

The [`func` dialect](src/dialects/func) defines functions and returns. [StableHLO](src/dialects/stable_hlo) defines the
[elementwise multiplication](https://openxla.org/stablehlo/spec#multiply). Both dialects use the built-in tensor type,
so they can exchange a value directly.

The [`stable_hlo::multiply` constructor](src/dialects/stable_hlo/operations/arithmetic.rs) loads the dialect and uses
the generic `OperationBuilder` to request type inference. The typed operation exposes `lhs()` and `rhs()` through
`MultiplyOperation`. The common `Operation` interface lets a tool visit operations and read their inputs, results,
and attributes across dialects.

### Who Owns the Program?

The [`Context`](src/context.rs) owns shared objects such as types, attributes, and locations. `vector` is a reference
to a type in that context. `unknown_location()` lets us construct operations without a source file or line number.

`stable_hlo::multiply` creates a detached operation that you own. `append_operation` moves it into the block and returns
an `OperationRef` to the inserted operation. Copying that reference leaves the operation in place. `block.try_into()?`
moves the block into a region, `func::func` takes the region, and the [module](src/modules.rs) takes the function.
The context must outlive the module.

### Transforming the Program

A _pass_ analyzes or rewrites the program. The [pass manager](src/passes/pass_manager.rs) runs a sequence
of passes on an operation. Here `module.as_operation()?` gives it the entire module. We run one
[canonicalization pass](src/dialects/builtin/passes.rs), which can remove unused computations.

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

Ryft uses these interfaces at different stages of compilation. [`ryft-xla`](../ryft-xla/src/lowering) translates Ryft
programs into StableHLO. [`ryft-mosaic`](../ryft-mosaic/src/kernels/gpu/lowering/module.rs) uses passes to extract GPU
kernels into functions and prepare them for serialization.

## Further Examples

- [StableHLO matrix multiplication](../ryft/examples/stable_hlo_matmul.rs) builds a function with two arguments,
  serializes it with `module.as_operation()?.bytecode()`, and hands it to PJRT for compilation and execution.
- The [operation traversal tests](src/operations/operation.rs) show how to inspect a module in different orders.
  You can start with `context.parse_module` when you already have MLIR text. Keep `walk` callbacks read-only.
  Mutating the context during the walk can panic.
- The [pass manager tests](src/passes/pass_manager.rs) build a pipeline and enable verification between passes.
  The [dialect registry](src/dialects/registry.rs) lets you choose which [dialects](src/dialects/mod.rs) a
  context can load.

#### License

<sup>
Licensed under either <a href="../../LICENSE-APACHE">Apache License, Version 2.0</a>
or <a href="../../LICENSE-MIT">MIT license</a> at your option.
</sup>

<br>

<sub>
Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in this crate by you,
as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
</sub>
