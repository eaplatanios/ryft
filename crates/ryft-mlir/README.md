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

`ryft-mlir` lets you build, inspect, and transform [MLIR](https://mlir.llvm.org/docs/LangRef/) programs from Rust.
You can start with a program written as text or construct it one operation at a time. Either way, you can ask the same
questions about its operations, their inputs, and the types of their results.

## Example

A signal processor squares three samples at a time. Before compiling it, check that the multiplication produces three
32-bit floats. You can check this without choosing a device or providing any sample values.

The only dependency is [`ryft`](../ryft). Its default `xla` feature exposes `ryft::mlir`. The first build may download
the [native library](../ryft-xla-sys/README.md#example), which includes MLIR and the StableHLO dialect.

```rust
use ryft::mlir::{Context, DialectHandle, Error, Operation, WalkOrder, WalkResult};

fn main() -> Result<(), Error> {
    let context = Context::new();
    context.load_dialect(DialectHandle::func()?)?;
    context.load_dialect(DialectHandle::stable_hlo()?)?;
    let module = context.parse_module(
        r#"
        module {
          func.func @square(%samples: tensor<3xf32>) -> tensor<3xf32> {
            %squares = stablehlo.multiply %samples, %samples : tensor<3xf32>
            return %squares : tensor<3xf32>
          }
        }
        "#,
    )?;
    assert!(module.verify()?);

    let multiply = context.identifier("stablehlo.multiply");
    let mut product = None;
    module.as_operation()?.walk(WalkOrder::PreOrder, |op| {
        if op.name() == multiply {
            product = Some(op);
            return WalkResult::Interrupt;
        }
        WalkResult::Advance
    });

    let product = product.ok_or_else(|| Error::invalid_argument("missing multiplication"))?;
    assert_eq!(product.result_type(0)?, context.parse_type("tensor<3xf32>")?);
    Ok(())
}
```

`module.verify()?` checks that the program follows the rules of its operations. A valid program could still multiply
four samples at a time. The second assertion checks the specific property we care about. Result 0 of the multiplication
must have type `tensor<3xf32>`, a rank-1 array with three 32-bit floating-point elements.

## How Module Inspection Works

### Reading the Program

A [context](src/context.rs) owns the types, attributes, and identifiers used throughout a program. A _dialect_
defines a family of operations. Here [`func`](src/dialects/func) supplies functions and returns, and
[`stablehlo`](src/dialects/stable_hlo) supplies the [multiplication](https://openxla.org/stablehlo/spec#multiply).
Loading both dialects lets the parser recognize their syntax and the verifier check their rules.

`%samples` names the function argument. The multiplication reads that value twice and defines a new value, `%squares`.
For an input of `[-2, 0, 3]` the result would be `[4, 0, 9]`. The function returns a vector of three squares. Summing
them to get the energy would require another operation.

### Finding the Multiplication

A [module](src/modules.rs) contains a body block. The block in this example contains one function. That function has its
own region with one [block](src/blocks.rs), which holds two operations in order.

```text
`builtin.module`
└── body block
    └── `func.func @square`
        └── entry block with argument `%samples`
            ├── `%squares = stablehlo.multiply %samples, %samples`
            └── `func.return %squares`
```

`module.as_operation()?` gives the [walker](src/operations/operation.rs) a starting point. `WalkOrder::PreOrder` visits
a parent before its children. The callback advances past the module and function and stops at the first operation named
`stablehlo.multiply`. It would find the same operation if the text used `%0` in place of `%squares`.

The multiplication has one [result](src/values.rs), so `product.result_type(0)?` asks for the type of the whole vector.
The index counts results of the operation. All three samples belong to that one result.

Try changing every `3xf32` inside the module to `4xf32` while leaving the assertion alone. Verification still succeeds
because the function and its operations agree on the new type. The type comparison fails because the Rust program still
expects three samples.

### Who Owns the Operations?

The [parser](src/modules.rs) returns an owning `Module`. The `OperationRef` saved in `product` borrows the operation
inside that module. Copying the reference leaves the operation where it is. The module must stay alive while you inspect
the operation, and the context must outlive the module.

When constructing a program in Rust, a [typed constructor](src/dialects/stable_hlo/operations/arithmetic.rs) such as
`stable_hlo::multiply` returns a detached operation that you own. Appending it to a block transfers ownership and gives
you a reference to the inserted operation. You can then pass its result to the next operation.

Keep the walk read-only. The callback runs while the context is borrowed, and trying to mutate the context there can
panic. To transform the program, finish inspecting it, run a [pass manager](src/passes/pass_manager.rs), then verify the
module and look up the results again. A pass can replace or remove operations.

## Further Examples

- The [StableHLO matrix multiplication example](../ryft/examples/stable_hlo_matmul.rs) constructs a module using typed
  Rust functions, serializes it to MLIR bytecode, and uses [`ryft-pjrt`](../ryft-pjrt) to compile and run it on the CPU.
- The [pass manager tests](src/passes/pass_manager.rs) build a pipeline, enable verification, and run passes on a
  module. The [built-in passes](src/dialects/builtin/passes.rs) include common subexpression elimination and
  canonicalization.
- The [dialect registry examples](src/dialects/registry.rs) show how to make dialects available to a context before
  loading them. The [dialect modules](src/dialects/mod.rs) list the bindings, including [Shardy](src/dialects/shardy)
  for describing how to partition arrays.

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
