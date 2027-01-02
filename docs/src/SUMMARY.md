# Summary

[Introduction](index.md)

# Getting Started

- [Installation](getting-started/installation.md)
- [Quickstart](getting-started/quickstart.md)
- [Training a Network on XOR](training/xor.md)
- [Ryft for JAX Users](getting-started/ryft-for-jax-users.md)

# Core Concepts

- [Parameter Structures](concepts/parameter-structures.md)
- [Backends and Contexts](concepts/backends-and-contexts.md)
- [Writing Backend-Independent Code](concepts/writing-backend-independent-code.md)
- [Errors and Operators](concepts/errors-and-operators.md)
- [Transforms and Programs](concepts/transforms-and-programs.md)
- [Arrays and Array IR Values](concepts/arrays-and-array-ir-values.md)

# Arrays, Buffers, and Data Transfers

- [Creating Arrays](arrays/creating-arrays.md)
- [Indexing and Manipulation](arrays/indexing-and-manipulation.md)
- [Buffers and Data Transfers](arrays/buffers-and-data-transfers.md)

# Operations

- [Built-In Operations](operations/built-in-operations.md)
- [Control Flow](operations/control-flow.md)
- [Random Numbers](operations/random-numbers.md)
- [Dot Products and Einsum](operations/dot-products-and-einsum.md)
- [Linear Algebra](operations/linear-algebra.md)
- [Low Precision Arithmetic](operations/low-precision-arithmetic.md)
- [Adding a New Operation](operations/adding-a-new-operation.md)
- [Customizing Operation Transforms](operations/customizing-operation-transforms.md)

# Differentiation

- [Differentiation](differentiation/differentiation.md)
- [Jacobians and Hessians](differentiation/jacobians-and-hessians.md)
- [Nested Differentiation and Other Transforms](differentiation/nested-differentiation-and-other-transforms.md)
- [Custom Derivatives](differentiation/custom-derivatives.md)
- [Rematerialization](differentiation/rematerialization.md)
- [Differentiation and Sharding](differentiation/differentiation-and-sharding.md)

# Batching

- [Batching](batching/batching.md)
- [Batching Rules and Limits](batching/batching-rules-and-limits.md)

# Compilation

- [Just-In-Time Compilation](compilation/just-in-time-compilation.md)
- [Staging and Ahead-of-Time Compilation](compilation/staging-and-ahead-of-time-compilation.md)
- [Dynamic Shapes and Padding](compilation/dynamic-shapes-and-padding.md)
- [Compilation Cache](compilation/compilation-cache.md)
- [Exporting Functions](compilation/exporting-functions.md)

# References

- [Introduction to References](references/introduction-to-references.md)
- [Transforms and References](references/transforms-and-references.md)

# Sharding and Parallelism

- [Meshes and Sharded Arrays](sharding/meshes-and-sharded-arrays.md)
- [Manual Parallelism with `shard_map`](sharding/manual-parallelism-with-shard-map.md)
- [Multiple Processes](sharding/multiple-processes.md)

# Training

- [Optimizers](training/optimizers.md)
- [Datasets](training/datasets.md)
- [Tokenizing Text and Conversations](training/sequences.md)
- [Checkpointing](training/checkpointing.md)
- [A Complete Training Loop](training/complete-training-loop.md)

# Kernels

- [The Kernel Language](kernels/kernel-language.md)
- [Using Kernels in Programs](kernels/using-kernels-in-programs.md)
- [CUDA](kernels/cuda.md)
  - [Benchmarking FlashAttention-4 Kernels](kernels/flash-attention-4.md)
- [Triton](kernels/triton.md)
- [Mosaic GPU](kernels/mosaic-gpu.md)
- [Tuning and Ahead-of-Time Bundles](kernels/tuning-and-ahead-of-time-bundles.md)

# XLA Backend

- [Sessions and Platforms](xla/sessions-and-platforms.md)
- [Eager Execution](xla/eager-execution.md)
- [Configuration Flags](xla/configuration-flags.md)
- [GPU Memory](xla/gpu-memory.md)
- [Profile-Guided Optimization](xla/profile-guided-optimization.md)
- [Debugging](xla/debugging.md)

# Extending Ryft

- [Architecture and Extensibility](extending/architecture-and-extensibility.md)
- [Custom Calls and Native Code](extending/custom-calls-and-native-code.md)
- [Lowering Rules and Runtime Extensions](extending/lowering-rules-and-runtime-extensions.md)
- [Writing a Backend](extending/writing-a-backend.md)

# Reference

- [Platform Support](reference/platform-support.md)
- [Glossary](reference/glossary.md)
- [Sharp Edges](reference/sharp-edges.md)
- [Crates](reference/crates.md)
- [Low-Level Bindings](reference/low-level-bindings.md)
- [API Reference](reference/api-reference.md)
