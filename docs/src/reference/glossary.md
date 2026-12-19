# Glossary

This page defines the terms that the guide uses in a specific sense, in alphabetical order. Each entry links to the page
that introduces the term, where a program shows it in use. Names of Ryft types and functions are in the [API
reference](api-reference.md).

## A

**Active input.** The value whose derivatives `differentiate_at` computes. Every other input of the differentiated
function is a capture. See [Differentiation](../differentiation/differentiation.md#gradient-and-value).

**Ahead-of-time bundle.** A compiled kernel stored so that a later process can load and run it without a kernel
compiler. See [Tuning and Ahead-of-Time Bundles](../kernels/tuning-and-ahead-of-time-bundles.md).

**All-reduce.** A collective that combines the contributions of a group of devices and gives every device in the group
the result. Summing the local values 3, 7, 11 and 15 gives each device 36. See [Manual Parallelism with
`shard_map`](../sharding/manual-parallelism-with-shard-map.md) and [Differentiation and
Sharding](../differentiation/differentiation-and-sharding.md).

**Array.** A rectangular collection of elements of one data type, described by its shape. The reference backend provides
the built-in `Array` in host memory, and the XLA backend provides an array that lives on the devices of a session. See
[Creating Arrays](../arrays/creating-arrays.md).

**Array IR value.** A value that holds an array, a runtime dimension or a reference. Programs need array IR values when
an extent is known only at run time or when state must travel with the arrays. See [Arrays and Array IR
Values](../concepts/arrays-and-array-ir-values.md).

## B

**Backend.** The implementation that carries out array operations. Most chapters use the reference backend and the XLA
backend, and [Writing a Backend](../extending/writing-a-backend.md) builds a minimal one. See [Backends and
Contexts](../concepts/backends-and-contexts.md).

**Batch axis.** The axis of an input or output whose index selects a batch item. `BatchAxis::replicated()` marks a value
without one, which every batch item shares. See [Batching](../batching/batching.md).

**Batch item.** One of the values that `batch` maps a function over, such as one example of a mini-batch. The function
is written for a single batch item. See [Batching](../batching/batching.md).

**Batching rule.** The rule of an operation that decides how it acts on a whole batch and where the batch axis of its
result lies. See [Batching Rules and Limits](../batching/batching-rules-and-limits.md).

**Block mapping.** The function of a kernel from a grid point to the start of the window of an array that the kernel
body reads or writes there. See [The Kernel Language](../kernels/kernel-language.md).

**Broadcasting.** Repeating an array along dimensions so that it matches the shape of another, aligning the shapes from
the last axis. An extent of 1 broadcasts against any extent. See [Creating
Arrays](../arrays/creating-arrays.md#promotion).

**Bucket.** A range of extents that shares one compiled version of a function, because inputs are padded to the bound of
their bucket. See [Dynamic Shapes and Padding](../compilation/dynamic-shapes-and-padding.md).

**Buffer.** The storage of one device for its part of an array. See [Buffers and Data
Transfers](../arrays/buffers-and-data-transfers.md).

## C

**Capability.** A trait, such as `Add` or `Reduce`, that a value implements when it supports an operation. A generic
function names the capabilities it uses as bounds. See [Built-In Operations](../operations/built-in-operations.md).

**Capture.** An input that a differentiated function reads but that is not differentiated, so it gets no derivative. See
[Differentiation](../differentiation/differentiation.md#choosing-what-is-differentiated).

**Checkpoint.** A directory that holds a saved structure of arrays, such as a model with its optimizer state. A
checkpointer adds step numbers and retention. Gradient checkpointing is a different technique, which the guide calls
rematerialization. See [Checkpointing](../training/checkpointing.md).

**Collective.** An operation in which every device along a mesh axis takes part, such as a sum across devices. See
[Manual Parallelism with `shard_map`](../sharding/manual-parallelism-with-shard-map.md).

**Committed.** Said of an array whose devices you chose when you placed it. An uncommitted array follows the committed
inputs of an operation. See [Buffers and Data Transfers](../arrays/buffers-and-data-transfers.md).

**Compilation.** The phase that asks XLA for an executable for a lowered program, after the session has looked for one
in its compilation cache. See [Just-In-Time Compilation](../compilation/just-in-time-compilation.md).

**Compilation cache.** The executables that a session has compiled, which every function compiled through that session
shares. A disk cache adds a persistent level that another process can read. See [Compilation
Cache](../compilation/compilation-cache.md).

**Compiled.** Said of a call that runs a function as one executable that XLA prepared for the types of its inputs, in
contrast to eager execution. See the [Introduction](../index.md).

**Composite.** A function built from operations that can carry its own transform rules. A composite with only a VJP rule
rejects forward mode. A named composite needs a derivative rule or an explicit `with_jvp_from_primal` to allow
differentiation. See [Custom Derivatives](../differentiation/custom-derivatives.md) and the example of a named
composite, `EinsumComposite`, in [Dot Products and Einsum](../operations/dot-products-and-einsum.md).

**Context.** An object that lifts stored constants into values and binds operations to their inputs. Given the signal
$(-2, 0, 3)$, the eager context computes its energy, 13. The tracing context records the multiplication and sum for
later replay. See [Backends and Contexts](../concepts/backends-and-contexts.md) and [Replaying a
Program](../extending/writing-a-backend.md#replaying-a-program).

**Contraction.** An operation that pairs dimensions of two arrays, multiplies the paired elements and sums over some of
those dimensions, such as a matrix product. See [Dot Products and Einsum](../operations/dot-products-and-einsum.md).

**Cotangent.** A weight on an output that reverse mode carries backward, and each of the weights on the inputs that it
produces. A cotangent of 1 on a scalar output gives the gradient. See
[Differentiation](../differentiation/differentiation.md#derivatives-in-one-direction).

**Custom call.** A StableHLO operation that passes its inputs to a native function, its handler, registered with XLA
under a name. See [Custom Calls and Native Code](../extending/custom-calls-and-native-code.md).

## D

**Data type.** The type of the elements of an array, such as `F32` or `I32`, which an array takes from the Rust type of
the elements it is created from. See [Creating Arrays](../arrays/creating-arrays.md).

**Device shard.** The part of an array that one device holds under a sharding. See [Meshes and Sharded
Arrays](../sharding/meshes-and-sharded-arrays.md).

**Dimension.** One axis of an array. Its size is its extent, and the list of all dimensions is the shape. See [Creating
Arrays](../arrays/creating-arrays.md).

**Dimension variable.** A named extent that is known only when a program runs, with bounds declared in advance. See
[Dynamic Shapes and Padding](../compilation/dynamic-shapes-and-padding.md).

**Discharge.** Rewriting every reference of a program as explicit values. See [Transforms and
References](../references/transforms-and-references.md).

**Dispatcher.** The value that `jit` returns. On `execute` it looks up a specialization for the inputs. On a miss it
traces and lowers the function, then requests an executable from the session's compilation cache. See [Just-In-Time
Compilation](../compilation/just-in-time-compilation.md).

**Domain.** The types, values, constants and operations a program can use. For example, `SignalContext` implements
[`Domain`](../api/ryft/trait.Domain.html) to select `ArrayType`, `Signal` for both values and constants, and
`SignalOperation`. Its [`Context`](../api/ryft/trait.Context.html) implementation says how to apply those operations.
See [Writing a Backend](../extending/writing-a-backend.md#the-context).

**Donation.** Permission for an executable to reuse the device buffer of an input for an output. XLA may still allocate
new outputs. See [Just-In-Time Compilation](../compilation/just-in-time-compilation.md).

## E

**Eager.** Said of execution that carries out each operation as the function reaches it. The built-in `Array` is always
eager, and an XLA array is eager outside a compiled function. See [Eager Execution](../xla/eager-execution.md).

**Eager dispatch cache.** The cache of small per-operation programs that a session keeps in front of its compilation
cache for eager execution. See [Eager Execution](../xla/eager-execution.md).

**Effect.** What an operation does beyond the values it returns, such as printing, which tells transforms and compilers
that the operation matters and how it must be ordered. See [Debugging](../xla/debugging.md).

**Execution.** The phase that runs a compiled executable on arrays. See [Staging and Ahead-of-Time
Compilation](../compilation/staging-and-ahead-of-time-compilation.md).

**Export.** A staged function turned into a portable StableHLO module, together with the contract by which callers
invoke it. See [Exporting Functions](../compilation/exporting-functions.md).

**Extent.** The size of one dimension, either static or known only at run time. See [Creating
Arrays](../arrays/creating-arrays.md).

## F

**Forward mode.** Differentiation that carries a tangent next to every value through the function in one pass, as `jvp`
does. See [Differentiation](../differentiation/differentiation.md#derivatives-in-one-direction).

## G

**Gather.** A selection of elements by an array of positions. Scatter is its counterpart for updates. See [Indexing and
Manipulation](../arrays/indexing-and-manipulation.md).

**Grid.** The set of positions where Ryft runs the body of a kernel, one program per position. See [The Kernel
Language](../kernels/kernel-language.md).

## H

**Hessian.** The second partial derivatives of a scalar function, which `hessian` returns in blocks by parameter path.
See [Jacobians and Hessians](../differentiation/jacobians-and-hessians.md).

**Hit.** A call to a dispatcher that finds a version compiled for its specialization key. A call that does not is a
miss. See [Just-In-Time Compilation](../compilation/just-in-time-compilation.md).

## J

**Jacobian.** The partial derivatives of every output with respect to every input, which Ryft returns as one block per
pair of an output leaf and an input leaf. See [Jacobians and Hessians](../differentiation/jacobians-and-hessians.md).

**Jacobian-Vector Product (JVP).** The derivative of the output in a given direction of the input, computed in forward
mode. See [Differentiation](../differentiation/differentiation.md#derivatives-in-one-direction).

## K

**Kernel.** A computation written for one block of an array that Ryft applies across the whole array. See [The Kernel
Language](../kernels/kernel-language.md).

**Kernel compiler.** A compiler that turns a verified kernel into device code, such as cuTile, Triton or Mosaic GPU. See
[Using Kernels in Programs](../kernels/using-kernels-in-programs.md).

## L

**Leaf.** An indivisible value held by a parameterized structure. An array is one leaf however many elements it holds.
See [Parameter Structures](../concepts/parameter-structures.md).

**Lowering.** The phase that translates a program into StableHLO for XLA. A lowering rule replaces the lowering of one
operation, or of one named composite, in one session. See [Just-In-Time
Compilation](../compilation/just-in-time-compilation.md) and [Lowering Rules and Runtime
Extensions](../extending/lowering-rules-and-runtime-extensions.md).

## M

**Manual axis.** A mesh axis along which you write, inside a `shard_map`, the function that one device runs on its own
device shards, and exchange values between devices with collectives. The other axis types are explicit, recorded in the
type of every array, and auto, chosen by the XLA compiler. See [Meshes and Sharded
Arrays](../sharding/meshes-and-sharded-arrays.md).

**Mesh.** An arrangement of devices in a grid with named axes, which names the devices that a computation may use. A
mesh with no axes holds a single device. See [Meshes and Sharded Arrays](../sharding/meshes-and-sharded-arrays.md).

**Miss.** A call to a dispatcher that finds no version for its specialization key, so the dispatcher traces and lowers
the function and requests a compilation, which the compilation cache of the session may already hold. See [Just-In-Time
Compilation](../compilation/just-in-time-compilation.md#what-happens-on-a-miss).

## O

**Operation.** One step of a program, described without its inputs, such as an addition with its settings. See [Adding a
New Operation](../operations/adding-a-new-operation.md).

**Operation family.** The enum of every operation that the programs of a context can contain. See [Adding a New
Operation](../operations/adding-a-new-operation.md).

## P

**Parameter path.** The name of a leaf from the root of its structure, such as `$.hidden.weights`, which
`#[derive(Parameterized)]` derives from the field names. See [Parameter
Structures](../concepts/parameter-structures.md).

**Parameter structure.** A parameterized structure with each leaf replaced by a `Placeholder`. It describes the shape of
the structure without its values. See [Parameter Structures](../concepts/parameter-structures.md).

**Parameterized structure.** A value that implements `Parameterized<P>` and holds its leaves of type `P` in its fields,
such as a model whose leaves are arrays. See [Parameter Structures](../concepts/parameter-structures.md).

**Partial evaluation.** Computing the part of a program whose inputs are known and keeping the rest as a residual
program. See [Customizing Operation Transforms](../operations/customizing-operation-transforms.md).

**Phase.** A step of the lifecycle of a compiled function, namely tracing, lowering, compilation or execution. See
[Staging and Ahead-of-Time Compilation](../compilation/staging-and-ahead-of-time-compilation.md).

**PJRT plugin.** An implementation of the runtime interface that compiles and runs programs on one platform. Ryft links
the CPU plugin into the program and loads accelerator plugins such as CUDA from shared libraries. See
[Installation](../getting-started/installation.md).

**Placeholder.** The leaf type of a parameter structure, which stands for a leaf without holding a value. See [Parameter
Structures](../concepts/parameter-structures.md).

**Platform.** A kind of device that XLA can run on, such as the CPU or CUDA. A session holds the client of one platform.
See [Sessions and Platforms](../xla/sessions-and-platforms.md).

**Poisoned tracer.** A tracer that stands for the error of a failed operator inside `trace`, so that the rest of the
function runs and `trace` returns the error. See [Errors and Operators](../concepts/errors-and-operators.md).

**Primal.** The ordinary computation of a function, or a value in that computation. For $f(x) = x^2$ at $x = 3$ with
input tangent 1, the primal output is 9 and the output tangent is 6. On a composite, `with_jvp_from_primal` tells Ryft
to derive the forward mode rule from the body. See [Custom Derivatives](../differentiation/custom-derivatives.md).

**Program.** The guide uses the word in two senses. Most chapters mean an immutable, typed record of the operations that
a function applied to tracers, which Ryft can replay, transform, compile or print, as [Transforms and
Programs](../concepts/transforms-and-programs.md) introduces it. [The Kernel Language](../kernels/kernel-language.md)
and [Triton](../kernels/triton.md) also call one run of a kernel body at a grid point a program.

**Promotion.** Converting the inputs of an operation to the smallest data type that both convert to. A Rust number is
converted to the data type of the array instead. See [Creating Arrays](../arrays/creating-arrays.md#promotion).

**Pure fallback.** An ordinary program with the same inputs and outputs as a kernel, which Ryft differentiates in place
of the kernel. See [Using Kernels in Programs](../kernels/using-kernels-in-programs.md).

## R

**Random state.** An ordinary `u64` array from which every random draw starts. A draw returns the advanced state with
its samples, and the same state always produces the same numbers, so each state serves exactly one draw or one split
unless a program means to repeat its numbers. See [Random Numbers](../operations/random-numbers.md).

**Reference.** A handle to mutable storage, held by an array IR value. Reading it returns a snapshot, and writing it
changes what every later read through any handle to the same storage returns. Not to be confused with the reference
backend. See [Introduction to References](../references/introduction-to-references.md).

**Reference backend.** The backend of the built-in `Array`, which lives in host memory, executes every operation eagerly
and needs no native library. See the [Introduction](../index.md).

**Referent.** The stored value of a reference, such as the vector of four `F32` values of a `ref<f32[4]>`. See
[Introduction to References](../references/introduction-to-references.md).

**Regions.** The nested programs that an operation such as `condition` or `r#while` carries, for example the two
branches of a `condition`. See [Adding a New Operation](../operations/adding-a-new-operation.md).

**Rematerialization.** Saving fewer values for the backward computation and recomputing the others, which trades
computation for memory. It is sometimes called gradient checkpointing. See
[Rematerialization](../differentiation/rematerialization.md).

**Residual policy.** The function that decides which residuals a rematerialized function saves and which it recomputes.
See [Rematerialization](../differentiation/rematerialization.md).

**Residuals.** The values that the forward computation saves for the backward computation. See
[Rematerialization](../differentiation/rematerialization.md).

**Reverse mode.** Differentiation that records how each operation contributes to the output and then works backward from
a weight on the output, as `gradient` and `vjp` do. See
[Differentiation](../differentiation/differentiation.md#gradient-and-value).

## S

**Session.** A handle to the client, devices and compilation cache used to run XLA programs on one platform. Each XLA
array retains its session and shares its storage with its clones. See [Sessions and
Platforms](../xla/sessions-and-platforms.md).

**Shape.** The list of the extents of the dimensions of an array, such as `[4, 3]`. The type of an array combines its
data type and its shape, as in `f32[4, 3]`. See [Creating Arrays](../arrays/creating-arrays.md).

**Sharding.** How each dimension of an array is split over the axes of a mesh. See [Meshes and Sharded
Arrays](../sharding/meshes-and-sharded-arrays.md).

**Specialization.** A version of a function for one specialization key. The key combines the static input, the structure
of the dynamic input and the type and placement of each array. See [Just-In-Time
Compilation](../compilation/just-in-time-compilation.md).

**Staged function.** A function traced into a program for one input type and not yet compiled. Staging is the step that
produces it. See [Staging and Ahead-of-Time Compilation](../compilation/staging-and-ahead-of-time-compilation.md).

**Static input.** The first argument of a function compiled with `jit`, an ordinary Rust value that is fixed while the
function is traced and is part of the specialization key. See [Just-In-Time
Compilation](../compilation/just-in-time-compilation.md).

**Structural zero.** A zero that holds only its type, `MaybeZero::Zero`, so that no array of zeros is created. JAX calls
it a symbolic zero, the word in names such as `with_symbolic_zero_jvp`. See [Custom
Derivatives](../differentiation/custom-derivatives.md).

## T

**Tangent.** A direction of an input along which forward mode differentiates, and the derivative of each later value
along that direction, which forward mode carries next to the value. See [Transforms and
Programs](../concepts/transforms-and-programs.md#composing-a-second-transform).

**Target.** A snapshot of the platform of a session and its devices. See [Sessions and
Platforms](../xla/sessions-and-platforms.md).

**Tile.** One block of an array that a kernel body processes. See [The Kernel Language](../kernels/kernel-language.md).

**Tracer.** A value that stands in for an input of a known type and records each operation applied to it instead of
computing it. Transforms call a function with tracers. See [Backends and
Contexts](../concepts/backends-and-contexts.md).

**Tracing.** The phase that calls a Rust function with tracers to produce a program. See [Just-In-Time
Compilation](../compilation/just-in-time-compilation.md).

**Transform.** A function that takes a Rust function and runs it so that it computes something other than its ordinary
result, such as its derivative or its value over a batch. See [Transforms and
Programs](../concepts/transforms-and-programs.md).

**Tuning.** Compiling a kernel once per schedule, timing completed runs on the device and keeping the fastest schedule.
See [Tuning and Ahead-of-Time Bundles](../kernels/tuning-and-ahead-of-time-bundles.md).

## U

**Unreduced.** Said of a value whose contributions along named mesh axes still need to be combined. For two devices
holding 1 and 5 along `x`, the logical value is 6 for a sum, 5 for a maximum and 1 for a minimum. A value reduced along
`x` agrees across `x` and can still be split along another axis. Reverse mode supports unreduced sums only. See [Meshes
and Sharded Arrays](../sharding/meshes-and-sharded-arrays.md) and [Differentiation and
Sharding](../differentiation/differentiation-and-sharding.md).

**Updates.** The signed changes that an optimizer returns for each parameter. Calling
`model.apply_updates(updates)` returns the next model. See [Optimizers](../training/optimizers.md).

## V

**Vector-Jacobian Product (VJP).** The weights on the inputs that correspond to a weight on the output, computed in
reverse mode. `vjp` returns them as a pullback that you can apply to several weights. See
[Differentiation](../differentiation/differentiation.md#derivatives-in-one-direction).

**Visit.** One application of a layer in a model that applies some layers more than once. See
[Models](../training/models.md).
