# Ryft documentation

A Rust developer should be able to run a small Ryft program on a laptop, explain the result, and move the
computation to a device without relearning the model. Start with a working example. Follow its data through the
important steps, show where the implementation makes a choice, and give the reader a useful next experiment.

[READMEs](#2-readmes) · [XOR tutorial](#3-training-a-network-on-xor) · [Guides](#4-guide-map) ·
[Extending Ryft](#5-architecture-and-extensibility) · [Example checks](#6-executable-examples) ·
[Site](#7-the-guide-site) · [API reference](#8-api-reference-and-packaging) ·
[Delivery](#9-delivery-and-verification)

## 1. Reader paths and ownership

Use one mdBook for the guides, rustdoc for API contracts and a short, self-contained introduction in each README.
The repository README also serves as the [`ryft` package README](crates/ryft/Cargo.toml). Publish the book and
a selected API reference from the same verified commit on GitHub Pages. Build a complete public API artifact for
that commit. Use docs.rs for released crates.

| Reader's question | Start here | The reader should leave able to |
|---|---|---|
| Can I use Ryft in a Rust project? | Root README, Installation, Quickstart | Run a Rust function, trace it, compute its gradient and compile a batched version for the CPU. |
| How do I train my first model? | [Training a Network on XOR](#3-training-a-network-on-xor) | Train a two-layer network on built-in arrays with Adam and check all four predictions. |
| How does this crate work? | Crate README, then its module docs | Explain the example's result, change an input and find the API that governs the change. |
| How do I move work to a device? | Sessions and Platforms, Buffers and Data Transfers, Just-In-Time Compilation | Identify the selected platform, run a compiled step twice and recognize a host synchronization. |
| How do I write a kernel? | The Kernel Language, then Using Kernels in Programs | Verify a boundary case on the host and distinguish compiler support from device execution. |
| How do I train and resume? | Parameter Structures, Optimizers, Checkpointing, A Complete Training Loop | Save model and optimizer state, resume and compare the next update with an uninterrupted run. |
| How do I extend Ryft? | Architecture and Extensibility | Choose the smallest public interface for a new behavior and find an existing implementation and test. |

The first visit should fit within an hour for a Rust user familiar with NumPy, PyTorch or JAX. Measure time to
the first correct result separately from toolchain installation and artifact download. Check comprehension by
asking a new reader to predict a changed shape, explain what gets differentiated and identify where a result
moves to the host.

### Give each fact one home

- **README.** Teach the crate's central idea through a useful task. For a collection of independent tools, teach
  one task per tool or related group. A reader on GitHub or crates.io can complete each example without opening
  the book. Link to the next example and the defining API.
- **Guide.** Teach a task across modules or crates. Compare alternatives, explain a failure and show how to
  recover. Cross-link the relevant API contract and one next task.
- **Rustdoc.** Own signatures, defaults, errors, invariants, feature conditions, ownership and safety. Use module
  overviews to explain the lifecycle of related APIs. Keep examples close to the behavior they specify.
- **Examples and tests.** Own complete programs, inputs and expected results. Publish the same tested code on
  all surfaces that teach it. Use the [workspace examples](crates/ryft/examples) for larger programs.
- **Platform Support.** Own the evidence for each platform and compiler claim. State the local prerequisite
  or limitation where a reader encounters it. Link to the matrix for the full set of combinations.
- **[Contributing](CONTRIBUTING.md).** Own the local authoring, preview, test and publication workflow. Route
  writing conventions to the [documentation guidelines](.agents/documentation-guidelines.md).

### Source of truth in Ryft

Use [Cargo metadata](Cargo.toml) to enumerate packages, targets, features and README paths. Derive the inventory
on every documentation build. The workspace has 15 publishable libraries and three internal members. The
[facade](crates/ryft/src/lib.rs) exports core APIs, macros and the `core`, `macros` and `kernels` namespaces.
Its default `xla` feature adds `xla`, `mlir` and `pjrt`. The `cutile` feature adds `cuda` and turns on XLA.
The `checkpoints` and `optimizers` features expose their respective crates through the facade. The
[Hugging Face example](crates/ryft/examples/checkpoints/hugging_face.rs) needs only `checkpoints`. Models use a
separate dependency. Document these paths as they ship. A change to the facade deserves its own API review.

Use the built-in `Array` for small, transparent examples. It executes eagerly and supports tracing and program
interpretation. XLA adds device arrays, lowering, compilation and execution. The
[MLP example](crates/ryft/examples/models/mlp.rs) exercises two backends with two value representations each.
The array IR representations let a program also carry dimensions and references. XLA on the CPU and built-in
arrays on the same machine still take different paths.

Keep the distinction between examples and products clear.
[Paged decode](crates/ryft/examples/kernels/paged_decode/main.rs) demonstrates two attention kernels. The
[Mini importer](crates/ryft-models/src/inkling/importer.rs) reads decoder parameters into FP32 masters and skips the
vision tower. The [trainer](crates/ryft-experiments/src/inkling_2.rs) runs supervised updates and checkpoints. Document
each at its actual boundary. The [inference engine](plan-inference.md) has its own implementation and acceptance plan.

## 2. READMEs

### The teaching pattern

Use [`ryft-kernels`](crates/ryft-kernels/README.md) as the reference. It begins with a task a reader can
picture, squaring signal samples. Five samples divided into tiles of two force a decision about the last
sample. The table shows why the final load returns `[5, 0]` and the final store writes only `[25]`. By the
time the reader reaches the diagram, they already know what the verifier has to check. The compiler and host
interpreter are two ways to execute a definition they understand.

Start with the crate's public API and a real caller. Identify the work the caller delegates to the crate and
the abstraction that makes it possible. Choose a small example that exercises that abstraction. A reader
should be able to follow one value through the design and predict the result of a change. For example,
building a function shows how MLIR operations exchange values. Changing which value the function returns
then shows why a well-formed program can still compute the wrong answer.

Use the kernel README's progression and visual style. Give the explanatory headings names that describe
the computation, resource or transition. During review, read the example and walkthrough on their own.
Could a reader explain what the crate is for and how it works? If the answer describes only a supporting
task, such as inspecting one operation, choose a more representative example.

| Order | What to write | What a reviewer checks |
|---|---|---|
| Wordmark and opening | Keep the centered wordmark, subtitle, meaningful alt text and existing proportions. Explain what the reader can do, what Ryft does for them and what they need. | The first paragraph stands on its own with images disabled. Any warning affects the task at hand. |
| `## Example` | Name a concrete problem. State the exact dependencies, feature choices and prerequisites. Give one complete program with a visible result or assertion. | A new consumer can paste the example into `src/main.rs` and run it. A hardware requirement is visible before the code. |
| Immediately after the code | Explain the surprising call, return value or annotation in the example's own names. | The reader can identify what they supplied and what Ryft produced. |
| `## How … Works` | Follow the same input through the relevant abstractions. Explain who owns each resource, how the pieces compose and what the next layer receives. | Each new term answers a question raised by the program. The reader can predict what changes when one input, operation or configuration changes. |
| `## Further Examples` | Offer a small number of annotated links. Say what each changes or teaches. Include the relevant guide or rustdoc entry when available. | Links are specific, live and useful to the reader who has just finished the example. |
| `#### License` | Preserve the existing dual-license and contribution text, including the links and small-print formatting. | Both licenses resolve in the repository and the package contains the required files. Retain the root acknowledgements. |

Use a worked table when intermediate numbers, shapes, states or ownership changes make a result easier to
verify. Use a compact box diagram for a real split in execution or a change of representation. Explain the
takeaway in prose so a narrow screen or screen reader does not depend on the diagram. A simple crate may need
only one of these devices. Link to nearby source where it explains a public name. Introduce an extension trait
at the point where the example needs another implementation.

Write each README for someone using crates.io. Prefer `ryft` and name the features the example uses. For
example, the default `xla` feature exposes `ryft::xla`, `ryft::mlir` and `ryft::pjrt`. Use a published subcrate
directly when it fits the task, as with `ryft-optimizers`. Match the imports to the dependencies and keep
local checkout paths out of the setup.

Put essential setup next to the code. Explain ownership where the example transfers or borrows a resource.
Keep detailed ABI, build, troubleshooting and qualification material in clearly named sections between the
explanation and Further Examples, or link to its authoritative home. Preserve existing native contracts.
Keep navigation lists and feature inventories off the path to the first program. For a command-line tool,
show a complete command with an observable outcome.

Lead the [root README](README.md) with one Rust function and show how Ryft transforms it. Put the crate directory
after the example. Group crates by role, put a small logo before each linked name and separate repository-only
tools from public libraries. Link to the [XOR tutorial](#3-training-a-network-on-xor) from Further Examples
once the chapter is published.

When readers need to choose among distinct tools, open with a short comparison that links to each example.
Use a heading for each tool or related group in place of a single `## Example` section. State shared dependencies
once, then give each group a self-contained example followed by an explanation of how it works. In the
[macros README](crates/ryft-macros/README.md), the parameter derives work together on one layer. The two
operation macros answer different questions, so each gets its own example within Operations.

### A worked README outline for `ryft-optimizers`

Open with “An optimizer turns gradients into changes to a model's parameters. Ryft returns those changes
and the state the optimizer needs for its next step. You decide when to apply the changes.”

Under **Example**, use the [quadratic](crates/ryft-optimizers/README.md) with `ryft-core` and
`ryft-optimizers`. Start at `[0, 1]` and minimize the sum of `(x − 3)²` with `AdamW::new(0.1)` and
`with_weight_decay(0.0)?`. Give the complete program. Check that both values are within `0.001` of three
after 200 steps. Immediately explain why `optimizer.update` returns two values and which call actually
changes the parameters.

Under **How AdamW Chooses an Update**, start with **The First Step**.

| Initial value | Gradient `2(x − 3)` | First update, rounded | Next value, rounded |
|---:|---:|---:|---:|
| 0 | −6 | +0.1 | 0.1 |
| 1 | −4 | +0.1 | 1.1 |

The gradients have different sizes. Why do the values move by almost the same amount? On the first step the
bias-corrected averages are the gradient and its square. Dividing the gradient by the square root of the
second average gives nearly −1 for both values, allowing for the small constant added for numerical stability.
The optimizer multiplies by the negative learning rate. `parameters.apply_updates(updates)` adds the result.

Continue with **What the Second Step Remembers**. Follow the two running averages and step count into the
next call. Relate the calculation to the [AdamW implementation](crates/ryft-optimizers/src/optimizers/adam.rs).
Under **Further Examples**, show where to change the learning rate over time and where to save the state
to resume training. Finish with the license. This is the same teaching progression as the kernel README,
with one update taking the place of one tile.

### What each README teaches

The table names the example and the reasoning it should support. Each row is a brief for one README. Every
example stands on its own and is checked as a [downstream consumer](#6-executable-examples). When two crates
share a computation, show the handoff explicitly. The root, core and XLA examples share the definition of `energy`.
The MLIR example prints the function the PJRT example runs. Keep that function in both pages so readers can
start with either one.

| Package | Example and observable result | Walkthrough and further examples |
|---|---|---|
| [`ryft`](README.md) | Evaluate and trace `energy`, compute its gradient and compile a batched version with XLA. Check one energy per recording. | Show how the same function works on arrays and tracers and how `batch` composes with `jit`. Link to the core and XLA examples for details. |
| [`ryft-core`](crates/ryft-core/README.md) | Evaluate, trace, differentiate and batch one sum of squares. Check the replay on a new vector and the gradient against `2x`. | Explain how capability bounds let arrays and tracers use the same function. Compare reducing a matrix directly with mapping over its rows. |
| [`ryft-macros`](crates/ryft-macros/README.md) | Introduce the [seven macros](crates/ryft-macros/src/lib.rs) by input and purpose. Group examples under Parameters, Operations, Kernels, Documentation and Sources. | Explain how Ryft preserves the layer's structure in its gradients, forwards operations and projects capabilities. Check both kernel entry points, the rendered diagram and which edits change the digest. |
| [`ryft-kernels`](crates/ryft-kernels/README.md) | Keep `square_samples`, including the five values, padding, masked store and checked vector. | Preserve the tile table, definition diagram, verification budget and two execution paths. Follow with blocked multiplication, [cuTile](crates/ryft/examples/kernels/cutile.rs) and [paged attention](crates/ryft/examples/kernels/paged_decode/main.rs). |
| [`ryft-xla`](crates/ryft-xla/README.md) | Place three recordings on the CPU and run `energy` through one dispatcher. Change the data, then the shape. Check energies, hits and misses. | Follow the array and the [compiled function](crates/ryft-xla/src/compilation/mod.rs) to the same device. Explain placement, lowering, specialization, session caching and readback. |
| [`ryft-optimizers`](crates/ryft-optimizers/README.md) | Minimize the existing quadratic with AdamW and check how close both parameters get to three. | Follow gradient, update, parameters and optimizer state through one step. Link to [schedules](crates/ryft-optimizers/src/schedules.rs) and the training loop. |
| [`ryft-checkpoints`](crates/ryft-checkpoints/README.md) | Save and reload a small parameter structure in a temporary directory and assert equality. List `tempfile` and the chosen array and format dependencies. | Show parameter paths and what a successful save commits. Follow with [checkpoint management](crates/ryft-checkpoints/src/management.rs) and the optional [Hugging Face example](crates/ryft/examples/checkpoints/hugging_face.rs). |
| [`ryft-models`](crates/ryft-models/README.md) | Use a seeded [reduced decoder](crates/ryft-models/src/inkling/configuration.rs) and check the logits for a short sequence. | Follow token IDs through repeated layer visits to a prediction. Distinguish a reduced fixture from [importing the release](crates/ryft/examples/models/inkling_2_import.rs). |
| [`ryft-cuda`](crates/ryft-cuda/README.md) | Construct and validate a typed kernel artifact on the host. Identify which launch arguments it expects. | Explain the ABI, module ownership and completion. Connect the optional [cuTile compiler](crates/ryft-cuda/src/kernels/cutile/mod.rs) to the same launch path. |
| [`ryft-triton`](crates/ryft-triton/README.md) | Define and verify a complete kernel before selecting a target. Show exactly which operation requires a compiler-enabled archive. | Trace admission, lowering, artifact validation and runtime selection. Keep native compiler and deployment limitations visible. |
| [`ryft-mosaic`](crates/ryft-mosaic/README.md) | Use a small supported [GPU kernel](crates/ryft-mosaic/src/kernels/gpu) and inspect its lowering at the last boundary testable on the host. | Show what the extension adds, what the verifier covers and which steps require a compatible device. Mark experimental support. |
| [`ryft-rocm`](crates/ryft-rocm/README.md) | Validate [launch dimensions](crates/ryft-rocm/src/artifacts.rs) and demonstrate rejection of a zero grid. | Explain artifact metadata, HSACO and module lifetimes. Separate host validation from AMD device qualification. |
| [`ryft-mlir`](crates/ryft-mlir/README.md) | Build a function with typed `func` and StableHLO operations, check the inferred product type, verify the module and run the canonicalizer. | Follow containment, value flow and ownership transfer. Show how returning the argument keeps the function valid and lets the pass remove the unused product. |
| [`ryft-pjrt`](crates/ryft-pjrt/README.md) | Compile the printed function with the CPU client, place a recording on the executable's device, run it and check the squares on the host. | Follow the program and input buffers to one launch. Distinguish a buffer's readiness, whole-execution completion and the [copy event](crates/ryft-pjrt/src/events.rs). |
| [`ryft-xla-sys`](crates/ryft-xla-sys/README.md) | Load the StableHLO dialect and the CPU plugin through the Rust wrappers. Identify the native library that supplies both. | Trace the calls through the bindings. Explain why enabling a GPU plugin can leave the static archive unchanged. Preserve [selection and overrides](crates/ryft-xla-sys/build.rs), native contracts and release procedures. |

For [`ryft-experiments`](crates/ryft-experiments/README.md), show a bounded CPU training command, a loss
record and a save/resume check against the [training binary](crates/ryft-experiments/src/bin/inkling_2_training.rs).
For [`ryft-experimental`](crates/experimental/README.md), keep the contributor instructions for compiler probes,
required switches and how to tell whether a test actually ran. [`ryft-macros-tests`](crates/ryft-macros-tests)
has integration tests and no library target. It needs no public README.

### Corrections to make with the examples

- Introduce the root example through a supported task. Keep the facade inventory accurate, including the
  dependencies enabled by `xla` and the separate `cutile` feature.
  Include Mosaic, Triton and ROCm in the crate map. Preserve the wordmarks, project name explanation and
  credits. Move the long StableHLO walkthrough to Low-Level Bindings and align the header in its source example.
- In the macros README, use the current `ArrayType` contract, replace the ignored example and point to the
  full macro index in rustdoc. In the models README, account for the
  [direct macro dependency](crates/ryft-models/Cargo.toml).
- Give the optimizer and checkpoint examples complete fallible entry points. Supply the missing kernel
  definition in the Triton example.
  Keep downloads and hardware out of the first runnable example when a host demonstration is available.
- Replace the missing `plan-pallas.md` references in Mosaic and the experimental package with the substantive
  qualification rules and tests. Preserve the constraints they referred to. Keep the kernel README's accurate
  description of traced calls and its explanation of derivative rules.
- Keep the [contributor instructions](CONTRIBUTING.md#adding-a-runnable-example) aligned with Cargo's example
  targets. Add deployment instructions only when publication is enabled.

## 3. Training a Network on XOR

Plan a standalone tutorial under [Training](#training) in `docs/src/training/xor.md`. Use the following material
from the former README walkthrough when writing the chapter. Assume the reader has finished Quickstart. Show how
the model's parameter structure determines the structure of its gradients and follow one weight through an Adam
update. Save checkpointing and compilation of the full step for the later training guides.

Given two numbers, each either −1 or 1, predict 1 when their signs differ and −1 when they match. There are
only four possible inputs. A reader can check the entire result by eye, including the order of the predictions.
Draw the four points on a square. A straight line cannot put both positive examples on one side and both
negative examples on the other. The hidden layer gives the model a nonlinear way to combine its inputs.

### Example

Start the tutorial with the built-in version. Its dependencies are `ryft` and `ryft-optimizers`.
Set `default-features = false` on `ryft` to run the example without XLA. Put the program in `src/main.rs`
and run `cargo run`.

The book offers both versions, each with a complete copy action and a [tested manifest](#6-executable-examples).
Use pinned Git dependencies in the development book and registry versions in released instructions.

```rust
use ryft::{
    Array, ArrayOperations, DotDimensionNumbers, Parameter, Parameterized, ProgramError, ReductionKind,
    differentiate_at,
};
use ryft_optimizers::{Adam, Optimizable, Optimizer, UpdateArguments};

#[derive(Clone, Parameterized)]
struct Linear<P: Parameter> {
    weights: P,
    bias: P,
}

#[derive(Clone, Parameterized)]
struct Mlp<P: Parameter> {
    hidden: Linear<P>,
    output: Linear<P>,
}

impl<A: ArrayOperations> Linear<A> {
    fn forward(&self, inputs: &A) -> Result<A, ProgramError> {
        Ok(inputs.dot(&self.weights, &DotDimensionNumbers::matmul())? + self.bias.clone())
    }
}

impl<A: ArrayOperations> Mlp<A> {
    fn forward(&self, inputs: &A) -> Result<A, ProgramError> {
        self.output.forward(&self.hidden.forward(inputs)?.tanh()?)
    }
}

/// Mean squared error of the model predictions.
fn loss<A: ArrayOperations>(model: &Mlp<A>, inputs: &A, targets: &A) -> Result<A, ProgramError> {
    let errors = model.forward(inputs)? - targets.clone();
    (errors.clone() * errors).reduce(&[0, 1], ReductionKind::Mean)
}

/// An initial model, and the four examples of the XOR problem with their targets.
fn xor_problem() -> Result<(Mlp<Array>, Array, Array), ProgramError> {
    let inputs = Array::matrix(4, 2, vec![-1.0f32, -1.0, -1.0, 1.0, 1.0, -1.0, 1.0, 1.0])?;
    let targets = Array::matrix(4, 1, vec![-1.0f32, 1.0, 1.0, -1.0])?;
    let model = Mlp {
        hidden: Linear {
            weights: Array::matrix(2, 4, vec![0.5f32, -0.4, 0.3, 0.2, -0.3, 0.6, 0.2, -0.5])?,
            bias: Array::vector(vec![0.0f32; 4])?,
        },
        output: Linear {
            weights: Array::matrix(4, 1, vec![0.4f32, -0.5, 0.3, 0.2])?,
            bias: Array::vector(vec![0.0f32])?,
        },
    };
    Ok((model, inputs, targets))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (mut model, inputs, targets) = xor_problem()?;

    let optimizer = Adam::new(0.05);
    let mut state = optimizer.initialize(&model)?;
    for step in 0..200 {
        let (loss, gradients) = differentiate_at(model.clone())
            .with_captures((inputs.clone(), targets.clone()))
            .value_and_gradient(|model, (inputs, targets)| loss(&model, &inputs, &targets))?;
        let (updates, next_state) = optimizer.update(gradients, state, &model, &UpdateArguments::new())?;
        model = model.apply_updates(updates)?;
        state = next_state;
        if step % 50 == 0 {
            println!("step {step:>3}: loss = {:.4}", loss.elements::<f32>()?[0]);
        }
    }
    let predictions = model.forward(&inputs)?.elements::<f32>()?;
    println!("predictions = {predictions:.3?}");
    assert_eq!(predictions.len(), 4);
    for (prediction, target) in predictions.iter().zip([-1.0f32, 1.0, 1.0, -1.0]) {
        assert!((prediction - target).abs() < 0.01);
    }
    Ok(())
}
```

`#[derive(Parameterized)]` lets Ryft visit all four arrays inside the two layers. `value_and_gradient` returns
both a scalar loss and an `Mlp` containing the gradient for each of those arrays. Changing the forward function
changes what Ryft differentiates. Adam uses these gradients together with the model and its running state.

```text
step   0: loss = 1.3196
step  50: loss = 0.0767
step 100: loss = 0.0001
step 150: loss = 0.0000
predictions = [-1.000, 1.000, 1.000, -1.000]
```

Treat this as representative output. The executable check requires all four predictions to be within `0.01` of
their targets. The loss shown at step 0 is the loss of the initial model, even though the print occurs after
the update. Predictions use the model after 200 updates. A displayed loss of `0.0000` can still be positive.

### How a training step works

**From two inputs to one prediction.** Each row is a different example. A bias has one entry per output feature
and broadcasts across the four rows. With the given weights, the first hidden value for `[-1, -1]` is
`tanh(−0.5 + 0.3 + 0) = tanh(−0.2)`. Changing the number of rows changes the batch size and leaves
the layer parameters alone.

| Expression | What happens | Result shape |
|---|---|---|
| `inputs` | Stack the four pairs of signs. | `[4, 2]` |
| `hidden.forward`, then `tanh` | Multiply by `[2, 4]` weights, add `[4]` bias and apply the nonlinearity. | `[4, 4]` |
| `output.forward` | Multiply by `[4, 1]` weights and add `[1]` bias. | `[4, 1]` |
| `loss` | Subtract `[4, 1]` targets, square each error and average over both axes. | `[]` |

**From a loss to the next model.** `differentiate_at` selects the model. `with_captures` passes inputs and
targets to the calculation without asking for their gradients. These values can change across calls. Taking
a capture does not by itself make a value a compile-time constant. The clones let the program keep values that
a consuming call or arithmetic operator takes by value. Explain the cost for the specific array representation.

```text
model, inputs, targets  ──►  loss and gradients   ──►  loss for logging
                                   │ gradients
                                   ▼
model, Adam state       ──►  optimizer.update    ──►  next Adam state
                                   │ updates
                                   ▼
model                   ──►  model.apply_updates ──►  next model
```

Initialize Adam once. Carry both outputs of the step into the next iteration. Reinitializing Adam inside the
loop throws away its history. A useful next experiment is to save at step 100, restore, and compare the next
update with the original run.

### Running the same model with XLA

Add `features = ["xla"]` to the `ryft` dependency and keep the same optimizer dependency. Add the import
below and replace `main`.
Use the same definitions of `Linear`, `Mlp`, `loss` and `xor_problem`. Assemble the complete XLA program for
the reader from those definitions and this driver.

```rust
use ryft::xla::{PlacementOptions, Session};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (model, inputs, targets) = xor_problem()?;

    let session = Session::new()?;
    let (mut model, inputs, targets) = session.place((model, inputs, targets), PlacementOptions::default())?;

    let optimizer = Adam::new(0.05);
    let mut state = optimizer.initialize(&model)?;
    for step in 0..200 {
        let (loss, gradients) = differentiate_at(model.clone())
            .with_captures((inputs.clone(), targets.clone()))
            .value_and_gradient(|model, (inputs, targets)| loss(&model, &inputs, &targets))?;
        let (updates, next_state) = optimizer.update(gradients, state, &model, &UpdateArguments::new())?;
        model = model.apply_updates(updates)?;
        state = next_state;
        if step % 50 == 0 {
            println!("step {step:>3}: loss = {:.4}", loss.copy_to_host()?.elements::<f32>()?[0]);
        }
    }
    let predictions = model.forward(&inputs)?.copy_to_host()?.elements::<f32>()?;
    println!("predictions = {predictions:.3?}");
    assert_eq!(predictions.len(), 4);
    for (prediction, target) in predictions.iter().zip([-1.0f32, 1.0, 1.0, -1.0]) {
        assert!((prediction - target).abs() < 0.01);
    }
    Ok(())
}
```

`session.place` transfers a whole parameter structure to the selected device. Adam initializes from the placed
model. The two calls to `copy_to_host` make the cost of inspecting results visible. Printing on every step
can make the host wait on every step. This example exercises eager XLA operations. Just-In-Time Compilation
moves the whole step into a compiled function and keeps logging outside it.

End with **Further Examples**. Link to the [MLP program](crates/ryft/examples/models/mlp.rs) for a generic training
function, plain arrays and array IR values. It uses its own 300-step gradient descent loop. Link to
[the optimizer crate](crates/ryft-optimizers/README.md) to change the update rule and to Architecture and
Extensibility for the interfaces behind the example.

## 4. Guide map

Organize the sidebar by task and depth. The map is a writing plan. `SUMMARY.md` lists every chapter, and one that is not
written yet is a placeholder page. Only finished chapters are published.
The [delivery stages](#9-delivery-and-verification) put 18 chapters in the first publication, eight more in the
launch set, 18 in the core set and 21 in the advanced set. Keep prerequisites local until a linked chapter ships.

- **Both** means a shared calculation with checked reference and XLA examples. Show identical code once. Scope
  backend-specific sections explicitly, including compilation in Quickstart. **Reference** and **XLA** identify
  the demonstrated path, without making claims about other paths. Reference is the backend of the built-in arrays.
- **Compilers** compares eligible device implementations against a host result. **Specific** covers a single
  compiler. **Varies** uses whichever evidence explains the concept. These labels describe examples. Use
  [Platform Support](#platform-support) to answer compatibility questions.

### Writing a chapter

Open a tutorial with the task, the assumed knowledge and the result. Run the smallest useful example. Let readers
make one change and predict what will happen. End with a realistic limit, its diagnostic and remedy, then link
to the next task and the precise API. A concept page should explain an observable difference using the same
program in two conditions. A reference page should answer a lookup question directly.

Reuse a scalar function, the XOR layers, the signal kernel and a small checkpoint across chapters. Use typed
errors and `?`. Reserve `Box<dyn std::error::Error>` for entry points that combine error families. Separate
explanatory excerpts from complete programs. Make long examples easy to copy without breaking them into
unconnected pieces. For performance, separate setup, compilation, dispatch, completion and transfer. Record
input shapes, data types, target and warm-up when publishing measurements.

Follow the [documentation guidelines](.agents/documentation-guidelines.md) for language, names and diagrams.
Say *array*, *input*, *dimension*, *extent* and *batch item*. Define backend, context, leaf, tracer, program,
transform, composite, array IR value, mesh, sharding, reference, rematerialization and kernel at first use.
Save implementation traits for the extension guides. Explain JAX correspondences on the migration page and
where they prevent a concrete misunderstanding.

### Getting Started

| Guide | What the reader will do | Path | Stage |
|---|---|---|---|
| Introduction (entry page) | Compare eager and compiled calls to the same Rust function. Choose a next step from Installation, Quickstart and the training tutorial. | Both | 2a |
| Installation | Start an empty project, select dependencies and features, check toolchain and native prerequisites, and diagnose a missing archive, plugin or runtime library. | Varies | 2a |
| Quickstart | Create arrays, handle errors, differentiate and batch a function, split explicit random state for weights and inspect results. Compile one XLA call and reuse it. | Both | 2a |
| Ryft for JAX Users | Map pytrees, `grad`, `vmap`, `jit`, `checkpoint`, custom derivatives, `shard_map`, export, Optax, Orbax and Pallas to tasks. Show explicit contexts, Rust types, errors and a working scalar broadcast. Flag partial equivalents. | Varies | 2a |

### Core Concepts

| Guide | What the reader will do | Path | Stage |
|---|---|---|---|
| Parameter Structures | Derive `Parameterized`, inspect leaf paths, map and filter parameters and use `Parameterwise` arithmetic. Locate the four gradient arrays in the [XOR model](#3-training-a-network-on-xor). | Reference | 2a |
| Backends and Contexts | Compare eager and traced execution. Infer the context from inputs, then use `in_context` when inference is insufficient, including an example with no inputs. | Both | 2a |
| Writing Backend-Independent Code | Move the forward pass behind `A: ArrayOperations`. Explain why a generic transform needs more bounds using `TrainingDomain` in `models/mlp.rs`. | Both | 2b |
| Errors and Operators | Compare an invalid fallible call with the operator form. Explain ownership, clones, panics, a poisoned tracer and where the error surfaces. | Reference | 2a |
| Transforms and Programs | Use `trace`, read the program, call `interpret` and compare with eager results. Compose a second transform and find the new inputs. | Reference | 2b |
| Arrays and Array IR Values | Repeat a computation with `ArrayIrValue` and `ryft::xla::Value`. Show when dimensions and references must travel with arrays. | Both | 3 |

### Arrays, Buffers, and Data Transfers

| Guide | What the reader will do | Path | Stage |
|---|---|---|---|
| Creating Arrays | Build a scalar, vector and matrix. Read their `ArrayType`, shapes and elements. Check promotion, rounding and a low precision data type. | Both | 2a |
| Indexing and Manipulation | Follow indices through `index!`, slicing, reshaping, broadcasting and concatenation. Check gather and scatter at a boundary. | Both | 3 |
| Buffers and Data Transfers | Place a structure and compare with `from_host_buffer`. Check committed placement, readiness, `synchronize`, `copy_to_host`, donation and live array statistics. | XLA | 2b |

### Operations

| Guide | What the reader will do | Path | Stage |
|---|---|---|---|
| Built-In Operations | Organize families by task with a small checked calculation per family. Show shape and data type restrictions, including array and scalar broadcasting, and link to supported execution paths. | Both | 2b |
| Control Flow | Compare `condition`, `select`, a loop and `scan`. Differentiate and batch supported cases and reproduce a rejected one. | Both | 3 |
| Random Numbers | Split random state, sample twice, reproduce a result and build a dropout mask. Show accidental reuse. | Both | 3 |
| Dot Products and Einsum | Contract named dimensions with `dot` and `einsum`, check a small attention result and vary precision. | Both | 4 |
| Low Precision Arithmetic | Measure error after narrowing, `reduce_precision` and block scaling. Name supported data types, accuracy modes and target restrictions. | Both | 4 |
| Adding a New Operation | Define an operation with `#[derive(Operation)]`, check types and shapes and implement interpretation and rejection cases. | Reference | 4 |
| Customizing Operation Transforms | Add forward mode, transposition, batching and partial evaluation rules. Verify transformed results, including symbolic zeros, against a decomposition. | Reference | 4 |

### Differentiation

| Guide | What the reader will do | Path | Stage |
|---|---|---|---|
| Differentiation | Compare `gradient`, `value_and_gradient` and a finite difference. Introduce captures, auxiliary output, `jvp`, `vjp`, `linearize` and `stop_gradient` with one function. | Both | 2a |
| Jacobians and Hessians | Compute the same Jacobian in both modes with `jacobian_forward` and `jacobian_reverse`. Choose by dimensions and read `hessian` blocks by parameter path. | Both | 2b |
| Nested Differentiation and Other Transforms | Check a higher derivative and per-example gradients. Show which function can still be transformed across an XLA compilation boundary. | Both | 3 |
| Custom Derivatives | Stabilize a derivative with `composite(f).with_jvp(...)`. Compare `with_vjp`, residuals and symbolic zeros. Show the forward mode error with a VJP-only rule. | Both | 3 |
| Rematerialization | Use `saved_residuals` to compare `rematerialize` policies, named tags and a custom policy. Demonstrate offloading only on a supported path. | Both | 3 |
| Differentiation and Sharding | Read gradient shardings and inspect communication for partitioned and unreduced values, including a `shard_map` example. | XLA | 4 |

### Batching

| Guide | What the reader will do | Path | Stage |
|---|---|---|---|
| Batching | Set input and output `BatchAxis` values, replicate weights, name an axis and check per-example gradients against a loop. | Both | 2a |
| Batching Rules and Limits | Batch control flow, change a policy and explain a rejected axis or effect. | Both | 4 |

### Compilation

| Guide | What the reader will do | Path | Stage |
|---|---|---|---|
| Just-In-Time Compilation | Call `ryft::xla::jit` twice and force a miss with a different specialization. Inspect dispatch statistics, the miss reporter, static inputs and donation. | XLA | 2a |
| Staging and Ahead-of-Time Compilation | Contrast `stage`, `compile` and `jit` entry points. Identify tracing, lowering, compilation and execution in each. Inspect intermediate output and check `execute_async` completion. | XLA | 3 |
| Dynamic Shapes and Padding | Bound dimension variables, bucket and pad variable-length sequences and mask padding. Compare results and compilation counts across extents. | XLA | 3 |
| Compilation Cache | Separate in-memory reuse from a persistent cache hit in another process. List cache settings, compatibility checks, trusted storage and invalidation. | XLA | 3 |
| Exporting Functions | Export with `Session::export_staged_function`, serialize and reload the supported representation. Explain StableHLO portability limits and why an executable cache entry serves a different purpose. | XLA | 4 |

### References

| Guide | What the reader will do | Path | Stage |
|---|---|---|---|
| Introduction to References | Use array IR values to create, read, update and freeze a reference. Explain views and aliasing with a visible change. | Both | 3 |
| Transforms and References | Differentiate with respect to contents, carry a reference through `scan` and inspect how state becomes inputs and outputs. Include `jit_statefully` and `shard_map` where supported. | Both | 4 |

### Sharding and Parallelism

| Guide | What the reader will do | Path | Stage |
|---|---|---|---|
| Meshes and Sharded Arrays | Define a mesh and axis types. Inspect local shards after `place`, `reshard` and `constrain_sharding` and check the global result. | XLA | 3 |
| Manual Parallelism with `shard_map` | Use named axes and a collective. Check local versus global shapes and the required participation order. | XLA | 4 |
| Multiple Processes | Start a bounded distributed session, confirm process and device assignments, run one collective and shut down. Document order, timeouts and failure recovery. | XLA | 4 |

### Training

| Guide | What the reader will do | Path | Stage |
|---|---|---|---|
| [Training a Network on XOR](#3-training-a-network-on-xor) | Train a two-layer model, follow the first Adam update and check all four predictions. Move the same loop to eager XLA and compare results. | Both | 2a |
| Optimizers | Walk through `initialize`, `update` and `Optimizable::apply_updates`. Vary a schedule, chain transformations, mask a leaf and check accumulated gradients. | Both | 2a |
| Checkpointing | Round-trip a small model with `save` and `load`. Use `Checkpointer` to resume training with the saved optimizer state, step and random state. Distinguish retention, formats, object storage and weight import. | Both | 2b |
| A Complete Training Loop | Compile and reuse a donated step. Place fixed or bucketed mini-batches, bound prefetch, wait for completed work when timing, checkpoint and verify the next update after resume. | XLA | 3 |
| Models | Run a reduced Inkling 2 model with a fixed seed. Explain layers, parameter paths, tokenization and importer boundaries. Keep release files in a separate opt-in run. | Both | 4 |

### Kernels

| Guide | What the reader will do | Path | Stage |
|---|---|---|---|
| The Kernel Language | Trace `square_samples` through the grid, block mappings, padding, masked store, verification and host interpreter. Break one mapping and explain the diagnostic. | Reference | 2a |
| Using Kernels in Programs | Use a verified definition in a traced and batched program. Compare qualified compilers. Cover explicit staging, no-input kernels, derivative rules and pure fallbacks. | Compilers | 4 |
| CUDA | Compile with cuTile and inspect its options and toolchain. Separately load and execute a precompiled CUDA artifact and check its result. | Specific | 4 |
| Triton | Check Triton target admission and supported operations, select an option and distinguish lowering from compilation and execution. | Specific | 4 |
| Mosaic GPU | Identify experimental GPU extensions, target constraints, lowering and runtime prerequisites. Show a rejected case. | Specific | 4 |
| Tuning and Ahead-of-Time Bundles | Compare legal schedules with synchronized timing, save a bundle, run it on a matching target and reject an incompatible one. | Compilers | 4 |

### XLA Backend

| Guide | What the reader will do | Path | Stage |
|---|---|---|---|
| Sessions and Platforms | Inspect the target selected by `Session::new`. Use the builder for an explicit platform. Identify devices, the default device and mesh. | XLA | 2a |
| Eager Execution | Compare operation-by-operation dispatch and its cache with a compiled step. Separate first-call and steady-state timing. | XLA | 3 |
| Configuration Flags | Set `XLA_FLAGS` before initialization. Compare per-session and per-function options and check the effect on compilation reuse. | XLA | 3 |
| GPU Memory | Configure an allocator and preallocation, measure live and reserved memory where reported and explain what survives a readback. | XLA | 3 |
| Profile-Guided Optimization | Run the supported collection and optimization phases. Inspect statistics, persist and reload a profile and explain target limits. | XLA | 4 |
| Debugging | Order assertions and `print` effects, install a print sink and inspect StableHLO and optimized programs. State the boundary of host interaction. | XLA | 3 |

### Extending Ryft

| Guide | What the reader will do | Path | Stage |
|---|---|---|---|
| Architecture and Extensibility | Follow one computation through the crate layers. Use the extension map to choose a public interface and find its implementation and checks. | Varies | 2a |
| Custom Calls and Native Code | Register and call a native handler. Explain trusted code, the ABI, memory ownership, completion and error propagation. | XLA | 4 |
| Lowering Rules and Runtime Extensions | Override an operation and a named composite, then show when a runtime provider is needed. Test scope, failure and fallback behavior. | XLA | 4 |
| Writing a Backend | Implement a minimal value, context and one operation family. Run a downstream example and reject an unsupported operation. | Reference | 4 |

### Reference

| Guide | What the reader will do | Path | Stage |
|---|---|---|---|
| Platform Support | Show the evidence for each platform, execution mode, compiler and feature combination. Include hardware requirements, limitations and how to reproduce checks. | Varies | 2a |
| Glossary | Give each Ryft term a short definition, an example and a link to the guide or contract that introduces it. | Varies | 2a |
| Sharp Edges | Reproduce and correct common mistakes with moves, contexts, shape specialization, synchronization, random state, effects and donation. | Varies | 3 |
| Crates | Find a crate by task. Inspect dependencies, feature gates, README and API links. Distinguish public libraries and contributor tools. | Varies | 2b |
| Low-Level Bindings | Follow `mlir/stable_hlo_matmul.rs` from an MLIR context through StableHLO and PJRT to checked host values. Show which resources must outlive each call. | Varies | 4 |
| API Reference | Choose the API for the displayed commit or a released package. Expose coverage, feature profile and the complete downloadable reference. | Varies | 2b |

## 5. Architecture and extensibility

Explain the architecture through the examples. In the training program, changing `Adam` leaves the layers and
the differentiation call intact. Changing the array representation leaves the forward pass intact. In the
kernel example, moving to a device adds verification of target support, compilation and a launch path.
These are independent choices with different obligations.

```text
                  Rust functions and parameter structures
                                     │
                                     ▼
                ryft-core  ·  operations and transforms
                    │                           │
          built-in arrays                  traced program
                    │                           │
           eager or interpreted              ryft-xla
                                         ┌──────┴──────┐
                                      ryft-mlir     ryft-pjrt
                                      lowering      execution

          ryft-kernels  ·  verified definition using core operations
                           │                        │
                    host interpreter         kernel compiler
                                                    │
                                          target-specific result
```

This diagram shows execution choices. The dependency graph is available on Crates. A kernel call can be
part of a traced program. XLA can lower that call through a configured compiler binding. A standalone kernel
can also be verified and interpreted without starting an XLA session.

### Choosing an interface

| Reader's change | Start with | Worked check and guide |
|---|---|---|
| Add a layer | A Rust function and a [parameter structure](crates/ryft-core/src/parameters.rs) | Add a bias and follow its path into the gradient. See Parameter Structures. |
| Change training behavior | [`Optimizer`](crates/ryft-optimizers/src/lib.rs) or [`Schedule`](crates/ryft-optimizers/src/schedules.rs) | Change the learning rate over two updates and verify the state. See Optimizers. |
| Change checkpoint behavior | [`ArrayFormat`](crates/ryft-checkpoints/src/formats.rs) for encoding, [`FileSystem`](crates/ryft-checkpoints/src/filesystems/mod.rs) for storage, [`ParameterHandler`](crates/ryft-checkpoints/src/handlers/parameterized.rs) for parameter conversion or [`PreservationPolicy`](crates/ryft-checkpoints/src/management.rs) for retention | Round-trip one structure and check which saves survive. See Checkpointing. |
| Change a derivative | [`composite`](crates/ryft-core/src/operations/composites) with `with_jvp` or `with_vjp` | Compare a numerical derivative and exercise each promised mode. See Custom Derivatives. |
| Add a primitive | [`Operation`](crates/ryft-core/src/programs/operations.rs), its type rule and the appropriate capability and provider | Follow [`AddOperation` and `Add`](crates/ryft-core/src/operations/arithmetic.rs) from eager execution to tracing. Verify interpretation, replay and supported transforms. See Adding a New Operation. |
| Add a backend | [`Context`](crates/ryft-core/src/contexts.rs), [`Value`](crates/ryft-core/src/programs/values.rs), value types and the operation capabilities it implements | Reuse one function across two contexts, then exercise a missing capability. See Writing a Backend. |
| Run on another XLA platform | A [supported platform](crates/ryft-xla/src/sessions/platforms.rs) and its PJRT plugin, or a client supplied to the session | Check device discovery and execution. Adding a platform to automatic selection also needs feature, loading and selection logic. See Sessions and Platforms. |
| Change XLA lowering | Register a [`LoweringRule`](crates/ryft-xla/src/lowering/rules.rs) with `SessionBuilder::lowering_rule` or `named_composite_lowering_rule`. Inspect [`LowerableOperation`](crates/ryft-xla/src/lowering/operations.rs) when defining operation support. | Inspect the lowered program and compare results with the original rule in a separate session. See Lowering Rules and Runtime Extensions. |
| Compile a kernel | [`KernelCompiler`](crates/ryft-kernels/src/compilation.rs) for a target. For XLA integration, use [`KernelCompilerBinding`](crates/ryft-xla/src/kernels/staging.rs) and a [`KernelCustomCallAdapter`](crates/ryft-xla/src/kernels/mod.rs). | Reject an unsupported definition and compare an admitted result with the interpreter. See Using Kernels in Programs. |
| Supply native execution | A [`RuntimeProvider`](crates/ryft-xla/src/sessions/runtimes.rs) when the execution path needs an additional runtime | Follow the [CUDA integration](crates/ryft-cuda/src/xla/mod.rs) from registration through completion and teardown. See Custom Calls and Native Code. |

Teach composition before introducing a new primitive. A derived operation can still lack an interpreter,
a transform rule or a lowering. Show how unsupported combinations fail and which tests establish the supported
ones. Keep contributor instructions in the [operation skill](.agents/skills/add-or-review-core-operation/SKILL.md).
Give public readers the contract and a downstream example they can build.

Check the architectural claims against normal Cargo dependencies. Within Ryft, `ryft-core` depends only on
`ryft-macros`. Neither `ryft-xla` nor `ryft-kernels` pulls in `ryft-cuda`, `ryft-rocm`, `ryft-triton` or
`ryft-mosaic` as a normal dependency. The facade can select additional integrations. Check each profile in
isolation and link to public API items while the relevant extension guide is still in preparation.

## 6. Executable examples

The unit of verification is the program the reader can copy, with the dependencies and switches the reader
was given. For example, the kernel README is owned by `ryft-kernels`, imports `ryft` and needs only that
dependency with its defaults disabled. Testing that code inside the owning library would exercise a different
dependency graph. [Cargo unifies features](https://doc.rust-lang.org/cargo/reference/features.html#feature-unification)
within a build, so a successful workspace build can conceal a missing feature.

### Files and ownership

```text
docs/
├── book.toml
├── src/
│   ├── SUMMARY.md
│   ├── index.md
│   └── <section>/<chapter>.md
├── examples/
│   ├── cases.toml
│   ├── xor/
│   │   ├── model.rs
│   │   ├── reference.rs
│   │   ├── xla.rs
│   │   └── output.txt
│   └── <example>/
└── theme/
crates/ryft-docs/
├── Cargo.toml
└── src/
    └── main.rs
```

Add `ryft-docs` as an unpublished Rust tool. Keep its dependency graph free of native Ryft libraries. It
prepares examples, invokes Cargo and checks rendered content. It belongs to the contributor workflow. Keep
`docs/examples` as ordinary files outside packaged library sources. A program used only in one README may
live in that README. A shared example has one canonical source under `docs/examples` or an existing example
target. Avoid maintaining a third transcription in a unit test.

Use one case record per executable variant. Record its owner, ordered source files or Markdown block, dependency
entries with features and defaults, required environment, check type, expected result and any places it is
shown. Share named dependency sets where they are identical. Reject duplicate identifiers, stale regions,
ambiguous matches, unregistered Rust blocks and unreferenced cases. Generate the displayed dependency entries
and example download from this record. Compare static README copies with the assembled text, allowing line
ending normalization and a final newline. Offer an explicit local synchronization command. CI checks read-only.

### Assemble, render and test

1. **Assemble once.** Keep the XOR imports, types, functions and fixed input in `model.rs`. Combine it with
   `reference.rs` or `xla.rs`, each with one `main` and any extra imports. Group imports at the top. Both use
   `ryft-optimizers` and disable the defaults of `ryft`. Only the second adds `features = ["xla"]`. Format the program
   with the workspace settings. Supply imports, feature gates, safety comments and fallible entry points.
2. **Include the source.** Use [mdBook includes](https://rust-lang.github.io/mdBook/format/mdbook.html)
   within fenced blocks. For example, `{{#include ../../examples/xor/model.rs:model}}` in `src/training/xor.md`
   selects a named region delimited by `// ANCHOR: model` and `// ANCHOR_END: model`. Check that each region
   occurs exactly once and is present in the assembled file. Keep source markers out of displayed code and downloads.
   Shared code may appear above the choices. Label partial blocks as excerpts. Give each choice a complete program
   and matching Cargo manifest.
3. **Read the delivered text.** Parse Markdown fences and headings in READMEs and extract code and copy
   targets from the built HTML, including inactive tabs. Compare decoded text with the canonical source.
   Check the actual clipboard value in a browser. Catch hidden rustdoc lines, lost generics, stale imports,
   indentation changes, duplicated `main` functions and examples silently omitted by a preprocessor.
4. **Test as a consumer.** Materialize a fresh Rust 2024 binary with an empty `[workspace]`, just the advertised
   dependencies and the complete program as `src/main.rs`. For a proposed change, apply local dependency
   overrides only in the test project. Resolve a lockfile, then use `--locked`. Save the resolved versions.
   Reuse a target directory across compatible cases, with separate directories for different native inputs
   and documentation mode. Run cases separately. Check the built-in graph with `cargo tree` for accidental
   `ryft-xla-sys` or platform dependencies. Never add a dev dependency to rescue a consumer example.
5. **Check the install path.** Before deployment, repeat the published recipes with the exact advertised
   source, pinned revision, features and versions in an empty project. A local path test cannot establish
   that a Git or registry install works. Verify the command, printed result and download together.
6. **Check the result.** Use small deterministic inputs, seeds and meaningful assertions. Compare exact
   shapes, integer values and errors. Declare tolerances for floating-point checks per example. Capture stable
   output into an included text file, and check its relationship to the assertions. Normalize only specified
   variable fields, such as paths. For rendered programs, assert the important operations and types and
   normalize unstable identifiers. Check the shared `energy` definition across core and XLA. Compare the MLIR
   program printed by the builder with the module embedded in the PJRT example, ignoring indentation, then
   run that program and check the resulting squares. Review changes to expected output as part of the same change.

### What counts as evidence

| Check | Required evidence |
|---|---|
| Run | The program actually ran, completed, and passed its assertions. Default for built-in and XLA CPU examples. |
| Check only | The exact program type-checked in the advertised configuration. Label it accordingly. Use a link build when claiming it links. |
| Environment required | Record the hardware, data, toolchain or process count. Compile where possible and run in the matching job. Report an unavailable prerequisite as untested. |
| Expected failure | A matching diagnostic or typed runtime error and a valid neighboring case that succeeds. An unrelated missing import or dependency must fail the check. |
| Excerpt | Match the region to a checked program and provide a link to that complete program. A diagram, transcript or pseudocode block uses a non-Rust language tag. |

Run `cargo test --doc` separately for library examples in the appropriate feature profiles. A `no_run`
doctest proves compilation only. An ignored block or a test that returns early proves nothing about execution.
Document external downloads, expected size, integrity checks, cleanup and required permissions before any
opt-in command. Keep credentials and large model files out of ordinary documentation CI.

## 7. The guide site

Use mdBook 0.5 for a single searchable book. The Introduction is the home page. Its primary navigation leads
to Installation, Quickstart, the JAX migration page and the API reference. Keep chapter paths stable across
sidebar moves. Provide redirects for renamed pages and test deep links. Name the site **Ryft**. Use existing
wordmarks, colors and typography, with a restrained theme that works in both light and dark modes.

### Build and navigation

- Pin a compatible Rust toolchain, mdBook patch release, [mdbook-tabs](https://mdbook-plugins.rustforweb.org/tabs.html),
  [mdbook-katex](https://docs.rs/crate/mdbook-katex/latest) and link checker in one contributor setup.
  Exercise them together on the prototype. Keep local and CI invocations identical.
- Set `[rust] edition = "2024"`. In the [HTML configuration](https://rust-lang.github.io/mdBook/format/configuration/renderers.html)
  set `site-url = "/ryft/"`, point `edit-url-template` at the chapter under `docs/src` and disable playground
  execution with `[output.html.playground] runnable = false`. Preserve copying. The playground lacks the
  dependencies. Use one entry for `index.md` and keep the project prefix in the preview server.
- Build from a clean destination. Assemble the book, downloads and selected rustdoc under a single site root.
  The public base is `https://eaplatanios.github.io/ryft/`. Put the API index at `/ryft/api/`, with a
  direct link to `/ryft/api/ryft/`. Resolve links from their page's actual depth. Test a nested page, the
  site root, search results and the 404 page on a case-sensitive file system.
- Render math at build time and serve the fonts and styles locally. Give symbols a definition and include
  a numerical check where useful. Use fenced `text` for diagrams. Check their width at normal reading size
  and zoom. Use short callouts for prerequisites and failure modes. Comparisons with JAX can use `<details>`.
  Keep essential instructions visible. Avoid additional preprocessors until a real chapter needs one.

### Backend choices

Use **Reference** (the built-in arrays) as the initial choice and **XLA** as the second, with a shared `backend`
key. Give each choice a short note on hover and focus that says what the backend is and what to expect from it. Keep
the problem statement, model and expected result visible above or alongside the choices. Switch the dependency
entries, setup, readback and complete copy or download together. Keep a single presentation on pages that
teach only one path. In particular, built-in tracing and interpretation do not require an XLA session.

The XLA choice uses `Session::new()` wherever automatic selection is appropriate.
[`Platform::Auto`](crates/ryft-xla/src/sessions/platforms.rs) tries enabled CUDA, ROCm, TPU, Neuron, Metal
and MPS clients in that order, skipping failures and clients without addressable devices, then falls back to
CPU. Show `session.target()?.platform_name()` in Sessions and Platforms. A reader who wants a specific device
can use `Session::builder().platform(Platform::Cuda).build()?` with the matching feature. Explain the missing
feature, load and discovery errors this reveals. Use explicit platforms for device-specific instructions.

Use the [accessible tabs pattern](https://www.w3.org/WAI/ARIA/apg/patterns/tabs/). Check labels, selected
state, keyboard navigation, focus, browser history, deep links into inactive panels and independent tab
groups. Prefer a linked section over hiding content when the script fails or a choice is unavailable. Provide
a linear reading order with JavaScript disabled and in print. Test touch layouts, narrow screens, both themes
and code copying. If a plugin cannot preserve those properties, ship ordinary headings with the same content.

### Kernel compiler choices

Start with the interpreter result and the verified definition. Use a separate `kernel-compiler` key only
when the reader has multiple qualified implementations of the same calculation. A compiler choice includes
the exact manifest, target, options, runtime setup and complete call. Keep the comparison to the host result
visible. With only one qualified path show one section. Prefer [`vector_add`](crates/experimental/src/kernels/mod.rs)
as the first comparison after reproducing the case as a public consumer. Use the signal example for teaching
masking even when a target cannot admit it.

| Path | What to show | Evidence required for a device example |
|---|---|---|
| cuTile | [`kernels/cutile.rs`](crates/ryft/examples/kernels/cutile.rs), `ryft` features `cutile` and `cuda-13`, `CuTileCustomCallAdapter` and the CUDA runtime. The [Rust lowering](crates/ryft-cuda/README.md) uses CUDA 13.3 or newer `tileiras`, matching `ptxas` and `libnvvm`. Show `RYFT_CUTILE_TILEIRAS` for explicit selection. Python is unnecessary. | Record tool and device identities. Compile and launch, then compare with the interpreter. Keep loading a precompiled image separate from installing a compiler. |
| Triton | [`ryft-triton`](crates/ryft-triton/README.md), a compiler-enabled native archive for the target, `TritonCustomCallAdapter` and the matching CUDA or ROCm launch path. Start with static dense F32 inputs. | Verify the specific target, compilation and actual hardware result separately. Validate each architecture and runtime combination before advertising it. |
| Mosaic GPU | [`ryft-mosaic`](crates/ryft-mosaic/README.md), its GPU target, `MosaicGpuCustomCallAdapter` and PJRT execution. Label the path experimental. | Require a compatible GPU and matching plugin. Keep compiler-specific extension operations on the dedicated page. |

Follow the [staging API](crates/ryft-xla/src/kernels/staging.rs) used in the program being taught. A traced
kernel call can use a session binding. The cuTile example demonstrates `context.call_kernel`. Show the
appropriate `context.stage_kernel_with_*` method for custom derivatives or a pure fallback. A device comparison must
verify that a fallback did not satisfy the test. Extend the lesson with
[paged decode](crates/ryft/examples/kernels/paged_decode/main.rs).
A zero query gives equal weights to 19 live values. The result `(16 × 1 + 3 × 20) / 19 = 4` lets a reader
check the page table, tail mask and split reduction independently of timing.

Make the safety argument visible at every unsafe boundary. For example,
[`ryft_cuda::xla::runtime_provider`](crates/ryft-cuda/src/xla/mod.rs) requires control over every program
submitted through the session, including clones and restored artifacts. Explain how the caller establishes
trust in native code, buffer bounds, alignment, aliasing, lifetimes and completion and excludes graph capture
in shared contexts through teardown. Metadata checks alone cannot establish these properties. Link to the
specific contract of each runtime. Avoid turning setup for trusted examples into a general-purpose loader.

### Platform Support

Keep one table backed by test results. Identify the commit, Cargo features, target, plugin and native archive,
driver and compiler where applicable, device, example and command. Report separate evidence for building,
lowering, compilation, eager execution, compiled execution, sharding, effects, profiling and kernel launches.
Give each cell an outcome such as **passed**, **failed**, **untested** or **unsupported**, with a diagnostic
or limitation where appropriate. Mark experimental status independently. Invalidate affected results when the
implementation, compiler, native archive or plugin changes. Keep historical results labeled by their inputs.

- For a required run assert the actual platform, participating devices, execution of the expected code path,
  completion and numerical result. A skipped test, a zero test count or automatic fallback cannot qualify it.
  Use a successful completion record from inside the guarded path. Include switches such as
  `RYFT_PJRT_RUN_CUTILE_KERNELS=1`, `RYFT_PJRT_RUN_TRITON_KERNELS=1` or `RYFT_PJRT_RUN_MOSAIC_GPU_KERNELS=1`
  where the [integration cases](crates/experimental/src/kernels/mod.rs) require them.
- Separate XLA on ROCm, producing a Triton HSACO artifact and launching it on AMD hardware. Likewise, the
  Mosaic TPU dialect alone establishes no device compiler path. Track Metal and MPS independently. MPS has
  one device and rejects `shard_map` regions. Never infer device execution from the existence of a Cargo feature.
- Keep ordinary host and CPU tutorials available independently of optional hardware. A failed required device
  case blocks publication of the affected claim. Give readers an explicit host alternative where one exists.

## 8. API reference and packaging

### Public API and feature coverage

Give [`ryft-core`](crates/ryft-core/src/lib.rs) a crate overview with a topic map and one example using
its own paths. Give [`ryft-macros`](crates/ryft-macros/src/lib.rs) an index of `Parameter`, `Parameterized`,
`Operation`, `capability`, `kernel`, `mermaid` and `sources_sha256` with their distinct purposes. Keep the
facade's short overview and links to the crates that define the APIs. Add guide links once the target is live.
Use rustdoc links for items inside rustdoc. Check the book's rendered API links independently.

Derive the public library set from `cargo metadata --locked --no-deps --format-version 1`. Include publishable
library and procedural macro targets. Exclude contributor binaries, test crates and `ryft-docs`. Record a
reviewed feature profile and check it against metadata on every run. Start with defaults plus these features.

| Package | Additional features in the reference |
|---|---|
| `ryft` | `cutile` |
| `ryft-checkpoints` | `xla`, `object-store`, `zarr` |
| `ryft-cuda` | `xla`, `cutile` |
| `ryft-mosaic`, `ryft-rocm`, `ryft-triton` | `xla` |
| `ryft-xla-sys` | `triton` for the compiler interface. Exclude `generate-bindings` and its build dependencies. |

Keep the default `safetensors` feature of models and checkpoints. In the combined build `ryft/cutile`
enables the cuTile compiler and `ryft-triton` enables `ryft-xla-sys/triton` transitively. Declare each
package's own choices explicitly when building it alone. Never use `--all-features` as a substitute for
the profile. Test defaults and host-only imports separately from this reference build.

### Documentation mode and native code

The [native build script](crates/ryft-xla-sys/build.rs) returns early when `DOCS_RS` is present. The seven
[plugin path functions](crates/ryft-xla-sys/src/lib.rs) use `env!` at compile time. With `cuda-13` enabled the
missing `RYFT_PJRT_PLUGIN_CUDA_13` fails even `cargo check`. Keep plugin features out of the initial profile
until the following contract passes.

1. Emit [`cargo:rerun-if-env-changed=DOCS_RS`](https://doc.rust-lang.org/cargo/reference/build-scripts.html#rerun-if-env-changed)
   before the early return. In documentation mode supply inert values for each enabled `RYFT_PJRT_PLUGIN_*`
   variable from the same mapping used for real builds. Preserve source revision constants. This path must
   never fetch, generate bindings, run Bazel, link or load native code.
2. Exercise the default, individual plugin and combined documentation profiles without native artifacts.
   Check that the appropriate loader pages exist. Exercise both directions of switching modes in a reused
   target directory on a supported runner. Verify that the real path still selects and loads its actual plugin.
   **Unset** `DOCS_RS` for normal builds and tests. Setting it to `0` still selects documentation mode.
3. Add `cuda-12`, `cuda-13`, `rocm-10`, `tpu`, `neuron`, `metal` and `mps` to the profiles of `ryft`,
   `ryft-checkpoints`, `ryft-xla`, `ryft-pjrt` and `ryft-xla-sys`. Add both CUDA features to `ryft-cuda`,
   `cuda-13` to `ryft-triton` and `rocm-10` to `ryft-rocm`. Treat this as API visibility only. Check actual
   runtime combinations one at a time.
4. Keep the build script environment separate from rustdoc's `cfg(docsrs)`. Test feature labels on the
   [pinned toolchain](rust-toolchain.toml) and in the [docs.rs build environment](https://docs.rs/about/builds).
   Scope any nightly-only attributes to the documented crate and declare the conditional configuration where
   needed. Never require nightly or a native plugin to read a feature-gated contract.

### Two artifacts from one source

Use a clean output directory and **one Cargo invocation per artifact** so rustdoc builds coherent navigation,
search and implementor indexes. Run `DOCS_RS=1 cargo doc --locked --lib --no-deps` with an explicit `-p`
per package and package-qualified features. Record the commit, toolchain, target, resolved features and
uncompressed size. Check the crate list, representative gated items and search in each result.

[GitHub Pages limits the published site to 1 GB](https://docs.github.com/en/pages/getting-started-with-github-pages/github-pages-limits).
The initial profile without plugin features gives the following planning measurements on macOS arm64. These
are sums of file sizes under fresh rustdoc output directories, before adding the book. Repeat the measurement
on the deployment runner after every build.

| Artifact | Libraries | Measured bytes | Destination |
|---|---|---:|---|
| Complete reference | All 15 public libraries, including `ryft-mlir` | 1,354,052,776 | Downloadable build artifact with a manifest and checksum |
| Pages reference | 14 public libraries, excluding the standalone `ryft-mlir` target | 632,369,465 | `/ryft/api/` alongside the book |

Omitting the standalone MLIR documentation target leaves the dependency and facade features enabled. Build
this set directly. Removing files from a complete build leaves stale search entries and links. Measure the
**whole assembled site** against a conservative 900,000,000-byte budget, including assets, redirects and
downloads served from Pages. Exceeding the budget blocks deployment. Never silently delete a crate or trim
an index to fit.

Explain coverage at the API index. For MLIR link to source at the displayed commit, give the local build command
and offer the complete matching artifact. Pull request previews can use temporary CI downloads with a
sign-in and retention notice. For public deployments, attach the archive and checksum to a dedicated
documentation prerelease with commit-specific filenames. Verify anonymous access before switching the site.
Keep the current and rollback artifacts. Use a versioned
[release asset](https://docs.github.com/en/repositories/releasing-projects-on-github/about-releases) for
published releases and check the compressed size against the asset limit. A link to a released API always
names the package version. Never silently send a reader of the development guide to `latest`.

Deny broken and private intra-doc links and redundant explicit links in both builds. Track the two invalid HTML
warnings for `Name` and `ValueRange` in generated `ryft-xla-sys` bindings by file and diagnostic. Correct them
through the [generator workflow](.agents/skills/upgrade-xla/SKILL.md). Until then, reject other warnings and
changes to that list. Keep generated bindings untouched by hand. Remove the exception and deny all warnings
when regeneration clears it.

### Released packages

- Set each publishable package's `homepage` to the live guide and `documentation` to its own docs.rs page.
  The [workspace documentation field](Cargo.toml) names the facade. Only the facade should inherit it.
  Add [`package.metadata.docs.rs`](https://docs.rs/about/metadata) with each library's tested features.
  Test the packaged source one library at a time with the docs.rs target and toolchain, prepared dependencies,
  no network access during the build and no other workspace members enabling features.
- Run `cargo package --locked --no-verify` with an explicit package list in a clean checkout. Inspect each
  archive's normalized manifest, README, licenses and `NOTICE`. Confirm that the facade's `../../README.md`
  is present at the normalized path. Compare packaged README text with its source. Follow the
  [README link guidelines](.agents/documentation-guidelines.md#readme-files) and check the rendered links against
  the destination packages' headings, their archived source files and public repository revisions. Check that
  the logos render in both themes and verify examples and license links on GitHub and the registry.
- Packaging proves file inclusion. Also build the unpacked crates and run their consumer recipes against a
  staged registry or the actual released dependencies. Check install order, coordinated version requirements,
  public docs.rs builds and the published package links. Never claim a successful release from a local
  workspace build alone.

## 9. Delivery and verification

### Milestones

| Stage | Work | Exit criterion |
|---|---|---|
| 0. Prove the workflow | Build a private prototype of the Introduction, Training a Network on XOR, The Kernel Language and Sessions and Platforms. Use the real XOR and signal programs, a nested API link, math, a diagram and both backend choices. | A clean checkout produces a usable preview under `/ryft/`. A deliberately broken example, feature, fragment and copy target each fail the intended check. Measure time, memory, disk, site size and the cost of a cold native build. |
| 1. Establish the contracts | Land the example tool, documentation-mode fix, API profiles, crate overviews, package checks and CI without deployment. Correct misleading READMEs, native setup and contributor instructions. | Host and CPU consumers pass, both API artifacts build, the package inventory agrees with Cargo, every remaining example has an explicit check and only the documented generated warnings remain. |
| 2a. First publication | Deliver the first 18 chapters, including the standalone XOR tutorial. Finish the root README and the lessons for core, kernels, XLA and optimizers. Publish the selected API, full download and contributor workflow. | A new reader can install, train XOR, explain an update, batch a calculation, compile and reuse a function and identify the actual device. All public navigation works. Enable Pages deployment. |
| 2b. Complete the launch set | Add the eight remaining launch chapters and finish the README work for every package. Link module overviews to live guides. | The 26 chapters cover the first checkpoint round trip and the route from tracing to execution. Every README passes the teaching and consumer checks. |
| 3. Core guides | Add 18 chapters on practical transforms, placement, compilation, references, debugging, training and related topics. | A reader can run the compiled loop, interrupt it, restore the saved state and reproduce the next update. The host kernel, cache and multi-device lessons have reproducible checks. |
| 4. Advanced guides | Add 21 chapters, including the extension implementations, low-level bindings, distributed execution and qualified compiler paths. | Each published claim links to a public contract and evidence for the demonstrated target. Keep any unverified recipe out of the live navigation until its checks pass. |
| 5. Releases | Run on each supported release line as soon as packages are ready, independently of the writing schedule. Verify the registry, version selector, downloads, docs.rs and rollback. | An empty project can follow the released installation page using registry packages and reach the matching version of each API. |

Keep lasting authoring conventions in the [documentation guidelines](.agents/documentation-guidelines.md).
For each chapter, start with the runnable example or reference data. Verify the result, write the explanation,
test one meaningful variation or failure, then check the final reading and copying experience. Land the source,
example, assertions, navigation, links and support evidence together. Update the affected documentation with
changes to APIs, defaults, target support or native dependencies.

### Continuous checks

Run a dedicated `.github/workflows/docs.yaml` workflow on pull requests and pushes to `main`. Include changes to workspace
metadata, dependencies, toolchains, assets, build scripts and workflow configuration. Keep unrelated
workspace test suites outside this workflow. Give contributors the same entry points in `CONTRIBUTING.md`.
The following commands are the interface to implement in `ryft-docs`.

| Local command | Required result |
|---|---|
| `cargo run --locked -p ryft-docs -- check host` | Validate the inventory, examples, dependency graphs, README copies, formatting and expected failures without native downloads. |
| `cargo run --locked -p ryft-docs -- check xla-cpu` | Verify the native inputs, run CPU consumers and check results and platform selection. Run the appropriate library doctests with native support. |
| `cargo run --locked -p ryft-docs -- check api` | Build both rustdoc sets in isolated directories, check headers, features, links, warnings, package contents and output manifests. |
| `cargo run --locked -p ryft-docs -- build` | Assemble a clean site from matching inputs. Check the generated book, example downloads, API destinations, size and version labels. |
| `cargo run --locked -p ryft-docs -- serve` | Preview the assembled site locally under the deployed prefix with the same navigation and assets. |

Support selecting a single case for local iteration. Keep the complete checks in CI. Start potentially expensive
local checks with a 600-second timeout per command. Separate slow external checks from local correctness.

**Native inputs.** Check the [archive and plugin selection rules](crates/ryft-xla-sys/README.md) against the
[artifact workflow](.github/workflows/build_ryft_xla_sys.yaml). Resolve the exact target, revisions, enabled
features and expected digests before invoking Cargo on a native case. A normal XLA CPU case uses a CPU
archive. On Linux, `triton` with a supported GPU feature selects a GPU archive. Separate those cache entries.
Key extracted inputs by verified identity and target. Include the Rust toolchain, lockfile, build mode and
feature profile in compiled caches. Measure hosted runner limits before tuning parallelism.

A supplied `RYFT_XLA_SYS_ARCHIVE` bypasses normal download validation. Verify overrides independently before
use. A missing or mismatched archive should produce an actionable diagnostic in CI and stop the affected job
before an implicit Bazel build. Keep the built-in checks running. Explain the normal download, local override
and explicit source build separately in Installation. Provide plugin and runtime library checks for readers
who enable an accelerator. Keep the full set of environment variables in the native README.

**Rendered output.** Build with warnings checked. Use `lychee` for local paths and a fragment-aware check
against the assembled HTML. Test file and directory URLs, relative links, redirects, case, duplicate IDs,
encoded item names, re-exports, in-page anchors, search results, images and downloads. Resolve the site's own
absolute URLs to the preview. Validate repository paths separately. Break an item name while keeping its page
and confirm the fragment check fails. Run browser checks for keyboard and mobile navigation and copying.
Check external links on a schedule and before releases with bounded retries. Report persistent failures.

**Publication.** Pull requests get downloadable previews and read-only build permissions. Keep hardware
jobs on explicitly provisioned runners and run trusted code there. Never provision paid devices as a side
effect of building a guide. On `main` require passing host, CPU, book, API, package and applicable platform
checks for the same commit. Upload the checked artifacts once. Isolate the release asset upload in a trusted job with
`contents: write` and verify its input digest. Give the
[Pages deployment job](https://docs.github.com/en/pages/getting-started-with-github-pages/using-custom-workflows-with-github-pages)
only the permissions it needs, including `pages: write` and `id-token: write`. Publish through the
`github-pages` environment. Serialize deployments and reject stale runs. Smoke-test the public entry page,
nested chapter, search, dependency download, API link and full reference. Retain the previous verified
bundle for rollback. A failed build leaves the last good site live.

### Version policy

The default site identifies the verified `main` commit it documents. Generate pre-release Git dependencies
with that same full revision for every Ryft crate. Test the generated manifest from a clean consumer.
Keep README examples on crates.io dependencies and link to the verified installation recipe. Avoid
embedding a commit's own hash in a tracked file. If an archive for new native inputs is unavailable, retain
the previous deployment. Never pair new guide text with an older executable revision.

At release, publish the tagged book with exact package versions, versioned docs.rs links and a matching
complete reference archive. Include the current release in the selector alongside development. Keep a bounded
set of guide versions within the site budget. Retain older books and reference archives with their releases,
including a manifest for offline use. Link to the same chapter when it exists and to a labeled version index
otherwise. A reader must always be able to tell which code a command will install.
