# Lowering Rules and Runtime Extensions

The energy of $(-2, 0, 3)$ is 13 whether you sum the squared samples or take their dot product. How do you get XLA to
compile the dot product for this signal while leaving the mean square, $13 / 3$, alone?

Before XLA compiles a program, the XLA backend translates it into StableHLO. This step is called _lowering_. A _lowering
rule_ replaces the lowering of one operation or one named composite in one session. Use one when XLA can already express
the computation and you want a different sequence of StableHLO operations, for example one that a platform compiles
better.

This chapter overrides the `abs` operation and a named composite in one session, prints the StableHLO operations of the
lowered programs and compares the results with a second session that uses the built-in rules. You will see when a rule
can decline a call, when it fails and when you need native code. This chapter assumes [Sessions and
Platforms](../xla/sessions-and-platforms.md) and the composites of [Custom
Derivatives](../differentiation/custom-derivatives.md). It applies to the XLA backend only.

## Example

The only dependency is `ryft` with its `xla` feature. The program uses the `energy` function of the
[Introduction](../index.md), which sums the squares of its samples.

```toml
{{#include ../../generated/lowering-rules.toml}}
```

```rust
{{#include ../../examples/lowering/rules.rs:imports}}

{{#include ../../examples/introduction/energy.rs:energy}}

{{#include ../../examples/lowering/rules.rs:lower_and_run}}

{{#include ../../examples/lowering/rules.rs:abs_rule}}

{{#include ../../examples/lowering/rules.rs:energy_rule}}

{{#include ../../examples/lowering/rules.rs:main}}
```

In the CPU output of `cargo run`, look for `dot_general` just above the energy in the custom session and `divide` just
above the mean square in both sessions.

```text
{{#include ../../examples/lowering/rules_output.txt}}
```

## How Lowering Rules Work

### Seeing the Lowered Program

`compile` prepares an executable for the input types you supply. `jit` creates a dispatcher that waits until `execute`
needs a version for its inputs. To inspect the program before compilation, `lower_and_run` takes the steps one at a time
through [`StagedFunction`](../api/ryft/struct.StagedFunction.html).

`StagedFunction::stage` traces the function for one input type into a _program_, the recorded sequence of operations.
`CompilationOptions::new(session.mesh([])?)` selects one device. `staged.lower(session)` lowers the program with the
rules of that session, and [`lowered_program()`](../api/ryft/struct.LoweredFunction.html#method.lowered_program) returns
the [`LoweredProgram`](../api/ryft_xla/compilation/programs/struct.LoweredProgram.html). Its `stable_hlo()` function
returns the module as text. The helper extracts operation names from the printed lines. Add `println!("{module}");` just
after `let module = ...;` to see the types, attributes and any sharding annotations as well.

The same function lowered in two sessions can produce two different modules, so inspect the module of the session
that will run it. [Debugging](../xla/debugging.md) shows other ways to look at the programs that XLA receives.

### Overriding an Operation

[`SessionBuilder::lowering_rule`](../api/ryft_xla/sessions/struct.SessionBuilder.html#method.lowering_rule) registers a
[`LoweringRule`](../api/ryft_xla/lowering/rules/trait.LoweringRule.html) under an operation name. Each built-in
operation exports its name as a constant, such as `ABS_OPERATION_NAME`. When the session lowers an instruction with that
name, it calls the rule's `lower` function.

The [`LoweringRuleContext`](../api/ryft_xla/lowering/contexts/trait.LoweringRuleContext.html) of that call describes
one instruction. It provides the StableHLO values of the inputs, the Ryft types of the inputs and outputs, the block to
append operations to, and the source location to attach to them. `AbsAsMaximum` appends a `negate` and a `maximum`
and returns the result of the `maximum`, one value for each output of the instruction. The output shows the
difference. The built-in lowering emits `abs`, the rule emits `negate` and `maximum`, and both sessions print the same
magnitudes.

The rule belongs to its session. It applies to everything that session lowers, compiled and eager alike, including
nested regions. A temporary variation of the example called `abs` eagerly on an `i32` array placed in the custom
session and received the same error as the compiled call, while the built-in session returned `[2, 0, 3]`. The
analyses that decide what an instruction reads and where it runs do not consult operation rules, so they treat the
instruction like any other `abs`, even if a rule ignores one of its inputs.

Ryft does not check that a rule computes what the operation means. The example checks three finite values. When testing
`abs` on negative zero, compare the sign bits using `to_bits()` because `0.0 == -0.0`. For a `NaN` input, check
`is_nan()` because a `NaN` compares unequal to itself. This guide did not run those two checks.

### Replacing a Named Composite

A _named composite_ has a [`CompositeKey`](../api/ryft/struct.CompositeKey.html) that identifies its computation and
transform rules. The key contains a name, a version and any attributes. Equal keys promise the same computation and the
same rules. The sum of squares and the mean square both use `guide.energy` version 1, so the mean square adds the
attribute `mean = true` to distinguish the two.

`with_named_composite` attaches the key and a rule for the output type. Both bodies reduce axis 0, so the same rule
drops the first dimension for both. Without a lowering rule the session lowers the body. The built-in session emits
`multiply`, `constant` and `reduce` for the energy. For the mean square it also emits the divisor 3 and a `divide`.

[`SessionBuilder::named_composite_lowering_rule`][composite-rule] registers a rule under a composite name, in place of
any rule that the session held for it, including a built-in one. For each call, the session first asks the rule's
[`replacement`](../api/ryft_xla/lowering/rules/trait.LoweringRule.html#method.replacement) function for a
[`CompositeReplacement`](../api/ryft_xla/lowering/rules/enum.CompositeReplacement.html). The answer must depend only on
the key, the input and output types and the target platform. Ryft can ask once during analysis to decide whether to
visit the body and again during lowering. A different answer on the second call could invalidate that analysis.

| `replacement` returns | Lowering |
|---|---|
| `Ok(CompositeReplacement::None)` | The body, as if no rule were registered |
| `Ok(CompositeReplacement::Optional)` | The rule's `lower`. The body remains an equivalent substitute. |
| `Ok(CompositeReplacement::Required)` | The rule's `lower`. The body must not replace it. |
| `Err(error)` | None. The lowering fails with `error`. |

By default `replacement` returns `Optional` for every call registered under the name. Override it when the rule supports
only some calls. `EnergyAsDot` checks the whole key against `guide.energy` version 1 without attributes and the whole
signature against one `f32[3]` input and one `f32[]` output. Only then does it return `Optional`. Its `lower` function
emits a single `dot_general` of the samples with themselves. Both sessions return 13 for this input.

The difference between `Optional` and `Required` matters in eager execution. According to the source, eager execution
can replay the body of a call whose inputs have more specific types than the types at which the call was staged. It
replays the body for `None` and `Optional`, and reports an error for `Required` that suggests executing the compiled
program instead. This guide did not run that case.

### Declining and Failing

Try replacing `key == &energy` with `key.version() == energy.version()` in `replacement`. Registration already checks
the name. Ignoring the attributes lets the mean square match too. Look for `dot_general` above the custom mean square.
It drops the division, so the program prints `[13.0]` and fails the assertion on `mean`. Restore the whole key
comparison. The rule now returns `None` for that call, the `divide` stays in the module and both sessions return
`4.3333335`.

The rank-2 input gives the opposite test. The key matches, but the types differ. The `2x3` matrix holds three signals of
two samples, one in each column. The rule declines the call and the body sums over the first dimension, so it returns
one energy for each column, $(-2)^2 + 1^2 = 5$ for the first.

An operation rule cannot decline. When `lower` returns an error, the lowering fails with that error and does not fall
back to the built-in lowering, as the integer input shows. A rule that wants the built-in lowering for some inputs
calls [`lower_default`](../api/ryft_xla/lowering/contexts/trait.LoweringRuleContext.html#tymethod.lower_default) on
its context. A temporary variation that called `lower_default` whenever `AbsAsMaximum` failed returned `[2, 0, 3]` for
the integer input.

An error from `replacement` does not fall back either. In another variation, a rule whose `replacement` always returned
an error with the reason `broken` made the energy call fail with ``cannot lower `guide.energy`: broken``.

```text
               call of a named composite
                         │
                         ▼
          rule registered under its name? ── no ──► lower the body
                         │ yes
                         ▼
     rule.replacement(key, types, target platform)
       ├─ Ok(None) ─────────────────────────────► lower the body
       ├─ Ok(Optional) or Ok(Required) ─────────► rule.lower(context)
       └─ Err(error) ───────────────────────────► lowering fails
```

[`LoweringOptions`](../api/ryft_xla/lowering/programs/struct.LoweringOptions.html) accepts the same two kinds of rules
through `with_lowering_rule` and `with_named_composite_lowering_rule`, for code that lowers a program without a
session.

### When a Rule Is Not Enough

A rule can only emit StableHLO, so XLA must know how to compile everything it emits. When the work needs native code
that XLA does not have, such as a CUDA kernel or a host library, the program calls a native handler through a custom
call, and the session needs a runtime provider that registers the handler and prepares every execution.
[Custom Calls and Native Code](custom-calls-and-native-code.md) writes both. A rule that emits a custom call records
this need with `add_runtime_requirement` on its context, and the session initializes the matching provider before it
compiles, loads or executes the program. The
[CUDA integration](custom-calls-and-native-code.md#following-the-cuda-integration) shows why a provider is more than a
registration. It loads a driver and a kernel launcher and keeps the launcher alive through every execution, and none
of this fits in StableHLO.

## Further Examples

- The tests of [`ryft-xla/src/sessions/mod.rs`][session-tests] register operation and named composite rules and check
  the lowered modules, including rules that require their replacement.
- [`ryft-xla/src/lowering/rules.rs`][rules] describes the rule contract and `CompositeReplacement`.
- [Custom Calls and Native Code](custom-calls-and-native-code.md) writes a native handler and the provider that
  registers it.

[composite-rule]: ../api/ryft_xla/sessions/struct.SessionBuilder.html#method.named_composite_lowering_rule
[session-tests]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-xla/src/sessions/mod.rs
[rules]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-xla/src/lowering/rules.rs
