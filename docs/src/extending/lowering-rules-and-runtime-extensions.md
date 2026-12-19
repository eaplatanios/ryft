# Lowering Rules and Runtime Extensions

Before XLA compiles a program, the XLA backend translates it into StableHLO, the operation set that XLA compiles. This
step is called _lowering_, and every operation and composite has a built-in lowering. A _lowering rule_ replaces the
lowering of one operation, or of one named composite, in one session. Use one when XLA can already express what you
want, but you want a different StableHLO sequence than the built-in one, for example a fused operation that a platform
compiles better.

This chapter overrides the `abs` operation and a named composite in one session, prints the StableHLO operations of
the lowered programs, and compares the results with a second session that has no rules. It then shows a rule that
declines a call and a rule that fails, and ends with the cases that need native code instead of a rule. It assumes
[Sessions and Platforms](../xla/sessions-and-platforms.md) and the composites of
[Custom Derivatives](../differentiation/custom-derivatives.md). It applies to the XLA backend only.

## Example

The only dependency is `ryft` with its `xla` feature. The program uses the `energy` function of the
[Introduction](../index.md), which sums the squares of its samples:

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

On the CPU, `cargo run` prints the following:

```text
{{#include ../../examples/lowering/rules_output.txt}}
```

## How Lowering Rules Work

### Seeing the Lowered Program

`jit` and `compile` stage, lower and compile a function in one call and do not return the lowered program. The
`lower_and_run` helper performs the same steps one at a time through
[`StagedFunction`](../api/ryft/struct.StagedFunction.html). `StagedFunction::stage` traces the function for one input
type into a _program_, the recorded sequence of operations. `CompilationOptions::new(session.mesh([])?)` places it on
one device. `staged.lower(session)` lowers it with the rules of that session, and
[`lowered_program()`](../api/ryft/struct.LoweredFunction.html#method.lowered_program) returns the
[`LoweredProgram`](../api/ryft_xla/compilation/programs/struct.LoweredProgram.html), whose `stable_hlo()` method
returns the module as text. The helper prints only the names of its StableHLO operations. Print the whole string to
see the types and the sharding of every value as well.

The same function lowered in two sessions can produce two different modules, so inspect the module of the session
that will run it. [Debugging](../xla/debugging.md) shows other ways to look at the programs that XLA receives.

### Overriding an Operation

[`SessionBuilder::lowering_rule`](../api/ryft_xla/sessions/struct.SessionBuilder.html#method.lowering_rule) registers
a [`LoweringRule`](../api/ryft_xla/lowering/rules/trait.LoweringRule.html) under an operation name. Each built-in
operation exports its name as a constant, such as `ABS_OPERATION_NAME`. When the session lowers an instruction with
that name, it calls the `lower` method of the rule instead of the built-in lowering.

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

Ryft does not check that a rule computes what the operation means. Here, the comparison covers three inputs, which is
a test and not a proof. Values such as `NaN` and negative zero are worth testing for `abs`, and this guide did not test
them.

### Replacing a Named Composite

A _named composite_ is a composite whose [`CompositeKey`](../api/ryft/struct.CompositeKey.html) names the computation
that its body performs. The key has a name and a version, here `guide.energy` version 1. `with_named_composite`
attaches the key and a rule for the output type, which drops the first dimension. Without a lowering rule, the call
lowers its body, so the built-in session emits the `multiply`, `constant` and `reduce` of `energy`.

[`SessionBuilder::named_composite_lowering_rule`](../api/ryft_xla/sessions/struct.SessionBuilder.html#method.named_composite_lowering_rule)
registers a rule under a composite name, in place of any rule that the session held for it, including a built-in one.
For each call, the session first asks the rule's
[`replacement`](../api/ryft_xla/lowering/rules/trait.LoweringRule.html#method.replacement) method for a
[`CompositeReplacement`](../api/ryft_xla/lowering/rules/enum.CompositeReplacement.html). The method sees the key,
the input and output types and the target platform, so a rule can accept only the versions and shapes it implements.

| `replacement` returns | Lowering |
|---|---|
| `Ok(CompositeReplacement::None)` | The body, as if no rule were registered |
| `Ok(CompositeReplacement::Optional)` | The rule's `lower`. The body remains an equivalent substitute. |
| `Ok(CompositeReplacement::Required)` | The rule's `lower`. The body must not replace it. |
| `Err(error)` | None. The lowering fails with `error`. |

`EnergyAsDot` returns `Optional` for rank-1 inputs, and its `lower` method emits a single `dot_general` of the samples
with themselves. The custom session prints `dot_general` and the same energy as the body.

The difference between `Optional` and `Required` matters in eager execution. According to the source, eager execution
can replay the body of a call whose inputs have more specific types than the types at which the call was staged. It
replays the body for `None` and `Optional`, and reports an error for `Required` that suggests executing the compiled
program instead. This guide did not run that case.

### Declining and Failing

`EnergyAsDot` declines rank-2 inputs by returning `None`. The `2x3` input holds three signals of two samples, one in
each column, and `energy` sums over the first dimension, so it returns one energy for each column, $(-2)^2 + 1^2 = 5$
for the first. These energies come from the body, and the output shows its `multiply`, `constant` and `reduce`.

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

- The tests of
  [`ryft-xla/src/sessions/mod.rs`](https://github.com/eaplatanios/ryft/blob/main/crates/ryft-xla/src/sessions/mod.rs)
  register operation and named composite rules and check the lowered modules, including rules that require their
  replacement.
- [`ryft-xla/src/lowering/rules.rs`](https://github.com/eaplatanios/ryft/blob/main/crates/ryft-xla/src/lowering/rules.rs)
  describes the rule contract and `CompositeReplacement`.
- [Custom Calls and Native Code](custom-calls-and-native-code.md) writes a native handler and the provider that
  registers it.
