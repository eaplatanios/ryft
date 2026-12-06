//! Emits the rematerialization (i.e., gradient checkpointing) cases of the differential harness, which compare Ryft's
//! [`rematerialize`] with JAX's [`jax.checkpoint`](https://docs.jax.dev/en/latest/_autosummary/jax.checkpoint.html).
//!
//! Every case differentiates one rematerialized function of `x: f32[2, 3]` and `w: f32[3, 2]`, and of stacked layers
//! `f32[2, 2, 2]` for the scan cases, whose arithmetic is exact in `f32` (i.e., dot products, products, and sums of
//! small integers), so that both frameworks must produce identical values. Each case records its output, its
//! Jacobian-vector product, and its input gradients, which are computed eagerly on core [`Array`]s, together with
//! the values that reverse mode differentiation saves, which [`saved_residuals`] reports. The saved values are encoded
//! numerically as their count and as their element counts and bit widths, sorted by element count and then by bit
//! width, because the two frameworks report them in different orders and describe their sources differently. The
//! StableHLO module of each case is the XLA lowering of the staged output and gradients, whose recomputation must sit
//! behind an optimization barrier.

use std::collections::BTreeMap;
use std::error::Error;

use ryft_core::{
    Add, Array, ArrayOperation, ArrayType, Broadcast, Compare, ComparisonDirection, Condition, DataType, DomainTracer,
    Dot, DotDimensionNumbers, DotsSavable, DotsWithNoBatchDimensionsSavable, EverythingSavable, Memory, Mul,
    NothingSavable, ProgramError, Reduce, ReductionKind, SaveAndOffloadOnlyTheseNames, SaveAnyNamesButThese,
    SaveFromBothPolicies, SaveOnlyTheseNames, SavedResidual, ScanOptions, StaticShape, StopGradient, Tag, Tracer,
    TracingContext, Typed, ValueProjection, ZeroLike, composite, differentiate_at, rematerialize, saved_residuals,
    scan,
};
use ryft_xla::{ArrayTracer, ProgramLoweringExtension, ProgramLoweringOptions, Session, TracedProgram, trace};

use super::{DifferentialObservation, SCHEMA};

// TODO(eaplatanios): Review this module.

/// Tracer over which the bodies of the eagerly evaluated rematerialized functions are traced.
type CoreTracer = Tracer<TracingContext<Array, ArrayOperation<Array>>>;

/// Tracer over which the bodies of the rematerialized functions staged for XLA are traced.
type XlaTracer = DomainTracer<Session>;

/// Stable identifiers and emitters of the rematerialization cases, in registry order.
pub(super) const CASES: [(&str, fn() -> Result<DifferentialObservation, Box<dyn Error>>); 20] = [
    ("rematerialization_nothing_saveable", emit_nothing_saveable),
    ("rematerialization_everything_saveable", emit_everything_saveable),
    ("rematerialization_dots_saveable", emit_dots_saveable),
    ("rematerialization_dots_with_no_batch_dims_saveable", emit_dots_with_no_batch_dimensions_saveable),
    ("rematerialization_save_only_these_names", emit_save_only_these_names),
    ("rematerialization_save_any_names_but_these", emit_save_any_names_but_these),
    ("rematerialization_save_from_both_policies", emit_save_from_both_policies),
    ("rematerialization_save_and_offload_only_these_names", emit_save_and_offload_only_these_names),
    ("rematerialization_dots_saveable_call", emit_dots_saveable_call),
    ("rematerialization_dots_saveable_composite", emit_dots_saveable_composite),
    ("rematerialization_dots_saveable_condition", emit_dots_saveable_condition),
    ("rematerialization_dots_saveable_scan", emit_dots_saveable_scan),
    ("rematerialization_dots_saveable_nested_scan", emit_dots_saveable_nested_scan),
    ("rematerialization_dots_saveable_condition_in_scan", emit_dots_saveable_condition_in_scan),
    ("rematerialization_dots_saveable_known_condition", emit_dots_saveable_known_condition),
    ("rematerialization_dots_saveable_known_scan", emit_dots_saveable_known_scan),
    ("rematerialization_dots_saveable_known_composite", emit_dots_saveable_known_composite),
    ("rematerialization_offloaded_known_scan", emit_offloaded_known_scan),
    ("rematerialization_offloaded_carried_scan", emit_offloaded_carried_scan),
    ("rematerialization_nested_policies", emit_nested_policies),
];

/// Returns the dot product dimensions of a matrix multiplication.
fn matrix_multiplication() -> DotDimensionNumbers {
    DotDimensionNumbers::new(vec![1], vec![0], vec![], vec![])
}

/// Returns the dot product dimensions that contract the rows of two matrices pairwise, batching over their rows.
fn row_dot() -> DotDimensionNumbers {
    DotDimensionNumbers::new(vec![1], vec![1], vec![0], vec![0])
}

/// Computes `y = tag(x · w, "dot")`, `z = tag(y ⊙ y, "square")`, and `b = tag(rowwise(z · y), "batched")`, and returns
/// `b ⊙ b`. The body thus contains one dot product without batching dimensions, one batched dot product, and three
/// tags, which the policy cases select differently.
fn policy_body<V: Clone + Dot + Mul + Tag>(x: V, w: V) -> Result<V, ProgramError> {
    let y = x.dot(&w, &matrix_multiplication())?.tag("dot")?;
    let z = y.mul(&y)?.tag("square")?;
    let b = z.dot(&y, &row_dot())?.tag("batched")?;
    b.mul(&b)
}

/// Returns `tag(y ⊙ y, "square")` for `y = tag(x · w, "dot")`, the body of the inner rematerialized function of the
/// nested case.
fn nested_body<V: Clone + Dot + Mul + Tag>(x: V, w: V) -> Result<V, ProgramError> {
    let y = x.dot(&w, &matrix_multiplication())?.tag("dot")?;
    y.mul(&y)?.tag("square")
}

/// Returns `y ⊙ y` for `y = x · w`, the body of the call in the call case.
fn call_body<V: Dot + Mul>(x: V, w: V) -> Result<V, ProgramError> {
    let y = x.dot(&w, &matrix_multiplication())?;
    y.mul(&y)
}

/// Returns `(y ⊙ y, ẏ ⊙ y + y ⊙ ẏ)` for `y = x · w` and `ẏ = ẋ · w + x · ẇ`, the forward mode rule of the composite
/// of [`call_body`] in the composite case.
fn call_jvp<V: Add + Dot + Mul>(x: V, w: V, x_tangent: V, w_tangent: V) -> Result<(V, V), ProgramError> {
    let y = x.dot(&w, &matrix_multiplication())?;
    let y_tangent = x_tangent.dot(&w, &matrix_multiplication())?.add(&x.dot(&w_tangent, &matrix_multiplication())?)?;
    let z_tangent = y_tangent.mul(&y)?.add(&y.mul(&y_tangent)?)?;
    Ok((y.mul(&y)?, z_tangent))
}

/// Returns `t ⊙ t` for `t = y · y`, the `true` branch of the condition case.
fn condition_true_branch<V: Dot + Mul>(y: V) -> Result<V, ProgramError> {
    let t = y.dot(&y, &matrix_multiplication())?;
    t.mul(&t)
}

/// Returns `y ⊙ y ⊙ y`, the `false` branch of the condition case, which contains no dot product.
fn condition_false_branch<V: Mul>(y: V) -> Result<V, ProgramError> {
    y.mul(&y)?.mul(&y)
}

/// Returns the predicate of the condition case, `sum(x) > 0`.
fn condition_predicate<V: Compare + Reduce + ZeroLike>(x: &V) -> Result<V, ProgramError> {
    let total = x.reduce(&[0, 1], ReductionKind::Sum)?;
    total.compare(&total.zero_like()?, ComparisonDirection::GreaterThan)
}

/// Returns `t ⊙ t` for `t = h · layer`, one iteration of the scan case.
fn scan_step<V: Dot + Mul>(hidden: V, layer: V) -> Result<V, ProgramError> {
    let t = hidden.dot(&layer, &matrix_multiplication())?;
    t.mul(&t)
}

/// Returns `broadcast(layer : layer)` of shape `[2, 2]`, which expands the compact sum of the squares of the entries
/// of `layer` (i.e., the dot product that contracts both of its dimensions), the `true` branch of the condition in the
/// condition-in-scan case.
fn expanded_layer_norm<V: Typed<Type = ArrayType> + Broadcast + Dot>(layer: V) -> Result<V, ProgramError> {
    let dimensions = DotDimensionNumbers::new(vec![0, 1], vec![0, 1], vec![], vec![]);
    layer.dot(&layer, &dimensions)?.broadcast_to(StaticShape::new(vec![2, 2]))
}

/// Returns `e + e` for `e = broadcast(layer : layer)`, the `false` branch of the condition in the condition-in-scan
/// case.
fn doubled_expanded_layer_norm<V: Typed<Type = ArrayType> + Add + Broadcast + Dot>(
    layer: V,
) -> Result<V, ProgramError> {
    let e = expanded_layer_norm(layer)?;
    e.add(&e)
}

/// Returns `h ⊙ h + e`, one iteration of the condition-in-scan case for the output `e` of its condition.
fn condition_in_scan_step<V: Add + Mul>(hidden: V, e: V) -> Result<V, ProgramError> {
    hidden.mul(&hidden)?.add(&e)
}

/// Returns `broadcast(c)` of shape `[3, 2, 2]`, which expands the compact value `c: f32[2, 2]` of the cases whose
/// regions carry no gradients.
fn expand<V: Typed<Type = ArrayType> + Broadcast>(c: V) -> Result<V, ProgramError> {
    c.broadcast_to(StaticShape::new(vec![3, 2, 2]))
}

/// Returns `broadcast(wᵀ · w)`, the `true` branch of the known condition case.
fn known_condition_true_branch<V: Typed<Type = ArrayType> + Broadcast + Dot>(w: V) -> Result<V, ProgramError> {
    expand(w.dot(&w, &DotDimensionNumbers::new(vec![0], vec![0], vec![], vec![]))?)
}

/// Returns `e + e` for `e = broadcast(wᵀ · w)`, the `false` branch of the known condition case.
fn known_condition_false_branch<V: Typed<Type = ArrayType> + Add + Broadcast + Dot>(w: V) -> Result<V, ProgramError> {
    let e = known_condition_true_branch(w)?;
    e.add(&e)
}

/// Returns `h + broadcast(layer · layer)`, one iteration of the known scan case.
fn known_scan_step<V: Typed<Type = ArrayType> + Add + Broadcast + Dot>(hidden: V, layer: V) -> Result<V, ProgramError> {
    hidden.add(&expand(layer.dot(&layer, &matrix_multiplication())?)?)
}

/// Returns `broadcast(tag(layer : layer, "compact"))` of shape `[2, 3]`, expanding a scalar saved by the offloading
/// policy of the storage scan cases.
fn expanded_compact_norm<V: Typed<Type = ArrayType> + Broadcast + Dot + Tag>(layer: V) -> Result<V, ProgramError> {
    let dimensions = DotDimensionNumbers::new(vec![0, 1], vec![0, 1], vec![], vec![]);
    layer.dot(&layer, &dimensions)?.tag("compact")?.broadcast_to(StaticShape::new(vec![2, 3]))
}

/// Returns twice [`expanded_compact_norm`], the false branch of the carried storage scan case.
fn doubled_expanded_compact_norm<V: Typed<Type = ArrayType> + Add + Broadcast + Dot + Tag>(
    layer: V,
) -> Result<V, ProgramError> {
    let e = expanded_compact_norm(layer)?;
    e.add(&e)
}

/// Returns `(x · w) ⊙ Σₖ eₖ` for the expansion `e` of the cases whose regions carry no gradients.
fn known_region_output<V: Dot + Mul + Reduce>(x: V, w: V, e: V) -> Result<V, ProgramError> {
    x.dot(&w, &matrix_multiplication())?.mul(&e.reduce(&[0], ReductionKind::Sum)?)
}

/// Returns the [`ArrayType`] member of an XLA tracer.
fn project(value: XlaTracer) -> Result<ArrayTracer, ProgramError> {
    Ok(ValueProjection::<ArrayType>::into_projected(value)?)
}

/// Returns the `f32` array of the provided shape and values.
fn array(shape: &[usize], values: &[f32]) -> Result<Array, ProgramError> {
    Array::from_elements::<f32>(ArrayType::new_static(DataType::F32, shape.to_vec()), values)
}

/// Returns the flattened values of `array`, which are exact `f32` values.
fn values(array: Array) -> Vec<Vec<f32>> {
    vec![array.to_f64s().into_iter().map(|value| value as f32).collect()]
}

/// Returns the shared inputs `x` and `w` together with their tangents `ẋ` and `ẇ`.
fn inputs() -> Result<[Array; 4], ProgramError> {
    Ok([
        array(&[2, 3], &[1.0, 2.0, -1.0, 0.0, 1.0, 2.0])?,
        array(&[3, 2], &[1.0, -1.0, 2.0, 0.0, -1.0, 1.0])?,
        array(&[2, 3], &[1.0, 0.0, 0.0, 0.0, -1.0, 1.0])?,
        array(&[3, 2], &[0.0, 1.0, 1.0, 0.0, 0.0, 0.0])?,
    ])
}

/// Records the count of `residuals` together with their element counts and bit widths, sorted by element count and
/// then by bit width.
fn record_residuals(
    observations: &mut BTreeMap<&'static str, Vec<Vec<f32>>>,
    residuals: &[SavedResidual<ArrayType>],
) -> Result<(), Box<dyn Error>> {
    let mut facts = residuals
        .iter()
        .map(|residual| {
            let r#type = residual.r#type();
            let element_count = r#type.element_count()?.ok_or("saved residuals must have static shapes")?;
            Ok((element_count, r#type.data_type().bit_width()))
        })
        .collect::<Result<Vec<_>, Box<dyn Error>>>()?;
    facts.sort();
    observations.insert("residual_count", vec![vec![facts.len() as f32]]);
    observations.insert("residual_element_counts", vec![facts.iter().map(|(count, _)| *count as f32).collect()]);
    observations.insert("residual_bit_widths", vec![facts.iter().map(|(_, width)| *width as f32).collect()]);
    Ok(())
}

/// Inserts into `$observations` the output, the Jacobian-vector product, and the input gradients of the rematerialized
/// function `$function` at the core arrays bound to the identifiers `$input`, for the tangents `$tangent` and the
/// output cotangent `$seed`. They are named `output`, `jvp`, and the input names with a `_gradient` suffix, and every
/// name starts with `$prefix`. The function is called once per transform, because each transform traces a different
/// tracer type.
macro_rules! observe {
    // Evaluates the function under each transform, binding the gradients to the input identifiers.
    (
        $observations:ident,
        $prefix:literal,
        $function:ident,
        ($($input:ident),+),
        ($($tangent:expr),+),
        $seed:expr $(,)?
    ) => {{
        let (output, tangent) = differentiate_at(($($input.clone()),+))
            .jvp(($($tangent),+), |($($input),+)| $function.call(($($input),+)))?;
        let (_, pullback) = differentiate_at(($($input.clone()),+)).vjp(|($($input),+)| $function.call(($($input),+)))?;
        let ($($input),+) = pullback.apply_materialized($seed)?;
        $observations.insert(concat!($prefix, "output"), values(output));
        $observations.insert(concat!($prefix, "jvp"), values(tangent));
        $($observations.insert(concat!($prefix, stringify!($input), "_gradient"), values($input));)+
    }};
}

/// Returns the StableHLO module of the staged output and input gradients of the rematerialized function `$function`
/// of XLA tracers, at the types of the core arrays bound to the identifiers `$input` and the output cotangent `$seed`.
macro_rules! stablehlo {
    // Traces the output and gradients over the input types and returns them as one flat list of arrays.
    ($function:ident, ($($input:ident),+), $seed:ident $(,)?) => {{
        let traced: TracedProgram<($(stablehlo!(@type $input)),+, ArrayType), Vec<ArrayType>> = trace(
            move |($($input),+, $seed)| {
                // The closure inputs are inferred from the input types, so their projection is named explicitly.
                $(let $input = ArrayTracer::into_value($input);)+
                let (output, pullback) =
                    differentiate_at(($($input),+)).vjp(|($($input),+)| $function.call(($($input),+))).unwrap();
                let ($($input),+) = pullback.apply_materialized(ArrayTracer::into_value($seed)).unwrap();
                vec![project(output).unwrap(), $(project($input).unwrap()),+]
            },
            ($($input.r#type().into_owned()),+, $seed.r#type().into_owned()),
        )?;
        traced.to_rendered_mlir("main", &ProgramLoweringOptions::new())?
    }};

    // Names the type of the input `$input`, so that the input structure of the traced program can be spelled out.
    (@type $input:ident) => {
        ArrayType
    };
}

/// Emits the observations and StableHLO module of the rematerialized functions `$core` and `$staged` of `(x, w)`,
/// whose bodies are traced over [`CoreTracer`]s and [`XlaTracer`]s, respectively, for the output cotangent `$seed`.
macro_rules! emit_case {
    // Functions whose output is a vector use the cotangent `[1, -1]`.
    ($case_id:literal, $core:expr, $staged:expr $(,)?) => {
        emit_case!($case_id, $core, $staged, array(&[2], &[1.0, -1.0])?)
    };

    // Functions with any other output use an explicit cotangent.
    ($case_id:literal, $core:expr, $staged:expr, $seed:expr $(,)?) => {{
        let core = $core;
        let staged = $staged;
        let [x, w, x_tangent, w_tangent] = inputs()?;
        let seed = $seed;
        let mut observations = BTreeMap::new();
        observe!(observations, "", core, (x, w), (x_tangent, w_tangent), seed.clone());
        let residuals = saved_residuals(
            |(x, w): (CoreTracer, CoreTracer)| core.call((x, w)),
            (x.r#type().into_owned(), w.r#type().into_owned()),
        )?;
        record_residuals(&mut observations, &residuals)?;
        Ok(DifferentialObservation {
            schema: SCHEMA,
            case_id: $case_id.into(),
            observations,
            staging: None,
            stablehlo: Some(stablehlo!(staged, (x, w), seed)),
        })
    }};
}

/// Emits [`policy_body`] rematerialized with [`NothingSavable`], which saves only the inputs.
fn emit_nothing_saveable() -> Result<DifferentialObservation, Box<dyn Error>> {
    emit_case!(
        "rematerialization_nothing_saveable",
        rematerialize(|(x, w): (CoreTracer, CoreTracer)| policy_body(x, w)).with_policy(NothingSavable),
        rematerialize(|(x, w): (XlaTracer, XlaTracer)| Ok(policy_body(project(x)?, project(w)?)?.into_value()))
            .with_policy(NothingSavable),
    )
}

/// Emits [`policy_body`] rematerialized with [`EverythingSavable`].
fn emit_everything_saveable() -> Result<DifferentialObservation, Box<dyn Error>> {
    emit_case!(
        "rematerialization_everything_saveable",
        rematerialize(|(x, w): (CoreTracer, CoreTracer)| policy_body(x, w)).with_policy(EverythingSavable),
        rematerialize(|(x, w): (XlaTracer, XlaTracer)| Ok(policy_body(project(x)?, project(w)?)?.into_value()))
            .with_policy(EverythingSavable),
    )
}

/// Emits [`policy_body`] rematerialized with [`DotsSavable`], which saves both dot products.
fn emit_dots_saveable() -> Result<DifferentialObservation, Box<dyn Error>> {
    emit_case!(
        "rematerialization_dots_saveable",
        rematerialize(|(x, w): (CoreTracer, CoreTracer)| policy_body(x, w)).with_policy(DotsSavable),
        rematerialize(|(x, w): (XlaTracer, XlaTracer)| Ok(policy_body(project(x)?, project(w)?)?.into_value()))
            .with_policy(DotsSavable),
    )
}

/// Emits [`policy_body`] rematerialized with [`DotsWithNoBatchDimensionsSavable`], which saves only the dot product
/// without batching dimensions.
fn emit_dots_with_no_batch_dimensions_saveable() -> Result<DifferentialObservation, Box<dyn Error>> {
    emit_case!(
        "rematerialization_dots_with_no_batch_dims_saveable",
        rematerialize(|(x, w): (CoreTracer, CoreTracer)| policy_body(x, w))
            .with_policy(DotsWithNoBatchDimensionsSavable),
        rematerialize(|(x, w): (XlaTracer, XlaTracer)| Ok(policy_body(project(x)?, project(w)?)?.into_value()))
            .with_policy(DotsWithNoBatchDimensionsSavable),
    )
}

/// Emits [`policy_body`] rematerialized with [`SaveOnlyTheseNames`] selecting the `square` tag.
fn emit_save_only_these_names() -> Result<DifferentialObservation, Box<dyn Error>> {
    emit_case!(
        "rematerialization_save_only_these_names",
        rematerialize(|(x, w): (CoreTracer, CoreTracer)| policy_body(x, w))
            .with_policy(SaveOnlyTheseNames::new(["square"])),
        rematerialize(|(x, w): (XlaTracer, XlaTracer)| Ok(policy_body(project(x)?, project(w)?)?.into_value()))
            .with_policy(SaveOnlyTheseNames::new(["square"])),
    )
}

/// Emits [`policy_body`] rematerialized with [`SaveAnyNamesButThese`] excluding the `square` tag, which saves the
/// `dot` and `batched` tags.
fn emit_save_any_names_but_these() -> Result<DifferentialObservation, Box<dyn Error>> {
    emit_case!(
        "rematerialization_save_any_names_but_these",
        rematerialize(|(x, w): (CoreTracer, CoreTracer)| policy_body(x, w))
            .with_policy(SaveAnyNamesButThese::new(["square"])),
        rematerialize(|(x, w): (XlaTracer, XlaTracer)| Ok(policy_body(project(x)?, project(w)?)?.into_value()))
            .with_policy(SaveAnyNamesButThese::new(["square"])),
    )
}

/// Emits [`policy_body`] rematerialized with the union of [`DotsWithNoBatchDimensionsSavable`] and
/// [`SaveOnlyTheseNames`] selecting the `square` tag.
fn emit_save_from_both_policies() -> Result<DifferentialObservation, Box<dyn Error>> {
    let policy = SaveFromBothPolicies::new(DotsWithNoBatchDimensionsSavable, SaveOnlyTheseNames::new(["square"]));
    emit_case!(
        "rematerialization_save_from_both_policies",
        rematerialize(|(x, w): (CoreTracer, CoreTracer)| policy_body(x, w)).with_policy(policy.clone()),
        rematerialize(|(x, w): (XlaTracer, XlaTracer)| Ok(policy_body(project(x)?, project(w)?)?.into_value()))
            .with_policy(policy),
    )
}

/// Emits [`policy_body`] rematerialized with [`SaveAndOffloadOnlyTheseNames`], which saves the `dot` tag and offloads
/// the `square` tag to pinned host memory.
fn emit_save_and_offload_only_these_names() -> Result<DifferentialObservation, Box<dyn Error>> {
    let policy = SaveAndOffloadOnlyTheseNames::new(["dot"], ["square"], Memory::Host { pinned: true })?;
    emit_case!(
        "rematerialization_save_and_offload_only_these_names",
        rematerialize(|(x, w): (CoreTracer, CoreTracer)| policy_body(x, w)).with_policy(policy.clone()),
        rematerialize(|(x, w): (XlaTracer, XlaTracer)| Ok(policy_body(project(x)?, project(w)?)?.into_value()))
            .with_policy(policy),
    )
}

/// Emits a rematerialized function with [`DotsSavable`] that returns `z ⊙ z` for `z` computed by a nested call of
/// [`call_body`], which is the analogue of a `jax.jit` function called inside `jax.checkpoint`.
fn emit_dots_saveable_call() -> Result<DifferentialObservation, Box<dyn Error>> {
    let core_call = composite(|(x, w): (CoreTracer, CoreTracer)| call_body(x, w));
    let staged_call = composite(|(x, w): (XlaTracer, XlaTracer)| Ok(call_body(project(x)?, project(w)?)?.into_value()));
    emit_case!(
        "rematerialization_dots_saveable_call",
        rematerialize(move |(x, w): (CoreTracer, CoreTracer)| {
            let z = core_call.call((x, w))?;
            z.mul(&z)
        })
        .with_policy(DotsSavable),
        rematerialize(move |(x, w): (XlaTracer, XlaTracer)| {
            let z = project(staged_call.call((x, w))?)?;
            Ok(z.mul(&z)?.into_value())
        })
        .with_policy(DotsSavable),
        array(&[2, 2], &[1.0, -1.0, 2.0, 1.0])?,
    )
}

/// Emits a rematerialized function with [`DotsSavable`] that returns `z ⊙ z` for `z` computed by a composite of
/// [`call_body`] with the forward mode rule [`call_jvp`], which is the analogue of a `jax.custom_jvp` function called
/// inside `jax.checkpoint`. Differentiation replaces the call with its rule, whose dot product the policy saves.
fn emit_dots_saveable_composite() -> Result<DifferentialObservation, Box<dyn Error>> {
    let core_call = composite(|(x, w): (CoreTracer, CoreTracer)| call_body(x, w))
        .with_jvp(|(x, w), (x_tangent, w_tangent)| call_jvp(x, w, x_tangent, w_tangent));
    let staged_call = composite(|(x, w): (XlaTracer, XlaTracer)| Ok(call_body(project(x)?, project(w)?)?.into_value()))
        .with_jvp(|(x, w), (x_tangent, w_tangent)| {
            let (z, z_tangent) = call_jvp(project(x)?, project(w)?, project(x_tangent)?, project(w_tangent)?)?;
            Ok((z.into_value(), z_tangent.into_value()))
        });
    emit_case!(
        "rematerialization_dots_saveable_composite",
        rematerialize(move |(x, w): (CoreTracer, CoreTracer)| {
            let z = core_call.call((x, w))?;
            z.mul(&z)
        })
        .with_policy(DotsSavable),
        rematerialize(move |(x, w): (XlaTracer, XlaTracer)| {
            let z = project(staged_call.call((x, w))?)?;
            Ok(z.mul(&z)?.into_value())
        })
        .with_policy(DotsSavable),
        array(&[2, 2], &[1.0, -1.0, 2.0, 1.0])?,
    )
}

/// Emits a rematerialized function with [`DotsSavable`] that applies a condition to `y = x · w`, whose `true` branch
/// computes a dot product and whose `false` branch does not. The predicate, `sum(x) > 0`, holds at `x` and fails at
/// `-x`, whose values are recorded under names that start with `false_branch_`.
fn emit_dots_saveable_condition() -> Result<DifferentialObservation, Box<dyn Error>> {
    let core = rematerialize(|(x, w): (CoreTracer, CoreTracer)| {
        let y = x.dot(&w, &matrix_multiplication())?;
        condition_predicate(&x)?.condition(condition_true_branch, condition_false_branch, y)
    })
    .with_policy(DotsSavable);
    let staged = rematerialize(|(x, w): (XlaTracer, XlaTracer)| {
        let x = project(x)?;
        let y = x.dot(&project(w)?, &matrix_multiplication())?;
        condition_predicate(&x)?.into_value().condition(
            |y| Ok(condition_true_branch(ValueProjection::<ArrayType>::into_projected(y)?)?.into_value()),
            |y| Ok(condition_false_branch(ValueProjection::<ArrayType>::into_projected(y)?)?.into_value()),
            y.into_value(),
        )
    })
    .with_policy(DotsSavable);
    let [x, w, x_tangent, w_tangent] = inputs()?;
    let negated = array(&[2, 3], &[-1.0, -2.0, 1.0, 0.0, -1.0, -2.0])?;
    let seed = array(&[2, 2], &[1.0, -1.0, 2.0, 1.0])?;
    let mut observations = BTreeMap::new();
    observe!(observations, "", core, (x, w), (x_tangent.clone(), w_tangent.clone()), seed.clone());
    {
        // The gradients are named after the input identifiers, so the negated input is bound to `x` as well.
        let x = negated;
        observe!(observations, "false_branch_", core, (x, w), (x_tangent, w_tangent), seed.clone());
    }
    let residuals = saved_residuals(
        |(x, w): (CoreTracer, CoreTracer)| core.call((x, w)),
        (x.r#type().into_owned(), w.r#type().into_owned()),
    )?;
    record_residuals(&mut observations, &residuals)?;
    Ok(DifferentialObservation {
        schema: SCHEMA,
        case_id: "rematerialization_dots_saveable_condition".into(),
        observations,
        staging: None,
        stablehlo: Some(stablehlo!(staged, (x, w), seed)),
    })
}

/// Emits a rematerialized function with [`DotsSavable`] that scans [`scan_step`] over two stacked `layers`, starting
/// from `y = x · w`.
fn emit_dots_saveable_scan() -> Result<DifferentialObservation, Box<dyn Error>> {
    let core = rematerialize(|(x, w, layers): (CoreTracer, CoreTracer, CoreTracer)| {
        let y = x.dot(&w, &matrix_multiplication())?;
        let (hidden, ()) = scan(|_, hidden, layer| Ok((scan_step(hidden, layer)?, ())), y, layers, ScanOptions::new())?;
        Ok(hidden)
    })
    .with_policy(DotsSavable);
    let staged = rematerialize(|(x, w, layers): (XlaTracer, XlaTracer, XlaTracer)| {
        let y = project(x)?.dot(&project(w)?, &matrix_multiplication())?;
        let (hidden, ()) = scan(
            |_, hidden, layer| {
                let hidden = ValueProjection::<ArrayType>::into_projected(hidden)?;
                let layer = ValueProjection::<ArrayType>::into_projected(layer)?;
                Ok((scan_step(hidden, layer)?.into_value(), ()))
            },
            y.into_value(),
            layers,
            ScanOptions::new(),
        )?;
        Ok(hidden)
    })
    .with_policy(DotsSavable);
    let [x, w, x_tangent, w_tangent] = inputs()?;
    let layers = array(&[2, 2, 2], &[1.0, 0.0, 1.0, -1.0, 0.0, 1.0, 1.0, 1.0])?;
    let layers_tangent = array(&[2, 2, 2], &[0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, -1.0])?;
    let seed = array(&[2, 2], &[1.0, -1.0, 2.0, 1.0])?;
    let mut observations = BTreeMap::new();
    observe!(observations, "", core, (x, w, layers), (x_tangent, w_tangent, layers_tangent), seed.clone());
    let residuals = saved_residuals(
        |(x, w, layers): (CoreTracer, CoreTracer, CoreTracer)| core.call((x, w, layers)),
        (x.r#type().into_owned(), w.r#type().into_owned(), layers.r#type().into_owned()),
    )?;
    record_residuals(&mut observations, &residuals)?;
    Ok(DifferentialObservation {
        schema: SCHEMA,
        case_id: "rematerialization_dots_saveable_scan".into(),
        observations,
        staging: None,
        stablehlo: Some(stablehlo!(staged, (x, w, layers), seed)),
    })
}

/// Emits a rematerialized function with [`DotsSavable`] that computes the scan case with nested scans. An outer scan
/// over the two stacked `layers` applies an inner scan of [`scan_step`] over the single-layer stack `[layer]` on each
/// iteration, starting from `y = x · w`, so its values equal those of the scan case. The carry chain of the outer
/// scan splits the inner scan, so the policy saves the stacked dot products and recomputes the carries, rather than
/// also stacking the final carries of the inner scan and saving the carries that the outer scan recomputes, as JAX
/// does.
fn emit_dots_saveable_nested_scan() -> Result<DifferentialObservation, Box<dyn Error>> {
    let core = rematerialize(|(x, w, layers): (CoreTracer, CoreTracer, CoreTracer)| {
        let y = x.dot(&w, &matrix_multiplication())?;
        let (hidden, ()) = scan(
            |_, hidden, layer| {
                let layer = layer.broadcast_to(StaticShape::new(vec![1, 2, 2]))?;
                let (hidden, ()) =
                    scan(|_, hidden, layer| Ok((scan_step(hidden, layer)?, ())), hidden, layer, ScanOptions::new())?;
                Ok((hidden, ()))
            },
            y,
            layers,
            ScanOptions::new(),
        )?;
        Ok(hidden)
    })
    .with_policy(DotsSavable);
    let staged = rematerialize(|(x, w, layers): (XlaTracer, XlaTracer, XlaTracer)| {
        let y = project(x)?.dot(&project(w)?, &matrix_multiplication())?;
        let (hidden, ()) = scan(
            |_, hidden, layer| {
                let layer = ValueProjection::<ArrayType>::into_projected(layer)?;
                let (hidden, ()) = scan(
                    |_, hidden, layer| {
                        let hidden = ValueProjection::<ArrayType>::into_projected(hidden)?;
                        let layer = ValueProjection::<ArrayType>::into_projected(layer)?;
                        Ok((scan_step(hidden, layer)?.into_value(), ()))
                    },
                    hidden,
                    layer.broadcast_to(StaticShape::new(vec![1, 2, 2]))?.into_value(),
                    ScanOptions::new(),
                )?;
                Ok((hidden, ()))
            },
            y.into_value(),
            layers,
            ScanOptions::new(),
        )?;
        Ok(hidden)
    })
    .with_policy(DotsSavable);
    let [x, w, x_tangent, w_tangent] = inputs()?;
    let layers = array(&[2, 2, 2], &[1.0, 0.0, 1.0, -1.0, 0.0, 1.0, 1.0, 1.0])?;
    let layers_tangent = array(&[2, 2, 2], &[0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, -1.0])?;
    let seed = array(&[2, 2], &[1.0, -1.0, 2.0, 1.0])?;
    let mut observations = BTreeMap::new();
    observe!(observations, "", core, (x, w, layers), (x_tangent, w_tangent, layers_tangent), seed.clone());
    let residuals = saved_residuals(
        |(x, w, layers): (CoreTracer, CoreTracer, CoreTracer)| core.call((x, w, layers)),
        (x.r#type().into_owned(), w.r#type().into_owned(), layers.r#type().into_owned()),
    )?;
    record_residuals(&mut observations, &residuals)?;
    Ok(DifferentialObservation {
        schema: SCHEMA,
        case_id: "rematerialization_dots_saveable_nested_scan".into(),
        observations,
        staging: None,
        stablehlo: Some(stablehlo!(staged, (x, w, layers), seed)),
    })
}

/// Emits a rematerialized function with [`DotsSavable`] that scans [`condition_in_scan_step`] over two stacked
/// `layers`, starting from `y = x · w`. On each iteration, a condition on `sum(h) > 0`, as in [`condition_predicate`],
/// computes `e` from the layer without its gradient, as [`expanded_layer_norm`] or [`doubled_expanded_layer_norm`].
/// The carry chain splits the condition, so the policy saves the stacked compact dot products of the branches that
/// run, rather than the expanded outputs of the condition, and the residual program recomputes the carries and the
/// predicates, as JAX does. Both branches run at `-x`, whose values are recorded under names that start with
/// `false_branch_`.
fn emit_dots_saveable_condition_in_scan() -> Result<DifferentialObservation, Box<dyn Error>> {
    let core = rematerialize(|(x, w, layers): (CoreTracer, CoreTracer, CoreTracer)| {
        let y = x.dot(&w, &matrix_multiplication())?;
        let (hidden, ()) = scan(
            |_, hidden, layer| {
                let layer = layer.stop_gradient()?;
                let e =
                    condition_predicate(&hidden)?.condition(expanded_layer_norm, doubled_expanded_layer_norm, layer)?;
                Ok((condition_in_scan_step(hidden, e)?, ()))
            },
            y,
            layers,
            ScanOptions::new(),
        )?;
        Ok(hidden)
    })
    .with_policy(DotsSavable);
    let staged = rematerialize(|(x, w, layers): (XlaTracer, XlaTracer, XlaTracer)| {
        let y = project(x)?.dot(&project(w)?, &matrix_multiplication())?;
        let (hidden, ()) = scan(
            |_, hidden, layer| {
                let hidden = ValueProjection::<ArrayType>::into_projected(hidden)?;
                let layer = ValueProjection::<ArrayType>::into_projected(layer)?.stop_gradient()?;
                let e = condition_predicate(&hidden)?.into_value().condition(
                    |layer| Ok(expanded_layer_norm(ValueProjection::<ArrayType>::into_projected(layer)?)?.into_value()),
                    |layer| {
                        Ok(doubled_expanded_layer_norm(ValueProjection::<ArrayType>::into_projected(layer)?)?
                            .into_value())
                    },
                    layer.into_value(),
                )?;
                let e = ValueProjection::<ArrayType>::into_projected(e)?;
                Ok((condition_in_scan_step(hidden, e)?.into_value(), ()))
            },
            y.into_value(),
            layers,
            ScanOptions::new(),
        )?;
        Ok(hidden)
    })
    .with_policy(DotsSavable);
    let [x, w, x_tangent, w_tangent] = inputs()?;
    let negated = array(&[2, 3], &[-1.0, -2.0, 1.0, 0.0, -1.0, -2.0])?;
    let layers = array(&[2, 2, 2], &[1.0, 0.0, 1.0, -1.0, 0.0, 1.0, 1.0, 1.0])?;
    let layers_tangent = array(&[2, 2, 2], &[0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, -1.0])?;
    let seed = array(&[2, 2], &[1.0, -1.0, 2.0, 1.0])?;
    let mut observations = BTreeMap::new();
    let tangents = (x_tangent.clone(), w_tangent.clone(), layers_tangent.clone());
    observe!(observations, "", core, (x, w, layers), (tangents.0, tangents.1, tangents.2), seed.clone());
    {
        // The gradients are named after the input identifiers, so the negated input is bound to `x` as well.
        let x = negated;
        observe!(
            observations,
            "false_branch_",
            core,
            (x, w, layers),
            (x_tangent, w_tangent, layers_tangent),
            seed.clone()
        );
    }
    let residuals = saved_residuals(
        |(x, w, layers): (CoreTracer, CoreTracer, CoreTracer)| core.call((x, w, layers)),
        (x.r#type().into_owned(), w.r#type().into_owned(), layers.r#type().into_owned()),
    )?;
    record_residuals(&mut observations, &residuals)?;
    Ok(DifferentialObservation {
        schema: SCHEMA,
        case_id: "rematerialization_dots_saveable_condition_in_scan".into(),
        observations,
        staging: None,
        stablehlo: Some(stablehlo!(staged, (x, w, layers), seed)),
    })
}

/// Emits a rematerialized function with [`DotsSavable`] whose output [`known_region_output`] reads the output of a
/// condition whose inputs carry no gradients. The condition expands the compact `wᵀ · w` of its branch into
/// `f32[3, 2, 2]`, as [`known_condition_true_branch`] and [`known_condition_false_branch`] do, so the policy saves that
/// compact value rather than the expansion, as JAX does. The predicate, `sum(x) > 0`, holds at `x` and fails at `-x`,
/// whose values are recorded under names that start with `false_branch_`.
fn emit_dots_saveable_known_condition() -> Result<DifferentialObservation, Box<dyn Error>> {
    let core = rematerialize(|(x, w): (CoreTracer, CoreTracer)| {
        let (known_x, known_w) = (x.stop_gradient()?, w.stop_gradient()?);
        let e = condition_predicate(&known_x)?.condition(
            known_condition_true_branch,
            known_condition_false_branch,
            known_w,
        )?;
        known_region_output(x, w, e)
    })
    .with_policy(DotsSavable);
    let staged = rematerialize(|(x, w): (XlaTracer, XlaTracer)| {
        let (x, w) = (project(x)?, project(w)?);
        let (known_x, known_w) = (x.stop_gradient()?, w.stop_gradient()?);
        let e = condition_predicate(&known_x)?.into_value().condition(
            |w| Ok(known_condition_true_branch(ValueProjection::<ArrayType>::into_projected(w)?)?.into_value()),
            |w| Ok(known_condition_false_branch(ValueProjection::<ArrayType>::into_projected(w)?)?.into_value()),
            known_w.into_value(),
        )?;
        Ok(known_region_output(x, w, project(e)?)?.into_value())
    })
    .with_policy(DotsSavable);
    let [x, w, x_tangent, w_tangent] = inputs()?;
    let negated = array(&[2, 3], &[-1.0, -2.0, 1.0, 0.0, -1.0, -2.0])?;
    let seed = array(&[2, 2], &[1.0, -1.0, 2.0, 1.0])?;
    let mut observations = BTreeMap::new();
    observe!(observations, "", core, (x, w), (x_tangent.clone(), w_tangent.clone()), seed.clone());
    {
        // The gradients are named after the input identifiers, so the negated input is bound to `x` as well.
        let x = negated;
        observe!(observations, "false_branch_", core, (x, w), (x_tangent, w_tangent), seed.clone());
    }
    let residuals = saved_residuals(
        |(x, w): (CoreTracer, CoreTracer)| core.call((x, w)),
        (x.r#type().into_owned(), w.r#type().into_owned()),
    )?;
    record_residuals(&mut observations, &residuals)?;
    Ok(DifferentialObservation {
        schema: SCHEMA,
        case_id: "rematerialization_dots_saveable_known_condition".into(),
        observations,
        staging: None,
        stablehlo: Some(stablehlo!(staged, (x, w), seed)),
    })
}

/// Emits a rematerialized function with [`DotsSavable`] whose output [`known_region_output`] reads the final carry of a
/// scan whose inputs carry no gradients. The scan adds the expansion of the compact `layer · layer` into
/// `f32[3, 2, 2]` to its carry on each iteration, as [`known_scan_step`] does, starting from the expansion of
/// `Σ layers`, so the policy saves the stacked compact values and the layers from which the initial carry is
/// recomputed, rather than the final carry, as JAX does.
fn emit_dots_saveable_known_scan() -> Result<DifferentialObservation, Box<dyn Error>> {
    let core = rematerialize(|(x, w, layers): (CoreTracer, CoreTracer, CoreTracer)| {
        let layers = layers.stop_gradient()?;
        let initial = expand(layers.reduce(&[0], ReductionKind::Sum)?)?;
        let (e, ()) =
            scan(|_, hidden, layer| Ok((known_scan_step(hidden, layer)?, ())), initial, layers, ScanOptions::new())?;
        known_region_output(x, w, e)
    })
    .with_policy(DotsSavable);
    let staged = rematerialize(|(x, w, layers): (XlaTracer, XlaTracer, XlaTracer)| {
        let layers = project(layers)?.stop_gradient()?;
        let initial = expand(layers.reduce(&[0], ReductionKind::Sum)?)?;
        let (e, ()) = scan(
            |_, hidden, layer| {
                let hidden = ValueProjection::<ArrayType>::into_projected(hidden)?;
                let layer = ValueProjection::<ArrayType>::into_projected(layer)?;
                Ok((known_scan_step(hidden, layer)?.into_value(), ()))
            },
            initial.into_value(),
            layers.into_value(),
            ScanOptions::new(),
        )?;
        Ok(known_region_output(project(x)?, project(w)?, project(e)?)?.into_value())
    })
    .with_policy(DotsSavable);
    let [x, w, x_tangent, w_tangent] = inputs()?;
    let layers = array(&[2, 2, 2], &[1.0, 0.0, 1.0, -1.0, 0.0, 1.0, 1.0, 1.0])?;
    let layers_tangent = array(&[2, 2, 2], &[0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, -1.0])?;
    let seed = array(&[2, 2], &[1.0, -1.0, 2.0, 1.0])?;
    let mut observations = BTreeMap::new();
    observe!(observations, "", core, (x, w, layers), (x_tangent, w_tangent, layers_tangent), seed.clone());
    let residuals = saved_residuals(
        |(x, w, layers): (CoreTracer, CoreTracer, CoreTracer)| core.call((x, w, layers)),
        (x.r#type().into_owned(), w.r#type().into_owned(), layers.r#type().into_owned()),
    )?;
    record_residuals(&mut observations, &residuals)?;
    Ok(DifferentialObservation {
        schema: SCHEMA,
        case_id: "rematerialization_dots_saveable_known_scan".into(),
        observations,
        staging: None,
        stablehlo: Some(stablehlo!(staged, (x, w, layers), seed)),
    })
}

/// Emits a rematerialized function with [`DotsSavable`] whose output [`known_region_output`] reads the output of a
/// composite call whose input carries no gradient. The call expands the compact `wᵀ · w` into `f32[3, 2, 2]`, as
/// [`known_condition_true_branch`] does. The policy classifies the call itself, which is not a dot product, so it saves
/// neither the compact value nor the expansion, and the backward pass replays the whole call from `w`, as JAX does for
/// `custom_jvp_call`.
fn emit_dots_saveable_known_composite() -> Result<DifferentialObservation, Box<dyn Error>> {
    let core_call = composite(|w: CoreTracer| known_condition_true_branch(w));
    let staged_call = composite(|w: XlaTracer| Ok(known_condition_true_branch(project(w)?)?.into_value()));
    emit_case!(
        "rematerialization_dots_saveable_known_composite",
        rematerialize(move |(x, w): (CoreTracer, CoreTracer)| {
            let e = core_call.call(w.stop_gradient()?)?;
            known_region_output(x, w, e)
        })
        .with_policy(DotsSavable),
        rematerialize(move |(x, w): (XlaTracer, XlaTracer)| {
            let (x, w) = (project(x)?, project(w)?);
            let e = project(staged_call.call(w.stop_gradient()?.into_value())?)?;
            Ok(known_region_output(x, w, e)?.into_value())
        })
        .with_policy(DotsSavable),
        array(&[2, 2], &[1.0, -1.0, 2.0, 1.0])?,
    )
}

/// Emits the observations and staged gradient of a scan that saves its scalar layer norms through a storage, rather
/// than saving their expanded arrays. The known scan starts from `broadcast(sum(w))` and adds the expansions. The
/// carried scan starts from `x`, squares its carry before adding each expansion, and computes each norm inside a
/// condition on the sign of the layer's sum. Both return `sum(x ⊙ h)` and stop gradients of `w` and `layers`.
fn emit_offloaded_scan(case_id: &'static str, carried: bool) -> Result<DifferentialObservation, Box<dyn Error>> {
    let policy = SaveAndOffloadOnlyTheseNames::new(Vec::<String>::new(), ["compact"], Memory::Host { pinned: true })?;
    let core = rematerialize(move |(x, w, layers): (CoreTracer, CoreTracer, CoreTracer)| {
        let (w, layers) = (w.stop_gradient()?, layers.stop_gradient()?);
        let initial = if carried {
            x.clone()
        } else {
            w.reduce(&[0, 1], ReductionKind::Sum)?.broadcast_to(StaticShape::new(vec![2, 3]))?
        };
        let (hidden, ()) = scan(
            move |_, hidden, layer| {
                let e = if carried {
                    condition_predicate(&layer)?.condition(
                        expanded_compact_norm,
                        doubled_expanded_compact_norm,
                        layer,
                    )?
                } else {
                    expanded_compact_norm(layer)?
                };
                let hidden = if carried { hidden.mul(&hidden)? } else { hidden };
                Ok((hidden.add(&e)?, ()))
            },
            initial,
            layers,
            ScanOptions::new(),
        )?;
        x.mul(&hidden)?.reduce(&[0, 1], ReductionKind::Sum)
    })
    .with_policy(policy.clone());
    let staged = rematerialize(move |(x, w, layers): (XlaTracer, XlaTracer, XlaTracer)| {
        let (x, w, layers) = (project(x)?, project(w)?.stop_gradient()?, project(layers)?.stop_gradient()?);
        let initial = if carried {
            x.clone()
        } else {
            w.reduce(&[0, 1], ReductionKind::Sum)?.broadcast_to(StaticShape::new(vec![2, 3]))?
        };
        let (hidden, ()) = scan(
            move |_, hidden, layer| {
                let hidden = ValueProjection::<ArrayType>::into_projected(hidden)?;
                let layer = ValueProjection::<ArrayType>::into_projected(layer)?;
                let e = if carried {
                    let e = condition_predicate(&layer)?.into_value().condition(
                        |layer| {
                            Ok(expanded_compact_norm(ValueProjection::<ArrayType>::into_projected(layer)?)?
                                .into_value())
                        },
                        |layer| {
                            Ok(doubled_expanded_compact_norm(ValueProjection::<ArrayType>::into_projected(layer)?)?
                                .into_value())
                        },
                        layer.into_value(),
                    )?;
                    ValueProjection::<ArrayType>::into_projected(e)?
                } else {
                    expanded_compact_norm(layer)?
                };
                let hidden = if carried { hidden.mul(&hidden)? } else { hidden };
                Ok((hidden.add(&e)?.into_value(), ()))
            },
            initial.into_value(),
            layers.into_value(),
            ScanOptions::new(),
        )?;
        Ok(x.mul(&project(hidden)?)?.reduce(&[0, 1], ReductionKind::Sum)?.into_value())
    })
    .with_policy(policy);
    let [x, w, x_tangent, w_tangent] = inputs()?;
    let layers = array(&[2, 2, 2], &[1.0, 0.0, 1.0, -1.0, 0.0, 1.0, 1.0, 1.0])?;
    let layers_tangent = array(&[2, 2, 2], &[0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, -1.0])?;
    let seed = array(&[], &[1.0])?;
    let mut observations = BTreeMap::new();
    observe!(observations, "", core, (x, w, layers), (x_tangent, w_tangent, layers_tangent), seed.clone(),);
    let residuals = saved_residuals(
        |(x, w, layers): (CoreTracer, CoreTracer, CoreTracer)| core.call((x, w, layers)),
        (x.r#type().into_owned(), w.r#type().into_owned(), layers.r#type().into_owned()),
    )?;
    record_residuals(&mut observations, &residuals)?;
    Ok(DifferentialObservation {
        schema: SCHEMA,
        case_id: case_id.into(),
        observations,
        staging: None,
        stablehlo: Some(stablehlo!(staged, (x, w, layers), seed)),
    })
}

/// Emits the all-known scan of [`emit_offloaded_scan`], whose recomputation restores the saved scalar on each
/// iteration instead of retaining its final expanded carry.
fn emit_offloaded_known_scan() -> Result<DifferentialObservation, Box<dyn Error>> {
    emit_offloaded_scan("rematerialization_offloaded_known_scan", false)
}

/// Emits the carried scan of [`emit_offloaded_scan`], which saves each compact scalar once even when residual work
/// reads both the scan's final carry and its interior carries.
fn emit_offloaded_carried_scan() -> Result<DifferentialObservation, Box<dyn Error>> {
    emit_offloaded_scan("rematerialization_offloaded_carried_scan", true)
}

/// Emits a rematerialized function with [`SaveOnlyTheseNames`] selecting the `square` tag that returns `v ⊙ v` for the
/// output `v` of [`nested_body`] rematerialized with [`DotsSavable`].
fn emit_nested_policies() -> Result<DifferentialObservation, Box<dyn Error>> {
    let core_inner = rematerialize(|(x, w): (CoreTracer, CoreTracer)| nested_body(x, w)).with_policy(DotsSavable);
    let staged_inner =
        rematerialize(|(x, w): (XlaTracer, XlaTracer)| Ok(nested_body(project(x)?, project(w)?)?.into_value()))
            .with_policy(DotsSavable);
    emit_case!(
        "rematerialization_nested_policies",
        rematerialize(move |(x, w): (CoreTracer, CoreTracer)| {
            let v = core_inner.call((x, w))?;
            v.mul(&v)
        })
        .with_policy(SaveOnlyTheseNames::new(["square"])),
        rematerialize(move |(x, w): (XlaTracer, XlaTracer)| {
            let v = project(staged_inner.call((x, w))?)?;
            Ok(v.mul(&v)?.into_value())
        })
        .with_policy(SaveOnlyTheseNames::new(["square"])),
        array(&[2, 2], &[1.0, -1.0, 2.0, 1.0])?,
    )
}

#[cfg(test)]
mod tests {
    use indoc::indoc;
    use pretty_assertions::assert_eq;

    use ryft_core::ResidualSource;

    use super::*;

    #[test]
    fn test_record_residuals() {
        // Saved values are encoded by count and by element counts and bit widths, sorted by element count and then by
        // bit width, so their order and sources do not matter.
        let mut observations = BTreeMap::new();
        record_residuals(
            &mut observations,
            &[
                SavedResidual::new(ArrayType::new_static(DataType::F32, [2, 3]), ResidualSource::Input { index: 0 }),
                SavedResidual::new(
                    ArrayType::new_static(DataType::BF16, [2]),
                    ResidualSource::Operation { name: "dot" },
                ),
                SavedResidual::new(ArrayType::scalar(DataType::F64), ResidualSource::Tag { key: "square".to_owned() }),
                SavedResidual::new(ArrayType::new_static(DataType::F32, [2]), ResidualSource::Constant),
            ],
        )
        .unwrap();
        assert_eq!(
            observations,
            BTreeMap::from([
                ("residual_count", vec![vec![4.0]]),
                ("residual_element_counts", vec![vec![1.0, 2.0, 2.0, 6.0]]),
                ("residual_bit_widths", vec![vec![64.0, 16.0, 32.0, 32.0]]),
            ]),
        );
    }

    #[test]
    fn test_emit_dots_saveable() {
        // `y = x · w = [[6, -2], [0, 2]]` and `b = [208, 8]`, so the output is `b² = [43264, 64]`. Saving dot products
        // saves `y` and `b` together with the inputs.
        let observation = emit_dots_saveable().unwrap();
        let stablehlo = observation.stablehlo.unwrap();
        assert_eq!(observation.case_id, "rematerialization_dots_saveable");
        assert_eq!(
            observation.observations,
            BTreeMap::from([
                ("output", vec![vec![43264.0, 64.0]]),
                ("jvp", vec![vec![134784.0, 192.0]]),
                ("x_gradient", vec![vec![39936.0, 89856.0, -39936.0, 192.0, 0.0, -192.0]]),
                ("w_gradient", vec![vec![44928.0, 4992.0, 89856.0, 9792.0, -44928.0, -5376.0]]),
                ("residual_count", vec![vec![4.0]]),
                ("residual_element_counts", vec![vec![2.0, 4.0, 6.0, 6.0]]),
                ("residual_bit_widths", vec![vec![32.0, 32.0, 32.0, 32.0]]),
            ]),
        );
        assert_eq!(
            stablehlo,
            indoc! {"
            module {
              func.func @main(%arg0: tensor<2x3xf32>, %arg1: tensor<3x2xf32>, %arg2: tensor<2xf32>) -> \
                  (tensor<2xf32>, tensor<2x3xf32>, tensor<3x2xf32>) {
                %0 = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0], precision = [DEFAULT, DEFAULT] \
                    : (tensor<2x3xf32>, tensor<3x2xf32>) -> tensor<2x2xf32>
                %1 = stablehlo.multiply %0, %0 : tensor<2x2xf32>
                %2 = stablehlo.dot_general %1, %0, batching_dims = [0] x [0], contracting_dims = [1] x [1], precision \
                    = [DEFAULT, DEFAULT] : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2xf32>
                %3 = stablehlo.multiply %2, %2 : tensor<2xf32>
                %4:5 = stablehlo.optimization_barrier %arg2, %arg1, %arg0, %0, %2 : tensor<2xf32>, tensor<3x2xf32>, \
                    tensor<2x3xf32>, tensor<2x2xf32>, tensor<2xf32>
                %5 = stablehlo.multiply %4#3, %4#3 : tensor<2x2xf32>
                %6 = stablehlo.multiply %4#4, %4#0 : tensor<2xf32>
                %7 = stablehlo.multiply %4#4, %4#0 : tensor<2xf32>
                %8 = stablehlo.add %6, %7 : tensor<2xf32>
                %9 = stablehlo.dot_general %5, %8, batching_dims = [0] x [0], contracting_dims = [] x [], precision = \
                    [DEFAULT, DEFAULT] : (tensor<2x2xf32>, tensor<2xf32>) -> tensor<2x2xf32>
                %10 = stablehlo.dot_general %8, %4#3, batching_dims = [0] x [0], contracting_dims = [] x [], \
                    precision = [DEFAULT, DEFAULT] : (tensor<2xf32>, tensor<2x2xf32>) -> tensor<2x2xf32>
                %11 = stablehlo.multiply %4#3, %10 : tensor<2x2xf32>
                %12 = stablehlo.add %9, %11 : tensor<2x2xf32>
                %13 = stablehlo.multiply %4#3, %10 : tensor<2x2xf32>
                %14 = stablehlo.add %12, %13 : tensor<2x2xf32>
                %15 = stablehlo.dot_general %14, %4#1, contracting_dims = [1] x [1], precision = [DEFAULT, DEFAULT] : \
                    (tensor<2x2xf32>, tensor<3x2xf32>) -> tensor<2x3xf32>
                %16 = stablehlo.dot_general %4#2, %14, contracting_dims = [0] x [0], precision = [DEFAULT, DEFAULT] : \
                    (tensor<2x3xf32>, tensor<2x2xf32>) -> tensor<3x2xf32>
                return %3, %15, %16 : tensor<2xf32>, tensor<2x3xf32>, tensor<3x2xf32>
              }
            }
            "},
        );
    }
}
