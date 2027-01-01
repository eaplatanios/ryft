//! Name products from the matrices they read and the values they produce. The two pullbacks can put the products in
//! different orders. None of the assignments depend on those orders.

use std::error::Error;
use std::result::Result as StdResult;

use ryft::kernels::{KernelDefinition, KernelOperation};
use ryft::mosaic::kernels::gpu::scheduling::{WorkLoad, WorkLoop, WorkProduct, WorkRegion, WorkValue};
use ryft::{ArrayIrOperation, ArrayOperation, AtomId, DataType};

type Result<T> = StdResult<T, Box<dyn Error>>;

/// Forward products identified in a single verified loop.
pub(super) struct ForwardOps<'a> {
    /// Product of queries and transposed keys.
    scores: WorkProduct<'a>,

    /// Update that accumulates weighted values.
    numerator: WorkProduct<'a>,
}

impl<'a> ForwardOps<'a> {
    /// Checks that the score projection feeds the weighted value update.
    pub(super) fn find(definition: &KernelDefinition, step: &WorkLoop<'a>) -> Result<Self> {
        let body = step.body();
        let &[queries, keys, values, ..] = definition.body().entry_region().input_ids() else {
            return Err("expected Q, K and V inputs".into());
        };
        let query_tile = invariant(definition, &body, queries)?;
        let key_tile = load(&body, keys)?.output();
        let value_tile = load(&body, values)?.output();
        let scores = one(
            body.products().filter(|product| {
                product.lhs() == query_tile
                    && product.rhs().transpose_source([1, 0]).as_ref().ok() == Some(&key_tile)
                    && axes(product, 1, 0)
            }),
            "Q times K transpose",
        )?;
        let numerator = one(
            body.products().filter(|product| product.rhs() == value_tile && axes(product, 1, 0)),
            "weighted V product",
        )?;
        if body.products().count() != 2 || !feeds(&scores.output(), probability(&numerator)?)? {
            return Err("expected just scores feeding the weighted V product".into());
        }
        Ok(Self { scores, numerator })
    }

    /// Returns the product of queries and transposed keys.
    pub(super) fn scores(&self) -> &WorkProduct<'a> {
        &self.scores
    }

    /// Returns the update that accumulates weighted values.
    pub(super) fn numerator(&self) -> &WorkProduct<'a> {
        &self.numerator
    }
}

/// Loads and products shared by the explicit and differentiated backward schedules.
pub(super) struct BackwardOps<'a> {
    /// Load of the saved log normalizer.
    shift: WorkLoad<'a>,

    /// Load of the denominator cotangent.
    correction: WorkLoad<'a>,

    /// Projection of keys against queries.
    scores: WorkProduct<'a>,

    /// Projection of values against output cotangents.
    probability_gradient: WorkProduct<'a>,

    /// Update that accumulates value gradients.
    value_gradient: WorkProduct<'a>,

    /// Update that accumulates key gradients.
    key_gradient: WorkProduct<'a>,

    /// Product reduced into the query gradients.
    query_gradient: WorkProduct<'a>,
}

impl<'a> BackwardOps<'a> {
    /// Follows the probability, correction and gradient stores to identify each product uniquely.
    pub(super) fn find(definition: &KernelDefinition, step: &WorkLoop<'a>) -> Result<Self> {
        let body = step.body();
        let &[
            queries,
            keys,
            values,
            shift,
            seed,
            correction,
            query_destination,
            key_destination,
            value_destination,
            ..,
        ] = definition.body().entry_region().input_ids()
        else {
            return Err("expected the packed backward inputs and three gradient destinations".into());
        };
        let query_tile = load(&body, queries)?.output();
        let key_tile = invariant(definition, &body, keys)?;
        let value_tile = invariant(definition, &body, values)?;
        let output_gradient = load(&body, seed)?.output();
        // The projection and update must share one matrix, either the tile itself or a single reshape that splits
        // adjacent heads into rows. Match by the load in both cases.
        let projection = |lhs: WorkValue<'a>, tile: WorkValue<'a>, name: &str| {
            one(
                body.products().filter(|product| {
                    product.lhs() == lhs
                        && axes(product, 1, 1)
                        && (product.rhs() == tile || reshape_input(product.rhs()).is_ok_and(|input| input == tile))
                }),
                name,
            )
        };
        let scores = projection(key_tile.clone(), query_tile, "K times Q transpose")?;
        let probability_gradient = projection(value_tile, output_gradient, "V times dO transpose")?;

        // Match the state updates and follow the corresponding loop results all the way to the two terminal reductions.
        // Each reduction permutes fragments before the store.
        let update = |rhs: &WorkValue<'a>, destination: AtomId, name: &str| -> Result<WorkProduct<'a>> {
            let update = one(
                body.updates()
                    .filter(|candidate| candidate.product().rhs() == *rhs && axes(&candidate.product(), 1, 0)),
                name,
            )?;
            let sum = step.outputs().nth(update.carry().position()).ok_or("missing loop result")?;
            let stores = step
                .region()
                .reductions()
                .filter(|store| store.inputs().next().is_some_and(|target| target.id().atom() == destination));
            let output = one(stores, name)?.input();
            let stripes = reshape_input(output)?.transpose_source([0, 2, 1, 3])?;
            if sum != reshape_input(stripes)? {
                return Err(format!("{name} does not feed its gradient destination").into());
            }
            Ok(update.product())
        };
        let key_gradient = update(&scores.rhs(), key_destination, "dK update")?;
        let value_gradient = update(&probability_gradient.rhs(), value_destination, "dV update")?;
        let score_gradient = key_gradient.lhs();
        let query_gradient = one(
            body.products()
                .filter(|product| product.lhs() == score_gradient && product.rhs() == key_tile && axes(product, 0, 0)),
            "dS transpose times K",
        )?;
        let reduction = body.only_reduction()?;
        let stripes = reshape_input(reduction.input())?.transpose_source([0, 3, 2, 1, 4])?;
        if reduction.inputs().next() != Some(capture(&body, query_destination)?)
            || query_gradient.output() != reshape_input(stripes)?
        {
            return Err("the query reduction must store dS transpose times K".into());
        }

        let shift = load(&body, shift)?;
        let correction = load(&body, correction)?;
        let weights = probability(&value_gradient)?;
        let gradient = before_rounding(score_gradient)?;
        if before_rounding(value_gradient.lhs())? != weights
            || !feeds(&scores.output(), weights.clone())?
            || !feeds(&shift.output(), weights.clone())?
            || feeds(&correction.output(), weights.clone())?
            || feeds(&probability_gradient.output(), weights.clone())?
            || !feeds(&weights, gradient.clone())?
            || feeds(&value_gradient.lhs(), gradient.clone())?
            || !feeds(&probability_gradient.output(), gradient.clone())?
            || !feeds(&correction.output(), gradient)?
        {
            return Err("expected unrounded probabilities for dS, corrected dP and rounded probabilities for dV".into());
        }
        if body.products().count() != 5 || body.updates().count() != 2 || step.region().reductions().count() != 2 {
            return Err("expected five products, two updates and two terminal reductions".into());
        }
        Ok(Self { shift, correction, scores, probability_gradient, value_gradient, key_gradient, query_gradient })
    }

    /// Returns the load of the saved log normalizer.
    pub(super) fn shift(&self) -> &WorkLoad<'a> {
        &self.shift
    }

    /// Returns the load of the denominator cotangent.
    pub(super) fn correction(&self) -> &WorkLoad<'a> {
        &self.correction
    }

    /// Returns the projection of keys against queries.
    pub(super) fn scores(&self) -> &WorkProduct<'a> {
        &self.scores
    }

    /// Returns the projection of values against output cotangents.
    pub(super) fn probability_gradient(&self) -> &WorkProduct<'a> {
        &self.probability_gradient
    }

    /// Returns the update that accumulates value gradients.
    pub(super) fn value_gradient(&self) -> &WorkProduct<'a> {
        &self.value_gradient
    }

    /// Returns the update that accumulates key gradients.
    pub(super) fn key_gradient(&self) -> &WorkProduct<'a> {
        &self.key_gradient
    }

    /// Returns the product reduced into the query gradients.
    pub(super) fn query_gradient(&self) -> &WorkProduct<'a> {
        &self.query_gradient
    }
}

/// Returns the only match and distinguishes missing and ambiguous matches.
fn one<T>(mut candidates: impl Iterator<Item = T>, name: &str) -> Result<T> {
    let candidate = candidates.next().ok_or_else(|| format!("missing {name}"))?;
    if candidates.next().is_some() {
        return Err(format!("ambiguous {name}").into());
    }
    Ok(candidate)
}

/// Follow the reference of an invariant matrix through its entry read and optional reshape.
fn invariant<'a>(definition: &KernelDefinition, body: &WorkRegion<'a>, reference: AtomId) -> Result<WorkValue<'a>> {
    let instructions = definition.body().entry_region().instructions();
    let reads = instructions.iter().filter(|op| {
        matches!(op.operation(), KernelOperation::Portable(ArrayIrOperation::ReferenceRead(_)))
            && op.inputs().first() == Some(&reference)
    });
    let read = one(reads.flat_map(|op| op.outputs().iter().copied()), "fixed matrix read")?;
    let carry = one(
        body.carries().filter(|carry| {
            let source = carry.initial();
            source.id().atom() == read || reshape_input(source).is_ok_and(|input| input.id().atom() == read)
        }),
        "fixed matrix capture",
    )?;
    Ok(carry.input())
}

/// Finds the loop input that carries the entry reference.
fn capture<'a>(body: &WorkRegion<'a>, reference: AtomId) -> Result<WorkValue<'a>> {
    let captures = body.carries().filter(|carry| carry.initial().id().atom() == reference);
    Ok(one(captures, "loop reference")?.input())
}

/// Finds the unique tile load from the captured reference.
fn load<'a>(body: &WorkRegion<'a>, reference: AtomId) -> Result<WorkLoad<'a>> {
    let matrix = capture(body, reference)?;
    let loads = body.loads().filter(|load| load.inputs().next().as_ref() == Some(&matrix));
    one(loads, "tile load")
}

/// The slice stops at products. A score contributes through the exponential, while dP first contributes to dS. The dV
/// update must never consume that corrected score derivative.
fn feeds(source: &WorkValue<'_>, target: WorkValue<'_>) -> Result<bool> {
    let rows = target.region().rows_feeding(target.clone())?;
    Ok(*source == target || rows.iter().any(|row| row.inputs().any(|input| input == *source)))
}

/// Follow one reshape at a time. In particular, chasing the entire slice of a terminal store would incorrectly treat
/// the loop itself as part of a row computation.
fn reshape_input<'a>(output: WorkValue<'a>) -> Result<WorkValue<'a>> {
    let mut rows = output.region().rows();
    let row = rows.find(|row| row.outputs().any(|value| value == output)).ok_or("missing reshape")?;
    if !matches!(row.operation(), KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Reshape(_)))) {
        return Err("expected a reshape of the fragment".into());
    }
    one(row.inputs(), "reshape input")
}

/// Follows the left-hand side input to its unrounded exponential.
fn probability<'a>(product: &WorkProduct<'a>) -> Result<WorkValue<'a>> {
    let rows = product.region().rows_feeding(product.lhs())?;
    let exponentials = rows.iter().filter(|row| {
        matches!(row.operation(), KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Exp(_))))
    });
    one(exponentials.flat_map(|row| row.outputs()), "unrounded probability")
}

/// Returns the input of the numeric conversion to `BF16`.
fn before_rounding<'a>(output: WorkValue<'a>) -> Result<WorkValue<'a>> {
    let mut rows = output.region().rows();
    let row = rows.find(|row| row.outputs().any(|value| value == output)).ok_or("missing rounded matrix")?;
    if !matches!(
        row.operation(),
        KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::ConvertElementType(cast)))
            if !cast.bitcast() && cast.data_type() == DataType::BF16
    ) {
        return Err("expected a `BF16` matrix conversion".into());
    }
    one(row.inputs(), "BF16 matrix input")
}

/// Checks the contracting dimensions of a product without batching dimensions.
fn axes(product: &WorkProduct<'_>, lhs: usize, rhs: usize) -> bool {
    let KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Dot(dot))) = product.operation() else {
        return false;
    };
    let dimensions = dot.dimensions();
    dimensions.lhs_contracting_dimensions() == [lhs]
        && dimensions.rhs_contracting_dimensions() == [rhs]
        && dimensions.lhs_batching_dimensions().is_empty()
        && dimensions.rhs_batching_dimensions().is_empty()
}

#[cfg(test)]
mod tests {
    use ryft::mosaic::kernels::gpu::scheduling::LoopWork;
    use ryft::{ArrayType, kernel};

    use crate::program::{Backward, definitions};

    use super::*;

    // Matching the shapes alone is insufficient. Swapping the two inputs, duplicating the score product or adding a third
    // product leaves this fixture's tile dimensions unchanged.
    #[test]
    fn test_forward_ops_find() -> Result<()> {
        /// Produces a shape-compatible graph with one deliberately invalid dependency.
        #[kernel]
        fn fixture<const CASE: usize>(
            #[input(data_type = BF16, rank = 2)] queries: &Array,
            #[input(data_type = BF16, rank = 2)] keys: &Array,
            #[input(data_type = BF16, rank = 2)] values: &Array,
            #[output(data_type = F32, shape = [2, 2])] outputs: &mut Array,
        ) {
            let query = queries.load();
            let key_tiles = keys.tiles([2, 2]).pad(0.0);
            let value_tiles = values.tiles([2, 2]).pad(0.0);
            let mut output = zeros::<f32>([2, 2]);
            let mut visit = 0u32;
            #[bound(2)]
            while visit < 2u32 {
                let key = key_tiles.load([visit, 0u32]);
                let value = value_tiles.load([visit, 0u32]);
                #[specialize]
                let scores = if CASE == 1 {
                    query.dot::<f32>(value.transpose([1, 0]))
                } else {
                    query.dot::<f32>(key.transpose([1, 0]))
                };
                #[specialize]
                let score_sum =
                    if CASE == 2 { scores + query.dot::<f32>(key.transpose([1, 0]), cotangent = bf16) } else { scores };
                #[specialize]
                let weights = if CASE == 3 { (score_sum + value.dot::<f32>(key)).exp() } else { score_sum.exp() };
                output += (weights as bf16).dot::<f32>(value);
                visit += 1u32;
            }
            outputs.store(output);
        }

        let q = ArrayType::new_static(DataType::BF16, [2, 2]);
        let k = ArrayType::new_static(DataType::BF16, [4, 2]);
        for (definition, expected) in [
            (fixture::definition::<0>(&q, &k, &k)?, None),
            (fixture::definition::<1>(&q, &k, &k)?, Some("missing Q times K transpose")),
            (fixture::definition::<2>(&q, &k, &k)?, Some("ambiguous Q times K transpose")),
            (fixture::definition::<3>(&q, &k, &k)?, Some("expected just scores")),
        ] {
            let work = LoopWork::new(&definition.verify()?)?;
            let result = ForwardOps::find(&definition, &work.entry().only_loop()?);
            if let Some(message) = expected {
                let Err(error) = result else { panic!("expected {message}") };
                assert!(error.to_string().contains(message), "{error}");
            } else {
                result?;
            }
        }
        Ok(())
    }

    #[test]
    fn test_backward_ops_find() -> Result<()> {
        for implementation in [Backward::Explicit, Backward::Derived] {
            let (forward, backward) = definitions(2048, implementation)?;
            let work = LoopWork::new(&backward.verify_with_limit(0)?)?;
            let step = work.entry().only_loop()?;
            let ops = BackwardOps::find(&backward, &step)?;
            let mut products = step.body().products().map(|product| product.instruction()).collect::<Vec<_>>();
            for product in [
                ops.scores(),
                ops.probability_gradient(),
                ops.value_gradient(),
                ops.key_gradient(),
                ops.query_gradient(),
            ] {
                let index = products.iter().position(|&id| id == product.instruction()).unwrap();
                products.swap_remove(index);
            }
            assert!(products.is_empty());
            assert_ne!(ops.shift().output(), ops.correction().output());

            let work = LoopWork::new(&forward.verify_with_limit(0)?)?;
            assert!(BackwardOps::find(&forward, &work.entry().only_loop()?).is_err());
        }
        Ok(())
    }
}
