// ANCHOR: imports
use ryft::{
    Add, AddOperation, ArrayBatch, ArrayBatchingPolicy,
    ArrayExtentBatchingPolicy, BatchableOperation, BatchingContext,
    BatchingDriver, BatchingError, Broadcast, BroadcastLikeOperation,
    BroadcastOperation, CompareOperation, ConcatenateOperation,
    ConstantOperation, Context, ConvertElementTypeOperation,
    CotangentAccumulator, DifferentiableOperation, DifferentiableType,
    DifferentiationContext, DifferentiationDriver, DifferentiationDual,
    DifferentiationError, DifferentiationPolicy, Div, DivOperation,
    EagerContext, ExpOperation, MaybeZero, Mul, MulOperation, NegOperation,
    NoReferenceTransform, NoReferent, OneOperation, OperationProvider,
    PadOperation, ParallelReduceOperation, ParallelVaryOperation, PartialValue,
    PartiallyEvaluatableOperation, ReduceOperation, ReferenceAccessDescriptor,
    ReferenceAccessOperation, ReshapeOperation, ReshardOperation,
    SelectOperation, SliceOperation, Sqrt, StagingContext, SubOperation,
    Tracer, TracingContext, TransposableOperation, Transpose,
    TransposeOperation, TranspositionContext, TranspositionDriver,
    UpdateSliceOperation, Value, ZeroLikeOperation, ZeroOperation,
};
// ANCHOR_END: imports

// ANCHOR: family
/// Operations that the programs of this example can contain: `hypotenuse` and
/// the built-in operations that the rules of every member stage.
#[derive(Clone, Debug, ryft::Operation)]
#[ryft(dispatch(partial_evaluation, batching, differentiation, transposition))]
enum ExtendedOperation<V: Value<Type = ArrayType>> {
    Constant(ConstantOperation<V>),
    Zero(ZeroOperation<ArrayType>),
    ZeroLike(ZeroLikeOperation<ArrayType>),
    ConvertElementType(ConvertElementTypeOperation<ArrayType>),
    Add(AddOperation<ArrayType>),
    Mul(MulOperation<ArrayType>),
    Div(DivOperation<ArrayType>),
    Broadcast(BroadcastOperation),
    BroadcastLike(BroadcastLikeOperation),
    Reduce(ReduceOperation),
    Reshape(ReshapeOperation),
    Reshard(ReshardOperation),
    Select(SelectOperation<ArrayType>),
    Compare(CompareOperation<ArrayType>),
    Slice(SliceOperation),
    Pad(PadOperation<ArrayType>),
    One(OneOperation<ArrayType>),
    UpdateSlice(UpdateSliceOperation),
    Exp(ExpOperation<ArrayType>),
    Concatenate(ConcatenateOperation<ArrayType>),
    Sub(SubOperation<ArrayType>),
    Neg(NegOperation<ArrayType>),
    Transpose(TransposeOperation),
    Hypotenuse(HypotenuseOperation),
}

// The family has no manual mesh axes, so it rejects requests for the
// collectives that mark a value as varying across one and that sum over one.
// This keeps the built-in capabilities and rules that may request them
// available to the values of its contexts.
impl<V: Value<Type = ArrayType>>
    OperationProvider<ArrayType, ParallelVaryOperation>
    for ExtendedOperation<V>
{
    type Operation = Self;

    fn provide(
        request: ParallelVaryOperation,
        input_types: &[&ArrayType],
    ) -> Result<Self, ProgramError> {
        let _ = (request, input_types);
        Err(ProgramError::UnsupportedOperation {
            message: "`parallel_vary` needs a manual mesh axis".to_string(),
        })
    }
}

impl<V: Value<Type = ArrayType>>
    OperationProvider<ArrayType, ParallelReduceOperation>
    for ExtendedOperation<V>
{
    type Operation = Self;

    fn provide(
        request: ParallelReduceOperation,
        input_types: &[&ArrayType],
    ) -> Result<Self, ProgramError> {
        let _ = (request, input_types);
        Err(ProgramError::UnsupportedOperation {
            message: "`parallel_reduce` needs a manual mesh axis".to_string(),
        })
    }
}

// The family has no references either, so no input has a reference access.
impl<V: Value<Type = ArrayType>> ReferenceAccessOperation
    for ExtendedOperation<V>
{
    type Transform = NoReferenceTransform<NoReferent, ArrayType>;

    fn base_input_count(&self) -> usize {
        0
    }

    fn reference_access_descriptor(
        &self,
        input_index: usize,
    ) -> Option<ReferenceAccessDescriptor<'_, Self::Transform>> {
        let _ = input_index;
        None
    }

    fn with_reference_access_transforms(
        &self,
        input_index: usize,
        transforms: Vec<Self::Transform>,
    ) -> Result<Self, ProgramError> {
        let _ = (input_index, transforms);
        Err(ProgramError::MalformedProgram("no reference inputs".to_string()))
    }
}

/// Eager context whose programs can contain `hypotenuse`.
type ExtendedContext = EagerContext<Array, ExtendedOperation<Array>>;

/// Computes `hypotenuse` in the context that `left` belongs to.
fn bind_hypotenuse<V: Value>(left: &V, right: &V) -> Result<V, ProgramError>
where
    V::Domain: Context<Value = V, Operation: From<HypotenuseOperation>>,
{
    let inputs = [left.clone(), right.clone()];
    let mut outputs =
        left.domain().bind(HypotenuseOperation, Vec::new(), &inputs)?;
    Ok(outputs.remove(0))
}
// ANCHOR_END: family

// ANCHOR: jvp
// Away from the origin the tangent is `(a * da + b * db) / hypot(a, b)`.
// This rule assumes the products and their sum fit in the input type.
impl<C: Context<Type = ArrayType>> DifferentiableOperation<C>
    for HypotenuseOperation
where
    C::Operation: From<HypotenuseOperation>,
    C::Value: Mul + Add + Div,
{
    fn jvp<D: DifferentiationDriver<C>, P: DifferentiationPolicy<C>>(
        &self,
        context: &DifferentiationContext<C, P>,
        driver: &D,
        inputs: &[DifferentiationDual<C::Value>],
    ) -> Result<Vec<DifferentiationDual<C::Value>>, DifferentiationError> {
        let _ = driver;

        // Compute the output from the primal inputs.
        let primals = inputs
            .iter()
            .map(|input| input.primal().clone())
            .collect::<Vec<_>>();
        let output =
            context.primal().bind(self.clone(), Vec::new(), &primals)?;
        let output = output.into_iter().next().unwrap();

        // Sum `x * dx` over the inputs whose tangent is not a structural zero.
        let mut sum: Option<C::Value> = None;
        for input in inputs {
            let MaybeZero::Value(tangent) = input.tangent() else {
                continue;
            };
            let primal = context.primal_to_tangent(input.primal().clone())?;
            let term = primal.mul(tangent)?;
            sum = Some(match sum {
                Some(sum) => sum.add(&term)?,
                None => term,
            });
        }

        // Divide the sum by the output. Without a sum, every input tangent is a
        // structural zero, and so is the output tangent.
        let tangent = match sum {
            Some(sum) => {
                let denominator = context.primal_to_tangent(output.clone())?;
                MaybeZero::Value(sum.div(&denominator)?)
            }
            None => MaybeZero::Zero(output.r#type().tangent()?),
        };
        Ok(vec![DifferentiationDual::new(output, tangent)?])
    }
}
// ANCHOR_END: jvp

// ANCHOR: transpose
// `hypotenuse` is not linear in any input, so it never appears in the linear
// program that reverse mode transposes. Its rule rejects the request.
impl<V: Value<Type = ArrayType>, O: Operation<Type = ArrayType>>
    TransposableOperation<V, O> for HypotenuseOperation
where
    TracingContext<V, O>:
        StagingContext<Type = ArrayType, Constant = V, Operation = O>,
{
    fn transpose<D: TranspositionDriver<V, O>>(
        &self,
        context: &mut TranspositionContext<V, O>,
        driver: &D,
        inputs: &[PartialValue<Tracer<TracingContext<V, O>>>],
        outputs: &[MaybeZero<Tracer<TracingContext<V, O>>>],
        accumulators: &[CotangentAccumulator],
    ) -> Result<(), DifferentiationError> {
        let _ = (context, driver, inputs, outputs, accumulators);
        Err(ProgramError::UnsupportedOperation {
            message: "`hypotenuse` is not linear in any input".to_string(),
        }
        .into())
    }
}
// ANCHOR_END: transpose

// ANCHOR: partial_evaluation
// The default rule folds `hypotenuse` when all of its inputs are known and
// keeps it in the residual program otherwise.
impl<C: Context<Type = ArrayType>> PartiallyEvaluatableOperation<C>
    for HypotenuseOperation
where
    C::Operation: From<HypotenuseOperation>,
{
}
// ANCHOR_END: partial_evaluation

// ANCHOR: batching
// `hypotenuse` is elementwise, so it computes all batch items at once when
// their batch axes line up.
impl<C: Context<Type = ArrayType>, P: ArrayExtentBatchingPolicy<C>>
    BatchableOperation<C, ArrayBatchingPolicy<P>> for HypotenuseOperation
where
    C::Operation: From<HypotenuseOperation>,
    C::Value: Broadcast + Transpose,
{
    fn batch<D: BatchingDriver<C, ArrayBatchingPolicy<P>>>(
        &self,
        context: &BatchingContext<C, ArrayBatchingPolicy<P>>,
        driver: &D,
        inputs: &[ArrayBatch<C::Value>],
    ) -> Result<Vec<ArrayBatch<C::Value>>, BatchingError> {
        let _ = driver;

        // Without a batched input, compute one output shared by all items.
        let Some(axis) =
            inputs.iter().find_map(ArrayBatch::batch_axis_position)
        else {
            let values = inputs.iter().map(|input| input.value().clone());
            let output = context.parent().bind(
                self.clone(),
                Vec::new(),
                &values.collect::<Vec<_>>(),
            )?;
            return Ok(output
                .into_iter()
                .map(ArrayBatch::replicated)
                .collect());
        };

        // Otherwise move each batch axis to the same position and extent.
        let size = ArrayBatch::common_batch_size(inputs)?.unwrap();
        let sharding = ArrayBatch::sharding_for_inputs(inputs)?;
        let mut values = Vec::new();
        for input in inputs {
            let input = input.match_axis(axis, size, sharding.clone())?;
            values.push(input.into_value());
        }

        // Compute all batch items at once.
        let output =
            context.parent().bind(self.clone(), Vec::new(), &values)?;
        output.into_iter().map(|output| ArrayBatch::new(output, axis)).collect()
    }
}
// ANCHOR_END: batching
